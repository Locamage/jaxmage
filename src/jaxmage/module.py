"""Modules (dataclass pytrees), Variables, and tree split/merge utilities."""

from collections.abc import Callable
import dataclasses
import inspect
import re
from typing import Any, ClassVar, Self, dataclass_transform

import jax
import jaxtyping as jt


@dataclass_transform()
class Module:
    """Dataclass pytree with `jax.tree.static()` config fields and identity equality.

    Do not define `__post_init__` or an `__init__` that takes every field. JAX rebuilds modules by keyword and skips `__init__`.
    """

    __dataclass_fields__: ClassVar[dict[str, dataclasses.Field[Any]]]

    def __init_subclass__(cls: Any) -> None:
        super().__init_subclass__()
        if hasattr(cls, "__post_init__"):
            raise TypeError(f"{cls.__name__} has a __post_init__. Unflatten can run it with any values. Put the check in __init__ or in the method that uses the field.")
        own, custom = cls.__dict__.get("__init__"), hasattr(cls, "_fields")
        dataclasses.dataclass(cls, init=not own and not custom, repr=cls.__repr__ is object.__repr__, eq=False)
        jax.tree_util.register_dataclass(cls)
        if not own and not custom:
            return
        defaults = {f.name: f.default for f in dataclasses.fields(cls)}
        if own and defaults.keys() <= inspect.signature(own).parameters.keys():
            raise TypeError(f"{cls.__name__}.__init__ has a parameter for every field, so rebuilding would skip it")
        if not own and any(defaults[name] is dataclasses.MISSING for name in defaults.keys() - cls._fields):
            raise TypeError(f"{cls.__name__} adds fields without defaults, so it needs an __init__")
        if own:

            def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
                if args or kwargs.keys() != type(self)._fields:
                    return own(self, *args, **kwargs)
                self.__dict__ = kwargs

            cls.__init__ = __init__
        cls._fields = set(defaults)

    def replace(self, **changes: Any) -> Self:
        """Returns a copy with the given fields changed."""
        return dataclasses.replace(self, **changes)

    def train(self, mode: bool) -> Self:
        """Returns a copy with `training` set to `mode` in this module and all submodules."""
        out = jax.tree.map(lambda x: x.train(mode) if isinstance(x, Module) else x, self, is_leaf=lambda x: isinstance(x, Module) and x is not self)
        return out.replace(training=mode) if "training" in out.__dataclass_fields__ else out


class Variable(Module):
    """Array tracked by a Module, with optional logical axis names in `axes`."""

    value: jt.Array
    axes: tuple[str | None, ...] = jax.tree.static(default=(), kw_only=True)

    def __repr__(self) -> str:
        value = jax.typeof(self.value) if isinstance(self.value, jax.Array) else repr(self.value)
        return f"{type(self).__name__}({value})"


class Param(Variable):
    """Trainable Variable."""


type Filter = type[Variable] | str | Callable[[jax.tree_util.KeyPath, Variable], bool]


def split[T](tree: T, *filters: Filter) -> tuple[T, ...]:
    """Splits `tree`'s Variables across `filters` (type, Param path regex, or predicate). Returns one tree per filter, then one for unmatched Variables."""

    def match(f: Filter, path: jax.tree_util.KeyPath, x: Any) -> bool:
        if isinstance(f, str):
            return isinstance(x, Param) and re.fullmatch(f, jax.tree_util.keystr(path, simple=True, separator="/")) is not None
        return isinstance(x, f) if isinstance(f, type) else isinstance(x, Variable) and f(path, x)

    leaves, treedef = jax.tree.flatten_with_path(tree, is_leaf=lambda x: isinstance(x, Variable))
    groups = [next((i for i, f in enumerate(filters) if match(f, p, x)), len(filters)) for p, x in leaves]
    return tuple(treedef.unflatten(x if g == i else None for (_, x), g in zip(leaves, groups)) for i in range(len(filters) + 1))


def merge[T](*trees: T) -> T:
    """Recombines split trees. Picks the first non-None leaf at each position."""
    return jax.tree.map(lambda *xs: next((x for x in xs if x is not None), None), *trees, is_leaf=lambda x: x is None or isinstance(x, Variable))


def count(tree: Any, where: Filter = Param) -> int:
    """Returns the total element count of Variables in `tree` that match `where`."""
    return sum(x.value.size for x in jax.tree.leaves(split(tree, where)[0], is_leaf=lambda x: isinstance(x, Variable)))
