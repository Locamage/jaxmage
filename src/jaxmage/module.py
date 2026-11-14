"""Modules, the dataclass pytrees models are made of, their Variables, and the tree utilities over them."""

from collections.abc import Callable
import dataclasses
import inspect
import re
from typing import Any, ClassVar, Self, dataclass_transform

import jax
import jaxtyping as jt


@dataclass_transform()
class Module:
    """A dataclass and a pytree of its fields, where jax.tree.static() fields are configuration.

    Modules compare by identity. A subclass without an __init__ keeps its parent's and may add only fields with
    defaults. jax's unflatten and replace call the class with every field by keyword, skipping __init__, so
    defining an __init__ with a parameter for every field raises. A __post_init__ raises too. Without an __init__,
    unflatten would run it with any values in place of the fields, such as Orbax's save args.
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

    def train(self, mode: bool = True) -> Self:
        """Returns a copy with training set to mode here and in every submodule that has it (Dropout, BatchNorm)."""

        def visit(x: Any) -> Any:
            return x.train(mode) if isinstance(x, Module) else x

        out = jax.tree.map(visit, self, is_leaf=lambda x: isinstance(x, Module) and x is not self)
        return out.replace(training=mode) if hasattr(out, "training") else out


class Variable(Module):
    """An array that a Module tracks. Use a subclass: Param, or BatchStat for state no optimizer trains.

    Attributes:
        value: The array.
        axes: Its axes' logical names (see jaxmage.sharding), or () when unnamed.
    """

    value: jt.Array
    axes: tuple[str | None, ...] = jax.tree.static(default=(), kw_only=True)

    def __repr__(self) -> str:
        value = jax.typeof(self.value) if isinstance(self.value, jax.Array) else repr(self.value)
        return f"{type(self).__name__}({value})"


class Param(Variable):
    """A Variable that an optimizer trains."""


def is_variable(x: object) -> bool:
    """Returns whether x is a Variable, as is_leaf for jax.tree functions that should stop at Variables."""
    return isinstance(x, Variable)


type Filter = type[Variable] | str | Callable[[jax.tree_util.KeyPath, Variable], bool]


def _match(f: Filter, path: jax.tree_util.KeyPath, x: Any) -> bool:
    """Returns whether the filter f picks the leaf x at path.

    Args:
        f: A Variable type, a regex of a Param's whole path (as "blocks/attn/q/w"; other Variables never match),
            or a function of the path and the Variable.
        path: The leaf's key path.
        x: The leaf. Only Variables are picked.
    """
    if isinstance(f, str):
        return isinstance(x, Param) and re.fullmatch(f, jax.tree_util.keystr(path, simple=True, separator="/")) is not None
    return isinstance(x, f) if isinstance(f, type) else isinstance(x, Variable) and f(path, x)


def split[T](tree: T, *filters: Filter) -> tuple[T, ...]:
    """Partitions the Variables of tree by filters, each Variable going to the first filter that picks it.

    Args:
        tree: Any pytree of Variables.
        *filters: The filters, as for _match.

    Returns:
        One tree per filter, then one for the Variables no filter picks, each with None at the others' leaves.
    """
    leaves, treedef = jax.tree.flatten_with_path(tree, is_leaf=is_variable)
    groups = [next((i for i, f in enumerate(filters) if _match(f, p, x)), len(filters)) for p, x in leaves]
    return tuple(treedef.unflatten(x if g == i else None for (_, x), g in zip(leaves, groups)) for i in range(len(filters) + 1))


def merge[T](*trees: T) -> T:
    """The inverse of split: at each leaf, the first value that is not None."""

    def first(*xs: Any) -> Any:
        return next((x for x in xs if x is not None), None)

    return jax.tree.map(first, *trees, is_leaf=lambda x: x is None or isinstance(x, Variable))


def count(tree: Any, where: Filter = Param) -> int:
    """Returns the number of elements of the Variables of tree that where picks: of a model, its parameter count."""
    return sum(x.value.size for x in jax.tree.leaves(split(tree, where)[0], is_leaf=is_variable))
