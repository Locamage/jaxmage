"""Define dataclass pytrees, variables, and tree split or merge utilities."""

from collections.abc import Callable
import dataclasses
import operator
import re
from typing import Any, ClassVar, Self, dataclass_transform

import jax
import jaxtyping as jt


@dataclass_transform()
class Module:
    """Define a dataclass pytree with `jax.tree.static()` config fields and identity equality."""

    __dataclass_fields__: ClassVar[dict[str, dataclasses.Field[Any]]]

    def __init_subclass__(cls: Any) -> None:
        super().__init_subclass__()
        cls._custom_init = "__init__" in cls.__dict__ or getattr(cls, "_custom_init", False)
        dataclasses.dataclass(cls, init=not cls._custom_init, repr=cls.__repr__ is object.__repr__, eq=False)
        fields = dataclasses.fields(cls)
        data = tuple(field.name for field in fields if not field.metadata.get("static"))
        meta = tuple(field.name for field in fields if field.metadata.get("static"))
        if not cls._custom_init and not hasattr(cls, "__post_init__") and all(field.init for field in fields):
            jax.tree_util.register_dataclass(cls, data_fields=data, meta_fields=meta)
            return
        keys = tuple(jax.tree_util.GetAttrKey(name) for name in data)
        names = meta + data

        def attr_tuple(attrs: tuple[str, ...]) -> Callable[[Any], tuple[Any, ...]]:
            if not attrs:
                return lambda _: ()
            get = operator.attrgetter(*attrs)
            if len(attrs) == 1:
                return lambda obj: (get(obj),)
            return get

        get_data = attr_tuple(data)
        get_meta = attr_tuple(meta)

        def flatten_func(obj: Any) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
            return get_data(obj), get_meta(obj)

        def flatten_with_keys(obj: Any) -> tuple[list[tuple[Any, Any]], tuple[Any, ...]]:
            return list(zip(keys, get_data(obj))), get_meta(obj)

        def unflatten(meta_vals: tuple[Any, ...], data_vals: Any) -> Any:
            obj = object.__new__(cls)
            obj.__dict__ = dict(zip(names, (*meta_vals, *data_vals)))
            return obj

        jax.tree_util.register_pytree_with_keys(cls, flatten_with_keys, unflatten, flatten_func)

    def replace(self, **changes: Any) -> Self:
        """Return a copy with the given fields changed."""
        unknown = changes.keys() - self.__dataclass_fields__
        if unknown:
            raise TypeError(f"{type(self).__name__}.replace() got unexpected keyword arguments: {sorted(unknown)}")
        obj = object.__new__(type(self))
        obj.__dict__ = self.__dict__ | changes
        return obj

    def train(self, mode: bool) -> Self:
        """Return a copy with `training` set to `mode` in this module and all submodules."""
        out = jax.tree.map(
            lambda node: node.train(mode) if isinstance(node, Module) else node,
            self,
            is_leaf=lambda node: isinstance(node, Module) and node is not self,
        )
        return out.replace(training=mode) if "training" in out.__dataclass_fields__ else out


class Variable(Module):
    """Store an array tracked by a Module, with optional logical axis names in `axes`."""

    value: jt.Shaped[jt.Array, "..."]
    axes: tuple[str | None, ...] = jax.tree.static(default=(), kw_only=True)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({jax.typeof(self.value) if isinstance(self.value, jax.Array) else repr(self.value)})"


class Param(Variable):
    """Store a trainable Variable."""


type Filter = type[Variable] | str | Callable[[jax.tree_util.KeyPath, Variable], bool]


def split[T](tree: T, *filters: Filter) -> tuple[T, ...]:
    """Split `tree` Variables across `filters` (type, Param path regex, or predicate). Return one tree per filter, then one for unmatched Variables."""
    for filt in filters:
        assert issubclass(filt, Variable) if isinstance(filt, type) else (isinstance(filt, str) or callable(filt)), f"invalid filter: {filt!r}"

    def match(path: jax.tree_util.KeyPath, var: Variable, filt: Filter) -> bool:
        if isinstance(filt, str):
            return isinstance(var, Param) and bool(re.fullmatch(filt, jax.tree_util.keystr(path, simple=True, separator="/")))
        return isinstance(var, filt) if isinstance(filt, type) else filt(path, var)

    leaves, treedef = jax.tree.flatten_with_path(tree, is_leaf=lambda leaf: isinstance(leaf, Variable))
    groups = [next((idx for idx, filt in enumerate(filters) if match(path, leaf, filt)), len(filters)) if isinstance(leaf, Variable) else len(filters) for path, leaf in leaves]
    return tuple(treedef.unflatten(leaf if group == idx else None for (_, leaf), group in zip(leaves, groups)) for idx in range(len(filters) + 1))


def merge[T](*trees: T) -> T:
    """Recombine split trees. Pick the first non-None leaf at each position."""
    assert trees
    return jax.tree.map(
        lambda *items: next((item for item in items if item is not None), None),
        *trees,
        is_leaf=lambda leaf: leaf is None or isinstance(leaf, Variable),
    )


def count(tree: Any, where: Filter = Param) -> int:
    """Return the total element count of Variables in `tree` that match `where`."""
    return sum(var.value.size for var in jax.tree.leaves(split(tree, where)[0], is_leaf=lambda leaf: isinstance(leaf, Variable)))
