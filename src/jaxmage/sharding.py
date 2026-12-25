"""Map logical axis names to mesh axes with `{name: mesh_axes}` rules."""

from collections.abc import Mapping
import contextvars
import math
from typing import Any

import jax
import jaxtyping as jt

from jaxmage import module

type MeshAxis = str | tuple[str, ...] | None
type Axis = str | tuple[str | None, ...] | None
type Axes = tuple[Axis, ...]
type Rules = Mapping[str, MeshAxis]

_AXES = "layers vocab embed mlp heads kv_heads norm conv_in conv_out activation_batch activation_length activation_kv_length activation_embed activation_mlp activation_heads activation_kv_heads activation_head_dim activation_vocab activation_conv_out"
REPLICATED: dict[str, MeshAxis] = {name: None for name in _AXES.split()}
DP: dict[str, MeshAxis] = REPLICATED | {"activation_batch": ("data", "fsdp")}
FSDP: dict[str, MeshAxis] = DP | {"vocab": "fsdp", "embed": "fsdp", "mlp": "fsdp", "heads": "fsdp", "kv_heads": "fsdp"}
TP: dict[str, MeshAxis] = FSDP | {"mlp": "tp", "heads": "tp", "kv_heads": "tp", "activation_mlp": "tp", "activation_heads": "tp", "activation_kv_heads": "tp"}
TP_VOCAB: dict[str, MeshAxis] = TP | {"vocab": ("tp", "fsdp"), "activation_vocab": ("tp", "fsdp")}

_RULES: contextvars.ContextVar[Rules] = contextvars.ContextVar("rules", default=DP)


class rules:
    """Set logical sharding rules for this context as a call or `with` block."""

    def __init__(self, rules: Rules | None = None, **overrides: MeshAxis) -> None:
        assert rules is None or isinstance(rules, Mapping)
        base = _RULES.get() if rules is None else rules
        self._token = _RULES.set({**base, **overrides} if overrides else base)

    def __enter__(self) -> None: ...

    def __exit__(self, *exc: object) -> None:
        _RULES.reset(self._token)


def spec(names: Axes, rules: Rules | None = None, *, reduced: Axes = (), exclude: Axes = (), shape: tuple[int, ...] | None = None) -> jax.P:
    """Return the PartitionSpec for logical axis `names` under `rules` (default: active `jm.rules`)."""
    assert isinstance(names, tuple) and isinstance(reduced, tuple) and isinstance(exclude, tuple)
    active = _RULES.get() if rules is None else rules
    avail = jax.sharding.get_abstract_mesh().axis_names

    def lookup(axis: Axis) -> list[str]:
        resolved = (active.get(name) for name in (axis if isinstance(axis, tuple) else (axis,)) if name)
        return [ax for raw in resolved for ax in ((raw,) if isinstance(raw, str) else (raw or ())) if ax in avail]

    blocked = {ax for name in exclude for ax in lookup(name)}
    used: set[str] = set()
    entries: list[tuple[str, ...]] = []
    offset = 0 if shape is None else max(0, len(names) - len(shape))
    for idx, name in enumerate(names):
        if shape is not None and idx >= offset and shape[idx - offset] == 1:
            axes: tuple[str, ...] = ()
        else:
            axes = tuple(dict.fromkeys(ax for ax in lookup(name) if ax not in blocked and ax not in used))
        entries.append(axes)
        used.update(axes)
    reduced_axes = {ax for name in reduced for ax in lookup(name) if ax not in used}
    return jax.P(*entries[offset:], reduced=reduced_axes)


def axis_size(partition: jax.P | Axis) -> int:
    """Return the product of active mesh axis sizes for a `PartitionSpec` or logical axis."""
    mesh = jax.sharding.get_abstract_mesh().shape
    part = partition.partitions if isinstance(partition, jax.P) else spec((partition,)).partitions
    return math.prod(mesh[ax] for ax in jax.tree.leaves(part))


def activation_spec(ndim: int, last: Axis = None, *, reduced: Axes = (), exclude: Axes = (), shape: tuple[int, ...] | None = None) -> jax.P:
    """Return the PartitionSpec for an activation of rank `ndim` with trailing logical axis `last`."""
    assert ndim >= 0 and (shape is None or len(shape) == ndim)
    if ndim == 0:
        return spec((), reduced=reduced, exclude=exclude, shape=shape)
    lead: Axes = ("activation_batch", "activation_length") if ndim == 3 else ("activation_batch", *(None,) * (ndim - 2))
    return spec((last,) if ndim == 1 else (*lead, last), reduced=reduced, exclude=exclude, shape=shape)


def reshard[T](tree: T, names: Axes, *, reduced: Axes = (), exclude: Axes = ()) -> T:
    """Reshard each array leaf in `tree` to the logical PartitionSpec for `names`. Keep size-1 axes unsplit."""
    return jax.tree.map(lambda x: jax.reshard(x, spec(names, reduced=reduced, exclude=exclude, shape=x.shape)), tree)


def global_array(rows: jt.PyTree[jt.ArrayLike], partition: jax.P | None = None) -> jt.PyTree[jt.Array]:
    """Build global arrays from process-local rows with `partition` (default: `spec(('activation_batch',))`)."""
    part = spec(("activation_batch",)) if partition is None else partition
    return jax.tree.map(lambda row: jax.make_array_from_process_local_data(part, row), rows)


def specs[T](tree: T, rules: Rules | None = None) -> T:
    """Return `tree` with each array leaf replaced by its PartitionSpec under `rules`. Keep size-1 axes unsplit."""

    def leaf(item: Any) -> Any:
        if isinstance(item, module.Variable):
            return item.replace(value=spec(item.axes, rules, shape=item.value.shape) if item.axes else jax.typeof(item.value).sharding.spec)
        return jax.typeof(item).sharding.spec

    return jax.tree.map(leaf, tree, is_leaf=lambda item: isinstance(item, module.Variable))
