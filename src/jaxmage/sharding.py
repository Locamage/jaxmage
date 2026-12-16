"""Logical axis rules: `(name, mesh_axes)` pairs that map named array axes to mesh axes."""

import functools
import threading
from typing import Any

import jax
import jaxtyping as jt

from jaxmage import module

type Rules = tuple[tuple[str, str | tuple[str, ...] | None], ...]

REPLICATED: Rules = tuple((name, None) for name in ("vocab", "embed", "mlp", "heads", "conv_in", "conv_out", "layers", "batch", "length", "act_embed", "act_mlp", "act_heads", "act_vocab"))
DP: Rules = (*REPLICATED, ("batch", ("data", "fsdp")))
FSDP: Rules = (*DP, ("vocab", "fsdp"), ("embed", "fsdp"), ("mlp", "fsdp"), ("heads", "fsdp"))
TP: Rules = (*DP, ("vocab", "fsdp"), ("embed", "fsdp"), ("mlp", "tp"), ("heads", "tp"), ("act_mlp", "tp"), ("act_heads", "tp"))
TP_VOCAB: Rules = (*DP, ("vocab", ("tp", "fsdp")), ("embed", "fsdp"), ("mlp", "tp"), ("heads", "tp"), ("act_mlp", "tp"), ("act_heads", "tp"), ("act_vocab", ("tp", "fsdp")))


class _State(threading.local):
    rules: Rules = DP


_STATE = _State()


class rules:
    """Sets this thread's logical sharding rules as a call or context manager. Use `rules(REPLICATED)` inside `shard_map`."""

    def __init__(self, rules: Rules) -> None:
        self._previous, _STATE.rules = _STATE.rules, rules

    def __enter__(self) -> None:
        pass

    def __exit__(self, *exc: object) -> None:
        _STATE.rules = self._previous


def mesh_axes(spec: jax.P | tuple[Any, ...]) -> tuple[str, ...]:
    """Returns the mesh axes in `spec`, in order."""
    return tuple(jax.tree.leaves(tuple(spec)))


def global_array(rows: jt.PyTree, spec: jax.P | None = None) -> Any:
    """Builds global arrays from process-local rows using `spec` (default: `logical(('batch',))`)."""
    out = logical(("batch",)) if spec is None else spec
    return jax.tree.map(lambda r: jax.make_array_from_process_local_data(out, r), rows)


@functools.lru_cache(None)
def spec(names: tuple[str | None, ...], rules: Rules) -> jax.P:
    """Returns the PartitionSpec for logical axis `names` under `rules`. Each axis takes the unused mesh axes of its rule."""
    if missing := [n for n in names if n is not None and n not in dict(rules)]:
        raise ValueError(f"no rule for the logical axes {missing}: add (name, mesh axes) pairs for them")
    placed = [n for n, m in rules if m is not None]
    if twice := [n for n in dict.fromkeys(placed) if placed.count(n) > 1]:
        raise ValueError(f"more than one placement for the logical axes {twice}: give each name one (name, mesh axes) pair, as jm.TP does")
    by_name = {n: mesh_axes((m,)) for n, m in rules if m is not None}
    taken: set[str] = set()
    entries: list[tuple[str, ...]] = []
    for name in names:
        candidates = () if name is None else by_name.get(name, ())
        axes = tuple(a for a in candidates if a not in taken)
        taken.update(axes)
        entries.append(axes)
    return jax.P(*entries)


def logical(names: tuple[str | None, ...]) -> jax.P:
    """Returns `spec(names, rules)` under the active `jm.rules`."""
    return spec(names, _STATE.rules)


def row_names(n: int) -> tuple[str | None, ...]:
    """Returns the logical names for an activation's `n` leading axes: `('batch', 'length', None, ...)`."""
    return ("batch", "length", *(None,) * n)[:n]


def specs[T](tree: T, rules: Rules) -> T:
    """Returns `tree` with each array leaf replaced by its PartitionSpec under `rules`. Size-1 axes stay unsplit."""

    def leaf(x: Any) -> Any:
        if not isinstance(x, module.Variable):
            return jax.typeof(x).sharding.spec
        if not x.axes:
            return x.replace(value=jax.typeof(x.value).sharding.spec)
        names = x.axes[len(x.axes) - x.value.ndim :]
        full_spec = spec(names, rules)
        return x.replace(value=jax.P(*(None if n == 1 else a for a, n in zip(full_spec, x.value.shape))))

    return jax.tree.map(leaf, tree, is_leaf=lambda x: isinstance(x, module.Variable))
