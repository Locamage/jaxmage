"""Logical axis rules, as MaxText and Flax write them: (name, mesh axes) pairs that place the named axes of weights
and activations.

Layers name their weights' axes: "vocab", "embed", "mlp", "heads", "conv_in", "conv_out", and "layers" for Stacked's
leading axis. They name their activations' axes apart from them: "batch", "length", "act_embed", "act_mlp", "act_heads"
and "act_vocab". Rules list (name, mesh axes) pairs: DP (the default) splits only the batch, over ("data", "fsdp"); FSDP
also splits the weights over "fsdp"; TP is tensor parallelism on a third "tp" axis; and TP_VOCAB is TP with the vocab over
("tp", "fsdp") too. A name takes one placement: add pairs for other names, as a custom layer's (a Linear whose dout is
named "hidden" also needs a pair for "act_hidden", its output), and build other placements from REPLICATED, which
splits nothing.
"""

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
    """Sets this thread's rules, which the layers and the losses read through logical, as jax.set_mesh sets the mesh:
    as a call or as a context manager.

    Layers read the rules when they make their weights and when they run. A jitted function reads them when it traces,
    and keeps them for inputs of the same shardings. Inside a shard_map over the batch's mesh axes, enter
    rules(REPLICATED): there each device holds whole arrays.
    """

    def __init__(self, rules: Rules) -> None:
        self._previous, _STATE.rules = _STATE.rules, rules

    def __enter__(self) -> None:
        pass

    def __exit__(self, *exc: object) -> None:
        _STATE.rules = self._previous


def mesh_axes(spec: jax.P | tuple[Any, ...]) -> tuple[str, ...]:
    """Returns the mesh axes a PartitionSpec, or a slice of one, splits over, in order."""
    return tuple(jax.tree.leaves(tuple(spec)))


def feature_axes(x: jt.Array, w: jt.Array) -> tuple[str, ...] | None:
    """Returns the mesh axes of w's major axis that x's rows do not use: those that split the features of x w^T."""
    rows = mesh_axes(jax.typeof(x).sharding.spec[:-1])
    return tuple(a for a in mesh_axes(jax.typeof(w).sharding.spec[:1]) if a not in rows) or None


def global_array(rows: jt.PyTree, spec: jax.P = jax.P(("data", "fsdp"))) -> Any:
    """Returns the global arrays of this process's rows, split by spec over the mesh of jax.set_mesh."""
    return jax.tree.map(lambda r: jax.make_array_from_process_local_data(spec, r), rows)


def spec(names: tuple[str | None, ...], rules: Rules) -> jax.P:
    """Returns the PartitionSpec of an array whose axes are named names (None for an unnamed axis).

    Each axis, from the first (major) to the last, takes the mesh axes its name's rule places it on, unless an earlier
    axis took one of them. A None rule only declares its name: REPLICATED declares every built-in name, and the rules
    after it place them. So FSDP splits each weight's major named axis: the embedding table ("vocab", "embed") by
    vocab, and each jm.Linear weight, stored (dout, din), by dout, which TPUs gather inside their matmuls. TP splits
    an up projection ("tp", "fsdp") and a down projection ("fsdp", "tp").

    Raises:
        ValueError: A name has no rule, or more than one rule that places it.
    """
    if missing := [n for n in names if n is not None and n not in dict(rules)]:
        raise ValueError(f"no rule for the logical axes {missing}: add (name, mesh axes) pairs for them")
    placed = [n for n, m in rules if m is not None]
    if twice := [n for n in dict.fromkeys(placed) if placed.count(n) > 1]:
        raise ValueError(f"more than one placement for the logical axes {twice}: give each name one (name, mesh axes) pair, as jm.TP does")
    entries: list[str | tuple[str, ...] | None] = []
    for name in names:
        taken = set(mesh_axes(tuple(entries)))
        entries.append(next((m for n, m in rules if n == name and m is not None and taken.isdisjoint(mesh_axes((m,)))), None))
    return jax.P(*entries)


def logical(names: tuple[str | None, ...]) -> jax.P:
    """Returns spec(names, rules) under the rules that jm.rules set."""
    return spec(names, _STATE.rules)


def row_names(n: int) -> tuple[str | None, ...]:
    """Returns the names of an activation's n leading axes: "batch", "length", then unnamed axes."""
    return ("batch", "length", *(None,) * n)[:n]


def specs[T](tree: T, rules: Rules) -> T:
    """Returns tree with each named Variable's value replaced by its PartitionSpec under rules.

    An axis of size 1, as of Hyperball's norms, stays unsplit. Variables that name no axes and other leaves
    get their current specs. The result goes to jax.reshard, to jit's out_shardings, or to shard_map's specs, as to
    move a train state onto other rules.
    """

    def leaf(x: Any) -> Any:
        if not isinstance(x, module.Variable):
            return jax.typeof(x).sharding.spec
        if not x.axes:
            return x.replace(value=jax.typeof(x.value).sharding.spec)
        return x.replace(value=jax.P(*(None if n == 1 else a for a, n in zip(spec(x.axes, rules), x.value.shape))))

    return jax.tree.map(leaf, tree, is_leaf=module.is_variable)
