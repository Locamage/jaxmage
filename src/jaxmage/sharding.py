"""Logical axis rules, as MaxText and Flax write them: (name, mesh axes) pairs that place the weights' named axes.

Layers name their weights' axes: "vocab", "embed", "mlp", "heads", "conv_in", "conv_out", and "layers" for Stacked's
leading axis. Rules list (name, mesh axes) pairs in priority order; add pairs for other names, as a custom layer's.
List tensor-parallel pairs before FSDP's, as (("mlp", "tp"), ("heads", "tp"), *FSDP), so that they win.
"""

from typing import Any

import jax

from jaxmage import module

type Rules = tuple[tuple[str, str | tuple[str, ...] | None], ...]

REPLICATED: Rules = (("vocab", None), ("embed", None), ("mlp", None), ("heads", None), ("conv_in", None), ("conv_out", None), ("layers", None))
FSDP: Rules = (*REPLICATED, ("vocab", "fsdp"), ("embed", "fsdp"), ("mlp", "fsdp"), ("heads", "fsdp"))


def mesh_axes(spec: jax.P | tuple[Any, ...]) -> tuple[str, ...]:
    """Returns the mesh axes a PartitionSpec, or a slice of one, splits over, in order."""
    return tuple(jax.tree.leaves(tuple(spec)))


def spec(names: tuple[str | None, ...], rules: Rules) -> jax.P:
    """Returns the PartitionSpec of an array whose axes are named names (None for an unnamed axis).

    Each axis, from the first (major) to the last, takes the mesh axes of the first rule for its name whose mesh axes
    no earlier axis took. A None rule only declares its name: REPLICATED declares every built-in name, and the rules
    after it place them. So FSDP splits each weight's major named axis: the embedding table ("vocab", "embed") by
    vocab, and each jm.Linear weight, stored (dout, din), by dout, which TPUs gather inside their matmuls.

    Raises:
        ValueError: A name has no rule.
    """
    if missing := [n for n in names if n is not None and n not in dict(rules)]:
        raise ValueError(f"no rule for the logical axes {missing}: add (name, mesh axes) pairs for them")
    entries: list[str | tuple[str, ...] | None] = []
    for name in names:
        taken = set(mesh_axes(tuple(entries)))
        entries.append(next((m for n, m in rules if n == name and m is not None and taken.isdisjoint(mesh_axes((m,)))), None))
    return jax.P(*entries)


def specs[T](tree: T, rules: Rules) -> T:
    """Returns tree with each named Variable's value replaced by its PartitionSpec under rules.

    An axis of size 1, as of Hyperball's per-matrix norms, stays unsplit. Variables that name no axes and other leaves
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
