"""Define optimizers, learning rate schedules, gradient accumulation, and EMA."""

from collections.abc import Callable
import dataclasses
import functools
import inspect
import itertools
import math
import types
from typing import Any, Concatenate, Self

import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np

from jaxmage import module, sharding

type Scalar = jt.Float[jt.Array, ""] | float
type Count = jt.Int[jt.Array, ""] | int


@dataclasses.dataclass(frozen=True)
class Schedule:
    """Evaluate `fn(xp, step, **params)` in `jnp` on device or `np` on host."""

    fn: Callable[..., Scalar]
    params: tuple[tuple[str, object], ...]

    def __call__(self, step: Count | Scalar) -> Scalar:
        return self.fn(jnp, step, **dict(self.params))

    def np(self, step: Count | Scalar) -> Scalar:
        """Evaluate the schedule at `step` with numpy."""
        return self.fn(np, step, **dict(self.params))


def schedule[**P](fn: Callable[Concatenate[types.ModuleType, Count, P], Scalar]) -> Callable[P, Schedule]:
    """Wrap `fn(xp, step, *params)` into `fn(*params) -> Schedule` and bind default values."""
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def make(*args: P.args, **kwargs: P.kwargs) -> Schedule:
        bound = sig.bind(None, None, *args, **kwargs)
        bound.apply_defaults()
        return Schedule(fn, tuple(bound.arguments.items())[2:])

    return make


@schedule
def constant(xp: types.ModuleType, step: Count, value: float) -> Scalar:
    """Return `value` at each step."""
    return xp.float32(value)


@schedule
def linear(xp: types.ModuleType, step: Count, *, start: float, end: float, steps: int) -> Scalar:
    """Ramp linearly from `start` at step 0 to `end` at `steps`, then hold `end`."""
    assert steps >= 0, f"steps must be >= 0, got {steps}"
    return xp.float32(end if steps == 0 else start + xp.clip(xp.asarray(step, float) / steps, 0.0, 1.0) * (end - start))


@schedule
def warmup_cosine(xp: types.ModuleType, step: Count, *, peak: float, warmup: int, steps: int, end: float = 0.0) -> Scalar:
    """Warm up linearly to `peak` over `warmup` steps, then decay by half-cosine to `end` at `steps`."""
    assert warmup >= 0 and steps >= 0, f"warmup ({warmup}) and steps ({steps}) must be >= 0"
    step = xp.asarray(step, float)
    cosine = end + 0.5 * (peak - end) * (1.0 + xp.cos(xp.pi * xp.clip((step - warmup) / max(steps - warmup, 1), 0.0, 1.0)))
    return xp.float32(xp.where(step < warmup, peak * step / max(warmup, 1), xp.where(step < steps, cosine, end)))


@schedule
def wsd(xp: types.ModuleType, step: Count, *, peak: float, warmup: int, steps: int, decay: int, end: float = 0.0) -> Scalar:
    """Warm up linearly to `peak`, hold `peak`, then decay linearly to `end` over the last `decay` steps."""
    assert warmup >= 0 and steps >= 0 and decay >= 0, f"warmup ({warmup}), steps ({steps}), and decay ({decay}) must be >= 0"
    step = xp.asarray(step, float)
    linear_decay = peak + xp.clip((step - (steps - decay)) / max(decay, 1), 0.0, 1.0) * (end - peak)
    return xp.float32(xp.where(step < warmup, peak * step / max(warmup, 1), xp.where(step < steps, linear_decay, end)))


def _layers(var: module.Variable) -> int:
    return next((idx for idx, axis in enumerate(var.axes) if axis != "layers"), len(var.axes))


def _orthogonalize(inputs: list[tuple[jt.Float[jt.Array, "*stack m n"], int]], steps: int, dtype: jt.DTypeLike, chunk: int | None) -> list[jt.Float[jt.Array, "*stack m n"]]:
    """Orthogonalize `(array, lead)` tensors over their trailing matrix axes, coalescing all-to-all by mesh axis."""
    assert steps >= 1 and (chunk is None or chunk >= 1), f"invalid steps={steps}, chunk={chunk}"

    def exchange(
        groups: list[Any], mat_axes: list[tuple[tuple[str, ...], tuple[str, ...], bool]], order: tuple[str, ...], up: bool, pads: list[tuple[int, int]] | None = None
    ) -> list[jt.Float[jt.Array, "batch m n"]]:
        if not order:
            if up:
                return [(merged.mT if flip else merged) for sub, (_, _, flip) in zip(groups, mat_axes, strict=True) for merged in (sub[0] if len(sub) == 1 else jnp.concatenate(sub),)]
            return [arr.mT if flip else arr for arr, (_, _, flip) in zip(groups, mat_axes, strict=True)]
        sizes = tuple(jax.lax.axis_size(axis) for axis in order)
        shards, rank = math.prod(sizes), len(order)
        axis_name: Any = order[0] if rank == 1 else order
        plans: list[tuple[tuple[int, int, int], list[int], list[int], tuple[int, ...], tuple[int, ...], bool]] = []
        for idx, (item, (row_axes, col_axes, flip)) in enumerate(zip(groups, mat_axes, strict=True)):
            row_idx = [order.index(ax) for ax in row_axes if ax in order]
            col_idx = [order.index(ax) for ax in col_axes if ax in order]
            row_sizes = tuple(sizes[axis_i] for axis_i in row_idx)
            col_sizes = tuple(sizes[axis_i] for axis_i in col_idx)
            if up:
                padded_b = sum(arr.shape[0] for arr in item) + (sum(pads[idx]) if pads is not None else 0)
                local = (padded_b // shards, item[0].shape[1], item[0].shape[2])
            elif flip:
                local = (item.shape[0], item.shape[2] // math.prod(row_sizes), item.shape[1] // math.prod(col_sizes))
            else:
                local = (item.shape[0], item.shape[1] // math.prod(row_sizes), item.shape[2] // math.prod(col_sizes))
            plans.append((local, row_idx, col_idx, row_sizes, col_sizes, flip))
        can_tile = all(local[1] % 8 == 0 and local[2] % 128 == 0 for local, _, _, _, _, _ in plans)
        tile = (8, 128) if can_tile else ()
        m_pos = (rank + 1, rank + 3) if can_tile else (rank + 1,)
        n_pos = (rank + 2, rank + 4) if can_tile else (rank + 2,)
        perms = [(rank, *col_idx, *n_pos, *row_idx, *m_pos) if flip else (rank, *row_idx, *m_pos, *col_idx, *n_pos) for _, row_idx, col_idx, _, _, flip in plans]
        if up:
            flats = []
            for idx, (sub, ((_, m, n), _, _, _, _, _)) in enumerate(zip(groups, plans, strict=True)):
                pad = pads[idx] if pads is not None else (0, 0)
                tiled = [
                    jnp.transpose(arr.reshape(arr.shape[0], m // 8, 8, n // 128, 128), (0, 1, 3, 2, 4)).reshape(arr.shape[0], -1, 8, 128) if can_tile else arr.reshape(arr.shape[0], -1) for arr in sub
                ]
                cat = tiled[0] if len(tiled) == 1 else jnp.concatenate(tiled, axis=0)
                if any(pad):
                    cat = jnp.pad(cat, (pad, *((0, 0),) * (cat.ndim - 1)))
                flats.append(cat.reshape(shards, -1, *tile))
        else:
            flats = []
            for arr, ((b, m, n), _, _, row_sizes, col_sizes, flip), perm in zip(groups, plans, perms, strict=True):
                m_dims = (m // 8, 8) if can_tile else (m,)
                n_dims = (n // 128, 128) if can_tile else (n,)
                mat_shape = (b, *col_sizes, *n_dims, *row_sizes, *m_dims) if flip else (b, *row_sizes, *m_dims, *col_sizes, *n_dims)
                inv = tuple(perm.index(axis_i) for axis_i in range(len(perm)))
                flats.append(jnp.transpose(arr.reshape(mat_shape), inv).reshape(shards, -1, *tile))
        exchanged = jax.lax.all_to_all(flats[0] if len(flats) == 1 else jnp.concatenate(flats, axis=1), axis_name, split_axis=0, concat_axis=0, tiled=False)
        parts = [exchanged] if len(flats) == 1 else jax.lax.split(exchanged, [flat.shape[1] for flat in flats], axis=1)
        if not up:
            return [
                (jnp.transpose(part.reshape(shards * b, m // 8, n // 128, 8, 128), (0, 1, 3, 2, 4)) if can_tile else part).reshape(shards * b, m, n)
                for part, ((b, m, n), _, _, _, _, _) in zip(parts, plans, strict=True)
            ]
        out_parts = []
        for part, ((b, m, n), _, _, row_sizes, col_sizes, flip), perm in zip(parts, plans, perms, strict=True):
            shard_shape = (*sizes, b, m // 8, n // 128, 8, 128) if can_tile else (*sizes, b, m, n)
            out_shape = (b, n * math.prod(col_sizes), m * math.prod(row_sizes)) if flip else (b, m * math.prod(row_sizes), n * math.prod(col_sizes))
            out_parts.append(jnp.transpose(part.reshape(shard_shape), perm).reshape(out_shape))
        return out_parts

    def iterate(x: jt.Float[jt.Array, "batch m n"]) -> jt.Float[jt.Array, "batch m n"]:
        def step(_: jt.Int32[jt.Array, ""], mat: jt.Float[jt.Array, "*batch m n"]) -> jt.Float[jt.Array, "*batch m n"]:
            gram = mat @ mat.mT
            poly = (-4.7750 * jnp.float32(gram) + 2.0315 * jnp.matmul(gram, gram.mT, preferred_element_type=jnp.float32)).astype(dtype)
            return (3.4445 * jnp.float32(mat) + jnp.matmul(poly, mat, preferred_element_type=jnp.float32)).astype(dtype)

        def loop(mat: jt.Float[jt.Array, "*batch m n"]) -> jt.Float[jt.Array, "*batch m n"]:
            norm = jnp.sqrt(jnp.sum(jnp.square(mat.astype(jnp.float32)), axis=(-2, -1), keepdims=True)) + 1e-7
            return jax.lax.fori_loop(0, steps, step, (mat / norm).astype(dtype))

        if x.shape[0] == 1:
            return loop(x[0])[None]
        if chunk is None or x.shape[0] <= chunk:
            return loop(x)
        return jax.lax.map(loop, x, batch_size=None if chunk == 1 else chunk)

    by_mesh: dict[tuple[tuple[str, ...], tuple[str, ...]], list[Any]] = {}
    out: list[Any] = [None] * len(inputs)
    for idx, (arr, lead) in enumerate(inputs):
        assert 0 <= lead <= arr.ndim - 2, f"lead ({lead}) leaves fewer than 2 matrix axes for shape {arr.shape}"
        spec = jax.typeof(arr).sharding.spec
        partitions = spec.partitions + (None,) * (arr.ndim - len(spec.partitions))
        perm = (*sorted(range(lead), key=lambda axis: not partitions[axis]), *sorted(range(lead, arr.ndim - 1), key=lambda axis: not partitions[axis]), arr.ndim - 1)
        inv_perm = tuple(perm.index(axis) for axis in range(arr.ndim)) if perm != tuple(range(arr.ndim)) else None
        if inv_perm is not None:
            arr, spec = jnp.transpose(arr, perm), jax.P(*(partitions[axis] for axis in perm))
        b_axes, rows, cols = (tuple(jax.tree.leaves(spec.partitions[sl])) for sl in (slice(lead), slice(lead, arr.ndim - 1), slice(arr.ndim - 1, None)))
        is_3d = lead == 1 and arr.ndim == 3
        mat = arr if is_3d else jnp.reshape(arr, (-1, math.prod(arr.shape[lead:-1]), arr.shape[-1]), out_sharding=jax.P(b_axes or None, rows or None, cols or None))
        orig_shape, orig_spec = (None, None) if is_3d else (arr.shape, spec)
        flip = mat.shape[1] > mat.shape[2] or (mat.shape[1] == mat.shape[2] and rows < cols)
        work_shape = (mat.shape[2], mat.shape[1]) if flip else (mat.shape[1], mat.shape[2])
        work_rows, work_cols = (cols, rows) if flip else (rows, cols)
        raw_order = tuple(sorted((*rows, *cols)))
        by_mesh.setdefault((b_axes, raw_order), []).append(((work_shape, work_rows, work_cols), idx, mat.astype(dtype), rows, cols, flip, orig_shape, orig_spec, inv_perm))

    for (b_axes, raw_order), entries in by_mesh.items():
        shards_total = sharding.axis_size(jax.P(*raw_order)) if raw_order else 1
        entries.sort(key=lambda entry: entry[0])
        subgroups, specs, mat_axes, shape_ranges = list[list[Any]](), list[list[jax.P]](), list[tuple[tuple[str, ...], tuple[str, ...], bool]](), list[tuple[int, int]]()
        for _, shape_iter in itertools.groupby(entries, key=lambda entry: entry[0][0]):
            shape_start = len(subgroups)
            for (_, work_rows, work_cols), sub_iter in itertools.groupby(shape_iter, key=lambda entry: entry[0]):
                sub = list(sub_iter)
                flips = [entry for entry in sub if entry[5]]
                plain = [entry for entry in sub if not entry[5]]
                flip_count, plain_count = sum(entry[2].shape[0] for entry in flips), sum(entry[2].shape[0] for entry in plain)
                can_fuse = not flips or not plain or math.ceil(flip_count / shards_total) + math.ceil(plain_count / shards_total) == math.ceil((flip_count + plain_count) / shards_total)
                if can_fuse:
                    for part_sub in (plain, flips):
                        if part_sub:
                            rows, cols, flip = part_sub[0][3], part_sub[0][4], part_sub[0][5]
                            chunks = [[entry] for entry in part_sub] if all(entry[2].shape[0] % shards_total == 0 for entry in part_sub) else [part_sub]
                            for chunk_sub in chunks:
                                subgroups.append([(entry[0], entry[1], entry[2], False, entry[6], entry[7], entry[8]) for entry in chunk_sub])
                                specs.append([jax.P(b_axes or None, rows or None, cols or None)] * len(chunk_sub))
                                mat_axes.append((rows, cols, flip))
                else:
                    subgroups.append([(entry[0], entry[1], entry[2].mT if entry[5] else entry[2], entry[5], entry[6], entry[7], entry[8]) for entry in sub])
                    specs.append([jax.P(b_axes or None, work_rows or None, work_cols or None)] * len(sub))
                    mat_axes.append((work_rows, work_cols, False))
            shape_ranges.append((shape_start, len(subgroups)))

        _, dom_rows, dom_cols = max((sub[0][0] for sub in subgroups), key=lambda key: key[0][0] * key[0][1])
        pref_order = (*dom_cols, *dom_rows)

        def run(xs: list[list[jt.Float[jt.Array, "batch m n"]]]) -> list[list[jt.Float[jt.Array, "batch m n"]]]:
            order = tuple(axis for axis in pref_order if jax.lax.axis_size(axis) > 1)
            shards_n = math.prod(jax.lax.axis_size(axis) for axis in order)
            done: list[Any] = [None] * len(xs)
            spans: list[tuple[int, int]] = [(0, 0)] * len(xs)
            coal_idx, coal_pads, coal_ranges = list[int](), list[tuple[int, int]](), list[tuple[int, int, bool]]()
            for start, end in shape_ranges:
                counts = [sum(x.shape[0] for x in sub) for sub in xs[start:end]]
                is_disjoint = not b_axes and shards_n > 1 and len(counts) > 1 and sum(math.ceil(n / shards_n) for n in counts) > math.ceil(sum(counts) / shards_n)
                if is_disjoint:
                    total_rows = math.ceil(sum(counts) / shards_n) * shards_n
                    pads = [(off, total_rows - off - count) for off, count in zip(itertools.accumulate(counts[:-1], initial=0), counts, strict=True)]
                else:
                    pads = [(0, -count % shards_n) for count in counts]
                for idx_i, (pad, count) in zip(range(start, end), zip(pads, counts, strict=True), strict=True):
                    spans[idx_i] = (pad[0], count)
                if order and not is_disjoint and all(count >= shards_n and sum(x.nbytes for x in xs[idx_i]) >= 1 << 20 for idx_i, count in zip(range(start, end), counts, strict=True)):
                    for idx_i, pad in zip(range(start, end), pads, strict=True):
                        gathered_one = exchange([xs[idx_i]], [mat_axes[idx_i]], order, True, [pad])[0]
                        done[idx_i] = exchange([iterate(gathered_one)], [mat_axes[idx_i]], order, False)[0]
                else:
                    coal_start = len(coal_idx)
                    coal_idx.extend(range(start, end))
                    coal_pads.extend(pads)
                    coal_ranges.append((coal_start, len(coal_idx), is_disjoint))
            if coal_idx:
                coal_axes = [mat_axes[idx_i] for idx_i in coal_idx]
                gathered = exchange([xs[idx_i] for idx_i in coal_idx], coal_axes, order, True, coal_pads)
                ortho: list[jt.Float[jt.Array, "batch m n"]] = []
                for c_start, c_end, is_disjoint in coal_ranges:
                    shards = gathered[c_start:c_end]
                    done_batch = iterate(functools.reduce(jnp.add, shards) if is_disjoint else jnp.concatenate(shards))
                    ortho.extend([done_batch] * len(shards) if is_disjoint else jax.lax.split(done_batch, [shard.shape[0] for shard in shards]))
                for idx_i, res in zip(coal_idx, exchange(ortho, coal_axes, order, False), strict=True):
                    done[idx_i] = res
            trimmed = [res[off : off + count] for (off, count), res in zip(spans, done, strict=True)]
            return [[res] if len(sub) == 1 else list(jax.lax.split(res, [x.shape[0] for x in sub])) for sub, res in zip(xs, trimmed, strict=True)]

        nested = [[entry[2] for entry in sub] for sub in subgroups]
        results = jax.shard_map(run, in_specs=(specs,), out_specs=specs, check_vma=False)(nested) if b_axes or raw_order else run(nested)
        for sub, parts in zip(subgroups, results, strict=True):
            for (_, out_idx, _, post_flip, orig_shape, orig_spec, inv_perm), part in zip(sub, parts, strict=True):
                part = part.mT if post_flip else part
                part = jnp.reshape(part, orig_shape, out_sharding=orig_spec) if orig_shape is not None else part
                out[out_idx] = jnp.transpose(part, inv_perm) if inv_perm is not None else part
    assert all(item is not None for item in out)
    return out


@jax.named_scope("newton_schulz")
def newton_schulz(grad: jt.Float[jt.Array, "*stack m n"], steps: int, *, dtype: jt.DTypeLike = jnp.float32, chunk: int | None = 1) -> jt.Float[jt.Array, "*stack m n"]:
    """Return the approximate polar factor `U V^T` of `grad` over its last two axes with quintic Newton-Schulz."""
    x = jnp.reshape(grad, (1, 1, -1)) if grad.ndim < 2 else grad
    return jnp.reshape(_orthogonalize([(x, x.ndim - 2)], steps, dtype, chunk)[0], grad.shape).astype(grad.dtype)


def accumulate[M, B, T](f: Callable[..., T], steps: int, weight: Callable[[B], jt.Real[jt.Array, ""]] | None = None) -> Callable[..., T]:
    """Run `f(model, microbatch[, key])` across `steps` strided microbatches in `lax.scan` and return the weighted mean."""
    if steps < 1:
        raise ValueError(f"steps must be at least 1, got {steps}")

    def run(model: M, batch: B, key: jt.Key[jt.Array, ""] | None = None) -> T:
        float0 = jax.dtypes.float0
        call = (lambda microbatch, _: f(model, microbatch)) if key is None else lambda microbatch, subkey: f(model, microbatch, subkey)
        if steps == 1 and weight is None:
            out = call(batch, None if key is None else jax.random.fold_in(key, jnp.int32(0)))
            return jax.tree.map(lambda leaf: leaf if leaf.dtype == float0 or jnp.issubdtype(leaf.dtype, jnp.inexact) else leaf.astype(jnp.float32), out)
        assert all(x.ndim >= 1 and x.shape[0] % steps == 0 for x in jax.tree.leaves(batch)), f"batch dims must be divisible by steps ({steps})"

        def split_batch(x: jt.Array) -> jt.Array:
            parts = jax.typeof(x).sharding.spec.partitions
            batch_axis = sharding.spec(("activation_batch",), shape=(x.shape[0] // steps,))[0]
            return jnp.swapaxes(jnp.reshape(x, (-1, steps, *x.shape[1:]), out_sharding=jax.P(batch_axis, None, *parts[1:])), 0, 1)

        microbatches = jax.tree.map(split_batch, batch)
        weights = jax.vmap(weight)(microbatches).astype(jnp.float32) if weight is not None else None
        if weights is not None:
            total_weight = jnp.sum(weights)
            weights = jnp.where(total_weight > 0, weights / total_weight, 0.0)
        shapes = jax.eval_shape(lambda data, subkey: call(jax.tree.map(lambda x: x[0], data), subkey), microbatches, key)
        init = jax.tree.map(lambda out: np.zeros(out.shape, out.dtype) if out.dtype == float0 else jnp.zeros(out.shape, jnp.promote_types(out.dtype, jnp.float32), out_sharding=out.sharding), shapes)

        def step(acc: T, item: tuple[B, Any, Any]) -> tuple[T, None]:
            microbatch, weight_i, subkey = item

            def add(prev: Any, val: Any) -> Any:
                if prev.dtype == float0:
                    return prev
                cast = val.astype(prev.dtype)
                return prev + (cast if weight_i is None else weight_i * cast)

            return jax.tree.map(add, acc, call(microbatch, subkey)), None

        total, _ = jax.lax.scan(step, init, (microbatches, weights, None if key is None else jax.vmap(jax.random.fold_in, in_axes=(None, 0))(key, jnp.arange(steps, dtype=jnp.int32))))
        if weights is None:
            total = jax.tree.map(lambda val: val if val.dtype == float0 else val / steps, total)
        return jax.tree.map(lambda val, spec: val if val.dtype == float0 or not jnp.issubdtype(spec.dtype, jnp.inexact) else val.astype(spec.dtype), total, shapes)

    return run


@jax.named_scope("grad_norm")
def grad_norm(grads: jt.PyTree) -> jt.Float32[jt.Array, ""]:
    """Return the global float32 L2 norm of all floating leaves in `grads`."""
    sums: dict[frozenset[str], jt.Float32[jt.Array, ""]] = {}
    for grad in (leaf for leaf in jax.tree.leaves(grads) if jnp.issubdtype(leaf.dtype, jnp.inexact)):
        red = frozenset(jax.tree.leaves(jax.typeof(grad).sharding.spec.partitions))
        local = jax.lax.reduce_sum(jnp.square(jnp.float32(grad)), tuple(range(grad.ndim)), out_sharding=jax.P(unreduced=set(red)))
        sums[red] = local if red not in sums else sums[red] + local
    return jnp.sqrt(sum((jax.reshard(total, jax.P()) if red else total for red, total in sums.items()), jnp.float32(0.0)))


class Rule(module.Module):
    """Apply an optimizer update `p - lr * (u + wd * p)` to Variables matched by `wrt`."""

    lr: Schedule = jax.tree.static()
    wrt: module.Filter = jax.tree.static(kw_only=True)
    wd: float = jax.tree.static(default=0.0, kw_only=True)
    mu_dtype: jt.DTypeLike = jax.tree.static(default=jnp.float32, kw_only=True)

    def init(self, params: jt.PyTree) -> jt.PyTree:
        return jax.tree.map(lambda x: jnp.zeros_like(x, dtype=self.mu_dtype), params)

    def direction(self, grads: jt.PyTree, state: jt.PyTree, step: Count) -> tuple[jt.PyTree, jt.PyTree]:
        raise NotImplementedError

    def apply(self, params: jt.PyTree, grads: jt.PyTree, state: jt.PyTree, step: Count, position: Count | Scalar) -> tuple[jt.PyTree, jt.PyTree]:
        assert self.wd >= 0.0, f"wd must be >= 0, got {self.wd}"
        with jax.named_scope(type(self).__name__):
            lr = self.lr(position)
            updates, state = self.direction(grads, state, step)
            decay = 1.0 - lr * self.wd if self.wd else None
            return jax.tree.map(lambda p, u: ((p.astype(jnp.float32) if decay is None else decay * p.astype(jnp.float32)) - lr * u.astype(jnp.float32)).astype(p.dtype), params, updates), state


class SGD(Rule):
    """Run SGD with optional Nesterov momentum."""

    momentum: float = jax.tree.static(default=0.9, kw_only=True)
    nesterov: bool = jax.tree.static(default=False, kw_only=True)

    def init(self, params: jt.PyTree) -> jt.PyTree:
        assert self.momentum >= 0.0, f"momentum must be >= 0, got {self.momentum}"
        return super().init(params) if self.momentum else ()

    def direction(self, grads: jt.PyTree, state: jt.PyTree, step: Count) -> tuple[jt.PyTree, jt.PyTree]:
        if not self.momentum:
            return grads, state
        state = jax.tree.map(lambda buf, grad: (self.momentum * buf.astype(jnp.float32) + grad.astype(jnp.float32)).astype(buf.dtype), state, grads)
        return jax.tree.map(lambda grad, buf: grad.astype(jnp.float32) + self.momentum * buf.astype(jnp.float32), grads, state) if self.nesterov else state, state


class AdamW(Rule):
    """Run AdamW (Kingma & Ba, 2015) with decoupled weight decay."""

    b1: float = jax.tree.static(default=0.9, kw_only=True)
    b2: float = jax.tree.static(default=0.999, kw_only=True)
    eps: float = jax.tree.static(default=1e-8, kw_only=True)

    def init(self, params: jt.PyTree) -> tuple[jt.PyTree, jt.PyTree]:
        assert 0.0 <= self.b1 < 1.0 and 0.0 <= self.b2 < 1.0 and self.eps > 0.0, f"invalid AdamW hyperparameters: b1={self.b1}, b2={self.b2}, eps={self.eps}"
        return super().init(params), jax.tree.map(lambda x: jnp.zeros_like(x, dtype=jnp.float32), params)

    def direction(self, grads: jt.PyTree, state: jt.PyTree, step: Count) -> tuple[jt.PyTree, jt.PyTree]:
        step_num = jnp.float32(step + 1)
        bc1, bc2 = 1.0 - self.b1**step_num, jnp.sqrt(1.0 - self.b2**step_num)
        step_size, eps = bc2 / bc1, self.eps * bc2
        m = jax.tree.map(lambda m, grad: (self.b1 * m.astype(jnp.float32) + (1.0 - self.b1) * grad.astype(jnp.float32)).astype(m.dtype), state[0], grads)
        v = jax.tree.map(lambda v, grad: self.b2 * v + (1.0 - self.b2) * jnp.square(grad.astype(jnp.float32)), state[1], grads)
        return jax.tree.map(lambda m, v: step_size * m.astype(jnp.float32) / (jnp.sqrt(v) + eps), m, v), (m, v)


def spectral_scale(fan_in: int, fan_out: int) -> float:
    """Return `sqrt(max(1, fan_out / fan_in))` (Jordan et al., 2024)."""
    return max(1.0, fan_out / fan_in) ** 0.5


@dataclasses.dataclass(frozen=True)
class ConsistentRMS:
    """Scale Muon updates to root-mean-square `rms`: `rms * sqrt(max(fan_in, fan_out))` (Liu et al., 2025)."""

    rms: float

    def __call__(self, fan_in: int, fan_out: int) -> float:
        return self.rms * max(fan_in, fan_out) ** 0.5


class Muon(Rule):
    """Run orthogonalized Nesterov momentum via Newton-Schulz (Jordan et al., 2024)."""

    momentum: float = jax.tree.static(default=0.95, kw_only=True)
    ns_steps: int = jax.tree.static(default=5, kw_only=True)
    dtype: jt.DTypeLike = jax.tree.static(default=jnp.float32, kw_only=True)
    chunk: int | None = jax.tree.static(default=1, kw_only=True)
    lr_scale: Callable[[int, int], float] = jax.tree.static(default=spectral_scale, kw_only=True)
    bias_correction: bool = jax.tree.static(default=False, kw_only=True)

    def init(self, params: jt.PyTree) -> jt.PyTree:
        assert self.ns_steps >= 1 and (self.chunk is None or self.chunk >= 1), f"invalid Muon ns_steps={self.ns_steps}, chunk={self.chunk}"
        assert self.momentum >= 0.0 and (not self.bias_correction or self.momentum < 1.0), f"invalid Muon momentum={self.momentum}"
        bad = [jax.tree_util.keystr(k, simple=True, separator="/") for k, v in jax.tree.leaves_with_path(params, is_leaf=lambda x: isinstance(x, module.Variable)) if v.value.ndim - _layers(v) < 2]
        if bad:
            raise ValueError(f"Muon orthogonalizes matrices, and its wrt picks the vectors {bad}: list a rule for them, such as jm.AdamW, before it")
        return super().init(params)

    def direction(self, grads: jt.PyTree, state: jt.PyTree, step: Count) -> tuple[jt.PyTree, jt.PyTree]:
        mu = self.momentum
        grad_vars, treedef = jax.tree.flatten(grads, is_leaf=lambda x: isinstance(x, module.Variable))
        buffers, buf_def = jax.tree.flatten(state)
        one_minus_mu, grad_scale, buf_scale = None, None, mu
        if self.bias_correction:
            step_num = jnp.float32(step + 1)
            one_minus_mu = 1.0 - mu
            grad_scale = (1.0 - mu) / (1.0 - mu**step_num)
            buf_scale = mu / (1.0 - mu ** (step_num + 1))
        next_buffers, items, scales = list[jt.Array](), list[tuple[jt.Array, int]](), list[float]()
        for grad_var, buf in zip(grad_vars, buffers, strict=True):
            grad = grad_var.value.astype(jnp.float32)
            next_buf = (mu * buf.astype(jnp.float32) + (grad if one_minus_mu is None else one_minus_mu * grad)).astype(buf.dtype)
            next_buffers.append(next_buf)
            arr = ((grad if grad_scale is None else grad_scale * grad) + buf_scale * next_buf.astype(jnp.float32)).astype(self.dtype)
            lead = _layers(grad_var)
            items.append((arr, lead))
            fan_in, fan_out = (arr.shape[-1], arr.shape[-2]) if arr.ndim - lead == 2 else (math.prod(arr.shape[lead:-1]), arr.shape[-1])
            scales.append(self.lr_scale(fan_in, fan_out))
        ortho = _orthogonalize(items, self.ns_steps, self.dtype, self.chunk)
        updates = treedef.unflatten(grad_var.replace(value=jnp.float32(jax.lax.optimization_barrier(ortho_arr)) * scale) for grad_var, ortho_arr, scale in zip(grad_vars, ortho, scales, strict=True))
        return updates, buf_def.unflatten(next_buffers)


class Hyperball(module.Module):
    """Wrap `rule` (with `wd=0`) to keep each Variable slice at its initial L2 norm (Wen et al., 2026)."""

    rule: Rule

    @property
    def wrt(self) -> module.Filter:
        return self.rule.wrt

    def init(self, params: jt.PyTree) -> tuple[jt.PyTree, jt.PyTree]:
        if self.rule.wd:
            raise ValueError("Hyperball holds each norm in place of weight decay: give its rule wd=0")

        def radius(var: module.Variable) -> module.Variable:
            axes = tuple(range(_layers(var), var.value.ndim))
            return var.replace(value=jnp.sqrt(jnp.sum(jnp.square(jnp.float32(var.value)), axis=axes, keepdims=True)))

        return self.rule.init(params), jax.tree.map(radius, params, is_leaf=lambda x: isinstance(x, module.Variable))

    def apply(self, params: jt.PyTree, grads: jt.PyTree, state: jt.PyTree, step: Count, position: Count | Scalar) -> tuple[jt.PyTree, jt.PyTree]:
        with jax.named_scope(f"Hyperball({type(self.rule).__name__})"):
            lr = self.rule.lr(position)
            updates, inner = self.rule.direction(grads, state[0], step)
            param_vars, treedef = jax.tree.flatten(params, is_leaf=lambda x: isinstance(x, module.Variable))
            update_vars, u_def = jax.tree.flatten(updates, is_leaf=lambda x: isinstance(x, module.Variable))
            radius_vars, r_def = jax.tree.flatten(state[1], is_leaf=lambda x: isinstance(x, module.Variable))
            assert u_def == treedef and r_def == treedef, "Hyperball params, updates, and radii must share PyTree structure"
            assert all(p.value.shape == u.value.shape for p, u in zip(param_vars, update_vars, strict=True)), "Hyperball param and update shapes must match"
            p_vals = [v.value.astype(jnp.float32) for v in param_vars]
            u_vals = [v.value.astype(jnp.float32) for v in update_vars]
            radii = [v.value for v in radius_vars]
            leads = [_layers(v) for v in param_vars]

            def norm_sq_all(arrays: list[jt.Array]) -> list[jt.Array]:
                grouped: dict[tuple[tuple[Any, ...], tuple[int, ...], frozenset[str]], list[tuple[int, jt.Array, tuple[int, ...]]]] = {}
                out: list[Any] = [None] * len(arrays)
                for idx, (arr, lead) in enumerate(zip(arrays, leads, strict=True)):
                    parts = jax.typeof(arr).sharding.spec.partitions
                    keep, red = parts[:lead], frozenset(jax.tree.leaves(parts[lead:]))
                    local = jax.lax.reduce_sum(arr * arr, tuple(range(lead, arr.ndim)), out_sharding=jax.P(*keep, unreduced=set(red)))
                    bcast = (*arr.shape[:lead], *(1,) * (arr.ndim - lead))
                    if red:
                        sharded = keep if any(keep) else ()
                        grouped.setdefault((sharded, local.shape[: len(sharded)], red), []).append((idx, local, bcast))
                    else:
                        out[idx] = local.reshape(bcast)
                for (keep, lead_shape, _), items in grouped.items():
                    axis = len(keep)
                    flats = [local.reshape(*lead_shape, -1) for _, local, _ in items]
                    reduced = jax.reshard(flats[0] if len(flats) == 1 else jax.lax.concatenate(flats, dimension=axis), jax.P(*keep, None))
                    parts = [reduced] if len(flats) == 1 else jax.lax.split(reduced, [flat.shape[axis] for flat in flats], axis=axis)
                    for (idx, _, bcast), part in zip(items, parts, strict=True):
                        out[idx] = part.reshape(bcast)
                assert all(item is not None for item in out)
                return out

            def ratio(num: jt.Array, norm_sq: jt.Array, zero: jt.Array) -> jt.Array:
                return jnp.where(zero, 0.0, num / jnp.sqrt(jnp.where(zero, 1.0, norm_sq)))

            u_sqs = norm_sq_all(u_vals)
            zero_us = [u_sq == 0.0 for u_sq in u_sqs]
            q_vals = [jnp.where(zero_u, p, p - ratio(lr * r, u_sq, zero_u) * u) for p, u, r, u_sq, zero_u in zip(p_vals, u_vals, radii, u_sqs, zero_us, strict=True)]
            q_sqs = norm_sq_all(q_vals)
            next_vars = [
                var.replace(value=jnp.where(zero_u, p, ratio(r, q_sq, q_sq == 0.0) * q).astype(var.value.dtype))
                for var, r, p, zero_u, q, q_sq in zip(param_vars, radii, p_vals, zero_us, q_vals, q_sqs, strict=True)
            ]
            return treedef.unflatten(next_vars), (inner, state[1])


class Frozen(module.Module):
    """Keep Variables matched by `wrt` unchanged. List this rule before broader rules."""

    wrt: module.Filter = jax.tree.static(kw_only=True)

    def init(self, params: jt.PyTree) -> tuple[()]:
        return ()

    def apply(self, params: jt.PyTree, grads: jt.PyTree, state: tuple[()], step: Count, position: Count | Scalar) -> tuple[jt.PyTree, tuple[()]]:
        return params, state


class Optimizer[M](module.Module):
    """Hold train state `(model, step, state, rules)`. Send each Variable to the first rule whose `wrt` matches it."""

    model: M
    step: jt.Int32[jt.Array, ""]
    state: tuple[jt.PyTree, ...]
    rules: tuple[Rule | Hyperball | Frozen, ...]

    def __init__(self, model: M, *rules: Rule | Hyperball | Frozen) -> None:
        *parts, rest = module.split(model, *(rule.wrt for rule in rules))
        idle = [f"{type(rule).__name__}(wrt={rule.wrt!r})" for rule, part in zip(rules, parts, strict=True) if isinstance(rule.wrt, str) and not jax.tree.leaves(part)]
        if idle:
            raise ValueError(f"{', '.join(idle)} picks no Param")
        bad = [jax.tree_util.keystr(k, simple=True, separator="/") for k, v in jax.tree.leaves_with_path(rest, is_leaf=lambda x: isinstance(x, module.Variable)) if isinstance(v, module.Param)]
        if bad:
            raise ValueError(f"no rule picks the Params {bad}: give them a rule, or keep them as they are with jm.Frozen")
        self.model, self.rules = model, rules
        self.step, self.state = jnp.zeros((), jnp.int32, out_sharding=jax.P()), tuple(rule.init(part) for rule, part in zip(rules, parts, strict=True))

    @jax.named_scope("Optimizer.update")
    def update(self, grads: M, model: M | None = None, *, position: Count | Scalar | None = None) -> Self:
        """Step each rule on `model` (default `self.model`) with schedules evaluated at `position` (default `self.step`)."""
        filters = tuple(rule.wrt for rule in self.rules)
        *parts, rest = module.split(self.model if model is None else model, *filters)
        *grad_parts, _ = module.split(grads, *filters)
        eval_step = self.step if position is None else position
        out = [rule.apply(part, grad, rule_state, self.step, eval_step) for rule, part, grad, rule_state in zip(self.rules, parts, grad_parts, self.state, strict=True)]
        return self.replace(model=module.merge(rest, *(part for part, _ in out)), step=self.step + 1, state=tuple(rule_state for _, rule_state in out))

    @jax.named_scope("Optimizer.grad_norm")
    def grad_norm(self, grads: M) -> jt.Float32[jt.Array, ""]:
        """Return the global float32 L2 norm of gradients for non-Frozen Variables."""
        *grad_parts, _ = module.split(grads, *(rule.wrt for rule in self.rules))
        return grad_norm([part for rule, part in zip(self.rules, grad_parts, strict=True) if not isinstance(rule, Frozen)])

    @jax.named_scope("Optimizer.clip")
    def clip(self, grads: M, max_norm: float) -> M:
        """Scale floating gradients so `self.grad_norm(grads) <= max_norm`."""
        if not max_norm >= 0:
            raise ValueError(f"max_norm must be non-negative, got {max_norm}")
        total_norm = self.grad_norm(grads)
        scale = jnp.minimum(1.0, max_norm / jnp.where(total_norm == 0.0, 1.0, total_norm))
        return jax.tree.map(lambda grad: (grad * scale).astype(grad.dtype) if jnp.issubdtype(grad.dtype, jnp.inexact) else grad, grads)


class EMA[M](module.Module):
    """Track an exponential moving average of model Params in float32 and copy non-Param leaves."""

    model: M
    step: jt.Int32[jt.Array, ""]
    decay: Schedule = jax.tree.static()

    def __init__(self, model: M, decay: Schedule) -> None:
        self.model, self.step, self.decay = jax.tree.map(jnp.copy, model), jnp.zeros((), jnp.int32, out_sharding=jax.P()), decay

    @jax.named_scope("EMA.update")
    def update(self, model: M, *, position: Count | Scalar | None = None) -> Self:
        """Blend `model` Params into `self.model` with `decay(position)` and copy non-Param leaves."""
        decay = self.decay(self.step if position is None else position)

        def blend(ema_var: Any, src_var: Any) -> Any:
            if isinstance(src_var, module.Param):
                return ema_var.replace(value=(decay * jnp.float32(ema_var.value) + (1.0 - decay) * jnp.float32(src_var.value)).astype(ema_var.value.dtype))
            return jax.tree.map(jnp.copy, src_var)

        return self.replace(model=jax.tree.map(blend, self.model, model, is_leaf=lambda x: isinstance(x, module.Variable)), step=self.step + 1)
