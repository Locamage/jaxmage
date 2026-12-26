"""Define optimizers, learning rate schedules, gradient accumulation, and EMA."""

from collections.abc import Callable, Sequence
import dataclasses
import functools
import inspect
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


def _orthogonalize(inputs: Sequence[tuple[jt.Float[jt.Array, "*stack m n"], int]], steps: int, dtype: jt.DTypeLike, chunk: int | None) -> tuple[jt.Float[jt.Array, "*stack m n"], ...]:
    """Orthogonalize `(array, lead)` tensors over their trailing matrix axes, coalescing all-to-all by mesh axis."""
    assert steps >= 1 and (chunk is None or chunk >= 1), f"invalid steps={steps}, chunk={chunk}"

    def ns(mat: jt.Array) -> jt.Array:
        tall = mat.shape[-2] > mat.shape[-1]

        def step(_: jt.Array, cur: jt.Array) -> jt.Array:
            gram = cur.mT @ cur if tall else cur @ cur.mT
            poly = (-4.7750 * jnp.float32(gram) + 2.0315 * jnp.matmul(gram, gram.mT, preferred_element_type=jnp.float32)).astype(dtype)
            prod = jnp.matmul(cur, poly.mT, preferred_element_type=jnp.float32) if tall else jnp.matmul(poly, cur, preferred_element_type=jnp.float32)
            return (3.4445 * jnp.float32(cur) + prod).astype(dtype)

        norm = jnp.sqrt(jnp.sum(jnp.square(mat.astype(jnp.float32)), axis=(-2, -1), keepdims=True)) + 1e-7
        return jax.lax.fori_loop(0, steps, step, (mat / norm).astype(dtype))

    @functools.partial(jax.jit, inline=False)
    def iterate(x: jt.Array) -> jt.Array:
        if x.ndim == 4:
            shards, batch, rows, cols = x.shape
            if batch == 1:
                return ns(x[:, 0].reshape(shards * rows, cols)).reshape(shards, 1, rows, cols)

            def body(idx: jt.Array, cur: jt.Array) -> jt.Array:
                mat = jax.lax.dynamic_index_in_dim(cur, idx, axis=1, keepdims=False).reshape(shards * rows, cols)
                return jax.lax.dynamic_update_slice_in_dim(cur, ns(mat).reshape(shards, 1, rows, cols), idx, axis=1)

            return jax.lax.fori_loop(0, batch, body, x)
        if x.shape[0] == 1:
            return ns(x[0])[None]
        return ns(x) if chunk is None or x.shape[0] <= chunk else jax.lax.map(ns, x, batch_size=None if chunk == 1 else chunk)

    def roundtrip(items: tuple[jt.Array, ...], mat_axes: Sequence[tuple[tuple[str, ...], tuple[str, ...]]], order: tuple[str, ...]) -> tuple[jt.Array, ...]:
        if not order:
            return tuple(iterate(arr) for arr in items)
        sizes = tuple(jax.lax.axis_size(axis) for axis in order)
        shards, rank, axis_name = math.prod(sizes), len(order), (order[0] if len(order) == 1 else order)
        pads = tuple(-arr.shape[0] % shards for arr in items)
        axis_idxs = tuple((tuple(order.index(ax) for ax in row_axes if ax in order), tuple(order.index(ax) for ax in col_axes if ax in order)) for row_axes, col_axes in mat_axes)
        shapes = tuple(((arr.shape[0] + pad) // shards, arr.shape[1], arr.shape[2]) for arr, pad in zip(items, pads, strict=True))
        single = len(items) == 1
        if single and not axis_idxs[0][1] and axis_idxs[0][0] == tuple(range(rank)) and (chunk == 1 or shapes[0][0] == 1):
            padded = jnp.pad(items[0], ((0, pads[0]), (0, 0), (0, 0))) if pads[0] else items[0]
            gathered = jax.lax.all_to_all(padded.reshape(shards, *shapes[0]), axis_name, split_axis=0, concat_axis=0, tiled=False)
            return (jax.lax.all_to_all(iterate(gathered), axis_name, split_axis=0, concat_axis=0, tiled=False).reshape(-1, shapes[0][1], shapes[0][2])[: items[0].shape[0]],)
        axis_sizes = tuple((tuple(sizes[idx] for idx in row_idx), tuple(sizes[idx] for idx in col_idx)) for row_idx, col_idx in axis_idxs)
        can_tile = (not single or bool(axis_idxs[0][1])) and all(rows % 8 == 0 and cols % 128 == 0 for _, rows, cols in shapes)
        m_pos, n_pos = ((rank + 1, rank + 3), (rank + 2, rank + 4)) if can_tile else ((rank + 1,), (rank + 2,))
        perms = tuple((rank, *row_idx, *m_pos, *col_idx, *n_pos) for row_idx, col_idx in axis_idxs)
        flat_shape = (shards, *shapes[0]) if single and not can_tile else (shards, -1, *((8, 128) if can_tile else ()))

        def send(flats: tuple[jt.Array, ...]) -> tuple[jt.Array, ...]:
            out = jax.lax.all_to_all(flats[0] if single else jnp.concatenate(flats, axis=1), axis_name, split_axis=0, concat_axis=0, tiled=False)
            return (out,) if single else tuple(jax.lax.split(out, tuple(flat.shape[1] for flat in flats), axis=1))

        up_flats = tuple(
            (jnp.transpose(padded.reshape(padded.shape[0], rows // 8, 8, cols // 128, 128), (0, 1, 3, 2, 4)) if can_tile else padded).reshape(flat_shape)
            for arr, (_, rows, cols), pad in zip(items, shapes, pads, strict=True)
            for padded in (jnp.pad(arr, ((0, pad), (0, 0), (0, 0))) if pad else arr,)
        )
        gathered = tuple(
            jnp.transpose(part.reshape((*sizes, batch, rows // 8, cols // 128, 8, 128) if can_tile else (*sizes, batch, rows, cols)), perm).reshape(
                batch, rows * math.prod(row_sizes), cols * math.prod(col_sizes)
            )
            for part, (batch, rows, cols), (row_sizes, col_sizes), perm in zip(send(up_flats), shapes, axis_sizes, perms, strict=True)
        )
        down_flats = tuple(
            jnp.transpose(
                iterate(arr).reshape(batch, *row_sizes, *((rows // 8, 8) if can_tile else (rows,)), *col_sizes, *((cols // 128, 128) if can_tile else (cols,))),
                tuple(perm.index(idx) for idx in range(len(perm))),
            ).reshape(flat_shape)
            for arr, (batch, rows, cols), (row_sizes, col_sizes), perm in zip(gathered, shapes, axis_sizes, perms, strict=True)
        )
        return tuple(
            (jnp.transpose(part.reshape(shards * batch, rows // 8, cols // 128, 8, 128), (0, 1, 3, 2, 4)) if can_tile else part).reshape(shards * batch, rows, cols)[: orig.shape[0]]
            for part, orig, (batch, rows, cols) in zip(send(down_flats), items, shapes, strict=True)
        )

    by_mesh: dict[tuple[tuple[str, ...], tuple[str, ...]], tuple[Any, ...]] = {}
    for idx, (arr, lead) in enumerate(inputs):
        assert 0 <= lead <= arr.ndim - 2, f"lead ({lead}) leaves fewer than 2 matrix axes for shape {arr.shape}"
        spec = jax.typeof(arr).sharding.spec
        parts = spec.partitions + (None,) * (arr.ndim - len(spec.partitions))
        perm = (*sorted(range(lead), key=lambda axis: not parts[axis]), *sorted(range(lead, arr.ndim - 1), key=lambda axis: not parts[axis]), arr.ndim - 1)
        inv_perm = tuple(perm.index(axis) for axis in range(arr.ndim)) if perm != tuple(range(arr.ndim)) else None
        if inv_perm is not None:
            arr, spec = jnp.transpose(arr, perm), jax.P(*(parts[axis] for axis in perm))
        b_axes, rows, cols = (tuple(jax.tree.leaves(spec.partitions[sl])) for sl in (slice(lead), slice(lead, arr.ndim - 1), slice(arr.ndim - 1, None)))
        is_3d = lead == 1 and arr.ndim == 3
        mat = (arr if is_3d else jnp.reshape(arr, (-1, math.prod(arr.shape[lead:-1]), arr.shape[-1]), out_sharding=jax.P(b_axes or None, rows or None, cols or None))).astype(dtype)
        mesh_key = (b_axes, tuple(sorted((*rows, *cols))))
        by_mesh[mesh_key] = (*by_mesh.get(mesh_key, ()), (idx, mat, rows, cols, None if is_3d else (arr.shape, spec), inv_perm))

    results_by_idx: dict[int, jt.Array] = {}
    for (b_axes, raw_order), mesh_entries in by_mesh.items():
        shards_total = sharding.axis_size(jax.P(*raw_order)) if raw_order else 1
        buckets: dict[tuple[tuple[int, int], tuple[str, ...], tuple[str, ...]], tuple[Any, ...]] = {}
        for idx, mat, rows, cols, orig, inv_perm in mesh_entries:
            post_flip = (mat.shape[0] % shards_total != 0) and (mat.shape[1] > mat.shape[2] or (mat.shape[1] == mat.shape[2] and rows < cols))
            if post_flip:
                mat, rows, cols = mat.mT, cols, rows
            key = (mat.shape[1:], rows, cols)
            buckets[key] = (*buckets.get(key, ()), (idx, mat, post_flip, orig, inv_perm))

        items: tuple[tuple[tuple[Any, ...], jt.Array, tuple[tuple[str, ...], tuple[str, ...]], jax.P], ...] = ()
        for (_, rows, cols), sub in buckets.items():
            spec = jax.P(b_axes or None, rows or None, cols or None)
            if not b_axes and len(sub) > 1 and not all(entry[1].shape[0] % shards_total == 0 for entry in sub):
                items += ((sub, jax.lax.concatenate(tuple(entry[1] for entry in sub), dimension=0), (rows, cols), spec),)
            else:
                items += tuple(((entry,), entry[1], (rows, cols), spec) for entry in sub)

        _, _, dom_axes, _ = max(items, key=lambda item: item[1].shape[1] * item[1].shape[2])
        pref_order = (*dom_axes[1], *dom_axes[0])
        item_axes = tuple(axes for _, _, axes, _ in items)

        def run(xs: tuple[jt.Array, ...]) -> tuple[jt.Array, ...]:
            order = tuple(axis for axis in pref_order if jax.lax.axis_size(axis) > 1)
            shards_n = math.prod(jax.lax.axis_size(axis) for axis in order)
            done: dict[int, jt.Array] = {}
            coal_idxs: tuple[int, ...] = ()
            for pos, (arr, axes) in enumerate(zip(xs, item_axes, strict=True)):
                if order and arr.shape[0] >= shards_n and arr.nbytes >= 1 << 20:
                    done[pos] = roundtrip((arr,), (axes,), order)[0]
                else:
                    coal_idxs += (pos,)
            if coal_idxs:
                coal_out = roundtrip(tuple(xs[pos] for pos in coal_idxs), tuple(item_axes[pos] for pos in coal_idxs), order)
                for pos, out_arr in zip(coal_idxs, coal_out, strict=True):
                    done[pos] = out_arr
            return tuple(done[pos] for pos in range(len(xs)))

        arrays = tuple(arr for _, arr, _, _ in items)
        specs = tuple(spec for _, _, _, spec in items)
        results = jax.shard_map(run, in_specs=(specs,), out_specs=specs, check_vma=False)(arrays) if b_axes or raw_order else run(arrays)
        for (entries, *_), merged in zip(items, results, strict=True):
            parts = (merged,) if len(entries) == 1 else tuple(jax.lax.split(merged, tuple(entry[1].shape[0] for entry in entries)))
            for (out_idx, _, post_flip, orig, inv_perm), part in zip(entries, parts, strict=True):
                part = part.mT if post_flip else part
                part = jnp.reshape(part, orig[0], out_sharding=orig[1]) if orig is not None else part
                results_by_idx[out_idx] = jnp.transpose(part, inv_perm) if inv_perm is not None else part
    return tuple(results_by_idx[idx] for idx in range(len(inputs)))


@jax.named_scope("newton_schulz")
def newton_schulz(grad: jt.Float[jt.Array, "*stack m n"], steps: int, *, dtype: jt.DTypeLike = jnp.float32, chunk: int | None = 1) -> jt.Float[jt.Array, "*stack m n"]:
    """Return the approximate polar factor `U V^T` of `grad` over its last two axes with quintic Newton-Schulz."""
    x = jnp.reshape(grad, (1, 1, -1)) if grad.ndim < 2 else grad
    return jnp.reshape(_orthogonalize(((x, x.ndim - 2),), steps, dtype, chunk)[0], grad.shape).astype(grad.dtype)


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


@dataclasses.dataclass(frozen=True)
class Rule:
    """Apply an optimizer update `p - lr * (u + wd * p)` to Variables matched by `wrt`."""

    lr: Schedule
    _: dataclasses.KW_ONLY
    wrt: module.Filter
    wd: float = 0.0
    mu_dtype: jt.DTypeLike = jnp.float32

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


@dataclasses.dataclass(frozen=True, kw_only=True)
class SGD(Rule):
    """Run SGD with optional Nesterov momentum."""

    momentum: float = 0.9
    nesterov: bool = False

    def init(self, params: jt.PyTree) -> jt.PyTree:
        assert self.momentum >= 0.0, f"momentum must be >= 0, got {self.momentum}"
        return super().init(params) if self.momentum else ()

    def direction(self, grads: jt.PyTree, state: jt.PyTree, step: Count) -> tuple[jt.PyTree, jt.PyTree]:
        if not self.momentum:
            return grads, state
        state = jax.tree.map(lambda buf, grad: (self.momentum * buf.astype(jnp.float32) + grad.astype(jnp.float32)).astype(buf.dtype), state, grads)
        return jax.tree.map(lambda grad, buf: grad.astype(jnp.float32) + self.momentum * buf.astype(jnp.float32), grads, state) if self.nesterov else state, state


@dataclasses.dataclass(frozen=True, kw_only=True)
class AdamW(Rule):
    """Run AdamW (Kingma & Ba, 2015) with decoupled weight decay."""

    b1: float = 0.9
    b2: float = 0.999
    eps: float = 1e-8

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


@dataclasses.dataclass(frozen=True, kw_only=True)
class Muon(Rule):
    """Run orthogonalized Nesterov momentum via Newton-Schulz (Jordan et al., 2024)."""

    momentum: float = 0.95
    ns_steps: int = 5
    dtype: jt.DTypeLike = jnp.float32
    chunk: int | None = 1
    lr_scale: Callable[[int, int], float] = spectral_scale
    bias_correction: bool = False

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

        def prepare(grad_var: module.Variable, buf: jt.Array) -> tuple[jt.Array, tuple[jt.Array, int], float]:
            grad = grad_var.value.astype(jnp.float32)
            next_buf = (mu * buf.astype(jnp.float32) + (grad if one_minus_mu is None else one_minus_mu * grad)).astype(buf.dtype)
            arr = ((grad if grad_scale is None else grad_scale * grad) + buf_scale * next_buf.astype(jnp.float32)).astype(self.dtype)
            lead = _layers(grad_var)
            fan_in, fan_out = (arr.shape[-1], arr.shape[-2]) if arr.ndim - lead == 2 else (math.prod(arr.shape[lead:-1]), arr.shape[-1])
            return next_buf, (arr, lead), self.lr_scale(fan_in, fan_out)

        prepared = tuple(prepare(grad_var, buf) for grad_var, buf in zip(grad_vars, buffers, strict=True))
        next_buffers, items, scales = zip(*prepared, strict=True) if prepared else ((), (), ())
        ortho = _orthogonalize(items, self.ns_steps, self.dtype, self.chunk)
        updates = treedef.unflatten(grad_var.replace(value=jnp.float32(jax.lax.optimization_barrier(ortho_arr)) * scale) for grad_var, ortho_arr, scale in zip(grad_vars, ortho, scales, strict=True))
        return updates, buf_def.unflatten(next_buffers)


@dataclasses.dataclass(frozen=True)
class Hyperball:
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
            leads = tuple(_layers(var) for var in param_vars)

            def norm_sq_all(arrays: tuple[jt.Array, ...]) -> tuple[jt.Array, ...]:
                grouped: dict[Any, tuple[Any, ...]] = {}
                reduced_by_idx: dict[int, jt.Array] = {}
                for idx, (arr, lead) in enumerate(zip(arrays, leads, strict=True)):
                    parts = jax.typeof(arr).sharding.spec.partitions
                    keep, red = parts[:lead], frozenset(jax.tree.leaves(parts[lead:]))
                    local = jax.lax.reduce_sum(arr * arr, tuple(range(lead, arr.ndim)), out_sharding=jax.P(*keep, unreduced=set(red)))
                    bcast = (*arr.shape[:lead], *(1,) * (arr.ndim - lead))
                    if red:
                        sharded = keep if any(keep) else ()
                        key = (sharded, local.shape[: len(sharded)], red)
                        grouped[key] = (*grouped.get(key, ()), (idx, local, bcast))
                    else:
                        reduced_by_idx[idx] = local.reshape(bcast)
                for (keep, lead_shape, _), items in grouped.items():
                    axis = len(keep)
                    flats = tuple(local.reshape(*lead_shape, -1) for _, local, _ in items)
                    reduced = jax.reshard(flats[0] if len(flats) == 1 else jax.lax.concatenate(flats, dimension=axis), jax.P(*keep, None))
                    parts = (reduced,) if len(flats) == 1 else jax.lax.split(reduced, tuple(flat.shape[axis] for flat in flats), axis=axis)
                    for (idx, _, bcast), part in zip(items, parts, strict=True):
                        reduced_by_idx[idx] = part.reshape(bcast)
                return tuple(reduced_by_idx[idx] for idx in range(len(arrays)))

            def scale_to(num: jt.Array, norm_sq: jt.Array) -> jt.Array:
                zero = norm_sq == 0.0
                return jnp.where(zero, 0.0, num / jnp.sqrt(jnp.where(zero, 1.0, norm_sq)))

            p_vals = tuple(var.value.astype(jnp.float32) for var in param_vars)
            u_vals = tuple(var.value.astype(jnp.float32) for var in update_vars)
            u_sqs = norm_sq_all(u_vals)
            stepped = tuple(jnp.where(u_sq == 0.0, p, p - scale_to(lr * r.value, u_sq) * u) for p, u, r, u_sq in zip(p_vals, u_vals, radius_vars, u_sqs, strict=True))
            q_sqs = norm_sq_all(stepped)
            return treedef.unflatten(
                var.replace(value=jnp.where(u_sq == 0.0, p, scale_to(r.value, q_sq) * q).astype(var.value.dtype))
                for var, p, r, u_sq, q, q_sq in zip(param_vars, p_vals, radius_vars, u_sqs, stepped, q_sqs, strict=True)
            ), (inner, state[1])


@dataclasses.dataclass(frozen=True, kw_only=True)
class Frozen:
    """Keep Variables matched by `wrt` unchanged. List this rule before broader rules."""

    wrt: module.Filter

    def init(self, params: jt.PyTree) -> tuple[()]:
        return ()

    def apply(self, params: jt.PyTree, grads: jt.PyTree, state: tuple[()], step: Count, position: Count | Scalar) -> tuple[jt.PyTree, tuple[()]]:
        return params, state


class Optimizer[M](module.Module):
    """Hold train state `(model, step, state, rules)`. Send each Variable to the first rule whose `wrt` matches it."""

    model: M
    step: jt.Int32[jt.Array, ""]
    state: tuple[jt.PyTree, ...]
    rules: tuple[Rule | Hyperball | Frozen, ...] = jax.tree.static()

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
        stepped = tuple(rule.apply(part, grad, rule_state, self.step, eval_step) for rule, part, grad, rule_state in zip(self.rules, parts, grad_parts, self.state, strict=True))
        next_parts, next_state = zip(*stepped, strict=True) if stepped else ((), ())
        return self.replace(model=module.merge(rest, *next_parts), step=self.step + 1, state=next_state)

    @jax.named_scope("Optimizer.grad_norm")
    def grad_norm(self, grads: M) -> jt.Float32[jt.Array, ""]:
        """Return the global float32 L2 norm of gradients for non-Frozen Variables."""
        *grad_parts, _ = module.split(grads, *(rule.wrt for rule in self.rules))
        return grad_norm(tuple(part for rule, part in zip(self.rules, grad_parts, strict=True) if not isinstance(rule, Frozen)))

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
