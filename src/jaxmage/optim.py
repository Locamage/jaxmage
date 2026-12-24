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
    return xp.float32(start + xp.clip(xp.asarray(step, float) / max(steps, 1), 0.0, 1.0) * (end - start))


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
    assert steps >= 1, f"steps must be >= 1, got {steps}"
    assert chunk is None or chunk >= 1, f"chunk must be >= 1 or None, got {chunk}"

    def exchange(arrays: list[jt.Float[jt.Array, "batch m n"]], row_axes: list[tuple[str, ...]], order: tuple[str, ...], up: bool) -> list[jt.Float[jt.Array, "batch m n"]]:
        for axis in order if up else reversed(order):
            size = jax.lax.axis_size(axis)
            moves = [(0, 1 if axis in rax else 2) if up else (1 if axis in rax else 2, 0) for rax in row_axes]
            mids = [(*arr.shape[:src], arr.shape[src] // size, *arr.shape[src + 1 :]) for arr, (src, _) in zip(arrays, moves, strict=True)]
            flats = [jnp.moveaxis(arr.reshape(*arr.shape[:src], size, -1, *arr.shape[src + 1 :]), src, 0).reshape(size, -1) for arr, (src, _) in zip(arrays, moves, strict=True)]
            swapped = jax.lax.all_to_all(jnp.concatenate(flats, axis=1), axis, split_axis=0, concat_axis=0, tiled=False)
            parts = jax.lax.split(swapped, [flat.shape[1] for flat in flats], axis=1)
            arrays = [jnp.moveaxis(part.reshape(size, *mid), 0, dst).reshape(*mid[:dst], mid[dst] * size, *mid[dst + 1 :]) for part, mid, (_, dst) in zip(parts, mids, moves, strict=True)]
        return arrays

    def iterate(x: jt.Float[jt.Array, "batch m n"]) -> jt.Float[jt.Array, "batch m n"]:
        def step(_: jt.Int32[jt.Array, ""], mat: jt.Float[jt.Array, "*batch m n"]) -> jt.Float[jt.Array, "*batch m n"]:
            gram = mat @ mat.mT
            poly = (-4.7750 * jnp.float32(gram) + 2.0315 * jnp.matmul(gram, gram, preferred_element_type=jnp.float32)).astype(dtype)
            return (3.4445 * jnp.float32(mat) + jnp.matmul(poly, mat, preferred_element_type=jnp.float32)).astype(dtype)

        x = (x / (jnp.sqrt(jnp.sum(jnp.square(x.astype(jnp.float32)), axis=(-2, -1), keepdims=True)) + 1e-7)).astype(dtype)
        loop = functools.partial(jax.lax.fori_loop, 0, steps, step)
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
        work, (work_rows, work_cols) = (mat.mT if flip else mat).astype(dtype), (cols, rows) if flip else (rows, cols)
        raw_order = tuple(sorted((*work_rows, *work_cols))) if len(work_rows) <= 1 and len(work_cols) <= 1 else (*reversed(work_rows), *reversed(work_cols))

        def restore(part: jt.Array, *, flip: bool = flip, shape: tuple[int, ...] | None = orig_shape, spec: jax.P | None = orig_spec, inv: tuple[int, ...] | None = inv_perm) -> jt.Array:
            part = part.mT if flip else part
            part = jnp.reshape(part, shape, out_sharding=spec) if shape is not None else part
            return jnp.transpose(part, inv) if inv is not None else part

        by_mesh.setdefault((b_axes, raw_order), []).append((((work.shape[1], work.shape[2]), work_rows, work_cols), idx, work, restore))

    for (b_axes, raw_order), entries in by_mesh.items():
        entries.sort(key=lambda entry: entry[0])
        matrices = [work for _, _, work, _ in entries]
        specs = [jax.P(b_axes or None, key[1] or None, key[2] or None) for key, _, _, _ in entries]
        sub_ranges, shape_ranges, row_axes, offset = [], [], [], 0
        for _, shape_iter in itertools.groupby(entries, key=lambda entry: entry[0][0]):
            shape_start = len(sub_ranges)
            for (_, work_rows, _), sub_iter in itertools.groupby(shape_iter, key=lambda entry: entry[0]):
                count = sum(1 for _ in sub_iter)
                sub_ranges.append((offset, offset + count))
                row_axes.append(work_rows)
                offset += count
            shape_ranges.append((shape_start, len(sub_ranges)))

        def run(xs: list[jt.Float[jt.Array, "batch m n"]]) -> list[jt.Float[jt.Array, "batch m n"]]:
            order = tuple(axis for axis in raw_order if jax.lax.axis_size(axis) > 1)
            shards_n = math.prod(jax.lax.axis_size(axis) for axis in order)
            cats = [xs[start] if end - start == 1 else jnp.concatenate(xs[start:end]) for start, end in sub_ranges]
            disjoint, padded, spans = [], [], []
            for start, end in shape_ranges:
                grp = cats[start:end]
                counts = [x.shape[0] for x in grp]
                is_disjoint = not b_axes and shards_n > 1 and len(grp) > 1 and sum(math.ceil(n / shards_n) for n in counts) > math.ceil(sum(counts) / shards_n)
                disjoint.append(is_disjoint)
                total_rows = math.ceil(sum(counts) / shards_n) * shards_n
                pads = [(off, total_rows - off - n) for off, n in zip(itertools.accumulate(counts[:-1], initial=0), counts, strict=True)] if is_disjoint else [(0, -n % shards_n) for n in counts]
                spans.extend((pad[0], n) for pad, n in zip(pads, counts, strict=True))
                padded.extend(jnp.pad(x, (pad, (0, 0), (0, 0))) if any(pad) else x for x, pad in zip(grp, pads, strict=True))
            gathered = exchange(padded, row_axes, order, True)
            ortho: list[jt.Float[jt.Array, "batch m n"]] = []
            for (start, end), is_disjoint in zip(shape_ranges, disjoint, strict=True):
                shards = gathered[start:end]
                done_batch = iterate(functools.reduce(jnp.add, shards) if is_disjoint else jnp.concatenate(shards))
                ortho.extend([done_batch] * len(shards) if is_disjoint else jax.lax.split(done_batch, [shard.shape[0] for shard in shards]))
            done = exchange(ortho, row_axes, order, False)
            return [
                part
                for (start, end), (off, count), res in zip(sub_ranges, spans, done, strict=True)
                for part in ([res[off : off + count]] if end - start == 1 else jax.lax.split(res[off : off + count], [x.shape[0] for x in xs[start:end]]))
            ]

        results = jax.shard_map(run, in_specs=(specs,), out_specs=specs, check_vma=False)(matrices) if b_axes or raw_order else run(matrices)
        for (_, out_idx, _, restore_fn), part in zip(entries, results, strict=True):
            out[out_idx] = restore_fn(part)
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

        def split_batch(x: jt.Array) -> jt.Array:
            assert x.ndim >= 1 and x.shape[0] % steps == 0, f"batch dim ({x.shape}) must be divisible by steps ({steps})"
            return jnp.swapaxes(jnp.reshape(x, (-1, steps, *x.shape[1:]), out_sharding=sharding.spec(("activation_batch",))), 0, 1)

        microbatches = jax.tree.map(split_batch, batch)
        if weight is None:
            weights = None
        else:
            raw_weights = jax.vmap(weight)(microbatches).astype(jnp.float32)
            total_weight = jnp.sum(raw_weights)
            weights = jnp.where(total_weight > 0, raw_weights / total_weight, 0.0)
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

        total, _ = jax.lax.scan(step, init, (microbatches, weights, None if key is None else jax.vmap(jax.random.fold_in, in_axes=(None, 0))(key, jnp.arange(steps))))

        def finish(val: Any, spec: Any) -> Any:
            if val.dtype == float0:
                return val
            mean = val / steps if weights is None else val
            return mean.astype(spec.dtype) if jnp.issubdtype(spec.dtype, jnp.inexact) else mean

        return jax.tree.map(finish, total, shapes)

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

            def update_param(param: jt.Array, update: jt.Array) -> jt.Array:
                base = param.astype(jnp.float32)
                base = decay * base if decay is not None else base
                return (base - lr * update.astype(jnp.float32)).astype(param.dtype)

            return jax.tree.map(update_param, params, updates), state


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
        if self.bias_correction:
            step_num = jnp.float32(step + 1)
            one_minus_mu, grad_scale, buf_scale = 1.0 - mu, (1.0 - mu) / (1.0 - mu**step_num), mu / (1.0 - mu ** (step_num + 1))
        else:
            one_minus_mu, grad_scale, buf_scale = None, None, mu
        next_buffers, items, scales = [], [], []
        for grad_var, buf in zip(grad_vars, buffers, strict=True):
            grad = grad_var.value.astype(jnp.float32)
            next_buf = (mu * buf.astype(jnp.float32) + (one_minus_mu * grad if one_minus_mu is not None else grad)).astype(buf.dtype)
            next_buffers.append(next_buf)
            arr = ((grad_scale * grad if grad_scale is not None else grad) + buf_scale * next_buf.astype(jnp.float32)).astype(self.dtype)
            lead = _layers(grad_var)
            items.append((arr, lead))
            fan_in, fan_out = (arr.shape[-1], arr.shape[-2]) if arr.ndim - lead == 2 else (math.prod(arr.shape[lead:-1]), arr.shape[-1])
            scales.append(self.lr_scale(fan_in, fan_out))
        ortho = _orthogonalize(items, self.ns_steps, self.dtype, self.chunk)
        updates = treedef.unflatten(grad_var.replace(value=jnp.float32(ortho_arr) * scale) for grad_var, ortho_arr, scale in zip(grad_vars, ortho, scales, strict=True))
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

            def norm_sq_all(arrays: list[jt.Array], leads: list[int]) -> list[jt.Array]:
                grouped: dict[tuple[tuple[Any, ...], tuple[int, ...], frozenset[str]], list[tuple[int, jt.Array, tuple[int, ...]]]] = {}
                out: list[Any] = [None] * len(arrays)
                for idx, (arr, lead) in enumerate(zip(arrays, leads, strict=True)):
                    spec = jax.typeof(arr).sharding.spec
                    keep, red = spec.partitions[:lead], frozenset(jax.tree.leaves(spec.partitions[lead:]))
                    local = jax.lax.reduce_sum(arr * arr, tuple(range(lead, arr.ndim)), out_sharding=jax.P(*keep, unreduced=set(red)))
                    bcast = (*arr.shape[:lead], *(1,) * (arr.ndim - lead))
                    if red:
                        sharded_keep = keep if any(keep) else ()
                        grouped.setdefault((sharded_keep, local.shape[: len(sharded_keep)], red), []).append((idx, local, bcast))
                    else:
                        out[idx] = local.reshape(bcast)
                for (keep, lead_shape, _), items in grouped.items():
                    axis = len(keep)
                    if len(items) == 1:
                        idx, local, bcast = items[0]
                        out[idx] = jax.reshard(local, jax.P(*keep)).reshape(bcast)
                    else:
                        flats = [local.reshape(*lead_shape, -1) for _, local, _ in items]
                        reduced = jax.reshard(jax.lax.concatenate(flats, dimension=axis), jax.P(*keep, None))
                        for (idx, _, bcast), part in zip(items, jax.lax.split(reduced, [flat.shape[axis] for flat in flats], axis=axis), strict=True):
                            out[idx] = part.reshape(bcast)
                assert all(item is not None for item in out)
                return out

            leads = [_layers(var) for var in param_vars]
            p_vals = [var.value.astype(jnp.float32) for var in param_vars]
            u_vals = [var.value.astype(jnp.float32) for var in update_vars]
            for param_var, update_var in zip(param_vars, update_vars, strict=True):
                assert param_var.value.shape == update_var.value.shape, f"param shape {param_var.value.shape} != update shape {update_var.value.shape}"
            zero_us, q_vals = [], []
            for p, u, r_var, uu in zip(p_vals, u_vals, radius_vars, norm_sq_all(u_vals, leads), strict=True):
                zero_u = uu == 0.0
                alpha = jnp.where(zero_u, 0.0, lr * r_var.value) / jnp.sqrt(jnp.where(zero_u, 1.0, uu))
                zero_us.append(zero_u)
                q_vals.append(jnp.where(zero_u, p, p - alpha * u))
            next_vars = []
            for param_var, r_var, p, zero_u, q, qq in zip(param_vars, radius_vars, p_vals, zero_us, q_vals, norm_sq_all(q_vals, leads), strict=True):
                zero_q = qq == 0.0
                scaled = jnp.where(zero_q, 0.0, (r_var.value / jnp.sqrt(jnp.where(zero_q, 1.0, qq))) * q)
                next_vars.append(param_var.replace(value=jnp.where(zero_u, p, scaled).astype(param_var.value.dtype)))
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
        self.model, self.rules, self.step, self.state = model, rules, jnp.zeros((), jnp.int32), tuple(rule.init(part) for rule, part in zip(rules, parts, strict=True))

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
        self.model, self.step, self.decay = jax.tree.map(jnp.copy, model), jnp.zeros((), jnp.int32), decay

    @jax.named_scope("EMA.update")
    def update(self, model: M, *, position: Count | Scalar | None = None) -> Self:
        """Blend `model` Params into `self.model` with `decay(position)` and copy non-Param leaves."""
        decay = self.decay(self.step if position is None else position)

        def blend(ema_var: Any, src_var: Any) -> Any:
            if isinstance(src_var, module.Param):
                return ema_var.replace(value=(decay * jnp.float32(ema_var.value) + (1.0 - decay) * jnp.float32(src_var.value)).astype(ema_var.value.dtype))
            return jax.tree.map(jnp.copy, src_var)

        return self.replace(model=jax.tree.map(blend, self.model, model, is_leaf=lambda x: isinstance(x, module.Variable)), step=self.step + 1)
