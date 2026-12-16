"""Optimizers, learning rate schedules, gradient accumulation, and EMA."""

from collections.abc import Callable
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

type Dtype = jax.typing.DTypeLike
type Scalar = jt.Float[jt.Array, ""] | float
type Count = jt.Int[jt.Array, ""] | int


@dataclasses.dataclass(frozen=True)
class Schedule:
    """Evaluates `fn(xp, step, **params)` in `jnp` on device or `np` on host. Equal params compare equal so rebuilt states reuse jit caches."""

    fn: Callable[..., Scalar]
    params: tuple[tuple[str, object], ...]

    def __call__(self, step: Count | Scalar) -> Scalar:
        return self.fn(jnp, step, **dict(self.params))

    def np(self, step: Count | Scalar) -> Scalar:
        """Evaluates the schedule at step in numpy."""
        return self.fn(np, step, **dict(self.params))


def schedule[**P](fn: Callable[Concatenate[types.ModuleType, Count, P], Scalar]) -> Callable[P, Schedule]:
    """Wraps `fn(xp, step, *params)` into `fn(*params) -> Schedule`, binding defaults eagerly."""
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def make(*args: P.args, **kwargs: P.kwargs) -> Schedule:
        bound = signature.bind(None, None, *args, **kwargs)
        bound.apply_defaults()
        return Schedule(fn, tuple(bound.arguments.items())[2:])

    return make


@schedule
def constant(xp: types.ModuleType, step: Count, value: float) -> Scalar:
    """Returns value at every step."""
    return xp.float32(value)


@schedule
def linear(xp: types.ModuleType, step: Count, *, start: float, end: float, steps: int) -> Scalar:
    """Linear ramp from start at step 0 to end at step steps, then constant end."""
    if steps < 0:
        raise ValueError(f"steps must be non-negative, got {steps}")
    t = xp.clip(xp.asarray(step, float) / max(steps, 1), 0.0, 1.0)
    return xp.float32(start + t * (end - start))


@schedule
def warmup_cosine(xp: types.ModuleType, step: Count, *, peak: float, warmup: int, steps: int, end: float = 0.0) -> Scalar:
    """Linear warmup to peak over warmup steps, then half-cosine decay to end at step steps."""
    if not 0 <= warmup <= steps:
        raise ValueError(f"warmup ({warmup}) must be in [0, steps ({steps})]")
    s = xp.asarray(step, float)
    p = xp.clip((s - warmup) / max(steps - warmup, 1), 0.0, 1.0)
    c = end + 0.5 * (peak - end) * (1.0 + xp.cos(xp.pi * p))
    w = peak * s / max(warmup, 1)
    return xp.float32(xp.where(s < warmup, w, xp.where(s < steps, c, end)))


@schedule
def wsd(xp: types.ModuleType, step: Count, *, peak: float, warmup: int, steps: int, decay: int, end: float = 0.0) -> Scalar:
    """Warmup-stable-decay: linear warmup to peak, flat peak, then linear decay to end over the last decay steps."""
    if warmup < 0 or decay < 0 or warmup + decay > steps:
        raise ValueError(f"warmup ({warmup}) + decay ({decay}) must be in [0, steps ({steps})]")
    s, d0 = xp.asarray(step, float), steps - decay
    p = xp.clip((s - d0) / max(decay, 1), 0.0, 1.0)
    d, w = peak + p * (end - peak), peak * s / max(warmup, 1)
    return xp.float32(xp.where(s < warmup, w, xp.where(s < steps, d, end)))


def _layers(x: module.Variable) -> int:
    """Number of leading axes of x named 'layers' (from nested jm.Stacked)."""
    return next((i for i, a in enumerate(x.axes) if a != "layers"), len(x.axes))


def _norm(x: jt.Array, lead: int) -> jt.Array:
    """Float32 L2 norm over axes [lead, ndim) with keepdims=True."""
    return jnp.linalg.vector_norm(x.astype(jnp.float32), axis=tuple(range(lead, x.ndim)), keepdims=True)


def _orthogonalize(batches: list[jt.Array], steps: int, dtype: Dtype, chunk: int | None) -> list[jt.Array]:
    """Orthogonalizes 3D matrix batches sharing (mesh_axes, min_dim, max_dim) in one Newton-Schulz pass."""
    if steps < 0:
        raise ValueError(f"steps must be non-negative, got {steps}")
    if chunk is not None and chunk < 1:
        raise ValueError(f"chunk must be at least 1, got {chunk}")

    def iterate(m: jt.Array) -> jt.Array:
        def step(_: jt.Array, x: jt.Array) -> jt.Array:
            gram = x @ x.mT
            b = (-4.7750 * gram.astype(jnp.float32) + 2.0315 * jnp.matmul(gram, gram, preferred_element_type=jnp.float32)).astype(dtype)
            return (3.4445 * x.astype(jnp.float32) + jnp.matmul(b, x, preferred_element_type=jnp.float32)).astype(dtype)

        return jax.lax.fori_loop(0, steps, step, m)

    counts = [math.prod(x.shape[:-2]) for x in batches]
    specs_in = [jax.typeof(b).sharding.spec for b in batches]
    mesh, axes = jax.typeof(batches[0]).sharding.mesh, sharding.mesh_axes(specs_in[0])
    devices = math.prod(mesh.shape[a] for a in axes)
    unsharded_batch = all(not sharding.mesh_axes(sp[:-2]) for sp in specs_in)
    disjoint = unsharded_batch and len(batches) > 1 and sum(math.ceil(c / devices) for c in counts) > math.ceil(sum(counts) / devices)
    total_pad = math.ceil(sum(counts) / devices) * devices if disjoint else 0

    moved, offset = [], 0
    for x, count, spec in zip(batches, counts, specs_in):
        b_axes, m_axes = sharding.mesh_axes(spec[:-2]), sharding.mesh_axes(spec[-2:])
        row_ax, col_ax = sharding.mesh_axes((spec[-2],)), sharding.mesh_axes((spec[-1],))
        specs = []
        for i in range(len(m_axes) + 1):
            moved_ax = m_axes[:i]
            r_ax = tuple(a for a in row_ax if a not in moved_ax) or None
            c_ax = tuple(a for a in col_ax if a not in moved_ax) or None
            specs.append(jax.P((*b_axes, *moved_ax) or None, r_ax, c_ax))
        x = jnp.reshape(x.astype(dtype), (-1, *x.shape[-2:]), out_sharding=specs[0])
        pad = (offset, total_pad - offset - count) if disjoint else (0, -count % devices)
        if pad != (0, 0):
            x = jnp.pad(x, [pad, (0, 0), (0, 0)])
        for s in specs[1:]:
            x = jax.reshard(x, s)
        tall = x.shape[-2] > x.shape[-1]
        x = x.mT if tall else x
        reshaped = jnp.reshape(x, (devices, -1, *x.shape[-2:]), out_sharding=jax.P(axes, None, None, None))
        moved.append((reshaped, specs, offset if disjoint else 0, count, tall))
        offset += count

    if len(moved) == 1:
        local = moved[0][0]
    elif disjoint:
        local = sum((m[0] for m in moved[1:]), moved[0][0])
    else:
        local = jnp.concatenate([m[0] for m in moved], axis=1)
    local = (local / (_norm(local, 2) + 1e-7)).astype(dtype)
    if local.shape[1] == 1:
        ortho = iterate(local[:, 0])[:, None]
    elif chunk is None or local.shape[1] <= chunk:
        ortho = iterate(local)
    else:
        ortho = jnp.moveaxis(jax.lax.map(iterate, jnp.moveaxis(local, 1, 0), batch_size=None if chunk == 1 else chunk), 0, 1)

    if len(moved) == 1:
        pieces = [ortho]
    elif disjoint:
        pieces = [ortho] * len(moved)
    else:
        pieces = jnp.split(ortho, np.cumsum([m[0].shape[1] for m in moved])[:-1], axis=1)
    out = []
    for (_, specs, start, count, tall), piece in zip(moved, pieces):
        x = jnp.reshape(piece, (-1, *piece.shape[-2:]), out_sharding=specs[-1])
        x = x.mT if tall else x
        for s in specs[-2::-1]:
            x = jax.reshard(x, s)
        out.append(x if start == 0 and count == x.shape[0] else x[start : start + count])
    return out


@jax.named_scope("newton_schulz")
def newton_schulz(grad: jt.Float[jt.Array, "*stack m n"], steps: int, *, dtype: Dtype = jnp.float32, chunk: int | None = 1) -> jt.Float[jt.Array, "*stack m n"]:
    """Returns the approximate polar factor `U V^T` of `grad` over its last two axes via quintic Newton-Schulz.

    Moves matrices across mesh axes one axis at a time via all-to-all (avoiding full gathers under TP). Runs in `dtype`
    with float32 polynomial accumulation inside `lax.fori_loop`, `chunk` matrices per device at a time (`chunk=1` fits
    TPU on-chip memory; `chunk=None` batches all matrices at once).
    """
    rows = jnp.reshape(grad, (1, -1)) if grad.ndim < 2 else grad
    out = _orthogonalize([rows], steps, dtype, chunk)[0]
    return jnp.reshape(out, grad.shape, out_sharding=jax.typeof(grad).sharding).astype(grad.dtype)


def accumulate[M, B, T](f: Callable[..., T], steps: int, weight: Callable[[B], jt.Array] | None = None) -> Callable[..., T]:
    """Runs `f(model, microbatch[, key])` across `steps` strided microbatches via `lax.scan` and returns their weighted mean.

    Integer outputs are averaged in float32; float0 grads pass through. Raises ValueError if per-device batch rows
    are not divisible by `steps`.
    """
    if steps < 1:
        raise ValueError(f"steps must be at least 1, got {steps}")

    def split(x: jt.Array) -> jt.Array:
        sh = jax.typeof(x).sharding
        rows = x.shape[0] // math.prod(sh.mesh.shape[a] for a in sharding.mesh_axes(sh.spec[:1]))
        if rows % steps:
            raise ValueError(f"accumulate needs each device's rows of the batch ({rows}) to divide into {steps} microbatches")
        return jnp.moveaxis(x.reshape(-1, steps, *x.shape[1:]), 1, 0)

    def run(model: M, batch: B, key: jt.Key[jt.Array, ""] | None = None) -> T:
        if steps == 1 and weight is None:
            out = f(model, batch) if key is None else f(model, batch, jax.random.fold_in(key, jnp.int32(0)))
            return jax.tree.map(lambda o: o if o.dtype == jax.dtypes.float0 or jnp.issubdtype(o.dtype, jnp.inexact) else o.astype(jnp.float32), out)
        micro = jax.tree.map(split, batch)
        weights = jnp.ones(steps) if weight is None else jax.vmap(weight)(micro).astype(jnp.float32)
        weights = jnp.where(jnp.sum(weights) > 0, weights / jnp.sum(weights), 0.0)
        keys = None if key is None else jax.vmap(jax.random.fold_in, in_axes=(None, 0))(key, jnp.arange(steps))

        def call(mb: B, k: Any) -> T:
            return f(model, mb) if k is None else f(model, mb, k)

        def add(total: T, microbatch: tuple[B, jt.Array, Any]) -> tuple[T, None]:
            mb, w, k = microbatch
            return jax.tree.map(lambda t, o: t if t.dtype == jax.dtypes.float0 else t + (w * o.astype(t.dtype)), total, call(mb, k)), None

        def zeros(s: jax.ShapeDtypeStruct) -> Any:
            return np.zeros(s.shape, s.dtype) if s.dtype == jax.dtypes.float0 else jnp.zeros(s.shape, jnp.promote_types(s.dtype, jnp.float32), out_sharding=s.sharding)

        shapes = jax.eval_shape(call, jax.tree.map(lambda x: x[0], micro), key)
        total = jax.lax.scan(add, jax.tree.map(zeros, shapes), (micro, weights, keys))[0]
        return jax.tree.map(lambda t, s: t.astype(s.dtype) if jnp.issubdtype(s.dtype, jnp.inexact) else t, total, shapes)

    return run


@jax.named_scope("grad_norm")
def grad_norm(grads: jt.PyTree) -> jt.Float[jt.Array, ""]:
    """Returns the global float32 L2 norm of all floating leaves in `grads` (ignoring float0)."""
    floats = (g for g in jax.tree.leaves(grads) if jnp.issubdtype(g.dtype, jnp.inexact))
    return jnp.sqrt(sum((jnp.sum(jnp.square(g.astype(jnp.float32))) for g in floats), jnp.float32(0.0)))


class Rule(module.Module):
    """Base optimizer rule for Variables matched by `wrt`. Steps `p - lr * (u + wd * p)` with decoupled weight decay."""

    lr: Schedule = jax.tree.static()
    wrt: module.Filter = jax.tree.static(kw_only=True)
    wd: float = jax.tree.static(default=0.0, kw_only=True)
    mu_dtype: Dtype = jax.tree.static(default=jnp.float32, kw_only=True)

    def init(self, p: jt.PyTree) -> jt.PyTree:
        return jax.tree.map(lambda x: jnp.zeros_like(x, dtype=self.mu_dtype), p)

    def direction(self, g: jt.PyTree, s: jt.PyTree, step: Count) -> tuple[jt.PyTree, jt.PyTree]:
        raise NotImplementedError

    def apply(self, p: jt.PyTree, g: jt.PyTree, s: jt.PyTree, step: Count, position: Count | Scalar) -> tuple[jt.PyTree, jt.PyTree]:
        with jax.named_scope(type(self).__name__):
            u, s = self.direction(g, s, step)
            lr = self.lr(position)
            if self.wd:
                decay = 1.0 - lr * self.wd
                return jax.tree.map(lambda p, u: (decay * p.astype(jnp.float32) - lr * u.astype(jnp.float32)).astype(p.dtype), p, u), s
            return jax.tree.map(lambda p, u: (p.astype(jnp.float32) - lr * u.astype(jnp.float32)).astype(p.dtype), p, u), s


class SGD(Rule):
    """SGD with momentum (optionally Nesterov). State is the momentum buffer."""

    momentum: float = jax.tree.static(default=0.9, kw_only=True)
    nesterov: bool = jax.tree.static(default=False, kw_only=True)

    def direction(self, g: jt.PyTree, s: jt.PyTree, step: Count) -> tuple[jt.PyTree, jt.PyTree]:
        s = jax.tree.map(lambda b, g: (self.momentum * b.astype(jnp.float32) + g.astype(jnp.float32)).astype(b.dtype), s, g)
        return jax.tree.map(lambda g, b: g.astype(jnp.float32) + self.momentum * b.astype(jnp.float32), g, s) if self.nesterov else s, s


class AdamW(Rule):
    """AdamW (Kingma & Ba, 2015) with decoupled weight decay. State is `(m, v)`."""

    b1: float = jax.tree.static(default=0.9, kw_only=True)
    b2: float = jax.tree.static(default=0.999, kw_only=True)
    eps: float = jax.tree.static(default=1e-8, kw_only=True)

    def init(self, p: jt.PyTree) -> tuple[jt.PyTree, jt.PyTree]:
        return super().init(p), jax.tree.map(lambda x: jnp.zeros_like(x, dtype=jnp.float32), p)

    def direction(self, g: jt.PyTree, s: jt.PyTree, step: Count) -> tuple[jt.PyTree, jt.PyTree]:
        t = jnp.float32(step + 1)
        m = jax.tree.map(lambda m, g: (self.b1 * m.astype(jnp.float32) + (1.0 - self.b1) * g.astype(jnp.float32)).astype(m.dtype), s[0], g)
        v = jax.tree.map(lambda v, g: self.b2 * v + (1.0 - self.b2) * jnp.square(g.astype(jnp.float32)), s[1], g)
        bc1, bc2 = 1.0 - self.b1**t, jnp.sqrt(1.0 - self.b2**t)
        scale, eps = bc2 / bc1, self.eps * bc2
        return jax.tree.map(lambda m, v: scale * m.astype(jnp.float32) / (jnp.sqrt(v) + eps), m, v), (m, v)


def spectral_scale(fan_in: int, fan_out: int) -> float:
    """`sqrt(max(1, fan_out / fan_in))` (Jordan et al., 2024)."""
    return max(1.0, fan_out / fan_in) ** 0.5


@dataclasses.dataclass(frozen=True)
class ConsistentRMS:
    """Muon `lr_scale` giving updates of root-mean-square `rms`: `rms * sqrt(max(fan_in, fan_out))` (Liu et al., 2025)."""

    rms: float

    def __call__(self, fan_in: int, fan_out: int) -> float:
        return self.rms * max(fan_in, fan_out) ** 0.5


class Muon(Rule):
    """Nesterov momentum orthogonalized via Newton-Schulz (Jordan et al., 2024).

    `wrt` must pick weights of >= 2 non-'layers' axes (2D Linear `(fan_out, fan_in)` or ND Conv `(*k, in, out)`).
    Batches matrices sharing `(mesh_axes, min_dim, max_dim)` into one Newton-Schulz pass. `lr_scale` is static, so
    pass a top-level function or frozen dataclass (e.g. `spectral_scale` or `ConsistentRMS(0.2)`).
    """

    momentum: float = jax.tree.static(default=0.95, kw_only=True)
    ns_steps: int = jax.tree.static(default=5, kw_only=True)
    dtype: Dtype = jax.tree.static(default=jnp.float32, kw_only=True)
    chunk: int | None = jax.tree.static(default=1, kw_only=True)
    lr_scale: Callable[[int, int], float] = jax.tree.static(default=spectral_scale, kw_only=True)
    bias_correction: bool = jax.tree.static(default=False, kw_only=True)

    def init(self, p: jt.PyTree) -> jt.PyTree:
        leaves = jax.tree.leaves_with_path(p, is_leaf=lambda x: isinstance(x, module.Variable))
        if vectors := [jax.tree_util.keystr(k, simple=True, separator="/") for k, x in leaves if x.value.ndim - _layers(x) < 2]:
            raise ValueError(f"Muon orthogonalizes matrices, and its wrt picks the vectors {vectors}: list a rule for them, such as jm.AdamW, before it")
        return super().init(p)

    def direction(self, g: jt.PyTree, s: jt.PyTree, step: Count) -> tuple[jt.PyTree, jt.PyTree]:
        mu = self.momentum
        if self.bias_correction:
            t, new = jnp.float32(step + 1), 1.0 - mu
            s = jax.tree.map(lambda b, g: (mu * b.astype(jnp.float32) + new * g.astype(jnp.float32)).astype(b.dtype), s, g)
            g_scale, b_scale = new / (1.0 - mu**t), mu / (1.0 - mu ** (t + 1))
            nesterov = jax.tree.map(lambda g, b: (g_scale * g.astype(jnp.float32) + b_scale * b.astype(jnp.float32)).astype(self.dtype), g, s)
        else:
            s = jax.tree.map(lambda b, g: (mu * b.astype(jnp.float32) + g.astype(jnp.float32)).astype(b.dtype), s, g)
            nesterov = jax.tree.map(lambda g, b: (g.astype(jnp.float32) + mu * b.astype(jnp.float32)).astype(self.dtype), g, s)
        updates, treedef = jax.tree.flatten(nesterov, is_leaf=lambda x: isinstance(x, module.Variable))
        leads, m_specs, matrices, orders = [], [], [], []
        for u in updates:
            lead = _layers(u)
            sp = jax.typeof(u.value).sharding.spec
            m_sp = jax.P(sharding.mesh_axes(sp[:lead]) or None, sp[-2] if u.value.ndim - lead == 2 else None, sp[-1])
            mat = jnp.reshape(u.value, (-1, math.prod(u.value.shape[lead:-1]), u.value.shape[-1]), out_sharding=m_sp)
            leads.append(lead)
            m_specs.append(m_sp)
            matrices.append(mat)
            orders.append(list(zip(mat.shape[1:], map(str, m_sp[1:]))))

        by_spec: dict[tuple[str, tuple[tuple[int, str], ...]], list[int]] = {}
        for i, (sp, order) in enumerate(zip(m_specs, orders)):
            by_spec.setdefault((str(sp[0]), tuple(sorted(order))), []).append(i)

        by_local: dict[tuple[tuple[str, ...], int, int], list[tuple[list[int], list[bool], jt.Array]]] = {}
        for ids in by_spec.values():
            flips = [orders[i] != orders[ids[0]] for i in ids]
            batch = matrices[ids[0]] if len(ids) == 1 else jnp.concatenate([matrices[i].mT if flip else matrices[i] for i, flip in zip(ids, flips)])
            key = (sharding.mesh_axes(m_specs[ids[0]]), min(batch.shape[-2:]), max(batch.shape[-2:]))
            by_local.setdefault(key, []).append((ids, flips, batch))

        for items in by_local.values():
            for (ids, flips, _), done in zip(items, _orthogonalize([b for _, _, b in items], self.ns_steps, self.dtype, self.chunk)):
                parts = [done] if len(ids) == 1 else jnp.split(done, np.cumsum([matrices[i].shape[0] for i in ids])[:-1])
                for i, flip, d in zip(ids, flips, parts):
                    x, lead = updates[i].value, leads[i]
                    fan_in, fan_out = (x.shape[-1], x.shape[-2]) if x.ndim - lead == 2 else (math.prod(x.shape[lead:-1]), x.shape[-1])
                    d = jnp.reshape(d.mT if flip else d, x.shape, out_sharding=jax.typeof(x).sharding)
                    updates[i] = updates[i].replace(value=d.astype(jnp.float32) * self.lr_scale(fan_in, fan_out))
        return treedef.unflatten(updates), s


class Hyperball(module.Module):
    """Wraps `rule` (with `wd=0`), holding each Variable (per 'layers' slice) at its initial L2 norm R (Wen et al., 2026)."""

    rule: Rule

    @property
    def wrt(self) -> module.Filter:
        return self.rule.wrt

    def init(self, p: jt.PyTree) -> tuple[jt.PyTree, jt.PyTree]:
        if self.rule.wd:
            raise ValueError("Hyperball holds each norm in place of weight decay: give its rule wd=0")
        return self.rule.init(p), jax.tree.map(lambda x: x.replace(value=_norm(x.value, _layers(x))), p, is_leaf=lambda x: isinstance(x, module.Variable))

    def apply(self, p: jt.PyTree, g: jt.PyTree, s: jt.PyTree, step: Count, position: Count | Scalar) -> tuple[jt.PyTree, jt.PyTree]:
        with jax.named_scope(f"Hyperball({type(self.rule).__name__})"):
            u, inner = self.rule.direction(g, s[0], step)
            lr = self.rule.lr(position)

            def project(p: module.Variable, u: module.Variable, radius: module.Variable) -> module.Variable:
                n, r = _layers(p), radius.value
                w = p.value - (lr * r / jnp.maximum(_norm(u.value, n), 1e-30)) * u.value
                return p.replace(value=((r / jnp.maximum(_norm(w, n), 1e-30)) * w).astype(p.value.dtype))

            return jax.tree.map(project, p, u, s[1], is_leaf=lambda x: isinstance(x, module.Variable)), (inner, s[1])


class Frozen(module.Module):
    """Leaves Variables matched by `wrt` unchanged (list before broader rules)."""

    wrt: module.Filter = jax.tree.static(kw_only=True)

    def init(self, p: jt.PyTree) -> tuple[()]:
        return ()

    def apply(self, p: jt.PyTree, g: jt.PyTree, s: tuple[()], step: Count, position: Count | Scalar) -> tuple[jt.PyTree, tuple[()]]:
        return p, s


class Optimizer[M](module.Module):
    """Train state holding `(model, step, state, rules)`. Each Variable goes to the first rule whose `wrt` matches it."""

    model: M
    step: jt.Int[jt.Array, ""]
    state: tuple[jt.PyTree, ...]
    rules: tuple[Rule | Hyperball | Frozen, ...]

    def __init__(self, model: M, *rules: Rule | Hyperball | Frozen) -> None:
        *parts, rest = module.split(model, *(r.wrt for r in rules))
        idle = [f"{type(r).__name__}(wrt={r.wrt!r})" for r, part in zip(rules, parts) if isinstance(r.wrt, str) and not jax.tree.leaves(part, is_leaf=lambda x: isinstance(x, module.Variable))]
        if idle:
            raise ValueError(f"{', '.join(idle)} picks no Param")
        leaves = jax.tree.leaves_with_path(rest, is_leaf=lambda x: isinstance(x, module.Variable))
        if untrained := [jax.tree_util.keystr(p, simple=True, separator="/") for p, x in leaves if isinstance(x, module.Param)]:
            raise ValueError(f"no rule picks the Params {untrained}: give them a rule, or keep them as they are with jm.Frozen")
        self.model, self.rules = model, rules
        self.step = jnp.zeros((), jnp.int32, out_sharding=jax.P())
        self.state = tuple(r.init(part) for r, part in zip(rules, parts))

    @jax.named_scope("Optimizer.update")
    def update(self, grads: M, model: M | None = None, *, position: Count | Scalar | None = None) -> Self:
        """Steps each rule on `model` (default `self.model`), reading lr schedules at `position` (default `self.step`)."""
        filters = [r.wrt for r in self.rules]
        *parts, rest = module.split(self.model if model is None else model, *filters)
        *grads_parts, _ = module.split(grads, *filters)
        at = self.step if position is None else position
        out = [r.apply(p, g, s, self.step, at) for r, p, g, s in zip(self.rules, parts, grads_parts, self.state)]
        return self.replace(model=module.merge(rest, *(p for p, _ in out)), step=self.step + 1, state=tuple(s for _, s in out))

    @jax.named_scope("Optimizer.grad_norm")
    def grad_norm(self, grads: M) -> jt.Float[jt.Array, ""]:
        """Global float32 L2 norm of gradients for non-Frozen trained Variables."""
        *parts, _ = module.split(grads, *(r.wrt for r in self.rules))
        return grad_norm([part for r, part in zip(self.rules, parts) if not isinstance(r, Frozen)])

    @jax.named_scope("Optimizer.clip")
    def clip(self, grads: M, max_norm: float) -> M:
        """Scales floating grads so `self.grad_norm(grads) <= max_norm`."""
        if max_norm < 0:
            raise ValueError(f"max_norm must be non-negative, got {max_norm}")
        total = self.grad_norm(grads)
        scale = jnp.minimum(1.0, max_norm / jnp.where(total == 0.0, 1.0, total))
        return jax.tree.map(lambda g: (g * scale).astype(g.dtype) if jnp.issubdtype(g.dtype, jnp.inexact) else g, grads)


class EMA[M](module.Module):
    """Tracks an exponential moving average of a model's Params in float32 (preserving shardings) and copies non-Param leaves."""

    model: M
    step: jt.Int[jt.Array, ""]
    decay: Schedule = jax.tree.static()

    def __init__(self, model: M, decay: Schedule) -> None:
        self.model = jax.tree.map(jnp.copy, model)
        self.step = jnp.zeros((), jnp.int32, out_sharding=jax.P())
        self.decay = decay

    @jax.named_scope("EMA.update")
    def update(self, model: M, *, position: Count | Scalar | None = None) -> Self:
        """Averages `model`'s Params into `self.model` with `decay(position)` and copies non-Param leaves."""
        d = self.decay(self.step if position is None else position)

        def blend(ema: Any, src: Any) -> Any:
            if isinstance(src, module.Param):
                return ema.replace(value=(d * ema.value.astype(jnp.float32) + (1.0 - d) * src.value.astype(jnp.float32)).astype(ema.value.dtype))
            return src.replace(value=jnp.copy(src.value)) if isinstance(src, module.Variable) else jnp.copy(src)

        return self.replace(model=jax.tree.map(blend, self.model, model, is_leaf=lambda x: isinstance(x, module.Variable)), step=self.step + 1)
