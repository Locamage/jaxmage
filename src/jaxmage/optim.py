"""Optimizers, learning rate schedules, and gradient clipping and accumulation."""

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

type Scalar = jt.Float[jt.Array, ""] | float
type Count = jt.Int[jt.Array, ""] | int


@dataclasses.dataclass(frozen=True)
class Schedule:
    """fn(xp, step, **params) of the step, in jax.numpy when called.

    Optimizers call it on the traced step, or on the position that Optimizer.update gets in place of it, and the
    Logger computes it by np on the host, without pulling a value off the accelerator. Schedules of the same fn and
    params are equal, however the params were passed, so a train state made again (by a restore, or jax.eval_shape to
    compile ahead) reuses the compiled step.
    """

    fn: Callable[..., Scalar]
    params: tuple[tuple[str, object], ...]

    def __call__(self, step: Count | Scalar) -> Scalar:
        return self.fn(jnp, step, **dict(self.params))

    def np(self, step: Count | Scalar) -> Scalar:
        """Returns the schedule at step, in numpy."""
        return self.fn(np, step, **dict(self.params))


def schedule[**P](fn: Callable[Concatenate[types.ModuleType, Count, P], Scalar]) -> Callable[P, Schedule]:
    """Makes fn(xp, step, *params), written against the array module xp, into fn(*params) -> Schedule.

    The params are bound to fn's signature, with its defaults, so a call missing one raises here.
    """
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
    """Returns the line from start at step 0 to end at step steps, then end."""
    t = xp.clip(xp.float32(step) / max(steps, 1), 0.0, 1.0)
    return start + t * (end - start)


@schedule
def warmup_cosine(xp: types.ModuleType, step: Count, *, peak: float, warmup: int, steps: int, end: float = 0.0) -> Scalar:
    """Returns a linear warmup to peak over warmup steps, then a half cosine to end at step steps."""
    s = xp.float32(step)
    p = xp.clip((s - warmup) / max(steps - warmup, 1), 0.0, 1.0)
    c = end + 0.5 * (peak - end) * (1.0 + xp.cos(xp.pi * p))
    w = peak * s / max(warmup, 1)
    return xp.where(s < warmup, w, xp.where(s < steps, c, end))


@schedule
def wsd(xp: types.ModuleType, step: Count, *, peak: float, warmup: int, steps: int, decay: int, end: float = 0.0) -> Scalar:
    """Returns warmup-stable-decay: a linear warmup to peak, peak, then a linear decay to end over the last decay steps."""
    s, d0 = xp.float32(step), steps - decay
    p = xp.clip((s - d0) / max(decay, 1), 0.0, 1.0)
    d, w = peak + p * (end - peak), peak * s / max(warmup, 1)
    return xp.where(s < warmup, w, xp.where(s < steps, d, end))


def _layers(x: module.Variable) -> int:
    """Returns the number of leading axes of x named "layers": jm.Stacked names one, and each jm.Stacked around it one more."""
    return next((i for i, a in enumerate(x.axes) if a != "layers"), len(x.axes))


def _norm(x: jt.Array, lead: int) -> jt.Array:
    """Returns the float32 L2 norm of x over the axes after its first lead ones, as axes of size 1."""
    return jnp.linalg.vector_norm(x.astype(jnp.float32), axis=tuple(range(lead, x.ndim)), keepdims=True)


def _matrices(x: jt.Array, lead: int) -> jt.Array:
    """Returns x as (batch, rows, columns): its first lead axes the batch, its last axis the columns, the axes between the rows."""
    spec = jax.typeof(x).sharding.spec
    return jnp.reshape(x, (-1, math.prod(x.shape[lead:-1]), x.shape[-1]), out_sharding=jax.P(None, spec[-2] if x.ndim - lead == 2 else None, spec[-1]))


@jax.named_scope("newton_schulz")
def newton_schulz(grad: jt.Float[jt.Array, "*stack m n"], steps: int, *, dtype: jax.typing.DTypeLike = jnp.float32, chunk: int | None = 1) -> jt.Float[jt.Array, "*stack m n"]:
    """Returns about U V^T of the SVD grad = U S V^T over the last two axes, with leading axes a batch.

    A vector is one row. It runs in dtype, with whole matrices sent to the devices that split grad, the batch
    padded with zero matrices to divide among them. The matrices move one mesh axis at a time, each by an
    all-to-all. A move over two axes at once, as under tensor parallelism, makes XLA gather them whole on every
    device. Each device runs its matrices chunk at a time. Each iteration is X <- a X + B X, with A = X X^T and
    B = b A + c A^2. B is combined in float32, and a X is added to B X in float32, outside the matmul. The
    iterations are unrolled, which runs faster than a loop over them: on TPU, a loop copies the whole X each
    iteration.

    Args:
        grad: The matrices.
        steps: The number of quintic Newton-Schulz iterations.
        dtype: The dtype of the iterations.
        chunk: The most matrices per device per matmul, or None for all. A bigger chunk runs fewer, larger matmuls
            but holds more intermediates: on TPU, 1 keeps them in on-chip memory, and on GPU, None runs fastest.
    """

    def iterate(x: jt.Array) -> jt.Array:
        """Returns x, one matrix for each device, after the iterations."""
        for _ in range(steps):
            gram = x @ x.mT
            b = (-4.7750 * gram.astype(jnp.float32) + 2.0315 * jnp.matmul(gram, gram, preferred_element_type=jnp.float32)).astype(dtype)
            x = (3.4445 * x.astype(jnp.float32) + jnp.matmul(b, x, preferred_element_type=jnp.float32)).astype(dtype)
        return x

    rows = jnp.reshape(grad, (1, -1)) if grad.ndim < 2 else grad
    spec, sizes = jax.typeof(rows).sharding.spec, jax.typeof(rows).sharding.mesh.shape
    axes = sharding.mesh_axes(spec)
    devices = math.prod(sizes[a] for a in axes)
    specs = [jax.P(axes[:i] or None, *(tuple(a for a in sharding.mesh_axes((entry,)) if a not in axes[:i]) or None for entry in spec[-2:])) for i in range(len(axes) + 1)]
    x = jnp.reshape(rows.astype(dtype), (-1, *rows.shape[-2:]), out_sharding=specs[0])
    count = x.shape[0]
    x = functools.reduce(jax.reshard, specs[1:], jnp.pad(x, [(0, -count % devices), (0, 0), (0, 0)]))
    x = (x / (_norm(x, 1) + 1e-7)).astype(dtype)
    if tall := x.shape[-2] > x.shape[-1]:
        x = x.mT
    x = jnp.reshape(x, (devices, -1, *x.shape[-2:]), out_sharding=jax.P(axes, None, None, None))
    x = jnp.moveaxis(jax.lax.map(iterate, jnp.moveaxis(x, 1, 0), batch_size=chunk or 0), 0, 1)
    x = jnp.reshape(x, (-1, *x.shape[-2:]), out_sharding=specs[-1])
    x = functools.reduce(jax.reshard, specs[-2::-1], x.mT if tall else x)[:count]
    return jnp.reshape(x, grad.shape, out_sharding=jax.typeof(grad).sharding.spec).astype(grad.dtype)


def accumulate[M, B, T](f: Callable[..., T], steps: int, weight: Callable[[B], jt.Array] | None = None) -> Callable[..., T]:
    """Returns f(model, batch) as its mean over steps microbatches, run one at a time with lax.scan.

    With f = jax.value_and_grad(loss), this is gradient accumulation. Microbatch i holds rows i, i + steps, ..., so
    each device keeps its own rows. Called with a key, as run(model, batch, key), it calls f(model, microbatch,
    jax.random.fold_in(key, i)), so each microbatch gets its own dropout masks.

    Args:
        f: The function of a model and a batch, and of a key if run is given one.
        steps: The number of microbatches.
        weight: weight(microbatch) weights the mean, as the number of labels the loss averages over: then a loss
            that masks labels gets the mean over all of the batch's labels, as without accumulation.

    Returns:
        run(model, batch, key=None): the weighted mean of f's outputs, with integer outputs (as counts) averaged in
        float32 and the float0 grads of integer leaves passed through.

    Raises:
        ValueError: Each device's rows of the batch do not divide into steps microbatches.
    """

    def split(x: jt.Array) -> jt.Array:
        sharding = jax.typeof(x).sharding
        rows = x.shape[0] // math.prod(sharding.mesh.shape[a] for a in jax.tree.leaves(sharding.spec[0]))
        if rows % steps:
            raise ValueError(f"accumulate needs each device's rows of the batch ({rows}) to divide into {steps} microbatches")
        return jnp.moveaxis(x.reshape(-1, steps, *x.shape[1:]), 1, 0)

    def run(model: M, batch: B, key: jt.Key[jt.Array, ""] | None = None) -> T:
        micro = jax.tree.map(split, batch)
        weights = jnp.ones(steps) if weight is None else jax.vmap(weight)(micro).astype(jnp.float32)
        weights = jnp.where(jnp.sum(weights) > 0, weights / jnp.sum(weights), 0.0)

        keys = None if key is None else jax.vmap(jax.random.fold_in, in_axes=(None, 0))(key, jnp.arange(steps))

        def call(mb: B, k: Any) -> T:
            return f(model, mb) if k is None else f(model, mb, k)

        def add(total: T, microbatch: tuple[B, jt.Array, Any]) -> tuple[T, None]:
            mb, w, k = microbatch
            return jax.tree.map(lambda t, o: t if t.dtype == jax.dtypes.float0 else t + (w * o).astype(t.dtype), total, call(mb, k)), None

        def zeros(s: jax.ShapeDtypeStruct) -> Any:
            if s.dtype == jax.dtypes.float0:
                return np.zeros(s.shape, s.dtype)
            return jnp.zeros(s.shape, s.dtype if jnp.issubdtype(s.dtype, jnp.inexact) else jnp.float32, out_sharding=s.sharding.spec)

        zero = jax.tree.map(zeros, jax.eval_shape(call, jax.tree.map(lambda x: x[0], micro), key))
        return jax.lax.scan(add, zero, (micro, weights, keys))[0]

    return run


@jax.named_scope("grad_norm")
def grad_norm(grads: jt.PyTree) -> jt.Float[jt.Array, ""]:
    """Returns the global L2 norm of the floating grads, in float32; the float0 grads of integer leaves add nothing."""
    floats = (g for g in jax.tree.leaves(grads) if jnp.issubdtype(g.dtype, jnp.inexact))
    return jnp.sqrt(sum((jnp.sum(jnp.square(g.astype(jnp.float32))) for g in floats), jnp.float32(0.0)))


def _clip[T: jt.PyTree](grads: T, total: jt.Float[jt.Array, ""], max_norm: float) -> T:
    """Returns the floating grads scaled by min(1, max_norm / total)."""
    scale = jnp.minimum(1.0, max_norm / jnp.where(total == 0.0, 1.0, total))

    def scaled(g: jt.Array) -> jt.Array:
        return (g * scale).astype(g.dtype) if jnp.issubdtype(g.dtype, jnp.inexact) else g

    return jax.tree.map(scaled, grads)


@jax.named_scope("clip_grad_norm")
def clip_grad_norm[T: jt.PyTree](grads: T, max_norm: float) -> T:
    """Returns the floating grads scaled so their global L2 norm, grad_norm(grads), is at most max_norm.

    It counts every floating leaf of a plain tree. For a model's grads, use Optimizer.clip, which counts only the
    Variables that train.
    """
    return _clip(grads, grad_norm(grads), max_norm)


class Rule(module.Module):
    """An optimizer for the Variables that wrt picks.

    Its state starts from init, by default zeros in mu_dtype. direction(g, state, step) gives the update u, and
    apply steps p - lr * (u + wd * p), with weight decay decoupled and lr the Schedule at position.

    Attributes:
        lr: The learning rate Schedule.
        wrt: The filter that picks the Variables the rule trains (required: each rule's are its own choice).
        wd: The decoupled weight decay.
        mu_dtype: The dtype of the momentum buffer.
    """

    lr: Schedule = jax.tree.static()
    wrt: module.Filter = jax.tree.static(kw_only=True)
    wd: float = jax.tree.static(default=0.0, kw_only=True)
    mu_dtype: jax.typing.DTypeLike = jax.tree.static(default=jnp.float32, kw_only=True)

    def init(self, p: jt.PyTree) -> jt.PyTree:
        return jax.tree.map(lambda x: jnp.zeros_like(x, dtype=self.mu_dtype), p)

    def direction(self, g: jt.PyTree, s: jt.PyTree, step: Count) -> tuple[jt.PyTree, jt.PyTree]:
        raise NotImplementedError

    def apply(self, p: jt.PyTree, g: jt.PyTree, s: jt.PyTree, step: Count, position: Count | Scalar) -> tuple[jt.PyTree, jt.PyTree]:
        with jax.named_scope(type(self).__name__):
            u, s = self.direction(g, s, step)
            lr = self.lr(position)
            return jax.tree.map(lambda p, u: (p - lr * (u + self.wd * p)).astype(p.dtype), p, u), s


class SGD(Rule):
    """SGD with momentum, optionally Nesterov. The state is the momentum buffer."""

    momentum: float = jax.tree.static(default=0.9, kw_only=True)
    nesterov: bool = jax.tree.static(default=False, kw_only=True)

    def direction(self, g: jt.PyTree, s: jt.PyTree, step: Count) -> tuple[jt.PyTree, jt.PyTree]:
        s = jax.tree.map(lambda b, g: (self.momentum * b + g).astype(b.dtype), s, g)
        return jax.tree.map(lambda g, b: g + self.momentum * b, g, s) if self.nesterov else s, s


class AdamW(Rule):
    """Adam (Kingma and Ba, 2015), with decoupled weight decay. The state is (m, v)."""

    b1: float = jax.tree.static(default=0.9, kw_only=True)
    b2: float = jax.tree.static(default=0.999, kw_only=True)
    eps: float = jax.tree.static(default=1e-8, kw_only=True)

    def init(self, p: jt.PyTree) -> tuple[jt.PyTree, jt.PyTree]:
        return super().init(p), jax.tree.map(lambda x: jnp.zeros_like(x, dtype=jnp.float32), p)

    def direction(self, g: jt.PyTree, s: jt.PyTree, step: Count) -> tuple[jt.PyTree, jt.PyTree]:
        t = jnp.float32(step + 1)
        m = jax.tree.map(lambda m, g: (self.b1 * m + (1.0 - self.b1) * g).astype(m.dtype), s[0], g)
        v = jax.tree.map(lambda v, g: self.b2 * v + (1.0 - self.b2) * jnp.square(g.astype(jnp.float32)), s[1], g)
        bc1, bc2 = 1.0 - self.b1**t, jnp.sqrt(1.0 - self.b2**t)
        return jax.tree.map(lambda m, v: bc2 / bc1 * m / (jnp.sqrt(v) + self.eps * bc2), m, v), (m, v)


def spectral_scale(fan_in: int, fan_out: int) -> float:
    """Returns sqrt(max(1, fan_out / fan_in)), the Muon learning rate scale of Jordan et al. (2024)."""
    return max(1.0, fan_out / fan_in) ** 0.5


@dataclasses.dataclass(frozen=True)
class ConsistentRMS:
    """A Muon lr_scale giving updates of root mean square rms: rms * sqrt(max(fan_in, fan_out)) (Liu et al., 2025).

    A frozen dataclass, so equal ones are equal, and a train state built in another trace reuses the compiled
    step, where a lambda would not.

    Attributes:
        rms: The updates' root mean square, as 0.2 to match AdamW's.
    """

    rms: float

    def __call__(self, fan_in: int, fan_out: int) -> float:
        return self.rms * max(fan_in, fan_out) ** 0.5


class Muon(Rule):
    """Nesterov momentum, orthogonalized by Newton-Schulz (Jordan et al., 2024). The state is the momentum buffer.

    wrt picks weights of two or more axes. Each is one matrix, or one per layer of its leading axes named "layers":
    jm.Stacked names one, and each jm.Stacked around it one more. Two axes are (fan_out, fan_in), as jm.Linear stores
    them. More axes, as jm.Conv's (*kernel, in, out), are the matrix (out, in * kernel): the last axis is the fan out.
    Newton-Schulz runs once on each batch of the matrices that have the same two sizes with the same placement, in
    either order: a transposed matrix gives the transposed result. lr_scale takes each weight's own fans.

    Attributes:
        lr_scale: lr_scale(fan_in, fan_out) scales each update: spectral_scale by default, or ConsistentRMS(rms)
            for updates of that RMS. It is static, so make it a module-level function or a frozen dataclass: a
            lambda or functools.partial equals only itself, so a state built in another trace compiles again.
        bias_correction: The mean momentum m = mu m + (1 - mu) g, debiased as in optax's scale_by_muon, rather than
            the sum m = mu m + g.
        dtype: The dtype of Newton-Schulz. bfloat16 is faster and less accurate.
        chunk: The most matrices per device per matmul of Newton-Schulz, or None for all. A bigger chunk runs
            fewer, larger matmuls but holds more intermediates: on TPU, 1 keeps them in on-chip memory, and on GPU,
            None runs fastest.

    Raises:
        ValueError: wrt picks a vector or a scalar.
    """

    momentum: float = jax.tree.static(default=0.95, kw_only=True)
    ns_steps: int = jax.tree.static(default=5, kw_only=True)
    dtype: jax.typing.DTypeLike = jax.tree.static(default=jnp.float32, kw_only=True)
    chunk: int | None = jax.tree.static(default=1, kw_only=True)
    lr_scale: Callable[[int, int], float] = jax.tree.static(default=spectral_scale, kw_only=True)
    bias_correction: bool = jax.tree.static(default=False, kw_only=True)

    def init(self, p: jt.PyTree) -> jt.PyTree:
        leaves = jax.tree.leaves_with_path(p, is_leaf=module.is_variable)
        if vectors := [jax.tree_util.keystr(k, simple=True, separator="/") for k, x in leaves if x.value.ndim - _layers(x) < 2]:
            raise ValueError(f"Muon orthogonalizes matrices, and its wrt picks the vectors {vectors}: list a rule for them, such as jm.AdamW, before it")
        return super().init(p)

    def direction(self, g: jt.PyTree, s: jt.PyTree, step: Count) -> tuple[jt.PyTree, jt.PyTree]:
        mu, t = self.momentum, jnp.float32(step + 1)
        new = 1.0 - mu if self.bias_correction else 1.0
        s = jax.tree.map(lambda b, g: (mu * b + new * g).astype(b.dtype), s, g)

        def nesterov(g: jt.Array, b: jt.Array) -> jt.Array:
            if self.bias_correction:
                g, b = new * g / (1 - mu**t), b / (1 - mu ** (t + 1))
            return g + mu * b

        updates, treedef = jax.tree.flatten(jax.tree.map(nesterov, g, s), is_leaf=module.is_variable)
        matrices = [_matrices(u.value, _layers(u)) for u in updates]
        orders = [list(zip(m.shape[1:], map(str, jax.typeof(m).sharding.spec[1:]))) for m in matrices]
        groups: dict[tuple[tuple[int, str], ...], list[int]] = {}
        for i, order in enumerate(orders):
            groups.setdefault(tuple(sorted(order)), []).append(i)
        for ids in groups.values():
            flips = [orders[i] != orders[ids[0]] for i in ids]
            batch = jnp.concatenate([matrices[i].mT if flip else matrices[i] for i, flip in zip(ids, flips)])
            done = jnp.split(newton_schulz(batch, self.ns_steps, dtype=self.dtype, chunk=self.chunk), np.cumsum([matrices[i].shape[0] for i in ids])[:-1])
            for i, flip, d in zip(ids, flips, done):
                x, n = updates[i].value, _layers(updates[i])
                fan_in, fan_out = (x.shape[-1], x.shape[-2]) if x.ndim - n == 2 else (math.prod(x.shape[n:-1]), x.shape[-1])
                d = jnp.reshape(d.mT if flip else d, x.shape, out_sharding=jax.typeof(x).sharding.spec)
                updates[i] = updates[i].replace(value=d.astype(x.dtype) * self.lr_scale(fan_in, fan_out))
        return treedef.unflatten(updates), s


class Hyperball(module.Module):
    """rule with each Variable held at its norm R at init, in place of weight decay (Wen et al., 2026).

    A Variable holds one norm per layer of its leading axes named "layers", as a loop over the layers does: jm.Stacked
    names one, and each jm.Stacked around it one more. p steps lr * R along rule's direction u / |u| and returns to
    norm R. A Variable (or a layer of one) that is zero at init stays zero: list a plain rule for it before the
    Hyperball.

    Raises:
        ValueError: rule has weight decay (on init, as jm.Optimizer makes the state).
    """

    rule: Rule

    @property
    def wrt(self) -> module.Filter:
        return self.rule.wrt

    def init(self, p: jt.PyTree) -> tuple[jt.PyTree, jt.PyTree]:
        if self.rule.wd:
            raise ValueError("Hyperball holds each norm in place of weight decay: give its rule wd=0")
        return self.rule.init(p), jax.tree.map(lambda x: x.replace(value=_norm(x.value, _layers(x))), p, is_leaf=module.is_variable)

    def apply(self, p: jt.PyTree, g: jt.PyTree, s: jt.PyTree, step: Count, position: Count | Scalar) -> tuple[jt.PyTree, jt.PyTree]:
        u, inner = self.rule.direction(g, s[0], step)
        lr = self.rule.lr(position)

        def project(p: module.Variable, u: module.Variable, radius: module.Variable) -> module.Variable:
            n, r = _layers(p), radius.value
            w = p.value - lr * r * u.value / jnp.maximum(_norm(u.value, n), 1e-30)
            return p.replace(value=(r * w / jnp.maximum(_norm(w, n), 1e-30)).astype(p.value.dtype))

        return jax.tree.map(project, p, u, s[1], is_leaf=module.is_variable), (inner, s[1])


class Frozen(module.Module):
    """Keeps the Variables wrt picks as they are, as optax.set_to_zero does in optax.partition.

    A Variable goes to the first rule that picks it, so list Frozen before a rule that would train the same ones.
    """

    wrt: module.Filter = jax.tree.static(kw_only=True)

    def init(self, p: jt.PyTree) -> tuple[()]:
        return ()

    def apply(self, p: jt.PyTree, g: jt.PyTree, s: tuple[()], step: Count, position: Count | Scalar) -> tuple[jt.PyTree, tuple[()]]:
        return p, s


class Optimizer[M](module.Module):
    """The train state: the model, the step, each rule's state, and the static rules.

    A Variable goes to the first rule whose wrt picks it.

    Raises:
        ValueError: A rule's regex wrt picks no Param, or no rule picks some Param (keep those as they are with
            Frozen).
    """

    model: M
    step: jt.Int[jt.Array, ""]
    state: tuple[jt.PyTree, ...]
    rules: tuple[Rule | Hyperball | Frozen, ...]

    def __init__(self, model: M, *rules: Rule | Hyperball | Frozen) -> None:
        *parts, rest = module.split(model, *(r.wrt for r in rules))

        if idle := [f"{type(r).__name__}(wrt={r.wrt!r})" for r, part in zip(rules, parts) if isinstance(r.wrt, str) and not jax.tree.leaves(part, is_leaf=module.is_variable)]:
            raise ValueError(f"{', '.join(idle)} picks no Param")
        leaves = jax.tree.leaves_with_path(rest, is_leaf=module.is_variable)
        if untrained := [jax.tree_util.keystr(p, simple=True, separator="/") for p, x in leaves if isinstance(x, module.Param)]:
            raise ValueError(f"no rule picks the Params {untrained}: give them a rule, or keep them as they are with jm.Frozen")
        self.model, self.rules = model, rules
        self.step = jnp.zeros((), jnp.int32, out_sharding=jax.P())
        self.state = tuple(r.init(part) for r, part in zip(rules, parts))

    @jax.named_scope("Optimizer.update")
    def update(self, grads: M, model: M | None = None, *, position: Count | Scalar | None = None) -> Self:
        """Returns the state after each rule steps its Variables.

        Args:
            grads: The gradients, with the structure of the model.
            model: The model to step instead of self.model, as one with BatchNorm's updated statistics.
            position: Where each rule reads its learning rate Schedule instead of at self.step, as the count of the
                examples or tokens seen before this update (self.step is the count of the updates before it): a
                traced int or float32 scalar, so a new value does not compile again. The params of the Schedule are
                then in its unit. Bias correction keeps the step. A count past 2**31 does not fit an int32: give it
                as a float32.
        """
        filters = [r.wrt for r in self.rules]
        *parts, rest = module.split(self.model if model is None else model, *filters)
        *grads_parts, _ = module.split(grads, *filters)
        at = self.step if position is None else position
        out = [r.apply(p, g, s, self.step, at) for r, p, g, s in zip(self.rules, parts, grads_parts, self.state)]
        return self.replace(model=module.merge(rest, *(p for p, _ in out)), step=self.step + 1, state=tuple(s for _, s in out))

    @jax.named_scope("Optimizer.grad_norm")
    def grad_norm(self, grads: M) -> jt.Float[jt.Array, ""]:
        """Returns the global L2 norm of the grads of the Variables that train, in float32.

        The grads of Frozen's Variables, and of the Variables no rule picks (such as BatchNorm's statistics), add
        nothing.
        """
        *parts, _ = module.split(grads, *(r.wrt for r in self.rules))
        return grad_norm([part for r, part in zip(self.rules, parts) if not isinstance(r, Frozen)])

    @jax.named_scope("Optimizer.clip")
    def clip(self, grads: M, max_norm: float) -> M:
        """Returns the floating grads scaled so that self.grad_norm(grads) is at most max_norm."""
        return _clip(grads, self.grad_norm(grads), max_norm)
