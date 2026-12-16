"""Softmax and sigmoid cross-entropy, from logits or fused with the matmul that makes them."""

from collections.abc import Callable
import functools
import math
from typing import Any, Literal, overload

import jax
import jax.numpy as jnp
import jaxtyping as jt

from jaxmage import sharding

type Exclude = tuple[Callable[[Any, Any], jt.Bool[jt.Array, "rows cols"]], Any, Any]
type Scalar = jt.Float[jt.Array, ""]
type Logits = jt.Float[jt.Array, "*shape"]
type Targets = jt.Float[jt.Array, "*shape"] | jt.Int[jt.Array, "*batch"]
type Weight = jt.Float[jt.Array, "cols dim"]


def softmax_loss(z: jt.Float[jt.Array, "*rows vocab"], hot: jt.Bool[jt.Array, "*rows vocab"], z_loss: float) -> tuple[jt.Array, jt.Array]:
    """Returns per-row `lse - z[target] + z_loss * lse^2` and `d/dz` for float32 logits `z` and target mask `hot` (arXiv:2610.31642).

    Stays accurate at any margin of the target over other logits. Without `z_loss`, each row gradient sums to zero up to rounding.
    """
    has_pos = jnp.any(hot, axis=-1)
    top, target = jnp.max(z, axis=-1), jnp.sum(jnp.where(hot, z, 0.0), axis=-1)
    top_safe = jnp.where(jnp.isneginf(top), 0.0, top)
    b = jnp.where(jnp.isfinite(top) & (top >= target), top - target, 0.0)
    e = jnp.where(hot, 0.0, jnp.exp(z - top_safe[..., None]))
    s = jnp.sum(e, axis=-1)
    rest = s + jnp.expm1(-b)
    log_denom = jnp.log1p(rest)
    loss, inv = b + log_denom, 1.0 / (1.0 + rest)
    if not z_loss:
        g = jnp.where(hot, (-s * inv)[..., None], e * inv[..., None])
    else:
        lse = top_safe + log_denom
        k = 2.0 * z_loss * lse
        loss = loss + z_loss * jnp.square(lse)
        g = jnp.where(hot, ((k * jnp.exp(-b) - s) * inv)[..., None], e * ((1.0 + k) * inv)[..., None])
    return jnp.where(has_pos, loss, 0.0), jnp.where(has_pos[..., None], g, 0.0)


def sigmoid_loss(z: jt.Float[jt.Array, "*rows cols"], hot: jt.Bool[jt.Array, "*rows cols"]) -> tuple[jt.Array, jt.Array]:
    """Returns per-row summed sigmoid cross-entropy and `d/dz` for float32 logits `z` and target mask `hot`."""
    away = jnp.where(hot, -z, z)
    return jnp.sum(jax.nn.softplus(away), axis=-1), jnp.where(hot, -1.0, 1.0) * jax.nn.sigmoid(away)


def fused_cross_entropy(
    x: jt.Array,
    w: jt.Array,
    labels: jt.Array,
    mask: jt.Array,
    row_loss: Callable[[jt.Array, jt.Array], tuple[jt.Array, jt.Array]],
    *,
    chunk: int = 2048,
    classes: int | None = None,
    bias: Scalar | None = None,
    exclude: Exclude | None = None,
    correct: bool = False,
) -> tuple[jt.Array, jt.Array | None]:
    """Returns summed cross-entropy of `x w^T` (+ `bias`) over `mask`, and per-row `correct` if requested.

    Processes `chunk` rows per device per step so full logits are never materialized. Gathers `w` except over vocab-only
    mesh axes (`TP_VOCAB`), and zeroes masked rows of `x` so NaN features add zero loss and zero gradient. Rows of `w`
    from `classes` on are padding and receive exact 0 gradient.
    """
    if chunk < 1:
        raise ValueError(f"chunk must be at least 1, got {chunk}")
    shape, spec = x.shape[:-1], jax.typeof(x).sharding.spec
    x, labels, mask = jnp.reshape(x, (-1, x.shape[-1])), jnp.reshape(labels, (-1,)), jnp.reshape(mask, (-1,))
    exclude_fn, row_values, col_values = (None, None, None) if exclude is None else exclude
    row_values = jax.tree.map(lambda a: jnp.reshape(a, (-1, *a.shape[len(shape) :])), row_values)

    def forward(x: jt.Array, w: jt.Array, b: jt.Array | None, y: jt.Array, m: jt.Array, rv: Any, cv: Any) -> tuple[tuple[jt.Array, jt.Array | None], tuple[jt.Array, jt.Array, jt.Array | None]]:
        sh, n = jax.typeof(x).sharding, x.shape[0]
        mesh, rows = sh.mesh, sharding.mesh_axes(sh.spec[:-1])
        vocab = tuple(a for a in sharding.mesh_axes(jax.typeof(w).sharding.spec[:1]) if a not in rows) or None
        shards = math.prod(mesh.shape[a] for a in rows)
        for a in mesh.explicit_axes:
            if a not in rows + (vocab or ()) and n % (mesh.shape[a] * shards) == 0:
                rows, shards = (*rows, a), shards * mesh.shape[a]
        x, y, m, rv = jax.tree.map(lambda a: jax.reshard(a, jax.P(rows, *(None,) * (a.ndim - 1))), (x, y, m, rv))
        cv = jax.tree.map(lambda a: jax.reshard(a, jax.P(vocab, *(None,) * (a.ndim - 1))), cv)
        steps = math.ceil(n // shards / chunk)
        size, cut = math.ceil(n // shards / steps), classes is not None and classes < w.shape[0] and vocab is None
        cols = classes if cut and classes is not None else w.shape[0]
        ids = jnp.arange(cols, out_sharding=jax.P(vocab))
        whole = jax.reshard(w.astype(x.dtype), jax.P(vocab, None))
        w_use = whole[:cols] if cut else whole

        def one_chunk(xc: jt.Array, yc: jt.Array, mc: jt.Array, rc: Any) -> tuple[jt.Array, jt.Array | None, jt.Array, jt.Array, jt.Array | None]:
            # Store masked xc once so XLA doesn't fuse the mask into both dots with smaller tiles.
            xc = jax.lax.optimization_barrier(jnp.where(mc[:, None], xc, 0.0))
            z = jnp.dot(xc, w_use.T, preferred_element_type=jnp.float32, out_sharding=jax.P(rows, vocab))
            z = z if b is None else z + b
            keep = None if classes is None or classes == w.shape[0] or cut else ids < classes
            if exclude_fn is not None:
                ex = exclude_fn(rc, cv)
                ex = ex[:, :cols] if cut else ex
                keep = ~ex if keep is None else keep & ~ex
            z = z if keep is None else jnp.where(keep, z, -jnp.inf)
            hot = yc[:, None] == ids
            loss, g = row_loss(z, hot if keep is None else hot & keep)
            g = jnp.where(mc[:, None], g, 0.0)
            dl = g.astype(x.dtype)
            dw = jnp.dot(dl.T, xc, preferred_element_type=jnp.float32, out_sharding=jax.P(vocab, None, unreduced=set(rows)))
            dx = jnp.dot(dl, w_use, preferred_element_type=jnp.float32, out_sharding=jax.P(rows, None, unreduced=set(vocab or ())))
            dx = (dx if vocab is None else jax.reshard(dx, jax.P(rows, None))).astype(x.dtype)
            ok = None
            if correct:
                top = z == jnp.max(z, axis=-1, keepdims=True)
                first = jnp.min(jnp.where(top if keep is None else top & keep, ids, w.shape[0]), axis=-1)
                ok = mc & (first == yc) & (yc < w.shape[0])
            return dw, None if b is None else jnp.sum(g), jnp.sum(jnp.where(mc, loss, 0.0)), dx, ok

        if steps == 1:
            dw, db, total, dx, ok = one_chunk(x, y, m, rv)
        else:

            def chunk_rows(a: jt.Array) -> jt.Array:
                per, tail = a.shape[0] // shards, a.shape[1:]
                x3 = jnp.reshape(a, (shards, per, *tail))
                if steps * size > per:
                    x3 = jnp.pad(x3, [(0, 0), (0, steps * size - per), *((0, 0),) * len(tail)])
                grid = jnp.swapaxes(jnp.reshape(x3, (shards, steps, size, *tail)), 0, 1)
                return jnp.reshape(grid, (steps, shards * size, *tail), out_sharding=jax.P(None, rows, *(None,) * len(tail)))

            def unchunk(a: jt.Array) -> jt.Array:
                tail, rest = a.shape[2:], (None,) * (a.ndim - 2)
                split = jnp.reshape(a, (steps, shards, size, *tail), out_sharding=jax.P(None, rows, None, *rest))
                flat = jnp.reshape(jnp.swapaxes(split, 0, 1), (shards, steps * size, *tail))
                if steps * size > n // shards:
                    flat = flat[:, : n // shards]
                return jnp.reshape(flat, (n, *tail), out_sharding=jax.P(rows, *rest))

            def step(carry: tuple[jt.Array, jt.Array | None, jt.Array], c: tuple[Any, ...]) -> tuple[tuple[jt.Array, jt.Array | None, jt.Array], tuple[jt.Array, jt.Array | None]]:
                dw, db, total = carry
                cdw, cdb, closs, dx, ok = one_chunk(*c)
                return (dw + cdw, None if db is None or cdb is None else db + cdb, total + closs), (dx, ok)

            init = (jnp.zeros(w_use.shape, jnp.float32, out_sharding=jax.P(vocab, None, unreduced=set(rows))), None if b is None else jnp.float32(0.0), jnp.float32(0.0))
            (dw, db, total), (dx, ok) = jax.lax.scan(step, init, jax.tree.map(chunk_rows, (x, y, m, rv)))
            dx, ok = unchunk(dx), None if ok is None else unchunk(ok)
        if cut:
            dw = jnp.pad(dw, [(0, w.shape[0] - cols), (0, 0)])
        ok = None if ok is None else jax.reshard(ok, jax.P(*sh.spec[:-1]))
        return (total, ok), (jax.reshard(dx, sh), jax.reshard(dw, jax.typeof(w).sharding), db)

    @jax.custom_vjp
    def run(x: jt.Array, w: jt.Array, b: jt.Array | None, y: jt.Array, m: jt.Array, rv: Any, cv: Any) -> tuple[jt.Array, jt.Array | None]:
        return forward(x, w, b, y, m, rv, cv)[0]

    def backward(grads: tuple[jt.Array, jt.Array, jt.Array | None], cotangents: tuple[jt.Array, Any]) -> tuple[Any, ...]:
        g, (dx, dw, db) = cotangents[0], grads
        db_out = None if db is None or bias is None else (g * db).astype(bias.dtype)
        return (g * dx).astype(x.dtype), (g * dw).astype(w.dtype), db_out, None, None, None, None

    run.defvjp(forward, backward)
    total, ok = run(x, w, bias, labels, mask, row_values, col_values)
    return total, None if ok is None else jnp.reshape(ok, shape, out_sharding=jax.P(*spec[:-1]))


@overload
def cross_entropy(
    logits: jt.Float[jt.Array, "*batch vocab"],
    labels: Targets,
    weight: Weight | None = None,
    *,
    mask: jt.Bool[jt.Array, "*batch"] | bool = True,
    z_loss: float = 0.0,
    chunk: int = 2048,
    classes: int | None = None,
    exclude: Exclude | None = None,
    return_correct: Literal[False] = False,
) -> Scalar: ...


@overload
def cross_entropy(
    logits: jt.Float[jt.Array, "*batch vocab"],
    labels: Targets,
    weight: Weight | None = None,
    *,
    mask: jt.Bool[jt.Array, "*batch"] | bool = True,
    z_loss: float = 0.0,
    chunk: int = 2048,
    classes: int | None = None,
    exclude: Exclude | None = None,
    return_correct: Literal[True],
) -> tuple[Scalar, jt.Bool[jt.Array, "*batch"]]: ...


@jax.named_scope("cross_entropy")
def cross_entropy(
    logits: jt.Float[jt.Array, "*batch vocab"],
    labels: Targets,
    weight: Weight | None = None,
    *,
    mask: jt.Bool[jt.Array, "*batch"] | bool = True,
    z_loss: float = 0.0,
    chunk: int = 2048,
    classes: int | None = None,
    exclude: Exclude | None = None,
    return_correct: bool = False,
) -> Scalar | tuple[Scalar, jt.Bool[jt.Array, "*batch"]]:
    """Returns mean softmax cross-entropy (+ `z_loss * lse^2`) over masked positions, in float32.

    With `weight` `(vocab, dim)`, `logits` are features `x` and `x weight^T` runs chunked via `fused_cross_entropy`
    (supporting `chunk`, `classes`, `exclude`, and `return_correct`). Negative integer labels are ignored; labels
    >= `classes` (or vocab) produce NaN loss and gradients. Without `weight`, `labels` may also be float probabilities.
    """
    if weight is None and (exclude is not None or return_correct):
        raise ValueError("exclude and return_correct need weight: without it, set excluded logits to -inf and compare argmax")
    spec, soft = jax.typeof(logits).sharding.spec, jnp.issubdtype(labels.dtype, jnp.floating)
    rows = jax.P(*spec[:-1])
    if soft and weight is not None:
        raise ValueError("given weight, labels are class ids, not probabilities")
    vocab, want = logits.shape[-1] if weight is None else weight.shape[0], logits.shape if soft else logits.shape[:-1]
    if labels.shape != want:
        raise ValueError(f"labels shape {labels.shape} does not match expected {want}")
    if classes is not None and classes <= 0:
        raise ValueError(f"classes must be at least 1, got {classes}")
    if classes is not None and classes > vocab:
        raise ValueError(f"classes is {classes}, more than the vocab of {vocab}")
    labels = jax.reshard(labels, spec if soft else rows)
    valid = jnp.float32(1.0)
    if soft:
        m = jax.reshard(jnp.broadcast_to(jnp.asarray(mask, bool), logits.shape[:-1]), rows)
    else:
        labels = labels.astype(jnp.int32)
        m = (labels >= 0) if mask is True else jax.reshard(jnp.broadcast_to(jnp.asarray(mask, bool), logits.shape[:-1]), rows) & (labels >= 0)
        valid = jnp.where(jnp.any(m & (labels >= (vocab if classes is None else classes))), jnp.nan, 1.0)
    count = jnp.maximum(jnp.sum(m, dtype=jnp.float32), 1.0)
    if weight is not None:
        loss, correct = fused_cross_entropy(logits, weight, labels, m, functools.partial(softmax_loss, z_loss=z_loss), chunk=chunk, classes=classes, exclude=exclude, correct=return_correct)
        return (loss / count * valid, correct) if correct is not None else loss / count * valid
    lf = jnp.where(m[..., None], logits.astype(jnp.float32), 0.0)
    if classes is not None and classes < vocab:
        lf = jnp.where(jnp.arange(vocab, out_sharding=jax.P(spec[-1])) < classes, lf, -jnp.inf)
    if soft:
        p = jnp.where(m[..., None], labels.astype(jnp.float32), 0.0)
        k = jax.nn.one_hot(jnp.argmax(lf, axis=-1), vocab, dtype=bool, out_sharding=spec)
        top = jnp.sum(jnp.where(k, lf, 0.0), axis=-1)
        d = jnp.where(k, 0.0, lf - jnp.where(jnp.isneginf(top), 0.0, top)[..., None])
        log_denom = jnp.log1p(jnp.sum(jnp.where(k, 0.0, jnp.exp(d)), axis=-1))
        loss = jnp.sum(p, axis=-1) * log_denom - jnp.sum(jnp.where(k | (p == 0.0), 0.0, d * p), axis=-1)
        if z_loss:
            loss = loss + z_loss * jnp.square(top + log_denom)
    else:
        limit = vocab if classes is None else classes
        loss = softmax_loss(lf, jax.nn.one_hot(jnp.minimum(labels, limit - 1), vocab, dtype=bool, out_sharding=spec), z_loss)[0]
    return jnp.sum(jnp.where(m, loss, 0.0)) / count * valid


@overload
def sigmoid_cross_entropy(
    logits: Logits,
    labels: Targets,
    weight: Weight | None = None,
    *,
    mask: jt.Bool[jt.Array, "*shape"] | bool = True,
    chunk: int = 2048,
    classes: int | None = None,
    bias: Scalar | None = None,
    exclude: Exclude | None = None,
    return_correct: Literal[False] = False,
) -> Scalar: ...


@overload
def sigmoid_cross_entropy(
    logits: Logits,
    labels: Targets,
    weight: Weight | None = None,
    *,
    mask: jt.Bool[jt.Array, "*shape"] | bool = True,
    chunk: int = 2048,
    classes: int | None = None,
    bias: Scalar | None = None,
    exclude: Exclude | None = None,
    return_correct: Literal[True],
) -> tuple[Scalar, jt.Bool[jt.Array, "*batch"]]: ...


@jax.named_scope("sigmoid_cross_entropy")
def sigmoid_cross_entropy(
    logits: Logits,
    labels: Targets,
    weight: Weight | None = None,
    *,
    mask: jt.Bool[jt.Array, "*shape"] | bool = True,
    chunk: int = 2048,
    classes: int | None = None,
    bias: Scalar | None = None,
    exclude: Exclude | None = None,
    return_correct: bool = False,
) -> Scalar | tuple[Scalar, jt.Bool[jt.Array, "*batch"]]:
    """Returns per-row summed sigmoid cross-entropy (SigLIP loss), averaged over active rows, in float32.

    With `weight` `(cols, dim)`, `logits` are features `x` and `x weight^T` (+ `bias`) runs chunked via
    `fused_cross_entropy` (supporting `chunk`, `classes`, `bias`, `exclude`, and `return_correct`). Negative integer
    labels mean no positive column; labels >= `classes` produce NaN. Without `weight`, `labels` are targets in [0, 1].
    """
    if weight is None and logits.ndim < 2:
        raise ValueError(f"the logits of shape {logits.shape} have no axis of columns: give one logit per row as (*rows, 1)")
    if weight is None and (bias is not None or exclude is not None or return_correct):
        raise ValueError("bias, exclude and return_correct need weight: without it, add the bias to the logits and put the pairs outside mask")
    if weight is not None and jnp.issubdtype(labels.dtype, jnp.floating):
        raise ValueError("given weight, labels are class ids, not probabilities")
    spec, shape, cols = jax.typeof(logits).sharding.spec, logits.shape, logits.shape[-1] if weight is None else weight.shape[0]
    if classes is not None and classes <= 0:
        raise ValueError(f"classes must be at least 1, got {classes}")
    if classes is not None and classes > cols:
        raise ValueError(f"classes is {classes}, more than the {cols} columns")
    if weight is not None:
        spec, shape = jax.P(*spec[:-1]), shape[:-1]
    if labels.shape != shape:
        raise ValueError(f"labels shape {labels.shape} does not match expected {shape}")
    m = jnp.ones(shape, bool, out_sharding=spec) if mask is True else jax.reshard(jnp.broadcast_to(jnp.asarray(mask, bool), shape), spec)
    labels = jax.reshard(labels, spec)
    if weight is None and classes is not None and classes < cols:
        m = m & (jnp.arange(cols, out_sharding=jax.P(spec[-1])) < classes)
    count = jnp.maximum(jnp.sum(jnp.any(m, axis=-1) if weight is None else m, dtype=jnp.float32), 1.0)
    if weight is not None:
        labels = labels.astype(jnp.int32)
        valid = jnp.where(jnp.any(m & (labels >= (cols if classes is None else classes))), jnp.nan, 1.0)
        loss, correct = fused_cross_entropy(logits, weight, labels, m, sigmoid_loss, chunk=chunk, classes=classes, bias=bias, exclude=exclude, correct=return_correct)
        return (loss / count * valid, correct) if correct is not None else loss / count * valid
    z, y = jnp.where(m, logits.astype(jnp.float32), 0.0), jnp.where(m, labels.astype(jnp.float32), 0.0)
    loss = jnp.where(y == 0.0, 0.0, y * jax.nn.softplus(-z)) + jnp.where(y == 1.0, 0.0, (1.0 - y) * jax.nn.softplus(z))
    return jnp.sum(jnp.where(m, loss, 0.0)) / count
