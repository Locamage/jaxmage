"""Compute softmax and sigmoid cross-entropy from logits or fused with the projection matmul."""

from collections.abc import Callable
import math
from typing import Any

import jax
import jax.numpy as jnp
import jaxtyping as jt

type Scalar = jt.Float32[jt.Array, ""]
type Bias = jt.Float[jt.ArrayLike, ""]
type Features = jt.Float[jt.Array, "*rows dim"]
type Labels = jt.Int[jt.ArrayLike, "*rows"]
type RowMask = jt.Bool[jt.ArrayLike, "#*rows"]
type EntryMask = jt.Bool[jt.ArrayLike, "#*rows #cols"] | jt.Bool[jt.ArrayLike, ""]
type VocabTargets = jt.Float[jt.ArrayLike, "*rows vocab"] | jt.Bool[jt.ArrayLike, "*rows vocab"]
type ColTargets = jt.Float[jt.ArrayLike, "*rows cols"] | jt.Bool[jt.ArrayLike, "*rows cols"]
type Exclude = tuple[Callable[[Any, Any], jt.Bool[jt.Array, "rows cols"]], Any, Any] | None
type RowLoss = Callable[[jt.Float32[jt.Array, "*rows cols"], jt.Bool[jt.Array, "*rows cols"]], tuple[jt.Float32[jt.Array, "..."], jt.Float32[jt.Array, "*rows cols"]]]


def _and(lhs: Any, rhs: Any) -> Any:
    if lhs is None or rhs is None:
        return rhs if lhs is None else lhs
    return lhs & rhs


def _mask(x: jt.Array, mask: jt.Array | None, fill: float = 0.0) -> jt.Array:
    return x if mask is None else jnp.where(mask, x, fill)


# completely neon generated, but running equivalence tests and fixes based upon the softmax large logits bug: https://arxiv.org/pdf/2610.31642
def softmax_loss(
    z: jt.Float[jt.Array, "*rows vocab"], targets: jt.Float[jt.Array, "*rows vocab"] | jt.Bool[jt.Array, "*rows vocab"], z_loss: float = 0.0
) -> tuple[jt.Float32[jt.Array, "*rows"], jt.Float32[jt.Array, "*rows vocab"]]:
    """Return per-row softmax cross-entropy with optional `z_loss` and `d/dz` (arXiv:2610.31642)."""
    assert z.shape == targets.shape and z.ndim >= 1, f"z{z.shape} and targets{targets.shape} must match with ndim >= 1"
    assert z_loss >= 0.0, f"z_loss must be >= 0, got {z_loss}"
    z = z.astype(jnp.float32)
    top = jnp.max(z, axis=-1)
    top_safe = jnp.where(jnp.isneginf(top), 0.0, top)
    shifted = z - top_safe[..., None]

    if targets.dtype == jnp.bool_:
        has_pos, target = jnp.sum(targets.astype(jnp.float32), axis=-1) > 0, jnp.sum(jnp.where(targets, z, 0.0), axis=-1)
        margin, exp_z = jnp.where(jnp.isfinite(top) & (top >= target), top - target, 0.0), jnp.where(targets, 0.0, jnp.exp(shifted))
        exp_sum = jnp.sum(exp_z, axis=-1)
        rest = exp_sum + jnp.expm1(-margin)
        log_denom, inv = jnp.log1p(rest), 1.0 / (1.0 + rest)
        lse = top_safe + log_denom
        z_scale, loss = (2.0 * z_loss * lse, margin + log_denom + z_loss * jnp.square(lse)) if z_loss else (0.0, margin + log_denom)
        pos_grad, neg_scale = ((z_scale * jnp.exp(-margin) - exp_sum) * inv, (1.0 + z_scale) * inv) if z_loss else (-exp_sum * inv, inv)
        return jnp.where(has_pos, loss, 0.0), jnp.where(has_pos[..., None], jnp.where(targets, pos_grad[..., None], exp_z * neg_scale[..., None]), 0.0)

    is_max = (shifted == 0.0) & jnp.isfinite(top[..., None])
    max_count, exp_z = jnp.sum(is_max.astype(jnp.float32), axis=-1), jnp.where(is_max, 0.0, jnp.exp(shifted))
    exp_sum, safe_count = jnp.sum(exp_z, axis=-1), jnp.where(max_count > 0.0, max_count, 1.0)
    denom, log_z = jnp.where(max_count + exp_sum > 0.0, max_count + exp_sum, 1.0)[..., None], jnp.where(max_count > 0.0, jnp.log(safe_count) + jnp.log1p(exp_sum / safe_count), 0.0)
    max_targets, rest_targets = jnp.sum(jnp.where(is_max, targets, 0.0), axis=-1), jnp.sum(jnp.where(is_max, 0.0, targets), axis=-1)
    total_targets = max_targets + rest_targets
    loss, lse = total_targets * log_z - jnp.sum(jnp.where(targets == 0.0, 0.0, shifted * targets), axis=-1), top_safe + log_z
    z_scale, loss = ((2.0 * z_loss * lse)[..., None], loss + z_loss * jnp.square(lse)) if z_loss else (0.0, loss)
    grad_max = ((max_targets[..., None] - targets * max_count[..., None]) + (rest_targets[..., None] - targets * exp_sum[..., None]) + z_scale) / denom
    return loss, jnp.where(is_max, grad_max, exp_z * ((total_targets[..., None] + z_scale) / denom) - targets)


def sigmoid_loss(
    z: jt.Float[jt.Array, "*rows cols"], targets: jt.Float[jt.Array, "*rows cols"] | jt.Bool[jt.Array, "*rows cols"], mask: jt.Bool[jt.Array, "#*rows #cols"] | None = None, axis: int | None = -1
) -> tuple[jt.Float32[jt.Array, "..."], jt.Float32[jt.Array, "*rows cols"]]:
    """Return summed float32 sigmoid cross-entropy along `axis` and `d/dz` for bool or continuous targets."""
    assert z.shape == targets.shape and z.ndim >= 1, f"z{z.shape} and targets{targets.shape} must match with ndim >= 1"
    z = z.astype(jnp.float32)
    y, is_pos, exp_neg = targets.astype(jnp.float32), z >= 0.0, jnp.exp(-jnp.abs(z))
    term = jnp.where(is_pos, jnp.where(y == 1.0, 0.0, (1.0 - y) * z), jnp.where(y == 0.0, 0.0, -y * z))
    grad = jnp.where(is_pos, (1.0 - y) - y * exp_neg, (1.0 - y) * exp_neg - y) / (1.0 + exp_neg)
    return jnp.sum(_mask(jnp.log1p(exp_neg) + term, mask), axis=axis), _mask(grad, mask)


def _dense(logits: jt.Float[jt.Array, "*rows cols"], labels: Labels | VocabTargets | ColTargets, mask: RowMask | EntryMask, classes: int | None, z_loss: float | None) -> Scalar:
    """Compute float32 softmax (`z_loss` is float) or sigmoid (`z_loss` is None) cross-entropy with analytic backward."""
    assert logits.ndim >= 1, f"logits must have at least 1 dim, got {logits.shape}"
    spec, cols = jax.typeof(logits).sharding.spec, logits.shape[-1]
    assert not spec.unreduced, f"logits must not be unreduced, got {spec}"
    spec = jax.P(*spec.partitions)
    logits = jax.reshard(logits, spec)
    labels_arr, is_sigmoid = jnp.asarray(labels), z_loss is None
    soft = labels_arr.shape == logits.shape and (is_sigmoid or jnp.issubdtype(labels_arr.dtype, jnp.floating) or labels_arr.dtype == jnp.bool_)
    if (classes is not None and not 1 <= classes <= cols) or not (soft or (not is_sigmoid and labels_arr.shape == logits.shape[:-1] and jnp.issubdtype(labels_arr.dtype, jnp.integer))):
        raise ValueError(f"invalid classes={classes} or labels={labels_arr.dtype}{labels_arr.shape} for logits{logits.shape}")

    limit, row_spec = cols if classes is None else classes, jax.P(*spec[:-1])
    col_mask = None if limit == cols else jnp.arange(cols, out_sharding=jax.P(spec[-1])) < limit
    mask_shape, mask_spec = (logits.shape, spec) if is_sigmoid else (logits.shape[:-1], row_spec)
    active = None if mask is True else jnp.asarray(jnp.broadcast_to(jnp.asarray(mask, bool), mask_shape), out_sharding=mask_spec)

    if soft:
        active, col_mask = (_and(active, col_mask), None) if is_sigmoid else (active, col_mask)
        full_mask, valid = active if is_sigmoid or active is None else active[..., None], 1.0
        targets = _mask(jnp.asarray(labels_arr, jnp.float32, out_sharding=spec), _and(full_mask, col_mask))
    else:
        labels_arr = jnp.asarray(labels_arr, jnp.int32, out_sharding=row_spec)
        active = _and(active, labels_arr >= 0)
        full_mask, valid = active[..., None], jnp.where(jnp.sum((active & (labels_arr >= limit)).astype(jnp.float32)) > 0, jnp.nan, 1.0)
        targets = jax.nn.one_hot(jnp.minimum(labels_arr, limit - 1), cols, dtype=bool, out_sharding=spec)

    row_mask = active if not is_sigmoid else None
    if is_sigmoid and active is not None and mask is not True:
        row_mask = jnp.sum(active, axis=-1, dtype=jnp.float32) > 0
    scale = valid / (jnp.float32(max(math.prod(logits.shape[:-1]), 1)) if row_mask is None else jnp.maximum(jnp.sum(row_mask, dtype=jnp.float32), 1.0))

    def fwd(z: jt.Array) -> tuple[Scalar, jt.Float32[jt.Array, "*rows cols"]]:
        z = _mask(z.astype(jnp.float32), full_mask)
        loss, grad_z = sigmoid_loss(z, targets, active, None) if z_loss is None else softmax_loss(_mask(z, col_mask, -jnp.inf), targets, z_loss)
        return jnp.sum(loss if z_loss is None else _mask(loss, active)) * scale, grad_z if z_loss is None else _mask(grad_z, full_mask)

    run: Any = jax.custom_vjp(lambda z: fwd(z)[0])
    run.defvjp(fwd, lambda grad_z, cotangent: (((cotangent * scale) * grad_z).astype(logits.dtype),))
    return run(logits)


@jax.named_scope("fused_loss")
def fused_loss(
    x: Features,
    labels: Labels,
    weight: jt.Float[jt.Array, "cols dim"],
    row_loss: RowLoss = softmax_loss,
    *,
    mask: RowMask = True,
    chunk: int = 2048,
    classes: int | None = None,
    bias: Bias | None = None,
    exclude: Exclude = None,
) -> tuple[Scalar, jt.Bool[jt.Array, "*rows"]]:
    """Return `(loss, correct)` from chunked `x weight^T` (+ `bias`) with `row_loss` without materializing logits."""
    assert x.ndim >= 2 and weight.ndim == 2 and x.shape[-1] == weight.shape[1], f"incompatible x{x.shape} and weight{weight.shape}"
    row_shape, y = x.shape[:-1], jnp.asarray(labels)
    if chunk < 1 or (classes is not None and not 1 <= classes <= weight.shape[0]) or not jnp.issubdtype(y.dtype, jnp.integer) or y.shape != row_shape:
        raise ValueError(f"need chunk >= 1, classes in [1, {weight.shape[0]}], integer labels of shape {row_shape}; got chunk={chunk}, classes={classes}, labels={y.dtype}{y.shape}")
    bias_in, mask_in = None if bias is None else jnp.asarray(bias), None if mask is True else jnp.broadcast_to(jnp.asarray(mask, bool), row_shape)
    assert bias_in is None or bias_in.ndim == 0, f"bias must be scalar, got {bias_in.shape}"
    exclude_fn, row_vals_in, col_vals_in = (None, None, None) if exclude is None else exclude
    x_spec, w_spec = jax.typeof(x).sharding.spec, jax.typeof(weight).sharding.spec
    assert not x_spec.unreduced and not w_spec.unreduced, f"x and weight must not be unreduced, got {x_spec}, {w_spec}"
    x_spec, w_spec = jax.P(*x_spec.partitions), jax.P(*w_spec.partitions)
    x, weight = jax.reshard(x, x_spec), jax.reshard(weight, w_spec)

    def fwd(x: jt.Array, w: jt.Array, bias_arr: jt.Array | None, y: jt.Array, row_mask: jt.Array | None, row_vals: Any, col_vals: Any) -> tuple[Any, Any]:
        row_axes = tuple(jax.tree.leaves(x_spec[:-1]))
        vocab_axes = tuple(axis for axis in jax.tree.leaves(w_spec[:1]) if axis not in row_axes) or None
        row_spec, col_spec = jax.P(row_axes), jax.P(vocab_axes)
        dw_spec, row_unreduced = jax.P(vocab_axes, None, unreduced=set(row_axes)), jax.P(unreduced=set(row_axes))
        all_unreduced = jax.P(unreduced=set(row_axes) | set(vocab_axes or ()))

        num_rows, vocab_size, limit = math.prod(row_shape), w.shape[0], w.shape[0] if classes is None else classes
        cols = limit if vocab_axes is None else vocab_size

        def flatten_row(arr: jt.Array) -> jt.Array:
            assert arr.shape[: len(row_shape)] == row_shape, f"expected leading shape {row_shape}, got {arr.shape}"
            return jnp.reshape(arr, (num_rows, *arr.shape[len(row_shape) :]), out_sharding=row_spec)

        x_flat, y_flat, mask_flat, row_vals_flat = jax.tree.map(flatten_row, (x, y, row_mask, row_vals))
        mask_flat = mask_flat if row_loss is sigmoid_loss else _and(mask_flat, y_flat >= 0)

        def align_col(arr: Any) -> jt.Array:
            aligned = jnp.asarray(arr, out_sharding=col_spec if jnp.ndim(arr) else jax.P())
            assert aligned.ndim == 0 or aligned.shape[0] == vocab_size, f"exclude col_vals dim 0 ({aligned.shape[0]}) must match vocab ({vocab_size})"
            return aligned[:cols] if cols < vocab_size and aligned.ndim else aligned

        col_vals = jax.tree.map(align_col, col_vals)
        col_ids = jnp.arange(cols, out_sharding=col_spec)
        col_mask = None if limit == cols else col_ids < limit
        w = w.astype(x.dtype) if w.dtype.itemsize > x.dtype.itemsize else w
        w_chunk = _mask(jax.reshard(w, col_spec)[:cols].astype(x.dtype), None if col_mask is None else col_mask[:, None])

        def one_chunk(carry: Any, x_chunk: jt.Array, y_chunk: jt.Array, mask_chunk: jt.Array | None, row_vals_chunk: Any) -> tuple[Any, Any]:
            x_chunk = x_chunk if mask_chunk is None else jax.lax.optimization_barrier(jnp.where(mask_chunk[:, None], x_chunk, 0.0))
            z = jax.lax.dot_general(x_chunk, w_chunk, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32, out_sharding=jax.P(row_axes, vocab_axes))
            valid_cols = _and(col_mask, None if exclude_fn is None else ~exclude_fn(row_vals_chunk, col_vals))
            z = _mask(z if bias_arr is None else z + bias_arr, valid_cols, -jnp.inf)

            loss, grad_logits = row_loss(z, _and(y_chunk[:, None] == col_ids, valid_cols))
            best = jnp.min(jnp.where(_and(z == jnp.max(z, axis=-1, keepdims=True), valid_cols), col_ids, vocab_size), axis=-1)
            matched = _and(mask_chunk, (best == y_chunk) & (y_chunk < vocab_size))

            grad_logits = _mask(grad_logits, None if mask_chunk is None else mask_chunk[:, None])
            grad_cast = grad_logits.astype(x.dtype)
            dw = jax.lax.dot_general(grad_cast, x_chunk, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32, out_sharding=dw_spec)
            dx = jax.lax.dot_general(grad_cast, w_chunk, (((1,), (0,)), ((), ())), preferred_element_type=x.dtype if vocab_axes is None else jnp.float32, out_sharding=row_spec).astype(x.dtype)
            delta = (dw, None if bias_arr is None else jnp.einsum("ij->", grad_logits, out_sharding=all_unreduced), jnp.einsum("i->", _mask(loss, mask_chunk), out_sharding=row_unreduced))
            return (delta if carry is None else jax.tree.map(jnp.add, carry, delta)), (dx, matched)

        row_shards = math.prod(jax.sharding.get_abstract_mesh().shape[axis] for axis in row_axes)
        assert num_rows % row_shards == 0, f"rows ({num_rows}) must be divisible by row shards ({row_shards})"
        local_rows = num_rows // row_shards
        steps = max(1, math.ceil(local_rows / chunk))
        if steps == 1:
            (dw, db, total), (dx, matched) = one_chunk(None, x_flat, y_flat, mask_flat, row_vals_flat)
        else:
            chunk_size = math.ceil(local_rows / steps)
            pad = steps * chunk_size - local_rows
            mask_src = jnp.ones((num_rows,), bool, out_sharding=row_spec) if mask_flat is None and pad else mask_flat

            def pack(arr: jt.Array) -> jt.Array:
                tiled = jnp.reshape(arr, (row_shards, local_rows, *arr.shape[1:]), out_sharding=jax.P(row_axes, None))
                padded = jnp.pad(tiled, [(0, 0), (0, pad), *((0, 0),) * (arr.ndim - 1)]) if pad else tiled
                swapped = jnp.swapaxes(jnp.reshape(padded, (row_shards, steps, chunk_size, *arr.shape[1:]), out_sharding=jax.P(row_axes, None, None)), 0, 1)
                return jnp.reshape(swapped, (steps, row_shards * chunk_size, *arr.shape[1:]), out_sharding=jax.P(None, row_axes))

            def unpack(arr: jt.Array) -> jt.Array:
                swapped = jnp.swapaxes(jnp.reshape(arr, (steps, row_shards, chunk_size, *arr.shape[2:]), out_sharding=jax.P(None, row_axes, None)), 0, 1)
                return jnp.reshape(swapped, (row_shards, steps * chunk_size, *arr.shape[2:]), out_sharding=jax.P(row_axes, None))[:, :local_rows]

            dw0, total0 = jnp.zeros(w_chunk.shape, jnp.float32, out_sharding=dw_spec), jnp.zeros((), jnp.float32, out_sharding=row_unreduced)
            carry0 = (dw0, None if bias_arr is None else jnp.zeros((), jnp.float32, out_sharding=all_unreduced), total0)
            (dw, db, total), (dx, matched) = jax.lax.scan(lambda carry, item: one_chunk(carry, *item), carry0, jax.tree.map(pack, (x_flat, y_flat, mask_src, row_vals_flat)))
            dx, matched = jax.tree.map(unpack, (dx, matched))

        dw = jnp.pad(dw, [(0, vocab_size - cols), (0, 0)]) if cols < vocab_size else dw
        total, db = jax.tree.map(lambda arr: jax.reshard(arr, jax.P()), (total, db))
        count = jnp.float32(max(num_rows, 1)) if mask_flat is None else jnp.maximum(jnp.sum(mask_flat.astype(jnp.float32)), 1.0)
        valid = jnp.where(jnp.sum(_and(y_flat >= limit, mask_flat).astype(jnp.float32)) > 0, jnp.nan, 1.0)
        grads = (jnp.reshape(dx, x.shape, out_sharding=x_spec), jax.reshard(dw, w_spec), db)
        return (total / count * valid, jnp.reshape(matched, row_shape, out_sharding=jax.P(*x_spec[:-1]))), (grads, count, valid)

    run: Any = jax.custom_vjp(lambda *args: fwd(*args)[0])
    run.defvjp(fwd, lambda saved, cot: (*jax.tree.map(lambda g, p: ((cot[0] / saved[1] * saved[2]) * g).astype(p.dtype), saved[0], (x, weight, bias_in)), None, None, None, None))
    return run(x, weight, bias_in, y.astype(jnp.int32), mask_in, row_vals_in, col_vals_in)


@jax.named_scope("fused_cross_entropy")
def fused_cross_entropy(
    x: Features, labels: Labels, weight: jt.Float[jt.Array, "vocab dim"], *, mask: RowMask = True, z_loss: float = 0.0, chunk: int = 2048, classes: int | None = None, exclude: Exclude = None
) -> Scalar:
    """Return mean float32 softmax cross-entropy (+ `z_loss * lse^2`) of `x weight^T` without materializing logits."""
    return fused_loss(x, labels, weight, softmax_loss if not z_loss else lambda logits, one_hot: softmax_loss(logits, one_hot, z_loss), mask=mask, chunk=chunk, classes=classes, exclude=exclude)[0]


@jax.named_scope("fused_sigmoid_cross_entropy")
def fused_sigmoid_cross_entropy(
    x: Features, labels: Labels, weight: jt.Float[jt.Array, "cols dim"], *, mask: RowMask = True, chunk: int = 2048, classes: int | None = None, bias: Bias | None = None, exclude: Exclude = None
) -> Scalar:
    """Return per-row summed float32 sigmoid cross-entropy of `x weight^T + bias` averaged over active rows."""
    return fused_loss(x, labels, weight, sigmoid_loss, mask=mask, chunk=chunk, classes=classes, bias=bias, exclude=exclude)[0]


@jax.named_scope("cross_entropy")
def cross_entropy(logits: jt.Float[jt.Array, "*rows vocab"], labels: Labels | VocabTargets, *, mask: RowMask = True, z_loss: float = 0.0, classes: int | None = None) -> Scalar:
    """Return mean float32 softmax cross-entropy (+ `z_loss * lse^2`) over masked positions for class ids or soft targets."""
    return _dense(logits, labels, mask, classes, z_loss)


@jax.named_scope("sigmoid_cross_entropy")
def sigmoid_cross_entropy(logits: jt.Float[jt.Array, "*rows cols"], labels: ColTargets, *, mask: EntryMask = True, classes: int | None = None) -> Scalar:
    """Return per-row summed float32 sigmoid cross-entropy averaged over active rows."""
    return _dense(logits, labels, mask, classes, None)
