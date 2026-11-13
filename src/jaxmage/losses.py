"""Softmax and sigmoid cross-entropy, from logits or fused with the matmul that makes them."""

from collections.abc import Callable
import functools
import math

import jax
import jax.numpy as jnp
import jaxtyping as jt

from jaxmage import sharding


def softmax_loss(z: jt.Float[jt.Array, "*rows vocab"], hot: jt.Bool[jt.Array, "*rows vocab"], z_loss: float) -> tuple[jt.Array, jt.Array]:
    """Returns each row's lse - z[target] + z_loss * lse^2 and its gradient to z, for float32 z and the target's mask hot.

    Both are accurate at any margin of the target over the other logits, where the standard form rounds them to 0, and
    without z_loss each row of the gradient sums to zero, up to rounding ("A Fix for Softmax and Cross-Entropy", Barron,
    Gnanapragasam and Tschannen, arXiv:2610.31642). With top the largest logit and b = top - z[target], the sum s of
    exp(z - top) leaves the target out, so the loss is b + log1p(s + expm1(-b)), and the target's gradient is -s over
    1 + s + expm1(-b). A row with no target takes b = 0, so it stays finite. The where that does so, unlike a maximum,
    passes the whole gradient at b = 0, where the target ties the largest logit.
    """
    top, target = jnp.max(z, axis=-1), jnp.sum(jnp.where(hot, z, 0.0), axis=-1)
    b = jnp.where(top >= target, top - target, 0.0)
    e = jnp.where(hot, 0.0, jnp.exp(z - top[..., None]))
    s = jnp.sum(e, axis=-1)
    rest = s + jnp.expm1(-b)
    loss = b + jnp.log1p(rest)
    lse = target + loss
    k = 2.0 * z_loss * lse
    g = jnp.where(hot, ((k * jnp.exp(-b) - s) / (1.0 + rest))[..., None], e * ((1.0 + k) / (1.0 + rest))[..., None])
    return loss + z_loss * jnp.square(lse), g


def sigmoid_loss(z: jt.Float[jt.Array, "*rows cols"], hot: jt.Bool[jt.Array, "*rows cols"]) -> tuple[jt.Array, jt.Array]:
    """Returns each row's sum of softplus(-z) at the target hot and softplus(z) elsewhere, and its gradient to z.

    Both are accurate at any logit.
    """
    away = jnp.where(hot, -z, z)
    return jnp.sum(jax.nn.softplus(away), axis=-1), jnp.where(hot, -1.0, 1.0) * jax.nn.sigmoid(away)


def _chunks(a: jt.Array, rows: tuple[str, ...], shards: int, steps: int, size: int) -> jt.Array:
    """Returns a as steps chunks of size rows of each device: each device pads its own rows, so no row moves."""
    per, tail = a.shape[0] // shards, a.shape[1:]
    a = jnp.pad(jnp.reshape(a, (shards, per, *tail)), [(0, 0), (0, steps * size - per)] + [(0, 0)] * len(tail))
    a = jnp.swapaxes(jnp.reshape(a, (shards, steps, size, *tail)), 0, 1)
    return jnp.reshape(a, (steps, shards * size, *tail), out_sharding=jax.P(None, rows, *[None] * len(tail)))


def _unchunks(a: jt.Array, rows: tuple[str, ...], shards: int, n: int) -> jt.Array:
    """Returns the n rows whose _chunks are a, without the padding."""
    steps, size, d = a.shape[0], a.shape[1] // shards, a.shape[2]
    a = jnp.swapaxes(jnp.reshape(jax.reshard(a, jax.P(None, rows, None)), (steps, shards, size, d), out_sharding=jax.P(None, rows, None, None)), 0, 1)
    return jnp.reshape(jnp.reshape(a, (shards, steps * size, d))[:, : n // shards], (n, d), out_sharding=jax.P(rows, None))


def _fused_forward(
    x: jt.Array, w: jt.Array, y: jt.Array, m: jt.Array, row_loss: Callable[[jt.Array, jt.Array], tuple[jt.Array, jt.Array]], chunk: int, classes: int | None
) -> tuple[jt.Array, tuple[jt.Array, jt.Array]]:
    """Returns the summed loss of the flat rows x with labels y where m, and its gradients to x and to w.

    Given classes, the logits of the rows of w from classes on are cut or, where the rows of w stay split, are -inf:
    see fused_cross_entropy.

    Each step stores its masked chunk of x one time (optimization_barrier). The dot that makes the logits and the dot
    that makes the gradient to w read that stored chunk. Without the barrier, a compiler can fuse the mask into each
    of these dots: then the dot computes the masked chunk again as it reads it, and gets a smaller tiling than on a
    stored operand.
    """
    given, vocab, mesh = jax.typeof(x).sharding.spec, sharding.feature_axes(x, w), jax.typeof(x).sharding.mesh
    n, rows = x.shape[0], sharding.mesh_axes(given[:-1])
    for a in mesh.explicit_axes:
        if a not in rows + (vocab or ()) and n % (mesh.shape[a] * math.prod(mesh.shape[r] for r in rows)) == 0:
            rows += (a,)
    shards = math.prod(mesh.shape[a] for a in rows)
    x, y, m = jax.reshard(x, jax.P(rows, None)), jax.reshard(y, jax.P(rows)), jax.reshard(m, jax.P(rows))
    steps = math.ceil(n // shards / chunk)
    size = math.ceil(n // shards / steps)
    cut = classes is not None and vocab is None
    ids = jnp.arange(classes if cut else w.shape[0], out_sharding=jax.P(vocab))
    whole = jax.reshard(w, jax.P(vocab, None)).astype(x.dtype)

    def step(carry: tuple[jt.Array, jt.Array], c: tuple[jt.Array, ...]) -> tuple[tuple[jt.Array, jt.Array], jt.Array]:
        dw, total = carry
        xc, yc, mc = c
        xc = jax.lax.optimization_barrier(jnp.where(mc[:, None], xc, 0.0))
        z = jnp.dot(xc, whole.T, preferred_element_type=jnp.float32, out_sharding=jax.P(rows, vocab))
        if cut:
            z = z[:, : ids.shape[0]]
        loss, g = row_loss(z if classes is None or cut else jnp.where(ids < classes, z, -jnp.inf), yc[:, None] == ids)
        dl = jnp.where(mc[:, None], g, 0.0).astype(x.dtype)
        if cut:
            dl = jnp.pad(dl, [(0, 0), (0, w.shape[0] - ids.shape[0])])
        dw = dw + jnp.dot(dl.T, xc, preferred_element_type=jnp.float32, out_sharding=jax.P(vocab, None, unreduced=set(rows)))
        dx = jnp.dot(dl, whole, preferred_element_type=jnp.float32, out_sharding=jax.P(rows, None, unreduced=set(vocab or ())))
        return (dw, total + jnp.sum(jnp.where(mc, loss, 0.0))), dx

    zero = jnp.zeros(w.shape, jnp.float32, out_sharding=jax.P(vocab, None, unreduced=set(rows)))
    (dw, total), dx = jax.lax.scan(step, (zero, jnp.float32(0.0)), tuple(_chunks(a, rows, shards, steps, size) for a in (x, y, m)))
    return total, (jax.reshard(_unchunks(dx, rows, shards, n), given).astype(x.dtype), jax.reshard(dw, jax.typeof(w).sharding.spec))


def fused_cross_entropy(
    x: jt.Array, w: jt.Array, labels: jt.Array, mask: jt.Array, row_loss: Callable[[jt.Array, jt.Array], tuple[jt.Array, jt.Array]], *, chunk: int = 2048, classes: int | None = None
) -> jt.Array:
    """Returns the summed cross-entropy of the logits x w^T over the rows where mask, and never makes all the logits.

    w is gathered, except over the mesh axes that split only its columns (a tensor-parallel vocab). The rows of x are
    also split over each mesh axis that splits neither them nor those columns, if its size divides the rows of each
    device: then no two devices make the same logits. Then each device makes the logits of its own rows and their
    gradients, chunk rows at a time, in the forward pass. The gradients stay partial sums on each device (unreduced)
    until after the last chunk, where one reduction sums each. The features of a row outside mask are taken as zeros,
    so the row adds nothing to the loss or to the gradients, even when it is NaN.

    Given classes, the rows of w from classes on are padding: finite padding adds nothing to the loss and gets a
    gradient of exactly 0. The size of w is then free: make its rows on each device a multiple of 128. Then the sum
    of the gradient to w over the devices starts on a tile of each device's rows, and a compiler can do the sum and
    the slice that keeps those rows as one reduce-scatter. Where each device gathers all the rows of w, the logits
    of the padding are cut from each chunk, so row_loss takes logits of classes columns, and the gradient of the
    logits gets columns of zeros for the padding before the dots that make the gradients. Where the rows of w stay
    split (a tensor-parallel vocab), a cut can make the split uneven, so the logits of the padding are taken as -inf.

    Args:
        x: The features, (..., dim).
        w: The weight, (cols, dim).
        labels: The class id of each row of x, split as the rows of x. It does not mask or check them:
            cross_entropy and sigmoid_cross_entropy do.
        mask: The rows that count, split as the rows of x.
        row_loss: row_loss(z, hot) gives each row's loss and its gradient to z, for a chunk's float32 logits z and
            the mask hot of each row's label: softmax_loss with its z_loss bound, or sigmoid_loss.
        chunk: The most rows per device per step. A bigger chunk is faster and holds more float32 logits.
        classes: The number of leading rows of w that are classes, or None if all are.
    """
    x, labels, mask = jnp.reshape(x, (-1, x.shape[-1])), jnp.reshape(labels, (-1,)), jnp.reshape(mask, (-1,))

    def forward(x: jt.Array, w: jt.Array, y: jt.Array, m: jt.Array) -> tuple[jt.Array, tuple[jt.Array, jt.Array]]:
        return _fused_forward(x, w, y, m, row_loss, chunk, classes)

    @jax.custom_vjp
    def run(x: jt.Array, w: jt.Array, y: jt.Array, m: jt.Array) -> jt.Array:
        return forward(x, w, y, m)[0]

    def backward(grads: tuple[jt.Array, jt.Array], g: jt.Array) -> tuple[jt.Array, jt.Array, None, None]:
        return (g * grads[0]).astype(x.dtype), (g * grads[1]).astype(w.dtype), None, None

    run.defvjp(forward, backward)
    return run(x, w, labels, mask)


@jax.named_scope("cross_entropy")
def cross_entropy(
    logits: jt.Float[jt.Array, "*batch vocab"],
    labels: jt.Float[jt.Array, "*batch vocab"] | jt.Int[jt.Array, "*batch"],
    weight: jt.Float[jt.Array, "vocab dim"] | None = None,
    *,
    mask: jt.Bool[jt.Array, "*batch"] | bool = True,
    z_loss: float = 0.0,
    chunk: int = 2048,
    classes: int | None = None,
) -> jt.Float[jt.Array, ""]:
    """Returns the mean of lse - logits[label] + z_loss * lse^2 over the positions where mask, in float32.

    Given weight, the loss never makes all the logits (see fused_cross_entropy). This is the LLM loss with weight the
    unembedding, and the CLIP loss with weight the embeddings of the other tower. With class ids, the loss and its
    gradient are accurate at any margin of the label's logit over the others, and without z_loss the gradient of each
    position sums to zero over the classes, up to rounding (see softmax_loss); with target probabilities it is the
    standard form. From logits, a class whose logit is -inf drops out of a position whose label is another class, or
    gives it no probability. A masked position's logits (given weight, its features) get no gradient, even when
    they are NaN.

    Given classes, the vocab can be larger than the number of classes: the entries from classes on are padding, and
    their logits are taken as -inf. Use it to make the rows of weight on each device a multiple of 128 (see
    fused_cross_entropy).

    Args:
        logits: The logits or, given weight, the features x, whose logits are x weight^T.
        labels: Class ids, resharded as the logits' rows are split; a class below 0 is masked (as -100 in PyTorch), and
            a class of classes or more (without classes, of vocab or more) makes the loss and its gradients NaN.
            Without weight, labels can also be target probabilities, resharded as the logits are split.
        weight: The weight that makes the logits, (vocab, dim), or None.
        mask: The positions that count.
        z_loss: The weight of lse^2.
        chunk: Given weight, the rows per device per step of fused_cross_entropy.
        classes: The number of leading entries of the vocab that are classes, or None if all are.

    Raises:
        ValueError: Given weight, labels that are probabilities. Or classes more than vocab.
    """
    spec, soft = jax.typeof(logits).sharding.spec, jnp.issubdtype(labels.dtype, jnp.floating)
    rows = jax.P(*spec[:-1])
    if soft and weight is not None:
        raise ValueError("given weight, labels are class ids, not probabilities")
    vocab = logits.shape[-1] if weight is None else weight.shape[0]
    if classes is not None and classes > vocab:
        raise ValueError(f"classes is {classes}, more than the vocab of {vocab}")
    labels = jax.reshard(labels, spec if soft else rows)
    m, valid = jax.reshard(jnp.broadcast_to(mask, logits.shape[:-1]), rows), jnp.float32(1.0)
    if not soft:
        labels = labels.astype(jnp.int32)
        m = m & (labels >= 0)
        valid = jnp.where(jnp.any(m & (labels >= (vocab if classes is None else classes))), jnp.nan, 1.0)
    count = jnp.maximum(jnp.sum(m, dtype=jnp.float32), 1.0)
    if weight is not None:
        return fused_cross_entropy(logits, weight, labels, m, functools.partial(softmax_loss, z_loss=z_loss), chunk=chunk, classes=classes) / count * valid
    lf = jnp.where(m[..., None], logits.astype(jnp.float32), 0.0)
    if classes is not None:
        lf = jnp.where(jnp.arange(vocab, out_sharding=jax.P(spec[-1])) < classes, lf, -jnp.inf)
    if soft:
        lse = jax.nn.logsumexp(lf, axis=-1)
        loss = lse - jnp.sum(jnp.where(jnp.isneginf(lf) & (labels == 0.0), 0.0, lf) * labels, axis=-1) + z_loss * jnp.square(lse)
    else:
        loss = softmax_loss(lf, jax.nn.one_hot(labels, vocab, dtype=bool, out_sharding=spec), z_loss)[0]
    return jnp.sum(jnp.where(m, loss, 0.0)) / count * valid


@jax.named_scope("sigmoid_cross_entropy")
def sigmoid_cross_entropy(
    logits: jt.Float[jt.Array, "*shape"],
    labels: jt.Float[jt.Array, "*shape"] | jt.Int[jt.Array, "*batch"],
    weight: jt.Float[jt.Array, "cols dim"] | None = None,
    *,
    mask: jt.Bool[jt.Array, "*shape"] | bool = True,
    chunk: int = 2048,
    classes: int | None = None,
) -> jt.Float[jt.Array, ""]:
    """Returns each row's sum of softplus(logits) - labels * logits where mask, averaged over the rows, in float32.

    This is the SigLIP loss, as big_vision computes it: the sum over the columns (the last axis) of each row, averaged
    over the rows that have a position where mask. Given weight, the loss never makes all the logits (see
    fused_cross_entropy). It is computed as labels * softplus(-logits) + (1 - labels) * softplus(logits), so the loss
    and its gradient stay accurate when a logit is far on its label's side, where softplus(logits) - logits rounds to
    zero. A term whose factor is 0 is 0, so a logit of -inf at a label of 0, or of +inf at a label of 1, adds no loss
    and no gradient. A masked position's logit (given weight, a masked row's features) gets no gradient, even when it
    is NaN.

    Given classes, the columns from classes on are padding: they are outside mask or, given weight, their logits are
    taken as -inf, which adds no term. Use it to make the rows of weight on each device a multiple of 128 (see
    fused_cross_entropy).

    Args:
        logits: The logits, (*rows, cols), with one logit per row as (*rows, 1); or, given weight, the features x,
            whose logits are x weight^T.
        labels: Targets in [0, 1], resharded as the logits are split; or, given weight, the positive column of
            each row, resharded as the rows of x are split. A column below 0 means none, and a column of classes or
            more (without classes, of cols or more) makes the loss and its gradients NaN.
        weight: The weight that makes the logits, (cols, dim), or None.
        mask: The positions (given weight, the rows) that count.
        chunk: Given weight, the rows per device per step of fused_cross_entropy.
        classes: The number of leading columns that are classes, or None if all are.

    Raises:
        ValueError: Without weight, logits of one axis, which would be one row. Or classes more than cols.
    """
    if weight is None and logits.ndim < 2:
        raise ValueError(f"the logits of shape {logits.shape} have no axis of columns: give one logit per row as (*rows, 1)")
    spec, shape, cols = jax.typeof(logits).sharding.spec, logits.shape, logits.shape[-1] if weight is None else weight.shape[0]
    if classes is not None and classes > cols:
        raise ValueError(f"classes is {classes}, more than the {cols} columns")
    if weight is not None:
        spec, shape = jax.P(*spec[:-1]), shape[:-1]
    m, labels = jax.reshard(jnp.broadcast_to(mask, shape), spec), jax.reshard(labels, spec)
    if weight is None and classes is not None:
        m = m & (jnp.arange(cols, out_sharding=jax.P(spec[-1])) < classes)
    count = jnp.maximum(jnp.sum(jnp.any(m, axis=-1) if weight is None else m, dtype=jnp.float32), 1.0)
    if weight is not None:
        labels = labels.astype(jnp.int32)
        valid = jnp.where(jnp.any(m & (labels >= (cols if classes is None else classes))), jnp.nan, 1.0)
        return fused_cross_entropy(logits, weight, labels, m, sigmoid_loss, chunk=chunk, classes=classes) / count * valid
    z, y = jnp.where(m, logits.astype(jnp.float32), 0.0), labels.astype(jnp.float32)
    loss = jnp.where(y == 0.0, 0.0, y * jax.nn.softplus(-z)) + jnp.where(y == 1.0, 0.0, (1.0 - y) * jax.nn.softplus(z))
    return jnp.sum(jnp.where(m, loss, 0.0)) / count
