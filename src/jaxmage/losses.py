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
    """Returns each row's sum of softplus(-z) at the target hot and softplus(z) elsewhere, and its gradient to z, both accurate at any logit."""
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
    steps, size, tail = a.shape[0], a.shape[1] // shards, a.shape[2:]
    rest = [None] * len(tail)
    a = jnp.swapaxes(jnp.reshape(jax.reshard(a, jax.P(None, rows, *rest)), (steps, shards, size, *tail), out_sharding=jax.P(None, rows, None, *rest)), 0, 1)
    return jnp.reshape(jnp.reshape(a, (shards, steps * size, *tail))[:, : n // shards], (n, *tail), out_sharding=jax.P(rows, *rest))


def _fused_forward(
    x: jt.Array,
    w: jt.Array,
    bias: jt.Array | None,
    y: jt.Array,
    m: jt.Array,
    row_values: Any,
    col_values: Any,
    exclude: Callable[[Any, Any], jt.Array] | None,
    row_loss: Callable[[jt.Array, jt.Array], tuple[jt.Array, jt.Array]],
    chunk: int,
    classes: int | None,
    correct: bool,
) -> tuple[tuple[jt.Array, jt.Array | None], tuple[jt.Array, jt.Array, jt.Array | None]]:
    """Returns the summed loss and each row's correct (or None), and the gradients to x, w and bias.

    The loss is that of the flat rows x with labels y where m. Given classes, the logits of the rows of w from classes on are cut or, where the rows of w stay split, are -inf:
    see fused_cross_entropy. The logits of the pairs that exclude(row_values, col_values) gives are -inf too, and their
    columns are not labels.

    Each step stores its masked chunk of x one time (optimization_barrier). The dot that makes the logits and the dot
    that makes the gradient to w read that stored chunk. Without the barrier, a compiler can fuse the mask into each
    of these dots: then the dot computes the masked chunk again as it reads it, and gets a smaller tiling than on a
    stored operand.
    """
    given, mesh = jax.typeof(x).sharding.spec, jax.typeof(x).sharding.mesh
    n, rows = x.shape[0], sharding.mesh_axes(given[:-1])
    vocab = tuple(a for a in sharding.mesh_axes(jax.typeof(w).sharding.spec[:1]) if a not in rows) or None
    for a in mesh.explicit_axes:
        if a not in rows + (vocab or ()) and n % (mesh.shape[a] * math.prod(mesh.shape[r] for r in rows)) == 0:
            rows += (a,)
    shards = math.prod(mesh.shape[a] for a in rows)
    x, y, m = jax.reshard(x, jax.P(rows, None)), jax.reshard(y, jax.P(rows)), jax.reshard(m, jax.P(rows))
    row_values = jax.tree.map(lambda a: jax.reshard(a, jax.P(rows, *[None] * (a.ndim - 1))), row_values)
    col_values = jax.tree.map(lambda a: jax.reshard(a, jax.P(vocab, *[None] * (a.ndim - 1))), col_values)
    steps = math.ceil(n // shards / chunk)
    size = math.ceil(n // shards / steps)
    cut = classes is not None and vocab is None
    ids = jnp.arange(classes if cut else w.shape[0], out_sharding=jax.P(vocab))
    whole = jax.reshard(w, jax.P(vocab, None)).astype(x.dtype)

    def step(carry: tuple[jt.Array, jt.Array | None, jt.Array], c: tuple[Any, ...]) -> tuple[tuple[jt.Array, jt.Array | None, jt.Array], tuple[jt.Array, jt.Array | None]]:
        dw, db, total = carry
        xc, yc, mc, rc = c
        xc = jax.lax.optimization_barrier(jnp.where(mc[:, None], xc, 0.0))
        z = jnp.dot(xc, whole.T, preferred_element_type=jnp.float32, out_sharding=jax.P(rows, vocab))
        if bias is not None:
            z = z + bias
        if cut:
            z = z[:, : ids.shape[0]]
        keep, out = None if classes is None or cut else ids < classes, None
        if exclude is not None:
            out = exclude(rc, col_values)
            out = out[:, : ids.shape[0]] if cut else out
            keep = ~out if keep is None else keep & ~out
        z = z if keep is None else jnp.where(keep, z, -jnp.inf)
        loss, g = row_loss(z, yc[:, None] == ids if out is None else (yc[:, None] == ids) & ~out)
        g = jnp.where(mc[:, None], g, 0.0)
        dl = g.astype(x.dtype)
        if cut:
            dl = jnp.pad(dl, [(0, 0), (0, w.shape[0] - ids.shape[0])])
        dw = dw + jnp.dot(dl.T, xc, preferred_element_type=jnp.float32, out_sharding=jax.P(vocab, None, unreduced=set(rows)))
        dx = jnp.dot(dl, whole, preferred_element_type=jnp.float32, out_sharding=jax.P(rows, None, unreduced=set(vocab or ())))
        ok = None
        if correct:
            top = z == jnp.max(z, axis=-1, keepdims=True)
            first = jnp.min(jnp.where(top if keep is None else top & keep, ids, w.shape[0]), axis=-1)
            ok = mc & (first == yc) & (yc < w.shape[0])
        return (dw, None if db is None else db + jnp.sum(g), total + jnp.sum(jnp.where(mc, loss, 0.0))), (dx, ok)

    zero = jnp.zeros(w.shape, jnp.float32, out_sharding=jax.P(vocab, None, unreduced=set(rows)))
    chunks = jax.tree.map(lambda a: _chunks(a, rows, shards, steps, size), (x, y, m, row_values))
    (dw, db, total), (dx, ok) = jax.lax.scan(step, (zero, None if bias is None else jnp.float32(0.0), jnp.float32(0.0)), chunks)
    ok = None if ok is None else jax.reshard(_unchunks(ok, rows, shards, n), jax.P(*given[:-1]))
    return (total, ok), (jax.reshard(_unchunks(dx, rows, shards, n), given).astype(x.dtype), jax.reshard(dw, jax.typeof(w).sharding.spec), db)


def _fused(
    x: jt.Array,
    w: jt.Array,
    labels: jt.Array,
    mask: jt.Array,
    row_loss: Callable[[jt.Array, jt.Array], tuple[jt.Array, jt.Array]],
    *,
    chunk: int,
    classes: int | None,
    bias: jt.Array | None,
    exclude: Exclude | None,
    correct: bool,
) -> tuple[jt.Array, jt.Array | None]:
    """Returns fused_cross_entropy's loss, and each row's correct (see sigmoid_cross_entropy) if correct, else None."""
    shape, spec = x.shape[:-1], jax.typeof(x).sharding.spec
    x, labels, mask = jnp.reshape(x, (-1, x.shape[-1])), jnp.reshape(labels, (-1,)), jnp.reshape(mask, (-1,))
    fn, row_values, col_values = (None, None, None) if exclude is None else exclude
    row_values = jax.tree.map(lambda a: jnp.reshape(a, (-1, *a.shape[len(shape) :])), row_values)

    forward = functools.partial(_fused_forward, exclude=fn, row_loss=row_loss, chunk=chunk, classes=classes, correct=correct)

    @jax.custom_vjp
    def run(x: jt.Array, w: jt.Array, b: jt.Array | None, y: jt.Array, m: jt.Array, rv: Any, cv: Any) -> tuple[jt.Array, jt.Array | None]:
        return forward(x, w, b, y, m, rv, cv)[0]

    def backward(grads: tuple[jt.Array, jt.Array, jt.Array | None], cotangents: tuple[jt.Array, Any]) -> tuple[Any, ...]:
        g, (dx, dw, db) = cotangents[0], grads
        return (g * dx).astype(x.dtype), (g * dw).astype(w.dtype), None if db is None or bias is None else (g * db).astype(bias.dtype), None, None, None, None

    run.defvjp(forward, backward)
    total, ok = run(x, w, bias, labels, mask, row_values, col_values)
    return total, None if ok is None else jnp.reshape(ok, shape, out_sharding=jax.P(*spec[:-1]))


def fused_cross_entropy(
    x: jt.Array,
    w: jt.Array,
    labels: jt.Array,
    mask: jt.Array,
    row_loss: Callable[[jt.Array, jt.Array], tuple[jt.Array, jt.Array]],
    *,
    chunk: int = 2048,
    classes: int | None = None,
    bias: jt.Float[jt.Array, ""] | None = None,
    exclude: Exclude | None = None,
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
        bias: A float32 scalar added to every logit, x w^T + bias, or None. Its gradient is the sum of the gradients of
            the logits that count. A temperature needs no argument: scale x by it before the call.
        exclude: (fn, row_values, col_values), or None. row_values is a pytree of arrays with a leading axis per row
            of x (as labels), split as the rows of x; col_values is a pytree of arrays with a leading axis per row of
            w, placed as the rows of w. Each step calls fn(rows, col_values) with the rows of row_values of its chunk,
            so a row's index must come from row_values, not from its place in the chunk. fn also gets the padding rows
            of a chunk, whose values are zeros, and their result does not count. fn gives a Bool (chunk, rows of w):
            True where the pair adds no term, as a false negative or a column that is not valid. The logit of such a
            pair is taken as -inf, and its column is not the label, so with sigmoid_loss it adds no loss and its logit
            gets a gradient of exactly 0, even when the logit is NaN. Then the pair adds nothing to the gradients of
            finite x and w (a NaN in them still reaches the gradients through the dots). With softmax_loss, a row
            needs a column that counts.
    """
    return _fused(x, w, labels, mask, row_loss, chunk=chunk, classes=classes, bias=bias, exclude=exclude, correct=False)[0]


@overload
def cross_entropy(
    logits: jt.Float[jt.Array, "*batch vocab"],
    labels: jt.Float[jt.Array, "*batch vocab"] | jt.Int[jt.Array, "*batch"],
    weight: jt.Float[jt.Array, "vocab dim"] | None = None,
    *,
    mask: jt.Bool[jt.Array, "*batch"] | bool = True,
    z_loss: float = 0.0,
    chunk: int = 2048,
    classes: int | None = None,
    exclude: Exclude | None = None,
    return_correct: Literal[False] = False,
) -> jt.Float[jt.Array, ""]: ...


@overload
def cross_entropy(
    logits: jt.Float[jt.Array, "*batch vocab"],
    labels: jt.Float[jt.Array, "*batch vocab"] | jt.Int[jt.Array, "*batch"],
    weight: jt.Float[jt.Array, "vocab dim"] | None = None,
    *,
    mask: jt.Bool[jt.Array, "*batch"] | bool = True,
    z_loss: float = 0.0,
    chunk: int = 2048,
    classes: int | None = None,
    exclude: Exclude | None = None,
    return_correct: Literal[True],
) -> tuple[jt.Float[jt.Array, ""], jt.Bool[jt.Array, "*batch"]]: ...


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
    exclude: Exclude | None = None,
    return_correct: bool = False,
) -> jt.Float[jt.Array, ""] | tuple[jt.Float[jt.Array, ""], jt.Bool[jt.Array, "*batch"]]:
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

    Given weight, exclude takes pairs out of the softmax, as false negatives: their logits are taken as -inf, in the
    same pass over the chunks (see fused_cross_entropy). Keep each row's label: a row whose label is excluded has no
    target, and its loss means nothing. return_correct also gives, for each position, whether the first class of its
    largest logit, of the logits that count (not padding, not excluded), is its label, as sigmoid_cross_entropy does.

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
        exclude: Given weight, (fn, row_values, col_values): fn gives the pairs that add no term (see
            fused_cross_entropy). Without weight, make their logits -inf.
        return_correct: Given weight, also return whether each position is correct, split as the positions.

    Returns:
        The loss or, with return_correct, the loss and the Bool of each position (*batch).

    Raises:
        ValueError: Given weight, labels that are probabilities. Without weight, exclude or return_correct. Or
            classes more than vocab.
    """
    spec, soft = jax.typeof(logits).sharding.spec, jnp.issubdtype(labels.dtype, jnp.floating)
    rows = jax.P(*spec[:-1])
    if soft and weight is not None:
        raise ValueError("given weight, labels are class ids, not probabilities")
    if weight is None and (exclude is not None or return_correct):
        raise ValueError("exclude and return_correct need weight: without it, make the excluded logits -inf")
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
        row_loss = functools.partial(softmax_loss, z_loss=z_loss)
        loss, correct = _fused(logits, weight, labels, m, row_loss, chunk=chunk, classes=classes, bias=None, exclude=exclude, correct=return_correct)
        return (loss / count * valid, correct) if correct is not None else loss / count * valid
    lf = jnp.where(m[..., None], logits.astype(jnp.float32), 0.0)
    if classes is not None:
        lf = jnp.where(jnp.arange(vocab, out_sharding=jax.P(spec[-1])) < classes, lf, -jnp.inf)
    if soft:
        lse = jax.nn.logsumexp(lf, axis=-1)
        loss = lse - jnp.sum(jnp.where(jnp.isneginf(lf) & (labels == 0.0), 0.0, lf) * labels, axis=-1) + z_loss * jnp.square(lse)
    else:
        loss = softmax_loss(lf, jax.nn.one_hot(labels, vocab, dtype=bool, out_sharding=spec), z_loss)[0]
    return jnp.sum(jnp.where(m, loss, 0.0)) / count * valid


@overload
def sigmoid_cross_entropy(
    logits: jt.Float[jt.Array, "*shape"],
    labels: jt.Float[jt.Array, "*shape"] | jt.Int[jt.Array, "*batch"],
    weight: jt.Float[jt.Array, "cols dim"] | None = None,
    *,
    mask: jt.Bool[jt.Array, "*shape"] | bool = True,
    chunk: int = 2048,
    classes: int | None = None,
    bias: jt.Float[jt.Array, ""] | None = None,
    exclude: Exclude | None = None,
    return_correct: Literal[False] = False,
) -> jt.Float[jt.Array, ""]: ...


@overload
def sigmoid_cross_entropy(
    logits: jt.Float[jt.Array, "*shape"],
    labels: jt.Float[jt.Array, "*shape"] | jt.Int[jt.Array, "*batch"],
    weight: jt.Float[jt.Array, "cols dim"] | None = None,
    *,
    mask: jt.Bool[jt.Array, "*shape"] | bool = True,
    chunk: int = 2048,
    classes: int | None = None,
    bias: jt.Float[jt.Array, ""] | None = None,
    exclude: Exclude | None = None,
    return_correct: Literal[True],
) -> tuple[jt.Float[jt.Array, ""], jt.Bool[jt.Array, "*batch"]]: ...


@jax.named_scope("sigmoid_cross_entropy")
def sigmoid_cross_entropy(
    logits: jt.Float[jt.Array, "*shape"],
    labels: jt.Float[jt.Array, "*shape"] | jt.Int[jt.Array, "*batch"],
    weight: jt.Float[jt.Array, "cols dim"] | None = None,
    *,
    mask: jt.Bool[jt.Array, "*shape"] | bool = True,
    chunk: int = 2048,
    classes: int | None = None,
    bias: jt.Float[jt.Array, ""] | None = None,
    exclude: Exclude | None = None,
    return_correct: bool = False,
) -> jt.Float[jt.Array, ""] | tuple[jt.Float[jt.Array, ""], jt.Bool[jt.Array, "*batch"]]:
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

    Given weight, bias adds a learned bias to the logits, exclude takes pairs out of the loss, and return_correct gives
    the accuracy of retrieval, in the same pass over the chunks (see fused_cross_entropy). To scale the logits by a
    learned temperature, scale the features by it before the call. A row is correct where it counts, its label is a
    column, and the first column of its largest logit, of the logits that count (not padding, not excluded), is its
    label: a tie goes to the first column, as jnp.argmax does. A row whose label is below 0, or that has no logit that
    counts, or whose largest logit is NaN, is not correct.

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
        bias: Given weight, a float32 scalar added to every logit, or None.
        exclude: Given weight, (fn, row_values, col_values): fn gives the pairs that add no term (see
            fused_cross_entropy). Without weight, put the pairs outside mask.
        return_correct: Given weight, also return whether each row is correct, split as the rows.

    Returns:
        The loss or, with return_correct, the loss and the Bool of each row (*rows).

    Raises:
        ValueError: Without weight, logits of one axis, which would be one row, or bias, exclude or return_correct.
            Or classes more than cols.
    """
    if weight is None and logits.ndim < 2:
        raise ValueError(f"the logits of shape {logits.shape} have no axis of columns: give one logit per row as (*rows, 1)")
    if weight is None and (bias is not None or exclude is not None or return_correct):
        raise ValueError("bias, exclude and return_correct need weight: without it, add the bias to the logits and put the pairs outside mask")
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
        loss, correct = _fused(logits, weight, labels, m, sigmoid_loss, chunk=chunk, classes=classes, bias=bias, exclude=exclude, correct=return_correct)
        return (loss / count * valid, correct) if correct is not None else loss / count * valid
    z, y = jnp.where(m, logits.astype(jnp.float32), 0.0), labels.astype(jnp.float32)
    loss = jnp.where(y == 0.0, 0.0, y * jax.nn.softplus(-z)) + jnp.where(y == 1.0, 0.0, (1.0 - y) * jax.nn.softplus(z))
    return jnp.sum(jnp.where(m, loss, 0.0)) / count
