"""Softmax and sigmoid cross-entropy, from logits or fused with the matmul that makes them."""

import math

import jax
import jax.numpy as jnp
import jaxtyping as jt

from jaxmage import sharding


def fused_cross_entropy(x: jt.Array, w: jt.Array, labels: jt.Array, mask: jt.Array, *, sigmoid: bool = False, z_loss: float = 0.0, chunk: int | None = None, ring: bool = False) -> jt.Array:
    """Returns the summed cross-entropy of the logits x w^T over the rows where mask, and never makes all the logits.

    Each device makes the logits of its rows and their gradients chunk rows at a time, in the forward pass. Over the
    mesh axes that split the rows of x and of w, w is gathered, or with ring its shards go round a ring, one at a
    time. Over the axes that split only the rows of w, the logsumexp is combined.

    Args:
        x: The features, (..., dim).
        w: The weight, (cols, dim).
        labels: The class id of each row of x. It does not mask or check them: cross_entropy and sigmoid_cross_entropy do.
        mask: The rows that count.
        sigmoid: Sigmoid cross-entropy over all columns, with labels the positive column, in place of softmax.
        z_loss: The weight of lse^2, for softmax.
        chunk: The rows per device per step. None takes 2048, or on the ring all the rows of a device while their
            float32 logits against one shard of w fit 1 GiB. A bigger chunk is faster and holds more logits.
        ring: Pass the shards of w round a ring in place of a gather, so each device holds one shard at a time. Use
            it for a large weight split over the batch axes, such as a big vocab under FSDP.
    """
    x_spec, w_spec, sizes = jax.typeof(x).sharding.spec, jax.typeof(w).sharding.spec, jax.typeof(x).sharding.mesh.shape
    rows, cols = sharding.mesh_axes(x_spec[:-1]), sharding.mesh_axes(w_spec[:1])
    shared = tuple(a for a in sizes if a in cols and a in rows and sizes[a] > 1)
    vocab = tuple(a for a in cols if a not in rows and sizes[a] > 1)
    n, use_ring = math.prod(sizes[a] for a in shared), ring and bool(shared)
    row_spec, w_out = jax.P(rows), jax.P(w_spec[0], None)
    x = jnp.reshape(x, (-1, x.shape[-1]), out_sharding=jax.P(rows, None))
    labels, mask = (jnp.reshape(a, (-1,), out_sharding=row_spec) for a in (labels, mask))
    ids = jnp.arange(w.shape[0], out_sharding=jax.P(w_spec[0]))

    def lse(top: jt.Array, s: jt.Array) -> jt.Array:
        """Returns the logsumexp of the rows from their max and sum of exp(logits - max) over the columns of this device."""
        new = jax.lax.pmax(top, vocab)
        return new + jnp.log(jax.lax.psum(s * jnp.exp(top - new), vocab))

    def local(x: jt.Array, w: jt.Array, ids: jt.Array, y: jt.Array, m: jt.Array) -> tuple[jt.Array, tuple[jt.Array, jt.Array]]:
        (count, d), v = x.shape, w.shape[0]
        if chunk is None:
            steps = 1 if use_ring and count * v * 4 <= 2**30 else math.ceil(count / 2048)
        else:
            steps = math.ceil(count / chunk)
        r = math.ceil(count / steps)
        xs, ys, ms = (jnp.pad(a, [(0, steps * r - count)] + [(0, 0)] * (a.ndim - 1)).reshape(steps, r, *a.shape[1:]) for a in (x, y, m))
        w, lses, dx = w.astype(x.dtype), jnp.zeros((steps, r)), jnp.zeros((steps, r, d), jnp.float32)

        def block(w: jt.Array, ids: jt.Array, dw: jt.Array, dx: jt.Array, lses: jt.Array) -> tuple[jt.Array, jt.Array, jt.Array, jt.Array]:
            """Returns dw, dx, the loss sum and the logsumexp of the rows after the logits of w, whose columns are ids."""

            def step(dw: jt.Array, c: tuple[jt.Array, ...]) -> tuple[jt.Array, tuple[jt.Array, jt.Array, jt.Array]]:
                xc, yc, mc, dxc, row_lse = c
                z = jnp.dot(xc, w.T, preferred_element_type=jnp.float32)
                hot = yc[:, None] == ids
                if sigmoid:
                    loss, g = jax.nn.softplus(z) - z * hot, jax.nn.sigmoid(z)
                else:
                    top = jnp.max(z, axis=-1)
                    row_lse = row_lse if use_ring else lse(top, jnp.sum(jnp.exp(z - top[:, None]), axis=-1))
                    loss, g = -z * hot, jnp.exp(z - row_lse[:, None]) * (1.0 + 2.0 * z_loss * row_lse)[:, None]
                dl = jnp.where(mc[:, None], g - hot, 0.0).astype(x.dtype)
                dw = dw + jnp.dot(dl.T, xc, preferred_element_type=jnp.float32)
                dxc = dxc + jnp.dot(dl, w, preferred_element_type=jnp.float32)
                return dw, (dxc, jnp.sum(jnp.where(mc[:, None], loss, 0.0)), row_lse)

            dw, (dx, sums, row_lse) = jax.lax.scan(step, dw, (xs, ys, ms, dx, lses))
            return dw, dx, jnp.sum(sums), row_lse

        if not use_ring:
            w, ids = (jax.lax.all_gather(a, shared, axis=0, tiled=True) for a in (w, ids))
            dw, dx, total, lses = block(w, ids, jnp.zeros(w.shape, jnp.float32), dx, lses)
            dw = jax.lax.psum_scatter(dw.astype(x.dtype), shared, scatter_dimension=0, tiled=True)
        else:

            def rotate[T](a: T) -> T:
                return jax.lax.ppermute(a, shared, [(i, (i + 1) % n) for i in range(n)])

            def maxes(w: jt.Array, top: jt.Array, s: jt.Array) -> tuple[jt.Array, jt.Array]:
                """Returns the max and sum of exp(logits - max) of the rows, updated with the logits of the shard w."""

                def step(_: None, c: tuple[jt.Array, jt.Array, jt.Array]) -> tuple[None, tuple[jt.Array, jt.Array]]:
                    xc, top, s = c
                    z = jnp.dot(xc, w.T, preferred_element_type=jnp.float32)
                    new = jnp.maximum(top, jnp.max(z, axis=-1))
                    return None, (new, s * jnp.exp(top - new) + jnp.sum(jnp.exp(z - new[:, None]), axis=-1))

                return jax.lax.scan(step, None, (xs, top, s))[1]

            def lse_turn(carry: tuple[jt.Array, jt.Array, jt.Array], _: None) -> tuple[tuple[jt.Array, jt.Array, jt.Array], None]:
                w, top, s = carry
                return (rotate(w), *maxes(w, top, s)), None

            def grad_turn(carry: tuple[jt.Array, ...], _: None) -> tuple[tuple[jt.Array, ...], None]:
                w, ids, dw, dx, total = carry
                dw, dx, part = block(w, ids, dw, dx, lses)[:3]
                w, ids, dw = rotate((w, ids, dw))
                return (w, ids, dw, dx, total + part), None

            if not sigmoid:
                last, top, s = jax.lax.scan(lse_turn, (w, jnp.full((steps, r), -jnp.inf), lses), None, length=n - 1)[0]
                lses = lse(*maxes(last, top, s))
            w, ids, dw, dx, total = jax.lax.scan(grad_turn, (w, ids, jnp.zeros(w.shape, jnp.float32), dx, jnp.float32(0.0)), None, length=n - 1)[0]
            dw, dx, part, _ = block(w, ids, dw, dx, lses)
            total, dw = total + part, rotate(dw).astype(x.dtype)
        row_terms = 0.0 if sigmoid else jnp.sum(jnp.where(ms, lses + z_loss * jnp.square(lses), 0.0))
        total = jax.lax.psum(total, rows + vocab) + jax.lax.psum(row_terms, rows)
        dw = jax.lax.psum(dw, tuple(a for a in rows if a not in cols))
        return total, (jax.lax.psum(dx, vocab).reshape(steps * r, d)[:count].astype(x.dtype), dw)

    forward = jax.shard_map(local, out_specs=(jax.P(), (jax.P(rows, None), w_out)), check_vma=False)

    @jax.custom_vjp
    def run(x: jt.Array, w: jt.Array, ids: jt.Array, y: jt.Array, m: jt.Array) -> jt.Array:
        return forward(x, w, ids, y, m)[0]

    def backward(grads: tuple[jt.Array, jt.Array], g: jt.Array) -> tuple[jt.Array, jt.Array, None, None, None]:
        return (g * grads[0]).astype(x.dtype), (g * grads[1]).astype(w.dtype), None, None, None

    run.defvjp(forward, backward)
    return run(x, jax.reshard(w, w_out), ids, labels, mask)


@jax.named_scope("cross_entropy")
def cross_entropy(
    logits: jt.Float[jt.Array, "*batch vocab"],
    labels: jt.Float[jt.Array, "*batch vocab"] | jt.Int[jt.Array, "*batch"],
    weight: jt.Float[jt.Array, "vocab dim"] | None = None,
    *,
    mask: jt.Bool[jt.Array, "*batch"] | bool = True,
    z_loss: float = 0.0,
    chunk: int | None = None,
    ring: bool = False,
) -> jt.Float[jt.Array, ""]:
    """Returns the mean of lse - logits[label] + z_loss * lse^2 over the positions where mask, in float32.

    Given weight, the loss never makes all the logits (see fused_cross_entropy). This is the LLM loss with weight the
    unembedding, and the CLIP loss with weight the embeddings of the other tower.

    Args:
        logits: The logits or, given weight, the features x, whose logits are x weight^T.
        labels: Class ids, resharded like logits; a class below 0 is masked (as -100 in PyTorch), and a class of vocab
            or more makes the loss NaN. Without weight, labels can also be target probabilities.
        weight: The weight that makes the logits, (vocab, dim), or None.
        mask: The positions that count.
        z_loss: The weight of lse^2.
        chunk: Given weight, the rows per device per step of fused_cross_entropy.
        ring: Given weight, pass its shards round a ring (see fused_cross_entropy).

    Raises:
        ValueError: Given weight, labels that are probabilities.
    """
    spec = jax.typeof(logits).sharding.spec
    soft, rows = jnp.issubdtype(labels.dtype, jnp.floating), jax.P(*spec[:-1])
    if soft and weight is not None:
        raise ValueError("given weight, labels are class ids, not probabilities")
    vocab = logits.shape[-1] if weight is None else weight.shape[0]
    labels = jax.reshard(labels, spec if soft else rows)
    m, invalid = jax.reshard(jnp.broadcast_to(mask, logits.shape[:-1]), rows), jnp.float32(0.0)
    if not soft:
        labels = labels.astype(jnp.int32)
        m = m & (labels >= 0)
        invalid = jnp.where(jnp.any(m & (labels >= vocab)), jnp.nan, 0.0)
    count = jnp.maximum(jnp.sum(m, dtype=jnp.float32), 1.0)
    if weight is not None:
        return fused_cross_entropy(logits, weight, labels, m, z_loss=z_loss, chunk=chunk, ring=ring) / count + invalid
    lf = logits.astype(jnp.float32)
    lse = jax.nn.logsumexp(lf, axis=-1)
    target = labels if soft else jax.nn.one_hot(labels, vocab, out_sharding=spec)
    loss = lse - jnp.sum(lf * target, axis=-1) + z_loss * jnp.square(lse)
    return jnp.sum(jnp.where(m, loss, 0.0)) / count + invalid


@jax.named_scope("sigmoid_cross_entropy")
def sigmoid_cross_entropy(
    logits: jt.Float[jt.Array, "*shape"],
    labels: jt.Float[jt.Array, "*shape"] | jt.Int[jt.Array, "*batch"],
    weight: jt.Float[jt.Array, "cols dim"] | None = None,
    *,
    mask: jt.Bool[jt.Array, "*shape"] | bool = True,
    chunk: int | None = None,
    ring: bool = False,
) -> jt.Float[jt.Array, ""]:
    """Returns the mean of softplus(logits) - labels * logits over the positions where mask, in float32.

    Given weight, the loss never makes all the logits (see fused_cross_entropy). This is the SigLIP loss: the sum over
    the columns of each row, averaged over the rows.

    Args:
        logits: The logits or, given weight, the features x, whose logits are x weight^T.
        labels: Targets in [0, 1], resharded like logits; or, given weight, the positive column of each row. A column
            below 0 means none, and a column of cols or more makes the loss NaN.
        weight: The weight that makes the logits, (cols, dim), or None.
        mask: The positions (given weight, the rows) that count.
        chunk: Given weight, the rows per device per step of fused_cross_entropy.
        ring: Given weight, pass its shards round a ring (see fused_cross_entropy).
    """
    spec, shape = jax.typeof(logits).sharding.spec, logits.shape
    spec, shape = (spec, shape) if weight is None else (jax.P(*spec[:-1]), shape[:-1])
    m, labels = jax.reshard(jnp.broadcast_to(mask, shape), spec), jax.reshard(labels, spec)
    count = jnp.maximum(jnp.sum(m, dtype=jnp.float32), 1.0)
    if weight is not None:
        labels = labels.astype(jnp.int32)
        invalid = jnp.where(jnp.any(m & (labels >= weight.shape[0])), jnp.nan, 0.0)
        return fused_cross_entropy(logits, weight, labels, m, sigmoid=True, chunk=chunk, ring=ring) / count + invalid
    z = logits.astype(jnp.float32)
    return jnp.sum(jnp.where(m, jax.nn.softplus(z) - labels.astype(jnp.float32) * z, 0.0)) / count
