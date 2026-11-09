"""Softmax and sigmoid cross-entropy, from logits or fused with the matmul that makes them."""

import math

import jax
import jax.numpy as jnp
import jaxtyping as jt

from jaxmage import sharding


def _fused(x: jt.Array, w: jt.Array, labels: jt.Array, mask: jt.Array, *, sigmoid: bool = False, z_loss: float = 0.0, chunk: int | None = None, ring_above: int = 2**27) -> jt.Array:
    """Returns the summed cross-entropy of the logits x w^T over the rows where mask, never building the logits.

    The logits and their gradients are made chunk rows per device at a time, in the forward pass. Over mesh axes
    that split both x's rows and w's, w is gathered, or, past ring_above elements, its shards go round a ring, one
    held at a time (a softmax then takes a first pass for the logsumexp). Over axes that split only w's, the
    logsumexp combines across devices.

    Args:
        x: The features, (..., dim).
        w: The weight, (cols, dim).
        labels: Each row's class id.
        mask: Which rows count.
        sigmoid: Sigmoid cross-entropy over every column, with labels the positive column, rather than softmax.
        z_loss: The weight of lse^2, for softmax.
        chunk: Rows per device per step. None takes 2048, or on the ring path all of a device's rows while their
            float32 logits against one shard of w fit 1 GiB.
        ring_above: The size of w past which its shards go round a ring rather than being gathered.
    """
    x_spec, w_spec, sizes = jax.typeof(x).sharding.spec, jax.typeof(w).sharding.spec, jax.typeof(x).sharding.mesh.shape
    rows, cols = sharding.mesh_axes(x_spec[:-1]), sharding.mesh_axes(w_spec[:1])
    ring = tuple(a for a in cols if a in rows and sizes[a] > 1)
    vocab = tuple(a for a in cols if a not in rows and sizes[a] > 1)
    n, use_ring = math.prod(sizes[a] for a in ring), bool(ring) and w.size > ring_above
    row_spec, w_out = jax.P(rows), jax.P(w_spec[0], None)
    x = jnp.reshape(x, (-1, x.shape[-1]), out_sharding=jax.P(rows, None))
    labels, mask = (jnp.reshape(a, (-1,), out_sharding=row_spec) for a in (labels, mask))

    def lse(top: jt.Array, s: jt.Array) -> jt.Array:
        """Returns the rows' logsumexp from their max and sum of exp(logits - max) over this device's columns."""
        new = jax.lax.pmax(top, vocab)
        return new + jnp.log(jax.lax.psum(s * jnp.exp(top - new), vocab))

    def local(x: jt.Array, w: jt.Array, y: jt.Array, m: jt.Array) -> tuple[jt.Array, tuple[jt.Array, jt.Array]]:
        (count, d), v = x.shape, w.shape[0]
        steps = 1 if chunk is None and use_ring and count * v * 4 <= 2**30 else math.ceil(count / (2048 if chunk is None else chunk))
        r = math.ceil(count / steps)
        xs, ys, ms = (jnp.pad(a, [(0, steps * r - count)] + [(0, 0)] * (a.ndim - 1)).reshape(steps, r, *a.shape[1:]) for a in (x, y, m))
        w, lses, dx = w.astype(x.dtype), jnp.zeros((steps, r)), jnp.zeros((steps, r, d), jnp.float32)

        def columns(held: jt.Array) -> jt.Array:
            """Returns the columns of w's shards at ring positions held, in order."""
            index = {}
            for a in reversed(ring):
                held, index[a] = divmod(held, sizes[a])
            shard = 0
            for a in cols:
                shard = shard * sizes[a] + (index[a] if a in index else jax.lax.axis_index(a))
            return (jnp.asarray(shard)[..., None] * v + jnp.arange(v)).reshape(-1)

        def block(w: jt.Array, ids: jt.Array, dw: jt.Array, dx: jt.Array, lses: jt.Array) -> tuple[jt.Array, jt.Array, jt.Array, jt.Array]:
            """Returns dw, dx, the loss sum and the rows' logsumexp after the logits of w, whose column ids are ids."""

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
            w = jax.lax.all_gather(w, ring, axis=0, tiled=True)
            dw, dx, total, lses = block(w, columns(jnp.arange(n)), jnp.zeros(w.shape, jnp.float32), dx, lses)
            dw = jax.lax.psum_scatter(dw.astype(x.dtype), ring, scatter_dimension=0, tiled=True)
        else:
            here = jax.lax.axis_index(ring)

            def rotate[T](a: T) -> T:
                return jax.lax.ppermute(a, ring, [(i, (i + 1) % n) for i in range(n)])

            def maxes(w: jt.Array, top: jt.Array, s: jt.Array) -> tuple[jt.Array, jt.Array]:
                """Returns the rows' max and sum of exp(logits - max), updated with the logits of the shard w."""

                def step(_: None, c: tuple[jt.Array, jt.Array, jt.Array]) -> tuple[None, tuple[jt.Array, jt.Array]]:
                    xc, top, s = c
                    z = jnp.dot(xc, w.T, preferred_element_type=jnp.float32)
                    new = jnp.maximum(top, jnp.max(z, axis=-1))
                    return None, (new, s * jnp.exp(top - new) + jnp.sum(jnp.exp(z - new[:, None]), axis=-1))

                return jax.lax.scan(step, None, (xs, top, s))[1]

            def turn(carry: tuple[jt.Array, jt.Array, jt.Array], _: None) -> tuple[tuple[jt.Array, jt.Array, jt.Array], None]:
                w, top, s = carry
                return (rotate(w), *maxes(w, top, s)), None

            def shard_turn(carry: tuple[jt.Array, jt.Array, jt.Array, jt.Array], k: jt.Array) -> tuple[tuple[jt.Array, jt.Array, jt.Array, jt.Array], None]:
                w, dw, dx, total = carry
                dw, dx, part, _ = block(w, columns((here - k) % n), dw, dx, lses)
                w, dw = rotate((w, dw))
                return (w, dw, dx, total + part), None

            if not sigmoid:
                w_last, top, s = jax.lax.scan(turn, (w, jnp.full((steps, r), -jnp.inf), lses), None, length=n - 1)[0]
                lses = lse(*maxes(w_last, top, s))
            w, dw, dx, total = jax.lax.scan(shard_turn, (w, jnp.zeros(w.shape, jnp.float32), dx, jnp.float32(0.0)), jnp.arange(n - 1))[0]
            dw, dx, part, _ = block(w, columns((here + 1) % n), dw, dx, lses)
            total, dw = total + part, rotate(dw).astype(x.dtype)
        row_terms = 0.0 if sigmoid else jnp.sum(jnp.where(ms, lses + z_loss * jnp.square(lses), 0.0))
        total = jax.lax.psum(total, rows + vocab) + jax.lax.psum(row_terms, rows)
        dw = jax.lax.psum(dw, tuple(a for a in rows if a not in cols))
        return total, (jax.lax.psum(dx, vocab).reshape(steps * r, d)[:count].astype(x.dtype), dw)

    forward = jax.shard_map(local, out_specs=(jax.P(), (jax.P(rows, None), w_out)), check_vma=False)

    @jax.custom_vjp
    def run(x: jt.Array, w: jt.Array, y: jt.Array, m: jt.Array) -> jt.Array:
        return forward(x, w, y, m)[0]

    def backward(grads: tuple[jt.Array, jt.Array], g: jt.Array) -> tuple[jt.Array, jt.Array, None, None]:
        return (g * grads[0]).astype(x.dtype), (g * grads[1]).astype(w.dtype), None, None

    run.defvjp(forward, backward)
    return run(x, jax.reshard(w, w_out), labels, mask)


@jax.named_scope("cross_entropy")
def cross_entropy(
    logits: jt.Float[jt.Array, "*batch vocab"],
    labels: jt.Float[jt.Array, "*batch vocab"] | jt.Int[jt.Array, "*batch"],
    weight: jt.Float[jt.Array, "vocab dim"] | None = None,
    *,
    mask: jt.Bool[jt.Array, "*batch"] | bool = True,
    z_loss: float = 0.0,
    chunk: int | None = None,
    ring_above: int = 2**27,
) -> jt.Float[jt.Array, ""]:
    """Returns the mean of lse - logits[label] + z_loss * lse^2 over the positions where mask, in float32.

    Given weight, the logits are never built (see _fused): that is the LLM loss with weight the unembedding, and
    CLIP's with weight the other tower's embeddings.

    Args:
        logits: The logits or, given weight, the features x, whose logits are x weight^T.
        labels: Class ids, where a class below 0 is masked (as -100 in PyTorch) and one of vocab or more makes the
            loss NaN; or, without weight, target probabilities. They are resharded like logits.
        weight: The weight that makes the logits, (vocab, dim), or None.
        mask: Which positions count.
        z_loss: The weight of lse^2.
        chunk: Rows per device per step, given weight. None takes 2048, or on the ring path all of a device's rows
            while their float32 logits against one shard of weight fit 1 GiB. Each step holds chunk rows' float32
            logits against the columns held; bigger chunks make bigger matmuls, so run faster, and on the ring
            path one step per turn hides the ring's transfers (9% of a 1.3B's step, vocab 128k, on a TPU v4-8).
        ring_above: The size of weight past which it goes round a ring rather than being gathered.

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
        return _fused(logits, weight, labels, m, z_loss=z_loss, chunk=chunk, ring_above=ring_above) / count + invalid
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
    ring_above: int = 2**27,
) -> jt.Float[jt.Array, ""]:
    """Returns the mean of softplus(logits) - labels * logits over the positions where mask, in float32.

    Given weight, the logits are never built (see _fused) and the loss is SigLIP's: each row's sum over the
    columns, averaged over rows.

    Args:
        logits: The logits or, given weight, the features x, whose logits are x weight^T.
        labels: Targets in [0, 1], resharded like logits; or, given weight, each row's positive column, none if
            below 0, where one of cols or more makes the loss NaN.
        weight: The weight that makes the logits, (cols, dim), or None.
        mask: Which positions (given weight, rows) count.
        chunk: Rows per device per step, given weight. None takes 2048, or on the ring path all of a device's rows
            while their float32 logits against one shard of weight fit 1 GiB. Each step holds chunk rows' float32
            logits against the columns held; bigger chunks make bigger matmuls, so run faster, and on the ring
            path one step per turn hides the ring's transfers (9% of a 1.3B's step, vocab 128k, on a TPU v4-8).
        ring_above: The size of weight past which it goes round a ring rather than being gathered.
    """
    spec, shape = jax.typeof(logits).sharding.spec, logits.shape
    spec, shape = (spec, shape) if weight is None else (jax.P(*spec[:-1]), shape[:-1])
    m, labels = jax.reshard(jnp.broadcast_to(mask, shape), spec), jax.reshard(labels, spec)
    count = jnp.maximum(jnp.sum(m, dtype=jnp.float32), 1.0)
    if weight is not None:
        labels = labels.astype(jnp.int32)
        invalid = jnp.where(jnp.any(m & (labels >= weight.shape[0])), jnp.nan, 0.0)
        return _fused(logits, weight, labels, m, sigmoid=True, chunk=chunk, ring_above=ring_above) / count + invalid
    z = logits.astype(jnp.float32)
    return jnp.sum(jnp.where(m, jax.nn.softplus(z) - labels.astype(jnp.float32) * z, 0.0)) / count
