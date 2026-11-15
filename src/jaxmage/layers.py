"""Neural network layers: one with parameters takes dtype, the dtype it computes in, and param_dtype, the dtype it stores."""

from collections.abc import Callable
from typing import Any, Self

import jax
from jax import ad_checkpoint
from jax.nn import initializers
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np

from jaxmage import attention, module, sharding

type Rope = tuple[jt.Float[jt.Array, "*batch seq head_dim"], jt.Float[jt.Array, "*batch seq head_dim"]]


class BatchStat(module.Variable):
    """A running statistic of BatchNorm, which no optimizer trains."""


class Linear(module.Module):
    """y = x w^T + b, with w stored (dout, din), as PyTorch stores it, so the backward pass writes dW in the stored order.

    axes names (din, dout), in the order of the arguments (unnamed, so replicated, by default). w keeps the names in its
    own order, and the rules place them. w is the transpose of w_init's (din, dout) draw. The call's out_sharding is y's
    PartitionSpec. By default the rules place y's axes, named "batch", "length" and out_axis, so tensor parallelism
    splits y's dout, and an FSDP weight is gathered.

    Attributes:
        out_axis: The name of y's last axis: "act_" and dout's name, or None for an unnamed dout.
    """

    w: module.Param
    b: module.Param | None
    out_axis: str | None = jax.tree.static()
    dtype: jax.typing.DTypeLike = jax.tree.static()

    def __init__(
        self,
        din: int,
        dout: int,
        key: jt.Key[jt.Array, ""],
        *,
        bias: bool = True,
        w_init: initializers.Initializer = initializers.lecun_normal(),
        b_init: initializers.Initializer = initializers.zeros,
        axes: tuple[str | None, str | None] = (None, None),
        dtype: jax.typing.DTypeLike = jnp.float32,
        param_dtype: jax.typing.DTypeLike = jnp.float32,
    ) -> None:
        kw, kb = jax.random.split(key)
        out, inp = sharding.logical(axes[::-1])
        self.w = module.Param(w_init(kw, (din, dout), param_dtype, out_sharding=jax.P(inp, out)).T, axes=axes[::-1])
        self.b = module.Param(b_init(kb, (dout,), param_dtype)) if bias else None
        self.out_axis, self.dtype = None if axes[1] is None else "act_" + axes[1], dtype

    @jax.named_scope("Linear")
    def __call__(self, x: jt.Float[jt.Array, "*batch din"], out_sharding: jax.P | None = None) -> jt.Float[jt.Array, "*batch dout"]:
        x = jnp.asarray(x, self.dtype)
        default = sharding.logical((*sharding.row_names(x.ndim - 1), self.out_axis))
        y = jnp.dot(x, self.w.value.astype(x.dtype).T, out_sharding=default if out_sharding is None else out_sharding)
        return y if self.b is None else y + self.b.value.astype(x.dtype)


class Embed(module.Module):
    """A table of num vectors, looked up in dtype, where an id outside [0, num) looks up NaNs.

    The lookup runs where the rules place the table's axes before the batch: the table split over dim by all of its
    mesh axes (dim must divide by their size), and the ids by the batch's other mesh axes. Then the looked-up rows
    move to where the rules place the batch first. So ids and rows move between devices, not the table or its
    gradient. attend is the tied output layer.
    """

    w: module.Param
    dtype: jax.typing.DTypeLike = jax.tree.static()

    def __init__(
        self,
        num: int,
        dim: int,
        key: jt.Key[jt.Array, ""],
        *,
        w_init: initializers.Initializer = initializers.normal(0.02),
        dtype: jax.typing.DTypeLike = jnp.float32,
        param_dtype: jax.typing.DTypeLike = jnp.float32,
    ) -> None:
        axes = ("vocab", "embed")
        self.w = module.Param(w_init(key, (num, dim), param_dtype, out_sharding=sharding.logical(axes)), axes=axes)
        self.dtype = dtype

    @jax.named_scope("Embed")
    def __call__(self, ids: jt.Int[jt.Array, "*batch"]) -> jt.Float[jt.Array, "*batch dim"]:
        names = sharding.row_names(ids.ndim)
        table_first, batch_first = sharding.logical((*self.w.axes, *names)), sharding.logical((*names, *self.w.axes))
        dim, rows = sharding.mesh_axes(table_first[: self.w.value.ndim]), table_first[self.w.value.ndim :]
        table, ids = jax.reshard(self.w.value, jax.P(None, dim)), jax.reshard(ids, jax.P(*rows))
        y = table.at[ids].get(mode="fill", fill_value=jnp.nan, wrap_negative_indices=False, out_sharding=jax.P(*rows, dim))
        y = jax.reshard(y, jax.P(*batch_first[: ids.ndim], sharding.mesh_axes(batch_first[ids.ndim :])))
        return jax.reshard(y, sharding.logical((*names, "act_embed"))).astype(self.dtype)

    @jax.named_scope("Embed.attend")
    def attend(self, x: jt.Float[jt.Array, "*batch dim"]) -> jt.Float[jt.Array, "*batch num"]:
        """Returns the float32 logits x w^T."""
        x = jnp.asarray(x, self.dtype)
        out = sharding.logical((*sharding.row_names(x.ndim - 1), "act_vocab"))
        return jnp.dot(x, self.w.value.astype(x.dtype).T, preferred_element_type=jnp.float32, out_sharding=out)


class Conv(module.Module):
    """A channels-last convolution over len(kernel) spatial axes.

    w has shape (*kernel, cin // groups, cout), its last axes named "conv_in" and "conv_out"; the call gathers it.
    """

    w: module.Param
    b: module.Param | None
    stride: int = jax.tree.static()
    padding: str = jax.tree.static()
    groups: int = jax.tree.static()
    dtype: jax.typing.DTypeLike = jax.tree.static()

    def __init__(
        self,
        cin: int,
        cout: int,
        kernel: tuple[int, ...],
        key: jt.Key[jt.Array, ""],
        *,
        stride: int = 1,
        padding: str = "SAME",
        groups: int = 1,
        bias: bool = True,
        w_init: initializers.Initializer = initializers.lecun_normal(),
        b_init: initializers.Initializer = initializers.zeros,
        dtype: jax.typing.DTypeLike = jnp.float32,
        param_dtype: jax.typing.DTypeLike = jnp.float32,
    ) -> None:
        kw, kb = jax.random.split(key)
        axes = (None,) * len(kernel) + ("conv_in", "conv_out")
        self.w = module.Param(w_init(kw, (*kernel, cin // groups, cout), param_dtype, out_sharding=sharding.logical(axes)), axes=axes)
        self.b = module.Param(b_init(kb, (cout,), param_dtype)) if bias else None
        self.stride, self.padding, self.groups, self.dtype = stride, padding, groups, dtype

    @jax.named_scope("Conv")
    def __call__(self, x: jt.Float[jt.Array, "batch *spatial cin"]) -> jt.Float[jt.Array, "batch *out cout"]:
        x = jnp.asarray(x, self.dtype)
        spatial, w = "DHW"[5 - x.ndim :], jax.reshard(self.w.value, jax.P()).astype(x.dtype)
        dims = (f"N{spatial}C", f"{spatial}IO", f"N{spatial}C")
        y = jax.lax.conv_general_dilated(x, w, (self.stride,) * len(spatial), self.padding, feature_group_count=self.groups, dimension_numbers=dims)
        return y if self.b is None else y + self.b.value.astype(x.dtype)


class LayerNorm(module.Module):
    """y = (x - mean) / sqrt(var + eps) * scale + bias, over the last axis, in float32.

    var is the mean of (x - mean)^2, which stays accurate when the mean is large, where E[x^2] - mean^2 does not.
    With use_scale=False there is no scale (and no Param for it), as for an optimizer that keeps norms fixed.
    """

    scale: module.Param | None
    bias: module.Param | None
    eps: float = jax.tree.static()
    dtype: jax.typing.DTypeLike = jax.tree.static()

    def __init__(self, dim: int, *, eps: float = 1e-5, use_scale: bool = True, bias: bool = True, dtype: jax.typing.DTypeLike = jnp.float32, param_dtype: jax.typing.DTypeLike = jnp.float32) -> None:
        self.scale = module.Param(jnp.ones(dim, param_dtype)) if use_scale else None
        self.bias = module.Param(jnp.zeros(dim, param_dtype)) if bias else None
        self.eps, self.dtype = eps, dtype

    @jax.named_scope("LayerNorm")
    def __call__(self, x: jt.Float[jt.Array, "*batch dim"]) -> jt.Float[jt.Array, "*batch dim"]:
        xf = x.astype(jnp.float32)
        y = jax.nn.standardize(xf, axis=-1, variance=jnp.var(xf, axis=-1, keepdims=True), epsilon=self.eps)
        y = y if self.scale is None else y * self.scale.value
        y = y if self.bias is None else y + self.bias.value
        return y.astype(self.dtype)


class RMSNorm(module.Module):
    """y = x / sqrt(mean(x * x) + eps) * scale, over the last axis, in float32.

    With use_scale=False there is no scale (and no Param for it), as for an optimizer that keeps norms fixed.
    """

    scale: module.Param | None
    eps: float = jax.tree.static()
    dtype: jax.typing.DTypeLike = jax.tree.static()

    def __init__(self, dim: int, *, eps: float = 1e-6, use_scale: bool = True, dtype: jax.typing.DTypeLike = jnp.float32, param_dtype: jax.typing.DTypeLike = jnp.float32) -> None:
        self.scale, self.eps, self.dtype = module.Param(jnp.ones(dim, param_dtype)) if use_scale else None, eps, dtype

    @jax.named_scope("RMSNorm")
    def __call__(self, x: jt.Float[jt.Array, "*batch dim"]) -> jt.Float[jt.Array, "*batch dim"]:
        xf = x.astype(jnp.float32)
        rstd = jax.lax.rsqrt(jnp.mean(jnp.square(xf), axis=-1, keepdims=True) + self.eps)
        return (xf * (rstd if self.scale is None else rstd * self.scale.value)).astype(self.dtype)


class BatchNorm(module.Module):
    """Normalizes over every axis but the last, with float32 running statistics.

    The call returns the output and the module with the updated statistics, to pass to Optimizer.update. Inside a
    shard_map, axis_name names the mesh axes that split the batch, so the statistics are the whole batch's, from two
    pmeans: of the mean, then of the mean of (x - mean)^2, which stays accurate when the mean is large, where
    E[x^2] - mean^2 does not. Under jit with sharded inputs leave it (): XLA already reduces over the batch.
    """

    scale: module.Param
    bias: module.Param
    mean: BatchStat
    var: BatchStat
    momentum: float = jax.tree.static()
    eps: float = jax.tree.static()
    axis_name: str | tuple[str, ...] = jax.tree.static()
    training: bool = jax.tree.static(default=True)
    dtype: jax.typing.DTypeLike = jax.tree.static()

    def __init__(
        self,
        dim: int,
        *,
        momentum: float = 0.9,
        eps: float = 1e-5,
        axis_name: str | tuple[str, ...] = (),
        training: bool = True,
        dtype: jax.typing.DTypeLike = jnp.float32,
        param_dtype: jax.typing.DTypeLike = jnp.float32,
    ) -> None:
        self.scale, self.bias = module.Param(jnp.ones(dim, param_dtype)), module.Param(jnp.zeros(dim, param_dtype))
        self.mean, self.var = BatchStat(jnp.zeros(dim)), BatchStat(jnp.ones(dim))
        self.momentum, self.eps, self.axis_name, self.training, self.dtype = momentum, eps, axis_name, training, dtype

    @jax.named_scope("BatchNorm")
    def __call__(self, x: jt.Float[jt.Array, "*batch dim"]) -> tuple[jt.Float[jt.Array, "*batch dim"], Self]:
        xf = x.astype(jnp.float32)
        if self.training:
            axes, m = tuple(range(x.ndim - 1)), self.momentum
            mean = jax.lax.pmean(jnp.mean(xf, axis=axes), self.axis_name)
            var = jax.lax.pmean(jnp.mean(jnp.square(xf - mean), axis=axes), self.axis_name)
            state = self.replace(mean=BatchStat(m * self.mean.value + (1 - m) * mean), var=BatchStat(m * self.var.value + (1 - m) * var))
        else:
            mean, var, state = self.mean.value, self.var.value, self
        y = jax.nn.standardize(xf, mean=mean, variance=var, epsilon=self.eps) * self.scale.value + self.bias.value
        return y.astype(self.dtype), state


class MLP(module.Module):
    """y = down(act(up(x))), or down(act(gate(x)) * up(x)) with gated=True.

    up's and gate's axes are named ("embed", "mlp"), and down's ("mlp", "embed"), so a split "mlp" axis keeps each gate
    with its value. The outputs of up, gate and down are named "mlp_up", "mlp_gate" and "mlp_down", for remat policies.
    """

    up: Linear
    down: Linear
    gate: Linear | None
    act: Callable[[jt.Array], jt.Array] = jax.tree.static()

    def __init__(
        self,
        dim: int,
        hidden: int,
        key: jt.Key[jt.Array, ""],
        *,
        act: Callable[[jt.Array], jt.Array] = jax.nn.gelu,
        gated: bool = False,
        bias: bool = False,
        dtype: jax.typing.DTypeLike = jnp.float32,
        param_dtype: jax.typing.DTypeLike = jnp.float32,
    ) -> None:
        k1, k2, k3 = jax.random.split(key, 3)
        self.up = Linear(dim, hidden, k1, bias=bias, axes=("embed", "mlp"), dtype=dtype, param_dtype=param_dtype)
        self.down = Linear(hidden, dim, k2, bias=bias, axes=("mlp", "embed"), dtype=dtype, param_dtype=param_dtype)
        self.gate = Linear(dim, hidden, k3, bias=bias, axes=("embed", "mlp"), dtype=dtype, param_dtype=param_dtype) if gated else None
        self.act = act

    @jax.named_scope("MLP")
    def __call__(self, x: jt.Float[jt.Array, "*batch dim"]) -> jt.Float[jt.Array, "*batch dim"]:
        u = ad_checkpoint.checkpoint_name(self.up(x), "mlp_up")
        h = self.act(u) if self.gate is None else self.act(ad_checkpoint.checkpoint_name(self.gate(x), "mlp_gate")) * u
        return ad_checkpoint.checkpoint_name(self.down(h), "mlp_down")


def rope_tables(seq: jt.Int[jt.Array, "*batch"] | int, head_dim: int, theta: float = 10_000.0) -> Rope:
    """Returns the cos and sin tables of rotary position embedding (Su et al., 2021), sin's first half negated.

    Args:
        seq: A length (an integer), or an array of positions, as for packed sequences.
        head_dim: The size of each attention head.
        theta: The base of the frequencies.
    """
    freqs = theta ** (-jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim)
    pos = jnp.arange(seq, dtype=jnp.float32) if jnp.ndim(seq) == 0 else jnp.asarray(seq, jnp.float32)
    angles = pos[..., None] * jnp.tile(freqs, 2)
    return jnp.cos(angles), jnp.sin(angles) * jnp.repeat(jnp.array([-1.0, 1.0], jnp.float32), head_dim // 2)


def apply_rope(x: jt.Float[jt.Array, "batch seq heads head_dim"], rope: Rope, layout: str = "bthk") -> jt.Float[jt.Array, "batch seq heads head_dim"]:
    """Returns x rotated by rope's tables, computed in float32 and cast back.

    x is (batch, seq, heads, head_dim), or (batch, heads, seq, head_dim) with layout "bhtk". The tables are (seq,
    head_dim), or (batch, seq, head_dim) for positions per row, with the seq of x.

    The half turn is a roll, or on TPU a matmul with a 0/1 permutation, the activations at HIGHEST precision, which
    spares the half-width slices TPU lays out in padded lanes.
    """
    half, xf, seq = x.shape[-1] // 2, x.astype(jnp.float32), x.shape[1 if layout == "bthk" else 2]
    if rope[0].shape[-2] != seq:
        raise ValueError(f"rope's tables have {rope[0].shape[-2]} positions for a seq of {seq}: give each of q and k its own tables")
    cos, sin = (r[..., :, None, :] if layout == "bthk" else r[..., None, :, :] for r in rope)

    def permute(v: jt.Array) -> jt.Array:
        perm = np.roll(np.eye(x.shape[-1], dtype=np.float32), half, axis=-1)
        return jax.lax.dot_general(v, perm, (((v.ndim - 1,), (0,)), ((), ())), precision=(jax.lax.Precision.HIGHEST, jax.lax.Precision.DEFAULT))

    return (xf * cos + jax.lax.platform_dependent(xf, tpu=permute, default=lambda v: jnp.roll(v, half, axis=-1)) * sin).astype(x.dtype)


class Attention(module.Module):
    """Multi-head attention with the projections q, k and v, each head-major, and out.

    Without k, the call is self-attention; without v, k gives both keys and values. kv_segment_ids are the keys'
    segment ids, and kv_rope the keys' rope tables, by default the queries' in self-attention. In cross-attention,
    each side has its own positions, as queries after a cache of keys: give rope and kv_rope together. is_causal
    aligns the first query with the first key, so after a cache give a mask, or is_causal=False for one query. impl
    is the kernel (see jaxmage.attention), and scores are scaled by head_dim**-0.5. qk_norm(head_dim, dtype=,
    param_dtype=) makes the norms of the queries' and the keys' heads, as jm.RMSNorm or
    functools.partial(jm.RMSNorm, use_scale=False), or None for none. "qkv" (the output of each of q, k and v),
    "context" and "out_proj" name its values for remat policies.

    Raises:
        NotImplementedError: The rules split the sequence axis.
        ValueError: Cross-attention gets only one of segment_ids and kv_segment_ids, or of rope and kv_rope.
    """

    q: Linear
    k: Linear
    v: Linear
    out: Linear
    q_norm: Callable[[jt.Array], jt.Array] | None
    k_norm: Callable[[jt.Array], jt.Array] | None
    heads: int = jax.tree.static()
    kv_heads: int = jax.tree.static()
    head_dim: int = jax.tree.static()
    impl: attention.Kernel = jax.tree.static()

    def __init__(
        self,
        dim: int,
        key: jt.Key[jt.Array, ""],
        *,
        heads: int,
        kv_heads: int,
        head_dim: int,
        qk_norm: Callable[..., Callable[[jt.Array], jt.Array]] | None = None,
        bias: bool = False,
        impl: attention.Kernel = attention.Xla(),
        dtype: jax.typing.DTypeLike = jnp.float32,
        param_dtype: jax.typing.DTypeLike = jnp.float32,
    ) -> None:
        kq, kk, kv, ko = jax.random.split(key, 4)
        self.q = Linear(dim, heads * head_dim, kq, bias=bias, axes=("embed", "heads"), dtype=dtype, param_dtype=param_dtype)
        self.k = Linear(dim, kv_heads * head_dim, kk, bias=bias, axes=("embed", "heads"), dtype=dtype, param_dtype=param_dtype)
        self.v = Linear(dim, kv_heads * head_dim, kv, bias=bias, axes=("embed", "heads"), dtype=dtype, param_dtype=param_dtype)
        self.out = Linear(heads * head_dim, dim, ko, bias=bias, axes=("heads", "embed"), dtype=dtype, param_dtype=param_dtype)
        self.q_norm = None if qk_norm is None else qk_norm(head_dim, dtype=dtype, param_dtype=param_dtype)
        self.k_norm = None if qk_norm is None else qk_norm(head_dim, dtype=dtype, param_dtype=param_dtype)
        self.heads, self.kv_heads, self.head_dim, self.impl = heads, kv_heads, head_dim, impl

    @jax.named_scope("Attention")
    def __call__(
        self,
        q: jt.Float[jt.Array, "batch q_seq dim"],
        k: jt.Float[jt.Array, "batch kv_seq dim"] | None = None,
        v: jt.Float[jt.Array, "batch kv_seq dim"] | None = None,
        *,
        mask: attention.Mask | None = None,
        segment_ids: jt.Int[jt.Array, "batch q_seq"] | None = None,
        kv_segment_ids: jt.Int[jt.Array, "batch kv_seq"] | None = None,
        is_causal: bool = False,
        rope: Rope | None = None,
        kv_rope: Rope | None = None,
    ) -> jt.Float[jt.Array, "batch q_seq dim"]:
        rows = sharding.logical(("batch", "length"))
        if rows[1]:
            raise NotImplementedError("attention needs whole sequences on each device")
        if k is None and kv_segment_ids is None:
            kv_segment_ids = segment_ids
        if k is None and kv_rope is None:
            kv_rope = rope
        if (segment_ids is None) != (kv_segment_ids is None):
            raise ValueError("cross-attention takes segment_ids and kv_segment_ids together")
        if (rope is None) != (kv_rope is None):
            raise ValueError("cross-attention takes rope and kv_rope together")
        q, k, v = self._heads(q, k, v, rope, kv_rope)
        q_spec = sharding.logical(("batch", "length", "act_heads", None) if self.impl.layout == "bthk" else ("batch", "act_heads", "length", None))
        segment_ids, kv_segment_ids = jax.tree.map(lambda t: jax.reshard(t, rows), (segment_ids, kv_segment_ids))
        if mask is not None:
            batch_heads_q_kv = sharding.logical(("batch", "act_heads", None, None))
            mask = jax.reshard(mask, jax.P(*(a if n > 1 else None for a, n in zip(batch_heads_q_kv[4 - mask.ndim :], mask.shape))))

        @jax.shard_map(out_specs=q_spec, check_vma=False)
        def attend(q: jt.Array, k: jt.Array, v: jt.Array, mask: attention.Mask | None, segment_ids: jt.Array | None, kv_segment_ids: jt.Array | None) -> jt.Array:
            return self.impl(q, k, v, mask, segment_ids, kv_segment_ids, is_causal=is_causal, scale=self.head_dim**-0.5)

        return self._merge(attend(q, k, v, mask, segment_ids, kv_segment_ids))

    def _heads(self, q: jt.Array, k: jt.Array | None, v: jt.Array | None, rope: Rope | None, kv_rope: Rope | None) -> tuple[jt.Array, jt.Array, jt.Array]:
        """Returns the heads of the queries, the keys and the values, after the norms and rope (kv_rope for keys)."""
        k = q if k is None else k
        v = k if v is None else v
        q, k, v = self._project(self.q, q), self._project(self.k, k), self._project(self.v, v)
        if self.q_norm is not None and self.k_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None and kv_rope is not None:
            q, k = apply_rope(q, rope, self.impl.layout), apply_rope(k, kv_rope, self.impl.layout)
        return q, k, v

    def _merge(self, context: jt.Array) -> jt.Array:
        """Returns the output projection of the heads' context, as (batch, seq, dim).

        For an impl of layout "bhtk", the weight is typed reduced over the mesh axes of the context's rows before its
        reshape to heads. Its gradient is then summed over those axes in the weight's own shape, next to the slice
        that keeps each FSDP shard, and TPU makes one reduce-scatter of the two.
        """
        h, lin = self.heads, self.out
        if self.impl.layout == "bthk":
            context = ad_checkpoint.checkpoint_name(context.reshape(*context.shape[:2], h * self.head_dim), "context")
            return ad_checkpoint.checkpoint_name(lin(context), "out_proj")
        context = ad_checkpoint.checkpoint_name(jnp.asarray(context, lin.dtype), "context")
        spec = jax.typeof(context).sharding.spec
        rows = set(sharding.mesh_axes((spec[0], spec[2])))
        w = jax.reshard(lin.w.value.astype(context.dtype), jax.P(None, spec[1], reduced=rows))
        w = jnp.reshape(w, (-1, h, self.head_dim), out_sharding=jax.P(None, spec[1], None, reduced=rows))
        y = jnp.einsum("bhtk,dhk->btd", context, w, out_sharding=sharding.logical(("batch", "length", "act_embed")))
        return ad_checkpoint.checkpoint_name(y if lin.b is None else y + lin.b.value.astype(y.dtype), "out_proj")

    def _project(self, lin: Linear, x: jt.Float[jt.Array, "batch seq dim"]) -> jt.Array:
        """Returns lin(x) as (batch, seq, heads, head_dim).

        An impl of layout "bhtk" gets (batch, heads, seq, head_dim), written directly from the heads of the weight,
        which go where the heads of the result go.
        """
        hd = self.head_dim
        if self.impl.layout == "bthk":
            return ad_checkpoint.checkpoint_name(lin(x), "qkv").reshape(*x.shape[:-1], -1, hd)
        x = jnp.asarray(x, lin.dtype)
        out = sharding.logical(("batch", "act_heads", "length", None))
        w = jnp.reshape(lin.w.value.astype(x.dtype), (-1, hd, x.shape[-1]), out_sharding=jax.P(out[1], None, None))
        y = jnp.einsum("btd,hkd->bhtk", x, w, out_sharding=out)
        return ad_checkpoint.checkpoint_name(y if lin.b is None else y + lin.b.value.astype(y.dtype).reshape(-1, 1, hd), "qkv")


class Block(module.Module):
    """A pre-norm transformer block: x + attn(norm1(x)), then x + mlp(norm2(x)).

    attn(dim, key), norm(dim) and ffn(dim, hidden, key) build the sublayers, each given dtype and param_dtype, as
    attn=functools.partial(Attention, heads=16, kv_heads=8, head_dim=64).
    """

    norm1: Callable[[jt.Array], jt.Array]
    attn: Attention
    norm2: Callable[[jt.Array], jt.Array]
    mlp: Callable[[jt.Array], jt.Array]
    dtype: jax.typing.DTypeLike = jax.tree.static()

    def __init__(
        self,
        dim: int,
        hidden: int,
        key: jt.Key[jt.Array, ""],
        *,
        norm: Callable[..., Callable[[jt.Array], jt.Array]],
        attn: Callable[..., Attention],
        ffn: Callable[..., Callable[[jt.Array], jt.Array]],
        dtype: jax.typing.DTypeLike = jnp.float32,
        param_dtype: jax.typing.DTypeLike = jnp.float32,
    ) -> None:
        k1, k2 = jax.random.split(key)
        self.norm1 = norm(dim, dtype=dtype, param_dtype=param_dtype)
        self.norm2 = norm(dim, dtype=dtype, param_dtype=param_dtype)
        self.attn = attn(dim, k1, dtype=dtype, param_dtype=param_dtype)
        self.mlp = ffn(dim, hidden, k2, dtype=dtype, param_dtype=param_dtype)
        self.dtype = dtype

    @jax.named_scope("Block")
    def __call__(
        self,
        x: jt.Float[jt.Array, "batch seq dim"],
        rope: Rope | None = None,
        *,
        mask: attention.Mask | None = None,
        segment_ids: jt.Int[jt.Array, "batch seq"] | None = None,
        is_causal: bool = True,
    ) -> jt.Float[jt.Array, "batch seq dim"]:
        x = jnp.asarray(x, self.dtype)
        x = x + self.attn(self.norm1(x), mask=mask, segment_ids=segment_ids, is_causal=is_causal, rope=rope)
        return x + self.mlp(self.norm2(x))


def gather_weights[T](tree: T) -> T:
    """Returns tree inside a shard_map, each Variable gathered as Stacked gathers it outside one, named "weights" if it moves.

    tree's Variables hold this device's shards where the rules place them. A layer stacked by Stacked(gather=False)
    calls it on itself first, under the rules that place its weights. Its backward then reduce-scatters each weight's
    gradient, where a gather before the shard_map all-reduces the whole gradient and slices it.
    """

    def leaf(v: Any) -> Any:
        if not isinstance(v, module.Variable):
            return v
        names, value = v.axes[len(v.axes) - v.value.ndim :], v.value
        for i, (held, want) in enumerate(zip(sharding.logical(names), sharding.logical(("batch", *names))[1:], strict=True)):
            held, want = sharding.mesh_axes((held,)), sharding.mesh_axes((want,))
            moved = tuple(a for a in held if a not in want)
            assert held[len(held) - len(moved) :] == moved, f"the gathered mesh axes {moved} must be the minor axes of {held}"
            value = jax.lax.all_gather(value, moved, axis=i, tiled=True) if moved else value
        return v if value is v.value else v.replace(value=ad_checkpoint.checkpoint_name(value, "weights"))

    return jax.tree.map(leaf, tree, is_leaf=module.is_variable)


class Stacked[L: Callable[..., jt.Array]](module.Module):
    """n layers from make(key), stacked on a leading axis and run in a lax.scan.

    Every Variable's leading axis is named "layers", for rules and for Muon and Hyperball, which step each layer alone.
    Each layer's weights move once in its step to where the rules place their axes beside the batch (FSDP's "fsdp"
    is gathered, tensor parallelism's "tp" is kept), and those that move are named "weights", unless gather is False.
    A call's key is split into one key per layer, passed to each as key (as for dropout); its other arguments go to
    every layer.

    Attributes:
        remat: The names of the values each layer's backward keeps ("qkv", "context", "out_proj", "mlp_up",
            "mlp_gate", "mlp_down", "weights", or the caller's own checkpoint_name), recomputing the rest: () keeps
            none, and None turns remat off. Keeping "weights", as None does, reuses the gathered weights in the
            backward, which costs the whole stack's unsplit weights in memory; large models leave them out, and
            gather again.
        unroll: lax.scan's unroll, held as an int (True as n, False as 1) since jit caches compare True == 1.
            Unrolled runs faster on GPU and TPU; rolled compiles faster.
        gather: False passes each layer its weights as stored, for a layer that runs in a shard_map and gathers them
            itself with gather_weights, so that its backward reduce-scatters their gradients.
    """

    layers: L
    n: int = jax.tree.static()
    remat: tuple[str, ...] | None = jax.tree.static()
    unroll: int = jax.tree.static()
    gather: bool = jax.tree.static()

    def __init__(
        self,
        make: Callable[[jt.Key[jt.Array, ""]], L],
        n: int,
        key: jt.Key[jt.Array, ""],
        *,
        remat: tuple[str, ...] | None = None,
        unroll: int | bool = 1,
        gather: bool = True,
    ) -> None:
        def stacked(x: Any) -> Any:
            return x.replace(axes=("layers", *(x.axes or (None,) * (x.value.ndim - 1)))) if isinstance(x, module.Variable) else x

        self.layers = jax.tree.map(stacked, jax.lax.map(make, jax.random.split(key, n)), is_leaf=module.is_variable)
        self.n, self.remat, self.gather = n, remat, gather
        self.unroll = (n if unroll else 1) if isinstance(unroll, bool) else unroll

    @jax.named_scope("Stacked")
    def __call__(self, x: jt.Array, *args: Any, key: jt.Key[jt.Array, ""] | None = None, **kwargs: Any) -> jt.Array:
        def move(v: Any) -> Any:
            """Returns the Variable v where the rules place its value's axes beside the batch, named "weights" if it moves."""
            if not isinstance(v, module.Variable):
                return v
            want = jax.P(*sharding.logical(("batch", *v.axes[len(v.axes) - v.value.ndim :]))[1:])
            if jax.typeof(v.value).sharding.spec == want:
                return v
            return v.replace(value=ad_checkpoint.checkpoint_name(jax.reshard(v.value, want), "weights"))

        def step(h: jt.Array, xs: tuple[L, jt.Key[jt.Array, ""] | None]) -> tuple[jt.Array, None]:
            layer, k = jax.tree.map(move, xs[0], is_leaf=module.is_variable) if self.gather else xs[0], xs[1]
            return (layer(h, *args, **kwargs) if k is None else layer(h, *args, key=k, **kwargs)), None

        run = step if self.remat is None else jax.checkpoint(step, policy=jax.checkpoint_policies.save_only_these_names(*self.remat), prevent_cse=self.unroll != 1)
        keys = None if key is None else jax.random.split(key, self.n)
        return jax.lax.scan(run, x, (self.layers, keys), length=self.n, unroll=self.unroll)[0]


class Dropout(module.Module):
    """Dropout, on while training: model.train(False) turns it off, and then it needs no key.

    Make each step's key from the step, as key = jax.random.fold_in(jax.random.key(seed), opt.step) inside the
    train step: it needs no random state in the checkpoint, is the same after a resume, and is the same on every
    process and mesh (threefry is partitionable, so a sharded mask equals the unsharded one). The mask is split as
    x is.

    Raises:
        ValueError: Called while training with a rate above 0 and no key.
    """

    rate: float = jax.tree.static()
    training: bool = jax.tree.static(default=True)

    @jax.named_scope("Dropout")
    def __call__(self, x: jt.Float[jt.Array, "*shape"], key: jt.Key[jt.Array, ""] | None = None) -> jt.Float[jt.Array, "*shape"]:
        if not self.training or self.rate == 0.0:
            return x
        if key is None:
            raise ValueError("Dropout needs a key while training: pass one, or call model.train(False)")
        keep = 1.0 - self.rate
        mask = jax.random.bernoulli(key, keep, x.shape, out_sharding=jax.typeof(x).sharding.spec)
        return jnp.where(mask, x * (1.0 / keep if keep else 0.0), 0)
