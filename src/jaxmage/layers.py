"""Neural network layers.

Every layer takes dtype, the dtype it computes in, and param_dtype, the dtype of its parameters; both default to
float32. Norms compute their statistics in float32. Weights and activations name their axes, and the rules of jm.rules
(jaxmage.sharding) map the names to mesh axes. Attention kernels are in jaxmage.attention.
"""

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

    The lookup splits the table over dim by all of its sharding's axes (dim must divide by their size), so ids and
    rows move between devices, not the table or its gradient. attend is the tied output layer.

    Raises:
        ValueError: The ids are not split as the rules split ("batch", "length"): XLA would reshard them silently.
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
        names, spec = sharding.row_names(ids.ndim), jax.typeof(ids).sharding.spec
        if spec != (want := sharding.logical(names)):
            raise ValueError(f"the ids are split as {spec}, but the rules split {names} as {want}: split the ids so, or set other rules with jm.rules")
        table = jax.reshard(self.w.value, jax.P(None, sharding.mesh_axes(jax.typeof(self.w.value).sharding.spec)))
        return table.at[ids].get(mode="fill", fill_value=jnp.nan, wrap_negative_indices=False, out_sharding=sharding.logical((*names, "act_embed"))).astype(self.dtype)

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
    """

    scale: module.Param
    bias: module.Param | None
    eps: float = jax.tree.static()
    dtype: jax.typing.DTypeLike = jax.tree.static()

    def __init__(self, dim: int, *, eps: float = 1e-5, bias: bool = True, dtype: jax.typing.DTypeLike = jnp.float32, param_dtype: jax.typing.DTypeLike = jnp.float32) -> None:
        self.scale = module.Param(jnp.ones(dim, param_dtype))
        self.bias = module.Param(jnp.zeros(dim, param_dtype)) if bias else None
        self.eps, self.dtype = eps, dtype

    @jax.named_scope("LayerNorm")
    def __call__(self, x: jt.Float[jt.Array, "*batch dim"]) -> jt.Float[jt.Array, "*batch dim"]:
        xf = x.astype(jnp.float32)
        y = jax.nn.standardize(xf, axis=-1, variance=jnp.var(xf, axis=-1, keepdims=True), epsilon=self.eps) * self.scale.value
        y = y if self.bias is None else y + self.bias.value
        return y.astype(self.dtype)


class RMSNorm(module.Module):
    """y = x / sqrt(mean(x * x) + eps) * scale, over the last axis, in float32."""

    scale: module.Param
    eps: float = jax.tree.static()
    dtype: jax.typing.DTypeLike = jax.tree.static()

    def __init__(self, dim: int, *, eps: float = 1e-6, dtype: jax.typing.DTypeLike = jnp.float32, param_dtype: jax.typing.DTypeLike = jnp.float32) -> None:
        self.scale, self.eps, self.dtype = module.Param(jnp.ones(dim, param_dtype)), eps, dtype

    @jax.named_scope("RMSNorm")
    def __call__(self, x: jt.Float[jt.Array, "*batch dim"]) -> jt.Float[jt.Array, "*batch dim"]:
        xf = x.astype(jnp.float32)
        rstd = jax.lax.rsqrt(jnp.mean(jnp.square(xf), axis=-1, keepdims=True) + self.eps)
        return (xf * (rstd * self.scale.value)).astype(self.dtype)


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
    """Returns x rotated by the first seq positions of rope's tables, computed in float32 and cast back.

    x is (batch, seq, heads, head_dim), or (batch, heads, seq, head_dim) with layout "bhtk".

    The half turn is a roll, or on TPU a matmul with a 0/1 permutation, the activations at HIGHEST precision, which
    spares the half-width slices TPU lays out in padded lanes.
    """
    half, xf = x.shape[-1] // 2, x.astype(jnp.float32)
    cos, sin = (r[..., : x.shape[1], None, :] if layout == "bthk" else r[..., None, : x.shape[2], :] for r in rope)

    def permute(v: jt.Array) -> jt.Array:
        perm = np.roll(np.eye(x.shape[-1], dtype=np.float32), half, axis=-1)
        return jax.lax.dot_general(v, perm, (((v.ndim - 1,), (0,)), ((), ())), precision=(jax.lax.Precision.HIGHEST, jax.lax.Precision.DEFAULT))

    return (xf * cos + jax.lax.platform_dependent(xf, tpu=permute, default=lambda v: jnp.roll(v, half, axis=-1)) * sin).astype(x.dtype)


class Attention(module.Module):
    """Multi-head attention with one fused QKV weight, whose columns are [q | k | v], each head-major.

    The call attends q's queries to k's keys and v's values, each (batch, seq, dim) with whole sequences on each
    device. Without k, it is self-attention in one matmul; without v, k gives both keys and values. segment_ids
    are the queries' and kv_segment_ids the keys' (by default the queries' in self-attention), both or neither.
    The rules place the projections' batch and heads, and the segment ids and mask are resharded to them. rope's
    tables cover the longer of q and k. impl is the kernel (see jaxmage.attention); for an impl of layout "bhtk", as
    Splash, the projections write (batch, heads, seq, head_dim) directly. Scores are scaled by head_dim**-0.5. The
    weights' axes are named ("embed", "heads") and ("heads", "embed"), and the rules place the output's ("batch",
    "length", "act_embed"). "qkv", "context" and "out_proj" name its values for remat policies.
    """

    qkv: Linear
    out: Linear
    q_norm: RMSNorm | None
    k_norm: RMSNorm | None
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
        qk_norm: bool = False,
        bias: bool = False,
        impl: attention.Kernel = attention.Xla(),
        dtype: jax.typing.DTypeLike = jnp.float32,
        param_dtype: jax.typing.DTypeLike = jnp.float32,
    ) -> None:
        k1, k2 = jax.random.split(key)
        self.qkv = Linear(dim, (heads + 2 * kv_heads) * head_dim, k1, bias=bias, axes=("embed", "heads"), dtype=dtype, param_dtype=param_dtype)
        self.out = Linear(heads * head_dim, dim, k2, bias=bias, axes=("heads", "embed"), dtype=dtype, param_dtype=param_dtype)
        self.q_norm = RMSNorm(head_dim, dtype=dtype, param_dtype=param_dtype) if qk_norm else None
        self.k_norm = RMSNorm(head_dim, dtype=dtype, param_dtype=param_dtype) if qk_norm else None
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
    ) -> jt.Float[jt.Array, "batch q_seq dim"]:
        shape, h, kv, layout = q.shape, self.heads, self.kv_heads, self.impl.layout
        if sharding.logical(("length",))[0] or jax.typeof(q).sharding.spec[1] or (k is not None and jax.typeof(k).sharding.spec[1]):
            raise NotImplementedError("attention needs whole sequences on each device")
        if k is None and kv_segment_ids is None:
            kv_segment_ids = segment_ids
        if (segment_ids is None) != (kv_segment_ids is None):
            raise ValueError("cross-attention takes segment_ids and kv_segment_ids together")
        if k is None:
            q, k, v = jnp.split(self._project(q, 0, h + 2 * kv), [h, h + kv], axis=layout.index("h"))
        elif v is None:
            q, (k, v) = self._project(q, 0, h), jnp.split(self._project(k, h, h + 2 * kv), [kv], axis=layout.index("h"))
        else:
            q, k, v = self._project(q, 0, h), self._project(k, h, h + kv), self._project(v, h + kv, h + 2 * kv)
        if self.q_norm is not None and self.k_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None:
            q, k = apply_rope(q, rope, layout), apply_rope(k, rope, layout)
        q_spec = sharding.logical(("batch", "length", "act_heads", None) if layout == "bthk" else ("batch", "act_heads", "length", None))
        segment_ids, kv_segment_ids = jax.tree.map(lambda t: jax.reshard(t, sharding.logical(("batch", "length"))), (segment_ids, kv_segment_ids))
        if mask is not None:
            batch_heads_q_kv = sharding.logical(("batch", "act_heads", None, None))
            mask = jax.reshard(mask, jax.P(*(a if n > 1 else None for a, n in zip(batch_heads_q_kv[4 - mask.ndim :], mask.shape))))

        @jax.shard_map(out_specs=q_spec, check_vma=False)
        def attend(q: jt.Array, k: jt.Array, v: jt.Array, mask: attention.Mask | None, segment_ids: jt.Array | None, kv_segment_ids: jt.Array | None) -> jt.Array:
            return self.impl(q, k, v, mask, segment_ids, kv_segment_ids, is_causal=is_causal, scale=self.head_dim**-0.5)

        context = attend(q, k, v, mask, segment_ids, kv_segment_ids)
        if layout == "bthk":
            context = ad_checkpoint.checkpoint_name(context.reshape(*shape[:-1], h * self.head_dim), "context")
            return ad_checkpoint.checkpoint_name(self.out(context), "out_proj")
        context, lin = ad_checkpoint.checkpoint_name(jnp.asarray(context, self.out.dtype), "context"), self.out
        y = jnp.einsum("bhtk,dhk->btd", context, lin.w.value.astype(context.dtype).reshape(-1, h, self.head_dim), out_sharding=sharding.logical(("batch", "length", "act_embed")))
        return ad_checkpoint.checkpoint_name(y if lin.b is None else y + lin.b.value.astype(y.dtype), "out_proj")

    def _project(self, x: jt.Float[jt.Array, "batch seq dim"], start: int, stop: int) -> jt.Array:
        """Returns x through the fused weight's columns of heads start to stop, as (batch, seq, heads, head_dim), or
        straight into (batch, heads, seq, head_dim) for an impl of layout "bhtk"."""
        hd, lin = self.head_dim, self.qkv
        if (start, stop) != (0, self.heads + 2 * self.kv_heads):
            cols = slice(start * hd, stop * hd)
            lin = lin.replace(w=module.Param(lin.w.value[cols]), b=None if lin.b is None else module.Param(lin.b.value[cols]))
        if self.impl.layout == "bthk":
            return ad_checkpoint.checkpoint_name(lin(x), "qkv").reshape(*x.shape[:-1], stop - start, hd)
        x = jnp.asarray(x, lin.dtype)
        w = lin.w.value.astype(x.dtype).reshape(stop - start, hd, x.shape[-1])
        y = jnp.einsum("btd,hkd->bhtk", x, w, out_sharding=sharding.logical(("batch", "act_heads", "length", None)))
        return ad_checkpoint.checkpoint_name(y if lin.b is None else y + lin.b.value.astype(y.dtype).reshape(stop - start, 1, hd), "qkv")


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


class Stacked[L: Callable[..., jt.Array]](module.Module):
    """n layers from make(key), stacked on a leading axis and run in a lax.scan.

    Every Variable's leading axis is named "layers", for rules and for Muon and Hyperball, which step each layer alone.
    Each layer's weights split over the batch's mesh axes (as FSDP's "fsdp", not tensor parallelism's) are gathered
    once in its step and named "weights".
    The code gathers each in its own dtype, and the layer casts it to its compute dtype after. The backend can move the
    cast before the gather: on TPU the gather and the gradient's reduction run in the compute dtype, and only the
    optimizer's state and update stay in the parameter dtype. A call's key is split into one key per layer,
    passed to each as key (as for dropout; make it from the step, as Dropout describes); its other arguments go to every layer.

    Attributes:
        remat: The names of the values each layer's backward keeps ("qkv", "context", "out_proj", "mlp_up", "mlp_gate", "mlp_down",
            "weights", or the caller's own checkpoint_name), recomputing the rest: () keeps none, and None turns remat off.
            Keeping "weights", as None does, reuses the gathered weights in the backward, which costs the whole stack's
            unsplit weights in memory; large models leave them out, and gather again.
        unroll: lax.scan's unroll, held as an int (True as n, False as 1) since jit caches compare True == 1.
            Unrolled runs faster on GPU and TPU; rolled compiles faster.
    """

    layers: L
    n: int = jax.tree.static()
    remat: tuple[str, ...] | None = jax.tree.static()
    unroll: int = jax.tree.static()

    def __init__(
        self,
        make: Callable[[jt.Key[jt.Array, ""]], L],
        n: int,
        key: jt.Key[jt.Array, ""],
        *,
        remat: tuple[str, ...] | None = None,
        unroll: int | bool = 1,
    ) -> None:
        def stacked(x: Any) -> Any:
            return x.replace(axes=("layers", *(x.axes or (None,) * (x.value.ndim - 1)))) if isinstance(x, module.Variable) else x

        layers = jax.lax.map(make, jax.random.split(key, n))
        self.layers = jax.tree.map(stacked, layers, is_leaf=module.is_variable)
        self.n, self.remat = n, remat
        self.unroll = (n if unroll else 1) if isinstance(unroll, bool) else unroll

    @jax.named_scope("Stacked")
    def __call__(self, x: jt.Array, *args: Any, key: jt.Key[jt.Array, ""] | None = None, **kwargs: Any) -> jt.Array:
        batch_axes = set(sharding.mesh_axes(sharding.logical(("batch",))))

        def gather(w: jt.Array) -> jt.Array:
            """Returns w unsplit over the batch axes, keeping its other axes, or w itself if they do not split it."""
            spec = jax.typeof(w).sharding.spec
            if not batch_axes & set(sharding.mesh_axes(spec)):
                return w
            kept = [tuple(a for a in jax.tree.leaves(e) if a not in batch_axes) for e in spec]
            return ad_checkpoint.checkpoint_name(jax.reshard(w, jax.P(*(e or None for e in kept))), "weights")

        def step(h: jt.Array, xs: tuple[L, jt.Key[jt.Array, ""] | None]) -> tuple[jt.Array, None]:
            layer, k = jax.tree.map(gather, xs[0]), xs[1]
            return (layer(h, *args, **kwargs) if k is None else layer(h, *args, key=k, **kwargs)), None

        run = step if self.remat is None else jax.checkpoint(step, policy=jax.checkpoint_policies.save_only_these_names(*self.remat), prevent_cse=self.unroll != 1)
        keys = None if key is None else jax.random.split(key, self.n)
        return jax.lax.scan(run, x, (self.layers, keys), length=self.n, unroll=self.unroll)[0]


class Dropout(module.Module):
    """Dropout, on while training: model.train(False) turns it off, and then it needs no key.

    Make each step's key from the step, as key = jax.random.fold_in(jax.random.key(seed), opt.step) inside the
    train step: it needs no random state in the checkpoint, is the same after a resume, and is the same on every
    process and mesh (threefry is partitionable, so a sharded mask equals the unsharded one).

    Attributes:
        axis: The name of x's last axis, as "act_mlp" after an up projection: with the names "batch" and "length", it
            gives the mask's sharding.

    Raises:
        ValueError: Called while training with a rate above 0 and no key.
    """

    rate: float = jax.tree.static()
    training: bool = jax.tree.static(default=True)
    axis: str | None = jax.tree.static(default="act_embed")

    @jax.named_scope("Dropout")
    def __call__(self, x: jt.Float[jt.Array, "*shape"], key: jt.Key[jt.Array, ""] | None = None) -> jt.Float[jt.Array, "*shape"]:
        if not self.training or self.rate == 0.0:
            return x
        if key is None:
            raise ValueError("Dropout needs a key while training: pass one, or call model.train(False)")
        keep = 1.0 - self.rate
        mask = jax.random.bernoulli(key, keep, x.shape, out_sharding=sharding.logical((*sharding.row_names(x.ndim - 1), self.axis)))
        return jnp.where(mask, x * (1.0 / keep if keep else 0.0), 0)
