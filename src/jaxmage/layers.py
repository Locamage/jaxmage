"""Define neural network layers. Layers with parameters take `dtype` (compute) and `param_dtype` (storage)."""

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any, Literal, Self

import jax
from jax import ad_checkpoint, lax, nn
from jax import numpy as jnp
import jaxtyping as jt

from jaxmage import attention, module, sharding
from jaxmage.attention import Kernel, Mask, SegmentIds

type Init = nn.initializers.Initializer
type Dtype = jt.DTypeLike
type Key = jt.Key[jt.Array, ""]
type Act = Callable[[jt.Array], jt.Array]
type Norm = Callable[..., Act]
type Pad = str | Sequence[tuple[int, int]]
type Rope = tuple[jt.Float32[jt.Array, "*batch seq half_head_dim"], jt.Float32[jt.Array, "*batch seq half_head_dim"]]
type Ropes = Rope | tuple[Rope, Rope]
type Segs = jt.Int[jt.Array, "batch q_seq"] | SegmentIds
type Q = jt.Float[jt.Array, "batch q_seq dim"]
type KV = jt.Float[jt.Array, "batch kv_seq dim"]

_NORM_EXCLUDE: sharding.Axes = ("activation_batch", "activation_length", "activation_heads", "activation_kv_heads")


class BatchStat(module.Variable):
    """Hold a running statistic for BatchNorm. Optimizers skip this variable."""


class Linear(module.Module):
    """Compute `x w^T + b` with `w` of shape `(dout, din)`. Use `axes` for `(din, dout)` sharding. Defaults: `bias=True`, `w_init=lecun_normal()`, `b_init=zeros`, `dtype=param_dtype=float32`."""

    w: module.Param
    b: module.Param | None
    out_axis: str | None = jax.tree.static()
    dtype: Dtype = jax.tree.static()
    preferred_element_type: Dtype | None = jax.tree.static(default=None)
    precision: lax.PrecisionLike = jax.tree.static(default=None)

    def __init__(
        self,
        din: int,
        dout: int,
        key: Key,
        *,
        bias: bool = True,
        w_init: Init = nn.initializers.lecun_normal(),
        b_init: Init = nn.initializers.zeros,
        axes: tuple[str | None, str | None] = (None, None),
        dtype: Dtype = jnp.float32,
        param_dtype: Dtype = jnp.float32,
        preferred_element_type: Dtype | None = None,
        precision: lax.PrecisionLike = None,
    ) -> None:
        w_key, b_key = jax.random.split(key)
        out_spec, in_spec = sharding.spec(axes[::-1], shape=(dout, din))
        self.w = module.Param(w_init(w_key, (din, dout), param_dtype, out_sharding=jax.P(in_spec, out_spec)).T, axes=axes[::-1])
        b_axes = () if axes[1] is None else (axes[1],)
        self.b = module.Param(b_init(b_key, (dout,), param_dtype, out_sharding=sharding.spec(b_axes, shape=(dout,))), axes=b_axes) if bias else None
        self.out_axis = None if axes[1] is None or dout == 1 else f"activation_{axes[1]}"
        self.dtype, self.preferred_element_type, self.precision = dtype, preferred_element_type, precision

    @jax.named_scope("Linear")
    def __call__(self, x: jt.Float[jt.Array, "*batch din"]) -> jt.Float[jt.Array, "*batch dout"]:
        assert x.ndim >= 1 and x.shape[-1] == self.w.value.shape[1], f"expected last dim {self.w.value.shape[1]}, got {x.shape}"
        x = jnp.asarray(x, self.dtype)
        w_spec = sharding.spec(self.w.axes, reduced=("activation_batch",) if x.ndim > 1 and x.shape[0] != 1 else (), exclude=("activation_batch",), shape=self.w.value.shape)
        w = self.w.value.astype(x.dtype) if x.dtype.itemsize < self.w.value.dtype.itemsize else self.w.value
        w = ad_checkpoint.checkpoint_name(jax.reshard(w, w_spec), "weights").astype(x.dtype)
        out_spec = sharding.activation_spec(x.ndim, self.out_axis, shape=(*x.shape[:-1], w.shape[0]))
        y = lax.dot_general(x, w, (((x.ndim - 1,), (1,)), ((), ())), precision=self.precision, preferred_element_type=self.preferred_element_type, out_sharding=out_spec)
        if self.b is None:
            return y
        b = self.b.value.astype(y.dtype) if y.dtype.itemsize < self.b.value.dtype.itemsize else self.b.value
        return y + ad_checkpoint.checkpoint_name(jax.reshard(b, jax.P(out_spec[-1])), "weights").astype(y.dtype)


class Embed(module.Module):
    """Look up rows from a `(num, dim)` table named `('vocab', 'embed')`. Return NaN for out-of-range ids."""

    w: module.Param
    dtype: Dtype = jax.tree.static()

    def __init__(self, num: int, dim: int, key: Key, *, w_init: Init = nn.initializers.normal(0.02), dtype: Dtype = jnp.float32, param_dtype: Dtype = jnp.float32) -> None:
        self.w = module.Param(w_init(key, (num, dim), param_dtype, out_sharding=sharding.spec(("vocab", "embed"), shape=(num, dim))), axes=("vocab", "embed"))
        self.dtype = dtype

    @jax.named_scope("Embed")
    def __call__(self, ids: jt.Int[jt.Array, "*batch"]) -> jt.Float[jt.Array, "*batch dim"]:
        assert jnp.issubdtype(ids.dtype, jnp.integer), f"embed ids must be integer, got {ids.dtype}"
        w_shape, w_dtype = self.w.value.shape, self.w.value.dtype
        out_shape = (*ids.shape, w_shape[1])
        w_spec = sharding.spec(self.w.axes, shape=w_shape)
        tab_spec = sharding.spec((None, self.w.axes), shape=w_shape)
        idx_spec = jax.P(*sharding.activation_spec(ids.ndim + 1, exclude=self.w.axes, shape=out_shape).partitions[:-1])
        vocab_axes = tuple(axis for axis in jax.tree.leaves(w_spec[:1]) if sharding.axis_size(jax.P(axis)) > 1)
        vocab_shards = sharding.axis_size(jax.P(w_spec[0]))
        tiled_bwd = vocab_shards > 1 and not w_spec[1] and tab_spec[1] == w_spec[0] and w_shape[0] % (8 * vocab_shards) == 0 and w_shape[1] % (128 * vocab_shards) == 0

        @jax.custom_vjp
        def lookup(w: jt.Float[jt.Array, "vocab dim"], idx: jt.Int[jt.Array, "*batch"]) -> jt.Float[jt.Array, "*batch dim"]:
            table = w.astype(self.dtype) if jnp.dtype(self.dtype).itemsize < w.dtype.itemsize else w
            table = jax.reshard(table, tab_spec).astype(self.dtype)
            return table.at[idx].get(mode="fill", fill_value=jnp.nan, wrap_negative_indices=False, out_sharding=idx_spec + jax.P(tab_spec[1]))

        def lookup_bwd(idx: jt.Int[jt.Array, "*batch"], grad_y: jt.Float[jt.Array, "*batch dim"]) -> tuple[jt.Float[jt.Array, "vocab dim"], None]:
            grad_w = jnp.zeros(w_shape, w_dtype, out_sharding=tab_spec).at[idx].add(grad_y.astype(w_dtype), mode="drop", wrap_negative_indices=False, out_sharding=tab_spec)
            if tiled_bwd:
                axis_name: Any = vocab_axes[0] if len(vocab_axes) == 1 else vocab_axes
                local_vocab, local_dim = w_shape[0] // vocab_shards, w_shape[1] // vocab_shards

                def to_vocab(grad_shard: jt.Array) -> jt.Array:
                    exchanged = lax.all_to_all(grad_shard.reshape(vocab_shards, local_vocab // 8, 8, local_dim // 128, 128), axis_name, split_axis=0, concat_axis=0, tiled=False)
                    return jnp.transpose(exchanged, (1, 2, 0, 3, 4)).reshape(local_vocab, w_shape[1])

                return jax.shard_map(to_vocab, in_specs=tab_spec, out_specs=w_spec, check_vma=False)(grad_w), None
            return jax.reshard(grad_w, w_spec), None

        lookup.defvjp(lambda w, idx: (lookup(w, idx), idx), lookup_bwd)
        y = jax.reshard(lookup(self.w.value, jnp.asarray(ids, out_sharding=idx_spec)), sharding.activation_spec(ids.ndim + 1, self.w.axes, shape=out_shape))
        return jax.reshard(y, sharding.activation_spec(ids.ndim + 1, "activation_embed", shape=out_shape))

    @jax.named_scope("Embed.attend")
    def attend(self, x: jt.Float[jt.Array, "*batch dim"]) -> jt.Float32[jt.Array, "*batch num"]:
        """Return float32 logits `x w^T`."""
        assert x.ndim >= 1 and x.shape[-1] == self.w.value.shape[1], f"expected last dim {self.w.value.shape[1]}, got {x.shape}"
        x = jnp.asarray(x, self.dtype)
        w_spec = sharding.spec(self.w.axes, reduced=("activation_batch",) if x.ndim > 1 and x.shape[0] != 1 else (), exclude=("activation_batch",), shape=self.w.value.shape)
        w = self.w.value.astype(x.dtype) if x.dtype.itemsize < self.w.value.dtype.itemsize else self.w.value
        w = ad_checkpoint.checkpoint_name(jax.reshard(w, w_spec), "weights").astype(x.dtype)
        out_spec = sharding.activation_spec(x.ndim, "activation_vocab", shape=(*x.shape[:-1], w.shape[0]))
        return lax.dot_general(x, w, (((x.ndim - 1,), (1,)), ((), ())), preferred_element_type=jnp.float32, out_sharding=out_spec)


class Conv(module.Module):
    """Run channels-last convolution with `w` of shape `(*kernel, cin // groups, cout)`. Defaults: `bias=True`, `w_init=lecun_normal()`, `b_init=zeros`, `dtype=param_dtype=float32`."""

    w: module.Param
    b: module.Param | None
    stride: int | tuple[int, ...] = jax.tree.static()
    padding: Pad = jax.tree.static()
    groups: int = jax.tree.static()
    dtype: Dtype = jax.tree.static()
    preferred_element_type: Dtype | None = jax.tree.static(default=None)
    precision: lax.PrecisionLike = jax.tree.static(default=None)

    def __init__(
        self,
        cin: int,
        cout: int,
        kernel: tuple[int, ...],
        key: Key,
        *,
        stride: int | tuple[int, ...] = 1,
        padding: Pad = "SAME",
        groups: int = 1,
        bias: bool = True,
        w_init: Init = nn.initializers.lecun_normal(),
        b_init: Init = nn.initializers.zeros,
        dtype: Dtype = jnp.float32,
        param_dtype: Dtype = jnp.float32,
        preferred_element_type: Dtype | None = None,
        precision: lax.PrecisionLike = None,
    ) -> None:
        strides = (stride,) * len(kernel) if isinstance(stride, int) else stride
        if not kernel or any(k < 1 for k in kernel) or cin < 1 or cout < 1 or groups < 1 or cin % groups or cout % groups or len(strides) != len(kernel) or any(stride_i < 1 for stride_i in strides):
            raise ValueError(f"need positive kernel ({kernel}), stride ({stride}), groups ({groups}), and positive cin ({cin})/cout ({cout}) divisible by groups")
        w_key, b_key = jax.random.split(key)
        axes = (None,) * len(kernel) + ("conv_in", "conv_out")
        w_shape = (*kernel, cin // groups, cout)
        self.w = module.Param(w_init(w_key, w_shape, param_dtype, out_sharding=sharding.spec(axes, shape=w_shape)), axes=axes)
        self.b = module.Param(b_init(b_key, (cout,), param_dtype, out_sharding=sharding.spec(("conv_out",), shape=(cout,))), axes=("conv_out",)) if bias else None
        self.stride, self.padding, self.groups = strides, padding, groups
        self.dtype, self.preferred_element_type, self.precision = dtype, preferred_element_type, precision

    @jax.named_scope("Conv")
    def __call__(self, x: jt.Float[jt.Array, "batch *spatial cin"]) -> jt.Float[jt.Array, "batch *out cout"]:
        rank = self.w.value.ndim - 2
        assert x.ndim == rank + 2 and x.shape[-1] == self.w.value.shape[-2] * self.groups, f"expected rank {rank + 2} with {self.w.value.shape[-2] * self.groups} channels, got {x.shape}"
        x = jnp.asarray(x, self.dtype)
        io_axes = (0, rank + 1, *range(1, rank + 1))
        dims = lax.ConvDimensionNumbers(io_axes, (rank + 1, rank, *range(rank)), io_axes)
        out_spec = sharding.spec(("activation_batch", *(None,) * rank, "activation_conv_out"), shape=(x.shape[0], *(0,) * rank, self.w.value.shape[-1]))
        w_spec = sharding.spec(self.w.axes, exclude=("activation_batch",), shape=self.w.value.shape) if self.groups == 1 else jax.P(*(None,) * (rank + 1), out_spec[-1])
        w = self.w.value.astype(x.dtype) if x.dtype.itemsize < self.w.value.dtype.itemsize else self.w.value
        w = ad_checkpoint.checkpoint_name(jax.reshard(w, w_spec), "weights").astype(x.dtype)
        strides = (self.stride,) * rank if isinstance(self.stride, int) else self.stride
        conv = partial(lax.conv_general_dilated, window_strides=strides, padding=self.padding, dimension_numbers=dims, precision=self.precision, preferred_element_type=self.preferred_element_type)
        if self.groups == 1:
            y = conv(x, w, out_sharding=out_spec)
        else:
            out_shards = sharding.axis_size(jax.P(out_spec[-1]))
            if self.groups % out_shards:
                if out_shards % self.groups:
                    raise ValueError(f"groups ({self.groups}) and conv_out mesh shards ({out_shards}) must divide each other")
                x_rep = jax.reshard(x, jax.P(*out_spec[:-1], None)).reshape(*x.shape[:-1], self.groups, -1)
                x = jnp.repeat(x_rep, out_shards // self.groups, axis=-2).reshape(*x.shape[:-1], -1)
            run = jax.shard_map(lambda x_local, w_sh: conv(x_local, w_sh, feature_group_count=x_local.shape[-1] // w_sh.shape[-2]), out_specs=out_spec)
            y = run(jax.reshard(x, out_spec), w)
        if self.b is None:
            return y
        b = self.b.value.astype(y.dtype) if y.dtype.itemsize < self.b.value.dtype.itemsize else self.b.value
        return y + ad_checkpoint.checkpoint_name(jax.reshard(b, jax.P(out_spec[-1])), "weights").astype(y.dtype)


class LayerNorm(module.Module):
    """Normalize the last axis in float32 with two-pass variance: `(x - mean) / sqrt(var + eps) * scale + bias`."""

    scale: module.Param | None
    bias: module.Param | None
    eps: float = jax.tree.static()
    dtype: Dtype = jax.tree.static()

    def __init__(self, dim: int, *, eps: float = 1e-5, use_scale: bool = True, bias: bool = True, dtype: Dtype = jnp.float32, param_dtype: Dtype = jnp.float32) -> None:
        norm_spec = sharding.spec(("norm",), shape=(dim,))
        self.scale = module.Param(jnp.ones(dim, param_dtype, out_sharding=norm_spec), axes=("norm",)) if use_scale else None
        self.bias = module.Param(jnp.zeros(dim, param_dtype, out_sharding=norm_spec), axes=("norm",)) if bias else None
        self.eps, self.dtype = eps, dtype

    @jax.named_scope("LayerNorm")
    def __call__(self, x: jt.Float[jt.Array, "*batch dim"]) -> jt.Float[jt.Array, "*batch dim"]:
        assert x.ndim >= 1 and (self.scale is None or x.shape[-1] == self.scale.value.shape[0]) and (self.bias is None or x.shape[-1] == self.bias.value.shape[0])

        @jax.custom_vjp
        def normalize(arr: jt.Array) -> jt.Array:
            vals = arr.astype(jnp.float32)
            centered = vals - jnp.mean(vals, axis=-1, keepdims=True)
            return centered * lax.rsqrt(jnp.mean(jnp.square(centered), axis=-1, keepdims=True) + self.eps)

        def fwd(arr: jt.Array) -> tuple[jt.Array, tuple[jt.Array, jt.Array, jt.Array]]:
            vals = arr.astype(jnp.float32)
            mean = jnp.mean(vals, axis=-1, keepdims=True)
            centered = vals - mean
            rstd = lax.rsqrt(jnp.mean(jnp.square(centered), axis=-1, keepdims=True) + self.eps)
            return centered * rstd, (arr, mean, rstd)

        def bwd(saved: tuple[jt.Array, jt.Array, jt.Array], grad_y: jt.Array) -> tuple[jt.Array]:
            arr, mean, rstd = saved
            normed = (arr.astype(jnp.float32) - mean) * rstd
            dx = rstd * (grad_y - jnp.mean(grad_y, axis=-1, keepdims=True) - normed * jnp.mean(grad_y * normed, axis=-1, keepdims=True))
            return (dx.astype(arr.dtype),)

        normalize.defvjp(fwd, bwd)
        norm_spec = sharding.spec(("norm",), exclude=_NORM_EXCLUDE, shape=(x.shape[-1],))
        y = normalize(x)
        y = y if self.scale is None else y * jax.reshard(self.scale.value, norm_spec).astype(jnp.float32)
        return (y if self.bias is None else y + jax.reshard(self.bias.value, norm_spec).astype(jnp.float32)).astype(self.dtype)


class RMSNorm(module.Module):
    """Normalize the last axis in float32 by root mean square: `x / sqrt(mean(x^2) + eps) * scale`."""

    scale: module.Param | None
    eps: float = jax.tree.static()
    dtype: Dtype = jax.tree.static()

    def __init__(self, dim: int, *, eps: float = 1e-6, use_scale: bool = True, dtype: Dtype = jnp.float32, param_dtype: Dtype = jnp.float32) -> None:
        self.scale = module.Param(jnp.ones(dim, param_dtype, out_sharding=sharding.spec(("norm",), shape=(dim,))), axes=("norm",)) if use_scale else None
        self.eps, self.dtype = eps, dtype

    @jax.named_scope("RMSNorm")
    def __call__(self, x: jt.Float[jt.Array, "*batch dim"]) -> jt.Float[jt.Array, "*batch dim"]:
        assert x.ndim >= 1 and (self.scale is None or x.shape[-1] == self.scale.value.shape[0])

        @jax.custom_vjp
        def normalize(arr: jt.Array) -> jt.Array:
            vals = arr.astype(jnp.float32)
            return vals * lax.rsqrt(jnp.mean(jnp.square(vals), axis=-1, keepdims=True) + self.eps)

        def fwd(arr: jt.Array) -> tuple[jt.Array, tuple[jt.Array, jt.Array]]:
            vals = arr.astype(jnp.float32)
            rstd = lax.rsqrt(jnp.mean(jnp.square(vals), axis=-1, keepdims=True) + self.eps)
            return vals * rstd, (arr, rstd)

        def bwd(saved: tuple[jt.Array, jt.Array], grad_y: jt.Array) -> tuple[jt.Array]:
            arr, rstd = saved
            normed = arr.astype(jnp.float32) * rstd
            return ((rstd * (grad_y - normed * jnp.mean(grad_y * normed, axis=-1, keepdims=True))).astype(arr.dtype),)

        normalize.defvjp(fwd, bwd)
        y = normalize(x)
        if self.scale is not None:
            y = y * jax.reshard(self.scale.value, sharding.spec(("norm",), exclude=_NORM_EXCLUDE, shape=(x.shape[-1],))).astype(jnp.float32)
        return y.astype(self.dtype)


class BatchNorm(module.Module):
    """Normalize all axes except the last in float32 with two-pass running statistics. Return `(y, updated_self)`."""

    scale: module.Param
    bias: module.Param
    mean: BatchStat
    var: BatchStat
    momentum: float = jax.tree.static()
    eps: float = jax.tree.static()
    training: bool = jax.tree.static(default=True)
    dtype: Dtype = jax.tree.static()

    def __init__(self, dim: int, *, momentum: float = 0.9, eps: float = 1e-5, training: bool = True, dtype: Dtype = jnp.float32, param_dtype: Dtype = jnp.float32) -> None:
        norm_spec = sharding.spec(("norm",), shape=(dim,))
        self.scale = module.Param(jnp.ones(dim, param_dtype, out_sharding=norm_spec), axes=("norm",))
        self.bias = module.Param(jnp.zeros(dim, param_dtype, out_sharding=norm_spec), axes=("norm",))
        self.mean = BatchStat(jnp.zeros(dim, out_sharding=norm_spec), axes=("norm",))
        self.var = BatchStat(jnp.ones(dim, out_sharding=norm_spec), axes=("norm",))
        self.momentum, self.eps, self.training, self.dtype = momentum, eps, training, dtype

    @jax.named_scope("BatchNorm")
    def __call__(self, x: jt.Float[jt.Array, "*batch dim"]) -> tuple[jt.Float[jt.Array, "*batch dim"], Self]:
        assert x.ndim >= 1 and x.shape[-1] == self.scale.value.shape[0]
        x = x.astype(jnp.float32)
        norm_spec = sharding.spec(("norm",), exclude=_NORM_EXCLUDE, shape=(x.shape[-1],))
        if self.training:
            count = x.size // x.shape[-1]
            mean = jnp.einsum("...c->c", x, out_sharding=norm_spec) / count
            var = jnp.einsum("...c->c", jnp.square(x - lax.stop_gradient(mean)), out_sharding=norm_spec) / count
            state_spec = sharding.spec(("norm",), shape=(x.shape[-1],))
            mean_val = self.momentum * self.mean.value + (1 - self.momentum) * jax.reshard(mean, state_spec)
            var_val = self.momentum * self.var.value + (1 - self.momentum) * jax.reshard(var, state_spec)
            state = self.replace(mean=self.mean.replace(value=mean_val), var=self.var.replace(value=var_val))
        else:
            mean, var = (jax.reshard(stat.value, norm_spec).astype(jnp.float32) for stat in (self.mean, self.var))
            state = self
        scale, bias = (jax.reshard(param.value, norm_spec).astype(jnp.float32) for param in (self.scale, self.bias))
        return ((x - mean) * lax.rsqrt(var + self.eps) * scale + bias).astype(self.dtype), state


class MLP(module.Module):
    """Compute `down(act(up(x)))`, or `down(act(gate(x)) * up(x))` when `gated=True`. Checkpoint names: `mlp_up`, `mlp_gate`, `mlp_down`."""

    up: Linear
    down: Linear
    gate: Linear | None
    act: Act = jax.tree.static()

    def __init__(
        self,
        dim: int,
        hidden: int,
        key: Key,
        *,
        act: Act = nn.gelu,
        gated: bool = False,
        bias: bool = False,
        w_init: Init = nn.initializers.lecun_normal(),
        b_init: Init = nn.initializers.zeros,
        down_init: Init | None = None,
        dtype: Dtype = jnp.float32,
        param_dtype: Dtype = jnp.float32,
        preferred_element_type: Dtype | None = None,
        precision: lax.PrecisionLike = None,
    ) -> None:
        up_key, down_key, gate_key = jax.random.split(key, 3)
        lin = partial(Linear, bias=bias, w_init=w_init, b_init=b_init, dtype=dtype, param_dtype=param_dtype, preferred_element_type=preferred_element_type, precision=precision)
        self.up = lin(dim, hidden, up_key, axes=("embed", "mlp"))
        self.gate = lin(dim, hidden, gate_key, axes=("embed", "mlp")) if gated else None
        self.down = lin(hidden, dim, down_key, axes=("mlp", "embed")) if down_init is None else lin(hidden, dim, down_key, w_init=down_init, axes=("mlp", "embed"))
        self.act = act

    @jax.named_scope("MLP")
    def __call__(self, x: jt.Float[jt.Array, "*batch dim"]) -> jt.Float[jt.Array, "*batch dim"]:
        x = jnp.asarray(x, self.up.dtype)
        if self.gate is not None:
            in_spec = sharding.activation_spec(x.ndim, "activation_embed", reduced=(self.up.out_axis,), shape=x.shape)
            if in_spec.reduced:
                x = jax.reshard(x, in_spec)
        up_out = ad_checkpoint.checkpoint_name(self.up(x), "mlp_up")
        hidden = self.act(up_out) if self.gate is None else self.act(ad_checkpoint.checkpoint_name(self.gate(x), "mlp_gate")) * up_out
        return ad_checkpoint.checkpoint_name(self.down(hidden), "mlp_down")


def rope_tables(seq: jt.Int[jt.ArrayLike, "*batch seq"] | int | tuple[jt.Int[jt.ArrayLike, "*batch seq"], ...], head_dim: int, theta: float | tuple[float, ...] = 10_000.0) -> Rope:
    """Return float32 RoPE `(cos, sin)` tables of width `head_dim // 2`. Pass a length, a position array, or a tuple of position arrays for multi-axis RoPE."""
    positions = seq if isinstance(seq, tuple) else (seq,)
    if not positions or head_dim <= 0 or head_dim % (2 * len(positions)) or any(isinstance(pos, int) and pos < 0 for pos in positions):
        raise ValueError(f"head_dim ({head_dim}) must be positive and even, divisible by {2 * len(positions)}, with non-negative seq ({seq})")
    thetas = theta if isinstance(theta, tuple) else (theta,) * len(positions)
    if len(thetas) != len(positions) or any(not base > 0 for base in thetas):
        raise ValueError(f"theta tuple length ({len(thetas)}) must match seq tuple length ({len(positions)}) with positive values")
    axis_dim = head_dim // len(positions)
    exponents = -jnp.arange(0, axis_dim, 2, dtype=jnp.float32) / axis_dim
    parts = [(jnp.arange(pos, dtype=jnp.float32) if jnp.ndim(pos) == 0 else jnp.asarray(pos, jnp.float32))[..., None] * (base**exponents) for pos, base in zip(positions, thetas)]
    angles = jnp.concatenate(parts, axis=-1)
    return jnp.cos(angles), jnp.sin(angles)


def apply_rope(x: jt.Float[jt.Array, "batch d1 d2 head_dim"], rope: Rope, layout: Literal["bthk", "bhtk"] = "bthk") -> jt.Float[jt.Array, "batch d1 d2 head_dim"]:
    """Rotate `x` (or its leading `2 * rope[0].shape[-1]` dims for partial RoPE) in float32 using split-half RoPE and cast back."""
    assert layout in ("bthk", "bhtk") and x.ndim == 4, f"expected 4D input and bthk/bhtk layout, got {x.shape}, {layout!r}"
    assert rope[0].ndim >= 2 and rope[0].shape == rope[1].shape, f"rope tables must match with ndim >= 2, got {rope[0].shape}, {rope[1].shape}"
    seq = x.shape[1 if layout == "bthk" else 2]
    half = rope[0].shape[-1]
    if rope[0].shape[-2] != seq:
        raise ValueError(f"rope's tables have {rope[0].shape[-2]} positions for a seq of {seq}: give each of q and k its own tables")
    rot_dim = 2 * half
    if rot_dim > x.shape[-1]:
        raise ValueError(f"rope rotary dim ({rot_dim}) exceeds head_dim ({x.shape[-1]})")
    cos, sin = (jnp.expand_dims(table, -2 if layout == "bthk" else -3) for table in rope)
    first, second = x[..., :half].astype(jnp.float32), x[..., half:rot_dim].astype(jnp.float32)
    out = jnp.concatenate(((first * cos - second * sin).astype(x.dtype), (second * cos + first * sin).astype(x.dtype)), axis=-1)
    return out if rot_dim == x.shape[-1] else jnp.concatenate((out, x[..., rot_dim:]), axis=-1)


class Attention(module.Module):
    """Run multi-head or grouped-query self- or cross-attention with optional `qk_norm` and RoPE. Defaults: `kv_heads=heads`, `head_dim=dim // heads`, `scale=head_dim**-0.5`, `bias=False`, `dtype=param_dtype=float32`."""

    q: Linear
    k: Linear
    v: Linear
    out: Linear
    q_norm: Act | None
    k_norm: Act | None
    heads: int = jax.tree.static()
    kv_heads: int = jax.tree.static()
    head_dim: int = jax.tree.static()
    scale: float = jax.tree.static()
    impl: Kernel = jax.tree.static()

    def __init__(
        self,
        dim: int,
        key: Key,
        *,
        heads: int,
        kv_heads: int | None = None,
        head_dim: int | None = None,
        scale: float | None = None,
        qk_norm: bool | Norm = False,
        bias: bool = False,
        w_init: Init = nn.initializers.lecun_normal(),
        b_init: Init = nn.initializers.zeros,
        out_init: Init | None = None,
        impl: Kernel = attention.Xla(),
        dtype: Dtype = jnp.float32,
        param_dtype: Dtype = jnp.float32,
        preferred_element_type: Dtype | None = None,
        precision: lax.PrecisionLike = None,
    ) -> None:
        kv_heads = heads if kv_heads is None else kv_heads
        head_dim = dim // heads if head_dim is None and heads > 0 and dim % heads == 0 else head_dim
        if heads < 1 or kv_heads < 1 or heads % kv_heads or head_dim is None or head_dim < 1:
            raise ValueError(f"dim ({dim}) must be divisible by positive heads ({heads}), heads divisible by kv_heads ({kv_heads}), and head_dim ({head_dim}) positive")
        assert isinstance(qk_norm, bool) or callable(qk_norm), f"qk_norm must be bool or callable, got {qk_norm!r}"
        q_key, k_key, v_key, out_key = jax.random.split(key, 4)
        q_axis = None if heads == 1 else "heads"
        kv_axis = None if kv_heads == 1 or kv_heads % sharding.axis_size("activation_kv_heads") else "kv_heads"
        q_dim, kv_dim = heads * head_dim, kv_heads * head_dim
        lin = partial(Linear, bias=bias, w_init=w_init, b_init=b_init, dtype=dtype, param_dtype=param_dtype, preferred_element_type=preferred_element_type, precision=precision)
        self.q = lin(dim, q_dim, q_key, axes=("embed", q_axis))
        self.k = lin(dim, kv_dim, k_key, axes=("embed", kv_axis))
        self.v = lin(dim, kv_dim, v_key, axes=("embed", kv_axis))
        self.out = lin(q_dim, dim, out_key, axes=(q_axis, "embed")) if out_init is None else lin(q_dim, dim, out_key, w_init=out_init, axes=(q_axis, "embed"))
        norm: Norm | bool = RMSNorm if qk_norm is True else qk_norm
        q_dtype = preferred_element_type or dtype
        self.q_norm, self.k_norm = (norm(head_dim, dtype=q_dtype, param_dtype=param_dtype) for _ in range(2)) if callable(norm) else (None, None)
        self.heads, self.kv_heads, self.head_dim = heads, kv_heads, head_dim
        self.scale = head_dim**-0.5 if scale is None else scale
        self.impl = impl

    @jax.named_scope("Attention")
    def __call__(self, x: Q, k: KV | None = None, v: KV | None = None, *, mask: Mask | None = None, segment_ids: Segs | None = None, is_causal: bool, rope: Ropes | None = None) -> Q:
        """Run self-attention on `x`, or cross-attention of `x` over `k` and `v` (default `k`). Accept single values or `(q, kv)` pairs for `segment_ids` and `rope`. Checkpoint names: `qkv`, `context`, `out_proj`."""
        if k is None and v is not None:
            raise ValueError("pass k when passing v")
        assert x.ndim == 3 and (k is None or (k.ndim == 3 and k.shape[0] == x.shape[0])) and (v is None or (v.ndim == 3 and k is not None and k.shape[:2] == v.shape[:2])), f"bad inputs: {x.shape}"
        assert self.impl.layout in ("bthk", "bhtk"), f"unsupported attention layout: {self.impl.layout!r}"
        row_axes = ("activation_batch", "activation_length")
        if any(sharding.spec(("activation_length", "activation_head_dim"))):
            raise NotImplementedError("attention needs whole sequences and head dims on each device")
        if k is not None and segment_ids is not None and not isinstance(segment_ids, tuple) and x.shape[1] != k.shape[1]:
            raise ValueError("cross-attention with different sequence lengths needs a (q, kv) segment_ids tuple")
        head_major = self.impl.layout == "bhtk"
        q_axis = self.q.out_axis
        q_shards = sharding.axis_size(q_axis)
        kv_head_axis = q_axis if self.kv_heads > 1 and self.kv_heads % q_shards == 0 else None
        with sharding.rules(kv_heads=None, activation_kv_heads=None) if self.kv_heads % sharding.axis_size(self.k.out_axis) else sharding.rules():
            q_spec = sharding.activation_spec(3, "activation_embed", reduced=(q_axis,), shape=x.shape)
            kv_spec = sharding.activation_spec(3, "activation_embed", reduced=(self.k.out_axis,), shape=x.shape)
            in_spec = jax.P(*q_spec.partitions)
            q_in = jnp.asarray(x, self.q.dtype, out_sharding=in_spec)
            k_in = q_in if k is None else jnp.asarray(k, self.k.dtype, out_sharding=in_spec)
            if v is None and kv_spec.reduced:
                k_in = jax.reshard(k_in, kv_spec)
            q_in = k_in if k is None and q_spec.reduced == kv_spec.reduced else q_in
            v_in = k_in if v is None else jnp.asarray(v, self.v.dtype, out_sharding=in_spec)

            def project(lin: Linear, inp: jt.Float[jt.Array, "batch seq dim"], num_heads: int, head_axis: str | None) -> jt.Float[jt.Array, "batch d1 d2 head_dim"]:
                out_shape = (inp.shape[0], inp.shape[1], num_heads, self.head_dim)
                y = jnp.reshape(lin(inp), out_shape, out_sharding=sharding.spec((*row_axes, head_axis, "activation_head_dim"), shape=out_shape))
                return ad_checkpoint.checkpoint_name(jnp.swapaxes(y, 1, 2) if head_major else y, "qkv")

            q_heads = project(self.q, q_in, self.heads, q_axis)
            k_heads = project(self.k, k_in, self.kv_heads, kv_head_axis)
            v_heads = project(self.v, v_in, self.kv_heads, kv_head_axis)
        q_heads = q_heads if self.q_norm is None else self.q_norm(q_heads)
        k_heads = k_heads if self.k_norm is None else self.k_norm(k_heads)
        if rope is not None:
            q_rope, kv_rope = rope if isinstance(rope[0], tuple) else (rope, rope)
            assert isinstance(q_rope, tuple) and isinstance(kv_rope, tuple) and not any(isinstance(table, tuple) for table in (*q_rope, *kv_rope)), "invalid rope"
            q_heads, k_heads = apply_rope(q_heads, q_rope, self.impl.layout), apply_rope(k_heads, kv_rope, self.impl.layout)
        q_axes = ("activation_batch", q_axis, "activation_length", "activation_head_dim") if head_major else (*row_axes, q_axis, "activation_head_dim")
        if self.kv_heads > 1 and self.kv_heads % q_shards:
            if q_shards % self.kv_heads:
                raise ValueError(f"kv_heads ({self.kv_heads}) and head mesh shards ({q_shards}) must divide each other")
            k_heads, v_heads = (sharding.reshard(jnp.repeat(heads, q_shards // self.kv_heads, axis=1 if head_major else 2), q_axes) for heads in (k_heads, v_heads))
        segs = segment_ids if segment_ids is None or isinstance(segment_ids, tuple) else (segment_ids, segment_ids)
        mask = sharding.reshard(mask, ("activation_batch", q_axis, "activation_length", "activation_kv_length"))
        run = jax.shard_map(partial(self.impl, is_causal=is_causal, scale=self.scale), out_specs=sharding.spec(q_axes, shape=q_heads.shape), check_vma=isinstance(self.impl, attention.Xla))
        ctx = jnp.asarray(run(q_heads, k_heads, v_heads, mask, sharding.reshard(segs, row_axes)), self.out.dtype)
        if not isinstance(self.impl, attention.Splash):
            ctx = ad_checkpoint.checkpoint_name(ctx, "context")
        ctx = jnp.swapaxes(ctx, 1, 2) if head_major else ctx
        ctx_spec = sharding.activation_spec(3, q_axis, shape=(q_in.shape[0], q_in.shape[1], self.heads * self.head_dim))
        return ad_checkpoint.checkpoint_name(self.out(jnp.reshape(ctx, (q_in.shape[0], q_in.shape[1], -1), out_sharding=ctx_spec)), "out_proj")


class Stacked[L](module.Module):
    """Stack `n` layers from `make(key)` along a leading `'layers'` axis and run them with `lax.scan`. Set `remat` to checkpoint names or a `jax.checkpoint_policies` policy."""

    layers: L
    n: int = jax.tree.static()
    remat: tuple[str, ...] | Callable[..., Any] | None = jax.tree.static()
    unroll: int = jax.tree.static()

    def __init__(self, make: Callable[[Key], L], n: int, key: Key, *, remat: tuple[str, ...] | Callable[..., Any] | None = None, unroll: int | bool = 1) -> None:
        if n < 1 or (not isinstance(unroll, bool) and unroll < 1):
            raise ValueError(f"need n >= 1 and positive unroll, got n={n}, unroll={unroll}")
        self.__dict__ = self.from_layers(lax.map(make, jax.random.split(key, n)), n, remat=remat, unroll=unroll).__dict__

    @classmethod
    def from_layers(cls, layers: L, n: int, *, remat: tuple[str, ...] | Callable[..., Any] | None = None, unroll: int | bool = 1) -> Self:
        """Wrap pre-stacked `layers` of length `n` along a leading `'layers'` axis."""
        if n < 1 or (not isinstance(unroll, bool) and unroll < 1):
            raise ValueError(f"need n >= 1 and positive unroll, got n={n}, unroll={unroll}")
        shard_layers = bool(sharding.spec(("layers",), shape=(n,))[0])

        def tag(var: Any) -> Any:
            if not isinstance(var, module.Variable):
                return var
            assert var.value.ndim >= 1 and var.value.shape[0] == n and len(var.axes) <= var.value.ndim - 1, f"bad stacked leaf {var.value.shape} with axes {var.axes} for n={n}"
            axes = ("layers", *var.axes, *(None,) * (var.value.ndim - 1 - len(var.axes)))
            return var.replace(value=jax.reshard(var.value, sharding.spec(axes, shape=var.value.shape)) if shard_layers else var.value, axes=axes)

        if isinstance(unroll, bool):
            unroll = n if unroll else 1
        obj = object.__new__(cls)
        obj.__dict__ = {"layers": jax.tree.map(tag, layers, is_leaf=lambda node: isinstance(node, module.Variable)), "n": n, "remat": remat, "unroll": unroll}
        return obj

    @jax.named_scope("Stacked")
    def __call__(self, x: jt.Shaped[jt.Array, "..."], *args: Any, key: Key | None = None, **kwargs: Any) -> jt.Shaped[jt.Array, "..."]:
        def unshard(var: Any) -> Any:
            if not isinstance(var, module.Variable) or not var.axes:
                return var
            axes = (None, *var.axes[max(1, len(var.axes) - var.value.ndim + 1) :])
            return var.replace(value=jax.reshard(var.value, sharding.spec(axes, shape=var.value.shape)) if self.n > 1 else var.value, axes=axes)

        def step(hidden: jt.Shaped[jt.Array, "..."], xs: tuple[Any, Key | None]) -> tuple[jt.Shaped[jt.Array, "..."], None]:
            layer, subkey = xs
            return (layer(hidden, *args, **kwargs) if subkey is None else layer(hidden, *args, key=subkey, **kwargs)), None

        layers = jax.tree.map(unshard, self.layers, is_leaf=lambda node: isinstance(node, module.Variable)) if sharding.spec(("layers",))[0] else self.layers
        policy = jax.checkpoint_policies.save_only_these_names(*self.remat) if isinstance(self.remat, tuple) else self.remat
        run = step if policy is None else jax.checkpoint(step, policy=policy, prevent_cse=self.unroll != 1 or self.n == 1)
        return lax.scan(run, x, (layers, None if key is None else jax.random.split(key, self.n)), length=self.n, unroll=self.unroll)[0]


class Dropout(module.Module):
    """Apply inverted dropout when `training=True`. Call `model.train(False)` to disable."""

    rate: float = jax.tree.static()
    training: bool = jax.tree.static(default=True)
    axes: tuple[sharding.Axis, ...] | None = jax.tree.static(default=None)

    def __post_init__(self) -> None:
        if not 0.0 <= self.rate <= 1.0:
            raise ValueError(f"rate must be in [0, 1], got {self.rate}")

    @jax.named_scope("Dropout")
    def __call__(self, x: jt.Float[jt.Array, "*shape"], key: Key) -> jt.Float[jt.Array, "*shape"]:
        if not self.training or self.rate == 0.0:
            return x
        if self.rate == 1.0:
            return jnp.zeros_like(x)
        embed_axis = "activation_embed" if x.ndim <= 3 else None
        out_spec = sharding.activation_spec(x.ndim, embed_axis, shape=x.shape) if self.axes is None else sharding.spec(self.axes, shape=x.shape)
        return jnp.where(jax.random.bernoulli(key, 1.0 - self.rate, x.shape, out_sharding=out_spec), x * (1.0 / (1.0 - self.rate)), 0)
