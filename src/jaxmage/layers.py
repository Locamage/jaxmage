"""Neural network layers. Layers with parameters take `dtype` (compute) and `param_dtype` (storage)."""

from collections.abc import Callable, Sequence
from typing import Any, Literal, Self

import jax
from jax import ad_checkpoint
from jax.nn import initializers
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np

from jaxmage import attention, module, sharding

type Init = initializers.Initializer
type Dtype = jax.typing.DTypeLike
type Key = jt.Key[jt.Array, ""]
type Rope = tuple[jt.Float[jt.Array, "*batch seq head_dim"], jt.Float[jt.Array, "*batch seq head_dim"]]


class BatchStat(module.Variable):
    """Running statistic of BatchNorm. Optimizers do not train it."""


class Linear(module.Module):
    """Computes `x w^T + b` with `w` stored as `(dout, din)`. `axes` names `(din, dout)` for sharding (`out_axis = f'act_{axes[1]}'`)."""

    w: module.Param
    b: module.Param | None
    out_axis: str | None = jax.tree.static()
    dtype: Dtype = jax.tree.static()

    def __init__(
        self,
        din: int,
        dout: int,
        key: Key,
        *,
        bias: bool = True,
        w_init: Init = initializers.lecun_normal(),
        b_init: Init = initializers.zeros,
        axes: tuple[str | None, str | None] = (None, None),
        dtype: Dtype = jnp.float32,
        param_dtype: Dtype = jnp.float32,
    ) -> None:
        kw, kb = jax.random.split(key)
        out, inp = sharding.logical(axes[::-1])
        self.w = module.Param(w_init(kw, (din, dout), param_dtype, out_sharding=jax.P(inp, out)).T, axes=axes[::-1])
        self.b = module.Param(b_init(kb, (dout,), param_dtype)) if bias else None
        self.out_axis, self.dtype = None if axes[1] is None else f"act_{axes[1]}", dtype

    @jax.named_scope("Linear")
    def __call__(self, x: jt.Float[jt.Array, "*batch din"], out_sharding: jax.P | None = None) -> jt.Float[jt.Array, "*batch dout"]:
        x = jnp.asarray(x, self.dtype)
        out = sharding.logical((*sharding.row_names(x.ndim - 1), self.out_axis)) if out_sharding is None else out_sharding
        y = jnp.dot(x, self.w.value.astype(x.dtype).T, out_sharding=out)
        return y if self.b is None else y + self.b.value.astype(x.dtype)


class Embed(module.Module):
    """Embedding table `(num, dim)` named `('vocab', 'embed')`. Out-of-range ids return NaN. `attend` computes tied float32 logits."""

    w: module.Param
    dtype: Dtype = jax.tree.static()

    def __init__(self, num: int, dim: int, key: Key, *, w_init: Init = initializers.normal(0.02), dtype: Dtype = jnp.float32, param_dtype: Dtype = jnp.float32) -> None:
        axes = ("vocab", "embed")
        self.w = module.Param(w_init(key, (num, dim), param_dtype, out_sharding=sharding.logical(axes)), axes=axes)
        self.dtype = dtype

    @jax.named_scope("Embed")
    def __call__(self, ids: jt.Int[jt.Array, "*batch"]) -> jt.Float[jt.Array, "*batch dim"]:
        names = sharding.row_names(ids.ndim)
        table_first, batch_first = sharding.logical((*self.w.axes, *names)), sharding.logical((*names, *self.w.axes))
        dim, rows = sharding.mesh_axes(table_first[:2]), table_first[2:]
        table, ids = jax.reshard(self.w.value, jax.P(None, dim)), jax.reshard(ids, jax.P(*rows))
        y = table.at[ids].get(mode="fill", fill_value=jnp.nan, wrap_negative_indices=False, out_sharding=jax.P(*rows, dim)).astype(self.dtype)
        y = jax.reshard(y, jax.P(*batch_first[: ids.ndim], sharding.mesh_axes(batch_first[ids.ndim :])))
        return jax.reshard(y, sharding.logical((*names, "act_embed")))

    @jax.named_scope("Embed.attend")
    def attend(self, x: jt.Float[jt.Array, "*batch dim"]) -> jt.Float[jt.Array, "*batch num"]:
        """Returns float32 logits `x w^T`."""
        x = jnp.asarray(x, self.dtype)
        return jnp.dot(x, self.w.value.astype(x.dtype).T, preferred_element_type=jnp.float32, out_sharding=sharding.logical((*sharding.row_names(x.ndim - 1), "act_vocab")))


class Conv(module.Module):
    """Channels-last convolution with `w` shaped `(*kernel, cin // groups, cout)` named `(*None, 'conv_in', 'conv_out')`."""

    w: module.Param
    b: module.Param | None
    stride: int | tuple[int, ...] = jax.tree.static()
    padding: str | Sequence[tuple[int, int]] = jax.tree.static()
    groups: int = jax.tree.static()
    dtype: Dtype = jax.tree.static()

    def __init__(
        self,
        cin: int,
        cout: int,
        kernel: tuple[int, ...],
        key: Key,
        *,
        stride: int | tuple[int, ...] = 1,
        padding: str | Sequence[tuple[int, int]] = "SAME",
        groups: int = 1,
        bias: bool = True,
        w_init: Init = initializers.lecun_normal(),
        b_init: Init = initializers.zeros,
        dtype: Dtype = jnp.float32,
        param_dtype: Dtype = jnp.float32,
    ) -> None:
        if cin % groups or cout % groups:
            raise ValueError(f"cin ({cin}) and cout ({cout}) must be divisible by groups ({groups})")
        kw, kb = jax.random.split(key)
        axes = (None,) * len(kernel) + ("conv_in", "conv_out")
        self.w = module.Param(w_init(kw, (*kernel, cin // groups, cout), param_dtype, out_sharding=sharding.logical(axes)), axes=axes)
        self.b = module.Param(b_init(kb, (cout,), param_dtype)) if bias else None
        self.stride, self.padding, self.groups, self.dtype = stride, padding, groups, dtype

    @jax.named_scope("Conv")
    def __call__(self, x: jt.Float[jt.Array, "batch *spatial cin"]) -> jt.Float[jt.Array, "batch *out cout"]:
        x = jnp.asarray(x, self.dtype)
        spatial, w = "DHW"[5 - x.ndim :], jax.reshard(self.w.value.astype(x.dtype), jax.P())
        strides = (self.stride,) * len(spatial) if isinstance(self.stride, int) else self.stride
        y = jax.lax.conv_general_dilated(x, w, strides, self.padding, feature_group_count=self.groups, dimension_numbers=(f"N{spatial}C", f"{spatial}IO", f"N{spatial}C"))
        return y if self.b is None else y + self.b.value.astype(x.dtype)


class LayerNorm(module.Module):
    """Normalizes the last axis in float32 using two-pass variance: `(x - mean) / sqrt(var + eps) * scale + bias`."""

    scale: module.Param | None
    bias: module.Param | None
    eps: float = jax.tree.static()
    dtype: Dtype = jax.tree.static()

    def __init__(self, dim: int, *, eps: float = 1e-5, use_scale: bool = True, bias: bool = True, dtype: Dtype = jnp.float32, param_dtype: Dtype = jnp.float32) -> None:
        self.scale = module.Param(jnp.ones(dim, param_dtype)) if use_scale else None
        self.bias = module.Param(jnp.zeros(dim, param_dtype)) if bias else None
        self.eps, self.dtype = eps, dtype

    @jax.named_scope("LayerNorm")
    def __call__(self, x: jt.Float[jt.Array, "*batch dim"]) -> jt.Float[jt.Array, "*batch dim"]:
        xf = x.astype(jnp.float32)
        dx = xf - jnp.mean(xf, axis=-1, keepdims=True)
        y = dx * jax.lax.rsqrt(jnp.mean(jnp.square(dx), axis=-1, keepdims=True) + self.eps)
        y = y if self.scale is None else y * self.scale.value
        return (y if self.bias is None else y + self.bias.value).astype(self.dtype)


class RMSNorm(module.Module):
    """Normalizes the last axis in float32 by root mean square: `x / sqrt(mean(x^2) + eps) * scale`."""

    scale: module.Param | None
    eps: float = jax.tree.static()
    dtype: Dtype = jax.tree.static()

    def __init__(self, dim: int, *, eps: float = 1e-6, use_scale: bool = True, dtype: Dtype = jnp.float32, param_dtype: Dtype = jnp.float32) -> None:
        self.scale = module.Param(jnp.ones(dim, param_dtype)) if use_scale else None
        self.eps, self.dtype = eps, dtype

    @jax.named_scope("RMSNorm")
    def __call__(self, x: jt.Float[jt.Array, "*batch dim"]) -> jt.Float[jt.Array, "*batch dim"]:
        xf = x.astype(jnp.float32)
        rstd = jax.lax.rsqrt(jnp.mean(jnp.square(xf), axis=-1, keepdims=True) + self.eps)
        return (xf * (rstd if self.scale is None else rstd * self.scale.value)).astype(self.dtype)


class BatchNorm(module.Module):
    """Normalizes all axes except the last in float32 with two-pass running statistics. Returns `(y, updated_self)`."""

    scale: module.Param
    bias: module.Param
    mean: BatchStat
    var: BatchStat
    momentum: float = jax.tree.static()
    eps: float = jax.tree.static()
    axis_name: str | tuple[str, ...] = jax.tree.static()
    training: bool = jax.tree.static(default=True)
    dtype: Dtype = jax.tree.static()

    def __init__(
        self, dim: int, *, momentum: float = 0.9, eps: float = 1e-5, axis_name: str | tuple[str, ...] = (), training: bool = True, dtype: Dtype = jnp.float32, param_dtype: Dtype = jnp.float32
    ) -> None:
        self.scale, self.bias = module.Param(jnp.ones(dim, param_dtype)), module.Param(jnp.zeros(dim, param_dtype))
        self.mean, self.var = BatchStat(jnp.zeros(dim)), BatchStat(jnp.ones(dim))
        self.momentum, self.eps, self.axis_name, self.training, self.dtype = momentum, eps, axis_name, training, dtype

    @jax.named_scope("BatchNorm")
    def __call__(self, x: jt.Float[jt.Array, "*batch dim"]) -> tuple[jt.Float[jt.Array, "*batch dim"], Self]:
        xf = x.astype(jnp.float32)
        if self.training:
            axes, m = tuple(range(x.ndim - 1)), self.momentum
            mean = jax.reshard(jax.lax.pmean(jnp.mean(xf, axis=axes), self.axis_name), jax.P())
            var = jax.reshard(jax.lax.pmean(jnp.mean(jnp.square(xf - mean), axis=axes), self.axis_name), jax.P())
            state = self.replace(mean=BatchStat(m * self.mean.value + (1 - m) * mean), var=BatchStat(m * self.var.value + (1 - m) * var))
        else:
            mean, var, state = self.mean.value, self.var.value, self
        y = (xf - mean) * jax.lax.rsqrt(var + self.eps) * self.scale.value + self.bias.value
        return y.astype(self.dtype), state


class MLP(module.Module):
    """Computes `down(act(up(x)))`, or `down(act(gate(x)) * up(x))` when `gated=True`. Checkpoint names: `mlp_up`, `mlp_gate`, `mlp_down`."""

    up: Linear
    down: Linear
    gate: Linear | None
    act: Callable[[jt.Array], jt.Array] = jax.tree.static()

    def __init__(
        self,
        dim: int,
        hidden: int,
        key: Key,
        *,
        act: Callable[[jt.Array], jt.Array] = jax.nn.gelu,
        gated: bool = False,
        bias: bool = False,
        dtype: Dtype = jnp.float32,
        param_dtype: Dtype = jnp.float32,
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
    """Returns RoPE `(cos, sin)` tables with `sin`'s first half negated. `seq` may be a length or a position array."""
    if head_dim % 2:
        raise ValueError(f"head_dim must be even, got {head_dim}")
    pos = jnp.arange(seq, dtype=jnp.float32) if jnp.ndim(seq) == 0 else jnp.asarray(seq, jnp.float32)
    angles = pos[..., None] * (theta ** (-jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim))
    c, s = jnp.cos(angles), jnp.sin(angles)
    return jnp.concatenate((c, c), axis=-1), jnp.concatenate((-s, s), axis=-1)


def apply_rope(x: jt.Float[jt.Array, "batch seq heads head_dim"], rope: Rope, layout: Literal["bthk", "bhtk"] = "bthk") -> jt.Float[jt.Array, "batch seq heads head_dim"]:
    """Rotates `x` in float32 by `rope`'s tables, then casts back. TPU uses a 0/1 permutation matmul."""
    if layout not in ("bthk", "bhtk"):
        raise ValueError(f"layout must be 'bthk' or 'bhtk', got {layout!r}")
    seq = x.shape[1] if layout == "bthk" else x.shape[2]
    if rope[0].shape != rope[1].shape:
        raise ValueError(f"rope cos {rope[0].shape} and sin {rope[1].shape} shapes must match")
    if rope[0].shape[-2] != seq:
        raise ValueError(f"rope's tables have {rope[0].shape[-2]} positions for a seq of {seq}: give each of q and k its own tables")
    if rope[0].shape[-1] != x.shape[-1]:
        raise ValueError(f"rope head_dim {rope[0].shape[-1]} does not match x head_dim {x.shape[-1]}")
    half, xf = x.shape[-1] // 2, x.astype(jnp.float32)
    cos, sin = (t[..., :, None, :] if layout == "bthk" else t[..., None, :, :] for t in rope)

    def permute(v: jt.Array) -> jt.Array:
        perm = np.roll(np.eye(x.shape[-1], dtype=np.float32), half, axis=-1)
        return jax.lax.dot_general(v, perm, (((v.ndim - 1,), (0,)), ((), ())), precision=(jax.lax.Precision.HIGHEST, jax.lax.Precision.DEFAULT))

    rotated = jax.lax.platform_dependent(xf, tpu=permute, default=lambda v: jnp.roll(v, half, axis=-1))
    return (xf * cos + rotated * sin).astype(x.dtype)


class Attention(module.Module):
    """Multi-head / grouped-query attention with `q`, `k`, `v`, `out`, optional `qk_norm` (bool or norm factory), and RoPE.

    Checkpoint names: `qkv`, `context`, `out_proj`. Requires whole sequences per device (`length` unsharded).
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
        key: Key,
        *,
        heads: int,
        kv_heads: int,
        head_dim: int,
        qk_norm: bool | Callable[..., Callable[[jt.Array], jt.Array]] | None = None,
        bias: bool = False,
        impl: attention.Kernel = attention.Xla(),
        dtype: Dtype = jnp.float32,
        param_dtype: Dtype = jnp.float32,
    ) -> None:
        if heads % kv_heads:
            raise ValueError(f"heads ({heads}) must be divisible by kv_heads ({kv_heads})")
        if impl.layout not in ("bthk", "bhtk"):
            raise ValueError(f"impl.layout must be 'bthk' or 'bhtk', got {impl.layout!r}")
        kq, kk, kv, ko = jax.random.split(key, 4)
        self.q = Linear(dim, heads * head_dim, kq, bias=bias, axes=("embed", "heads"), dtype=dtype, param_dtype=param_dtype)
        self.k = Linear(dim, kv_heads * head_dim, kk, bias=bias, axes=("embed", "heads"), dtype=dtype, param_dtype=param_dtype)
        self.v = Linear(dim, kv_heads * head_dim, kv, bias=bias, axes=("embed", "heads"), dtype=dtype, param_dtype=param_dtype)
        self.out = Linear(heads * head_dim, dim, ko, bias=bias, axes=("heads", "embed"), dtype=dtype, param_dtype=param_dtype)
        norm = RMSNorm if qk_norm is True else (None if not qk_norm else qk_norm)
        self.q_norm = None if norm is None else norm(head_dim, dtype=dtype, param_dtype=param_dtype)
        self.k_norm = None if norm is None else norm(head_dim, dtype=dtype, param_dtype=param_dtype)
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
        is_causal: bool,
        rope: Rope | None = None,
        kv_rope: Rope | None = None,
    ) -> jt.Float[jt.Array, "batch q_seq dim"]:
        rows, head_major = sharding.logical(("batch", "length")), self.impl.layout == "bhtk"
        if rows[1]:
            raise NotImplementedError("attention needs whole sequences on each device")
        if k is None and v is not None:
            raise ValueError("pass k when passing v")
        if k is None and kv_segment_ids is None:
            kv_segment_ids = segment_ids
        if k is None and kv_rope is None:
            kv_rope = rope
        if (segment_ids is None) != (kv_segment_ids is None):
            raise ValueError("cross-attention takes segment_ids and kv_segment_ids together")
        if (rope is None) != (kv_rope is None):
            raise ValueError("cross-attention takes rope and kv_rope together")
        q_spec = sharding.logical(("batch", "act_heads", "length", None) if head_major else ("batch", "length", "act_heads", None))

        def project(lin: Linear, x: jt.Array) -> jt.Array:
            if not head_major:
                return ad_checkpoint.checkpoint_name(lin(x), "qkv").reshape(*x.shape[:-1], -1, self.head_dim)
            x = jnp.asarray(x, lin.dtype)
            w = jnp.reshape(lin.w.value.astype(x.dtype), (-1, self.head_dim, x.shape[-1]), out_sharding=jax.P(q_spec[1], None, None))
            y = jnp.einsum("btd,hkd->bhtk", x, w, out_sharding=q_spec)
            return ad_checkpoint.checkpoint_name(y if lin.b is None else y + lin.b.value.astype(y.dtype).reshape(-1, 1, self.head_dim), "qkv")

        k = q if k is None else k
        q, k, v = project(self.q, q), project(self.k, k), project(self.v, k if v is None else v)
        if self.q_norm is not None and self.k_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None and kv_rope is not None:
            q, k = apply_rope(q, rope, self.impl.layout), apply_rope(k, kv_rope, self.impl.layout)
        segment_ids, kv_segment_ids = jax.tree.map(lambda t: jax.reshard(t, rows), (segment_ids, kv_segment_ids))
        if mask is not None:
            bhqk = sharding.logical(("batch", "act_heads", None, None))
            mask = jax.reshard(mask, jax.P(*(a if n > 1 else None for a, n in zip(bhqk[4 - mask.ndim :], mask.shape))))

        @jax.shard_map(out_specs=q_spec, check_vma=False)
        def attend(q: jt.Array, k: jt.Array, v: jt.Array, mask: attention.Mask | None, segment_ids: jt.Array | None, kv_segment_ids: jt.Array | None) -> jt.Array:
            return self.impl(q, k, v, mask, segment_ids, kv_segment_ids, is_causal=is_causal, scale=self.head_dim**-0.5)

        context = attend(q, k, v, mask, segment_ids, kv_segment_ids)
        if not head_major:
            context = ad_checkpoint.checkpoint_name(context.reshape(*context.shape[:2], self.heads * self.head_dim), "context")
            return ad_checkpoint.checkpoint_name(self.out(context), "out_proj")
        context = ad_checkpoint.checkpoint_name(jnp.asarray(context, self.out.dtype), "context")
        reduced = set(sharding.mesh_axes(rows))
        w = jax.reshard(self.out.w.value.astype(context.dtype), jax.P(None, q_spec[1], reduced=reduced))
        w = jnp.reshape(w, (-1, self.heads, self.head_dim), out_sharding=jax.P(None, q_spec[1], None, reduced=reduced))
        y = jnp.einsum("bhtk,dhk->btd", context, w, out_sharding=sharding.logical(("batch", "length", "act_embed")))
        return ad_checkpoint.checkpoint_name(y if self.out.b is None else y + self.out.b.value.astype(y.dtype), "out_proj")


def gather_weights[T](tree: T) -> T:
    """All-gathers each Variable in `tree` inside a `shard_map` (naming moved tensors `'weights'`) so backward reduce-scatters."""

    def leaf(v: Any) -> Any:
        if not isinstance(v, module.Variable) or not v.axes:
            return v
        names, value = v.axes[len(v.axes) - v.value.ndim :], v.value
        for i, (held, want) in enumerate(zip(sharding.logical(names), sharding.logical(("batch", *names))[1:], strict=True)):
            held_axes, want_axes = sharding.mesh_axes((held,)), sharding.mesh_axes((want,))
            moved = tuple(a for a in held_axes if a not in want_axes)
            assert held_axes[len(held_axes) - len(moved) :] == moved, f"the gathered mesh axes {moved} must be the minor axes of {held_axes}"
            if moved:
                value = jax.lax.all_gather(value, moved, axis=i, tiled=True)
        return v if value is v.value else v.replace(value=ad_checkpoint.checkpoint_name(value, "weights"))

    return jax.tree.map(leaf, tree, is_leaf=lambda x: isinstance(x, module.Variable))


class Stacked[L: Callable[..., jt.Array]](module.Module):
    """Stacks `n` layers from `make(key)` along a leading `'layers'` axis and runs them in `lax.scan`.

    `remat` names saved intermediates per layer (`()` saves none; `None` disables remat). `gather=True` gathers FSDP
    weights per layer (named `'weights'`); `gather=False` lets layers call `gather_weights` inside a `shard_map`.
    """

    layers: L
    n: int = jax.tree.static()
    remat: tuple[str, ...] | None = jax.tree.static()
    unroll: int = jax.tree.static()
    gather: bool = jax.tree.static()

    def __init__(self, make: Callable[[Key], L], n: int, key: Key, *, remat: tuple[str, ...] | None = None, unroll: int | bool = 1, gather: bool = True) -> None:
        if n < 1:
            raise ValueError(f"n must be at least 1, got {n}")
        unroll_n = (n if unroll else 1) if isinstance(unroll, bool) else unroll
        if unroll_n < 1:
            raise ValueError(f"unroll must be at least 1, got {unroll}")

        def stacked(x: Any) -> Any:
            return x.replace(axes=("layers", *(x.axes or (None,) * (x.value.ndim - 1)))) if isinstance(x, module.Variable) else x

        self.layers = jax.tree.map(stacked, jax.lax.map(make, jax.random.split(key, n)), is_leaf=lambda x: isinstance(x, module.Variable))
        self.n, self.remat, self.unroll, self.gather = n, remat, unroll_n, gather

    @jax.named_scope("Stacked")
    def __call__(self, x: jt.Array, *args: Any, key: Key | None = None, **kwargs: Any) -> jt.Array:
        def move(v: Any) -> Any:
            if not isinstance(v, module.Variable) or not v.axes:
                return v
            want = jax.P(*sharding.logical(("batch", *v.axes[len(v.axes) - v.value.ndim :]))[1:])
            if jax.typeof(v.value).sharding.spec == want:
                return v
            return v.replace(value=ad_checkpoint.checkpoint_name(jax.reshard(v.value, want), "weights"))

        def step(h: jt.Array, xs: tuple[L, Key | None]) -> tuple[jt.Array, None]:
            layer, k = xs
            if self.gather:
                layer = jax.tree.map(move, layer, is_leaf=lambda x: isinstance(x, module.Variable))
            return (layer(h, *args, **kwargs) if k is None else layer(h, *args, key=k, **kwargs)), None

        run = step if self.remat is None else jax.checkpoint(step, policy=jax.checkpoint_policies.save_only_these_names(*self.remat), prevent_cse=self.unroll != 1)
        return jax.lax.scan(run, x, (self.layers, None if key is None else jax.random.split(key, self.n)), length=self.n, unroll=self.unroll)[0]


class Dropout(module.Module):
    """Inverted dropout, active when `training=True`. Switch off with `model.train(False)`."""

    rate: float = jax.tree.static()
    training: bool = jax.tree.static(default=True)

    @jax.named_scope("Dropout")
    def __call__(self, x: jt.Float[jt.Array, "*shape"], key: Key) -> jt.Float[jt.Array, "*shape"]:
        if not 0.0 <= self.rate <= 1.0:
            raise ValueError(f"rate must be in [0, 1], got {self.rate}")
        if not self.training or self.rate == 0.0:
            return x
        if self.rate == 1.0:
            return jnp.zeros_like(x)
        keep = 1.0 - self.rate
        return jnp.where(jax.random.bernoulli(key, keep, x.shape, out_sharding=jax.typeof(x).sharding), x * (1.0 / keep), 0)
