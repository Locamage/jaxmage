"""Attention kernels for jaxmage.Attention: Xla, the default, and Splash, for TPU.

A kernel is a callable `impl(q, k, v, mask, segment_ids, kv_segment_ids, *, is_causal, scale)` of one device's
shards, with a class attribute layout: "bthk" or "bhtk". Attention runs it inside jax.shard_map, so it is local code,
as Pallas kernels are. It takes q of shape (batch, q_seq, heads, head_dim), and k and v of shape (batch, kv_seq,
kv_heads, head_dim), for layout "bthk"; or each with its heads before its sequence for "bhtk", the layout Attention
then projects straight into. It also takes an optional boolean mask
broadcastable to (batch, heads, q_seq, kv_seq); and the segment ids of the queries (batch, q_seq) and of the keys
(batch, kv_seq), both or neither, so that a query sees only its own segment's keys. It returns an array shaped
like q. A kernel with options is a frozen dataclass, so that equal options make equal kernels.
"""

import dataclasses
import math
from typing import Any, ClassVar, Literal, Protocol

import jax
from jax.experimental.pallas.ops.tpu import splash_attention
import jaxtyping as jt

type Mask = jt.Bool[jt.Array, "#batch #heads q_seq kv_seq"]


class Kernel(Protocol):
    """The type of a kernel: its call, and its layout as a class attribute."""

    layout: ClassVar[str]

    def __call__(
        self, q: jt.Array, k: jt.Array, v: jt.Array, mask: Mask | None = None, segment_ids: jt.Array | None = None, kv_segment_ids: jt.Array | None = None, *, is_causal: bool, scale: float
    ) -> jt.Array: ...


@dataclasses.dataclass(frozen=True)
class Xla:
    """jax.nn.dot_product_attention, as a kernel.

    Attributes:
        implementation: "xla", which builds the (q_seq, kv_seq) scores, or "cudnn", cuDNN's fused attention on
            GPU, which never builds them. Segment ids become a mask either way.
    """

    implementation: Literal["xla", "cudnn"] = "xla"
    layout: ClassVar[str] = "bthk"

    def __call__(
        self, q: jt.Array, k: jt.Array, v: jt.Array, mask: Mask | None = None, segment_ids: jt.Array | None = None, kv_segment_ids: jt.Array | None = None, *, is_causal: bool, scale: float
    ) -> jt.Array:
        if segment_ids is not None and kv_segment_ids is not None:
            same = (segment_ids[:, :, None] == kv_segment_ids[:, None, :])[:, None]
            mask = same if mask is None else same & mask
        return jax.nn.dot_product_attention(q, k, v, mask=mask, scale=scale, is_causal=is_causal, implementation=self.implementation)


@dataclasses.dataclass(frozen=True)
class Splash:
    """Splash attention for TPU, which never builds the scores. It takes is_causal and segment ids, not a mask.

    Attributes:
        blocks: The forward and backward tiles, or None for the largest power of two up to 1024 that divides each
            sequence length, with the fused backward's kv compute tile up to 512, and q, k and v laid out
            sequence-minor, which spares XLA's layout copies at head_dim 64. These tiles take a q length that is a
            multiple of 128, or a power of two up to 1024.
        interpret: True runs the kernel in Pallas's interpreter, on any backend. It is slow: use it to test off TPU.
    """

    blocks: splash_attention.BlockSizes | None = None
    interpret: bool = False
    layout: ClassVar[str] = "bhtk"

    def __call__(
        self, q: jt.Array, k: jt.Array, v: jt.Array, mask: Mask | None = None, segment_ids: jt.Array | None = None, kv_segment_ids: jt.Array | None = None, *, is_causal: bool, scale: float
    ) -> jt.Array:
        if mask is not None:
            raise NotImplementedError("splash attention takes is_causal and segment_ids, not mask")
        n, m = q.shape[2], k.shape[2]
        blocks = self.blocks or splash_attention.BlockSizes(
            block_q=math.gcd(n, 1024),
            block_kv=math.gcd(m, 1024),
            block_q_dkv=math.gcd(n, 1024),
            block_kv_dkv=math.gcd(m, 1024),
            block_kv_dkv_compute=math.gcd(m, 512),
            use_fused_bwd_kernel=True,
            q_layout=splash_attention.QKVLayout.SEQ_MINOR,
            k_layout=splash_attention.QKVLayout.SEQ_MINOR,
            v_layout=splash_attention.QKVLayout.SEQ_MINOR,
        )
        head = splash_attention.CausalMask((n, m)) if is_causal else splash_attention.FullMask((n, m))
        kernel: Any = splash_attention.make_splash_mha(splash_attention.MultiHeadMask([head] * q.shape[1]), block_sizes=blocks, head_shards=1, q_seq_shards=1, interpret=self.interpret)
        segments = None if segment_ids is None or kv_segment_ids is None else splash_attention.SegmentIds(segment_ids, kv_segment_ids)
        return jax.vmap(kernel)(q * scale, k, v, segment_ids=segments)
