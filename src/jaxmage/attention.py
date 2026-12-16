"""Attention kernels for jaxmage.Attention: Xla, the default, and Splash, for TPU."""

import dataclasses
import math
from typing import Any, ClassVar, Literal, Protocol

import jax
from jax.experimental.pallas.ops.tpu import splash_attention as sa
import jaxtyping as jt

type Mask = jt.Bool[jt.Array, "#batch #heads q_seq kv_seq"]


class Kernel(Protocol):
    """A kernel: local code for one device's shards, which Attention runs inside jax.shard_map.

    For layout "bthk", q is (batch, q_seq, heads, head_dim), and k and v are (batch, kv_seq, kv_heads, head_dim). For
    "bhtk", each has its heads before its sequence, and Attention projects straight into that layout. The segment ids
    of the queries, (batch, q_seq), and of the keys, (batch, kv_seq), come both or neither: with them, a query sees
    only its own segment's keys. The call returns an array shaped like q. A kernel with options is a frozen dataclass,
    so that equal options make equal kernels.
    """

    layout: ClassVar[Literal["bthk", "bhtk"]]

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
    layout: ClassVar[Literal["bthk", "bhtk"]] = "bthk"

    def __call__(
        self, q: jt.Array, k: jt.Array, v: jt.Array, mask: Mask | None = None, segment_ids: jt.Array | None = None, kv_segment_ids: jt.Array | None = None, *, is_causal: bool, scale: float
    ) -> jt.Array:
        if (segment_ids is None) != (kv_segment_ids is None):
            raise ValueError("segment_ids and kv_segment_ids must be passed together")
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
            head_dim-minor if head_dim is a multiple of 128, and sequence-minor if not, which makes the fewest of
            XLA's layout copies on TPU. These tiles take a q length that is a multiple of 128, or a power of two up
            to 1024.
        interpret: True runs the kernel in Pallas's interpreter, on any backend. It is slow: use it to test off TPU.
    """

    blocks: sa.BlockSizes | None = None
    interpret: bool = False
    layout: ClassVar[Literal["bthk", "bhtk"]] = "bhtk"

    def __call__(
        self, q: jt.Array, k: jt.Array, v: jt.Array, mask: Mask | None = None, segment_ids: jt.Array | None = None, kv_segment_ids: jt.Array | None = None, *, is_causal: bool, scale: float
    ) -> jt.Array:
        if mask is not None:
            raise NotImplementedError("splash attention takes is_causal and segment_ids, not mask")
        if (segment_ids is None) != (kv_segment_ids is None):
            raise ValueError("segment_ids and kv_segment_ids must be passed together")
        n, m = q.shape[2], k.shape[2]
        bq, bkv = math.gcd(n, 1024), math.gcd(m, 1024)
        layout = sa.QKVLayout.HEAD_DIM_MINOR if q.shape[3] % 128 == 0 else sa.QKVLayout.SEQ_MINOR
        blocks = self.blocks or sa.BlockSizes(
            block_q=bq, block_kv=bkv, block_q_dkv=bq, block_kv_dkv=bkv, block_kv_dkv_compute=math.gcd(m, 512), use_fused_bwd_kernel=True, q_layout=layout, k_layout=layout, v_layout=layout
        )
        head = sa.CausalMask((n, m)) if is_causal else sa.FullMask((n, m))
        kernel: Any = sa.make_splash_mha(sa.MultiHeadMask([head] * q.shape[1]), block_sizes=blocks, head_shards=1, q_seq_shards=1, interpret=self.interpret)
        segments = None if segment_ids is None or kv_segment_ids is None else sa.SegmentIds(segment_ids, kv_segment_ids)
        return jax.vmap(kernel)(q * scale, k, v, segment_ids=segments)
