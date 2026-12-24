"""Provide attention kernels for jaxmage.Attention: Xla (default) and Splash (TPU)."""

import dataclasses
import math
from typing import Any, ClassVar, Literal, Protocol

import jax
from jax.experimental.pallas.ops.tpu import splash_attention as sa
import jaxtyping as jt

type Mask = jt.Bool[jt.Array, "#batch #heads q_seq kv_seq"]
type SegmentIds = tuple[jt.Int[jt.Array, "batch q_seq"], jt.Int[jt.Array, "batch kv_seq"]]
type WindowSize = tuple[int | None, int | None]
type KernelQ = jt.Float[jt.Array, "batch q1 q2 head_dim"]
type KernelKV = jt.Float[jt.Array, "batch kv1 kv2 head_dim"]
type SeqQ = jt.Float[jt.Array, "batch q_seq heads head_dim"]
type SeqKV = jt.Float[jt.Array, "batch kv_seq kv_heads head_dim"]
type HeadQ = jt.Float[jt.Array, "batch heads q_seq head_dim"]
type HeadKV = jt.Float[jt.Array, "batch kv_heads kv_seq head_dim"]


class Kernel(Protocol):
    """Run local attention on one device's shards inside `jax.shard_map`.

    For layout `"bthk"`, `q` has shape `(batch, q_seq, heads, head_dim)` and `k`, `v` have shape
    `(batch, kv_seq, kv_heads, head_dim)`. For `"bhtk"`, heads come before sequence. `segment_ids` is a `(q, kv)` pair
    where each query sees only keys in its own segment. Return an array with the shape of `q`.
    """

    layout: ClassVar[Literal["bthk", "bhtk"]]

    def __call__(self, q: KernelQ, k: KernelKV, v: KernelKV, mask: Mask | None = None, segment_ids: SegmentIds | None = None, *, is_causal: bool, scale: float) -> KernelQ: ...


@dataclasses.dataclass(frozen=True)
class Xla:
    """Wrap `jax.nn.dot_product_attention` as an attention kernel.

    Set `implementation` to `"xla"` to build `(q_seq, kv_seq)` scores, or `"cudnn"` for fused GPU attention. Set
    `window_size` to `(left, right)` (None means unbounded) for local sliding-window attention. The `"cudnn"`
    implementation supports causal local windows only.
    """

    implementation: Literal["xla", "cudnn"] = "xla"
    window_size: WindowSize | None = None
    layout: ClassVar[Literal["bthk", "bhtk"]] = "bthk"

    def __post_init__(self) -> None:
        assert self.implementation in ("xla", "cudnn"), f"unsupported implementation {self.implementation!r}"
        if self.window_size is not None and (len(self.window_size) != 2 or any(bound is not None and bound < 0 for bound in self.window_size)):
            raise ValueError(f"window_size must be a (left, right) pair with bounds >= 0, got {self.window_size}")

    def __call__(self, q: SeqQ, k: SeqKV, v: SeqKV, mask: Mask | None = None, segment_ids: SegmentIds | None = None, *, is_causal: bool, scale: float) -> SeqQ:
        assert q.ndim == 4 and k.ndim == 4 and v.ndim == 4 and k.shape == v.shape and q.shape[0] == k.shape[0] and q.shape[-1] == k.shape[-1] and q.shape[2] % k.shape[2] == 0
        assert mask is None or mask.dtype == bool
        if segment_ids is not None:
            assert segment_ids[0].shape == q.shape[:2] and segment_ids[1].shape == k.shape[:2]
            seg_mask = (segment_ids[0][:, :, None] == segment_ids[1][:, None, :])[:, None]
            mask = seg_mask if mask is None else seg_mask & mask
        left, right = self.window_size or (None, None)
        right = 0 if is_causal else right
        local: tuple[int, int] | None = None
        if left is not None or right not in (None, 0):
            local = (q.shape[1] if left is None else left, k.shape[1] if right is None else right)
        return jax.nn.dot_product_attention(q, k, v, mask=mask, scale=scale, is_causal=right == 0, local_window_size=local, implementation=self.implementation)


@dataclasses.dataclass(frozen=True)
class Splash:
    """Run fused TPU Splash attention with `is_causal`, `window_size`, and optional `segment_ids` (no `mask`).

    Set `blocks` to custom tile sizes or None for automatic power-of-two tiles up to 1024. Set `window_size` to
    `(left, right)` (None means unbounded) for static block-skipping local attention. Set `interpret=True` to test in
    the Pallas interpreter on any backend.
    """

    blocks: sa.BlockSizes | None = None
    window_size: WindowSize | None = None
    interpret: bool = False
    layout: ClassVar[Literal["bthk", "bhtk"]] = "bhtk"

    def __post_init__(self) -> None:
        if self.window_size is not None and (len(self.window_size) != 2 or any(bound is not None and bound < 0 for bound in self.window_size)):
            raise ValueError(f"window_size must be a (left, right) pair with bounds >= 0, got {self.window_size}")

    def __call__(self, q: HeadQ, k: HeadKV, v: HeadKV, mask: Mask | None = None, segment_ids: SegmentIds | None = None, *, is_causal: bool, scale: float) -> HeadQ:
        if mask is not None:
            raise NotImplementedError("splash attention takes is_causal, window_size, and segment_ids, not mask")
        assert q.ndim == 4 and k.ndim == 4 and v.ndim == 4 and k.shape == v.shape and q.shape[0] == k.shape[0] and q.shape[-1] == k.shape[-1] and q.shape[1] % k.shape[1] == 0
        if segment_ids is not None:
            assert segment_ids[0].shape == (q.shape[0], q.shape[2]) and segment_ids[1].shape == (k.shape[0], k.shape[2])
        _, heads, q_len, head_dim = q.shape
        kv_len = k.shape[2]
        blocks = self.blocks
        if blocks is None:
            block_q, block_kv = math.gcd(q_len, 1024), math.gcd(kv_len, 1024)
            layout = sa.QKVLayout.HEAD_DIM_MINOR if head_dim % 128 == 0 else sa.QKVLayout.SEQ_MINOR
            blocks = sa.BlockSizes(block_q, block_kv, None, block_q, block_kv, math.gcd(kv_len, 512), use_fused_bwd_kernel=True, q_layout=layout, k_layout=layout, v_layout=layout)
        left, right = self.window_size or (None, None)
        right = 0 if is_causal else right
        if left is None and right in (None, 0):
            head_mask: sa.Mask = sa.CausalMask((q_len, kv_len)) if right == 0 else sa.FullMask((q_len, kv_len))
        else:
            head_mask = sa.LocalMask((q_len, kv_len), (left, right), offset=0)
        kernel: Any = sa.make_splash_mha(sa.MultiHeadMask([head_mask] * heads), block_sizes=blocks, head_shards=1, q_seq_shards=1, interpret=self.interpret)
        return jax.vmap(kernel)(q * scale, k, v, segment_ids=None if segment_ids is None else sa.SegmentIds(*segment_ids))
