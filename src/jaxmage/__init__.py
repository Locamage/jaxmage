"""Expose the public jaxmage API for single-device and distributed JAX training."""

from jaxmage import attention, optim, sharding
from jaxmage.checkpoint import Checkpoints, Json, PerProcess
from jaxmage.layers import MLP, Attention, BatchNorm, BatchStat, Conv, Dropout, Embed, LayerNorm, Linear, RMSNorm, Stacked, apply_rope, rope_tables
from jaxmage.logger import Logger, Metrics, Print, Sink, Values, WandB
from jaxmage.losses import cross_entropy, fused_cross_entropy, fused_loss, fused_sigmoid_cross_entropy, sigmoid_cross_entropy
from jaxmage.module import Filter, Module, Param, Variable, count, merge, split
from jaxmage.optim import (
    EMA,
    SGD,
    AdamW,
    ConsistentRMS,
    Frozen,
    Hyperball,
    Muon,
    Optimizer,
    Rule,
    Schedule,
    accumulate,
    constant,
    grad_norm,
    linear,
    newton_schulz,
    schedule,
    spectral_scale,
    warmup_cosine,
    wsd,
)
from jaxmage.sharding import DP, FSDP, REPLICATED, TP, TP_VOCAB, Rules, global_array, rules, spec, specs
