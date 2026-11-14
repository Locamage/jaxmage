"""jaxmage: a small JAX library for training neural networks, from one device to a few hundred."""

from jaxmage import attention, optim, sharding
from jaxmage.checkpoint import Checkpoints, Json, PerProcess
from jaxmage.layers import MLP, Attention, BatchNorm, BatchStat, Block, Conv, Dropout, Embed, LayerNorm, Linear, RMSNorm, Stacked, apply_rope, gather_weights, rope_tables
from jaxmage.logger import Logger, Metrics, Print, Sink, Values, WandB
from jaxmage.losses import cross_entropy, sigmoid_cross_entropy
from jaxmage.module import Filter, Module, Param, Variable, count, merge, split
from jaxmage.optim import (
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
    clip_grad_norm,
    constant,
    grad_norm,
    linear,
    newton_schulz,
    schedule,
    spectral_scale,
    warmup_cosine,
    wsd,
)
from jaxmage.sharding import DP, FSDP, REPLICATED, TP, TP_VOCAB, Rules, global_array, logical, rules, spec, specs
