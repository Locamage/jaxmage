# jaxmage

A small JAX library for training neural networks, from one GPU to a few hundred TPU or GPU devices.
Models are plain dataclass pytrees, sharding is plain `jax.set_mesh` and logical axis rules, and there are
no wrapper types between you and JAX. It's 1,032 lines of code (not counting docstrings, comments and blank lines),
against 6,650 for Flax Linen, 17,905 for Flax NNX, 8,601 for Equinox, 10,321 for Haliax and 64,074 for Levanter.

## Install

```sh
uv add "jaxmage[gpu] @ git+https://github.com/Locamage/jaxmage"   # or [tpu]; add [gcs] for gs:// checkpoints
```

Python 3.12+, JAX 0.11 or later (tested on 0.11.0 through 0.12.0.1).

## Quick start

```python
import jax
import numpy as np

import jaxmage as jm


class Net(jm.Module):
    hidden: jm.Linear
    out: jm.Linear

    def __init__(self, key: jax.Array) -> None:
        k1, k2 = jax.random.split(key)
        self.hidden = jm.Linear(784, 512, k1, axes=("embed", "mlp"))
        self.out = jm.Linear(512, 10, k2, axes=("embed", None))

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.out(jax.nn.relu(self.hidden(x)))


jax.set_mesh(jax.make_mesh((1, jax.device_count()), ("data", "fsdp")))
jm.rules(jm.FSDP)
opt = jm.Optimizer(Net(jax.random.key(0)), jm.AdamW(jm.constant(1e-3), wrt=jm.Param))


@jax.jit(donate_argnums=0)
def train_step(opt: jm.Optimizer, x: jax.Array, y: jax.Array) -> tuple[jm.Optimizer, jax.Array]:
    loss, grads = jax.value_and_grad(lambda m: jm.cross_entropy(m(x), y))(opt.model)
    return opt.update(grads), loss


rng = np.random.default_rng(0)
x = jm.global_array(rng.standard_normal((256, 784), np.float32))
y = jm.global_array(rng.integers(0, 10, 256, np.int32))
for _ in range(10):
    opt, loss = train_step(opt, x, y)
```

`jm.global_array` splits each process's rows of the batch over the mesh, so the same script runs on one
device or many.

## How it works

**Modules** are dataclasses and pytrees. Annotated fields are children; fields declared with
`jax.tree.static()` are configuration and part of the compiled program's identity. `module.replace(...)`
returns a copy with fields changed, and `model.train(False)` switches off dropout and fixes batch norm
statistics everywhere in a model, and `jm.count(model)` is its parameter count. One rule: `__init__` must
not take a parameter for every field, because JAX rebuilds modules by calling the class with every field by
keyword. Defining such a class raises. A subclass without an `__init__` keeps its parent's and can add only
fields with defaults.

**Variables** hold arrays. `jm.Param` is what optimizers train and `jm.BatchStat` is state they leave alone.
`jm.split(tree, *filters)` and `jm.merge` partition a tree by Variable type, by a regex on the path, or by
a function.

**Sharding** comes from names. Layers name their weights' axes (`Embed`'s `("vocab", "embed")`, `MLP`'s
`("embed", "mlp")` and `("mlp", "embed")`, `Attention`'s `("embed", "heads")` and `("heads", "embed")`,
`Stacked`'s leading `"layers"`) and their activations' axes (`"batch"`, `"length"`, `"act_embed"`, `"act_mlp"`,
`"act_heads"`, `"act_vocab"`). Rules map names to mesh axes with `(name, mesh axes)` pairs, like MaxText's and
Flax's logical axis rules. Set them with `jm.rules(...)` next to `jax.set_mesh`, as a call or as a context
manager: `jm.DP` by default, which splits only the batch, over `("data", "fsdp")`; `jm.FSDP` to split the weights
over `"fsdp"` too; `jm.TP` for tensor parallelism on a third `"tp"` axis; and `jm.TP_VOCAB` to split the vocab
over `("tp", "fsdp")` too. Layers read the rules when they make their weights and when they run. A jitted
function reads them when it traces, and keeps them. `jm.logical(names)` gives the `PartitionSpec` of an array with those names,
for the `out_sharding` of your own layers. Each axis, major first, takes the mesh axes of its name's rule that no
earlier axis took, and a `None` rule only declares its name. So `jm.FSDP` splits each weight's major axis: the
embedding table by vocab, and each `Linear` weight, stored `(dout, din)` as in PyTorch, by `dout`. A name with
no rule raises, as does a name with two placements: build other placements from `jm.REPLICATED`, which splits
nothing. A `Linear` whose `dout` is named `"hidden"` also needs a pair for `"act_hidden"`, its output.
`jm.specs(tree, rules)` gives a tree's specs under other rules, for `jax.reshard`. A mesh is always required
(`jax.set_mesh`). There are no fallbacks: an impossible layout raises JAX's error instead of quietly running slowly.

**Precision** is `dtype` (what a layer computes in) and `param_dtype` (what it stores), both float32 by
default. `dtype=jnp.bfloat16` gives bf16 compute with float32 weights. Norms and losses compute their
statistics in float32.

## What's in it

| | |
|---|---|
| Layers | `Linear`, `Embed`, `Conv`, `LayerNorm`, `RMSNorm`, `BatchNorm`, `MLP` (optionally gated), `Dropout`, `Attention`, `Block`, `Stacked`, rotary embeddings |
| Attention kernels | `jm.attention.Xla()` (or `Xla("cudnn")` on GPU), `Splash()` on TPU, or a kernel of your own |
| Losses | `cross_entropy` and `sigmoid_cross_entropy`, from logits or fused with the matmul that makes them |
| Optimizers | `SGD`, `AdamW`, `Muon`, and `Hyperball` around any of them; `Optimizer.clip` and `accumulate` for gradient clipping and accumulation |
| Schedules | `constant`, `linear`, `warmup_cosine`, `wsd`, each usable in a jitted step and on the host |
| Training | `Checkpoints` (Orbax, local or `gs://`), `Logger` with `Print` and `WandB` sinks, preemption handling |

## Training at scale

**Meshes.** Use a `("data", "fsdp")` mesh and `jm.rules(jm.FSDP)`. On TPU, FSDP over the whole slice works. On
GPU clusters, keep FSDP inside a node and data parallelism across nodes, e.g.
`jax.make_mesh((32, 8), ("data", "fsdp"))` for 32 nodes of 8 GPUs. A third `"tp"` axis with `jm.rules(jm.TP)`
gives tensor parallelism: an up projection's `(dout, din)` weight split `("tp", "fsdp")` and a down
projection's split `("fsdp", "tp")`.

**Attention kernels.** A kernel is a callable `impl(q, k, v, mask, segment_ids, kv_segment_ids, *, is_causal, scale)` of
one device's shards, with a class attribute `layout`: `"bthk"` for `(batch, seq, heads, head_dim)`, or `"bhtk"`
for heads before the sequence, which Splash takes. `Attention` projects into that layout and runs the kernel inside
`jax.shard_map`, so yours needs no sharding code:

```python
import dataclasses
from typing import ClassVar

import jax.numpy as jnp


@dataclasses.dataclass(frozen=True)
class Causal:
    layout: ClassVar[str] = "bthk"

    def __call__(self, q, k, v, mask=None, segment_ids=None, kv_segment_ids=None, *, is_causal, scale):
        scores = jnp.einsum("bqhd,bkhd->bhqk", q * scale, k)
        scores = jnp.where(jnp.tril(jnp.ones(scores.shape[-2:], bool)), scores, -jnp.inf)
        return jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(scores), v)


attn = jm.Attention(256, jax.random.key(1), heads=8, kv_heads=8, head_dim=32, impl=Causal())
h = attn(jm.global_array(rng.standard_normal((8, 64, 256), np.float32)))
```

Use `jm.attention.Xla("cudnn")` on GPU and `jm.attention.Splash()` on TPU; both avoid building the
(seq × seq) scores. `Splash(blocks=...)` takes a `splash_attention.BlockSizes` as is, and
`Splash(interpret=True)` runs in Pallas's interpreter, to test off TPU. Packed sequences pass `segment_ids`; in
cross-attention, `kv_segment_ids` gives the keys' segments too, and `kv_rope` the keys' rope tables, so queries
after a cache of keys take their own positions (`is_causal` aligns the first query with the first key, so give
those a mask). `heads`, `kv_heads` and `head_dim` are always given, as in a model's config (`kv_heads=heads` for
multi-head attention), and scores are scaled by `head_dim**-0.5`; a kernel takes another scale by scaling q.
`qk_norm=jm.RMSNorm` normalizes the heads of the queries and the keys, and `RMSNorm` and `LayerNorm` take
`use_scale=False` for a norm with no scale, as an optimizer that keeps norms fixed needs:
`qk_norm=partial(jm.RMSNorm, use_scale=False)`.

**Layers in a scan.** `jm.Stacked(make, n, key)` builds `n` layers with `jax.lax.map` over `n` keys,
so each Variable gets a leading axis named `"layers"`, and runs them in one `jax.lax.scan`. Each layer casts its own
weights to its compute dtype. `remat` names the values each layer's backward keeps (see
[docs/performance.md](docs/performance.md)), and `unroll=True` runs faster on GPU and TPU:

```python
from functools import partial

attn = partial(jm.Attention, heads=8, kv_heads=8, head_dim=32)
make = partial(jm.Block, 256, 1024, norm=jm.RMSNorm, attn=attn, ffn=jm.MLP)
blocks = jm.Stacked(make, 4, jax.random.key(4), remat=("qkv", "out_proj", "mlp_up", "mlp_down"))
h = blocks(h, jm.rope_tables(64, 32))
```

**Losses.** Given a weight, `cross_entropy(x, labels, weight)` never builds the full logits. Each device
works through its own rows `chunk` at a time and computes the gradients in the same pass. A mesh axis that
splits neither the rows nor the vocab also splits the rows, if its size divides each device's rows: then no two
devices compute the same logits. A bigger `chunk`
holds more float32 logits, `chunk` × vocab per device, and in a full step is less than 1% faster (see
[docs/performance.md](docs/performance.md)). The weight is gathered, except over an axis that splits only its vocab, such as a
tensor-parallel one. The gradients stay partial sums on each device and are summed once, after the last chunk. The default `chunk` is 2048 rows. The same call covers:

```python
w = jax.random.normal(jax.random.key(2), (1024, 256), out_sharding=jax.P("fsdp", None))
tokens = jm.global_array(rng.integers(0, 1024, (8, 64), np.int32))
lm = jm.cross_entropy(h, tokens, w)  # an LLM head: w is the unembedding

img = jm.global_array(rng.standard_normal((32, 256), np.float32))
txt = jm.global_array(rng.standard_normal((32, 256), np.float32))
pairs = jm.global_array(np.arange(32, dtype=np.int32))
clip = 0.5 * (jm.cross_entropy(img, pairs, txt) + jm.cross_entropy(txt, pairs, img))
siglip = jm.sigmoid_cross_entropy(img, pairs, txt)
```

On one H100 with a 128k vocab, dim 4096 and 16k tokens, the fused LLM loss takes 135 ms and 2.9 GB
against 226 ms and 16.8 GB for building the logits. With 2M tokens on 256 TPU v6e chips it needs 0.16 GB
per chip.

The weight can have more rows than there are classes. `cross_entropy(x, labels, weight, classes=n)` takes the
rows of `weight` from `n` on as padding. Keep the padding finite, for example zeros. These rows then add
nothing to the loss, and their gradient is exactly 0. Pad the weight so that each device holds a multiple of 128
of its rows. For 128256 classes, 129024 rows do this on 2, 4, 8 or 16 devices, and 131072 rows do it on each
power of two up to 1024. Then a compiler can sum the weight's gradient over the devices and keep each device's
rows in one operation, a reduce-scatter. Make the padded size a fixed number in the model. Do not calculate it
from the mesh, because then a checkpoint does not load on a mesh of a different size. `sigmoid_cross_entropy`
takes `classes` too.

The fused `sigmoid_cross_entropy` also takes three parts of a contrastive loss. They work in the same pass over
the chunks, also when the vocab is split:

```python
def same_sample(rows: tuple[jax.Array, jax.Array], cols: tuple[jax.Array, jax.Array]) -> jax.Array:
    (sample, label), (col_sample, col) = rows, cols
    return (sample[:, None] == col_sample[None, :]) & (label[:, None] != col[None, :])


ids = jm.global_array(np.arange(32, dtype=np.int32) // 2)  # rows 2k and 2k + 1 are the same sample
bias = jnp.zeros((), jnp.float32, out_sharding=jax.P())
exclude = (same_sample, (ids, pairs), (ids, pairs))  # pairs is also the index of each column
loss, correct = jm.sigmoid_cross_entropy(img, pairs, txt, bias=bias, exclude=exclude, return_correct=True)
```

- `bias` is a float32 scalar that the loss adds to each logit, and it gets its gradient. For a temperature, scale
  the features before the call.
- `exclude=(fn, row_values, col_values)` takes pairs out of the loss, such as false negatives or columns that are
  not valid. `fn` gets the row values of a chunk and all the column values, and returns True where a pair adds
  no term. An excluded pair gets a gradient of exactly 0. If its column is the label, the row has no positive.
- `return_correct=True` also returns, for each row, whether its largest logit that counts is its label. This is
  the retrieval accuracy. A tie goes to the first column, as in `jnp.argmax`.

The fused `cross_entropy` takes `exclude` and `return_correct` too. Keep each row's label out of `exclude`: a
softmax row without its label has no target.

**Muon and Hyperball.** Muon orthogonalizes each matrix's momentum update with Newton–Schulz
(`bias_correction=True` gives optax's debiased mean momentum, to rounding). Newton–Schulz runs in the rule's
`dtype`. The default is float32. `dtype=jnp.bfloat16` is faster and less accurate. jaxmage sends whole matrices
to the devices that split them, so the work is spread out rather than repeated. Matrices of the same sizes and
placement run as one batch, and each device runs at most `chunk` of them per matmul. The default `chunk` is 1,
which is fastest on TPU. On GPU, set `chunk=None`: one matmul then takes all of a device's matrices. A leading
axis named `"layers"`, as `Stacked` names it, gives one matrix per layer. A `Stacked` inside a `Stacked` names
two such axes, and gives one matrix per inner layer. A weight with more axes, such as a conv's `(*kernel, in,
out)`, is the matrix `(out, in × kernel)`. Muon raises on a vector: list a rule for it, such as AdamW, first.
Hyperball (Wen et al., 2026) wraps any rule and holds each Variable, or each layer of a stacked one, at its
initial norm in place of weight decay:

```python
model = Net(jax.random.key(3))
opt = jm.Optimizer(
    model,
    jm.Hyperball(jm.Muon(jm.constant(0.02), wrt="hidden/w")),
    jm.AdamW(jm.constant(1e-3), wrt=jm.Param),
)
```

A Variable goes to the first rule whose `wrt` picks it, so AdamW trains whatever Muon doesn't. A regex
`wrt` picks only Params, never BatchNorm's statistics or your own fixed `jm.Variable`s. Every Param needs a
rule, and a regex `wrt` must pick something, so a typo raises instead of freezing a weight: keep weights as
they are with `jm.Frozen(wrt=...)`, listed before any rule that would also pick them. The same order gives
a rule per group: `jm.AdamW(lr, wd=0.1, wrt="blocks/.*/w")` then `jm.AdamW(lr, wrt=jm.Param)` decays only
the blocks' weight matrices. Hyperball keeps a zero-initialized matrix at zero, so list a plain rule for one,
such as a zero-initialized output projection, before the Hyperball.

**Schedules.** Each rule reads its learning rate schedule at the step count. To decay on the examples or tokens
seen instead, give `update` a position: `opt.update(grads, position=tokens_seen)`. Write the parameters of the
schedule in the unit of the position. The position is a traced int or float32 scalar, so a new value does not
compile again. The step count is 0 at the first update, so count the position the same way: the tokens seen
before the batch. The bias correction of AdamW and Muon keeps the step count. To log the rate, give the
`Logger` the same position: `logger(step, metrics, position=tokens_seen)` reads its schedules there.

**Randomness.** Keys are explicit, as in Equinox: layers take a `key` to initialize, and `Dropout` takes
one per call while training (`model.train(False)` needs none). `Stacked` splits a call's key into one per
layer. Make each step's key from the step inside the train step:

```python
def dropout_step(opt: jm.Optimizer, x: jax.Array, y: jax.Array) -> tuple[jm.Optimizer, jax.Array]:
    key = jax.random.fold_in(jax.random.key(0), opt.step)
    loss, grads = jax.value_and_grad(lambda m: jm.cross_entropy(jm.Dropout(0.1)(m(x), key), y))(opt.model)
    return opt.update(grads), loss
```

That needs no random state in the checkpoint, gives the same keys after a resume, and gives the same
numbers on every process and mesh: threefry is partitionable, so a sharded dropout mask or initialization
equals the unsharded one.

**Inside `shard_map`.** Layers, losses and optimizers are plain functions of the arrays they get, so a
`jax.shard_map(..., check_vma=False)` over the whole step works as in Flax or Equinox: you write the
collectives. Gather the weights, `psum` each gradient over the axes its weight was not gathered on (the
gather's transpose already sums the rest) and divide by the device count, and call `update` after the
`shard_map`, in the same jit. `check_vma=False` lets `Attention`'s own `shard_map` nest inside yours. Enter
`jm.rules(jm.REPLICATED)` inside: there each device holds whole arrays.

```python
from jax.ad_checkpoint import checkpoint_name

AXES = ("data", "fsdp")


def gather(x: jax.Array, spec: jax.P) -> jax.Array:
    """x all-gathered over the mesh axes spec splits it on, tagged "weights" for remat."""
    for axis, names in enumerate(spec):
        for name in (names,) if isinstance(names, str) else names or ():
            x = jax.lax.all_gather(x, name, axis=axis, tiled=True)
    return checkpoint_name(x, "weights")


def reduce(g: jax.Array, spec: jax.P) -> jax.Array:
    """g summed over the axes its weight was not gathered on, as the mean over the devices."""
    return jax.lax.psum(g, tuple(a for a in AXES if a not in jax.tree.leaves(tuple(spec)))) / jax.lax.axis_size(AXES)


@jax.jit
def manual_step(opt: jm.Optimizer, x: jax.Array, y: jax.Array) -> tuple[jm.Optimizer, jax.Array]:
    specs = jax.tree.map(lambda a: jax.typeof(a).sharding.spec, opt.model)

    def local(model: Net, x: jax.Array, y: jax.Array) -> tuple[jax.Array, Net]:
        def loss(m: Net) -> jax.Array:
            return jm.cross_entropy(jax.tree.map(gather, m, specs)(x), y)

        with jm.rules(jm.REPLICATED):
            value, grads = jax.value_and_grad(loss)(model)
        return jax.lax.pmean(value, AXES), jax.tree.map(reduce, grads, specs)

    run = jax.shard_map(local, in_specs=(specs, jax.P(AXES), jax.P(AXES)), out_specs=(jax.P(), specs), check_vma=False)
    value, grads = run(opt.model, x, y)
    return opt.update(grads), value


opt, loss = manual_step(opt, x, y)
```

- In a `Stacked`, gather inside each layer instead, so only one layer's weights are whole at a time: wrap
  each layer in a module that keeps its weights' `jax.typeof(w).sharding.spec` from when it was made and
  gathers them when called, as `Gathered` in [tests/test_e2e.py](tests/test_e2e.py) does.
  `remat=(..., "weights")` makes the backward reuse the gathered weights. The gathers run in the weights'
  `param_dtype`, and each layer casts its weights after the gather. On TPU, XLA moves the cast before the gather,
  so the gathers and the gradient reductions run in the compute dtype.
- `BatchNorm(axis_name=AXES)` makes its statistics the whole batch's.
- Fold `jax.lax.axis_index(AXES)` into Dropout keys, so devices draw different masks.
- With masked labels, average the sums, not the means: `psum(mean * count) / psum(count)`.
- Muon, Hyperball and `Optimizer.clip` need whole matrices and global norms, hence `update` after the
  `shard_map`.
- A `shard_map` over some axes only (`axis_names={"data", "fsdp"}`) leaves the others, such as `"tp"`,
  explicit inside, as jaxmage's layers expect: leave them out of the specs you gather and pass as
  `in_specs`, and enter rules that place only the names on those axes.

**Checkpoints.**

```python
import os
import tempfile

from jax.experimental import multihost_utils

ckpt = jm.Checkpoints(os.path.join(tempfile.mkdtemp(), "run"), every=1000, keep_every=10_000)
position = ckpt.data()  # start the loader from here while the model loads


def init() -> jm.Optimizer[Net]:
    return jm.Optimizer(Net(jax.random.key(0)), jm.AdamW(jm.constant(1e-3), wrt=jm.Param))


opt = jax.jit(init)() if ckpt.latest is None else ckpt.load(jax.eval_shape(init))
for step in range(int(opt.step) + 1, 3):
    opt, loss = train_step(opt, x, y)
    ckpt.save(step, opt, data={"epoch": 0, "step": step}, metadata={"run": "demo"})
    if multihost_utils.reached_preemption_sync_point(step):
        break
ckpt.close()
```

`Checkpoints` is Orbax's `Checkpointer` with jaxmage's policies, and placement is yours: `load` reads the
latest checkpoint into an abstract tree, as `jax.eval_shape(init)` makes under your mesh, shaped, typed and
placed like a fresh state, so the compiled step is reused; `latest` is None before the first checkpoint.
Saves happen every `every` steps, plus at a preemption (pick `every` from your step time: there is no
time-based interval, see [docs/performance.md](docs/performance.md)), or now with `force=True`. With
`every=None`, only a preemption, `force` and `keep` save, so you pick each save yourself. The `max_to_keep`
latest stay, and those at multiples of `keep_every` stay for good. `save(..., keep=True)` saves now and keeps
that checkpoint for good too, as at the end of an epoch or at an evaluation: a job that opens the run again does
not delete it. A later save of the same step without `keep` replaces it, and its mark with it.
`ckpt.orbax.should_save(step)` says ahead of time whether a `save` without `force` or `keep` will save, so you
can validate first, and `ckpt.orbax.wait()` blocks until the saves are committed. `close()` commits the saves in
flight: call it when training ends. As with Orbax's own `Checkpointer`, a process that exits without it, after
an uncaught exception too, hangs on Orbax's commit threads and loses those saves.
To keep at most N checkpoints over a run of T steps (exactly N when N divides T), use `every=ceil(T / N)` and
`keep_every=every`, and save with `force=True` at the last step.

`save` saves at a preemption by itself, and JAX's `multihost_utils.reached_preemption_sync_point(step)`
says when to stop: it is True once `jax.distributed`'s preemption service has caught SIGTERM, at the same
step on every process. Call `jax.distributed.initialize()` yourself, as your cluster needs, before
`jax.set_mesh`; without it the sync point is never reached. A process that calls `close()` after an error
commits its in-flight save, then waits at `jax.distributed`'s shutdown barrier for the others, up to
`shutdown_timeout_seconds` (300 by default): lower it in `initialize` for crashed hosts to exit sooner.

To fine-tune, load a saved Optimizer's weights into the new model's shape with `partial=True`. Weights that the
checkpoint does not have, such as a new head, come back as `jax.ShapeDtypeStruct`s. Keep the new model's values
for them:

```python
saved = ckpt.load({"model": jax.eval_shape(lambda: model)}, partial=True)["model"]
model = jax.tree.map(lambda s, m: m if isinstance(s, jax.ShapeDtypeStruct) else s, saved, model)
```

Directories are absolute paths or `gs://` URLs. For `gs://`, install `jaxmage[gcs]` (gcsfs), unless
TensorFlow is installed: epath then goes through its `gfile`, or through gcsfs with `EPATH_USE_TF=false`.

## Things jaxmage does differently

- **Every optimizer rule takes a required `wrt`.** Picking Muon's parameters by shape (2-D ones only) gets
  stacked layers backwards: every stacked weight matrix (layers × in × out) would get Adam, and every
  stacked norm scale (layers × dim) would be orthogonalized across layers. In jaxmage you say what each
  rule trains (`jm.Muon(lr, wrt="blocks/.*/w")`), and Muon takes one matrix per layer of a `"layers"` axis.
- **Embedding lookups move ids and rows, not the table.** A vocab-sharded table is looked up through its
  `dim`-split layout. On 256 v6e chips with a 128k vocab, that replaced a 525 MB table gather and a 1.05 GB
  float32 gradient all-reduce per step with 34 MB all-to-alls.
- **Losses take labels sharded any way.** The losses reshard labels and masks as the logits are split.
  So CLIP's text-to-image direction needs no other rules: `cross_entropy(logits.T, labels)`.
- **Contrastive logits stay float32.** The fused losses make logits in float32 from bf16 inputs; rounded
  to bf16, at a logit scale of 100, they would be good to only about ±0.25.

## Limitations

- Attention needs whole sequences on each device: there's no context parallelism yet.
- `Embed`'s `dim` must be divisible by the number of devices that its table is split over.
- Muon and Hyperball take a leading axis as layers only when it is named `"layers"`. `Stacked` names it on every
  Variable. Name it yourself on a model you stack by hand (`jax.vmap(make)(keys)`). If you do not, Muon takes the
  stack as one conv weight, and Hyperball holds one norm for it.
- No `s3://`: Orbax (0.12.8) builds TensorStore's array storage only for local paths and `gs://`, and
  TensorFlow's `gfile` has no S3 either. Checkpoint to GCS or to a shared filesystem.
- Type checkers give a `Module` subclass without an `__init__` a dataclass `__init__` of every field, though
  it keeps its parent's.
- At 256-way FSDP, XLA reduces weight gradients with an all-reduce rather than a reduce-scatter. That's
  about twice the gradient traffic of a reduce-scatter; it's a compiler choice we haven't found a way
  around.

## Development

```sh
uv sync --group dev                 # or dev-gpu / dev-tpu
uv run pytest -q tests              # CPU, as 4 devices
JAX_PLATFORMS=cuda uv run pytest -q tests -k cudnn
uv run ruff format --check . && uv run ruff check . && uv run ty check && uv run pyrefly check
```

The tests are end-to-end training runs, each compared against a reference: sharded against one device,
fused losses against plain logits, accumulated against full batches. CI runs the CPU tests and the linters on
each push to master and on each pull request. The GPU tests need a GPU. The TPU tests compile for a v6e slice
ahead of time, so they need only `libtpu`. `examples/gpt.py` (Tiny Shakespeare) and `examples/mnist.py` are
complete training scripts.

## License

MIT
