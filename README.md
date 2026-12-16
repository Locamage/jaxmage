# jaxmage

A small JAX library for training neural networks, from one GPU to hundreds of TPU or GPU devices.
Everything is a JAX pytree: modules, variables, optimizers, optimizer rules, and EMA. Sharding uses
`jax.set_mesh` and logical axis rules, with no wrapper types between you and JAX.

## Install

```sh
uv add "jaxmage[gpu] @ git+https://github.com/Locamage/jaxmage"   # or [tpu]; add [gcs] for gs:// checkpoints
```

Python 3.12+ and JAX 0.11+ (tested on 0.11.0 through 0.12.0.1).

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

`jm.global_array` splits each process's batch rows across the mesh. The same script runs on one device or many.

## Advantages

- **Small codebase.** 1,302 lines of code (excluding docstrings, comments, and blank lines), compared to 6,747 for
  Flax Linen, 18,287 for Flax NNX, 9,049 for Equinox, 10,316 for Haliax, and 70,941 for Levanter.
- **Everything is a pytree.** Modules, `Param`, `BatchStat`, `Optimizer`, optimizer rules, and `EMA` are plain
  dataclass pytrees. `jax.jit`, `jax.grad`, `jax.vmap`, `jax.lax.scan`, `jax.shard_map`, and `jax.tree` work on all
  of them directly, with no hidden state or custom transforms.
- **Mesh and logical rules.** Set `jax.set_mesh(...)` and `jm.rules(jm.FSDP)` (or `jm.DP`, `jm.TP`, `jm.TP_VOCAB`)
  once. Layers read the active rules when they initialize and run, and raise on missing rules or invalid layouts
  instead of falling back silently.
- **Explicit inputs.** RNG keys are always passed explicitly (including to `Dropout`). `Attention` requires `heads`,
  `kv_heads`, `head_dim`, and `is_causal`. Every optimizer rule requires `wrt`, so stacked `layers × out × in`
  weights never go to the wrong optimizer. Every learning rate and EMA decay is a `Schedule`, so changing the step
  or token position does not recompile.
- **Fused chunked losses.** `cross_entropy` and `sigmoid_cross_entropy` take the projection weight and never build
  the full logits. On one H100 (128k vocab, dim 4096, 16k tokens), the fused LLM loss takes 135 ms and 2.9 GB versus
  226 ms and 16.8 GB for materialized logits. On 256 TPU v6e chips with 2M tokens, it uses 0.16 GB per chip. Both
  losses support padded vocabularies (`classes`), excluded pairs (`exclude`), and retrieval accuracy
  (`return_correct`), with float32 softmax numerics from arXiv:2610.31642.
- **Distributed Muon, Hyperball, and EMA.** `Muon` moves whole matrices across devices via all-to-all, batches
  matching shapes into one Newton-Schulz pass, and treats each `"layers"` slice of `Stacked` as its own matrix.
  `Hyperball` keeps each weight at its initial L2 norm instead of weight decay. `EMA` averages `Param`s in float32
  and preserves shardings.
- **All-to-all embeddings.** Vocab-sharded `Embed` lookups move ids and rows through a `dim`-split layout instead of
  gathering the table. On 256 TPU v6e chips (128k vocab), that replaces a 525 MB table gather and 1.05 GB gradient
  all-reduce per step with 34 MB all-to-alls.
- **Attention kernels and scans.** `Attention` runs `jm.attention.Xla("cudnn")` on GPU, `jm.attention.Splash()` on
  TPU, or a custom kernel inside `jax.shard_map` so kernels need no sharding code. `Stacked` runs layers in one
  `jax.lax.scan` with named remat checkpoints and optional `jm.gather_weights` for FSDP reduce-scatter.
- **Float32 statistics and NaN checks.** Norms use two-pass float32 variance, RoPE rotates in float32, losses
  accumulate in float32, and out-of-range embedding ids or label indices return `NaN` instead of clamping.
- **Checkpointing and logging.** Async Orbax `Checkpoints` (local paths and `gs://`) load directly into an abstract
  tree under the target mesh, support partial fine-tuning loads, save on preemption, and store per-host loader state
  with `PerProcess`. `Logger` writes to `Print` and `WandB` without stalling device execution.

## What's in it

| Area | APIs |
|---|---|
| Core | `Module`, `Variable`, `Param`, `BatchStat`, `split`, `merge`, `count` |
| Sharding | `rules`, `logical`, `spec`, `specs`, `global_array`, `REPLICATED`, `DP`, `FSDP`, `TP`, `TP_VOCAB` |
| Layers | `Linear`, `Embed`, `Conv`, `LayerNorm`, `RMSNorm`, `BatchNorm`, `MLP`, `Dropout`, `Attention`, `Stacked`, `gather_weights`, `rope_tables`, `apply_rope` |
| Attention kernels | `jm.attention.Xla()` (or `Xla("cudnn")` on GPU), `Splash()` on TPU, or custom kernels |
| Losses | `cross_entropy`, `sigmoid_cross_entropy` (from logits or fused with the matmul) |
| Optimizers and schedules | `Optimizer`, `SGD`, `AdamW`, `Muon`, `Hyperball`, `Frozen`, `EMA`, `grad_norm`, `accumulate`, `constant`, `linear`, `warmup_cosine`, `wsd` |
| Training | `Checkpoints`, `PerProcess`, `Logger`, `Print`, `WandB` |

See [docs/performance.md](docs/performance.md) for GPU and TPU flags and tuning, and [examples/gpt.py](examples/gpt.py)
and [examples/mnist.py](examples/mnist.py) for complete training scripts.

## Limitations

- `Attention` requires whole sequences on each device (no context parallelism yet).
- `Embed`'s `dim` must divide evenly by the number of devices that split its table.
- `Muon` and `Hyperball` split layers only on leading axes named `"layers"` (automatic in `Stacked`).
- No `s3://` checkpoints (Orbax supports local paths and `gs://`).
- At 256-way global FSDP, XLA all-reduces weight gradients unless layers gather inside `shard_map` with
  `jm.gather_weights` and `Stacked(..., gather=False)`.

## Development

```sh
uv sync --group dev                 # or dev-gpu / dev-tpu
uv run pytest -q tests              # CPU, as 4 devices
JAX_PLATFORMS=cuda uv run pytest -q tests -k cudnn
uv run ruff format --check . && uv run ruff check . && uv run ty check && uv run pyrefly check
```

## License

MIT
