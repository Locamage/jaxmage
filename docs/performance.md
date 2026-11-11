# Performance

This page tells you which settings and choices make training fast. The results come from an H100 NVL and a TPU v4-8
with JAX 0.12 (November 2026). "GPT base" is a model with 12 layers, dim 1024, vocab 32768, sequence 1024 and batch 8.
It uses bf16 compute and float32 parameters.

## Settings

Put these lines at the start of your program:

```python
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_enable_triton_gemm=false"  # GPU
jax.config.update("jax_threefry_gpu_kernel_lowering", True)  # GPU
os.environ["LIBTPU_INIT_ARGS"] = os.environ.get("LIBTPU_INIT_ARGS", "") + " --xla_enable_async_all_gather=true --xla_tpu_enable_async_all_to_all=true"  # TPU
jax.config.update("jax_compilation_cache_dir", os.path.expanduser("~/.cache/jax"))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
```

- **Triton GEMMs off (GPU).** The GPT base step decreases from 68.0 ms to 53.0 ms. The compile time decreases from
  8.9 s to 4.2 s.
- **Threefry kernel (GPU).** The init compile time decreases from 1.6 s to 0.5 s.
- **Async all-gathers and all-to-alls (TPU).** The step time decreases by 4% for models of GPT base size and larger.
  The flags use 0.4 GB to 1.9 GB more memory. For smaller models, the gain is less than 1%. Do not use the flags
  for these models.
- **Compilation cache with a 0 s minimum.** Most jaxmage compiles take less than the default minimum of 1 s, so
  set the minimum to 0. A second run then loads each program from the cache and does not compile it again. On a run
  with more than one host, only process 0 writes cache entries. Thus, put the cache directory on storage that all
  hosts share. A directory on a local disk is warm only on host 0. The cache key includes the program, the versions
  of jaxlib and the backend, the XLA and libtpu flags and the device topology. A change to one of these compiles the
  program again. To find the cause of a miss, set `jax_explain_cache_misses`.
- **Autotune level 0 (GPU, optional).** Add `--xla_gpu_autotune_level=0` to `XLA_FLAGS`. The compile time decreases
  from 4.0 s to 2.6 s. The step time stays the same for GPT base. Measure it for your model.

Do not use these settings:

- `jax_persistent_cache_enable_xla_caches="all"`. A stale shared kernel gave an incorrect loss and no error.
- `jax_default_prng_impl="rbg"`. This generator is not partitioned, so each device makes the full weights.

## Choices

- **Attention.** Use a kernel: `Attention(impl=jm.attention.Xla("cudnn"))` on GPU, and `jm.attention.Splash()` on
  TPU. The default `Xla()` keeps the full attention scores in memory. On GPT base, cuDNN decreases the step from
  73.3 ms to 52.8 ms and the memory from 14.8 GB to 5.1 GB. You can also give your own kernel: a frozen dataclass
  with a `layout` class attribute and a call `impl(q, k, v, mask, segment_ids, kv_segment_ids, *, is_causal, scale)`.
  `Attention` runs it on the shard of each device.
- **Scan.** Use `Stacked(..., unroll=True)` for the fastest step. A rolled scan compiles faster and uses less
  memory. With the `minimal` remat, a rolled scan is as fast as an unrolled scan. Do not unroll part of the scan:
  `unroll=2` to 8 is slower than both.

  | GPT base, remat | Rolled | Unrolled |
  | --- | --- | --- |
  | none | 60.4 ms, 9.9 GB | 52.3 ms, 5.1 GB |
  | `minimal` | 55.2 ms, 4.0 GB | 54.8 ms, 3.7 GB |
  | everything (`()`) | 59.3 ms, 1.7 GB | 60.8 ms, 1.3 GB |

  An unrolled scan compiles more slowly: approximately 0.1 s more for each layer on GPU, and 1.2 s more on TPU.
  For example, 48 layers on a TPU v6e compile in 6.6 s rolled and 64.7 s unrolled.
- **Remat.** `Stacked(remat=names)` keeps the named values for the backward pass and calculates the other values
  again. The `minimal` names are `("qkv", "out_proj", "mlp_up", "mlp_gate", "mlp_down")`: the matmul outputs.
  `remat=None` also keeps the gathered weights of each layer (`"weights"`). For large models, do not keep these
  weights. The backward pass then gathers them again.
- **Loss.** Give the head weight to the loss: `jm.cross_entropy(x, labels, weight)`. Do not make the logits
  yourself. The loss never keeps all of the logits in memory. For vocab 50304 and 16k rows, the time decreases from
  20.8 ms to 16.1 ms and the memory from 6.6 GB to 0.7 GB. Use the default `chunk`. Larger chunks give less than
  1% in a full step and use more memory. To divide the memory of the gathered head weight, split the vocab over a
  tensor-parallel axis: set `jm.rules(jm.TP_VOCAB)`. It lists that axis first, as `("vocab", ("tp", "fsdp"))`. The
  other order adds a permute of the weight.
- **Precision.** Set `dtype=jnp.bfloat16` and keep `param_dtype` as float32. The norms, softmaxes and losses
  calculate in float32.
- **Sharding.** Set `jm.rules(jm.FSDP)` next to `jax.set_mesh`. For tensor parallelism, set `jm.rules(jm.TP)`.
  Give each name one placement: two placements for one name raise an error. A vocab-sharded `Embed` sends ids and rows, not the
  table. On 256 TPU v6e chips with a vocab of 128k, it sends 34 MB of all-to-alls. Without it, the step gathers
  525 MB and all-reduces a 1.05 GB gradient.
- **Muon.** Give Muon the weight matrices, for example `wrt="blocks/.*/w"`. Muon makes one matrix for each
  layer of a `Stacked`. It makes the matrix `(out, in × kernel)` from a conv weight. Muon raises an error for a
  vector: give the vectors to AdamW. Train the embedding with AdamW, because its norm sets the scale of the
  logits. To hold each weight of each layer at its initial norm in place of weight decay, use `jm.Hyperball`.
- **Gated MLP.** The gate and up projections are two matmuls, so Muon orthogonalizes them as two matrices. One
  fused matmul was up to 5% slower on GPU and on TPU.
- **Host-bound steps (small models).** Add `--xla_gpu_enable_command_buffer=+WHILE
  --xla_gpu_command_buffer_unroll_loops=true` to `XLA_FLAGS`. A rolled scan then runs as one CUDA graph, and the
  host dispatch time decreases by half.

## Pitfalls

- **Recompiles.** A function in a static field must be a module-level function or a frozen dataclass. Examples
  are the `act` of `MLP`, the `lr_scale` of Muon, a function `wrt` and an attention `impl`. A lambda or a
  `functools.partial` is equal only to itself. When you make the state again (by a restore or `jax.eval_shape`),
  the step compiles again.
- **Threads.** `jax.set_mesh` applies to one thread. In other threads, run your code inside
  `with jax.set_mesh(mesh):`.
- **Checkpoints.** Calculate `every` from the step time. For example, a save every 10 minutes at 330 ms for each
  step is `every=1800`. Each process does this check alone, in 46 µs. Do not use a time interval: then each process
  waits for the coordinator at each step. This wait is approximately 1 ms, which is 74% of a host-bound step. For
  saves at preemption, initialize `jax.distributed`.
