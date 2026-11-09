# Performance

jaxmage sets nothing globally. Measured on 2026-11-08 with JAX 0.12.0.1 on an H100 NVL
(the start-up and host-dispatch numbers on 2026-11-05) and, compiled ahead of time, a TPU v6e 2x2. "GPT base" has
12 layers, dim 1024, vocab 32768, sequence 1024 and batch 8, in bfloat16 with float32 parameters, Muon and AdamW,
cuDNN attention and an unrolled scan. Its step is 50.9 ms (51% of the H100's measured matmul peak, counting
Muon); separate runs of the same step, as in the sections below, differ by up to about 5%.

## Settings

```python
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_enable_triton_gemm=false"
jax.config.update("jax_compilation_cache_dir", os.path.expanduser("~/.cache/jax"))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
jax.config.update("jax_threefry_gpu_kernel_lowering", True)  # GPU
os.environ["LIBTPU_INIT_ARGS"] = os.environ.get("LIBTPU_INIT_ARGS", "") + " --xla_enable_async_all_gather=true --xla_tpu_enable_async_all_to_all=true"  # TPU, from GPT base's size up
```

- The cache keeps only compiles over 1 s by default; most jaxmage programs compile faster, so set the
  minimum to 0 (GPT base, warm start: init compile 0.53 → 0.11 s, first step 4.2 → 3.6 s after start).
- Keep `jax_persistent_cache_enable_xla_caches` at its default. `"all"` also shares a compiled-kernel
  file across programs, and a kernel left there by an earlier version of the code gave a wrong training
  loss (0.0001 for 2.85) without an error.
- Triton GEMMs off: step 68.0 → 53.0 ms, train step compile 8.9 → 4.2 s.
- Threefry kernel: init compile 1.6 → 0.5 s.
- `--xla_gpu_autotune_level=0`: train step compile 4.0 → 2.6 s at the same step time here; check it on
  your shapes.
- All three: the first step comes 13.4 → 6.1 s after start with an empty compilation cache, and 3.6 s with
  a full one.
- Async all-gathers and all-to-alls on TPU (libtpu 0.0.50.1, a TPU v4-8, 2026-11-08) pay from about GPT base's
  size up, so the TPU line above suits models that size and larger: GPT base 101.1 → 97.1 ms (−4.0%) for
  0.42 GB more temporaries, and a 1.3B (vocab 128k) 517.0 → 496.0 ms (−4.1%) for 1.86 GB more. GPT-2 small
  (12 layers, dim 768, batch 16 per chip) gains only 132.5 → 131.3 ms (−0.9%) for 1.54 GB more. The
  all-to-alls are Muon's reshards to the layer axis. FSDP's gradient reduce-scatters stay synchronous (33 ms of
  the 1.3B's step on v4): libtpu makes each one all-reduce-scatter fusion, on v4 and v6e alike, and no flag
  makes them asynchronous.
- Not `jax_default_prng_impl="rbg"`: it is not partitioned. A (16384, 16384) float32 normal split 4 ways
  takes 1.07 GB of temporaries per device against none with threefry, so each device makes whole weights,
  more than a large model fits. Threefry's init compiles about as fast on TPU: GPT base 3.5–3.6 s on a v4-8,
  against rbg's 2.6–2.9 s, as `Stacked` builds its layers in a `jax.lax.map` (8.6–10.3 s in a `jax.vmap`).
  The compilation cache spares the init compile from the second start on.

## Choices

- **Attention:** `jm.attention.Xla()`, the default, makes the (seq, seq) scores in float32 and
  bfloat16, and backward keeps them. The kernels never make them: `Attention(impl=jm.attention.Xla("cudnn"))`
  on GPU (GPT base: step 73.3 → 52.8 ms, temporaries 14.8 → 5.1 GB), and `jm.attention.Splash()` on TPU (5.5 →
  3.3 GB per chip, not re-measured). For a `Block`, pass `attn=partial(Attention, impl=...)`. Any function
  `impl(q, k, v, mask, segment_ids, kv_segment_ids, *, is_causal, scale)` is a kernel: `Attention` runs it on each
  device's shard, so your own (a Pallas kernel, say) needs no sharding code. The fused qkv weight is
  `[q | k | v]`: interleaving q, k and v per head cost 2-3% with XLA (ViT, dim 768: 154.7 → 151.0 ms; not
  re-measured).
- **Remat:** `Attention` and `MLP` name their matmul outputs `"qkv"`, `"context"`, `"out_proj"`,
  `"mlp_up"`, `"mlp_gate"` and `"mlp_down"`, and `Stacked` names each layer's gathered weights
  `"weights"`. Saving only the matmul outputs recomputes the norms and activations in backward. `jm.Stacked` takes the names as `remat`:

  ```python
  blocks = jm.Stacked(make_block, depth, key, remat=("qkv", "out_proj", "mlp_up", "mlp_gate", "mlp_down"))
  x = blocks(x, rope)
  ```

  Rolled, its checkpoint runs with `prevent_cse=False`, which JAX says is safe in a loop and which lets XLA
  fuse across the recomputation: on one H100, the GPT base step with Muon and all five names kept went 90.8 →
  89.7 ms and 4.31 → 4.14 GB of temporaries. Unrolled, without the loop to keep the recomputation apart, XLA
  would merge it into the forward pass (temporaries 4.03 → 5.1 GB), so there it keeps the default.

- **Scan:** unrolled (`Stacked(..., unroll=True)`) is faster on GPU and TPU, rolled compiles faster and keeps
  less. GPT base's step, and its temporaries:

  | Remat | Rolled | Unrolled |
  | --- | --- | --- |
  | none | 60.4 ms, 9.9 GB | 52.3 ms, 5.1 GB |
  | `minimal` | 55.2 ms, 4.0 GB | 54.8 ms, 3.7 GB |
  | everything (`()`) | 59.3 ms, 1.7 GB | 60.8 ms, 1.3 GB |

  A rolled scan saves what backward needs into stacked buffers, so:
  - Without remat it saves the intermediates of every elementwise op (the activations' and the norms'
    float32 values), about 0.4 GB per layer here. Unrolled, XLA recomputes them inside backward instead.
    Remat with `minimal` takes the rolled scan to the unrolled one's speed with the same policy.
  - A saved cuBLAS or cuDNN output is copied into its buffer and back out, about 1.1 ms per GB, since
    XLA cannot write it in place while the forward pass also reads it (not re-measured). No XLA flag removes
    this (`xla_gpu_enable_dynamic_slice_fusion`, `xla_gpu_enable_while_loop_unrolling`, command buffers).
  - Each iteration launches its kernels from the host again, about 28 µs here (XLA knows the trip
    count, so nothing waits on the loop condition). CUDA graphs that cover the loop,
    `--xla_gpu_enable_command_buffer=+WHILE --xla_gpu_command_buffer_unroll_loops=true` in `XLA_FLAGS`,
    halve the host's share (GPT base: 44 → 23 ms of dispatch per step) at the same compile time and
    memory. That speeds up steps bounded by the host (tiny GPT and CLIP: 2%), not ones bounded by the GPU.
    These host numbers come from host traces, as the H100 here blocks device profiling, and were not
    re-measured.

  Unrolling only part of the scan (`unroll=2` to 8) was slower than rolled and kept more: GPT base 62.0 →
  64.5–64.9 ms, the 1.3B 365 → 373–393 ms and up to 51 GB of temporaries, against 53.6 and 342 ms unrolled.
  The TPU v4-8 ranks them the same: GPT base 117.8 ms rolled, 100.8 unrolled and 139.9–143.5 at `unroll=2`
  to 6; the 1.3B 569.1 ms rolled and 516.9 unrolled, and out of memory at 3, 6 and 8. So use `unroll=1` or
  `True`. Unrolling compiles about 0.06–0.18 s more per layer on GPU and about 1.2 s more on TPU: with
  `minimal` remat, 48 layers compile in 6.6 s rolled and 64.7 s unrolled on a v6e.
- **Sharding:** pass `rules` (default `jm.REPLICATED`), which place each weight by its axes' names. `MLP`
  and `Attention` shard their output like their input; under `(*jm.FSDP, ("mlp", "tp"), ("heads", "tp"))` their
  first projection is split `("fsdp", "tp")` and their second `("tp", "fsdp")`. `Linear` takes `out_sharding`
  when jax cannot infer it. `Embed` looks up through its table split over `dim` (which must divide the shard count, or it
  raises), so a vocab-sharded table moves only ids and rows: on 256 v6e chips (vocab 128256, dim 2048) that replaced a 525 MB table all-gather and a 1.05 GB
  float32 gradient all-reduce per step with 34 MB all-to-alls.
- **Precision:** layers take `dtype` (compute) and `param_dtype`, both float32 by default. `dtype=jnp.bfloat16` gives bf16 compute with float32 params. Cast stacked
  layers once before the scan, as `Stacked` does with `jm.cast`, rather than in each layer: with a rolled
  scan, compile 2.8 → 2.5 s and step about 378 → 366 ms (1.3B GPT); unrolled, the two are the same. With
  FSDP gathered inside each layer of a hand-written shard_map, that cast makes the gathers, and their
  gradients' reduce-scatters, bf16: half the traffic, but a bf16 sum over the FSDP devices. In an emulated
  bf16 ring, its largest error, relative to the largest gradient, was 0.28% at 2 devices, 2.7% at 128 and
  7.8% at 512. With `Stacked(cast=None)` the layer gathers float32 and casts after.
- **Loss:** `cross_entropy(x, labels, weight)` and `sigmoid_cross_entropy(x, labels, weight)` make the
  logits `chunk` rows per device at a time together with their gradients, so they
  neither materialize them nor recompute them in backward. Each device keeps its rows. Over the mesh
  axes that split both (FSDP, data parallel) `weight` is gathered, or past `ring_above` elements (2^27)
  its shards go round a ring, one held at a time (a softmax then takes one more matmul, for the
  logsumexp); over the axes that split only `weight` (vocab parallel) the logsumexp combines. Labels and
  masks are resharded like the logits, so the dense losses also take `logits.T`. The same call is the LLM loss (`weight` the unembedding) and CLIP's (`weight` the other
  tower's embeddings, `labels` the index of each pair; one call per direction); SigLIP's is
  `sigmoid_cross_entropy`, its bias a last feature: `[s x, 1]` against `[t, b]`. Value and gradients on an
  H100, against materialized logits:

  | Vocab, dim, rows | chunk 1024 | 2048 (default) | 4096 | 8192 | materialized |
  | --- | --- | --- | --- | --- | --- |
  | 50304, 768, 16k | 16.1 ms, 0.4 GB | 16.1 ms, 0.7 GB | 14.7 ms, 1.4 GB | 14.5 ms, 2.6 GB | 20.8 ms, 6.6 GB |
  | 128256, 2048, 8k | 41.5 ms, 1.4 GB | 38.1 ms, 2.2 GB | 37.6 ms, 3.7 GB | 37.1 ms, 6.3 GB | 61.7 ms, 8.4 GB |

  In a whole train step the chunk matters less: from 2048 to 8192, GPT base went 53.4 → 53.0 ms and the 1.3B
  340.5 → 339.8 ms, for 1.0 and 3.6 GB more temporaries, so the default, `chunk=None`, takes 2048 rows. On the
  ring path (the weight split over the batch axes, past `ring_above`) it takes all of a device's rows while their
  logits against one shard fit 1 GiB: one step per ring turn lets the ring's transfers run beside the matmuls
  (a 1.3B, vocab 128k, on a TPU v4-8: 592 → 537 ms, +0.35 GB).
- **Muon:** every rule's `wrt` is required; give Muon matrices (last two axes; leading axes are stacked
  layers, so a stack of vectors would be one matrix). Each Newton–Schulz iteration is X ← (aI + bA + cA²) X,
  with A = X Xᵀ: the scalars go into the small matrix, so the large X takes one matmul and no elementwise pass
  (the 1.3B's weights: 132 → 123 ms, 402 TFLOP/s against 470–540 for the bare bf16 matmuls), and the five
  iterations are unrolled (123 → 115 ms; they compile in about as long as a loop over them). `newton_schulz` casts to bf16, then sends whole matrices to the devices that split them
  (all-to-all), padding the stack of layers with zero matrices to divide among them, so it never
  replicates the work; a vector is a matrix of one row. Wrap a rule in `jm.Hyperball` to hold each matrix
  (or vector) at its norm at init in place of weight decay (Wen et al., 2026); leave the embedding to
  another rule, as its norm sets the logits' scale.
- **Gated MLP:** `MLP(..., gated=True)` keeps gate and up as two Linears and two matmuls, so Muon
  orthogonalizes them as two matrices. One matmul was slower: over a `(dim, 2 * hidden)` weight, GPT's
  forward-backward on a TPU v4-8 went 87.8 → 91.9 ms at base and 424.7 → 432.4 ms at 1.3B; over the two
  weights stacked in the forward pass, the H100's step went 1–4% and its forward-backward 2–6% slower.
- **Restarts:** a train state made again (by a restore, or `jax.eval_shape` for an ahead-of-time compile)
  matches the compiled step when its static fields are equal: schedules and `jm.ConsistentRMS` compare by
  value. Any callable you put in a static field (`Muon`'s `lr_scale`, a function `wrt`, `MLP`'s `act`, an
  attention `impl`) must be a module-level function or a frozen dataclass. A lambda or `functools.partial`
  equals only itself: when the state is built in another trace (a helper wrapped separately for
  `jax.eval_shape` and `jax.jit`), it is a new object, so the step compiles again, and a step compiled ahead of
  time rejects the state.
- **Threads:** `jax.set_mesh` holds for the thread that calls it, so code in another thread (as compiling the
  init and the train step in parallel) runs inside `with jax.set_mesh(mesh):`. Compiling those two in two
  threads saved only 0.3 s here (9.6 → 9.2 s for the GPT base, uncached).
- **Preemption:** `Checkpoints` saves at `jax.distributed`'s preemption sync point by itself, the same step on
  every process, and `multihost_utils.reached_preemption_sync_point(step)` says when to stop. Initialize
  `jax.distributed` yourself; without it, the sync point is never reached.
- **Checkpoint interval:** `Checkpoints` saves every `every` steps, which each process decides alone, so
  checking costs 46 µs per step at any process count. There is no time-based interval: Orbax's
  (`ContinuousCheckpointingPolicy`) decides on the primary process and broadcasts the answer through
  `jax.distributed`'s coordination service at every `should_save`, which every process waits on, every step.
  Measured with 1, 2, 4 and 8 CPU processes on one machine (2026-11-06, Orbax 0.12.8), before any network
  between hosts:

  | Processes | `every` steps | Orbax's time interval |
  | --- | --- | --- |
  | 1 | 46 µs | 49 µs |
  | 2 | 46 µs | 1.05 ms |
  | 4 | 46 µs | 1.11 ms |
  | 8 | 46 µs | 1.22 ms |

  The wait blocks Python, so it costs a step only when the host is the bottleneck: a device-bound step (49 ms
  on 2 processes, 95 ms on 8) is unchanged, but a host-bound one (1.6 ms, with 1.5 ms of host work) took
  2.8 ms, 74% longer. Each check also leaves a key in the coordination service that Orbax never deletes, one
  per step for the whole run (30,000 steps left 30,000; the wait did not grow with them). Pick `every` from
  the step time instead: 10 minutes at 330 ms per step is `every=1800`.
