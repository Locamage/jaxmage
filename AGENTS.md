# AGENTS.md

Guidelines for working on `jaxmage`.

## 1. Pretraining & Sharding Model

- **Single explicit mesh:** `jaxmage` targets pretraining where the user calls `jax.set_mesh(jax.make_mesh(...))` and `jm.rules(...)` once at script startup, scaling cleanly from 1 device to 1,024+ TPUs or GPUs.
- **No no-mesh or auto-mesh fallbacks:** Never add fallback glue for missing or auto meshes (no `if not avail`, `if any(spec) else None`, or `sh.update(spec=...)`). Pass `jax.P(...)` and `out_sharding=` directly, and wrap tests in an explicit mesh (`jax.set_mesh(...)`) instead.
- **Declarative MaxText-style logical sharding:** Express layouts with plain `dict` rules (`jm.FSDP | {...}`) mapping descriptive logical axis names (`layers`, `vocab`, `embed`, `mlp`, `heads`, `kv_heads`, `norm`, `conv_in`, `conv_out`, `activation_batch`, `activation_length`, `activation_kv_length`, `activation_embed`, `activation_mlp`, `activation_heads`, `activation_kv_heads`, `activation_head_dim`, `activation_vocab`, `activation_conv_out`) to mesh axes.
- **Let sharding flow naturally:** Avoid querying runtime sharding (`jax.typeof(...).sharding.spec`) and minimize `jax.reshard(...)` whenever logical annotations or native JAX propagation express the layout. Inspect `jax.typeof` only when a public function operates on arbitrary unannotated arrays or XLA SPMD requires unordered `unreduced` axes. Never use `.mesh`, `shard_shape`, `NamedSharding`, or wrapper helpers such as `mesh_axes`.

## 2. User Control & API Design

- **Explicit scaling and remat knobs:** Give users MaxText-style explicit control over memory/compute trade-offs. Never hide automatic `jax.checkpoint` inside low-level layers (such as norms). Keep remat explicit on `Stacked(..., remat=...)` (`None`, `()`, named checkpoint tuples, or any `jax.checkpoint_policies` callable), alongside `unroll`, `chunk`, `dtype`, `param_dtype`, `preferred_element_type`, `precision`, `mu_dtype`, and `impl`.
- **Make invalid states unrepresentable:** Prefer separate functions or methods over mutually exclusive flag kwargs (for example, `cross_entropy` vs `fused_cross_entropy`).
- **Explicit typed signatures:** Use explicit typed kwargs. Never use `TypedDict` / `Unpack` option bags or `**kw: Any` except in pure pass-through wrappers (such as `Block.__call__(..., **attn_kwargs)` or `WandB(**init)`). Do not add `@overload` declarations.
- **Fail loudly, zero silent fallbacks:** Never add fallback paths or silent-repair `if`/`elif` branches (fail loudly on malformed inputs instead of silently ignoring or repairing them). Use crisp `assert` statements for invariants and early bug catching, and `raise ValueError` where callers expect explicit input validation (negative `step`, `lag`, or `max_norm`; invalid `classes`, label shapes, or dtypes; invalid `head_dim`).
- **Pure JAX/XLA idioms:** Follow familiar PyTorch, Flax, Equinox, and MaxText conventions. Keep modules and transforms pure-functional and pure JAX/XLA (do not add new Pallas kernels). Never call `.cache()` on datasets in `examples/`.

## 3. Numerics & Performance (Strict Pareto Rule)

- **Strict Pareto rule:** Never accept a change that regresses any metric: step time, peak temp memory, trace/lower/compile time, collective count or bytes, code LOC, readability, or numerics. Verify changes with 1-device, 4-CPU, and 1,024-TPU AOT HLO benchmarks and float64 references.
- **Standard numerics:** Match PyTorch, Flax, Equinox, and MaxText defaults: two-pass float32 norms, float32 split-half RoPE, float32 loss/optimizer/embedding-gradient accumulation, cancellation-free float32 softmax numerics (arXiv:2610.31642), and `NaN` on out-of-range embedding ids or label indices.

## 4. Code Style & Readability

- **Concise, readable code without bloat or codegolfing:** Minimize total lines of code, bloat, useless `if`/`else` branches, and duplication so `src/jaxmage/` stays small, flat, and immediately human-reviewable. Prioritize clear one-statement-per-line structure and performance over hitting an arbitrary line-count cap; never cram unrelated assignments, embedded walrus operators (`:=`), or nested ternary chains onto one line.
- **Minimal classes and helpers:** Avoid class spam (such as tiny private base classes like `_Norm`) and minimize module-level internal helper functions (such as `_cat`, `_split`, `_local_dot`, `is_var`, or `is_f0`).
- **Descriptive variable names:** Use clear, descriptive variable names instead of cryptic 1–2 letter abbreviations (such as `rw`, `tw`, `wi`, `mb`, `dp`, `pp`, `wrs`, or `sgrps`). Standard math and ML names (such as `x`, `y`, `w`, `q`, `k`, `v`, `lr`, `wd`, `eps`) are fine where unambiguous.
- **Hard invariants in `src/jaxmage/`:** Use zero `try:`/`except:`/`finally:` blocks and zero inline comments.
- **ASD-STE100 docstrings:** Write docstrings in active voice and present tense, using simple words and short sentences.

## 5. Verification Gates

Before finishing any change, verify all of the following:

1. **Format, lint, and typecheck (0 diagnostics):**
   ```sh
   .venv/bin/ruff format --check . && .venv/bin/ruff check . && .venv/bin/ty check && .venv/bin/pyrefly check --min-severity=warn
   ```
2. **Bit-identity and HLO regression check:**
   ```sh
   JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 .venv/bin/python tests/bit_identity.py
   ```
3. **Full test suite (run sequentially on 4-CPU to avoid OOM):**
   ```sh
   JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 .venv/bin/pytest -q tests/test_e2e.py
   ```
4. **Docs sync:** Keep the `src/jaxmage/` code LOC count in `README.md` synchronized with the actual AST/token code LOC total.

## 6. Commit Messages

- **One-sentence Conventional Commit:** Write a single short, concise Conventional Commit sentence (e.g. `refactor: ...`, `fix: ...`, `perf: ...`) that clearly states the ideas and motivations behind the change and is easy to parse.
