"""Causal GPT language model trained on Tiny Shakespeare using jaxmage."""

import functools
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_enable_triton_gemm=false"

from collections.abc import Callable, Iterator
from typing import Any

import jax
from jax.experimental import multihost_utils
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

import jaxmage as jm


class Block(jm.Module):
    norm1: jm.RMSNorm
    attn: jm.Attention
    norm2: jm.RMSNorm
    mlp: jm.MLP

    def __init__(self, dim: int, heads: int, key: jt.Key[jt.Array, ""], *, impl: jm.attention.Kernel) -> None:
        k1, k2 = jax.random.split(key)
        self.norm1 = jm.RMSNorm(dim, dtype=jnp.bfloat16, param_dtype=jnp.float32)
        self.attn = jm.Attention(dim, k1, heads=heads, kv_heads=heads, head_dim=dim // heads, impl=impl, dtype=jnp.bfloat16, param_dtype=jnp.float32)
        self.norm2 = jm.RMSNorm(dim, dtype=jnp.bfloat16, param_dtype=jnp.float32)
        self.mlp = jm.MLP(dim, 4 * dim, k2, act=jax.nn.silu, gated=True, dtype=jnp.bfloat16, param_dtype=jnp.float32)

    def __call__(self, x: jt.Float[jt.Array, "batch seq dim"], rope: tuple[jt.Array, jt.Array]) -> jt.Float[jt.Array, "batch seq dim"]:
        x = x + self.attn(self.norm1(x), rope=rope, is_causal=True)
        return x + self.mlp(self.norm2(x))


class GPT(jm.Module):
    embed: jm.Embed
    blocks: jm.Stacked
    norm: jm.RMSNorm

    def __init__(
        self,
        vocab: int,
        dim: int,
        depth: int,
        heads: int,
        key: jt.Key[jt.Array, ""],
        *,
        impl: jm.attention.Kernel = jm.attention.Xla(),
        unroll: bool = False,
    ) -> None:
        k1, k2 = jax.random.split(key)
        self.embed = jm.Embed(vocab, dim, k1, dtype=jnp.bfloat16, param_dtype=jnp.float32)
        self.blocks = jm.Stacked(functools.partial(Block, dim, heads, impl=impl), depth, k2, unroll=unroll)
        self.norm = jm.RMSNorm(dim, dtype=jnp.bfloat16, param_dtype=jnp.float32)

    def __call__(self, ids: jt.Int[jt.Array, "batch seq"], labels: jt.Int[jt.Array, "batch seq"]) -> jt.Array:
        x = self.embed(ids)
        rope = jm.rope_tables(ids.shape[1], self.blocks.layers.attn.head_dim)
        x = self.norm(self.blocks(x, rope))
        return jm.cross_entropy(x, labels, self.embed.w.value)


@jax.jit(donate_argnums=0)
def train_step(opt: jm.Optimizer, tokens: jt.Int[jt.Array, "batch seq"]) -> tuple[jm.Optimizer, jm.Metrics]:
    loss, grads = jax.value_and_grad(lambda m: m(tokens[:, :-1], tokens[:, 1:]))(opt.model)
    return opt.update(opt.clip(grads, 1.0)), {"loss": loss}


@jax.jit
def eval_step(model: GPT, tokens: jt.Int[jt.Array, "batch seq"]) -> jm.Metrics:
    return {"loss": model.train(False)(tokens[:, :-1], tokens[:, 1:])}


def _setup() -> None:
    """Sets the compilation cache, the mesh and the rules."""
    jax.config.update("jax_compilation_cache_dir", os.path.expanduser("~/.cache/jax"))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_threefry_gpu_kernel_lowering", True)
    jax.set_mesh(jax.make_mesh((1, jax.device_count()), ("data", "fsdp")))
    jm.rules(jm.FSDP)


def _load_split(split: str, batch_size: int, seq_len: int, *, training: bool = False) -> Callable[..., Iterator[Any]]:
    """Returns the split's batches of byte sequences, as a function of the number of batches to skip."""

    def to_seqs(x: Any) -> Any:
        raw = tf.io.decode_raw(x["text"], tf.uint8)
        n = (tf.size(raw) // (seq_len + 1)) * (seq_len + 1)
        return tf.data.Dataset.from_tensor_slices(tf.reshape(raw[:n], (-1, seq_len + 1)))

    ds: Any = tfds.load("tiny_shakespeare", split=split)
    ds = ds.flat_map(to_seqs).cache()
    if training:
        ds = ds.repeat().shuffle(2_000, seed=0, reshuffle_each_iteration=False)
    ds = ds.batch(batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)

    def batches(skip: int = 0) -> Iterator[Any]:
        return map(jm.global_array, ds.skip(skip).as_numpy_iterator())

    return batches


def _evaluate(split: str, model: GPT, ds: Callable[..., Iterator[Any]]) -> jm.Metrics:
    """Returns the mean of each metric over the split's batches."""
    means = jax.tree.map(lambda *v: np.mean(v), *[eval_step(model, b) for b in ds()])
    return {f"{split}/{k}": v for k, v in means.items()}


def main(
    steps: int = 500,
    batch_size: int = 64,
    seq_len: int = 256,
    ckpt_dir: str = "tmp/checkpoints/gpt",
) -> None:
    _setup()
    backend = jax.default_backend()
    kernels: dict[str, jm.attention.Kernel] = {"gpu": jm.attention.Xla("cudnn"), "tpu": jm.attention.Splash()}
    impl = kernels.get(backend, jm.attention.Xla())
    train_ds = _load_split("train", batch_size, seq_len, training=True)
    val_ds, test_ds = _load_split("validation", batch_size, seq_len), _load_split("test", batch_size, seq_len)
    ckpt = jm.Checkpoints(os.path.abspath(ckpt_dir), every=250)
    muon_lr = jm.warmup_cosine(peak=0.02, warmup=50, steps=steps)
    adam_lr = jm.warmup_cosine(peak=3e-3, warmup=50, steps=steps, end=1e-4)

    def init() -> jm.Optimizer[GPT]:
        return jm.Optimizer(
            GPT(256, 256, 6, 8, jax.random.key(0), impl=impl, unroll=backend == "gpu"),
            jm.Muon(muon_lr, wd=0.05, wrt="blocks/.*/w", chunk=None if backend == "gpu" else 1),
            jm.AdamW(adam_lr, wd=0.05, wrt=jm.Param),
        )

    opt = jax.jit(init)() if ckpt.latest is None else ckpt.load(jax.eval_shape(init))
    logger = jm.Logger(jm.Print(), should_log=jax.process_index() == 0, lr=adam_lr)
    stop = False
    for step, batch in zip(range(int(opt.step) + 1, steps + 1), train_ds(int(opt.step))):
        opt, metrics = train_step(opt, batch)
        if step % 50 == 0:
            logger(step, metrics)
        if step % 250 == 0 or step == steps:
            logger(step, _evaluate("val", opt.model, val_ds))
        if step == steps:
            logger(step, _evaluate("test", opt.model, test_ds))
        ckpt.save(step, opt, force=step == steps)
        if stop := multihost_utils.reached_preemption_sync_point(step):
            break
    ckpt.close()
    logger.close(preempted=stop)


if __name__ == "__main__":
    main()
