"""Causal GPT language model trained on Tiny Shakespeare using jaxmage."""

import functools
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0"

from typing import Any

import jax
from jax.experimental import multihost_utils
import jax.numpy as jnp
import jaxtyping as jt
import tensorflow as tf
from tensorflow import config as tf_config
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
        self.attn = jm.Attention(dim, k1, heads=heads, impl=impl, dtype=jnp.bfloat16, param_dtype=jnp.float32)
        self.norm2 = jm.RMSNorm(dim, dtype=jnp.bfloat16, param_dtype=jnp.float32)
        self.mlp = jm.MLP(dim, 4 * dim, k2, act=jax.nn.silu, gated=True, dtype=jnp.bfloat16, param_dtype=jnp.float32)

    def __call__(self, x: jt.Float[jt.Array, "batch seq dim"], **attn_kwargs: Any) -> jt.Float[jt.Array, "batch seq dim"]:
        x = x + self.attn(self.norm1(x), **attn_kwargs)
        return x + self.mlp(self.norm2(x))


class GPT(jm.Module):
    embed: jm.Embed
    blocks: jm.Stacked[Block]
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

    def __call__(self, ids: jt.Int[jt.Array, "batch seq"], labels: jt.Int[jt.Array, "batch seq"]) -> jt.Float32[jt.Array, ""]:
        x = self.embed(ids)
        rope = jm.rope_tables(ids.shape[1], self.blocks.layers.attn.head_dim)
        x = self.norm(self.blocks(x, rope=rope, is_causal=True))
        return jm.fused_cross_entropy(x, labels, self.embed.w.value)


@jax.jit(donate_argnums=0)
def train_step(opt: jm.Optimizer[GPT], tokens: jt.Int[jt.Array, "batch seq"]) -> tuple[jm.Optimizer[GPT], jm.Metrics]:
    loss, grads = jax.value_and_grad(lambda m: m(tokens[:, :-1], tokens[:, 1:]))(opt.model)
    return opt.update(opt.clip(grads, 1.0)), {"loss": loss}


@jax.jit
def eval_step(model: GPT, tokens: jt.Int[jt.Array, "batch seq"]) -> jm.Metrics:
    return {"loss": model.train(False)(tokens[:, :-1], tokens[:, 1:])}


def _setup() -> None:
    """Set the compilation cache, mesh, and sharding rules."""
    tf_config.set_visible_devices([], "GPU")
    jax.config.update("jax_compilation_cache_dir", os.path.expanduser("~/.cache/jax"))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_threefry_gpu_kernel_lowering", True)
    jax.set_mesh(jax.make_mesh((1, jax.device_count()), ("data", "fsdp")))
    jm.rules(jm.FSDP)


def _dataset(split: str, batch_size: int, seq_len: int, *, training: bool = False, skip: int = 0) -> Any:
    """Build a batched dataset of byte sequences for `split`."""
    width = seq_len + 1

    def chunk(x: Any) -> Any:
        raw = tf.io.decode_raw(x["text"], tf.uint8)
        return tf.data.Dataset.from_tensor_slices(tf.reshape(raw[: (tf.size(raw) // width) * width], (-1, width)))

    ds: Any = tfds.load("tiny_shakespeare", split=split)
    ds = ds.flat_map(chunk)
    if training:
        ds = ds.repeat().shuffle(2_000, seed=0, reshuffle_each_iteration=False)
    ds = ds.batch(batch_size, drop_remainder=True)
    return (ds.skip(skip) if skip else ds).prefetch(tf.data.AUTOTUNE)


def _evaluate(split: str, model: GPT, ds: Any) -> jm.Metrics:
    """Return mean evaluation metrics over all batches in `ds`."""
    means = jax.tree.map(lambda *v: jnp.mean(jnp.stack(v)), *[eval_step(model, jm.global_array(b)) for b in ds.as_numpy_iterator()])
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
    ckpt = jm.Checkpoints(os.path.abspath(ckpt_dir), every=250)
    muon_lr = jm.warmup_cosine(peak=0.02, warmup=50, steps=steps)
    adam_lr = jm.warmup_cosine(peak=3e-3, warmup=50, steps=steps, end=1e-4)

    def init() -> jm.Optimizer[GPT]:
        return jm.Optimizer(
            GPT(256, 256, 6, 8, jax.random.key(0), impl=impl, unroll=backend == "gpu"),
            jm.Muon(muon_lr, wd=0.05, wrt="blocks/.*/w", chunk=1 if backend == "tpu" else None),
            jm.AdamW(adam_lr, wd=0.05, wrt=jm.Param),
        )

    opt = jax.jit(init)() if ckpt.latest is None else ckpt.load(jax.eval_shape(init))
    start, stop = int(opt.step), False
    train_ds = _dataset("train", batch_size, seq_len, training=True, skip=start)
    val_ds, test_ds = _dataset("validation", batch_size, seq_len), _dataset("test", batch_size, seq_len)
    logger = jm.Logger(jm.Print(), should_log=jax.process_index() == 0, lr=adam_lr)
    for step, batch in zip(range(start + 1, steps + 1), map(jm.global_array, train_ds.as_numpy_iterator())):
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
