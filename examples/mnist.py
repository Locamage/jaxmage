"""Vision Transformer (ViT) trained on MNIST using jaxmage."""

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
        self.mlp = jm.MLP(dim, 4 * dim, k2, dtype=jnp.bfloat16, param_dtype=jnp.float32)

    def __call__(self, x: jt.Float[jt.Array, "batch seq dim"], **attn_kwargs: Any) -> jt.Float[jt.Array, "batch seq dim"]:
        x = x + self.attn(self.norm1(x), **attn_kwargs)
        return x + self.mlp(self.norm2(x))


class ViT(jm.Module):
    patch: jm.Conv
    pos: jm.Param
    blocks: jm.Stacked[Block]
    norm: jm.RMSNorm
    head: jm.Linear

    def __init__(
        self,
        dim: int,
        depth: int,
        heads: int,
        key: jt.Key[jt.Array, ""],
        *,
        impl: jm.attention.Kernel = jm.attention.Xla(),
        unroll: bool = False,
    ) -> None:
        k1, k2, k3, k4 = jax.random.split(key, 4)
        self.patch = jm.Conv(1, dim, (7, 7), k1, stride=4, dtype=jnp.bfloat16, param_dtype=jnp.float32)
        self.pos = jm.Param(jax.random.normal(k2, (1, 49, dim)) * 0.02)
        self.blocks = jm.Stacked(functools.partial(Block, dim, heads, impl=impl), depth, k3, unroll=unroll)
        self.norm = jm.RMSNorm(dim, dtype=jnp.float32, param_dtype=jnp.float32)
        self.head = jm.Linear(dim, 10, k4, dtype=jnp.float32, param_dtype=jnp.float32)

    def __call__(self, x: jt.Float[jt.Array, "batch 28 28 1"]) -> jt.Float32[jt.Array, "batch 10"]:
        x = self.patch(x).reshape(x.shape[0], 49, -1)
        x = (x + self.pos.value).astype(jnp.bfloat16)
        x = self.blocks(x, is_causal=False)
        return self.head(self.norm(jnp.mean(x, axis=1)))


type Batch = tuple[jt.UInt8[jt.Array, "batch 28 28 1"], jt.Int[jt.Array, " batch"]]


def loss_and_metrics(model: ViT, batch: Batch) -> tuple[jt.Float32[jt.Array, ""], jm.Metrics]:
    images, labels = batch
    logits = model(images.astype(jnp.float32) / 255.0)
    loss = jm.cross_entropy(logits, labels)
    return loss, {"loss": loss, "acc": jnp.mean(jnp.argmax(logits, axis=-1) == labels)}


@jax.jit(donate_argnums=0)
def train_step(opt: jm.Optimizer[ViT], batch: Batch) -> tuple[jm.Optimizer[ViT], jm.Metrics]:
    (_, metrics), grads = jax.value_and_grad(loss_and_metrics, has_aux=True)(opt.model, batch)
    return opt.update(opt.clip(grads, 1.0)), metrics


@jax.jit
def eval_step(model: ViT, batch: Batch) -> jm.Metrics:
    return loss_and_metrics(model.train(False), batch)[1]


def _setup() -> None:
    """Set the compilation cache, mesh, and sharding rules."""
    tf_config.set_visible_devices([], "GPU")
    jax.config.update("jax_compilation_cache_dir", os.path.expanduser("~/.cache/jax"))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_threefry_gpu_kernel_lowering", True)
    jax.set_mesh(jax.make_mesh((1, jax.device_count()), ("data", "fsdp")))
    jm.rules(jm.FSDP)


def _dataset(split: str, batch_size: int, *, training: bool = False, skip: int = 0) -> Any:
    """Build a batched dataset of images and labels for `split`."""
    ds: Any = tfds.load("mnist", split=split, as_supervised=True)
    if training:
        ds = ds.repeat().shuffle(10_000, seed=0, reshuffle_each_iteration=False)
    ds = ds.batch(batch_size, drop_remainder=True)
    return (ds.skip(skip) if skip else ds).prefetch(tf.data.AUTOTUNE)


def _evaluate(split: str, model: ViT, ds: Any) -> jm.Metrics:
    """Return mean evaluation metrics over all batches in `ds`."""
    means = jax.tree.map(lambda *v: jnp.mean(jnp.stack(v)), *[eval_step(model, jm.global_array(b)) for b in ds.as_numpy_iterator()])
    return {f"{split}/{k}": v for k, v in means.items()}


def main(
    steps: int = 1000,
    batch_size: int = 256,
    ckpt_dir: str = "tmp/checkpoints/mnist",
) -> None:
    _setup()
    backend = jax.default_backend()
    impl = jm.attention.Xla("cudnn") if backend == "gpu" else jm.attention.Xla()
    ckpt = jm.Checkpoints(os.path.abspath(ckpt_dir), every=500)
    muon_lr = jm.warmup_cosine(peak=0.02, warmup=100, steps=steps)
    adam_lr = jm.warmup_cosine(peak=2e-3, warmup=100, steps=steps, end=1e-5)

    def init() -> jm.Optimizer[ViT]:
        return jm.Optimizer(
            ViT(128, 4, 4, jax.random.key(0), impl=impl, unroll=backend == "gpu"),
            jm.Muon(muon_lr, wd=0.05, wrt="blocks/.*/w", chunk=1 if backend == "tpu" else None),
            jm.AdamW(adam_lr, wd=0.05, wrt=jm.Param),
        )

    opt = jax.jit(init)() if ckpt.latest is None else ckpt.load(jax.eval_shape(init))
    start, stop = int(opt.step), False
    train_ds = _dataset("train[:90%]", batch_size, training=True, skip=start)
    val_ds, test_ds = _dataset("train[90%:]", batch_size), _dataset("test", batch_size)
    logger = jm.Logger(jm.Print(), should_log=jax.process_index() == 0, lr=adam_lr)
    for step, batch in zip(range(start + 1, steps + 1), map(jm.global_array, train_ds.as_numpy_iterator())):
        opt, metrics = train_step(opt, batch)
        if step % 100 == 0:
            logger(step, metrics)
        if step % 500 == 0 or step == steps:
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
