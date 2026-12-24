"""One process of the two-process data-parallel training in test_two_processes_stop_and_resume."""

import json
import os
import signal
import sys
import time

import jax
from jax.experimental import multihost_utils
import jax.numpy as jnp
import numpy as np

import jaxmage as jm

STEPS, ROWS, DIM = 16, 4, 8
TRUE = np.random.default_rng(0).standard_normal((DIM, 1)).astype(np.float32)


def batch(position: int) -> tuple[jax.Array, jax.Array]:
    """This process's rows at position of its stream, made one global batch over the mesh."""
    x = np.random.default_rng([jax.process_index(), position]).standard_normal((ROWS, DIM)).astype(np.float32)
    return jm.global_array((x, x @ TRUE))


def init() -> jm.Optimizer:
    return jm.Optimizer(jm.Linear(DIM, 1, jax.random.key(0), axes=("embed", None)), jm.AdamW(jm.constant(0.1), wrt=jm.Param))


@jax.jit(donate_argnums=0)
def train_step(opt: jm.Optimizer, x: jax.Array, y: jax.Array) -> tuple[jm.Optimizer, jax.Array]:
    loss, grads = jax.value_and_grad(lambda m: jnp.mean(jnp.square(m(x) - y)))(opt.model)
    return opt.update(grads), loss


def main(process: int, port: str, directory: str, mode: str) -> None:
    """Trains and prints the losses of the steps it ran, as JSON, or recount's error.

    Each process draws its own rows of every batch from its own stream, and process r advances its position in it by
    r + 1 batches per step; each saves its position with jm.PerProcess and resumes from it. The test runs the job with
    JAX_PLATFORMS=cpu and gloo collectives.

    Args:
        process: The index of this process.
        port: The port of the coordinator.
        directory: The checkpoints' directory.
        mode: straight (every step), first (the first half, then a checkpoint), preempt (every step until a
            preemption, saving every 4 steps and at the preemption: process 1 gets SIGTERM at step 4, just before
            that step's save, and from then each step takes 0.5 s, as the preemption sync runs in the background),
            resume (the rest, from the latest checkpoint), or recount (one process alone reads the data of a
            two-process checkpoint).
    """
    jax.distributed.initialize(f"localhost:{port}", num_processes=1 if mode == "recount" else 2, process_id=process)
    ckpt = jm.Checkpoints(directory, every=4 if mode == "preempt" else STEPS // 2)
    if mode == "recount":
        try:
            ckpt.load_data(jm.PerProcess())
        except FileNotFoundError as e:
            print(json.dumps(str(e)))
        return
    jax.set_mesh(jax.make_mesh((2, 2), ("data", "fsdp")))
    jm.rules(jm.FSDP)
    opt = ckpt.load(jax.eval_shape(init)) if mode == "resume" else jax.jit(init)()
    position = 0
    if mode == "resume":
        loaded = ckpt.load_data(jm.PerProcess())
        assert loaded is not None and isinstance(loaded.value, int)
        position = loaded.value
    losses = []
    for step in range(int(opt.step) + 1, STEPS // 2 + 1 if mode == "first" else STEPS + 1):
        position += jax.process_index() + 1
        opt, loss = train_step(opt, *batch(position))
        losses.append(float(loss))
        if mode == "preempt" and step == 4 and jax.process_index() == 1:
            os.kill(os.getpid(), signal.SIGTERM)
        if mode == "preempt" and step >= 4:
            time.sleep(0.5)
        if mode in ("first", "preempt"):
            ckpt.save(step, opt, data=jm.PerProcess(position))
        if multihost_utils.reached_preemption_sync_point(step):
            break
    ckpt.close()
    print(json.dumps(losses))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4])
