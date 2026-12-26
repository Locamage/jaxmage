"""End-to-end training runs, each compared against a reference run.

Two float32 runs of the same math differ by at most ATOL in each loss: they round in another order, over 32 steps.
"""

import asyncio
from collections.abc import Callable, Sequence
import concurrent.futures
import dataclasses
import functools
import importlib.util
import json
import math
import os
import pathlib
import re
import socket
import subprocess
import sys
import tempfile
import types
from typing import Any, ClassVar, Literal, NamedTuple
import warnings

from etils import epath
import jax
import jax.numpy as jnp
import numpy as np
import optax
from orbax.checkpoint import v1 as ocp
import pytest

import jaxmage as jm
from jaxmage import losses

VOCAB, DIM, DEPTH, HEADS, SEQ, BATCH, STEPS = 64, 32, 2, 4, 16, 8, 32
cpu4 = pytest.mark.skipif(jax.device_count() < 4 or jax.default_backend() != "cpu", reason="needs 4 CPU devices")
CONV: jm.Rules = jm.DP | {"conv_out": "fsdp"}
CONV_IN: jm.Rules = jm.DP | {"conv_in": "fsdp"}
jm.rules(jm.FSDP)
ATOL = 2e-5


def mesh(shape: tuple[int, ...] = (2, 2), axes: tuple[str, ...] = ("data", "fsdp")) -> jax.sharding.Mesh:
    """Returns a mesh of the first devices, for jax.set_mesh."""
    return jax.make_mesh(shape, axes, devices=jax.devices()[: math.prod(shape)])


def assert_learns(losses: Sequence[float] | np.ndarray, ratio: float = 0.8, window: int = 1) -> None:
    """Asserts that the mean of the last window losses is below ratio times the mean of the first window."""
    assert np.mean(losses[-window:]) < ratio * np.mean(losses[:window]), losses


def layered(x: Any) -> Any:
    """Names a hand-stacked Variable's leading axis "layers", as jm.Stacked does: Muon and Hyperball step each layer."""
    return x.replace(axes=("layers", *(x.axes or (None,) * (x.value.ndim - 1)))) if isinstance(x, jm.Variable) else x


class Block(jm.Module):
    """A pre-norm transformer block for tests: x + attn(norm1(x)), then x + mlp(norm2(x))."""

    norm1: jm.RMSNorm
    attn: jm.Attention
    norm2: jm.RMSNorm
    mlp: jm.MLP
    dtype: jax.typing.DTypeLike = jax.tree.static()

    def __init__(
        self,
        dim: int,
        hidden: int,
        key: jax.Array,
        *,
        attn: Any = jm.Attention,
        heads: int = HEADS,
        kv_heads: int = HEADS,
        head_dim: int | None = None,
        bias: bool = False,
        dtype: jax.typing.DTypeLike = jnp.float32,
        param_dtype: jax.typing.DTypeLike = jnp.float32,
    ) -> None:
        k1, k2 = jax.random.split(key)
        hd = dim // heads if head_dim is None else head_dim
        self.norm1, self.norm2 = jm.RMSNorm(dim, dtype=dtype, param_dtype=param_dtype), jm.RMSNorm(dim, dtype=dtype, param_dtype=param_dtype)
        self.attn = attn(dim, k1, heads=heads, kv_heads=kv_heads, head_dim=hd, dtype=dtype, param_dtype=param_dtype)
        self.mlp, self.dtype = jm.MLP(dim, hidden, k2, act=jax.nn.silu, gated=True, bias=bias, dtype=dtype, param_dtype=param_dtype), dtype

    def __call__(self, x: jax.Array, rope: jm.layers.Rope | None = None, *, mask: Any = None, segment_ids: jax.Array | None = None, is_causal: bool) -> jax.Array:
        x = jnp.asarray(x, self.dtype)
        x = x + self.attn(self.norm1(x), mask=mask, segment_ids=segment_ids, is_causal=is_causal, rope=rope)
        return x + self.mlp(self.norm2(x))


class GPT(jm.Module):
    """Blocks stacked by hand (jax.vmap, then lax.scan), or by stack, as functools.partial(jm.Stacked, ...)."""

    embed: jm.Embed
    blocks: Any
    norm: jm.RMSNorm
    head_dim: int = jax.tree.static()

    def __init__(
        self,
        key: jax.Array,
        *,
        attn: Any = jm.Attention,
        dim: int = DIM,
        vocab: int = VOCAB,
        kv_heads: int = HEADS,
        head_dim: int | None = None,
        stack: Any = None,
        dtype: jax.typing.DTypeLike = jnp.float32,
    ) -> None:
        k1, k2 = jax.random.split(key)
        self.head_dim = dim // HEADS if head_dim is None else head_dim
        self.embed = jm.Embed(vocab, dim, k1, dtype=dtype, param_dtype=jnp.float32)
        make = functools.partial(Block, dim, 4 * dim, attn=attn, heads=HEADS, kv_heads=kv_heads, head_dim=self.head_dim, dtype=dtype, param_dtype=jnp.float32)
        self.blocks = jax.tree.map(layered, jax.vmap(make)(jax.random.split(k2, DEPTH)), is_leaf=lambda x: isinstance(x, jm.Variable)) if stack is None else stack(make, DEPTH, k2)
        self.norm = jm.RMSNorm(dim, dtype=dtype, param_dtype=jnp.float32)

    def __call__(self, ids: jax.Array, mask: jax.Array | None = None, segment_ids: jax.Array | None = None, positions: jax.Array | None = None) -> jax.Array:
        x = self.embed(ids)
        rope = jm.rope_tables(ids.shape[1] if positions is None else positions, self.head_dim)
        if isinstance(self.blocks, jm.Stacked):
            return self.norm(self.blocks(x, rope, mask=mask, segment_ids=segment_ids, is_causal=mask is None))

        def step(h: jax.Array, block: Block) -> tuple[jax.Array, None]:
            return block(h, rope, mask=mask, segment_ids=segment_ids, is_causal=mask is None), None

        return self.norm(jax.lax.scan(step, x, self.blocks)[0])


class Tagger(GPT):
    """The GPT with a new head, as for fine-tuning."""

    head: jm.Linear = dataclasses.field(kw_only=True)

    def __init__(self, key: jax.Array) -> None:
        super().__init__(key)
        self.head = jm.Linear(DIM, 2, jax.random.fold_in(key, 1), dtype=jnp.float32, param_dtype=jnp.float32)


def fused(m: GPT, ids: jax.Array, labels: jax.Array) -> jax.Array:
    return jm.fused_cross_entropy(m(ids), labels, m.embed.w.value)


def chunked(m: GPT, ids: jax.Array, labels: jax.Array) -> jax.Array:
    """Chunks of 24 rows, which divide no device's rows: several steps, the last padded."""
    return jm.fused_cross_entropy(m(ids), labels, m.embed.w.value, chunk=24)


def dense(m: GPT, ids: jax.Array, labels: jax.Array) -> jax.Array:
    return jm.cross_entropy(m.embed.attend(m(ids)), labels)


def plain(m: GPT, ids: jax.Array, labels: jax.Array) -> jax.Array:
    logits = m.embed.attend(m(ids))
    return jnp.mean(jax.nn.logsumexp(logits, axis=-1) - jnp.take_along_axis(logits, labels[..., None], axis=-1)[..., 0])


def masked(m: GPT, ids: jax.Array, labels: jax.Array) -> jax.Array:
    return jm.fused_cross_entropy(m(ids, jnp.tril(jnp.ones((SEQ, SEQ), bool))), labels, m.embed.w.value)


def ignored(m: GPT, ids: jax.Array, labels: jax.Array) -> jax.Array:
    return jm.fused_cross_entropy(m(ids), jnp.where(jnp.arange(SEQ) % 4 == 0, -100, labels), m.embed.w.value)


def unmasked(m: GPT, ids: jax.Array, labels: jax.Array) -> jax.Array:
    mask = jnp.broadcast_to(jnp.arange(SEQ) % 4 != 0, labels.shape)
    return jm.fused_cross_entropy(m(ids), labels, m.embed.w.value, mask=mask)


def sparse(m: GPT, ids: jax.Array, labels: jax.Array) -> jax.Array:
    """Only the labels from VOCAB // 4 up count, a different number in each row."""
    return jm.fused_cross_entropy(m(ids), jnp.where(labels < VOCAB // 4, -100, labels), m.embed.w.value)


def packed(m: GPT, ids: jax.Array, labels: jax.Array) -> jax.Array:
    """Each row as two sequences of half its tokens, kept apart by segment ids, each from position 0."""
    half = ids.shape[1] // 2
    segment_ids = jnp.zeros_like(ids) + jnp.arange(ids.shape[1]) // half
    return jm.fused_cross_entropy(m(ids, segment_ids=segment_ids, positions=jnp.arange(ids.shape[1]) % half), labels, m.embed.w.value)


def tag(m: Tagger, ids: jax.Array, labels: jax.Array) -> jax.Array:
    return jm.cross_entropy(m.head(m(ids)), labels % 2)


Loss = Callable[[Any, jax.Array, jax.Array], jax.Array]


class SegmentedKV(jm.Attention):
    """Attention called with q and a copy of it as kv, each side given its segment ids and rope tables: cross-attention."""

    def __call__(self, x: jax.Array, k: Any = None, v: Any = None, *, mask: Any = None, segment_ids: Any = None, is_causal: bool, rope: Any = None) -> jax.Array:
        segs = None if segment_ids is None else (segment_ids, segment_ids)
        ropes = None if rope is None else (rope, rope)
        return super().__call__(x, x + 0, mask=mask, segment_ids=segs, is_causal=is_causal, rope=ropes)


class ReshardedKV(jm.Attention):
    """Attention given kv as a copy of q split over the batch the other way round, so each device holds other rows'."""

    def __call__(self, x: jax.Array, k: Any = None, v: Any = None, *, mask: Any = None, segment_ids: Any = None, is_causal: bool, rope: Any = None) -> jax.Array:
        segs = None if segment_ids is None else (segment_ids, segment_ids)
        ropes = None if rope is None else (rope, rope)
        return super().__call__(x, jax.reshard(x, jax.P(("fsdp", "data"))), mask=mask, segment_ids=segs, is_causal=is_causal, rope=ropes)


@dataclasses.dataclass(frozen=True)
class Causal:
    """A kernel of the user's: causal attention in jnp, as on one device."""

    layout: ClassVar[Literal["bthk", "bhtk"]] = "bthk"

    def __call__(self, q: jax.Array, k: jax.Array, v: jax.Array, mask: Any = None, segment_ids: Any = None, *, is_causal: bool, scale: float) -> jax.Array:
        query, key = ("bqhd", "bkhd") if self.layout == "bthk" else ("bhqd", "bhkd")
        scores = jnp.einsum(f"{query},{key}->bhqk", q * scale, k)
        scores = jnp.where(jnp.tril(jnp.ones(scores.shape[-2:], bool)), scores, -jnp.inf)
        return jnp.einsum(f"bhqk,{key}->{query}", jax.nn.softmax(scores), v)


class HeadMajor(Causal):
    """Causal in the layout "bhtk", as Splash is: q, k and v come as (batch, heads, seq, head_dim)."""

    layout: ClassVar[Literal["bthk", "bhtk"]] = "bhtk"


def init(rule: str = "adamw", **gpt: Any) -> jm.Optimizer:
    """A fresh train state. Each call makes new schedule objects, as a restarted job would."""
    lr = jm.warmup_cosine(peak=3e-2, warmup=4, steps=STEPS)
    rules = {
        "adamw": (jm.AdamW(lr, wd=0.01, wrt=jm.Param),),
        "sgd": (jm.SGD(jm.constant(0.3), momentum=0.9, wrt=jm.Param),),
        "muon": (jm.Muon(jm.constant(0.02), wrt="blocks/.*/w"), jm.AdamW(lr, wrt=jm.Param)),
        "hyperball": (jm.Hyperball(jm.Muon(jm.constant(0.02), wrt="blocks/.*/w")), jm.AdamW(lr, wrt=jm.Param)),
        "muon_bias_corrected": (jm.Muon(jm.constant(0.02), wrt="blocks/.*/w", bias_correction=True), jm.AdamW(lr, wrt=jm.Param)),
        "hyperball_adamw": (jm.Hyperball(jm.AdamW(lr, wrt="blocks/.*/w|norm/scale")), jm.AdamW(lr, wrt=jm.Param)),
    }[rule]
    return jm.Optimizer(GPT(jax.random.key(0), **gpt), *rules)


@jax.jit(donate_argnums=0, static_argnums=2)
def train_step(opt: jm.Optimizer, batch: jax.Array, loss: Loss = fused) -> tuple[jm.Optimizer, jax.Array]:
    value, grads = jax.value_and_grad(loss)(opt.model, batch[:, :-1], batch[:, 1:])
    return opt.update(opt.clip(grads, 1.0)), value


def tokens(steps: int = STEPS, seq: int = SEQ) -> list[jax.Array]:
    """Batches of a learnable stream: each token is the last one plus 1, mod VOCAB, with 10% noise."""
    r = np.random.default_rng(0)
    t = np.empty((steps, BATCH, seq + 1), np.int32)
    t[..., 0] = r.integers(0, VOCAB, (steps, BATCH))
    for i in range(seq):
        t[..., i + 1] = np.where(r.random((steps, BATCH)) < 0.9, (t[..., i] + 1) % VOCAB, r.integers(0, VOCAB, (steps, BATCH)))
    return [jm.global_array(b) for b in t]


def train(opt: jm.Optimizer, batches: list[jax.Array], loss: Loss = fused) -> tuple[np.ndarray, jm.Optimizer]:
    losses = []
    for batch in batches:
        opt, value = train_step(opt, batch, loss)
        losses.append(value)
    return np.asarray(losses), opt


@cpu4
def test_sharded_training_matches_one_device() -> None:
    """Training on (1, 4) and (2, 2) meshes, stopped and resumed from checkpoints, matches one device.

    A quarter of the steps and a checkpoint, another quarter and one with a data position and metadata, then a new
    process's data, metadata and restore (through a new init: same treedef, no recompile) and the rest. The second save
    rotates out the first; the last keeps the second, a multiple of keep_every.
    """
    runs = {}
    for shape in ((1, 1), (1, 4), (2, 2)):
        with jax.set_mesh(mesh(shape)), tempfile.TemporaryDirectory() as d:
            batches, quarter = tokens(), STEPS // 4
            ck = jm.Checkpoints(d, every=quarter, keep_every=2 * quarter)
            first, opt = train(jax.jit(init)(), batches[:quarter])
            ck.save(quarter, opt)
            second, opt = train(opt, batches[quarter : 2 * quarter])
            assert [ck.orbax.should_save(s) for s in (quarter, 2 * quarter)] == [False, True]
            ck.save(2 * quarter, opt, data={"batch": 2 * quarter, "cursor": [3, 4], "fingerprint": "a\nb"}, metadata={"part": 1})
            ck.close()
            ck = jm.Checkpoints(d, every=quarter, keep_every=2 * quarter)
            data, metadata = ck.data(), ck.metadata()
            resumed = ck.load(jax.eval_shape(init))
            assert jax.tree.structure(resumed) == jax.tree.structure(opt)
            assert isinstance(data, dict) and isinstance(data["batch"], int)
            assert data == {"batch": 2 * quarter, "cursor": [3, 4], "fingerprint": "a\nb"} and metadata == {"part": 1}
            rest, opt = train(resumed, batches[data["batch"] :])
            ck.save(STEPS, opt)
            ck.orbax.wait()
            ck.orbax.reload()
            assert [c.step for c in ck.orbax.checkpoints] == [2 * quarter, STEPS]
            ck.close()
            runs[shape] = np.concatenate([first, second, rest]), opt
    ref, ref_opt = runs[(1, 1)]
    assert_learns(ref)
    for shape in ((1, 4), (2, 2)):
        losses, opt = runs[shape]
        np.testing.assert_allclose(losses, ref, rtol=0, atol=ATOL)
        for a, b in zip(jax.tree.leaves(opt), jax.tree.leaves(ref_opt)):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=0, atol=1e-4)
        assert opt.model.blocks.mlp.up.w.value.addressable_shards[0].data.shape[1] == 4 * DIM // shape[1]


def weight_specs(model: GPT) -> list[jax.P]:
    """The specs of the embedding table and of the blocks' up, gate, down, q, k, v and out weights."""
    mlp, attn = model.blocks.layers.mlp, model.blocks.layers.attn
    return [jax.typeof(w.value).sharding.spec for w in (model.embed.w, mlp.up.w, mlp.gate.w, mlp.down.w, attn.q.w, attn.k.w, attn.v.w, attn.out.w)]


@cpu4
def test_rules_place_fsdp_and_tensor_parallel_as_one_device() -> None:
    """A Stacked GPT under jm.FSDP, jm.TP and jm.TP_VOCAB on a (data, fsdp, tp) mesh trains as on one device.

    The table and each block's up, gate, down, q, k, v and out weights are split as their names and the rules say. The
    FSDP state loads, and reshards with jm.specs, onto jm.TP bit for bit, as does a Hyperball state, whose norms keep
    axes of size 1. A name with no rule raises, as does a name with two placements.
    """
    major, minor, table = jax.P(None, "tp", "fsdp"), jax.P(None, "fsdp", "tp"), jax.P("fsdp", None)
    blocks = [major, major, minor, major, major, major, minor]
    placed = {
        "fsdp": (jm.FSDP, [table, *[jax.P(None, "fsdp", None)] * 7]),
        "tp": (jm.TP, [table, *blocks]),
        "tp_vocab": (jm.TP_VOCAB, [jax.P(("tp", "fsdp"), None), *blocks]),
    }
    with jax.set_mesh(mesh((1, 1))):
        want = train(jax.jit(functools.partial(init, stack=jm.Stacked))(), tokens())[0]
    curves, states = {}, {}
    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), tempfile.TemporaryDirectory() as d:
        for name, (rules, _) in placed.items():
            with jm.rules(rules):
                curves[name], states[name] = train(jax.jit(functools.partial(init, stack=jm.Stacked))(), tokens())
        ck = jm.Checkpoints(d, every=1)
        ck.save(STEPS, states["fsdp"], force=True)
        ck.close()
        with jm.rules(jm.TP):
            abstract = jax.eval_shape(functools.partial(init, stack=jm.Stacked))
        moved = (ck.load(abstract), jax.reshard(states["fsdp"], jm.specs(states["fsdp"], jm.TP)))
        hyperball = jax.jit(functools.partial(init, "hyperball", stack=jm.Stacked))()
        radii = jax.reshard(hyperball, jm.specs(hyperball, jm.TP)).state[0][1]
        assert jax.typeof(jm.Linear(4, 4, jax.random.key(0), axes=("embed", "hidden")).w.value).sharding.spec == jax.P(None, "fsdp")
        with jm.rules(jm.FSDP | {"mlp": "tp"}):
            assert jax.typeof(jm.Linear(4, 4, jax.random.key(0), axes=("embed", "mlp")).w.value).sharding.spec == jax.P("tp", "fsdp")
    for name, (_, specs) in placed.items():
        np.testing.assert_allclose(curves[name], want, rtol=0, atol=ATOL)
        assert weight_specs(states[name].model) == specs
    for state in moved:
        assert weight_specs(state.model) == placed["tp"][1]
        for a, b in zip(jax.tree.leaves(state), jax.tree.leaves(states["fsdp"])):
            np.testing.assert_array_equal(jax.device_get(a), jax.device_get(b))
    for a, b in zip(jax.tree.leaves(radii), jax.tree.leaves(hyperball.state[0][1])):
        np.testing.assert_array_equal(jax.device_get(a), jax.device_get(b))
    assert_learns(want)


def two_processes(directory: str, mode: str, count: int = 2) -> list[str]:
    """Run tests/two_process_job.py as count CPU processes of one jax.distributed job; their last lines of output."""
    with socket.socket() as s:
        s.bind(("localhost", 0))
        port = s.getsockname()[1]
    env = os.environ | {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=2", "JAX_CPU_COLLECTIVES_IMPLEMENTATION": "gloo"}
    job = os.path.join(os.path.dirname(__file__), "two_process_job.py")
    procs = [subprocess.Popen([sys.executable, job, str(i), str(port), directory, mode], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for i in range(count)]
    outs = [p.communicate(timeout=300) for p in procs]
    assert all(p.returncode == 0 for p in procs), [err[-2000:] for _, err in outs]
    return [out.strip().splitlines()[-1] if out.strip() else "" for out, _ in outs]


def test_two_processes_stop_and_resume() -> None:
    """Data-parallel training on two processes, stopped and resumed, matches the run that never stopped.

    Each process has its own data stream (advanced by a different amount per step), whose position it saves with
    jm.PerProcess. Stopped halfway, a fresh pair of processes resumes from their own positions. A SIGTERM to one process
    mid-run makes both save at the same later step and stop, and a fresh pair resumes from there. One process alone
    cannot read the pair's positions: the error names its missing file.
    """
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as straight, tempfile.TemporaryDirectory() as preempted:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            f_straight = pool.submit(lambda: [json.loads(line) for line in two_processes(straight, "straight")])
            f_resume = pool.submit(
                lambda: (
                    [json.loads(line) for line in two_processes(d, "first")],
                    [json.loads(line) for line in two_processes(d, "resume")],
                    json.loads(two_processes(d, "recount", count=1)[0]),
                )
            )
            f_preempt = pool.submit(
                lambda: (
                    [json.loads(line) for line in two_processes(preempted, "preempt")],
                    [json.loads(line) for line in two_processes(preempted, "resume")],
                )
            )
            want = f_straight.result()
            first, rest, recount = f_resume.result()
            stopped, after = f_preempt.result()
        assert want[0] == want[1]
        assert_learns(want[0], 0.1)
        assert len(stopped[0]) == len(stopped[1]) < len(want[0]) and os.listdir(preempted) == [str(len(stopped[0]))]
        assert "process_0-of-1.json is missing: the data was saved by another number of processes" in recount
        for process in range(2):
            np.testing.assert_allclose(first[process] + rest[process], want[0], rtol=1e-6)
            np.testing.assert_allclose(stopped[process] + after[process], want[0], rtol=1e-6)


KILLED_SAVE = """
import os, sys
import jax.numpy as jnp
import jaxmage as jm


class Killed(jm.PerProcess):
    async def save(self, directory):
        async def kill():
            await directory.await_creation()
            os._exit(1)

        return kill()


ckpt = jm.Checkpoints(sys.argv[1], every=1)
ckpt.save(1, {"w": jnp.zeros(4)}, force=True)
ckpt.orbax.wait()
ckpt.save(2, {"w": jnp.zeros(4)}, data=Killed(), force=True)
ckpt.orbax.wait()
"""


def test_checkpoint_folders() -> None:
    """Checkpoints names its folders by step_digits, and cleanup_tmp clears what a killed save left.

    With step_digits=6, a save at step 12 is the folder 000012, which a new Checkpoints finds as latest and loads. A
    process killed during a save (by its data, once the save's folder exists) leaves that save's tmp folder. Opened with cleanup_tmp=True, the run's latest is the
    last committed step, and the folder is gone once the next save starts.
    """
    tree = {"w": jnp.arange(4.0)}
    abstract = {"w": jax.ShapeDtypeStruct((4,), jnp.float32, sharding=tree["w"].sharding)}

    with tempfile.TemporaryDirectory() as d:
        ck = jm.Checkpoints(d, every=1, step_digits=6)
        ck.save(12, tree, force=True)
        ck.close()
        reopened = jm.Checkpoints(d, every=1, step_digits=6)
        assert os.listdir(d) == ["000012"] and reopened.latest == 12
        np.testing.assert_array_equal(reopened.load(abstract)["w"], tree["w"])
        reopened.close()
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([sys.executable, "-c", KILLED_SAVE, d], env=os.environ | {"JAX_PLATFORMS": "cpu"}, check=False, capture_output=True)
        left = sorted(os.listdir(d))
        ck = jm.Checkpoints(d, every=1, cleanup_tmp=True)
        latest = ck.latest
        ck.save(3, tree, force=True)
        ck.close()
        assert left == ["1", "2.orbax-checkpoint-tmp"] and latest == 1 and sorted(os.listdir(d)) == ["3"]


def test_checkpoints_saved_with_keep_stay_for_good() -> None:
    """A save with keep=True stays for good, also in a job that opens the run again, and saves off the interval.

    Of the steps 1 to 10 saved with max_to_keep=2, with keep=True at 3 and 7, the folders 3, 7, 9 and 10 are left. A
    new Checkpoints on the run saves 11 and 12, and 3 and 7 are still there. A third, with every=None, saves nothing at
    13, saves 14 with keep=True and 15 with force=True. The metadata of step 3 is the dict it was saved with.
    """
    tree = {"w": jnp.arange(4.0)}
    with tempfile.TemporaryDirectory() as d:
        ck = jm.Checkpoints(d, every=1, max_to_keep=2)
        for step in range(1, 11):
            ck.save(step, tree, metadata={"epoch": step}, keep=step in (3, 7))
        ck.close()
        first = sorted(os.listdir(d), key=int)
        ck = jm.Checkpoints(d, every=1, max_to_keep=2)
        for step in (11, 12):
            ck.save(step, tree)
        ck.close()
        second = sorted(os.listdir(d), key=int)
        ck = jm.Checkpoints(d, every=None, max_to_keep=2)
        ck.save(13, tree)
        ck.save(14, tree, keep=True)
        ck.save(15, tree, force=True)
        epoch = ck.metadata(3)
        ck.close()
        third = sorted(os.listdir(d), key=int)
    assert (first, second, third, epoch) == (["3", "7", "9", "10"], ["3", "7", "11", "12"], ["3", "7", "14", "15"], {"epoch": 3})


class Square(jm.Module):
    """One 4 x 4 weight of ones."""

    w: jm.Param

    def __init__(self) -> None:
        self.w = jm.Param(jnp.ones((4, 4)))


def hyperball_state() -> jm.Optimizer:
    return jm.Optimizer(Square(), jm.Hyperball(jm.Muon(jm.wsd(peak=1e-2, warmup=1, steps=10, decay=2), wrt=jm.Param)))


@cpu4
def test_checkpoints_save_and_load_a_hyperball_state() -> None:
    """A state with a Hyperball rule saves and loads back: the rule is a Hyperball, and the radii are those saved.

    A step compiled for a state made by another call takes the loaded state, as the rules are pytree nodes (as static
    fields, a rule would compare by identity, and the step would reject it).
    """
    with jax.set_mesh(mesh()), tempfile.TemporaryDirectory() as d:
        opt = jax.jit(hyperball_state)()
        ck = jm.Checkpoints(d, every=1)
        ck.save(1, opt, force=True)
        ck.close()
        ck = jm.Checkpoints(d, every=1)
        loaded = ck.load(jax.eval_shape(hyperball_state), step=1)
        ck.close()
        compiled = jax.jit(lambda opt: opt.update(jax.tree.map(jnp.ones_like, opt.model))).lower(hyperball_state()).compile()
        stepped = compiled(loaded)
    assert type(loaded.rules[0]) is jm.Hyperball and type(loaded.rules[0].rule) is jm.Muon
    np.testing.assert_array_equal(loaded.state[0][1].w.value, opt.state[0][1].w.value)
    np.testing.assert_array_equal(loaded.model.w.value, opt.model.w.value)
    assert int(stepped.step) == 1


@jax.jit(donate_argnums=0)
def accumulated_step(opt: jm.Optimizer, tokens: jax.Array) -> tuple[jm.Optimizer, jax.Array]:
    value, grads = jm.accumulate(lambda m, t: jax.value_and_grad(sparse)(m, t[:, :-1], t[:, 1:]), 2, weight=lambda t: jnp.sum(t[:, 1:] >= VOCAB // 4))(opt.model, tokens)
    return opt.update(opt.clip(grads, 1.0)), value


@cpu4
def test_accumulated_training_matches_full_batch() -> None:
    """jm.accumulate over 2 microbatches, weighted by their label counts, trains as the full batch does.

    Each microbatch has a different number of labels; weighting by them gives the batch mean. Every label of batch 4 is
    below VOCAB // 4, and of batch 5's first microbatch (its even rows), so sparse ignores them. Each device's 2 rows
    cannot make 4 microbatches, which raises.
    """
    with jax.set_mesh(mesh()):
        rows = [np.array(b) for b in tokens()]
        rows[4][:], rows[5][::2] = 0, 0
        batches = [jm.global_array(t) for t in rows]
        want = train(jax.jit(init)(), batches, sparse)[0]
        opt, got = jax.jit(init)(), []
        for batch in batches:
            opt, value = accumulated_step(opt, batch)
            got.append(value)
        with pytest.raises(ValueError, match="does not evenly divide"):
            jm.accumulate(jax.value_and_grad(lambda m, t: sparse(m, t[:, :-1], t[:, 1:])), 4)(opt.model, batches[0])
    assert want[4] == 0.0 and np.all(np.isfinite(got))
    assert_learns(want)
    np.testing.assert_allclose(np.asarray(got), want, rtol=0, atol=ATOL)


def optax_rules(name: str) -> tuple[tuple[jm.Rule | jm.Hyperball, ...], optax.GradientTransformation]:
    """jaxmage's rules for name and the optax transformation they should match, written from optax's own parts.

    Muon is optax's scale_by_muon (EMA momentum, Nesterov, bias-corrected: jaxmage's bias_correction=True) over the
    stacked block matrices, with its eps set to newton_schulz's, then optax's shape scale (the width scale
    sqrt(max(1, fan_out / fan_in)), or consistent RMS: rms * sqrt(max(fan_in, fan_out))), decoupled weight decay
    and the learning rate; the rest go to optax.adamw through optax.partition, labelled by path.
    """
    sgd_lr, adam_lr = jm.warmup_cosine(peak=0.3, warmup=4, steps=STEPS), jm.warmup_cosine(peak=3e-2, warmup=4, steps=STEPS)
    sgd_lr_o, adam_lr_o = (optax.warmup_cosine_decay_schedule(0.0, peak, 4, STEPS, 0.0) for peak in (0.3, 3e-2))

    def sgd(nesterov: bool) -> optax.GradientTransformation:
        return optax.chain(optax.trace(0.9, nesterov=nesterov), optax.add_decayed_weights(0.01), optax.scale_by_learning_rate(sgd_lr_o))

    def muon(shape_scale: Callable[[int, int], float]) -> optax.GradientTransformation:
        dims = functools.partial(jax.tree.map, lambda _: optax.contrib.MuonDimensionNumbers(reduction_axis=2, output_axis=1))

        def scale(u: jax.typing.ArrayLike, _: object) -> jax.Array:
            u = jnp.asarray(u)
            return u * shape_scale(u.shape[-1], u.shape[-2])

        def labels(weights: dict[str, jax.Array]) -> dict[str, str]:
            return {k: "muon" if re.fullmatch("blocks/.*/w/value", k) else "adam" for k in weights}

        matrices = optax.chain(
            optax.contrib.scale_by_muon(eps=1e-7, weight_dimension_numbers=dims), optax.stateless_with_tree_map(scale), optax.add_decayed_weights(0.05), optax.scale_by_learning_rate(0.02)
        )
        return optax.partition({"muon": matrices, "adam": optax.adamw(adam_lr_o, weight_decay=0.1)}, labels)

    adamw = jm.AdamW(adam_lr, wd=0.1, wrt=jm.Param)
    muon_rule = functools.partial(jm.Muon, jm.constant(0.02), wd=0.05, wrt="blocks/.*/w", bias_correction=True)
    width = muon(lambda fan_in, fan_out: math.sqrt(max(1.0, fan_out / fan_in)))
    rms = muon(lambda fan_in, fan_out: 0.2 * math.sqrt(max(fan_in, fan_out)))
    rules: dict[str, tuple[tuple[jm.Rule | jm.Hyperball, ...], optax.GradientTransformation]] = {
        "sgd": ((jm.SGD(sgd_lr, momentum=0.9, wd=0.01, wrt=jm.Param),), sgd(False)),
        "sgd_nesterov": ((jm.SGD(sgd_lr, momentum=0.9, nesterov=True, wd=0.01, wrt=jm.Param),), sgd(True)),
        "adamw": ((adamw,), optax.adamw(adam_lr_o, weight_decay=0.1)),
        "muon_float32": ((muon_rule(), adamw), width),
        "muon_bfloat16": ((muon_rule(dtype=jnp.bfloat16), adamw), width),
        "muon_consistent_rms": ((muon_rule(lr_scale=jm.ConsistentRMS(0.2)), adamw), rms),
    }
    return rules[name]


def train_optax(tx: optax.GradientTransformation, batches: list[jax.Array]) -> tuple[np.ndarray, list[jax.Array]]:
    """Trains the GPT's weights with optax on one device, clipping as train_step does.

    Every weight is replicated, since optax's Newton-Schulz does not take split weights. The weights are a dict by path
    ("blocks/attn/out/w/value"), rebuilt into the GPT for the loss.

    Returns:
        The losses and the final weights in the GPT's leaf order.
    """
    paths, treedef = jax.tree.flatten_with_path(jax.jit(lambda: jax.tree.map(lambda x: jax.reshard(x, jax.P()), GPT(jax.random.key(0))))())
    keys = [jax.tree_util.keystr(p, simple=True, separator="/") for p, _ in paths]
    weights: dict[str, jax.Array] = {k: x for k, (_, x) in zip(keys, paths, strict=True)}

    def loss(weights: dict[str, jax.Array], batch: jax.Array) -> jax.Array:
        return fused(treedef.unflatten(weights[k] for k in keys), batch[:, :-1], batch[:, 1:])

    tx = optax.chain(optax.clip_by_global_norm(1.0), tx)

    @jax.jit
    def step(weights: dict[str, jax.Array], state: optax.OptState, batch: jax.Array) -> tuple[dict[str, jax.Array], optax.OptState, jax.Array]:
        value, grads = jax.value_and_grad(loss)(weights, batch)
        updates, state = tx.update(grads, state, weights)
        return jax.tree.map(lambda w, u: (w + u).astype(w.dtype), weights, updates), state, value

    state, losses = tx.init(weights), []
    for batch in batches:
        weights, state, value = step(weights, state, batch)
        losses.append(value)
    return np.asarray(losses), [weights[k] for k in keys]


@functools.cache
def _optax_reference(key: str) -> tuple[np.ndarray, list[np.ndarray]]:
    """Cached 1-device optax reference so muon_float32 and muon_bfloat16 reuse the same run."""
    _, tx = optax_rules("muon_float32" if key == "muon_width" else key)
    with jax.set_mesh(mesh((1, 1))), jm.rules(jm.REPLICATED):
        want, reference = train_optax(tx, tokens())
        return want, jax.device_get(reference)


@cpu4
@pytest.mark.parametrize("name", ["sgd", "sgd_nesterov", "adamw", "muon_float32", "muon_bfloat16", "muon_consistent_rms"])
def test_optimizer_matches_optax(name: str) -> None:
    """Each rule, trained sharded over (2, 2), matches optax on one device.

    The losses and every weight agree to float32 rounding, and with Muon's bfloat16 Newton-Schulz (against optax's
    float32) to bfloat16 rounding, a couple of its ulps (2**-8) of each weight's scale.
    """
    rules, _ = optax_rules(name)
    want, reference = _optax_reference("muon_width" if name in ("muon_float32", "muon_bfloat16") else name)
    with jax.set_mesh(mesh()):
        got, opt = train(jax.jit(lambda: jm.Optimizer(GPT(jax.random.key(0)), *rules))(), tokens())
        weights = jax.device_get(jax.tree.leaves(opt.model))
    loss_tol, weight_tol = (5e-3, 2e-2) if name == "muon_bfloat16" else (1e-5, 1e-4)
    assert_learns(want, window=4)
    np.testing.assert_allclose(got, want, rtol=0, atol=loss_tol)
    for w, ref in zip(weights, reference, strict=True):
        np.testing.assert_allclose(w, ref, rtol=0, atol=weight_tol * np.max(np.abs(ref)))


@cpu4
def test_state_made_again_runs_on_the_step_compiled_ahead() -> None:
    """A train state built in a second trace runs on the step compiled ahead of time for the first.

    The state is Muon's with lr_scale=jm.ConsistentRMS(0.2), built by a helper wrapped once for jax.eval_shape, to
    compile the step ahead of time, and once for jax.jit, as separate call sites do. The compiled step takes the second
    and trains as the jitted step does. With a lambda made in the helper, each trace makes its own, so the states differ
    and the compiled step rejects the second.
    """

    def made(lr_scale: Callable[[], Callable[[int, int], float]]) -> Callable[[], jm.Optimizer[GPT]]:
        def init() -> jm.Optimizer[GPT]:
            return jm.Optimizer(GPT(jax.random.key(0)), jm.Muon(jm.constant(0.02), wrt="blocks/.*/w", lr_scale=lr_scale()), jm.AdamW(jm.constant(3e-3), wrt=jm.Param))

        return init

    rms = functools.partial(jm.ConsistentRMS, 0.2)

    def by_lambda() -> Callable[[int, int], float]:
        return lambda fan_in, fan_out: 0.2 * max(fan_in, fan_out) ** 0.5

    with jax.set_mesh(mesh()):
        batches = tokens()
        compiled = train_step.lower(jax.eval_shape(made(rms)), batches[0]).compile()
        opt, got = jax.jit(made(rms))(), []
        for batch in batches:
            opt, loss = compiled(opt, batch)
            got.append(loss)
        want = train(jax.jit(made(rms))(), batches)[0]
        stale = train_step.lower(jax.eval_shape(made(by_lambda)), batches[0]).compile()
        with pytest.raises(TypeError, match="pytree"):
            stale(jax.jit(made(by_lambda))(), batches[0])
    assert_learns(want, window=4)
    np.testing.assert_array_equal(np.asarray(got), want)


def norms(opt: jm.Optimizer, where: jm.Filter) -> np.ndarray:
    """The norm of each Param that where picks, one per layer of a leading "layers" axis."""
    leaves = jax.tree.leaves(jm.split(opt.model, where)[0], is_leaf=lambda x: isinstance(x, jm.Variable))
    parts = []
    for w in leaves:
        a = np.asarray(jax.device_get(w.value), np.float32)
        lead = next((i for i, ax in enumerate(w.axes) if ax != "layers"), len(w.axes))
        parts.append(np.ravel(np.sqrt(np.sum(a * a, axis=tuple(range(lead, a.ndim))))))
    return np.concatenate(parts)


@cpu4
@pytest.mark.parametrize("rule", ["sgd", "muon", "muon_bias_corrected", "hyperball", "hyperball_adamw"])
def test_optimizer_sharded_matches_one_device(rule: str) -> None:
    """Each optimizer rule trains on (2, 2) and (1, 4) meshes as on one device.

    On (1, 4), 4 devices split each weight: Muon pads the 2 layers' matrices to 4, one whole matrix for each device.
    Muon's iterations run in float32 here, as bfloat16 ones turn the meshes' different sums into differences of 1e-3.
    hyperball_adamw also trains the final norm's scale vector; Hyperball keeps the norm of every matrix and vector it
    trains. (Hyperball over the tied embedding would hold the logits' scale down.)
    """
    curves, where = {}, {"hyperball": "blocks/.*/w", "hyperball_adamw": "blocks/.*/w|norm/scale"}.get(rule, jm.Param)
    for shape in ((1, 1), (2, 2), (1, 4)):
        with jax.set_mesh(mesh(shape)):
            opt = jax.jit(functools.partial(init, rule))()
            start = norms(opt, where)
            curves[shape], opt = train(opt, tokens())
        if rule.startswith("hyperball"):
            np.testing.assert_allclose(norms(opt, where), start, rtol=1e-5)
            with jax.set_mesh(mesh()), pytest.raises(ValueError, match="weight decay"):
                jm.Optimizer(GPT(jax.random.key(0)), jm.Hyperball(jm.AdamW(jm.constant(1e-3), wd=0.1, wrt=jm.Param)))
    assert_learns(curves[(1, 1)])
    for shape in ((2, 2), (1, 4)):
        np.testing.assert_allclose(curves[shape], curves[(1, 1)], rtol=0, atol=ATOL)


@jm.schedule
def listed(xp: types.ModuleType, step: jm.optim.Count, *, values: tuple[float, ...]) -> jm.optim.Scalar:
    """Returns values[step]."""
    return xp.asarray(values, xp.float32)[step]


def scheduled(rule: str, lr: jm.Schedule) -> jm.Optimizer:
    """A fresh train state whose rules all read lr."""
    rules = {
        "adamw": (jm.AdamW(lr, wd=0.01, wrt=jm.Param),),
        "muon_bias_corrected": (jm.Muon(lr, wrt="blocks/.*/w", bias_correction=True), jm.AdamW(lr, wrt=jm.Param)),
        "hyperball_adamw": (jm.Hyperball(jm.AdamW(lr, wrt="blocks/.*/w|norm/scale")), jm.AdamW(lr, wrt=jm.Param)),
    }[rule]
    return jm.Optimizer(GPT(jax.random.key(0)), *rules)


@jax.jit(donate_argnums=0)
def positioned_step(opt: jm.Optimizer, batch: jax.Array, position: jax.Array) -> tuple[jm.Optimizer, jax.Array]:
    value, grads = jax.value_and_grad(fused)(opt.model, batch[:, :-1], batch[:, 1:])
    return opt.update(opt.clip(grads, 1.0), position=position), value


@functools.cache
def _position_reference(rule: str) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Cached reference run for test_position_sets_the_learning_rate_and_the_step_the_bias_correction."""
    lr = jm.linear(start=2**-5, end=2**-8, steps=2**12)
    seen = np.cumsum(np.random.default_rng(0).integers(1, 2**13 // STEPS, STEPS))
    assert seen[STEPS // 2] < 2**12 < seen[-1] and np.any(seen != seen[0] * np.arange(1, STEPS + 1))
    with jax.set_mesh(mesh()):
        want, reference = train(jax.jit(scheduled, static_argnums=(0, 1))(rule, listed(values=tuple(float(lr.np(p)) for p in seen))), tokens())
        return seen, want, jax.device_get(jax.tree.leaves(reference))


@cpu4
@pytest.mark.parametrize("rule", ["adamw", "muon_bias_corrected", "hyperball_adamw"])
@pytest.mark.parametrize("dtype", [jnp.int32, jnp.float32])
def test_position_sets_the_learning_rate_and_the_step_the_bias_correction(rule: str, dtype: Any) -> None:
    """A run that gives update the tokens seen as position trains bit for bit as one whose schedule lists those rates by step.

    The schedule is a line over 4096 tokens, between powers of 2, so numpy and the compiled step give each rate with no
    rounding. The count of tokens per step varies, so the position is no multiple of the step. The reference
    run reads listed(values)[step] with no position, where values[i] is the line at the tokens seen at step i: equal
    losses, weights and rule states show that the rate is the schedule at position and that the bias correction of
    AdamW and Muon keeps the step. The position is traced, as an int32 or a float32, so the step compiled ahead of time
    for the first position takes each of them.
    """
    lr = jm.linear(start=2**-5, end=2**-8, steps=2**12)
    seen, want, reference_leaves = _position_reference(rule)
    with jax.set_mesh(mesh()):
        batches = tokens()
        opt, got = jax.jit(scheduled, static_argnums=(0, 1))(rule, lr), []
        compiled = positioned_step.lower(opt, batches[0], dtype(seen[0])).compile()
        for batch, p in zip(batches, seen, strict=True):
            opt, loss = compiled(opt, batch, dtype(p))
            got.append(loss)
        got, leaves = np.asarray(got), jax.device_get(jax.tree.leaves(opt))
    assert_learns(want)
    np.testing.assert_array_equal(got, want)
    for leaf, ref in zip(leaves, reference_leaves, strict=True):
        np.testing.assert_array_equal(leaf, ref)


def byte_tokens() -> list[jax.Array]:
    return [b.astype(jnp.uint8) for b in tokens()]


def long_tokens() -> list[jax.Array]:
    """Returns 8 batches of rows of 128 tokens, the least that Splash's tiles take."""
    return tokens(8, 128)


def halved_tokens() -> list[jax.Array]:
    """Returns each row of tokens() as two rows of half its tokens, as packed sees it."""
    half = SEQ // 2
    return [jm.global_array(np.concatenate([t[:, : half + 1], t[:, half:]])) for t in map(np.asarray, tokens())]


def with_kernel(impl: jm.attention.Kernel, attn: type[jm.Attention] = jm.Attention) -> Callable[[], jm.Optimizer]:
    """Returns init with the attention class attn on the kernel impl."""
    return functools.partial(init, attn=functools.partial(attn, impl=impl))


class Run(NamedTuple):
    """A training run of the test GPT: what makes its state, its loss, what makes its batches, and its mesh's shape."""

    state: Callable[[], jm.Optimizer] = init
    loss: Loss = fused
    data: Callable[[], list[jax.Array]] = tokens
    shape: tuple[int, int] = (2, 2)


@functools.cache
def trained(case: Run) -> tuple[np.ndarray, jm.Optimizer]:
    """Returns the losses and the last state of case, kept so that the cases with one reference train it once."""
    with jax.set_mesh(mesh(case.shape)):
        return train(jax.jit(case.state)(), case.data(), case.loss)


GQA = functools.partial(init, attn=functools.partial(jm.Attention, qk_norm=jm.RMSNorm, bias=True), kv_heads=2)
CASES = [
    pytest.param(Run(loss=fused, shape=(1, 1)), Run(loss=plain, shape=(1, 1)), ATOL, id="fused-loss-as-plain-jax-on-1-device"),
    pytest.param(Run(loss=chunked, shape=(1, 1)), Run(loss=plain, shape=(1, 1)), ATOL, id="chunked-loss-as-plain-jax-on-1-device"),
    pytest.param(Run(loss=dense, shape=(1, 1)), Run(loss=plain, shape=(1, 1)), ATOL, id="dense-loss-as-plain-jax-on-1-device"),
    pytest.param(Run(loss=fused), Run(loss=plain), ATOL, id="fused-loss-as-plain-jax"),
    pytest.param(Run(loss=chunked), Run(loss=plain), ATOL, id="chunked-loss-as-plain-jax"),
    pytest.param(Run(loss=dense), Run(loss=plain), ATOL, id="dense-loss-as-plain-jax"),
    pytest.param(Run(loss=ignored), Run(loss=unmasked), ATOL, id="ignored-labels-as-mask"),
    pytest.param(Run(data=byte_tokens), Run(), ATOL, id="uint8-tokens-as-int32"),
    pytest.param(Run(GQA, masked), Run(GQA), ATOL, id="attention-mask-as-causal"),
    pytest.param(Run(loss=packed), Run(data=halved_tokens), ATOL, id="packed-rows-as-unpacked"),
    pytest.param(Run(functools.partial(init, attn=SegmentedKV), packed), Run(loss=packed), ATOL, id="cross-attention-segments-as-self-attention"),
    pytest.param(Run(with_kernel(Causal())), Run(), ATOL, id="custom-kernel-as-xla"),
    pytest.param(Run(with_kernel(HeadMajor())), Run(), ATOL, id="head-major-kernel-as-xla"),
    pytest.param(Run(with_kernel(jm.attention.Splash(interpret=True)), data=long_tokens), Run(data=long_tokens), ATOL, id="splash-as-xla"),
    pytest.param(
        Run(functools.partial(init, attn=functools.partial(jm.Attention, impl=jm.attention.Splash(interpret=True)), kv_heads=2, head_dim=128), data=long_tokens),
        Run(functools.partial(init, kv_heads=2, head_dim=128), data=long_tokens),
        ATOL,
        id="splash-gqa-head-dim-128-as-xla",
    ),
    pytest.param(
        Run(functools.partial(init, attn=functools.partial(jm.Attention, impl=jm.attention.Splash(interpret=True)), kv_heads=2), data=long_tokens, shape=(1, 4)),
        Run(functools.partial(init, kv_heads=2), data=long_tokens, shape=(1, 4)),
        ATOL,
        id="splash-gqa-on-4-fsdp-shards-as-xla",
    ),
    pytest.param(Run(functools.partial(init, attn=ReshardedKV)), Run(), ATOL, id="resharded-kv-as-self-attention"),
    pytest.param(Run(with_kernel(HeadMajor(), ReshardedKV)), Run(), ATOL, id="head-major-resharded-kv-as-self-attention"),
    pytest.param(Run(functools.partial(init, dtype=jnp.bfloat16)), Run(), 0.05, id="bfloat16-tracks-float32"),
    pytest.param(Run(functools.partial(init, dim=64)), Run(functools.partial(init, dim=64, head_dim=16)), 0.0, id="default-head-dim-as-dim-over-heads"),
]


@cpu4
@pytest.mark.parametrize(("variant", "reference", "atol"), CASES)
def test_trains_as_reference(variant: Run, reference: Run, atol: float) -> None:
    """A variant of the loss, data, attention, dtype or head_dim trains as its reference, with float32 weights."""
    (got, opt), want = trained(variant), trained(reference)[0]
    assert {a.dtype for a in jax.tree.leaves(opt.model)} == {jnp.dtype(jnp.float32)}
    assert_learns(got)
    np.testing.assert_allclose(got, want, rtol=0, atol=atol)


@cpu4
def test_head_dim_sharded_matches_one_device() -> None:
    """Heads of 16 dims rather than DIM // HEADS = 8, and 2 kv heads, train sharded as on one device.

    count gives the analytic number of parameters (of an Optimizer, it would count AdamW's Param-shaped state too).
    """
    curves = {}
    for shape in ((1, 1), (2, 2), (1, 4)):
        with jax.set_mesh(mesh(shape)):
            curves[shape], opt = train(jax.jit(functools.partial(init, kv_heads=2, head_dim=16))(), tokens())
    block = 2 * DIM + DIM * (HEADS + 2 * 2) * 16 + HEADS * 16 * DIM + 12 * DIM * DIM
    assert jm.count(opt.model) == VOCAB * DIM + DIM + DEPTH * block and jm.count(opt) == 3 * jm.count(opt.model)
    assert_learns(curves[(1, 1)])
    for shape in ((2, 2), (1, 4)):
        np.testing.assert_allclose(curves[shape], curves[(1, 1)], rtol=0, atol=ATOL)


class DropLayer(jm.Module):
    """x + dropout(tanh(x w + b)), for test_dropout_keys."""

    lin: jm.Linear
    drop: jm.Dropout

    def __init__(self, key: jax.Array) -> None:
        self.lin, self.drop = jm.Linear(DIM, DIM, key, axes=("embed", "mlp")), jm.Dropout(0.3)

    def __call__(self, x: jax.Array, key: jax.Array) -> jax.Array:
        return x + self.drop(jnp.tanh(self.lin(x)), key)


def train_dropout(mode: Literal["stacked", "loop", "accumulated", "by_hand"]) -> np.ndarray:
    """Fits a random linear map with a Stacked of 3 DropLayers, each step's key made from opt.step.

    Args:
        mode: How the step's key reaches the layers and the microbatches. "stacked": Stacked, from the step's key.
            "loop": a loop over the layers, with the key split one per layer. "accumulated": jm.accumulate over 2
            microbatches, from the step's key. "by_hand": 2 microbatches, with jax.random.fold_in(key, i) for
            microbatch i.

    Returns:
        The loss of each step.
    """
    r = np.random.default_rng(0)
    x, true = r.standard_normal((STEPS, 32, DIM)).astype(np.float32), jnp.asarray(r.standard_normal((DIM, DIM)), jnp.float32)

    def forward(m: jm.Stacked, xs: jax.Array, key: jax.Array) -> jax.Array:
        if mode != "loop":
            return m(xs, key=key)
        for i, k in enumerate(jax.random.split(key, m.n)):
            xs = jax.tree.map(lambda a: a[i], m.layers)(xs, k)
        return xs

    def loss(m: jm.Stacked, xs: jax.Array, key: jax.Array) -> jax.Array:
        return jnp.mean(jnp.square(forward(m, xs, key) - xs @ true))

    def state() -> jm.Optimizer:
        return jm.Optimizer(jm.Stacked(DropLayer, 3, jax.random.key(0)), jm.AdamW(jm.constant(3e-2), wrt=jm.Param))

    @jax.jit
    def step(opt: jm.Optimizer, xs: jax.Array) -> tuple[jm.Optimizer, jax.Array]:
        key = jax.random.fold_in(jax.random.key(1), opt.step)
        if mode == "accumulated":
            value, grads = jm.accumulate(jax.value_and_grad(loss), 2)(opt.model, xs, key)
        elif mode == "by_hand":
            micro = jnp.moveaxis(xs.reshape(-1, 2, DIM), 1, 0)
            parts = [jax.value_and_grad(loss)(opt.model, micro[i], jax.random.fold_in(key, i)) for i in range(2)]
            value, grads = jax.tree.map(lambda a, b: (a + b) / 2, *parts)
        else:
            value, grads = jax.value_and_grad(loss)(opt.model, xs, key)
        return opt.update(grads), value

    opt, losses = jax.jit(state)(), []
    for xs in x:
        opt, value = step(opt, jm.global_array(xs))
        losses.append(float(value))
    return np.asarray(losses)


@cpu4
def test_dropout_keys() -> None:
    """A dropout model in a Stacked or under jm.accumulate, given each step's key, trains as with keys given by hand.

    Stacked trains as a loop over its layers with the key split one per layer. Gradient accumulation trains as two
    microbatches by hand with a key each.
    """
    with jax.set_mesh(mesh()):
        curves = {mode: train_dropout(mode) for mode in ("stacked", "loop", "accumulated", "by_hand")}
    assert_learns(curves["loop"], window=4)
    assert_learns(curves["by_hand"], window=4)
    np.testing.assert_allclose(curves["stacked"], curves["loop"], rtol=1e-5)
    np.testing.assert_allclose(curves["accumulated"], curves["by_hand"], rtol=1e-5)


def temp_bytes(state: Callable[[], jm.Optimizer]) -> int:
    """Returns the temporary memory of the train step compiled for state and 64 rows of 4 * SEQ tokens."""
    batch = jax.ShapeDtypeStruct((64, 4 * SEQ + 1), jnp.int32, sharding=jax.P(("data", "fsdp")))
    memory = train_step.lower(jax.eval_shape(state), batch).compile().memory_analysis()
    assert memory is not None
    return memory.temp_size_in_bytes


@cpu4
def test_stacked_matches_manual_scan() -> None:
    """jm.Stacked trains as GPT's own vmap and scan, rolled and unrolled, and its remat saves memory in both.

    Rolled, with AdamW: without remat, keeping the outputs of the matmuls and of attention, and keeping nothing,
    which compiles a step (of a bigger batch) with less temporary memory than no remat. Unrolled with unroll=True,
    with Muon, after the rolled run in one process: jit caches compare True == 1, so the two differ in unroll alone,
    and the unrolled run compiles with fewer loops only since True is held as the trip count. Unrolled, remat still
    saves memory: with no loop around the recomputation, Stacked keeps the checkpoint's prevent_cse, so XLA does not
    merge it into the forward pass.
    """
    names = ("qkv", "context", "out_proj", "mlp_up", "mlp_gate", "mlp_down")
    batch = jax.ShapeDtypeStruct((BATCH, SEQ + 1), jnp.int32, sharding=jax.P(("data", "fsdp")))
    curves: dict[Any, np.ndarray] = {"manual": trained(Run())[0]}
    temp, scans, loops, unrolled_temp = {}, {}, {}, {}
    with jax.set_mesh(mesh()):
        for remat in (None, names, ()):
            state = functools.partial(init, stack=functools.partial(jm.Stacked, remat=remat))
            if remat in (None, ()):
                temp[remat] = temp_bytes(state)
            curves[remat], opt = train(jax.jit(state)(), tokens())
            assert isinstance(opt.model.blocks, jm.Stacked)
        for name, unroll in (("rolled", 1), ("unrolled", True)):
            state = functools.partial(init, "muon", stack=functools.partial(jm.Stacked, unroll=unroll))
            loops[name] = train_step.lower(jax.eval_shape(state), batch).as_text().count("stablehlo.while")
            scans[name] = train(jax.jit(state)(), tokens())[0]
        for remat in (None, ()):
            unrolled_temp[remat] = temp_bytes(functools.partial(init, stack=functools.partial(jm.Stacked, remat=remat, unroll=True)))
    assert_learns(curves["manual"])
    assert_learns(scans["rolled"])
    for got in curves.values():
        np.testing.assert_allclose(got, curves["manual"], rtol=0, atol=ATOL)
    np.testing.assert_allclose(scans["unrolled"], scans["rolled"], rtol=0, atol=ATOL)
    assert temp[()] < temp[None] and unrolled_temp[()] < 0.7 * unrolled_temp[None], (temp, unrolled_temp)
    assert loops["unrolled"] < loops["rolled"], loops


class Counted(jm.Module):
    """A Linear and an integer leaf, as a step counter, whose grad is a float0."""

    linear: jm.Linear
    seen: jax.Array


@cpu4
def test_accumulated_integer_leaves_and_counts_match_full_batch() -> None:
    """jm.accumulate over a model with an integer leaf and an int32 count as aux trains as the full batch does.

    The loss returns the count of close predictions as aux. Over 2 microbatches, the count is their mean.
    """
    r = np.random.default_rng(0)
    x, true = r.standard_normal((STEPS, 32, DIM)).astype(np.float32), r.standard_normal((DIM, 1)).astype(np.float32)

    def loss(m: Counted, xs: jax.Array, ys: jax.Array) -> tuple[jax.Array, jax.Array]:
        err = m.linear(xs) - ys
        return jnp.mean(jnp.square(err)), jnp.sum(jnp.abs(err) < 1.0).astype(jnp.int32)

    grad = jax.value_and_grad(loss, has_aux=True, allow_int=True)

    @jax.jit(static_argnums=3)
    def step(opt: jm.Optimizer, xs: jax.Array, ys: jax.Array, accumulated: bool) -> tuple[jm.Optimizer, jax.Array, jax.Array]:
        if accumulated:
            (value, count), grads = jm.accumulate(lambda m, b: grad(m, *b), 2)(opt.model, (xs, ys))
        else:
            (value, count), grads = grad(opt.model, xs, ys)
            count = count / 2
        return opt.update(grads), value, count

    curves = {}
    with jax.set_mesh(mesh()):
        for accumulated in (False, True):
            model = Counted(jm.Linear(DIM, 1, jax.random.key(0), dtype=jnp.float32, param_dtype=jnp.float32), jnp.zeros((), jnp.int32))
            opt, losses, counts = jax.jit(lambda m: jm.Optimizer(m, jm.AdamW(jm.constant(3e-2), wrt=jm.Param)))(model), [], []
            for xs in x:
                opt, value, count = step(opt, *jm.global_array((xs, xs @ true)), accumulated)
                losses.append(float(value))
                counts.append(float(count))
            curves[accumulated] = np.asarray(losses), np.asarray(counts)
    (want, want_counts), (got, got_counts) = curves[False], curves[True]
    assert_learns(want, window=4)
    assert want_counts[-1] > want_counts[0]
    np.testing.assert_allclose(got, want, rtol=1e-5)
    np.testing.assert_array_equal(got_counts, want_counts)


@cpu4
def test_finetune_from_checkpoint() -> None:
    """A Tagger fine-tunes from a pretrained GPT's checkpoint, which lacks its head: the head keeps its init."""
    with jax.set_mesh(mesh()), tempfile.TemporaryDirectory() as d:
        batches = tokens()
        ck = jm.Checkpoints(d, every=STEPS)
        pretrained = train(jax.jit(init)(), batches)[1]
        ck.save(STEPS, pretrained, force=True)
        fresh = jax.jit(lambda: Tagger(jax.random.key(1)))()
        assert ck.data() is None and ck.metadata() is None
        saved = ck.load({"model": jax.eval_shape(lambda: fresh)}, partial=True)["model"]
        assert isinstance(saved.head.w.value, jax.ShapeDtypeStruct) and isinstance(saved.head.b.value, jax.ShapeDtypeStruct)
        tagger = jax.tree.map(lambda s, m: m if isinstance(s, jax.ShapeDtypeStruct) else s, saved, fresh)
        ck.close()
        losses = train(jax.jit(lambda m: jm.Optimizer(m, jm.AdamW(jm.constant(1e-2), wrt=jm.Param)))(tagger), batches[:10], tag)[0]
    assert jnp.array_equal(tagger.blocks.attn.q.w.value, pretrained.model.blocks.attn.q.w.value)
    assert jnp.array_equal(tagger.head.w.value, fresh.head.w.value)
    assert_learns(losses, window=3)


@cpu4
def test_eval_job_reads_what_training_saved() -> None:
    """An eval job's Checkpoints, opened before training saves, sees every step after reload and loads each as saved."""
    with jax.set_mesh(mesh()), tempfile.TemporaryDirectory() as d:
        ck, reader = jm.Checkpoints(d, every=8, max_to_keep=STEPS), jm.Checkpoints(d, every=8)
        opt, losses, saved = jax.jit(init)(), [], {}
        for step, batch in enumerate(tokens(), 1):
            opt, loss = train_step(opt, batch, fused)
            losses.append(loss)
            if ck.orbax.should_save(step):
                ck.save(step, opt)
                saved[step] = jax.device_get(opt.model)
        ck.close()
        assert reader.orbax.latest is None
        reader.orbax.reload()
        assert sorted(map(int, os.listdir(d))) == list(saved)
        abstract = {"model": jax.eval_shape(init).model}
        for step, model in saved.items():
            for a, b in zip(jax.tree.leaves(reader.load(abstract, step=step, partial=True)["model"]), jax.tree.leaves(model)):
                np.testing.assert_array_equal(np.asarray(a), b)
        reader.close()
    assert_learns(losses, window=3)


class Record(jm.Sink):
    """A Sink that keeps the values it is given."""

    def __init__(self) -> None:
        self.logged: list[jm.Values] = []

    def log(self, step: int, values: jm.Values) -> None:
        self.logged.append(values)


@cpu4
def test_logger_records_training() -> None:
    record = Record()
    lr = jm.warmup_cosine(peak=3e-2, warmup=4, steps=STEPS)
    again = jm.warmup_cosine(steps=STEPS, warmup=4, peak=3e-2, end=0.0)
    assert lr == again and hash(lr) == hash(again) and lr is not again and jm.constant(0.1) == jm.constant(value=0.1)
    with jax.set_mesh(mesh()):
        opt, logger, losses = jax.jit(init)(), jm.Logger(record, should_log=jax.process_index() == 0, lr=lr), []
        for step, batch in enumerate(tokens(), 1):
            opt, loss = train_step(opt, batch)
            logger(step, {"loss": loss})
            losses.append(float(loss))
        logger.close()
    np.testing.assert_allclose([v["loss"] for v in record.logged], losses)
    assert_learns(losses)
    np.testing.assert_allclose([v["lr"] for v in record.logged], [float(lr.np(s)) for s in range(1, STEPS + 1)])


@cpu4
def test_logger_reads_its_schedules_at_the_position() -> None:
    """Given a position, as Optimizer.update takes it, the Logger logs each host schedule at it, and else at the step.

    The positions are int32 scalars on the devices, 100 tokens per step, Python ints and floats, and the last call
    gives none. A schedule that indexes a table by its position (listed) reads an int position as an int.
    """
    record, lr, table = Record(), jm.linear(start=1.0, end=0.0, steps=1000), listed(values=tuple(float(v) for v in range(1000)))
    positions = [jnp.int32(100), jnp.int32(200), 300, 400, 512.5]
    with jax.set_mesh(mesh()):
        logger = jm.Logger(record, should_log=True, lr=lr)
        for step, position in enumerate(positions[:4], 1):
            logger(step, {"loss": jnp.float32(step)}, position=position, row=table)
        logger(5, {"loss": jnp.float32(5.0)}, position=positions[4])
        logger(6, {"loss": jnp.float32(6.0)})
        logger.close()
    assert [v["lr"] for v in record.logged] == [float(lr.np(p)) for p in (100, 200, 300, 400, 512.5, 6)]
    assert [v["row"] for v in record.logged[:4]] == [100.0, 200.0, 300.0, 400.0] and "row" not in record.logged[4]


class Vision(jm.Module):
    """A conv split by its outputs, by CONV, then norms, an MLP and a pooling attention with whole weights."""

    conv: jm.Conv
    ln: jm.LayerNorm
    bn: jm.BatchNorm
    drop: jm.Dropout
    mlp: jm.MLP
    probe: jm.Param
    pool: jm.Attention
    head: jm.Linear = dataclasses.field(kw_only=True)

    def __init__(self, key: jax.Array) -> None:
        k1, k2, k3, k4, k5 = jax.random.split(key, 5)
        f32 = jnp.float32
        with jm.rules(CONV):
            self.conv = jm.Conv(1, 16, (3, 3), k1, dtype=f32, param_dtype=f32)
            self.mlp = jm.MLP(16, 32, k2, act=jax.nn.gelu, gated=True, dtype=f32, param_dtype=f32)
            self.pool = jm.Attention(16, k4, heads=2, kv_heads=2, head_dim=8, dtype=f32, param_dtype=f32)
        self.ln = jm.LayerNorm(16, dtype=f32, param_dtype=f32)
        self.bn = jm.BatchNorm(16, momentum=0.8, dtype=f32, param_dtype=f32)
        self.drop = jm.Dropout(0.1)
        self.probe = jm.Param(0.02 * jax.random.normal(k3, (1, 1, 16)))
        self.head = jm.Linear(16, 4, k5, dtype=f32, param_dtype=f32)

    def __call__(self, images: jax.Array, key: jax.Array) -> tuple[jax.Array, "Vision"]:
        x, bn = self.bn(self.ln(self.conv(images)))
        x = self.drop(x, key)
        tokens = (x + self.mlp(x)).reshape(x.shape[0], -1, x.shape[-1])
        pooled = self.pooled(self.probe.value + jnp.zeros_like(tokens[:, :1]), tokens)
        return self.head(pooled[:, 0]), self.replace(bn=bn)

    def pooled(self, probe: jax.Array, tokens: jax.Array) -> jax.Array:
        return self.pool(probe, tokens, is_causal=False)


def half_pooled(key: jax.Array) -> "HalfPooled":
    """HalfPooled(key), made by Vision's __init__, which type checkers do not know a subclass without one keeps."""
    cls: Any = HalfPooled
    return cls(key)


class HalfPooled(Vision):
    """Vision whose probe sees only the second half of the patches, by segment ids or by a mask.

    The segment ids are the probe's and the patches'; the mask applies if not by_segments. The subclass adds a field
    with a default, which Vision's __init__ leaves unset, as replace, train and jax's unflatten must handle.
    """

    by_segments: bool = jax.tree.static(default=True)

    def pooled(self, probe: jax.Array, tokens: jax.Array) -> jax.Array:
        later = jnp.arange(tokens.shape[1]) >= tokens.shape[1] // 2
        if not self.by_segments:
            return self.pool(probe, tokens, mask=later[None, None, None], is_causal=False)
        ids = jnp.ones(probe.shape[:2], jnp.int32), jnp.broadcast_to(later, tokens.shape[:2]).astype(jnp.int32)
        return self.pool(probe, tokens, segment_ids=ids, is_causal=False)


def plain_sigmoid(logits: jax.Array, labels: jax.Array) -> jax.Array:
    return jnp.mean(jnp.sum(-labels * jax.nn.log_sigmoid(logits) - (1 - labels) * jax.nn.log_sigmoid(-logits), axis=-1))


@jax.jit(donate_argnums=0, static_argnums=4)
def vision_step(opt: jm.Optimizer, x: jax.Array, y: jax.Array, key: jax.Array, loss: Callable[..., jax.Array]) -> Any:
    def f(m: Vision) -> tuple[jax.Array, Vision]:
        logits, m = m(x, key)
        return loss(logits, y), m

    (value, model), grads = jax.value_and_grad(f, has_aux=True)(opt.model)
    return opt.update(grads, model), value


def images() -> list[tuple[jax.Array, jax.Array]]:
    """Images holding up to 4 of 4 patterns plus noise, labelled with which."""
    r = np.random.default_rng(0)
    patterns = r.standard_normal((4, 8, 8, 1))
    labels = (r.random((STEPS, 32, 4)) < 0.5).astype(np.float32)
    images = (np.einsum("tbk,khwc->tbhwc", labels, patterns) + 0.3 * r.standard_normal((STEPS, 32, 8, 8, 1))).astype(np.float32)
    return [jm.global_array(b) for b in zip(images, labels)]


def train_vision(model: Callable[[], Vision], loss: Callable[..., jax.Array], rule: jm.Rule = jm.AdamW(jm.constant(1e-2), wrt=jm.Param)) -> tuple[np.ndarray, jm.Optimizer]:
    opt, values = jax.jit(lambda: jm.Optimizer(model(), rule))(), []
    for i, (x, y) in enumerate(images()):
        opt, value = vision_step(opt, x, y, jax.random.key(i), loss)
        values.append(value)
    return np.asarray(values), opt


@cpu4
def test_vision_matches_plain_jax() -> None:
    """Vision trains on jm.sigmoid_cross_entropy as on plain jax, and HalfPooled's segment ids train as its mask.

    A learned query pools the image by attending to its patches (cross-attention). BatchNorm's statistics come back
    through Optimizer.update(grads, model). train(False) makes the model deterministic. HalfPooled's probe, kept to
    half the patches by segment ids, trains as by the same mask from one init; both differ from Vision's, whose probe
    sees every patch. A HalfPooled just made, whose field is still the class default, runs (its call replaces bn) and
    switches to eval; so does the trained one.
    """
    with jax.set_mesh(mesh()):
        x = images()[0][0]
        fused_loss = train_vision(lambda: Vision(jax.random.key(0)), jm.sigmoid_cross_entropy)[0]
        full, opt = train_vision(lambda: Vision(jax.random.key(0)), plain_sigmoid)
        segments, half = train_vision(lambda: half_pooled(jax.random.key(0)), plain_sigmoid)
        masked = train_vision(lambda: half_pooled(jax.random.key(0)).replace(by_segments=False), plain_sigmoid)[0]
        model, fresh = opt.model.train(False), half_pooled(jax.random.key(0))
        a, b = (jax.jit(model.__call__)(x, jax.random.key(k))[0] for k in (1, 2))
        models = (jax.jit(fresh.__call__)(x, jax.random.key(0))[1], fresh.train(False), half.model.train(False))
    np.testing.assert_allclose(fused_loss, full, rtol=0, atol=1e-5)
    np.testing.assert_allclose(segments, masked, rtol=0, atol=1e-5)
    assert_learns(full, 0.7, window=4)
    assert_learns(segments, window=4)
    assert jnp.array_equal(a, b) and not jnp.allclose(model.bn.mean.value, 0.0)
    assert all(type(m) is HalfPooled and m.by_segments for m in models) and not models[1].drop.training
    assert np.abs(segments - full).max() > 1e-3


@cpu4
def test_rules_train_exactly_what_they_pick() -> None:
    """Each optimizer rule trains the Variables it picks, and no others.

    Weight decay over the regex ".*", which would shrink BatchNorm's statistics if it picked them, leaves them to
    BatchNorm, as over jm.Param. A frozen norm scale keeps its init while the rest learns. A regex rule that picks
    nothing, or a Param no rule picks, raises.
    """

    def vision() -> Vision:
        return Vision(jax.random.key(0))

    with jax.set_mesh(mesh()):
        (by_type, typed), (_, regexed) = (train_vision(vision, plain_sigmoid, jm.AdamW(jm.constant(1e-2), wd=0.1, wrt=wrt)) for wrt in (jm.Param, ".*"))
        start = jax.jit(lambda: jm.Optimizer(GPT(jax.random.key(0)), jm.Frozen(wrt="norm/scale"), jm.AdamW(jm.constant(3e-2), wrt=jm.Param)))()
        scale = jax.device_get(start.model.norm.scale.value)
        losses, opt = train(start, tokens())
        with pytest.raises(ValueError, match=r"AdamW\(wrt='embed/ww'\) picks no Param"):
            jax.eval_shape(lambda: jm.Optimizer(GPT(jax.random.key(0)), jm.AdamW(jm.constant(1e-2), wrt="embed/ww"), jm.AdamW(jm.constant(1e-2), wrt=jm.Param)))
        with pytest.raises(ValueError, match="no rule picks the Params .*'blocks/attn/q/w'"):
            jax.eval_shape(lambda: jm.Optimizer(GPT(jax.random.key(0)), jm.AdamW(jm.constant(1e-2), wrt="embed/w")))
    np.testing.assert_array_equal(regexed.model.bn.mean.value, typed.model.bn.mean.value)
    np.testing.assert_array_equal(opt.model.norm.scale.value, scale)
    assert_learns(by_type, 0.7, window=4)
    assert_learns(losses, window=3)


class Towers(jm.Module):
    """An image tower and a text tower into a shared space, with SigLIP's learned scale and bias."""

    image: jm.Linear
    text: jm.Embed
    scale: jm.Param
    bias: jm.Param

    def __init__(self, key: jax.Array) -> None:
        k1, k2 = jax.random.split(key)
        self.image = jm.Linear(16, 8, k1, axes=("embed", None), dtype=jnp.float32, param_dtype=jnp.float32)
        self.text = jm.Embed(32, 8, k2, dtype=jnp.float32, param_dtype=jnp.float32)
        self.scale, self.bias = jm.Param(jnp.float32(2.0)), jm.Param(jnp.float32(-2.0))

    def __call__(self, images: jax.Array, ids: jax.Array) -> tuple[jax.Array, jax.Array]:
        x, t = self.image(images), self.text(ids)
        return x / jnp.linalg.norm(x, axis=-1, keepdims=True), t / jnp.linalg.norm(t, axis=-1, keepdims=True)


def pairs(x: jax.Array) -> jax.Array:
    """Each row's index, sharded like the rows, as a data pipeline would give it."""
    return jax.reshard(jnp.arange(x.shape[0]), jax.P(jax.typeof(x).sharding.spec[0]))


def clip(m: Towers, images: jax.Array, ids: jax.Array, shift: int = 0) -> jax.Array:
    """shift moves each row's label, past the batch when it is the batch size."""
    x, t = m(images, ids)
    s = jnp.exp(m.scale.value)
    return 0.5 * (jm.fused_cross_entropy(s * x, pairs(x) + shift, t) + jm.fused_cross_entropy(s * t, pairs(t) + shift, x))


def clip_dense(m: Towers, images: jax.Array, ids: jax.Array) -> jax.Array:
    """The text->image half takes logits.T, whose rows are whole and columns sharded."""
    x, t = m(images, ids)
    logits = jnp.exp(m.scale.value) * jnp.dot(x, t.T, out_sharding=jax.typeof(x).sharding.spec)
    text = jm.cross_entropy(logits.T, pairs(x))
    return 0.5 * (jm.cross_entropy(logits, pairs(x)) + text)


def siglip(m: Towers, images: jax.Array, ids: jax.Array, shift: int = 0) -> jax.Array:
    """The bias as a last feature: [s x, 1] . [t, b] = s x . t + b. shift as in clip."""
    x, t = m(images, ids)
    one = jnp.ones_like(x[:, :1])
    x, t = jnp.concatenate([jnp.exp(m.scale.value) * x, one], -1), jnp.concatenate([t, m.bias.value * one], -1)
    return jm.fused_sigmoid_cross_entropy(x, pairs(x) + shift, t)


def siglip_dense(m: Towers, images: jax.Array, ids: jax.Array) -> jax.Array:
    """The sigmoid loss from the batch x batch logits: SigLIP's sum over each row, averaged over the rows.

    The labels are sharded by row against logits.T sharded by column.
    """
    x, t = m(images, ids)
    logits = jnp.exp(m.scale.value) * jnp.dot(x, t.T, out_sharding=jax.typeof(x).sharding.spec) + m.bias.value
    eye = jax.reshard(jnp.eye(x.shape[0]), jax.typeof(logits).sharding.spec)
    return jm.sigmoid_cross_entropy(logits.T, eye)


def towers_opt() -> jm.Optimizer:
    return jm.Optimizer(Towers(jax.random.key(0)), jm.AdamW(jm.constant(3e-2), wrt=jm.Param))


@jax.jit(donate_argnums=0, static_argnums=3)
def towers_step(opt: jm.Optimizer, images: jax.Array, ids: jax.Array, loss: Callable[..., jax.Array]) -> tuple[jm.Optimizer, jax.Array]:
    value, grads = jax.value_and_grad(loss)(opt.model, images, ids)
    return opt.update(grads), value


@cpu4
@pytest.mark.parametrize("losses", [(clip, clip_dense), (siglip, siglip_dense)])
def test_contrastive_matches_dense(losses: tuple[Callable[..., jax.Array], Loss]) -> None:
    """The fused contrastive losses match the dense batch x batch logits, on one device and on four.

    Images of 32 classes are paired with their class's caption. The weight of the fused losses is the other tower's
    embeddings. Labels past the batch make the fused loss NaN.
    """
    r = np.random.default_rng(0)
    classes = r.integers(0, 32, (STEPS, 32))
    images = (r.standard_normal((32, 16))[classes] + 0.5 * r.standard_normal((STEPS, 32, 16))).astype(np.float32)
    curves = {}
    for shape in ((1, 1), (2, 2)):
        with jax.set_mesh(mesh(shape)):
            batches = [jm.global_array(b) for b in zip(images, classes.astype(np.int32))]
            for loss in losses:
                opt, values = jax.jit(towers_opt)(), []
                for x, y in batches:
                    opt, value = towers_step(opt, x, y, loss)
                    values.append(value)
                curves[shape, loss] = np.asarray(values)
            assert np.isnan(towers_step(jax.jit(towers_opt)(), *batches[0], functools.partial(losses[0], shift=32))[1])
    want = curves[(1, 1), losses[1]]
    assert_learns(want, window=4)
    for got in curves.values():
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-5)


def standard(z: jax.Array, t: jax.Array, z_loss: float = 0.0) -> jax.Array:
    """The standard softmax cross-entropy: the reference, in float64."""
    lse = jax.nn.logsumexp(z, axis=-1)
    return jnp.mean(lse - jnp.take_along_axis(z, t[:, None], axis=-1)[:, 0] + z_loss * jnp.square(lse))


def standard_sigmoid(z: jax.Array, t: jax.Array) -> jax.Array:
    """The sigmoid cross-entropy, each row's sum over its columns averaged over the rows: the reference, in float64."""
    return plain_sigmoid(z, jax.nn.one_hot(t, z.shape[-1]))


def logits_softmax(z: jax.Array, t: jax.Array, z_loss: float = 0.0) -> jax.Array:
    return jm.cross_entropy(z, t, z_loss=z_loss)


def identity_softmax(z: jax.Array, t: jax.Array, z_loss: float = 0.0) -> jax.Array:
    """The fused loss with the identity as its weight, so the features are the logits. Chunks of 5 rows."""
    return jm.fused_cross_entropy(z, t, jnp.eye(z.shape[-1]), z_loss=z_loss, chunk=5)


def logits_sigmoid(z: jax.Array, t: jax.Array) -> jax.Array:
    return jm.sigmoid_cross_entropy(z, jax.nn.one_hot(t, z.shape[-1]))


def identity_sigmoid(z: jax.Array, t: jax.Array) -> jax.Array:
    return jm.fused_sigmoid_cross_entropy(z, t, jnp.eye(z.shape[-1]), chunk=5)


def on_meshes(loss: Callable[..., jax.Array], *args: Any) -> list[tuple[np.ndarray, Any]]:
    """The loss and its gradient to its first argument, on one device and on four."""
    out = []
    for shape in ((1, 1), (2, 2)):
        with jax.set_mesh(mesh(shape)):
            out.append(jax.tree.map(np.asarray, jax.jit(jax.value_and_grad(loss))(*jm.global_array(args))))
    return out


def assert_matches_float64(loss: Callable[..., jax.Array], reference: Callable[..., jax.Array], z: Any, t: np.ndarray, first: int = 0, atol: float = 0.0) -> None:
    """Asserts that the float32 loss of z and t, on one device and on four, matches the float64 reference.

    The reference gets t and the features without their first rows, which the labels mask. The loss is within 1e-6
    (relative) of it, each element of the gradient within 2e-5 (relative) or atol, and the gradient to the first rows
    is 0.

    Args:
        loss: The loss of z and t, which runs in float32.
        reference: The same loss in its standard form, which runs in float64.
        z: The logits, or the features and the weight of a fused loss, whose rows are those of the features.
        t: The labels.
        first: The number of leading rows that the labels mask.
        atol: The absolute tolerance of the gradient, for where its terms cancel.
    """
    (x, *rest), tree = jax.tree.flatten(z)
    with jax.enable_x64(True):
        wide = tree.unflatten([jnp.asarray(a, jnp.float64) for a in (x[first:], *rest)])
        want, grads64 = jax.value_and_grad(reference)(wide, jnp.asarray(t[first:]))
    for value, grads in on_meshes(loss, z, t):
        dx, *others = jax.tree.leaves(grads)
        np.testing.assert_allclose(value, want, rtol=1e-6, equal_nan=False)
        for got, grad64 in zip((dx[first:], *others), jax.tree.leaves(grads64), strict=True):
            np.testing.assert_allclose(got, grad64, rtol=2e-5, atol=atol, equal_nan=False)
        np.testing.assert_array_equal(dx[:first], 0.0)


def margins() -> tuple[np.ndarray, np.ndarray]:
    """Returns 32 rows of 24 logits and their labels, with ties and with large margins.

    Row 0's logits are all equal, row 1's label ties its largest logit, and in the last 16 rows the label's logit is 2
    to 16 above the others.
    """
    r = np.random.default_rng(0)
    z, t = (3 * r.standard_normal((32, 24))).astype(np.float32), r.integers(0, 24, 32).astype(np.int32)
    z[0], z[1, t[1]] = 0.0, z[1].max()
    z[np.arange(16, 32), t[16:]] = z[16:].max(axis=-1) + np.linspace(2, 16, 16, dtype=np.float32)
    return z, t


@cpu4
@pytest.mark.parametrize("loss", [logits_softmax, identity_softmax])
@pytest.mark.parametrize("z_loss", [0.0, 0.01])
def test_cross_entropy_is_accurate_at_any_margin(loss: Callable[..., jax.Array], z_loss: float) -> None:
    """The loss, from logits and fused, with and without z_loss, matches float64 at large margins and at ties.

    Softmax Collapse ("A Fix for Softmax and Cross-Entropy", arXiv:2610.31642): at large margins the standard float32
    form rounds the label's gradient to 0. At a tie with the largest logit, a max splits its gradient.
    """
    assert_matches_float64(functools.partial(loss, z_loss=z_loss), functools.partial(standard, z_loss=z_loss), *margins())


@cpu4
@pytest.mark.parametrize("loss", [logits_sigmoid, identity_sigmoid])
def test_sigmoid_cross_entropy_is_accurate_at_any_margin(loss: Callable[..., jax.Array]) -> None:
    """The sigmoid loss, from logits and fused, matches float64 where softplus(z) - z rounds to 0 at the positive."""
    assert_matches_float64(loss, standard_sigmoid, *margins())


@cpu4
@pytest.mark.parametrize("loss", [logits_softmax, identity_softmax])
def test_cross_entropy_matches_the_papers_example(loss: Callable[..., jax.Array]) -> None:
    """The loss and its gradient match the example of arXiv:2610.31642, where the standard float32 form gives 0.

    Logits (9, -9, -9) with label 0 give the loss 3.046e-8 and the gradient (-3.046e-8, 1.523e-8, 1.523e-8). Each row's
    gradient sums to zero.
    """
    z, t = np.tile(np.asarray([9, -9, -9], np.float32), (8, 1)), np.zeros(8, np.int32)
    for value, grad in on_meshes(loss, z, t):
        np.testing.assert_allclose(value, 3.046e-8, rtol=1e-4)
        np.testing.assert_allclose(8 * grad, np.tile([-3.046e-8, 1.523e-8, 1.523e-8], (8, 1)), rtol=1e-4)
        np.testing.assert_allclose(grad.sum(axis=-1), 0.0, rtol=0, atol=1e-14)


@cpu4
@pytest.mark.parametrize("loss", [logits_softmax, identity_softmax, identity_sigmoid])
def test_label_past_the_vocab_gives_nan_loss_and_gradients(loss: Callable[..., jax.Array]) -> None:
    """A label equal to the vocab size makes the loss and every element of its gradient NaN.

    One of 8 labels is the vocab size, 6. The loss is from logits and fused, on one device and on four. With that label
    below 0, the ignore index, the loss and the gradient are finite.
    """
    r = np.random.default_rng(0)
    z, t = r.standard_normal((8, 6)).astype(np.float32), r.integers(0, 6, 8).astype(np.int32)
    for label, nan in ((6, True), (-100, False)):
        t[3] = label
        for value, grad in on_meshes(loss, z, t):
            assert np.isnan(value) == nan and np.all(np.isnan(grad) == nan)


def soft_softmax(z: jax.Array, t: jax.Array) -> jax.Array:
    """The loss of target probabilities: half on each row's label and half on the next of the first 5 classes.

    Class 5 gets none. A label below 0 masks its row.
    """
    return jm.cross_entropy(z, 0.5 * (jax.nn.one_hot(t, 6) + jax.nn.one_hot((t + 1) % 5, 6)), mask=t >= 0)


def standard_soft(z: jax.Array, t: jax.Array) -> jax.Array:
    """soft_softmax's reference, in float64."""
    picked = jnp.take_along_axis(z, jnp.stack([t, (t + 1) % 5], axis=-1), axis=-1)
    return jnp.mean(jax.nn.logsumexp(z, axis=-1) - 0.5 * jnp.sum(picked, axis=-1))


@cpu4
@pytest.mark.parametrize(("loss", "reference"), [(logits_softmax, standard), (soft_softmax, standard_soft)])
def test_cross_entropy_from_logits_takes_infinite_logits_and_masked_nans(loss: Callable[..., jax.Array], reference: Callable[..., jax.Array]) -> None:
    """The loss from logits, with class ids and with probabilities, matches float64 past -inf logits and masked NaNs.

    8 rows of 6 logits: class 5's logits are -inf, with no label on it, and row 0 is NaN, with its label below 0. The
    gradient to that class and to that row is 0.
    """
    r = np.random.default_rng(0)
    z, t = r.standard_normal((8, 6)).astype(np.float32), r.integers(0, 5, 8).astype(np.int32)
    z[:, 5], z[0], t[0] = -np.inf, np.nan, -100
    assert_matches_float64(loss, reference, z, t, first=1)


def masked_sigmoid(z: jax.Array, t: jax.Array) -> jax.Array:
    """The sigmoid loss from logits. A label below 0 masks its row."""
    return jm.sigmoid_cross_entropy(z, jax.nn.one_hot(t, z.shape[-1]), mask=(t >= 0)[:, None])


def finite_sigmoid(z: jax.Array, t: jax.Array) -> jax.Array:
    """standard_sigmoid without the positions whose logits are infinite: the reference, in float64."""
    y, keep = jax.nn.one_hot(t, z.shape[-1]), jnp.isfinite(z)
    zf = jnp.where(keep, z, 0.0)
    return jnp.sum(jnp.where(keep, -y * jax.nn.log_sigmoid(zf) - (1 - y) * jax.nn.log_sigmoid(-zf), 0.0)) / z.shape[0]


@cpu4
def test_sigmoid_cross_entropy_from_logits_takes_infinite_logits_and_masked_nans() -> None:
    """The sigmoid loss from logits matches float64 without its infinite logits and without a masked NaN row.

    8 rows of 6 logits: column 5's logits are -inf, with no label on it, the labels' logits of the last 4 rows are
    +inf, and row 0 is NaN, with its label below 0. The gradient to those logits and to that row is 0. With a target
    of 0.5 on an infinite logit of either sign, the loss stays inf.
    """
    r = np.random.default_rng(0)
    z, t = r.standard_normal((8, 6)).astype(np.float32), r.integers(0, 5, 8).astype(np.int32)
    z[:, 5], z[np.arange(4, 8), t[4:]], z[0], t[0] = -np.inf, np.inf, np.nan, -100
    assert_matches_float64(masked_sigmoid, finite_sigmoid, z, t, first=1)
    with jax.set_mesh(mesh()):
        for part in (z[4:, :5], z[4:, 5:]):
            assert np.isposinf(jm.sigmoid_cross_entropy(*jm.global_array((part, np.full_like(part, 0.5)))))


def masked_fused_softmax(xw: tuple[jax.Array, jax.Array], t: jax.Array, classes: int | None = None, z_loss: float = 0.0) -> jax.Array:
    """The fused softmax loss of the features and the weight xw, in chunks of 5 rows. A label below 0 masks its row."""
    return jm.fused_cross_entropy(xw[0], t, xw[1], z_loss=z_loss, chunk=5, classes=classes)


def masked_fused_sigmoid(xw: tuple[jax.Array, jax.Array], t: jax.Array, classes: int | None = None) -> jax.Array:
    """The fused sigmoid loss of the features and the weight xw, in chunks of 5 rows. A label below 0 masks its row."""
    return jm.fused_sigmoid_cross_entropy(xw[0], t, xw[1], mask=t >= 0, chunk=5, classes=classes)


@cpu4
@pytest.mark.parametrize(("loss", "reference"), [(masked_fused_softmax, standard), (masked_fused_sigmoid, standard_sigmoid)])
def test_fused_cross_entropy_takes_masked_nan_features(loss: Callable[..., jax.Array], reference: Callable[..., jax.Array]) -> None:
    """The fused loss matches float64 without a row of NaN features that its label masks, with no gradient to it."""
    r = np.random.default_rng(0)
    x, w, t = r.standard_normal((8, 4)).astype(np.float32), r.standard_normal((8, 4)).astype(np.float32), r.integers(0, 8, 8).astype(np.int32)
    x[0], t[0] = np.nan, -100

    def want(xw: tuple[jax.Array, jax.Array], t: jax.Array) -> jax.Array:
        return reference(xw[0] @ xw[1].T, t)

    assert_matches_float64(loss, want, (x, w), t, first=1, atol=1e-7)


def summed_softmax(xw: tuple[jax.Array, jax.Array], t: jax.Array) -> jax.Array:
    """The softmax loss from the logits x w^T, summed over the rows."""
    return jm.cross_entropy(jnp.dot(xw[0], xw[1].T, out_sharding=jax.typeof(xw[0]).sharding.spec), t) * t.size


ROWS, ROWS_TP, COLS_TP = jax.P(("data", "fsdp"), None), jax.P(("data", "fsdp", "tp"), None), jax.P(("data", "fsdp"), "tp")


@cpu4
@pytest.mark.parametrize(
    ("rules", "shape", "spec", "logits"),
    [
        pytest.param(jm.DP, (4, 6), ROWS, ROWS, id="dp"),
        pytest.param(jm.FSDP, (4, 6), ROWS, ROWS, id="fsdp"),
        pytest.param(jm.TP, (4, 6), ROWS, ROWS, id="tp"),
        pytest.param(jm.TP_VOCAB, (4, 6), ROWS, COLS_TP, id="tp-vocab"),
        pytest.param(jm.TP | {"activation_length": "tp"}, (4, 6), jax.P(("data", "fsdp"), "tp", None), ROWS_TP, id="tp-seq-parallel"),
        pytest.param(jm.TP, (24,), ROWS, ROWS, id="tp-flat-rows"),
        pytest.param(jm.TP, (24,), COLS_TP, ROWS, id="tp-features-split-by-tp"),
    ],
)
def test_fused_cross_entropy_follows_logical_sharding_of_rows_and_vocab(rules: jm.Rules, shape: tuple[int, ...], spec: jax.P, logits: jax.P) -> None:
    """Fused cross-entropy follows the logical sharding of `x`'s rows and `w`'s vocab without inspecting unused mesh axes."""
    r = np.random.default_rng(0)
    x, w, t = r.standard_normal((*shape, 8)).astype(np.float32), r.standard_normal((16, 8)).astype(np.float32), r.integers(0, 16, shape).astype(np.int32)
    placed: list[jax.P] = []

    def row_loss(z: jax.Array, hot: jax.Array) -> tuple[jax.Array, jax.Array]:
        placed.append(jax.typeof(z).sharding.spec)
        return losses.softmax_loss(z, hot, 0.0)

    def fused(xw: tuple[jax.Array, jax.Array], t: jax.Array) -> jax.Array:
        return jm.fused_loss(xw[0], t, xw[1], row_loss, chunk=5)[0] * t.size

    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(rules):
        xw, t = (jm.global_array(x, spec), jm.global_array(w, jm.spec(("vocab", "embed")))), jm.global_array(t)
        got, want = (jax.tree.leaves(jax.jit(jax.value_and_grad(loss))(xw, t)) for loss in (fused, summed_softmax))
    assert set(placed) == {logits}
    for a, b in zip(got, want, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
        assert jax.typeof(a).sharding.spec == jax.typeof(b).sharding.spec


def padded_logits(xw: tuple[jax.Array, jax.Array]) -> jax.Array:
    """The logits x w^T, split as the rules place the logits of a batch."""
    return jnp.dot(xw[0], xw[1].T, out_sharding=jm.spec(("activation_batch", "activation_length", "activation_vocab")))


def padded_dense_softmax(xw: tuple[jax.Array, jax.Array], t: jax.Array, classes: int | None) -> jax.Array:
    """The softmax loss from the logits x w^T. A label below 0 masks its row."""
    return jm.cross_entropy(padded_logits(xw), t, classes=classes)


def padded_dense_softmax_z_loss(xw: tuple[jax.Array, jax.Array], t: jax.Array, classes: int | None) -> jax.Array:
    """As padded_dense_softmax, with a z_loss of 0.01."""
    return jm.cross_entropy(padded_logits(xw), t, z_loss=0.01, classes=classes)


def padded_dense_sigmoid(xw: tuple[jax.Array, jax.Array], t: jax.Array, classes: int | None) -> jax.Array:
    """The sigmoid loss from the logits x w^T, which takes targets and so does not check a label. A label below 0 masks its row."""
    z = padded_logits(xw)
    return jm.sigmoid_cross_entropy(z, jax.nn.one_hot(t, z.shape[-1]), mask=(t >= 0)[..., None], classes=classes)


@cpu4
@pytest.mark.parametrize("rules", [jm.DP, jm.FSDP, jm.TP, jm.TP_VOCAB], ids=["dp", "fsdp", "tp", "tp-vocab"])
@pytest.mark.parametrize(
    "loss",
    [
        pytest.param(masked_fused_softmax, id="fused-softmax"),
        pytest.param(functools.partial(masked_fused_softmax, z_loss=0.01), id="fused-softmax-z-loss"),
        pytest.param(padded_dense_softmax, id="dense-softmax"),
        pytest.param(padded_dense_softmax_z_loss, id="dense-softmax-z-loss"),
        pytest.param(masked_fused_sigmoid, id="fused-sigmoid"),
        pytest.param(padded_dense_sigmoid, id="dense-sigmoid"),
    ],
)
def test_padding_past_the_classes_adds_no_loss_and_gets_no_gradient(rules: jm.Rules, loss: Callable[..., jax.Array]) -> None:
    """A table of 12 classes padded to 16 rows trains as the table of 12, whatever the padding holds.

    4 sequences of 6 rows of 8 features on a (data, fsdp, tp) mesh, and one label masks its row. With classes 12, the
    loss and its gradients to the features and to the 12 rows are within 1e-6 and 1e-5 (relative) or 1e-6 of those of
    the table of 12 without classes, and the gradient to the 4 rows of padding is exactly 0. Padding of zeros and
    padding of values near 1000 give the same bits. A label of 12 makes the loss NaN, and with it the gradient to the
    features of a row whose label is a class, except from sigmoid logits. Classes of 17 raises.

    The fused losses cut the logits of the padding where each device gathers all the weight's rows (DP, FSDP, TP):
    the traced program and the compiled program then have as many selects as those of the table of 12 without
    classes. Each has more where a mask makes the padding's logits -inf: in the fused losses under TP_VOCAB, which
    keeps the weight's rows split, and in the softmax loss from logits. The sigmoid loss from logits takes the
    padding out of its mask with no select.
    """
    r = np.random.default_rng(0)
    x, w, t = r.standard_normal((4, 6, 8)).astype(np.float32), r.standard_normal((12, 8)).astype(np.float32), r.integers(0, 12, (4, 6)).astype(np.int32)
    t[0, 0] = -100
    zeros, large, past = np.concatenate([w, np.zeros((4, 8), np.float32)]), np.concatenate([w, 1e3 * r.standard_normal((4, 8)).astype(np.float32)]), t.copy()
    past[1, 1] = 12
    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(rules):
        run = jax.jit(jax.value_and_grad(loss), static_argnums=2)

        def place(w: np.ndarray, t: np.ndarray) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
            return (jm.global_array(x, ROWS), jm.global_array(w, jm.spec(("vocab", "embed")))), jm.global_array(t)

        def compile_and_selects(w_arr: np.ndarray, t_arr: np.ndarray, classes: int | None) -> tuple[Any, tuple[int, int]]:
            lowered = run.lower(*place(w_arr, t_arr), classes)
            comp = lowered.compile()
            return comp, (lowered.as_text().count("stablehlo.select"), str(comp.as_text()).count(" select("))

        comp_plain, plain = compile_and_selects(w, t, None)
        comp_pad, padded = compile_and_selects(zeros, t, 12)
        want, (want_dx, want_dw) = jax.tree.map(np.asarray, comp_plain(*place(w, t)))
        got, (dx, dw) = jax.tree.map(np.asarray, comp_pad(*place(zeros, t)))
        other = jax.tree.map(np.asarray, comp_pad(*place(large, t)))
        nan = jax.tree.map(np.asarray, comp_pad(*place(zeros, past)))
    np.testing.assert_allclose(got, want, rtol=1e-6)
    np.testing.assert_allclose(dx, want_dx, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(dw[:12], want_dw, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(dw[12:], 0.0)
    assert [a.tobytes() for a in jax.tree.leaves(other)] == [a.tobytes() for a in (got, dx, dw)]
    assert [bool(np.isnan(a)) for a in (nan[0], nan[1][0][2, 2, 0])] == [loss is not padded_dense_sigmoid] * 2
    masked = loss in (padded_dense_softmax, padded_dense_softmax_z_loss) or (rules is jm.TP_VOCAB and loss is not padded_dense_sigmoid)
    assert [(a > b, a >= b) for a, b in zip(padded, plain, strict=True)] == [(masked, True)] * 2


def excluded(rows: dict[str, jax.Array], cols: dict[str, jax.Array]) -> jax.Array:
    """The pairs that add no term: the other columns of a row's label's group (the id mod 4), the columns that are not
    valid, and the rows to drop."""
    label, col = rows["label"][:, None], cols["id"][None, :]
    return ((label % 4 == col % 4) & (label != col)) | ~cols["valid"][None, :] | rows["drop"][:, None]


def contrastive(xwb: tuple[jax.Array, jax.Array, jax.Array], t: jax.Array, values: dict[str, Any]) -> tuple[jax.Array, jax.Array]:
    """The fused sigmoid loss with a bias, the excluded pairs and 12 classes of 16 rows, in chunks of 5 rows, and each row's correct."""
    x, w, b = xwb
    exclude = (excluded, values["rows"], values["cols"])
    return jm.fused_loss(x, t, w, losses.sigmoid_loss, mask=values["mask"], chunk=5, classes=12, bias=b, exclude=exclude)


def contrastive64(x: np.ndarray, w: np.ndarray, b: float, t: np.ndarray, mask: np.ndarray, drop: np.ndarray, valid: np.ndarray) -> tuple[Any, ...]:
    """contrastive's reference from all the logits, in float64: the loss, its gradients to x, w and b, and correct."""
    xs, ws = x.reshape(-1, x.shape[-1]).astype(np.float64), w[:12].astype(np.float64)
    label, col = t.reshape(-1, 1), np.arange(12)
    counted = mask.reshape(-1, 1) & ~(((label % 4 == col % 4) & (label != col)) | ~valid[None, :12] | drop.reshape(-1, 1))
    z, hot = np.where(counted, xs @ ws.T + b, 0.0), (label == col) & counted
    away, count = np.where(hot, -z, z), mask.sum()
    loss = np.sum(np.where(counted, np.logaddexp(0.0, away), 0.0)) / count
    dz = np.where(counted, np.where(hot, -1.0, 1.0) / (1.0 + np.exp(-away)), 0.0) / count
    dw = np.zeros(w.shape)
    dw[:12] = dz.T @ xs
    correct = mask.reshape(-1) & counted.any(axis=-1) & (np.argmax(np.where(counted, z, -np.inf), axis=-1) == label[:, 0])
    return loss, (dz @ ws).reshape(x.shape), dw, dz.sum(), correct.reshape(t.shape)


@cpu4
@pytest.mark.parametrize("rules", [jm.DP, jm.FSDP, jm.TP, jm.TP_VOCAB], ids=["dp", "fsdp", "tp", "tp-vocab"])
def test_fused_sigmoid_takes_a_bias_and_excluded_pairs_and_gives_each_rows_correct(rules: jm.Rules) -> None:
    """The fused sigmoid loss with a bias, excluded pairs and padding matches float64 from all the logits, and so does correct.

    4 sequences of 7 rows of 8 features on a (data, fsdp, tp) mesh, a weight of 12 classes padded to 16 rows, and a bias
    of 0.25. Each device's 7 or 14 rows take a row of padding in their chunks of at most 5 rows. Each row excludes the other columns of its label's group, column 7 is not valid, and row 5 is dropped:
    the features of row 5 and the weight of column 7 are near 1e30, with signs that make their logit NaN. One row's
    label is column 7, one has no label, and one is outside mask; row 5 and the masked row have the label 0, the first
    column, which the masked row's equal logits (the bias) pick. The loss and its gradients to the features, the
    weight and the bias are within 1e-5 (relative) or 1e-6 of float64, and correct, split as the rows, is the same.
    Column 7, the padding, row 5 and the masked row get a gradient of exactly 0. Columns 1 and 2 are equal and are the
    largest logits of rows 0 and 1: row 0, whose label is 1, is correct, and row 1, whose label is 2, is not.
    Without weight, bias, exclude and return_correct raise.
    """
    r = np.random.default_rng(0)
    x, w, t = r.standard_normal((4, 7, 8)).astype(np.float32), r.standard_normal((16, 8)).astype(np.float32), r.integers(0, 12, (4, 7)).astype(np.int32)
    w[2], w[12:] = w[1], 1e3 * w[12:]
    x[0, 0], x[0, 1], t[0, 0], t[0, 1] = 3 * w[1], 3 * w[1], 1, 2
    x[0, 5], w[7] = 1e30, 1e30 * np.tile([1.0, -1.0], 4)
    t[1, 0], t[1, 1], t[0, 5], t[1, 2] = 7, -1, 0, 0
    mask, drop, valid = np.ones((4, 7), bool), np.zeros((4, 7), bool), np.arange(16) != 7
    mask[1, 2], drop[0, 5] = False, True
    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(rules):
        xwb = jm.global_array(x, ROWS), jm.global_array(w, jm.spec(("vocab", "embed"))), jm.global_array(np.float32(0.25), jax.P())
        values = {"mask": jm.global_array(mask), "rows": jm.global_array({"label": t, "drop": drop}), "cols": jm.global_array({"id": np.arange(16), "valid": valid}, jax.P())}
        (loss, correct), grads = jax.jit(jax.value_and_grad(contrastive, has_aux=True))(xwb, jm.global_array(t), values)
        assert jax.typeof(correct).sharding.spec == jax.P(("data", "fsdp"), None)
    want = contrastive64(x, w, 0.25, t, mask, drop, valid)
    np.testing.assert_allclose(loss, want[0], rtol=1e-5)
    for got, ref in zip(grads, want[1:4], strict=True):
        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(correct, want[4])
    dx, dw, correct = np.asarray(grads[0]), np.asarray(grads[1]), np.asarray(correct)
    assert not np.any(dw[7]) and not np.any(dw[12:]) and not np.any(dx[0, 5]) and not np.any(dx[1, 2])
    assert correct[0, 0] and not correct[0, 1] and not correct[0, 5] and not correct[1, 0] and not correct[1, 1] and not correct[1, 2]


@cpu4
@pytest.mark.parametrize("rules", [jm.DP, jm.FSDP, jm.TP, jm.TP_VOCAB], ids=["dp", "fsdp", "tp", "tp-vocab"])
def test_fused_softmax_takes_excluded_pairs_and_gives_each_rows_correct(rules: jm.Rules) -> None:
    """Fused cross_entropy with exclude, padding, z_loss and return_correct matches float64 across DP/FSDP/TP/TP_VOCAB."""
    r = np.random.default_rng(1)
    x, w, t = r.standard_normal((4, 7, 8)).astype(np.float32), r.standard_normal((16, 8)).astype(np.float32), r.integers(0, 12, (4, 7)).astype(np.int32)
    t = np.where(t == 7, 3, t)
    w[2], w[12:] = w[1], 1e3 * w[12:]
    x[0, 0], x[0, 1], t[0, 0], t[0, 1] = 3 * w[1], 3 * w[1], 1, 2
    t[1, 0], t[1, 1], t[1, 2] = 7, -1, 0
    mask, drop, valid = np.ones((4, 7), bool), np.zeros((4, 7), bool), np.arange(16) != 7
    mask[1, 2], drop[0, 5] = False, True

    def run(xw: tuple[jax.Array, jax.Array], labels: jax.Array, values: dict[str, Any]) -> tuple[jax.Array, jax.Array]:
        exclude = (excluded, values["rows"], values["cols"])
        return jm.fused_loss(xw[0], labels, xw[1], functools.partial(losses.softmax_loss, z_loss=0.01), mask=values["mask"], chunk=5, classes=12, exclude=exclude)

    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(rules):
        xw = jm.global_array(x, ROWS), jm.global_array(w, jm.spec(("vocab", "embed")))
        values = {"mask": jm.global_array(mask), "rows": jm.global_array({"label": t, "drop": drop}), "cols": jm.global_array({"id": np.arange(16), "valid": valid}, jax.P())}
        (loss, correct), grads = jax.jit(jax.value_and_grad(run, has_aux=True))(xw, jm.global_array(t), values)
        assert jax.typeof(correct).sharding.spec == jax.P(("data", "fsdp"), None)

    # Float64 dense reference
    xs, ws = x.reshape(-1, 8).astype(np.float64), w[:12].astype(np.float64)
    lbl, col = t.reshape(-1, 1), np.arange(12)
    row_m = mask.reshape(-1) & (lbl[:, 0] >= 0)
    keep = ~(((lbl % 4 == col % 4) & (lbl != col)) | ~valid[None, :12] | drop.reshape(-1, 1))
    hot = (lbl == col) & keep
    has_pos = hot.any(axis=-1)
    active = row_m & has_pos
    z = np.where(keep, xs @ ws.T, -np.inf)
    top = np.where(active[:, None], np.max(np.where(active[:, None], z, 0.0), axis=-1, keepdims=True), 0.0)
    e = np.where(active[:, None] & keep, np.exp(np.where(active[:, None] & keep, z - top, -np.inf)), 0.0)
    e_sum = np.where(active, e.sum(axis=-1), 1.0)
    lse = top[:, 0] + np.log(e_sum)
    probs = e / e_sum[:, None]
    count = row_m.sum()
    want_loss = np.sum(np.where(active, lse - np.sum(np.where(hot, z, 0.0), axis=-1) + 0.01 * lse**2, 0.0)) / count
    dz = np.where(active[:, None] & keep, probs * (1.0 + 0.02 * lse[:, None]) - hot, 0.0) / count
    want_dx, want_dw = (dz @ ws).reshape(x.shape), np.zeros(w.shape)
    want_dw[:12] = dz.T @ xs
    want_ok = (row_m & keep.any(axis=-1) & (np.argmax(z, axis=-1) == lbl[:, 0])).reshape(t.shape)

    np.testing.assert_allclose(loss, want_loss, rtol=1e-5)
    np.testing.assert_allclose(grads[0], want_dx, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(grads[1], want_dw, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(correct, want_ok)
    dx, dw, ok = np.asarray(grads[0]), np.asarray(grads[1]), np.asarray(correct)
    assert not np.any(dw[7]) and not np.any(dw[12:]) and not np.any(dx[0, 5]) and not np.any(dx[1, 0]) and not np.any(dx[1, 1]) and not np.any(dx[1, 2])
    assert ok[0, 0] and not ok[0, 1] and not ok[0, 5] and not ok[1, 0] and not ok[1, 1] and not ok[1, 2]


def row_masked_sigmoid(xw: tuple[jax.Array, jax.Array], t: jax.Array) -> jax.Array:
    """The sigmoid loss from the logits x w^T. A label below -1 masks its row, and a label of -1 is no positive."""
    z = jnp.dot(xw[0], xw[1].T, out_sharding=jax.typeof(xw[0]).sharding.spec)
    return jm.sigmoid_cross_entropy(z, jax.nn.one_hot(t, z.shape[-1]), mask=(t >= -1)[:, None])


def row_masked_fused_sigmoid(xw: tuple[jax.Array, jax.Array], t: jax.Array) -> jax.Array:
    """The fused sigmoid loss of the features and the weight xw, in chunks of 5 rows. Labels as in row_masked_sigmoid."""
    return jm.fused_sigmoid_cross_entropy(xw[0], t, xw[1], mask=t >= -1, chunk=5)


def big_vision_sigmoid(xw: tuple[jax.Array, jax.Array], t: jax.Array) -> jax.Array:
    """big_vision's SigLIP loss of the logits x w^T: nll = -sum(log_sigmoid(+-logits), axis=-1), then mean(nll)."""
    z = xw[0] @ xw[1].T
    return jnp.mean(-jnp.sum(jax.nn.log_sigmoid(jnp.where(jax.nn.one_hot(t, z.shape[-1], dtype=bool), z, -z)), axis=-1))


@cpu4
@pytest.mark.parametrize("loss", [row_masked_sigmoid, row_masked_fused_sigmoid])
def test_sigmoid_cross_entropy_is_each_rows_sum_averaged_over_the_rows(loss: Callable[..., jax.Array]) -> None:
    """The sigmoid loss, from logits and fused, matches big_vision's SigLIP loss in float64, so the two paths match.

    8 rows of 4 features and a weight of 8 classes. The mask leaves out the first 2 rows, and the next 2 have a label
    of -1: no positive. The loss is the sum over each row's columns, averaged over the 6 rows that count. Logits of one
    axis, which have no columns, raise.
    """
    r = np.random.default_rng(0)
    x, w, t = r.standard_normal((8, 4)).astype(np.float32), r.standard_normal((8, 4)).astype(np.float32), r.integers(0, 8, 8).astype(np.int32)
    t[:2], t[2:4] = -100, -1
    assert_matches_float64(loss, big_vision_sigmoid, (x, w), t, first=2, atol=1e-7)


@cpu4
def test_layernorm_matches_float64_at_a_large_mean() -> None:
    """LayerNorm of 8 rows of 64 unit normals plus 3e3, on one device and on four, is within 1e-3 of float64.

    Each row's std is then 1, where E[x^2] - mean^2 in float32 gives some rows a std near 300.
    """
    x = (np.random.default_rng(0).standard_normal((8, 64)) + 3e3).astype(np.float32)
    wide = x.astype(np.float64)
    want = (wide - wide.mean(axis=-1, keepdims=True)) / np.sqrt(wide.var(axis=-1, keepdims=True) + 1e-5)
    for shape in ((1, 1), (2, 2)):
        with jax.set_mesh(mesh(shape)):
            np.testing.assert_allclose(jax.jit(lambda x: jm.LayerNorm(x.shape[-1])(x))(jm.global_array(x)), want, rtol=0, atol=1e-3)


@cpu4
@pytest.mark.parametrize("norm", [jm.RMSNorm, jm.LayerNorm])
def test_a_norm_without_scale_matches_a_scale_of_ones_and_has_no_param(norm: Callable[..., Any]) -> None:
    """A norm with use_scale=False gives the bits of one with its scale of ones at init, and has no scale Param.

    So does Attention, whose qk_norm makes the norms of its queries' and keys' heads without a scale: they have no
    Param, and the output is that of qk_norm=jm.RMSNorm at init.
    """
    x = np.random.default_rng(0).standard_normal((BATCH, SEQ, DIM)).astype(np.float32)
    free_norm = functools.partial(jm.RMSNorm, use_scale=False)
    with jax.set_mesh(mesh()):
        h = jm.global_array(x)
        plain, free = norm(DIM), norm(DIM, use_scale=False)
        attns = [jm.Attention(DIM, jax.random.key(0), heads=HEADS, kv_heads=HEADS, head_dim=DIM // HEADS, qk_norm=n) for n in (jm.RMSNorm, free_norm)]
        got = [jax.device_get(jax.jit(f)(h)) for f in (plain, free)] + [jax.device_get(jax.jit(lambda a, x: a(x, is_causal=False))(a, h)) for a in attns]
    params = [jax.tree.leaves(jm.split(m, jm.Param)[0], is_leaf=lambda x: isinstance(x, jm.Variable)) for m in (plain, free, attns[1].q_norm, attns[1].k_norm)]
    assert free.scale is None and [len(p) for p in params] == [len(params[0]), len(params[0]) - 1, 0, 0]
    np.testing.assert_array_equal(got[1], got[0])
    np.testing.assert_array_equal(got[3], got[2])


def batch_norm(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """BatchNorm over the mesh's devices, and the batch's variance: with momentum 0, the running one."""
    y, bn = jm.BatchNorm(x.shape[-1], momentum=0.0, dtype=jnp.float32, param_dtype=jnp.float32)(x)
    return y, bn.var.value


@cpu4
def test_batchnorm_matches_float64_at_a_large_mean() -> None:
    """BatchNorm over four explicitly sharded devices matches float64's statistics over the whole batch.

    32 rows of 16 unit normals plus 3e3: E[x^2] - mean^2 in float32 puts the variance off by up to 2.
    """
    axes = ("data", "fsdp")
    x = (np.random.default_rng(0).standard_normal((32, 16)) + 3e3).astype(np.float32)
    wide = x.astype(np.float64)
    with jax.set_mesh(mesh((2, 2), axes)):
        y, var = jax.jit(batch_norm)(jm.global_array(x))
    np.testing.assert_allclose(jax.device_get(var), wide.var(axis=0), rtol=1e-5)
    np.testing.assert_allclose(jax.device_get(y), (wide - wide.mean(axis=0)) / np.sqrt(wide.var(axis=0) + 1e-5), rtol=0, atol=1e-3)


def weight_norms() -> tuple[Vision, jax.Array, jax.Array, Vision]:
    """Returns the vision model with a frozen head weight and three results of it as its own grads.

    They are the norm the optimizer counts, the norm of every leaf, and the model clipped to norm 1.
    """
    opt = jm.Optimizer(Vision(jax.random.key(0)), jm.Frozen(wrt="head/w"), jm.AdamW(jm.constant(1e-2), wrt=jm.Param))
    return opt.model, opt.grad_norm(opt.model), jm.grad_norm(opt.model), opt.clip(opt.model, 1.0)


@cpu4
def test_optimizer_grad_norm_and_clip_count_only_the_variables_that_train() -> None:
    """Optimizer.grad_norm and clip count only the Variables that train, and jm.grad_norm counts every leaf.

    Optimizer.grad_norm is the float64 norm of a loop over the leaves outside the frozen head weight and BatchNorm's
    statistics, which no rule picks, and Optimizer.clip divides every leaf by it.
    """
    with jax.set_mesh(mesh()):
        model, norm, every, clipped = jax.jit(weight_norms)()
    squares = {jax.tree_util.keystr(p, simple=True, separator="/"): np.sum(np.square(np.asarray(x, np.float64))) for p, x in jax.tree.leaves_with_path(model)}
    idle = {"head/w/value", "bn/mean/value", "bn/var/value"}
    want = math.sqrt(sum(v for k, v in squares.items() if k not in idle))
    assert idle < squares.keys() and min(squares["head/w/value"], squares["bn/var/value"]) > 0.1
    np.testing.assert_allclose(norm, want, rtol=1e-6)
    np.testing.assert_allclose(every, math.sqrt(sum(squares.values())), rtol=1e-6)
    for x, y in zip(jax.tree.leaves(model), jax.tree.leaves(clipped), strict=True):
        np.testing.assert_allclose(y, np.asarray(x, np.float64) / want, rtol=1e-6)


def newton_schulz64(x: np.ndarray) -> np.ndarray:
    """Five quintic Newton-Schulz iterations in float64, on a matrix with no more rows than columns."""
    x = x / (np.linalg.norm(x) + 1e-7)
    for _ in range(5):
        gram = x @ x.T
        x = 3.4445 * x + (-4.7750 * gram + 2.0315 * gram @ gram) @ x
    return x


def conv_layer(key: jax.Array) -> jm.Conv:
    """One layer of Convs.stack: a conv weight of shape (3, 4, 8)."""
    return jm.Conv(4, 8, (3,), key, bias=False, dtype=jnp.float32, param_dtype=jnp.float32)


class Convs(jm.Module):
    """A conv weight (3, 3, 1, 16) split by its outputs, and a stack of two (3, 4, 8) split by their inputs."""

    conv: jm.Conv
    stack: jm.Stacked

    def __init__(self, key: jax.Array) -> None:
        k1, k2 = jax.random.split(key)
        with jm.rules(CONV):
            self.conv = jm.Conv(1, 16, (3, 3), k1, bias=False, dtype=jnp.float32, param_dtype=jnp.float32)
        with jm.rules(CONV_IN):
            self.stack = jm.Stacked(conv_layer, 2, k2)


def muon_step() -> tuple[Convs, Convs]:
    """The convs before and after one Muon step at lr 1 with the weights as their grads: w - lr_scale * UV^T of w."""
    opt = jm.Optimizer(Convs(jax.random.key(0)), jm.Muon(jm.constant(1.0), wrt=jm.Param))
    return opt.model, opt.update(opt.model).model


def muon_direction() -> tuple[Convs, Convs]:
    """The convs and Muon's direction for the weights as their grads."""
    model, rule = Convs(jax.random.key(0)), jm.Muon(jm.constant(1.0), wrt=jm.Param)
    return model, rule.direction(model, rule.init(model), 0)[0]


def conv_muon64(w: np.ndarray) -> np.ndarray:
    """One layer's conv weight (*kernel, in, out) after muon_step, in float64, from its matrix (out, in * kernel)."""
    m = np.moveaxis(w.astype(np.float64), -1, 0).reshape(w.shape[-1], -1)
    u = newton_schulz64(m.T).T if m.shape[0] > m.shape[1] else newton_schulz64(m)
    return w - math.sqrt(max(1.0, m.shape[0] / m.shape[1])) * np.moveaxis(u.reshape(w.shape[-1], *w.shape[:-1]), 0, -1)


@cpu4
def test_muon_takes_a_conv_weight_as_one_matrix_per_layer() -> None:
    """Muon steps a conv weight, and each layer of a stack of them, as float64 Newton-Schulz on its matrix does.

    The matrix is (out, in * kernel), stepped in a loop: 16 x 9, with the spectral scale 4/3 of its fan out over its fan
    in, and two of 8 x 12. Each direction is split as its weight is. A vector raises.
    """
    with jax.set_mesh(mesh()):
        before, after = jax.device_get(jax.jit(muon_step)())
        weights, directions = map(jax.tree.leaves, jax.jit(muon_direction)())
        assert [jax.typeof(d).sharding.spec for d in directions] == [jax.typeof(w).sharding.spec for w in weights] == [jax.P(None, None, None, "fsdp"), jax.P(None, None, "fsdp", None)]
        with pytest.raises(ValueError, match=r"picks the vectors \['norm/scale'\]"):
            jax.eval_shape(lambda: jm.Optimizer(GPT(jax.random.key(0)), jm.Muon(jm.constant(0.02), wrt="blocks/.*/w|norm/scale"), jm.AdamW(jm.constant(3e-2), wrt=jm.Param)))
    np.testing.assert_allclose(after.conv.w.value, conv_muon64(before.conv.w.value), rtol=0, atol=1e-5)
    for got, w in zip(after.stack.layers.w.value, before.stack.layers.w.value, strict=True):
        np.testing.assert_allclose(got, conv_muon64(w), rtol=0, atol=1e-5)


def nested(make: Callable[[jax.Array], Block], n: int, key: jax.Array) -> jm.Stacked:
    """n jm.Stackeds of 2 layers each, inside one jm.Stacked."""
    return jm.Stacked(lambda k: jm.Stacked(make, 2, k), n, key)


def layer(stack: Any, i: tuple[int, ...]) -> Any:
    """Layer i of a stack's layers, or of their grads, as one made alone: without the "layers" axes."""
    return jax.tree.map(lambda x: x.replace(value=x.value[i], axes=x.axes[len(i) :]), stack, is_leaf=lambda x: isinstance(x, jm.Variable))


def stacked_and_looped(stack: Any, shape: tuple[int, ...], batch: jax.Array) -> tuple[Block, list[Block]]:
    """Returns the layers of a GPT's stack of the given shape after one step, and each layer alone after that step.

    The step is Hyperball(Muon) on the weights and Hyperball(SGD) on the norms' scale vectors. Each layer alone steps on
    its own grads.
    """
    muon, sgd = jm.Hyperball(jm.Muon(jm.constant(0.02), wrt=".*/w")), jm.Hyperball(jm.SGD(jm.constant(0.3), wrt=".*/scale"))
    opt = jm.Optimizer(GPT(jax.random.key(0), stack=stack), jm.Frozen(wrt="embed/w|norm/scale"), muon, sgd)
    grads = jax.grad(fused)(opt.model, batch[:, :-1], batch[:, 1:])
    before, after, layer_grads = (functools.reduce(getattr, ("layers",) * len(shape), m.blocks) for m in (opt.model, opt.update(grads).model, grads))
    return after, [jm.Optimizer(layer(before, i), muon, sgd).update(layer(layer_grads, i)).model for i in np.ndindex(shape)]


def stacked_muon_vector(stack: Any) -> jm.Optimizer:
    """An Optimizer whose Muon picks the norm scales of a GPT's stack, which are one vector per layer."""
    return jm.Optimizer(GPT(jax.random.key(0), stack=stack), jm.Muon(jm.constant(0.02), wrt="blocks/.*"), jm.AdamW(jm.constant(3e-2), wrt=jm.Param))


@cpu4
@pytest.mark.parametrize(("stack", "shape"), [(jm.Stacked, (DEPTH,)), (nested, (DEPTH, 2))])
def test_muon_and_hyperball_step_each_layer_of_a_stacked_as_a_loop_does(stack: Any, shape: tuple[int, ...]) -> None:
    """Each layer of a jm.Stacked, and of one inside another, steps as that layer alone does in a Python loop.

    Muon orthogonalizes one matrix per layer, and Hyperball holds one norm per layer, also of the norms' scale vectors,
    which name no axes and whose grads differ in norm from layer to layer. Muon raises on those stacked vectors.
    """
    with jax.set_mesh(mesh()):
        stacked, loop = jax.device_get(jax.jit(functools.partial(stacked_and_looped, stack, shape))(tokens(1)[0]))
        path = "blocks/" + "layers/" * len(shape)
        with pytest.raises(ValueError, match=re.escape(f"picks the vectors ['{path}norm1/scale', '{path}norm2/scale']")):
            jax.eval_shape(functools.partial(stacked_muon_vector, stack))
    assert stacked.norm1.scale.axes == (*("layers",) * len(shape), "norm")
    for i, alone in zip(np.ndindex(shape), loop, strict=True):
        for got, want in zip(jax.tree.leaves(stacked), jax.tree.leaves(alone), strict=True):
            np.testing.assert_allclose(got[i], want, rtol=1e-5, atol=1e-6)
    scale = np.linalg.norm(stacked.norm1.scale.value, axis=-1)
    np.testing.assert_allclose(scale, math.sqrt(DIM), rtol=1e-6)
    assert np.abs(stacked.norm1.scale.value - 1).max() > 1e-3


@cpu4
def test_muon_disjoint_packing_matches_one_device() -> None:
    """Under FSDP, Muon packs transposed matrices (up/gate and down) into disjoint slots when that saves a round."""

    def run(shape: tuple[int, int]) -> list[np.ndarray]:
        with jax.set_mesh(mesh(shape)), jm.rules(jm.FSDP):
            mlp = jax.jit(functools.partial(jm.MLP, DIM, 2 * DIM, jax.random.key(0), gated=True))()
            opt = jax.jit(lambda m: jm.Optimizer(m, jm.Muon(jm.constant(0.02), wrt=jm.Param)))(mlp)
            x = jm.global_array(np.random.default_rng(0).standard_normal((BATCH, SEQ, DIM)).astype(np.float32))
            step = jax.jit(lambda o, inp: o.update(jax.grad(lambda m: jnp.mean(jnp.square(m(inp))))(o.model)))
            opt = step(opt, x)
            return [np.asarray(jax.device_get(a)) for a in jax.tree.leaves(opt.model)]

    for got, want in zip(run((1, 4)), run((1, 1)), strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


@cpu4
def test_numerics_and_sharding_edge_cases() -> None:
    """Covers z_loss=0 huge/-inf logits, fused sigmoid float-label guard, Stacked jm.specs, axis-0 NS, bf16 accum/EMA, Module.train property, and Logger(should_log=False)."""
    with jax.set_mesh(mesh((1, 4))), jm.rules(jm.FSDP):
        # 1. softmax_loss / cross_entropy with z_loss=0 never produces 0 * inf = NaN
        z_big = jnp.array([[1e20, 1e20 - 1.0]], jnp.float32, out_sharding=jax.P())
        y0 = jnp.array([0], jnp.int32, out_sharding=jax.P())
        l_big, g_big = jm.losses.softmax_loss(z_big, jax.nn.one_hot(y0, 2, dtype=bool), 0.0)
        assert jnp.isfinite(l_big).all() and jnp.isfinite(g_big).all()
        assert jnp.isfinite(jm.cross_entropy(z_big, jnp.array([[1.0, 0.0]], jnp.float32, out_sharding=jax.P())))
        l_ninf, g_ninf = jm.losses.softmax_loss(jnp.array([[-np.inf, 0.0]], jnp.float32, out_sharding=jax.P()), jax.nn.one_hot(y0, 2, dtype=bool), 0.0)
        assert jnp.isposinf(l_ninf).all() and np.allclose(np.asarray(g_ninf), [[-1.0, 1.0]])

        x = jnp.ones((4, 8), jnp.float32, out_sharding=jax.P("fsdp", None))
        w = jnp.ones((8, 8), jnp.float32, out_sharding=jax.P("fsdp", None))

        # 3. jm.specs on a single layer sliced from jm.Stacked matches its actual PartitionSpec
        stacked = jm.Stacked(lambda k: jm.Linear(8, 16, k, axes=("embed", "mlp"), bias=False), 2, jax.random.key(0))
        layer0 = jax.tree.map(lambda a: a[0], stacked.layers)
        assert jm.specs(layer0, jm.FSDP).w.value == jax.typeof(layer0.w.value).sharding.spec == jax.P("fsdp", None)

        # 4. newton_schulz on an axis-0 sharded batch keeps axis 0 local (no all-gather / all-to-all)
        g3 = jnp.ones((4, 8, 8), jnp.float32, out_sharding=jax.P("fsdp", None, None))
        hlo = str(jax.jit(jm.newton_schulz, static_argnums=1).lower(g3, 5).compile().as_text())
        assert "all-gather(" not in hlo and "all-to-all(" not in hlo

        # 5. accumulate sums bfloat16 microbatches in float32 before casting back
        g_bf = jnp.full((64, 4), 1e-3, jnp.bfloat16, out_sharding=jax.P("fsdp", None))
        acc = jm.accumulate(lambda m, b: jnp.mean(b, axis=0), 16)(None, g_bf)
        assert acc.dtype == jnp.bfloat16 and np.allclose(np.asarray(acc, np.float32), np.asarray(jnp.mean(g_bf.astype(jnp.float32), axis=0).astype(jnp.bfloat16), np.float32), atol=0)

        # 6. AdamW EMA runs in float32 even when mu_dtype and grads are bfloat16
        lin = jm.Linear(8, 8, jax.random.key(0), bias=False, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16)
        opt = jm.Optimizer(lin, jm.AdamW(jm.constant(1e-2), wrt=jm.Param, mu_dtype=jnp.bfloat16))
        opt = opt.replace(state=((opt.state[0][0].replace(w=lin.w.replace(value=jnp.ones((8, 8), jnp.bfloat16, out_sharding=jax.P()))), opt.state[0][1]),))
        opt2 = opt.update(lin.replace(w=lin.w.replace(value=jnp.full((8, 8), 0.05, jnp.bfloat16, out_sharding=jax.P()))))
        assert np.allclose(np.asarray(opt2.state[0][0].w.value, np.float32), float(jnp.bfloat16(0.9 * 1.0 + 0.1 * 0.05)))

        # 7. Module.train ignores non-field properties named training; Logger(should_log=False) queues nothing
        class WithProp(jm.Module):
            p: jm.Param

            @property
            def training(self) -> bool:
                return True

        assert WithProp(jm.Param(jnp.ones(2))).train(False).training
        with jm.Logger(jm.Print(), should_log=False, lag=3) as log:
            log(0, {"loss": jnp.float32(1.0)})
            assert len(log._queue) == 0

        # 8. softmax_loss all--inf row stays finite; integer masks convert to bool cleanly; Conv supports tuple stride/padding
        l_all_ninf, g_all_ninf = jm.losses.softmax_loss(jnp.array([[-np.inf, -np.inf]], jnp.float32, out_sharding=jax.P()), jnp.zeros((1, 2), bool, out_sharding=jax.P()), 0.0)
        assert jnp.isfinite(l_all_ninf).all() and jnp.isfinite(g_all_ninf).all()
        z_var = jnp.array([[1.0, 0.0], [0.0, 2.0], [3.0, 0.0], [0.0, 4.0]], jnp.float32, out_sharding=jax.P("fsdp", None))
        y_var = jnp.array([0, 1, 0, 1], jnp.int32, out_sharding=jax.P("fsdp"))
        m_int = jnp.array([2, 1, 0, 2], jnp.int32, out_sharding=jax.P("fsdp"))
        assert jnp.allclose(jm.cross_entropy(z_var, y_var, mask=m_int), jm.cross_entropy(z_var, y_var, mask=m_int.astype(bool)))
        _, ok_int = jm.fused_loss(x, jnp.zeros((4,), jnp.int32, out_sharding=jax.P("fsdp")), w, losses.sigmoid_loss, mask=m_int)
        assert ok_int.dtype == jnp.bool_ and np.array_equal(np.asarray(jax.device_get(ok_int)), [True, True, False, True])
        conv = jm.Conv(2, 4, (3, 3), jax.random.key(0), stride=(1, 2), padding=((1, 1), (0, 0)))
        assert conv(jnp.ones((4, 6, 6, 2), jnp.float32, out_sharding=jax.P("fsdp", None, None, None))).shape == (4, 6, 2, 4)

        # 9. Softmax paper (arXiv:2610.31642): soft-target collapse/cancellation/offset, softmax_loss z_loss, masked NaN labels
        z_hi = jnp.array([[20.0, 0.0, -1.0, -2.0]], jnp.float32, out_sharding=jax.P())
        p_hot = jnp.array([[1.0, 0.0, 0.0, 0.0]], jnp.float32, out_sharding=jax.P())
        l_soft, g_soft = jax.value_and_grad(jm.cross_entropy)(z_hi, p_hot)
        l_hard, g_hard = jax.value_and_grad(jm.cross_entropy)(z_hi, jnp.array([0], jnp.int32, out_sharding=jax.P()))
        assert np.allclose(np.asarray(l_soft), np.asarray(l_hard), rtol=1e-5)
        assert np.allclose(np.asarray(g_soft), np.asarray(g_hard), rtol=1e-5) and abs(float(jnp.sum(g_soft))) < 1e-14
        # Distillation at large margin: student=[20.5, ...] vs teacher=[20.0, ...] keeps exact non-zero gradient & zero-sum
        z_s = jnp.array([[20.5, 0.0, -1.0, -2.0]], jnp.float32, out_sharding=jax.P())
        p_t = jax.nn.softmax(z_hi)
        g_dist = np.asarray(jax.grad(jm.cross_entropy)(z_s, p_t))[0]
        assert np.isclose(g_dist[0], 1.2191083e-9, rtol=1e-4) and abs(float(g_dist.sum())) < 1e-14
        # Large-offset soft CE avoids catastrophic cancellation
        z_off = jnp.array([[1e6 + 2.0, 1e6 + 1.0, 1e6, 1e6 - 1.0]], jnp.float32, out_sharding=jax.P())
        p_mix = jnp.array([[0.7, 0.2, 0.05, 0.05]], jnp.float32, out_sharding=jax.P())
        assert np.isclose(float(jm.cross_entropy(z_off, p_mix)), 0.8901897, rtol=1e-5)
        # softmax_loss with z_loss > 0 stays exact when target is -inf or -1e9
        l_inf_z, g_inf_z = jm.losses.softmax_loss(jnp.array([-np.inf, 0.0, 1.0], jnp.float32, out_sharding=jax.P()), jnp.array([True, False, False], out_sharding=jax.P()), 0.01)
        assert np.isposinf(float(l_inf_z)) and np.all(np.isfinite(np.asarray(g_inf_z)))
        _, g_neg_z = jm.losses.softmax_loss(jnp.array([-1e9, 1.0, 1.0], jnp.float32, out_sharding=jax.P()), jnp.array([True, False, False], out_sharding=jax.P()), 0.01)
        assert np.allclose(np.asarray(g_neg_z), [-1.0, 0.5169315, 0.5169315], rtol=1e-5)
        # Masked NaN soft labels produce finite loss and zero gradient on masked rows
        p_nan = jnp.array([[np.nan, np.nan], [0.5, 0.5]], jnp.float32, out_sharding=jax.P())
        z_2 = jnp.array([[1.0, 0.0], [0.0, 1.0]], jnp.float32, out_sharding=jax.P())
        m_2 = jnp.array([False, True], out_sharding=jax.P())
        assert np.all(np.isfinite(np.asarray(jax.grad(jm.cross_entropy)(z_2, p_nan, mask=m_2))))
        assert np.all(np.isfinite(np.asarray(jax.grad(jm.sigmoid_cross_entropy)(z_2, p_nan, mask=m_2[:, None]))))

        # Tied-max soft CE avoids cancellation and keeps exact zero-sum gradient; Hyperball handles zero grad in 2 coalesced all-reduces
        z_tie = jnp.array([[20.0, 20.0, 0.0, -1.0]], jnp.float32, out_sharding=jax.P())
        p_tie = jnp.array([[0.5, 0.5, 0.0, 0.0]], jnp.float32, out_sharding=jax.P())
        g_tie = np.asarray(jax.grad(jm.cross_entropy)(z_tie, p_tie))[0]
        assert g_tie[0] < 0.0 and np.isclose(g_tie[0], g_tie[1], rtol=1e-6) and abs(float(g_tie.sum())) < 1e-14
        hb_lin = jm.Linear(8, 8, jax.random.key(1), bias=False, axes=("embed", "mlp"))
        hb_opt = jm.Optimizer(hb_lin, jm.Hyperball(jm.SGD(jm.constant(0.1), wrt=jm.Param)))
        hb_zero_g = jax.tree.map(jnp.zeros_like, hb_lin)
        hb_step = jax.jit(lambda o, g: o.update(g))
        hb_comp = hb_step.lower(hb_opt, hb_zero_g).compile()
        assert str(hb_comp.as_text()).count("all-reduce(") == 2
        hb_out = hb_comp(hb_opt, hb_zero_g)
        np.testing.assert_allclose(np.asarray(jax.device_get(hb_out.model.w.value)), np.asarray(jax.device_get(hb_lin.w.value)), rtol=1e-6, atol=1e-6)

        # Granular kv_heads rules allow MQA (kv_heads=1) on TP without sharding kv_heads; activation_length enables sequence parallelism
        mqa_rules = jm.TP | {"kv_heads": None, "activation_kv_heads": None}
        with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(mqa_rules):
            mqa = jax.jit(functools.partial(jm.Attention, DIM, jax.random.key(0), heads=HEADS, kv_heads=1, head_dim=DIM // HEADS))()
            x_mqa = jm.global_array(np.ones((BATCH, SEQ, DIM), np.float32))
            assert jax.jit(lambda a, inp: a(inp, is_causal=True))(mqa, x_mqa).shape == (BATCH, SEQ, DIM)
        sp_rules = jm.TP | {"activation_length": "tp"}
        with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(sp_rules):
            sp_emb = jax.jit(functools.partial(jm.Embed, VOCAB, DIM, jax.random.key(0)))()
            sp_mlp = jax.jit(functools.partial(jm.MLP, DIM, 2 * DIM, jax.random.key(1), gated=True))()
            sp_ids = jm.global_array(np.zeros((BATCH, SEQ), np.int32), jm.spec(("activation_batch", "activation_length")))
            sp_out = jax.jit(lambda e, m, i: jm.Dropout(0.1)(m(e(i)), jax.random.key(2)))(sp_emb, sp_mlp, sp_ids)
            assert jax.typeof(sp_out).sharding.spec == jax.P(("data", "fsdp"), "tp", None)

        # 10. Strict API checks: mandatory arguments and fail-fast validation
        attn_any: Any = jm.Attention(8, jax.random.key(0), heads=2, kv_heads=2, head_dim=4)
        drop_any: Any = jm.Dropout(0.1)
        x_a = jnp.ones((4, 2, 8), out_sharding=jm.spec(("activation_batch", "activation_length", "activation_embed")))
        with pytest.raises(TypeError):
            attn_any(x_a)
        with pytest.raises(TypeError):
            drop_any.train()
        with pytest.raises(ValueError, match="divisible by kv_heads"):
            jm.Attention(8, jax.random.key(0), heads=3, kv_heads=2, head_dim=4)
        with pytest.raises(ValueError, match="divisible by groups"):
            jm.Conv(3, 4, (3,), jax.random.key(0), groups=2)
        with pytest.raises(ValueError, match="even"):
            jm.rope_tables(4, 3)
        # accumulate(steps=1) fast path matches steps=2 on full batch and folds key with 0
        acc1 = jm.accumulate(lambda m, b, k: (jnp.sum(m(b, k)), jnp.int32(3)), 1)
        out1, cnt1 = jax.jit(acc1)(jm.Dropout(0.5), x_a, jax.random.key(7))
        ref1 = jax.jit(lambda m, b, k: jnp.sum(m(b, jax.random.fold_in(k, jnp.int32(0)))))(jm.Dropout(0.5), x_a, jax.random.key(7))
        assert np.allclose(np.asarray(out1), np.asarray(ref1)) and cnt1.dtype == jnp.float32 and float(cnt1) == 3.0
        with jm.rules(jm.REPLICATED):
            assert jax.typeof(jm.global_array(np.ones((4, 2), np.float32))).sharding.spec == jax.P(None, None)
        with tempfile.TemporaryDirectory() as d, jm.Checkpoints(d, every=2) as ck:
            assert not ck.save(1, {"w": jnp.ones(1, out_sharding=jax.P())})
            assert ck.save(2, {"w": jnp.ones(1, out_sharding=jax.P())})

        # 11. apply_rope shape validation, kv_rope asymmetric positions, Logger(position=...), unscaled RMSNorm & callable qk_norm
        with pytest.raises(ValueError, match="4 positions for a seq of 8"):
            jm.apply_rope(jnp.ones((1, 8, 2, 4), out_sharding=jax.P()), jm.rope_tables(4, 4))
        q_r, k_r = jm.rope_tables(jnp.array([10, 11], out_sharding=jax.P()), 4), jm.rope_tables(jnp.array([0, 1, 2, 3], out_sharding=jax.P()), 4)
        q_in = jnp.ones((4, 2, 8), out_sharding=jax.P("fsdp", None, None))
        k_in = jm.global_array(np.arange(4 * 4 * 8, dtype=np.float32).reshape(4, 4, 8) / 32.0)
        a_bthk = jm.Attention(8, jax.random.key(0), heads=2, kv_heads=2, head_dim=4, qk_norm=functools.partial(jm.RMSNorm, use_scale=False, eps=1e-5))
        a_bhtk = jm.Attention(8, jax.random.key(0), heads=2, kv_heads=2, head_dim=4, qk_norm=functools.partial(jm.RMSNorm, use_scale=False, eps=1e-5), impl=HeadMajorXla())
        assert isinstance(a_bthk.q_norm, jm.RMSNorm) and a_bthk.q_norm.scale is None and jm.count(a_bthk.q_norm) == 0
        y_bthk, y_bhtk = a_bthk(q_in, k_in, is_causal=False, rope=(q_r, k_r)), a_bhtk(q_in, k_in, is_causal=False, rope=(q_r, k_r))
        assert np.allclose(np.asarray(jax.device_get(y_bthk)), np.asarray(jax.device_get(y_bhtk)), atol=1e-5)
        logged: list[tuple[int, jm.Values]] = []

        class Capture(jm.Sink):
            def log(self, step: int, values: jm.Values) -> None:
                logged.append((step, values))

        sched = jm.linear(start=1.0, end=0.0, steps=100)
        with jm.Logger(Capture(), should_log=True, lag=0, lr=sched) as log:
            log(1, {"loss": jnp.float32(1.0)}, position=25)
            log(2, {"loss": jnp.float32(0.5)}, position=jnp.float32(50.0))
        assert [s for s, _ in logged] == [1, 2]
        assert np.isclose(logged[0][1]["lr"], 0.75) and np.isclose(logged[1][1]["lr"], 0.5) and "step_time" in logged[1][1]

        # 12. softmax_loss all--inf with active hot stays finite; schedules keep float64 precision at 23B positions on host
        l_ninf_hot, g_ninf_hot = jm.losses.softmax_loss(jnp.array([[-np.inf, -np.inf]], jnp.float32, out_sharding=jax.P()), jnp.array([[True, False]], out_sharding=jax.P()), 0.0)
        assert jnp.isfinite(l_ninf_hot).all() and jnp.isfinite(g_ninf_hot).all()
        big_wsd = jm.wsd(peak=1.0, warmup=1000, steps=23_000_010_000, decay=20_000)
        assert np.isclose(float(big_wsd.np(23_000_000_000)), 0.5, atol=1e-6)

        # 13. Muon handles mixed stacked (batch-sharded) + unstacked matrices with matching (shape, mesh_axes)
        class MixedStack(jm.Module):
            single: jm.Param
            stacked: jm.Param

        r_mix = np.random.default_rng(11)
        w1 = r_mix.standard_normal((8, 8)).astype(np.float32)
        w4 = r_mix.standard_normal((4, 8, 8)).astype(np.float32)
        g1 = r_mix.standard_normal((8, 8)).astype(np.float32)
        g4 = r_mix.standard_normal((4, 8, 8)).astype(np.float32)
        mixed = MixedStack(
            jm.Param(jnp.asarray(w1, out_sharding=jax.P("fsdp", None))),
            jm.Param(jnp.asarray(w4, out_sharding=jax.P("fsdp", None, None)), axes=("layers", None, None)),
        )
        grads_m = MixedStack(
            jm.Param(jnp.asarray(g1, out_sharding=jax.P("fsdp", None))),
            jm.Param(jnp.asarray(g4, out_sharding=jax.P("fsdp", None, None)), axes=("layers", None, None)),
        )
        opt_m = jax.jit(lambda m: jm.Optimizer(m, jm.Muon(jm.constant(0.1), wrt=jm.Param)))(mixed)
        opt_m2 = jax.jit(lambda o, g: o.update(g))(opt_m, grads_m)
        # Also test stacked P("fsdp", "tp", None) + unstacked P(None, "tp", None) on a 2x2 (fsdp, tp) mesh
        with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(jm.TP):
            mixed_tp = MixedStack(
                jm.Param(jnp.asarray(w1, out_sharding=jax.P("tp", None))),
                jm.Param(jnp.asarray(w4[:2], out_sharding=jax.P("fsdp", "tp", None)), axes=("layers", "mlp", None)),
            )
            grads_tp = MixedStack(
                jm.Param(jnp.asarray(g1, out_sharding=jax.P("tp", None))),
                jm.Param(jnp.asarray(g4[:2], out_sharding=jax.P("fsdp", "tp", None)), axes=("layers", "mlp", None)),
            )
            opt_tp = jax.jit(lambda m: jm.Optimizer(m, jm.Muon(jm.constant(0.1), wrt=jm.Param)))(mixed_tp)
            opt_tp2 = jax.jit(lambda o, g: o.update(g))(opt_tp, grads_tp)
        with jax.set_mesh(mesh((1, 1))), jm.rules(jm.REPLICATED):
            ref_m = MixedStack(jm.Param(jnp.asarray(w1)), jm.Param(jnp.asarray(w4), axes=("layers", None, None)))
            ref_g = MixedStack(jm.Param(jnp.asarray(g1)), jm.Param(jnp.asarray(g4), axes=("layers", None, None)))
            ref_m2 = jax.jit(lambda m, g: jm.Optimizer(m, jm.Muon(jm.constant(0.1), wrt=jm.Param)).update(g))(ref_m, ref_g)
        assert np.allclose(np.asarray(jax.device_get(opt_m2.model.single.value)), np.asarray(jax.device_get(ref_m2.model.single.value)), atol=1e-5)
        assert np.allclose(np.asarray(jax.device_get(opt_m2.model.stacked.value)), np.asarray(jax.device_get(ref_m2.model.stacked.value)), atol=1e-5)
        assert np.allclose(np.asarray(jax.device_get(opt_tp2.model.single.value)), np.asarray(jax.device_get(ref_m2.model.single.value)), atol=1e-5)
        assert np.allclose(np.asarray(jax.device_get(opt_tp2.model.stacked.value)), np.asarray(jax.device_get(ref_m2.model.stacked.value))[:2], atol=1e-5)


@cpu4
def test_ema_tracks_params_with_constant_and_schedule_decay() -> None:
    """jm.EMA averages Params in float32, copies BatchStat, preserves explicit shardings, supports donation & checkpoints."""

    class WithBN(jm.Module):
        lin: jm.Linear
        bn: jm.BatchNorm

        def __init__(self, key: jax.Array) -> None:
            self.lin = jm.Linear(8, 16, key, axes=("embed", "mlp"), dtype=jnp.bfloat16, param_dtype=jnp.bfloat16)
            self.bn = jm.BatchNorm(16, momentum=0.5, dtype=jnp.bfloat16, param_dtype=jnp.float32)

        def __call__(self, x: jax.Array) -> tuple[jax.Array, "WithBN"]:
            y, bn = self.bn(self.lin(x))
            return y, self.replace(bn=bn)

    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(jm.TP):
        sched = jm.linear(start=0.5, end=1.0, steps=10)

        def init_all() -> tuple[jm.Optimizer[WithBN], jm.EMA[WithBN], jm.EMA[WithBN]]:
            m = WithBN(jax.random.key(0))
            return jm.Optimizer(m, jm.AdamW(jm.constant(1e-2), wrt=jm.Param)), jm.EMA(m, jm.constant(0.9)), jm.EMA(m, sched)

        @jax.jit(donate_argnums=(0, 1, 2))
        def step(opt: jm.Optimizer[WithBN], ema_f: jm.EMA[WithBN], ema_s: jm.EMA[WithBN], x: jax.Array, pos: jax.Array) -> tuple[jm.Optimizer[WithBN], jm.EMA[WithBN], jm.EMA[WithBN]]:
            def loss_fn(m: WithBN) -> tuple[jax.Array, WithBN]:
                y, m2 = m(x)
                return jnp.mean(y.astype(jnp.float32) ** 2), m2

            (_, m2), g = jax.value_and_grad(loss_fn, has_aux=True)(opt.model)
            opt = opt.update(g, m2)
            return opt, ema_f.update(opt.model), ema_s.update(opt.model, position=pos)

        opt, ema_f, ema_s = jax.jit(init_all)()
        w0 = np.asarray(jax.device_get(opt.model.lin.w.value), np.float32)
        x = jm.global_array(np.random.default_rng(2).standard_normal((8, 8)).astype(np.float32))
        comp_ema = step.lower(opt, ema_f, ema_s, x, jnp.float32(5.0)).compile()
        opt, ema_f, ema_s = comp_ema(opt, ema_f, ema_s, x, jnp.float32(5.0))  # sched(5) = 0.75
        w1 = np.asarray(jax.device_get(opt.model.lin.w.value), np.float32)
        assert jax.typeof(ema_f.model.lin.w.value).sharding.spec == jax.P("tp", "fsdp")
        assert int(ema_f.step) == 1 and int(ema_s.step) == 1
        d9 = np.float32(0.9)
        np.testing.assert_allclose(np.asarray(jax.device_get(ema_f.model.lin.w.value), np.float32), np.asarray(jnp.bfloat16(d9 * w0 + (np.float32(1.0) - d9) * w1), np.float32), atol=0)
        np.testing.assert_allclose(np.asarray(jax.device_get(ema_s.model.lin.w.value), np.float32), np.asarray(jnp.bfloat16(np.float32(0.75) * w0 + np.float32(0.25) * w1), np.float32), atol=0)
        # BatchStat is copied from model, not EMA-blended
        np.testing.assert_array_equal(jax.device_get(ema_f.model.bn.mean.value), jax.device_get(opt.model.bn.mean.value))
        np.testing.assert_array_equal(jax.device_get(ema_f.model.bn.var.value), jax.device_get(opt.model.bn.var.value))
        # Checkpoint round-trip reuses compiled step with zero recompile
        with tempfile.TemporaryDirectory() as d, jm.Checkpoints(d, every=1) as ck:
            ck.save(1, (opt, ema_f, ema_s), force=True)
            ck.orbax.wait()
            restored = ck.load(jax.eval_shape(init_all))
            assert jax.tree.structure(restored) == jax.tree.structure((opt, ema_f, ema_s))
            comp_ema(*restored, x, jnp.float32(6.0))


@cpu4
def test_edge_case_validations_and_precision_options() -> None:
    """Verify Linear, MLP, Attention, and Conv precision/dtype options, unreduced scan sums, soft class masks, Conv 4D, and Checkpoints."""
    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(jm.FSDP):
        x = jm.global_array(np.random.default_rng(0).standard_normal((8, 16)).astype(np.float32))
        lin_f32_out = jm.Linear(16, 12, jax.random.key(0), dtype=jnp.bfloat16, param_dtype=jnp.float32, preferred_element_type=jnp.float32)
        assert lin_f32_out.b is not None
        fine_bias = jnp.full((12,), 1.0001234, jnp.float32, out_sharding=jax.P())
        lin_f32_out = lin_f32_out.replace(b=lin_f32_out.b.replace(value=fine_bias))
        y_f32 = jax.jit(lin_f32_out)(x)
        ref_f32 = jnp.dot(x.astype(jnp.bfloat16), lin_f32_out.w.value.astype(jnp.bfloat16).T, preferred_element_type=jnp.float32) + fine_bias
        assert y_f32.dtype == jnp.float32
        np.testing.assert_array_equal(jax.device_get(y_f32), jax.device_get(ref_f32))
        jaxpr_str = str(jax.make_jaxpr(lin_f32_out)(x))
        assert "preferred_element_type=float32" in jaxpr_str and "bf16[" in jaxpr_str
        lin_bf16_out = jm.Linear(16, 12, jax.random.key(0), dtype=jnp.float32, preferred_element_type=jnp.bfloat16, precision="highest")
        assert jax.jit(lin_bf16_out)(x).dtype == jnp.bfloat16 and "HIGHEST" in str(jax.make_jaxpr(lin_bf16_out)(x))
        mlp_mixed = jm.MLP(
            16,
            32,
            jax.random.key(2),
            gated=True,
            w_init=jax.nn.initializers.constant(1.0),
            down_init=jax.nn.initializers.constant(0.25),
            dtype=jnp.bfloat16,
            preferred_element_type=jnp.float32,
            precision="highest",
        )
        assert mlp_mixed.up.precision == "highest" and mlp_mixed.down.preferred_element_type == jnp.float32
        assert np.allclose(np.asarray(jax.device_get(mlp_mixed.up.w.value)), 1.0)
        assert np.allclose(np.asarray(jax.device_get(mlp_mixed.down.w.value)), 0.25)
        assert jax.jit(mlp_mixed)(x).dtype == jnp.float32
        attn = jm.Attention(
            16,
            jax.random.key(1),
            heads=2,
            kv_heads=2,
            head_dim=8,
            w_init=jax.nn.initializers.constant(1.0),
            out_init=jax.nn.initializers.constant(0.5),
            impl=HeadMajorXla(),
            dtype=jnp.bfloat16,
            preferred_element_type=jnp.float32,
            precision="highest",
        )
        assert np.allclose(np.asarray(jax.device_get(attn.q.w.value)), 1.0) and np.allclose(np.asarray(jax.device_get(attn.out.w.value)), 0.5)
        assert jax.jit(lambda a, inp: a(inp, is_causal=False))(attn, jm.global_array(np.ones((4, 4, 16), np.float32))).dtype == jnp.float32
        conv_f32 = jm.Conv(2, 4, (3, 3), jax.random.key(3), dtype=jnp.bfloat16, param_dtype=jnp.float32, preferred_element_type=jnp.float32, precision="highest")
        assert conv_f32.b is not None
        conv_f32 = conv_f32.replace(b=conv_f32.b.replace(value=jnp.full((4,), 1.0001234, jnp.float32, out_sharding=jax.P())))
        x_conv = jm.global_array(np.ones((4, 4, 4, 2), np.float32))
        y_conv = jax.jit(conv_f32)(x_conv)
        conv_jaxpr = str(jax.make_jaxpr(conv_f32)(x_conv))
        assert y_conv.dtype == jnp.float32 and "preferred_element_type=float32" in conv_jaxpr and "HIGHEST" in conv_jaxpr and "bf16[" in conv_jaxpr

        xf = jnp.ones((32, 8), jnp.bfloat16, out_sharding=jax.P(("data", "fsdp"), None))
        wf = jnp.ones((64, 8), jnp.float32, out_sharding=jax.P("fsdp", None))
        yf = jnp.zeros((32,), jnp.int32, out_sharding=jax.P(("data", "fsdp")))
        bf = jnp.float32(0.0)
        hlo = str(jax.jit(jax.value_and_grad(lambda a, w, b: jm.fused_sigmoid_cross_entropy(a, yf, w, bias=b, chunk=2), argnums=(0, 1, 2))).lower(xf, wf, bf).compile().as_text())
        assert not any("all-reduce(" in line and "while/body" in line for line in hlo.splitlines())

        z_pad = jnp.array([[1.0, 2.0, 100.0, 100.0]], jnp.float32, out_sharding=jax.P())
        p_pad = jnp.array([[0.3, 0.7, 99.0, -5.0]], jnp.float32, out_sharding=jax.P())
        l_pad, g_pad = jax.value_and_grad(lambda z: jm.cross_entropy(z, p_pad, classes=2, z_loss=0.01))(z_pad)
        l_ref, g_ref = jax.value_and_grad(lambda z: jm.cross_entropy(z, p_pad[:, :2], z_loss=0.01))(z_pad[:, :2])
        np.testing.assert_allclose(np.asarray(l_pad), np.asarray(l_ref), rtol=1e-6)
        np.testing.assert_allclose(np.asarray(g_pad)[:, :2], np.asarray(g_ref), rtol=1e-6)
        np.testing.assert_array_equal(np.asarray(g_pad)[:, 2:], 0.0)

        conv4d = jm.Conv(2, 4, (2, 2, 2, 2), jax.random.key(0))
        assert conv4d(jnp.ones((4, 3, 3, 3, 3, 2), jnp.float32, out_sharding=jax.P("fsdp", None, None, None, None, None))).shape == (4, 3, 3, 3, 3, 4)
        with pytest.raises(ValueError, match="groups"):
            jm.Conv(2, 4, (3,), jax.random.key(0), groups=0)
        with pytest.raises(ValueError, match="kernel"):
            jm.Conv(2, 4, (), jax.random.key(0))

        with pytest.raises(ValueError, match="positive and even"):
            jm.rope_tables(4, 0)

        with tempfile.TemporaryDirectory() as d:
            with jm.Checkpoints(pathlib.Path(d), every=1) as ck:
                ck.save(1, {"w": jnp.ones(4, out_sharding=jax.P())}, data=jm.PerProcess({"k": 7}), force=True)
                ck.orbax.wait()
                ck.orbax.reload()
                assert ck.latest == 1
                loaded_pp = ck.load_data(jm.PerProcess())
                assert loaded_pp is not None and loaded_pp.value == {"k": 7}
                with pytest.raises(ocp.training.errors.StepNotFoundError):
                    ck.data(step=999)


def plain_attention(attn: jm.Attention, q: np.ndarray, k: np.ndarray, v: np.ndarray, ropes: Sequence[Any] = ()) -> np.ndarray:
    """Multi-head attention in float64 numpy: q, k and v through their projections, softmax of the scaled scores, then out.

    Given ropes, the rope tables of q and of k, the heads of q and of k are rotated by them.
    """

    def linear(lin: jm.Linear, x: np.ndarray) -> np.ndarray:
        assert lin.b is not None
        return x @ np.asarray(lin.w.value, np.float64).T + np.asarray(lin.b.value, np.float64)

    def heads(lin: jm.Linear, x: np.ndarray) -> np.ndarray:
        y = linear(lin, x).reshape(*x.shape[:-1], -1, attn.head_dim)
        return np.repeat(y, attn.heads // y.shape[2], axis=2)

    q, k, v = heads(attn.q, q), heads(attn.k, k), heads(attn.v, v)
    if ropes:
        q, k = rotated(q, ropes[0]), rotated(k, ropes[1])
    scores = np.einsum("bqhd,bkhd->bhqk", q, k) * attn.head_dim**-0.5
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    context = np.einsum("bhqk,bkhd->bqhd", weights / weights.sum(axis=-1, keepdims=True), v)
    return linear(attn.out, context.reshape(*context.shape[:2], -1))


@cpu4
@pytest.mark.parametrize("kv_heads", [HEADS, 2])
@pytest.mark.parametrize("inputs", [1, 2, 3], ids=["self-attention", "cross-attention-shared-kv", "cross-attention"])
def test_attention_matches_plain_numpy(inputs: int, kv_heads: int) -> None:
    """Attention matches separate q, k and v projections, then softmax attention, then out, in float64 numpy.

    Self-attention takes q. Cross-attention takes keys of another length, which also give the values, or keys and
    values. With kv_heads=2 (GQA), each key and value head serves two query heads.
    """
    r = np.random.default_rng(0)
    q, k, v = (r.standard_normal((BATCH, seq, DIM)).astype(np.float32) for seq in (SEQ, SEQ // 2, SEQ // 2))
    given = (q, k, v)[:inputs]
    with jax.set_mesh(mesh()):
        attn = jax.jit(functools.partial(jm.Attention, DIM, jax.random.key(0), heads=HEADS, kv_heads=kv_heads, head_dim=DIM // HEADS, bias=True))()
        if inputs == 1:
            got = jax.device_get(jax.jit(lambda a, x: a(x, is_causal=False))(attn, jm.global_array(q)))
        elif inputs == 2:
            got = jax.device_get(jax.jit(lambda a, qi, ki: a(qi, ki, is_causal=False))(attn, jm.global_array(q), jm.global_array(k)))
        else:
            got = jax.device_get(jax.jit(lambda a, qi, ki, vi: a(qi, ki, vi, is_causal=False))(attn, jm.global_array(q), jm.global_array(k), jm.global_array(v)))
    np.testing.assert_allclose(got, plain_attention(jax.device_get(attn), q, given[1 % inputs], given[-1]), rtol=0, atol=1e-5)


class Softmax:
    """Softmax attention in jnp, with no mask, in the layout "bhtk": q, k and v are (batch, heads, seq, head_dim)."""

    layout: ClassVar[Literal["bthk", "bhtk"]] = "bhtk"

    def __call__(self, q: jax.Array, k: jax.Array, v: jax.Array, mask: Any = None, segment_ids: Any = None, *, is_causal: bool, scale: float) -> jax.Array:
        return jnp.einsum("bhqk,bhkd->bhqd", jax.nn.softmax(jnp.einsum("bhqd,bhkd->bhqk", q * scale, k)), v)


def rotated(x: np.ndarray, rope: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """x (batch, seq, heads, head_dim) rotated by rope's tables, (seq, head_dim) or (batch, seq, head_dim), in f64."""
    cos, sin = (np.asarray(r, np.float64)[..., None, :] for r in rope)
    x1, x2 = np.split(x, 2, axis=-1)
    return np.concatenate((x1 * cos - x2 * sin, x2 * cos + x1 * sin), axis=-1)


def roped_cross_attention(attn: jm.Attention, q: jax.Array, k: jax.Array, q_positions: jax.Array, k_positions: jax.Array) -> jax.Array:
    """attn of q over k, with the rope tables of the queries' and of the keys' positions."""
    return attn(q, k, is_causal=False, rope=(jm.rope_tables(q_positions, attn.head_dim), jm.rope_tables(k_positions, attn.head_dim)))


@cpu4
@pytest.mark.parametrize("impl", [jm.attention.Xla(), Softmax()], ids=["bthk", "bhtk"])
@pytest.mark.parametrize("per_row", [False, True], ids=["one-table", "a-table-per-row"])
def test_cross_attention_rotates_the_queries_and_the_keys_by_their_own_positions(impl: jm.attention.Kernel, per_row: bool) -> None:
    """Cross-attention with a `(q, kv)` rope tuple matches float64 numpy with each side rotated by its own positions."""
    r = np.random.default_rng(0)
    q, k = r.standard_normal((BATCH, 4, DIM)).astype(np.float32), r.standard_normal((BATCH, SEQ, DIM)).astype(np.float32)
    shift = r.integers(0, 100, (BATCH, 1)) if per_row else 0
    q_positions, k_positions = (np.asarray(shift + np.arange(a, b), np.int32) for a, b in ((SEQ, SEQ + 4), (0, SEQ)))
    with jax.set_mesh(mesh()):
        attn = jax.jit(functools.partial(jm.Attention, DIM, jax.random.key(0), heads=HEADS, kv_heads=HEADS, head_dim=DIM // HEADS, bias=True, impl=impl))()
        spec = jax.P(("data", "fsdp")) if per_row else jax.P()
        positions = jm.global_array(q_positions, spec), jm.global_array(k_positions, spec)
        got = jax.device_get(jax.jit(roped_cross_attention)(attn, jm.global_array(q), jm.global_array(k), *positions))
        tables = [jax.device_get(jm.rope_tables(p, attn.head_dim)) for p in positions]
        with pytest.raises(ValueError, match="16 positions for a seq of 4"):
            attn(jm.global_array(q), is_causal=False, rope=jm.rope_tables(SEQ, attn.head_dim))
    np.testing.assert_allclose(got, plain_attention(jax.device_get(attn), q, k, k, tables), rtol=0, atol=1e-5)


@cpu4
def test_head_major_weights_go_where_the_heads_of_the_activations_go() -> None:
    """A "bhtk" Attention compiles with no all-to-all under rules that give "activation_heads" a mesh axis that the batch takes.

    The batch takes "fsdp", so the heads of the activations are split over "tp" alone, and so are the heads of each
    weight after its reshape. A weight with its heads on "tp" and "fsdp" would move by all-to-all.
    """
    rules = jm.DP | {"embed": "fsdp", "heads": "tp", "kv_heads": "tp", "activation_heads": ("tp", "fsdp"), "activation_kv_heads": ("tp", "fsdp")}
    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(rules):
        attn = jax.jit(functools.partial(jm.Attention, DIM, jax.random.key(0), heads=HEADS, kv_heads=HEADS, head_dim=DIM // HEADS, impl=HeadMajor()))()
        x = jm.global_array(np.ones((BATCH, SEQ, DIM), np.float32))
        text = str(jax.jit(jax.value_and_grad(lambda attn, x: jnp.sum(attn(x, is_causal=True) ** 2))).lower(attn, x).compile().as_text())
    assert "all-to-all" not in text


@dataclasses.dataclass(frozen=True)
class HeadMajorXla:
    """dot_product_attention in the "bhtk" layout, supporting MHA, GQA and cross-attention."""

    layout: ClassVar[Literal["bthk", "bhtk"]] = "bhtk"

    def __call__(self, q: jax.Array, k: jax.Array, v: jax.Array, mask: Any = None, segment_ids: Any = None, *, is_causal: bool, scale: float) -> jax.Array:
        q, k, v = (jnp.swapaxes(t, 1, 2) for t in (q, k, v))
        return jnp.swapaxes(jax.nn.dot_product_attention(q, k, v, mask=mask, scale=scale, is_causal=is_causal), 1, 2)


def reference_attention(attn: jm.Attention, q: jax.Array, k: jax.Array | None = None, v: jax.Array | None = None, *, is_causal: bool = False, rope: jm.layers.Rope | None = None) -> jax.Array:
    """Reference Attention in "bthk" layout using plain Linear calls."""
    k = q if k is None else k
    v = k if v is None else v
    qh = attn.q(q).reshape(*q.shape[:-1], attn.heads, attn.head_dim)
    kh = attn.k(k).reshape(*k.shape[:-1], attn.kv_heads, attn.head_dim)
    vh = attn.v(v).reshape(*v.shape[:-1], attn.kv_heads, attn.head_dim)
    if attn.q_norm is not None and attn.k_norm is not None:
        qh, kh = attn.q_norm(qh), attn.k_norm(kh)
    if rope is not None:
        qh, kh = jm.apply_rope(qh, rope, "bthk"), jm.apply_rope(kh, rope, "bthk")
    ctx = jax.nn.dot_product_attention(qh, kh, vh, scale=attn.head_dim**-0.5, is_causal=is_causal)
    return attn.out(ctx.reshape(*q.shape[:-1], attn.heads * attn.head_dim))


@functools.cache
def _topo_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r = np.random.default_rng(0)
    return (
        r.standard_normal((BATCH, SEQ, DIM)).astype(np.float32),
        r.standard_normal((BATCH, SEQ // 2, DIM)).astype(np.float32),
        r.standard_normal((BATCH, SEQ // 2, DIM)).astype(np.float32),
        r.standard_normal((BATCH, SEQ, DIM)).astype(np.float32),
    )


@functools.partial(jax.jit, static_argnums=(5,))
def _ref_attn_vg(a: jm.Attention, q_in: jax.Array, k_in: jax.Array | None, v_in: jax.Array | None, wt: jax.Array, is_causal: bool, rope: Any) -> Any:
    def loss(a_: jm.Attention, q_: jax.Array, k_: jax.Array | None, v_: jax.Array | None) -> tuple[jax.Array, jax.Array]:
        y = reference_attention(a_, q_, k_, v_, is_causal=is_causal, rope=rope)
        return jnp.mean(y * wt), y

    return jax.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True, allow_int=True)(a, q_in, k_in, v_in)


@jax.jit
def _run_attn_vg(a: jm.Attention, q_in: jax.Array, k_in: jax.Array | None, v_in: jax.Array | None, wt: jax.Array, rope: Any) -> Any:
    def loss(a_: jm.Attention, q_: jax.Array, k_: jax.Array | None, v_: jax.Array | None) -> tuple[jax.Array, jax.Array]:
        y = a_(q_, is_causal=True, rope=rope) if k_ is None else a_(q_, k_, v_, is_causal=False)
        return jnp.mean(y * wt), y

    return jax.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True, allow_int=True)(a, q_in, k_in, v_in)


@jax.jit
def _run_mlp_vg(m: jm.MLP, x_in: jax.Array, wt: jax.Array) -> Any:
    def loss(m_: jm.MLP, x_: jax.Array) -> tuple[jax.Array, jax.Array]:
        y = m_(x_)
        return jnp.mean(y * wt), y

    return jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)(m, x_in)


@functools.cache
def _ref_topo_attn(kv_heads: int, bias: bool, mode: str) -> tuple[Any, Any]:
    q_np, k_np, v_np, w_out = _topo_inputs()
    with jax.set_mesh(mesh((1, 1))), jm.rules(jm.REPLICATED):
        attn_ref = jm.Attention(DIM, jax.random.key(1), heads=HEADS, kv_heads=kv_heads, head_dim=DIM // HEADS, qk_norm=mode == "self", bias=bias)
        rope_ref = jm.rope_tables(SEQ, DIM // HEADS) if mode == "self" else None
        (_, want_y), want_grads = _ref_attn_vg(
            attn_ref, jnp.asarray(q_np), None if mode == "self" else jnp.asarray(k_np), jnp.asarray(v_np) if mode == "cross" else None, jnp.asarray(w_out), mode == "self", rope_ref
        )
        return jax.device_get(want_y), jax.device_get(want_grads)


@functools.cache
def _ref_topo_mlp(gated: bool, bias: bool) -> tuple[Any, Any]:
    q_np, _, _, w_out = _topo_inputs()
    with jax.set_mesh(mesh((1, 1))), jm.rules(jm.REPLICATED):
        mlp_ref = jm.MLP(DIM, 4 * DIM, jax.random.key(2), act=jax.nn.silu, gated=gated, bias=bias)
        (_, want_y), want_grads = _run_mlp_vg(mlp_ref, jnp.asarray(q_np), jnp.asarray(w_out))
        return jax.device_get(want_y), jax.device_get(want_grads)


@cpu4
@pytest.mark.parametrize(
    ("shape", "axes", "rules"),
    [
        pytest.param((2, 2), ("data", "fsdp"), jm.DP, id="dp"),
        pytest.param((2, 2), ("data", "fsdp"), jm.FSDP, id="fsdp"),
        pytest.param((1, 2, 2), ("data", "fsdp", "tp"), jm.TP, id="tp"),
    ],
)
def test_attention_and_mlp_forward_and_gradients_across_topologies(shape: tuple[int, ...], axes: tuple[str, ...], rules: jm.Rules) -> None:
    """Attention and MLP match single-device reference (< 1e-5) across MHA/GQA, self/cross, bias, layouts and DP/FSDP/TP."""
    q_np, k_np, v_np, w_out = _topo_inputs()
    with jax.set_mesh(mesh(shape, axes)), jm.rules(rules):
        q_sh, k_sh, v_sh, wt_sh, rope_sh = jm.global_array(q_np), jm.global_array(k_np), jm.global_array(v_np), jm.global_array(w_out), jm.rope_tables(SEQ, DIM // HEADS)
        for kv_heads in (HEADS, 2):
            for bias in (False, True):
                for mode in ("self", "cross_shared", "cross"):
                    want_y, want_grads = _ref_topo_attn(kv_heads, bias, mode)
                    qk_norm = mode == "self"
                    k_in, v_in, rope = (None if mode == "self" else k_sh), (v_sh if mode == "cross" else None), (rope_sh if mode == "self" else None)
                    for impl in (jm.attention.Xla(), HeadMajorXla()):
                        attn = jm.Attention(DIM, jax.random.key(1), heads=HEADS, kv_heads=kv_heads, head_dim=DIM // HEADS, qk_norm=qk_norm, bias=bias, impl=impl)
                        (_, got_y), got_grads = _run_attn_vg(attn, q_sh, k_in, v_in, wt_sh, rope)
                        np.testing.assert_allclose(jax.device_get(got_y), want_y, rtol=0, atol=1e-5)
                        for a, b in zip(jax.tree.leaves(jax.device_get(got_grads)), jax.tree.leaves(want_grads), strict=True):
                            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=0, atol=1e-5)

        for gated in (False, True):
            for bias in (False, True):
                want_y, want_grads = _ref_topo_mlp(gated, bias)
                mlp = jm.MLP(DIM, 4 * DIM, jax.random.key(2), act=jax.nn.silu, gated=gated, bias=bias)
                (_, got_y), got_grads = _run_mlp_vg(mlp, q_sh, wt_sh)
                np.testing.assert_allclose(jax.device_get(got_y), want_y, rtol=0, atol=1e-5)
                for a, b in zip(jax.tree.leaves(jax.device_get(got_grads)), jax.tree.leaves(want_grads), strict=True):
                    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=0, atol=1e-5)


@jax.jit
def _run_stack_vg(s: jm.Stacked[Block], x_in: jax.Array, rope: Any, wt: jax.Array) -> Any:
    def loss(s_: jm.Stacked[Block], x_: jax.Array) -> tuple[jax.Array, jax.Array]:
        y = s_(x_, rope, is_causal=True)
        return jnp.mean(y * wt), y

    return jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)(s, x_in)


@functools.cache
def _ref_stacked_remat(impl: jm.attention.Kernel) -> tuple[np.ndarray, np.ndarray, jm.Stacked[Block], Any, Any]:
    r = np.random.default_rng(3)
    x_np = r.standard_normal((BATCH, SEQ, DIM)).astype(np.float32)
    w_out = r.standard_normal((BATCH, SEQ, DIM)).astype(np.float32)
    make = functools.partial(Block, DIM, 4 * DIM, attn=functools.partial(jm.Attention, bias=True, impl=impl), heads=HEADS, kv_heads=2, bias=True)
    with jax.set_mesh(mesh((1, 1))), jm.rules(jm.REPLICATED):
        base_local = jax.device_get(jm.Stacked(make, DEPTH, jax.random.key(4), remat=None))
        x_ref, wt_ref, rope_ref = jnp.asarray(x_np), jnp.asarray(w_out), jm.rope_tables(SEQ, DIM // HEADS)

        def ref_stack(layers: Block, x_in: jax.Array) -> tuple[jax.Array, jax.Array]:
            def step(h: jax.Array, blk: Block) -> tuple[jax.Array, None]:
                h = h + reference_attention(blk.attn, blk.norm1(h), is_causal=True, rope=rope_ref)
                return h + blk.mlp(blk.norm2(h)), None

            y = jax.lax.scan(step, x_in, layers)[0]
            return jnp.mean(y * wt_ref), y

        (_, want_y), want_grads = jax.jit(jax.value_and_grad(ref_stack, argnums=(0, 1), has_aux=True))(base_local.layers, x_ref)
        return x_np, w_out, base_local, jax.device_get(want_y), jax.device_get(want_grads)


@cpu4
@pytest.mark.parametrize(
    ("shape", "axes", "rules"),
    [
        pytest.param((2, 2), ("data", "fsdp"), jm.DP, id="dp"),
        pytest.param((1, 4), ("data", "fsdp"), jm.FSDP, id="fsdp"),
        pytest.param((1, 2, 2), ("data", "fsdp", "tp"), jm.TP, id="tp"),
    ],
)
def test_stacked_remat_policies_across_layouts_and_topologies(shape: tuple[int, ...], axes: tuple[str, ...], rules: jm.Rules) -> None:
    """Stacked transformer blocks match single-device reference (< 1e-5) across remat policies, layouts and topologies."""
    policies: tuple[tuple[str, ...] | None, ...] = (None, (), ("qkv",), ("mlp_gate",), ("mlp_up",), ("weights",), ("qkv", "mlp_gate", "mlp_up", "weights"))
    with jax.set_mesh(mesh(shape, axes)), jm.rules(rules):
        rope_sh = jm.rope_tables(SEQ, DIM // HEADS)
        for impl in (jm.attention.Xla(), HeadMajorXla()):
            x_np, w_out, base_local, want_y, want_grads = _ref_stacked_remat(impl)
            base = jax.tree.map(lambda a, s: jax.reshard(jnp.asarray(a), s), base_local, jm.specs(base_local, rules))
            x_sh, wt_sh = jm.global_array(x_np), jm.global_array(w_out)
            for remat in policies:
                (_, got_y), (got_sgrad, got_xgrad) = _run_stack_vg(base.replace(remat=remat), x_sh, rope_sh, wt_sh)
                np.testing.assert_allclose(jax.device_get(got_y), want_y, rtol=0, atol=1e-5)
                for a, b in zip(jax.tree.leaves((got_sgrad.layers, got_xgrad)), jax.tree.leaves(want_grads), strict=True):
                    np.testing.assert_allclose(np.asarray(jax.device_get(a)), np.asarray(b), rtol=0, atol=1e-5)


@cpu4
def test_head_major_attention_uses_direct_projections() -> None:
    """Head-major ("bhtk") Attention compiles with zero all-to-all across FSDP and TP."""
    for shape, axes, rules in [((1, 4), ("data", "fsdp"), jm.FSDP), ((1, 2, 2), ("data", "fsdp", "tp"), jm.TP)]:
        with jax.set_mesh(mesh(shape, axes)), jm.rules(rules):
            attn = jax.jit(functools.partial(jm.Attention, DIM, jax.random.key(0), heads=HEADS, kv_heads=2, head_dim=DIM // HEADS, impl=HeadMajorXla(), dtype=jnp.bfloat16))()
            x = jm.global_array(np.ones((BATCH, SEQ, DIM), np.float32)).astype(jnp.bfloat16)
            full_low = jax.jit(jax.grad(lambda a, x_in: jnp.sum(a(x_in, is_causal=True).astype(jnp.float32) ** 2), argnums=(0, 1))).lower(attn, x)
            assert "all-to-all(" not in str(full_low.compile().as_text())


def test_newton_schulz_float32_matches_float64_and_optax() -> None:
    """Newton-Schulz in float32 matches the same 5 iterations in float64 and optax's float32 iteration, on any backend.

    On a 1024x3072 matrix with singular values i^-2: within 0.2% of float64 (relative Frobenius norm), and within 1e-3
    of optax. CPU matmuls are exact float32, so only the reduced-precision matmuls of GPU (TF32) and TPU (bf16 passes)
    test the step's form.
    """
    r = np.random.default_rng(0)
    u, v = np.linalg.qr(r.standard_normal((1024, 1024)))[0], np.linalg.qr(r.standard_normal((3072, 1024)))[0]
    grad = (u * np.arange(1, 1025) ** -2.0) @ v.T
    want = newton_schulz64(grad)
    with jax.set_mesh(mesh((1, 1))):
        x = jnp.asarray(grad, jnp.float32)
        got = np.asarray(jax.jit(jm.optim.newton_schulz, static_argnums=1, static_argnames="dtype")(x, 5, dtype=jnp.float32))
        coeffs = jnp.asarray([3.4445, -4.7750, 2.0315], jnp.float32)
        reference = np.asarray(jax.jit(optax.contrib._muon.orthogonalize_via_newton_schulz, static_argnums=2)(x, coeffs, 5, eps=1e-7))
    assert np.linalg.norm(got - want) / np.linalg.norm(want) < 2e-3
    np.testing.assert_allclose(got, reference, rtol=0, atol=1e-3)


@cpu4
@pytest.mark.parametrize("spec", [jax.P(None, "tp", "fsdp"), jax.P(None, "fsdp", "tp")])
def test_newton_schulz_moves_matrices_split_over_two_mesh_axes_without_a_gather(spec: jax.P) -> None:
    """Newton-Schulz on matrices split over two mesh axes, as TP splits them, compiles with no all-gather.

    11 matrices of 8 x 16 on the (1, 2, 2) mesh, padded to 12, three for each device. They match float64 with one,
    two (then the one left) and all of a device's matrices per matmul.
    """
    grad = np.random.default_rng(0).standard_normal((11, 8, 16)).astype(np.float32)
    orthogonalize = jax.jit(jm.optim.newton_schulz, static_argnums=1, static_argnames="chunk")
    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))):
        x = jm.global_array(grad, spec)
        for chunk in (1, 2, None):
            comp = orthogonalize.lower(x, 5, chunk=chunk).compile()
            assert "all-gather" not in str(comp.as_text())
            got = jax.device_get(comp(x))
            np.testing.assert_allclose(got, np.stack([newton_schulz64(g) for g in grad]), rtol=0, atol=2e-5)


@pytest.mark.skipif(jax.default_backend() != "gpu", reason="needs a GPU (JAX_PLATFORMS=cuda)")
def test_cudnn_matches_xla() -> None:
    curves = {}
    with jax.set_mesh(mesh((1, jax.device_count()))):
        for name, impl in (("xla", jm.attention.Xla()), ("cudnn", jm.attention.Xla("cudnn"))):
            attn = functools.partial(jm.Attention, impl=impl)
            curves[name] = train(jax.jit(functools.partial(init, attn=attn, dtype=jnp.bfloat16))(), tokens())[0]
    np.testing.assert_allclose(curves["cudnn"][:4], curves["xla"][:4], rtol=0, atol=2e-3)
    np.testing.assert_allclose(curves["cudnn"][:12], curves["xla"][:12], rtol=1e-2)
    assert_learns(curves["cudnn"], 0.5)


@pytest.mark.skipif(importlib.util.find_spec("libtpu") is None, reason="needs libtpu for the v6e topology")
def test_tpu_v6e_train_step_compiles_sharded() -> None:
    """The train step of packed rows compiles for a v6e:2x2, where FSDP holds at most half of data parallelism's bytes.

    FSDP's arguments are near a quarter of the state. The model has dim 512 and head_dim 128, because TPU pads the
    shards of a narrower weight to tiles of 128 lanes.
    """
    from jax.experimental import topologies
    from jax.experimental.pallas.ops.tpu import splash_attention as splash

    blocks = splash.BlockSizes(128, 128, 128, block_q_dkv=128, block_kv_dkv=128, block_kv_dkv_compute=128, block_q_dq=128, block_kv_dq=128)
    devices = topologies.get_topology_desc(topology_name="v6e:2x2", platform="tpu").devices
    for kernel in (jm.attention.Xla(), jm.attention.Splash(), jm.attention.Splash(blocks=blocks)):
        args = []
        for shape in ((1, 4), (4, 1)):
            with jax.set_mesh(jax.make_mesh(shape, ("data", "fsdp"), devices=devices)):
                state = jax.eval_shape(functools.partial(init, attn=functools.partial(jm.Attention, impl=kernel), dim=512, dtype=jnp.bfloat16))
                batch = jax.ShapeDtypeStruct((BATCH, 257), jnp.int32, sharding=jax.P(("data", "fsdp")))
                memory = train_step.lower(state, batch, packed).compile().memory_analysis()
            assert memory is not None
            args.append(memory.argument_size_in_bytes)
        assert args[0] < 0.5 * args[1], (kernel, args)


@cpu4
def test_optimizations_collectives_and_numerics() -> None:
    """Deferred TP reductions, BatchNorm bwd, bf16 Embed lookup, Hyperball batched norms, and fused_loss match refs and minimize collectives."""
    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((BATCH, SEQ, DIM)).astype(np.float32)

    for impl in (jm.attention.Xla(), HeadMajorXla()):
        with jax.set_mesh(mesh((1, 1, 1), ("data", "fsdp", "tp"))), jm.rules(jm.REPLICATED):
            attn1 = jax.jit(functools.partial(jm.Attention, DIM, jax.random.key(0), heads=HEADS, kv_heads=2, head_dim=DIM // HEADS, impl=impl))()
            g1 = jax.jit(jax.grad(lambda a, x: jnp.mean(a(x, is_causal=True) ** 2), argnums=(0, 1)))(attn1, jnp.asarray(x_np))
        with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(jm.TP):
            attn4 = jax.jit(functools.partial(jm.Attention, DIM, jax.random.key(0), heads=HEADS, kv_heads=2, head_dim=DIM // HEADS, impl=impl))()
            x4 = jm.global_array(x_np)
            comp_a = jax.jit(jax.grad(lambda a, x: jnp.mean(a(x, is_causal=True) ** 2), argnums=(0, 1))).lower(attn4, x4).compile()
            g4, hlo = comp_a(attn4, x4), str(comp_a.as_text())
        for a, b in zip(jax.tree.leaves(g4), jax.tree.leaves(g1), strict=True):
            np.testing.assert_allclose(np.asarray(jax.device_get(a)), np.asarray(b), rtol=0, atol=2e-5)
        bwd_ar = [line for line in hlo.splitlines() if "all-reduce(" in line and f"[{BATCH // 2},{SEQ},{DIM}]" in line and "transpose(" in line]
        assert len(bwd_ar) == 1, bwd_ar

    with jax.set_mesh(mesh((1, 1, 1), ("data", "fsdp", "tp"))), jm.rules(jm.REPLICATED):
        mlp1 = jax.jit(functools.partial(jm.MLP, DIM, 4 * DIM, jax.random.key(1), act=jax.nn.silu, gated=True))()
        mg1 = jax.jit(jax.grad(lambda m, x: jnp.mean(m(x) ** 2), argnums=(0, 1)))(mlp1, jnp.asarray(x_np))
    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(jm.TP):
        mlp4 = jax.jit(functools.partial(jm.MLP, DIM, 4 * DIM, jax.random.key(1), act=jax.nn.silu, gated=True))()
        x4 = jm.global_array(x_np)
        comp_m = jax.jit(jax.grad(lambda m, x: jnp.mean(m(x) ** 2), argnums=(0, 1))).lower(mlp4, x4).compile()
        mg4, mhlo = comp_m(mlp4, x4), str(comp_m.as_text())
    for a, b in zip(jax.tree.leaves(mg4), jax.tree.leaves(mg1), strict=True):
        np.testing.assert_allclose(np.asarray(jax.device_get(a)), np.asarray(b), rtol=0, atol=2e-5)
    mlp_ar = [line for line in mhlo.splitlines() if "all-reduce(" in line and f"[{BATCH // 2},{SEQ},{DIM}]" in line and "transpose(" in line]
    assert len(mlp_ar) == 1, mlp_ar

    bn_x = rng.standard_normal((BATCH, 4, 4, DIM)).astype(np.float32)
    bn_w = rng.standard_normal(bn_x.shape).astype(np.float32)
    with jax.set_mesh(mesh((1, 4), ("data", "fsdp"))), jm.rules(jm.FSDP):
        bn = jax.jit(functools.partial(jm.BatchNorm, DIM))()
        bx, bw = jm.global_array(bn_x), jm.global_array(bn_w)

        def bn_loss(b: jm.BatchNorm, x: jax.Array) -> jax.Array:
            y, _ = b(x)
            return jnp.sum(y * bw)

        comp_b = jax.jit(jax.grad(bn_loss, argnums=(0, 1))).lower(bn, bx).compile()
        (_, g_bn_x), bhlo = comp_b(bn, bx), str(comp_b.as_text())
    assert sum("all-reduce(" in line for line in bhlo.splitlines()) == 3
    eps = 1e-4
    x64 = bn_x.astype(np.float64)
    mu = x64.mean(axis=(0, 1, 2), keepdims=True)
    var = np.mean((x64 - mu) ** 2, axis=(0, 1, 2), keepdims=True)
    rstd = 1.0 / np.sqrt(var + 1e-5)
    xh = (x64 - mu) * rstd
    dy = bn_w.astype(np.float64)
    n_el = x64.shape[0] * x64.shape[1] * x64.shape[2]
    dx_ref = rstd * (dy - dy.sum(axis=(0, 1, 2), keepdims=True) / n_el - xh * (dy * xh).sum(axis=(0, 1, 2), keepdims=True) / n_el)
    np.testing.assert_allclose(np.asarray(jax.device_get(g_bn_x)), dx_ref, rtol=0, atol=eps)

    ids_np = rng.integers(0, VOCAB, (BATCH, SEQ), dtype=np.int32)
    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(jm.TP_VOCAB):
        emb = jax.jit(functools.partial(jm.Embed, VOCAB, DIM, jax.random.key(2), dtype=jnp.bfloat16, param_dtype=jnp.float32))()
        ids_s = jm.global_array(ids_np)
        low_e = jax.jit(jax.value_and_grad(lambda e: jnp.sum(e(ids_s).astype(jnp.float32) * x_np))).lower(emb)
        ehlo = low_e.as_text("hlo")
        ev, eg = low_e.compile()(emb)
    w_np = np.asarray(jax.device_get(emb.w.value))
    ref_ev, ref_gw = jax.value_and_grad(lambda w: jnp.sum(w[ids_np].astype(jnp.bfloat16).astype(jnp.float32) * x_np))(jnp.asarray(w_np))
    np.testing.assert_allclose(float(ev), float(ref_ev), rtol=0, atol=1e-4)
    np.testing.assert_allclose(np.asarray(jax.device_get(eg.w.value)), np.asarray(ref_gw), rtol=0, atol=1e-5)
    assert "bf16[" in ehlo and "convert(" in ehlo

    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(jm.TP):
        mu_st = jax.jit(functools.partial(init, "muon"))()
        hb_st = jax.jit(functools.partial(init, "hyperball"))()
        g_mu = jax.jit(jax.grad(lambda m: fused(m, jm.global_array(ids_np[:, :-1]), jm.global_array(ids_np[:, 1:]))))(mu_st.model)
        ar_mu = sum("all-reduce(" in line for line in str(jax.jit(lambda s, g: s.update(g)).lower(mu_st, g_mu).compile().as_text()).splitlines())
        ar_hb = sum("all-reduce(" in line for line in str(jax.jit(lambda s, g: s.update(g)).lower(hb_st, g_mu).compile().as_text()).splitlines())
        gn_in = float(jax.jit(jm.optim.grad_norm)(g_mu))
    gn_ref = float(np.sqrt(sum(float(np.sum(np.square(np.asarray(a, dtype=np.float64)))) for a in jax.tree.leaves(jax.device_get(g_mu)) if jnp.issubdtype(a.dtype, jnp.inexact))))
    assert ar_hb - ar_mu <= 2, (ar_mu, ar_hb)
    np.testing.assert_allclose(gn_in, gn_ref, rtol=1e-5, atol=1e-6)

    lab_np = rng.integers(0, VOCAB, (BATCH, SEQ), dtype=np.int32)
    with jax.set_mesh(mesh((1, 4), ("data", "fsdp"))), jm.rules(jm.FSDP):
        w_s = jm.global_array(rng.standard_normal((VOCAB, DIM)).astype(np.float32), jax.P("fsdp", None))
        h_s = jm.global_array(x_np)
        l_s = jm.global_array(lab_np)
        for fn, ref_fn in [
            (losses.softmax_loss, jm.fused_cross_entropy),
            (losses.sigmoid_loss, jm.fused_sigmoid_cross_entropy),
        ]:
            fl_comp = jax.jit(jax.value_and_grad(lambda h, w: jm.fused_loss(h, l_s, w, fn, chunk=32), argnums=(0, 1), has_aux=True)).lower(h_s, w_s).compile()
            (loss_got, corr_got), _ = fl_comp(h_s, w_s)
            ref_loss = ref_fn(h_s, l_s, w_s, chunk=32)
            logits = jnp.dot(h_s, w_s.T, out_sharding=jax.P(("data", "fsdp"), None, None))
            np.testing.assert_allclose(float(loss_got), float(ref_loss), rtol=1e-6, atol=1e-5)
            np.testing.assert_array_equal(np.asarray(jax.device_get(corr_got)), np.asarray(jax.device_get(jnp.argmax(logits, axis=-1) == l_s)))
            assert sum("all-reduce(" in line for line in str(fl_comp.as_text()).splitlines()) == 1


def test_scaling_1_to_1024_devices() -> None:
    """Train steps execute on 1 device and lower cleanly on 1,024-device TPU and CUDA meshes across FSDP, TP, and TP_VOCAB."""
    rng = np.random.default_rng(11)
    toks = rng.integers(0, VOCAB, (BATCH, SEQ + 1), dtype=np.int32)

    for shape, axes, rules in [((1, 1), ("data", "fsdp"), jm.FSDP), ((1, 1, 1), ("data", "fsdp", "tp"), jm.TP_VOCAB)]:
        with jax.set_mesh(mesh(shape, axes)), jm.rules(rules):
            st = jax.jit(functools.partial(init, "hyperball", stack=jm.Stacked))()
            ema = jm.EMA(st.model, jm.constant(0.99))
            b = jm.global_array(toks)

            def loss_fn(m: GPT, x: jax.Array) -> jax.Array:
                return jm.fused_loss(m(x[:, :-1]), x[:, 1:], m.embed.w.value)[0]

            loss, grads = jax.jit(jm.accumulate(jax.value_and_grad(loss_fn), 2))(st.model, b)
            grads = jax.jit(lambda s, g: s.clip(g, 1.0))(st, grads)
            st = jax.jit(lambda s, g: s.update(g))(st, grads)
            ema = jax.jit(lambda e, m: e.update(m))(ema, st.model)
            assert np.isfinite(float(loss)) and np.isfinite(float(jm.optim.grad_norm(grads)))

    def make_state(impl: jm.attention.Kernel) -> tuple[jm.Optimizer[GPT], jm.EMA[GPT]]:
        m = GPT(jax.random.key(0), attn=functools.partial(jm.Attention, impl=impl), dim=1024, vocab=1024, kv_heads=HEADS, stack=jm.Stacked, dtype=jnp.bfloat16)
        opt = jm.Optimizer(m, jm.Hyperball(jm.Muon(jm.constant(0.02), wrt="blocks/.*/w")), jm.AdamW(jm.constant(1e-3), wrt=jm.Param))
        return opt, jm.EMA(m, jm.constant(0.99))

    def scaled_step(opt: jm.Optimizer[GPT], ema: jm.EMA[GPT], batch: jax.Array) -> tuple[jm.Optimizer[GPT], jm.EMA[GPT], jax.Array]:
        loss, grads = jm.accumulate(jax.value_and_grad(lambda m, x: jm.fused_cross_entropy(m(x[:, :-1]), x[:, 1:], m.embed.w.value, chunk=64)), 2)(opt.model, batch)
        grads = opt.clip(grads, 1.0)
        opt = opt.update(grads)
        return opt, ema.update(opt.model), loss

    configs = [
        ((16, 64, 1), jm.FSDP, jm.attention.Xla(), "tpu"),
        ((16, 16, 4), jm.TP, jm.attention.Xla(), "tpu"),
        ((16, 16, 4), jm.TP, HeadMajorXla(), "tpu"),
        ((1, 256, 4), jm.TP_VOCAB, jm.attention.Xla(), "tpu"),
        ((16, 16, 4), jm.TP_VOCAB, jm.attention.Xla(), "cuda"),
    ]
    for shape, rules, impl, platform in configs:
        abs_mesh = jax.sharding.AbstractMesh(shape, ("data", "fsdp", "tp"))
        with jax.sharding.use_abstract_mesh(abs_mesh), jm.rules(rules):
            opt_s, ema_s = jax.eval_shape(functools.partial(make_state, impl))
            batch_s = jax.ShapeDtypeStruct((2048, 17), jnp.int32, sharding=jax.NamedSharding(abs_mesh, jax.P(("data", "fsdp"))))
            hlo = jax.jit(scaled_step).trace(opt_s, ema_s, batch_s).lower(lowering_platforms=(platform,)).as_text("hlo")
            assert "sharding=" in hlo and "HloModule jit_scaled_step" in hlo


def _assert_tree_close(got: Any, want: Any, *, rtol: float = 1e-4, atol: float = 1e-4) -> None:
    for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=rtol, atol=atol)


def _same_specs(tree: Any) -> bool:
    return jax.tree.leaves(jax.tree.map(lambda a: jax.typeof(a).sharding.spec, tree)) == jax.tree.leaves(jm.specs(tree))


@cpu4
def test_sharded_layers_remat_and_from_layers() -> None:
    """Verify sharded-layers Stacked (incl. n=1), Stacked.from_layers, callable remat policies, and bf16 widening remat memory."""
    rng = np.random.default_rng(43)

    def mk_mlp(k: jax.Array) -> jm.MLP:
        return jm.MLP(16, 32, k, gated=True)

    vg_sum = jax.jit(jax.value_and_grad(lambda m, a: jnp.sum(m(a))))
    with jax.set_mesh(mesh((2, 2), ("data", "fsdp"))), jm.rules(jm.REPLICATED):
        x_ref = jnp.ones((4, 8, 16), out_sharding=jax.P(None, None, None))
        v_ref, g_ref = jax.device_get(vg_sum(jm.Stacked(mk_mlp, 4, jax.random.key(0)), x_ref))

    for rules, msh in (
        (jm.FSDP | {"layers": "fsdp"}, mesh((2, 2), ("data", "fsdp"))),
        (jm.FSDP | {"layers": "data"}, mesh((2, 2), ("data", "fsdp"))),
        (jm.TP | {"layers": "fsdp"}, mesh((1, 2, 2), ("data", "fsdp", "tp"))),
    ):
        with jax.set_mesh(msh), jm.rules(rules):
            st = jax.jit(lambda: jm.Stacked(mk_mlp, 4, jax.random.key(0), remat=("weights",)))()
            st_fl = jax.jit(lambda: jm.Stacked.from_layers(jax.lax.map(mk_mlp, jax.random.split(jax.random.key(0), 4)), 4, remat=("weights",)))()
            assert _same_specs(st) and _same_specs(st_fl)
            x_s = jnp.ones((4, 8, 16), out_sharding=jm.sharding.activation_spec(3, "activation_embed"))
            v_s, g_s = jax.device_get(vg_sum(st, x_s))
            v_fl, g_fl = jax.device_get(vg_sum(st_fl, x_s))
            np.testing.assert_allclose(float(v_s), float(v_ref), rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(float(v_fl), float(v_s), rtol=1e-5, atol=1e-5)
            _assert_tree_close(g_s, g_ref)
            _assert_tree_close(g_fl, g_s, rtol=1e-5, atol=1e-5)
            nested = jax.jit(lambda: jm.Stacked.from_layers(jax.lax.map(lambda k: jm.Stacked.from_layers(jax.lax.map(mk_mlp, jax.random.split(k, 2)), 2), jax.random.split(jax.random.key(1), 4)), 4))()
            assert _same_specs(nested) and np.isfinite(float(jax.device_get(jax.jit(lambda m: jnp.sum(m(x_s)))(nested))))

    with jax.set_mesh(mesh((2, 2), ("data", "fsdp"))):
        stats: dict[str, tuple[int, int]] = {}
        for name, r1 in (("fsdp", jm.FSDP), ("layers_fsdp", jm.FSDP | {"layers": "fsdp"})):
            with jm.rules(r1):
                st1 = jax.jit(lambda: jm.Stacked(mk_mlp, 1, jax.random.key(2), remat=("qkv",)))()
                x1 = jnp.ones((4, 8, 16), out_sharding=jm.sharding.activation_spec(3, "activation_embed"))
                low1 = vg_sum.lower(st1, x1)
                stats[name] = (sum("unreduced=" in line for line in low1.as_text("stablehlo").splitlines()), str(low1.compile().as_text()).count("all-reduce("))
        assert stats["layers_fsdp"] == stats["fsdp"] == (3, 1)

    with jax.set_mesh(mesh((2, 2), ("fsdp", "tp"))), jm.rules(jm.FSDP):
        st_bf16 = jm.Stacked(lambda k: jm.MLP(64, 256, k, gated=True, dtype=jnp.float32, param_dtype=jnp.bfloat16), 4, jax.random.key(0), remat=("weights",))
        st_f32 = jm.Stacked(lambda k: jm.MLP(64, 256, k, gated=True, dtype=jnp.float32, param_dtype=jnp.float32), 4, jax.random.key(0), remat=("weights",))
        x_big = jnp.ones((8, 16, 64), jnp.float32, out_sharding=jm.sharding.activation_spec(3, "activation_embed"))
        mem_bf16 = jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(x_big)))).lower(st_bf16).compile().memory_analysis()
        mem_f32 = jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(x_big)))).lower(st_f32).compile().memory_analysis()
        assert mem_bf16 is not None and mem_f32 is not None and mem_f32.temp_size_in_bytes - mem_bf16.temp_size_in_bytes >= 300_000

        lin_w = jm.Linear(16, 16, jax.random.key(3), axes=("mlp", "embed"), bias=True, dtype=jnp.float32, param_dtype=jnp.bfloat16)
        sdy_w = jax.jit(lambda m, a: m(a)).lower(lin_w, jm.global_array(np.ones((BATCH, 4, 16), np.float32))).as_text("stablehlo")
        assert "tensor<16xbf16>" in sdy_w and not any("tensor<16xf32>" in line and "sdy.sharding_constraint" in line and '"fsdp"' in line for line in sdy_w.splitlines())

        x_rp = jax.reshard(jnp.asarray(rng.standard_normal((4, 8, 16)).astype(np.float32)), jm.sharding.activation_spec(3, "activation_embed"))
        base_st = jm.Stacked(mk_mlp, 2, jax.random.key(4), remat=None)
        v_base, g_base = jax.device_get(jax.jit(jax.value_and_grad(lambda m, a: jnp.mean(m(a) ** 2), (0, 1)))(base_st, x_rp))
        for pol in (jax.checkpoint_policies.dots_with_no_batch_dims_saveable, jax.checkpoint_policies.nothing_saveable):
            v_pol, g_pol = jax.device_get(jax.jit(jax.value_and_grad(lambda m, a: jnp.mean(m(a) ** 2), (0, 1)))(base_st.replace(remat=pol), x_rp))
            np.testing.assert_allclose(float(v_pol), float(v_base), rtol=1e-5, atol=1e-5)
            _assert_tree_close(g_pol, g_base, rtol=1e-5, atol=1e-5)


@cpu4
def test_frontier_attention_gqa_and_rope() -> None:
    """Verify GQA under tp > kv_heads and cross-topology reloads, replicated-Q/sharded-KV, Xla sliding windows, custom scale, and multi-axis/partial RoPE."""
    rng = np.random.default_rng(73)
    m1, m_fsdp, m_tp2, m_tp4 = mesh((1,), ("fsdp",)), mesh((4,), ("fsdp",)), mesh((2, 2), ("fsdp", "tp")), mesh((1, 4), ("fsdp", "tp"))

    vg_attn_jit = jax.jit(jax.value_and_grad(lambda mod, inp: jnp.sum(mod(inp, is_causal=True) ** 2)))

    def vg_attn(m: Any, a: np.ndarray) -> tuple[float, Any]:
        x_sh = jax.reshard(jnp.asarray(a), jm.spec(("activation_batch", "activation_length", "activation_embed")))
        v, g = jax.device_get(vg_attn_jit(m, x_sh))
        return float(v), g

    # 1. GQA tp > kv_heads fresh + cross-topology reloads (FSDP -> TP4, TP2 -> TP4, TP4 -> TP2, Stacked FSDP -> TP4).
    x_np = rng.standard_normal((4, 16, 64)).astype(np.float32) * 0.2
    with jax.set_mesh(m_fsdp), jm.rules(jm.FSDP):
        a_fsdp = jm.Attention(64, jax.random.key(0), heads=8, kv_heads=2, bias=True, qk_norm=True)
        v_ref, g_ref = vg_attn(a_fsdp, x_np)
        st_f = jm.Stacked(lambda k: jm.Attention(64, k, heads=8, kv_heads=2, bias=True, qk_norm=True), 2, jax.random.key(2))
        vst_ref, gst_ref = vg_attn(st_f, x_np)
    with jax.set_mesh(m_tp2), jm.rules(jm.TP):
        a_t2 = jax.reshard(a_fsdp, jm.specs(a_fsdp, jm.TP))
    with jax.set_mesh(m_tp4), jm.rules(jm.TP):
        for moved in (jax.reshard(a_fsdp, jm.specs(a_fsdp, jm.TP)), jax.reshard(a_t2, jm.specs(a_t2, jm.TP))):
            v_got, g_got = vg_attn(moved, x_np)
            np.testing.assert_allclose(v_got, v_ref, rtol=1e-4, atol=1e-4)
            _assert_tree_close(g_got, g_ref)
        vst_got, gst_got = vg_attn(jax.reshard(st_f, jm.specs(st_f, jm.TP)), x_np)
        np.testing.assert_allclose(vst_got, vst_ref, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(np.asarray(gst_got.layers.k.w.value), np.asarray(gst_ref.layers.k.w.value), rtol=1e-4, atol=1e-4)
        a_t4 = jm.Attention(64, jax.random.key(3), heads=8, kv_heads=2, bias=True, qk_norm=True)
        a_odd = jm.Attention(40, jax.random.key(9), heads=8, kv_heads=2, head_dim=5, bias=True)
        assert jax.reshard(a_odd, jm.specs(a_odd, jm.TP))(jnp.ones((2, 8, 40)), is_causal=True).shape == (2, 8, 40)
        with pytest.raises(ValueError, match="must divide each other"):
            jm.Attention(48, jax.random.key(1), heads=12, kv_heads=6, head_dim=4)(jm.global_array(np.ones((2, 8, 48), np.float32)), is_causal=True)
    with jax.set_mesh(m_fsdp), jm.rules(jm.FSDP):
        vf2, gf2 = vg_attn(jax.reshard(a_t4, jm.specs(a_t4, jm.FSDP)), x_np)
    with jax.set_mesh(m_tp2), jm.rules(jm.TP):
        v42, g42 = vg_attn(jax.reshard(a_t4, jm.specs(a_t4, jm.TP)), x_np)
        np.testing.assert_allclose(v42, vf2, rtol=1e-4, atol=1e-4)
        _assert_tree_close(g42, gf2)

    # 2. activation_head_dim NotImplementedError + replicated-Q / sharded-KV parity + defaults/custom scale/self==cross.
    with jax.set_mesh(m_tp2), jm.rules(jm.TP | {"activation_head_dim": "tp"}):
        with pytest.raises(NotImplementedError, match="head dims"):
            jm.Attention(32, jax.random.key(0), heads=4, kv_heads=2)(jax.reshard(jnp.ones((2, 8, 32)), jm.spec(("activation_batch", "activation_length", "activation_embed"))), is_causal=True)

    x_rk = rng.standard_normal((2, 16, 32)).astype(np.float32) * 0.2
    with jax.set_mesh(m1), jm.rules(jm.REPLICATED):
        a_rk = jm.Attention(32, jax.random.key(4), heads=4, kv_heads=2, bias=True, qk_norm=True)
        vrk_ref, grk_ref = vg_attn(a_rk, x_rk)
        rk_leaves = [np.asarray(leaf) for leaf in jax.tree.leaves(jax.device_get(a_rk))]
    rules_kv = jm.TP | {"activation_heads": None, "activation_kv_heads": "tp"}
    for msh in (m_tp2, m_tp4):
        with jax.set_mesh(msh), jm.rules(rules_kv):
            a_sh = jm.Attention(32, jax.random.key(4), heads=4, kv_heads=2, bias=True, qk_norm=True)
            a_sh = jax.tree.unflatten(jax.tree.structure(a_sh), [jax.reshard(jnp.asarray(r), s) for r, s in zip(rk_leaves, jax.tree.leaves(jm.specs(a_sh, rules_kv)), strict=True)])
            vrk, grk = vg_attn(a_sh, x_rk)
            np.testing.assert_allclose(vrk, vrk_ref, rtol=1e-4, atol=1e-4)
            _assert_tree_close(grk, grk_ref)

    with jax.set_mesh(m_fsdp), jm.rules(jm.FSDP):
        a_def = jm.Attention(16, jax.random.key(5), heads=4)
        assert a_def.kv_heads == 4 and a_def.head_dim == 4 and np.isclose(a_def.scale, 0.5)
        a_mup = jm.Attention(16, jax.random.key(6), heads=4, scale=0.25)
        x_m = rng.standard_normal((4, 8, 16)).astype(np.float32)
        y_m = np.asarray(jax.device_get(jax.jit(lambda m, xi: m(xi, is_causal=False))(a_mup, jm.global_array(x_m))))
        a_h = jax.device_get(a_mup)
        q64, k64, v64 = ((x_m.astype(np.float64) @ np.asarray(w, np.float64).T).reshape(4, 8, 4, 4) for w in (a_h.q.w.value, a_h.k.w.value, a_h.v.w.value))
        sc = np.einsum("bqhd,bkhd->bhqk", q64, k64) * 0.25
        sc = np.exp(sc - sc.max(axis=-1, keepdims=True))
        np.testing.assert_allclose(y_m, (np.einsum("bhqk,bkhd->bqhd", sc / sc.sum(axis=-1, keepdims=True), v64).reshape(4, 8, 16)) @ np.asarray(a_h.out.w.value, np.float64).T, rtol=1e-5, atol=1e-5)

        x_s, rp_s = jm.global_array(x_m), jm.rope_tables(8, 4)
        segs_s = (jm.global_array(np.array([[0, 0, 0, 0, 1, 1, 1, 1]] * 4, np.int32)), jm.global_array(np.array([[0, 0, 1, 1, 1, 1, 2, 2]] * 4, np.int32)))
        v_self, g_self = jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.mean(m(x_s, segment_ids=segs_s, is_causal=False, rope=rp_s) ** 2)))(a_def))
        v_cr, g_cr = jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.mean(m(x_s, x_s, segment_ids=segs_s, is_causal=False, rope=rp_s) ** 2)))(a_def))
        np.testing.assert_allclose(float(v_self), float(v_cr), rtol=1e-5, atol=1e-5)
        _assert_tree_close(g_self, g_cr, rtol=1e-5, atol=1e-5)

        # 3. Xla sliding-window float64 fwd+bwd parity (causal, MQA, segments, unbounded sides, q_len != kv_len, bf16).
        for ws, causal, kv_h, ql, kl, use_seg, dt, tol in [
            ((4, 0), True, 2, 16, 16, False, jnp.float32, 1e-4),
            ((4, 4), False, 1, 16, 16, False, jnp.float32, 1e-4),
            ((4, 2), True, 2, 16, 16, True, jnp.float32, 1e-4),
            ((4, None), False, 2, 16, 16, False, jnp.float32, 1e-4),
            ((None, 4), False, 2, 16, 16, False, jnp.float32, 1e-4),
            ((None, None), False, 2, 16, 16, False, jnp.float32, 1e-4),
            ((4, 4), False, 2, 12, 20, False, jnp.float32, 1e-4),
            ((4, 0), True, 2, 16, 16, True, jnp.bfloat16, 2e-2),
        ]:
            q_j, k_j, v_j, do_j = (jnp.asarray(rng.standard_normal(s).astype(np.float32), dt) for s in ((2, ql, 4, 8), (2, kl, kv_h, 8), (2, kl, kv_h, 8), (2, ql, 4, 8)))
            qs = np.broadcast_to(np.concatenate([np.zeros(ql // 2, np.int32), np.ones(ql - ql // 2, np.int32)]), (2, ql)).copy()
            ks = np.broadcast_to(np.concatenate([np.zeros(kl // 2, np.int32), np.ones(kl - kl // 2, np.int32)]), (2, kl)).copy()
            segs_j = (jnp.asarray(qs), jnp.asarray(ks)) if use_seg else None
            impl_w = jm.attention.Xla(window_size=ws)

            def ws_fwd(a: jax.Array, b: jax.Array, c: jax.Array) -> tuple[jax.Array, jax.Array]:
                out = impl_w(a, b, c, None, segs_j, is_causal=causal, scale=0.25)
                return jnp.sum(out.astype(jnp.float32) * do_j.astype(jnp.float32)), out

            (_, out_w), grads_w = jax.device_get(jax.jit(jax.value_and_grad(ws_fwd, (0, 1, 2), has_aux=True))(q_j, k_j, v_j))
            q64, k64, v64, do64 = (np.asarray(jax.device_get(a), np.float64) for a in (q_j, k_j, v_j, do_j))
            rep = 4 // kv_h
            kr, vr = np.repeat(k64, rep, axis=2), np.repeat(v64, rep, axis=2)
            qi, ki = np.arange(ql)[:, None], np.arange(kl)[None, :]
            allow = (qi >= ki if causal else True) & ((qi - ki) <= ws[0] if ws[0] is not None else True) & ((ki - qi) <= ws[1] if ws[1] is not None else True)
            allow = np.broadcast_to(allow, (2, 1, ql, kl)) & (qs[:, None, :, None] == ks[:, None, None, :] if use_seg else True)
            p64 = np.exp((s64 := np.where(allow, np.einsum("bqhd,bkhd->bhqk", q64, kr) * 0.25, -np.inf)) - s64.max(axis=-1, keepdims=True))
            p64 /= p64.sum(axis=-1, keepdims=True)
            dp64 = np.einsum("bqhd,bkhd->bhqk", do64, vr)
            ds64 = p64 * (dp64 - (dp64 * p64).sum(axis=-1, keepdims=True)) * 0.25
            refs = (
                np.einsum("bhqk,bkhd->bqhd", p64, vr),
                np.einsum("bhqk,bkhd->bqhd", ds64, kr),
                np.einsum("bhqk,bqhd->bkhd", ds64, q64).reshape(2, kl, kv_h, rep, 8).sum(axis=3),
                np.einsum("bhqk,bqhd->bkhd", p64, do64).reshape(2, kl, kv_h, rep, 8).sum(axis=3),
            )
            for got_a, ref_a in zip((out_w, *grads_w), refs, strict=True):
                np.testing.assert_allclose(np.asarray(got_a, np.float64), ref_a, rtol=tol, atol=tol)

        # 4. 2D/3D multi-axis RoPE, per-axis theta, and partial RoPE (bthk & bhtk).
        py, px, pt = jnp.repeat(jnp.arange(4, dtype=jnp.int32), 4), jnp.tile(jnp.arange(4, dtype=jnp.int32), 4), jnp.repeat(jnp.arange(2, dtype=jnp.int32), 8)
        r3d = jm.rope_tables((pt, py, px), 24, theta=(10_000.0, 1_000.0, 100.0))
        rt, ry, rx = jm.rope_tables(pt, 8, theta=10_000.0), jm.rope_tables(py, 8, theta=1_000.0), jm.rope_tables(px, 8, theta=100.0)
        for idx in (0, 1):
            np.testing.assert_allclose(np.asarray(r3d[idx]), np.concatenate([np.asarray(rt[idx]), np.asarray(ry[idx]), np.asarray(rx[idx])], axis=-1), atol=1e-6)
        rp_part = jm.rope_tables(8, 8)
        for layout in ("bthk", "bhtk"):
            xp_np = rng.standard_normal((4, 8, 4, 16) if layout == "bthk" else (4, 4, 8, 16)).astype(np.float32)
            got_p = np.asarray(jax.device_get(jm.apply_rope(jnp.asarray(xp_np, out_sharding=jax.P()), rp_part, layout)))
            np.testing.assert_allclose(got_p[..., :8], np.asarray(jax.device_get(jm.apply_rope(jnp.asarray(xp_np[..., :8], out_sharding=jax.P()), rp_part, layout))), rtol=1e-6, atol=1e-6)
            np.testing.assert_array_equal(got_p[..., 8:], xp_np[..., 8:])


@cpu4
def test_splash_attention_interpret() -> None:
    """Verify Splash(interpret=True) parity vs Xla on causal sliding-window + segment_ids + bf16, GQA FSDP -> TP4 reload, and replicated-Q/sharded-KV."""
    rng = np.random.default_rng(101)
    m_fsdp, m_tp4 = mesh((4,), ("fsdp",)), mesh((1, 4), ("fsdp", "tp"))

    with jax.set_mesh(m_fsdp), jm.rules(jm.FSDP):
        q_j, k_j, v_j, do_j = (
            jax.reshard(jnp.asarray(rng.standard_normal(s).astype(np.float32), jnp.bfloat16), jax.P("fsdp", None, None, None)) for s in ((4, 128, 4, 8), (4, 128, 2, 8), (4, 128, 2, 8), (4, 128, 4, 8))
        )
        seg_j = jax.reshard(jnp.asarray(np.broadcast_to(np.concatenate([np.zeros(64, np.int32), np.ones(64, np.int32)]), (4, 128)).copy()), jax.P("fsdp", None))

        def run_kern(impl: jm.attention.Kernel) -> list[np.ndarray]:
            bhtk = impl.layout == "bhtk"
            qi, ki, vi, doi = (jnp.swapaxes(a, 1, 2) for a in (q_j, k_j, v_j, do_j)) if bhtk else (q_j, k_j, v_j, do_j)

            def fwd(a: jax.Array, b: jax.Array, c: jax.Array) -> tuple[jax.Array, jax.Array]:
                out = jax.shard_map(
                    lambda aq, ak, av, s: impl(aq, ak, av, None, (s, s), is_causal=True, scale=0.25),
                    out_specs=jax.P("fsdp", None, None, None),
                    check_vma=isinstance(impl, jm.attention.Xla),
                )(a, b, c, seg_j)
                return jnp.sum(out.astype(jnp.float32) * doi.astype(jnp.float32)), out

            (_, out_k), grads_k = jax.device_get(jax.jit(jax.value_and_grad(fwd, (0, 1, 2), has_aux=True))(qi, ki, vi))
            return [np.asarray(np.swapaxes(a, 1, 2) if bhtk else a, np.float32) for a in (out_k, *grads_k)]

        _assert_tree_close(run_kern(jm.attention.Splash(window_size=(32, 16), interpret=True)), run_kern(jm.attention.Xla(window_size=(32, 16))), rtol=2e-2, atol=2e-2)

    x_sp = rng.standard_normal((4, 128, 64)).astype(np.float32) * 0.2
    with jax.set_mesh(m_fsdp), jm.rules(jm.FSDP):
        a_sp = jm.Attention(64, jax.random.key(0), heads=8, kv_heads=2, impl=jm.attention.Splash(interpret=True))
        v_xla, g_xla = jax.device_get(
            jax.jit(jax.value_and_grad(lambda m, a: jnp.sum(m(a, is_causal=True) ** 2)))(
                a_sp.replace(impl=jm.attention.Xla()), jax.reshard(jnp.asarray(x_sp), jm.spec(("activation_batch", "activation_length", "activation_embed")))
            )
        )
    for rules_sp in (jm.TP, jm.TP | {"activation_heads": None, "activation_kv_heads": "tp"}):
        with jax.set_mesh(m_tp4), jm.rules(rules_sp):
            v_sp, g_sp = jax.device_get(
                jax.jit(jax.value_and_grad(lambda m, a: jnp.sum(m(a, is_causal=True) ** 2)))(
                    jax.reshard(a_sp, jm.specs(a_sp, rules_sp)), jax.reshard(jnp.asarray(x_sp), jm.spec(("activation_batch", "activation_length", "activation_embed")))
                )
            )
            np.testing.assert_allclose(float(v_sp), float(v_xla), rtol=1e-3, atol=1e-3)
            _assert_tree_close(g_sp, g_xla, rtol=1e-3, atol=1e-3)


@cpu4
def test_grouped_conv_sharded_norms_and_size_one() -> None:
    """Verify grouped Conv (incl. groups < conv_out shards), sharded norms + SP, size-1 dims/specs, and Embed OOB."""
    rng = np.random.default_rng(23)
    m1, m_tp2, m_tp4 = mesh((1,), ("fsdp",)), mesh((1, 2, 2), ("data", "fsdp", "tp")), mesh((1, 4), ("fsdp", "tp"))

    # 1. Grouped Conv (1D/2D/3D, groups=2 & depthwise=8, groups=2 < tp=4 with cin=8 & cin=6) vs 1-device ref + groups=3 ValueError.
    conv_vg = jax.jit(jax.value_and_grad(lambda m, a: jnp.mean(m(a) ** 2), (0, 1)))
    rules_both = jm.TP | {"conv_in": "fsdp", "conv_out": "tp", "activation_conv_out": "tp"}
    rules_tp = jm.TP | {"conv_out": "tp", "activation_conv_out": "tp"}
    for msh, r_c, cin, cout, kshape, sshape, groups, stride, pad in [
        (m_tp2, rules_both, 8, 8, (3, 3), (6, 6), 2, 1, "SAME"),
        (m_tp2, rules_both, 8, 8, (3, 3), (6, 6), 8, 1, "SAME"),
        (m_tp2, rules_both, 8, 8, (3,), (6,), 2, 1, "SAME"),
        (m_tp2, rules_both, 8, 8, (3, 3, 3), (4, 4, 4), 2, 1, "SAME"),
        (m_tp4, rules_tp, 8, 16, (3, 3), (6, 6), 2, (2, 1), ((1, 1), (0, 2))),
        (m_tp4, rules_tp, 6, 8, (3, 3), (6, 6), 2, (2, 1), ((1, 1), (0, 2))),
    ]:
        cx_np = rng.standard_normal((4, *sshape, cin)).astype(np.float32) * 0.2
        with jax.set_mesh(m1), jm.rules(jm.REPLICATED):
            c_ref = jm.Conv(cin, cout, kshape, jax.random.key(cin + groups), groups=groups, stride=stride, padding=pad)
            vc_ref, (gm_ref, gx_ref) = jax.device_get(conv_vg(c_ref, jnp.asarray(cx_np)))
            w_h, b_h = np.asarray(jax.device_get(c_ref.w.value)), np.asarray(jax.device_get(c_ref.b.value)) if c_ref.b is not None else None
        with jax.set_mesh(msh), jm.rules(r_c):
            c_sh = jm.Conv(cin, cout, kshape, jax.random.key(cin + groups), groups=groups, stride=stride, padding=pad)
            assert c_sh.b is not None and b_h is not None
            c_sh = c_sh.replace(w=c_sh.w.replace(value=jax.reshard(jnp.asarray(w_h), jm.specs(c_sh.w.value))), b=c_sh.b.replace(value=jax.reshard(jnp.asarray(b_h), jm.specs(c_sh.b.value))))
            x_sh = jax.reshard(jnp.asarray(cx_np), jm.spec(("activation_batch", *(None,) * len(kshape), None), shape=cx_np.shape))
            vc_sh, (gm_sh, gx_sh) = jax.device_get(conv_vg(c_sh, x_sh))
            np.testing.assert_allclose(float(vc_sh), float(vc_ref), rtol=1e-4, atol=1e-4)
            _assert_tree_close((gm_sh, gx_sh), (gm_ref, gx_ref))
    with jax.set_mesh(m_tp4), jm.rules(rules_tp):
        with pytest.raises(ValueError, match="must divide each other"):
            jm.Conv(6, 12, (3, 3), jax.random.key(6), groups=3)(jax.reshard(jnp.ones((2, 4, 4, 6)), jm.spec(("activation_batch", None, None, None))))
    with jax.set_mesh(m1), jm.rules(jm.REPLICATED):
        c_rep = jm.Conv(4, 4, (3, 3), jax.random.key(7), stride=1)
        x_c = jnp.ones((2, 6, 6, 4))
        np.testing.assert_allclose(np.asarray(c_rep.replace(stride=2)(x_c)), np.asarray(c_rep.replace(stride=(2, 2))(x_c)), rtol=0, atol=0)

    # 2. Sharded norms (SP LayerNorm/RMSNorm, FSDP BatchNorm train+eval) vs 1-device ref.
    x_n, img_n = rng.standard_normal((BATCH, SEQ, DIM)).astype(np.float32), rng.standard_normal((BATCH, 4, 4, DIM)).astype(np.float32)
    with jax.set_mesh(m1), jm.rules(jm.REPLICATED):
        sp_ref = jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.mean(m[1](m[0](jnp.asarray(x_n))) ** 2)))((jm.RMSNorm(DIM), jm.LayerNorm(DIM))))
        bn_ref = jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.mean(m(jnp.asarray(img_n))[0] ** 2)))(jm.BatchNorm(DIM)))
    with jax.set_mesh(mesh((2, 2), ("fsdp", "tp"))), jm.rules(jm.TP | {"activation_length": "tp", "norm": "tp"}):
        x_sp = jax.reshard(jm.global_array(x_n), jax.P("fsdp", "tp", None))
        _assert_tree_close(jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.mean(m[1](m[0](x_sp)) ** 2)))((jm.RMSNorm(DIM), jm.LayerNorm(DIM)))), sp_ref, rtol=1e-5, atol=1e-5)
    with jax.set_mesh(mesh((1, 4), ("data", "fsdp"))), jm.rules(jm.FSDP | {"norm": "fsdp"}):
        img4, bn_m = jm.global_array(img_n), jm.BatchNorm(DIM)
        assert jax.typeof(bn_m.mean.value).sharding.spec == jax.P("fsdp")
        _assert_tree_close(jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.mean(m(img4)[0] ** 2)))(bn_m)), bn_ref, rtol=1e-5, atol=1e-5)
        assert np.all(np.isfinite(np.asarray(jax.device_get(bn_m(img4)[1].train(False)(img4)[0]))))

    # 3. Size-1 sharding specs & layers + Embed OOB NaN (uint8 / int64).
    with jax.set_mesh(m_tp2):
        assert jm.sharding.spec(("mlp", "embed"), jm.FSDP, shape=(1, 64)) == jax.P(None, "fsdp")
        assert jm.sharding.spec(("layers", "mlp", "embed"), jm.FSDP | {"layers": "fsdp"}, shape=(1, 64)) == jax.P(None, None)
        with jm.rules(jm.TP):
            assert jm.sharding.axis_size("activation_heads") == 2 and jm.sharding.axis_size(jax.P("fsdp", "tp")) == 4
            with jm.rules(kv_heads=None, activation_kv_heads=None):
                assert jm.spec(("kv_heads", "embed")) == jax.P(None, "fsdp") and jm.sharding.axis_size("activation_kv_heads") == 1
            assert jm.spec(("kv_heads", "embed")) == jax.P("tp", "fsdp")
        with jm.rules(jm.TP_VOCAB | {"norm": "tp"}):
            x1 = jnp.ones((1, 4, 1), out_sharding=jax.P(None, None, None))
            x8 = jnp.ones((1, 4, 8), out_sharding=jax.P(None, None, None))
            size1_vals = jax.device_get(
                jax.jit(
                    lambda: (
                        jax.value_and_grad(lambda m: jnp.sum(m(x1)))(jm.Linear(1, 16, jax.random.key(0), axes=("embed", "mlp")))[0],
                        jax.value_and_grad(lambda m: jnp.sum(m(x1)))(jm.MLP(1, 1, jax.random.key(1), gated=True))[0],
                        jax.value_and_grad(lambda m: jnp.sum(m(x1)))(jm.LayerNorm(1))[0],
                        jax.value_and_grad(lambda m: jnp.sum(m(x1)))(jm.RMSNorm(1))[0],
                        jax.value_and_grad(lambda m: jnp.sum(m(x1)[0]))(jm.BatchNorm(1))[0],
                        jax.value_and_grad(lambda e: jnp.sum(e.attend(x8)))(jm.Embed(1, 8, jax.random.key(2)))[0],
                    )
                )()
            )
            assert all(np.isfinite(float(v)) for v in size1_vals)
            emb = jm.Embed(16, 8, jax.random.key(3))
            for oob in (np.array([[16, 1, 2, 3]] * 4, np.uint8), np.array([[-1, 1, 2, 3]] * 4, np.int64)):
                yo = np.asarray(jax.device_get(jax.jit(lambda e, i: e(i))(emb, jm.global_array(oob))))
                assert np.all(np.isnan(yo[0, 0])) and np.all(np.isfinite(yo[0, 1:]))


@cpu4
def test_losses_edge_cases_and_numerics() -> None:
    """Verify reduced/unreduced loss inputs, bf16 direct loss float32 parity, pytree exclude/classes/pad/empty, widening gather, and extreme logits."""
    rng = np.random.default_rng(527)
    with jax.set_mesh(mesh((2, 2), ("fsdp", "tp"))), jm.rules(jm.TP_VOCAB):
        x_np, w_np = rng.standard_normal((4, 6, 16)).astype(np.float32) * 0.2, rng.standard_normal((32, 16)).astype(np.float32) * 0.2
        y_np = rng.integers(0, 32, (4, 6), dtype=np.int32)
        x_sh, w_sh, y_sh = jax.reshard(jnp.asarray(x_np), jax.P("fsdp", None, None)), jax.reshard(jnp.asarray(w_np), jax.P(("tp", "fsdp"), None)), jax.reshard(jnp.asarray(y_np), jax.P("fsdp", None))
        z_sh = jax.reshard(jnp.asarray(x_np @ w_np.T), jax.P("fsdp", None, "tp"))

        # 1. reduced={"tp"} inputs match plain inputs; unreduced raises AssertionError.
        _assert_tree_close(
            jax.device_get(jax.jit(jax.value_and_grad(lambda z: jm.cross_entropy(jax.reshard(z, jax.P("fsdp", None, None, reduced={"tp"})), y_sh)))(z_sh)),
            jax.device_get(jax.jit(jax.value_and_grad(lambda z: jm.cross_entropy(z, y_sh)))(z_sh)),
            rtol=1e-6,
            atol=1e-6,
        )
        _assert_tree_close(
            jax.device_get(jax.jit(jax.value_and_grad(lambda a, b: jm.fused_cross_entropy(jax.reshard(a, jax.P("fsdp", None, None, reduced={"tp"})), y_sh, b, chunk=4), (0, 1)))(x_sh, w_sh)),
            jax.device_get(jax.jit(jax.value_and_grad(lambda a, b: jm.fused_cross_entropy(a, y_sh, b, chunk=4), (0, 1)))(x_sh, w_sh)),
            rtol=1e-6,
            atol=1e-6,
        )
        with pytest.raises(AssertionError):
            jm.cross_entropy(jax.reshard(z_sh, jax.P("fsdp", None, None, unreduced={"tp"})), y_sh)
        with pytest.raises(AssertionError):
            jm.fused_cross_entropy(jax.reshard(x_sh, jax.P("fsdp", None, None, unreduced={"tp"})), y_sh, w_sh, chunk=4)

        # 2. Direct bf16 softmax_loss & sigmoid_loss return float32 matching float32 precision.
        z_bf16 = jax.reshard(jnp.asarray(rng.standard_normal((4, 8)).astype(np.float32)), jax.P("fsdp", "tp")).astype(jnp.bfloat16)
        yt = jax.reshard(jax.nn.one_hot(jnp.asarray(rng.integers(0, 8, (4,), dtype=np.int32)), 8, dtype=jnp.bool_), jax.P("fsdp", "tp"))
        for fn in (losses.softmax_loss, losses.sigmoid_loss):
            l_bf, g_bf = jax.jit(fn)(z_bf16, yt)
            assert l_bf.dtype == jnp.float32 and g_bf.dtype == jnp.float32
            _assert_tree_close(jax.device_get((l_bf, g_bf)), jax.device_get(jax.jit(fn)(z_bf16.astype(jnp.float32), yt)), rtol=1e-6, atol=1e-6)

        # 3. fused_loss: transposed exclude guard, classes=1 + pad>0 + nested exclude + P(None,"fsdp",None) + 0-row empty + NaN-safe correct.
        with pytest.raises(AssertionError):
            jm.fused_cross_entropy(
                x_sh,
                y_sh,
                w_sh,
                chunk=4,
                exclude=(lambda r, c: r[:, None] == c[None, :], jax.reshard(jnp.ones((6, 4), jnp.int32), jax.P(None, None)), jax.reshard(jnp.arange(32, dtype=jnp.int32), jax.P(("tp", "fsdp")))),
            )
        x_p = jax.reshard(jnp.asarray(rng.standard_normal((3, 4, 8)).astype(np.float32)), jax.P(None, "fsdp", None))
        w_p_np = rng.standard_normal((4, 8)).astype(np.float32)
        w_p_np[1:] = np.nan
        w_p = jax.reshard(jnp.asarray(w_p_np), jax.P(("tp", "fsdp"), None))
        y_1, ex_tree, cols_p = (
            jax.reshard(jnp.zeros((3, 4), jnp.int32), jax.P(None, "fsdp")),
            {"a": jax.reshard(jnp.full((3, 4), 9, jnp.int32), jax.P(None, "fsdp"))},
            jax.reshard(jnp.arange(4, dtype=jnp.int32), jax.P(("tp", "fsdp"))),
        )
        v_c1, (dx_c1, dw_c1) = jax.device_get(
            jax.jit(jax.value_and_grad(lambda a, w: jm.fused_cross_entropy(a, y_1, w, classes=1, chunk=4, exclude=(lambda r, c: r["a"][:, None] == c[None, :], ex_tree, cols_p)), (0, 1)))(x_p, w_p)
        )
        assert np.isfinite(float(v_c1)) and np.all(np.isfinite(np.asarray(dx_c1))) and np.all(np.asarray(dw_c1)[1:] == 0.0)
        assert float(jm.fused_cross_entropy(jax.reshard(jnp.zeros((0, 8), jnp.float32), jax.P("fsdp", None)), jax.reshard(jnp.zeros((0,), jnp.int32), jax.P("fsdp")), w_p, chunk=4)) == 0.0
        x_nan = rng.standard_normal((4, 8)).astype(np.float32)
        x_nan[0, 0] = np.nan
        _, ok = jax.jit(
            lambda a: jm.fused_loss(
                a, jax.reshard(jnp.zeros((4,), jnp.int32), jax.P("fsdp")), jax.reshard(jnp.asarray(rng.standard_normal((16, 8)).astype(np.float32)), jax.P(("tp", "fsdp"), None)), losses.softmax_loss
            )
        )(jax.reshard(jnp.asarray(x_nan), jax.P("fsdp", None)))
        assert not bool(np.asarray(jax.device_get(ok))[0])

        # 4. Dense extreme logits (±1e6, 3-way tie, z_loss=1e-4), scalar-only sigmoid AR, and non-bool masks.
        z_ext_np = np.array([[1e6, -1e6, 0.0, -1e6], [1e4, 1e4, 1e4, 0.0], [-1e6, -1e6 + 1.0, -1e6 + 2.0, -1e6 + 3.0], [1e4, 1e4, 1e4, 1e4]], dtype=np.float32)
        y_ext_np = np.array([0, 1, 3, 2], dtype=np.int32)
        z64 = z_ext_np.astype(np.float64)
        lse64 = np.log(np.exp(z64 - z64.max(axis=-1, keepdims=True)).sum(axis=-1)) + z64.max(axis=-1)
        z_ext, y_ext = jax.reshard(jnp.asarray(z_ext_np), jax.P("fsdp", "tp")), jax.reshard(jnp.asarray(y_ext_np), jax.P("fsdp"))
        l_ce, g_ce = jax.device_get(jax.jit(jax.value_and_grad(lambda z: jm.cross_entropy(z, y_ext, z_loss=1e-4)))(z_ext))
        np.testing.assert_allclose(float(l_ce), float(np.mean(lse64 - z64[np.arange(4), y_ext_np] + 1e-4 * lse64**2)), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(g_ce, np.float64), ((1.0 + 2e-4 * lse64[:, None]) * np.exp(z64 - lse64[:, None]) - np.eye(4)[y_ext_np]) / 4.0, rtol=1e-5, atol=1e-5)
        z_sig, y_sig = (
            jax.reshard(jnp.asarray(rng.standard_normal((4, 16)).astype(np.float32)), jax.P("fsdp", "tp")),
            jax.reshard(jnp.asarray((rng.random((4, 16)) > 0.5).astype(np.float32)), jax.P("fsdp", "tp")),
        )
        ar_sig = [
            line.strip() for line in str(jax.jit(jax.value_and_grad(lambda z: jm.sigmoid_cross_entropy(z, y_sig, classes=12))).lower(z_sig).compile().as_text()).splitlines() if "all-reduce(" in line
        ]
        assert ar_sig and all("= f32[] all-reduce(" in line for line in ar_sig)
        m_b = jax.reshard(jnp.array([True, False, True, True]), jax.P("fsdp"))
        np.testing.assert_allclose(float(jm.cross_entropy(z_ext, y_ext, mask=m_b.astype(jnp.int32) * 3)), float(jm.cross_entropy(z_ext, y_ext, mask=m_b)), rtol=0, atol=1e-6)

    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(jm.FSDP):
        w16 = jax.reshard(jnp.asarray(rng.standard_normal((32, 16)).astype(np.float32)).astype(jnp.bfloat16), jm.spec(("vocab", "embed")))
        sdy_f = (
            jax.jit(lambda a, w: jm.fused_cross_entropy(a, jm.global_array(rng.integers(0, 16, (BATCH,), dtype=np.int32)), w))
            .lower(jm.global_array(rng.standard_normal((BATCH, 16)).astype(np.float32)), w16)
            .as_text("stablehlo")
        )
        assert "tensor<32x16xbf16>" in sdy_f and not any("tensor<32x16xf32>" in line and "sdy.sharding_constraint" in line and '"fsdp"' in line for line in sdy_f.splitlines())


@cpu4
def test_optim_sharded_layers_muon_and_hyperball() -> None:
    """Verify sharded-layers Muon 0-collective packing, cancellation-free coalesced Hyperball, grouped grad_norm, SGD(m=0), AdamW, and accumulate."""
    rng = np.random.default_rng(524)
    m1, m_fsdp, m_tp2 = mesh((1,), ("fsdp",)), mesh((4,), ("fsdp",)), mesh((2, 2), ("fsdp", "tp"))

    # 1. Stacked(MLP) + Muon under FSDP|layers=fsdp (CP=0, AG=0, A2A=0), FSDP|layers=data, TP|layers=fsdp (CP=0, AG=0, A2A<=2) + 4D newton_schulz.
    with jax.set_mesh(m1), jm.rules(jm.REPLICATED):
        m_ref = jm.Stacked(lambda k: jm.MLP(32, 64, k, gated=True), 4, jax.random.key(0))
        g_host = jax.tree.map(lambda a: rng.standard_normal(a.shape).astype(np.float32) * 0.1, m_ref)
        ref_model = jax.device_get(jax.jit(lambda o, g: o.update(g))(jm.Optimizer(m_ref, jm.Muon(jm.constant(1e-2), wrt=jm.Param)), jax.tree.map(jnp.asarray, g_host)).model)

    for shape, axes, rules, max_a2a in [
        ((4,), ("fsdp",), jm.FSDP | {"layers": "fsdp"}, 0),
        ((2, 2), ("data", "fsdp"), jm.FSDP | {"layers": "data"}, 2),
        ((2, 2), ("fsdp", "tp"), jm.TP | {"layers": "fsdp"}, 2),
        ((2, 2), ("fsdp", "tp"), jm.TP, 2),
    ]:
        with jax.set_mesh(mesh(shape, axes)), jm.rules(rules):
            m_sh = jax.reshard(jax.tree.map(lambda a: jnp.asarray(np.asarray(a)), jax.device_get(m_ref)), jm.specs(m_ref, rules))
            g_sh = jax.reshard(jax.tree.map(jnp.asarray, g_host), jm.specs(m_ref, rules))
            opt_sh = jm.Optimizer(m_sh, jm.Muon(jm.constant(1e-2), wrt=jm.Param))
            comp = jax.jit(lambda o, g: o.update(g)).lower(opt_sh, g_sh).compile()
            hlo = str(comp.as_text())
            assert hlo.count("collective-permute(") == 0 and hlo.count("all-gather(") == 0 and hlo.count("all-to-all(") <= max_a2a
            _assert_tree_close(jax.device_get(comp(opt_sh, g_sh).model), ref_model, rtol=1e-5, atol=1e-5)

    with jax.set_mesh(m_tp2):
        hlo_ns = str(
            jax.jit(lambda a: jm.newton_schulz(a, 5)).lower(jax.reshard(jnp.asarray(rng.standard_normal((3, 2, 16, 16)).astype(np.float32)), jax.P(None, "fsdp", "tp", None))).compile().as_text()
        )
        assert "all-gather(" not in hlo_ns and hlo_ns.count("all-to-all(") == 2

    # 2. Hyperball cancellation immunity, loud NaN propagation, PyTree mismatch guard, and mixed-depth float64 parity.
    for msh, rules, p_vec, u_vec, p_orth, u_orth in [
        (m1, jm.REPLICATED, np.array([1.0], np.float32), np.array([1.0], np.float32), np.array([1.0, 1e-4], np.float32), np.array([1.0, 0.0], np.float32)),
        (
            m_fsdp,
            jm.FSDP,
            np.array([1.0, 0.0, 0.0, 0.0], np.float32),
            np.array([1.0, 0.0, 0.0, 0.0], np.float32),
            np.array([1.0, 1e-4, 0.0, 0.0], np.float32),
            np.array([1.0, 0.0, 0.0, 0.0], np.float32),
        ),
    ]:
        with jax.set_mesh(msh), jm.rules(rules):
            pspec = jm.spec(("embed",), shape=p_vec.shape)
            for p_np, u_np, lr_val, want_norm in [(p_vec, u_vec, 0.9999, 1.0), (p_orth, u_orth, 1.0, math.sqrt(1.0 + 1e-8)), (p_vec, u_vec, 1.0, 0.0)]:
                opt_c = jm.Optimizer(jm.Param(jax.reshard(jnp.asarray(p_np), pspec), axes=("embed",)), jm.Hyperball(jm.SGD(jm.constant(lr_val), momentum=0.0, wrt=jm.Param)))
                upd = np.asarray(jax.device_get(jax.jit(lambda o, g: o.update(g))(opt_c, jm.Param(jax.reshard(jnp.asarray(u_np), pspec), axes=("embed",))).model.value))
                assert np.all(np.isfinite(upd))
                np.testing.assert_allclose(float(np.linalg.norm(upd)), want_norm, atol=1e-5, rtol=1e-5)

    class MixedDepth(jm.Module):
        head: jm.Linear
        s4: jm.Stacked[jm.Linear]
        s8: jm.Stacked[jm.Linear]

    with jax.set_mesh(m1), jm.rules(jm.REPLICATED):
        mix_ref = MixedDepth(
            jm.Linear(8, 8, jax.random.key(10), axes=("embed", "mlp"), bias=False),
            jm.Stacked(lambda k: jm.Linear(8, 8, k, axes=("embed", "mlp"), bias=False), 4, jax.random.key(11)),
            jm.Stacked(lambda k: jm.Linear(8, 8, k, axes=("embed", "mlp"), bias=False), 8, jax.random.key(12)),
        )
        g_mix = jax.tree.map(lambda a: rng.standard_normal(a.shape).astype(np.float32) * 0.3, jax.device_get(mix_ref))
        p_mix = jax.tree.map(lambda a: np.asarray(a, np.float64), jax.device_get(mix_ref))

        def hb_ref64(p_arr: np.ndarray, g_arr: np.ndarray, lead: int) -> np.ndarray:
            ax = tuple(range(lead, p_arr.ndim))
            r, un = np.sqrt(np.sum(p_arr**2, axis=ax, keepdims=True)), np.sqrt(np.sum(g_arr**2, axis=ax, keepdims=True))
            q = p_arr - (0.1 * r / un) * g_arr
            return (r / np.sqrt(np.sum(q**2, axis=ax, keepdims=True))) * q

        want_mix = [hb_ref64(p_mix.head.w.value, g_mix.head.w.value, 0), hb_ref64(p_mix.s4.layers.w.value, g_mix.s4.layers.w.value, 1), hb_ref64(p_mix.s8.layers.w.value, g_mix.s8.layers.w.value, 1)]
        p_nan = jm.Param(jnp.array([1.0, 2.0], jnp.float32))
        assert np.all(np.isnan(np.asarray(jm.Optimizer(p_nan, jm.Hyperball(jm.SGD(jm.constant(0.1), momentum=0.0, wrt=jm.Param))).update(jm.Param(jnp.array([np.nan, 1.0], jnp.float32))).model.value)))
        assert np.all(
            np.isnan(np.asarray(jm.Optimizer(p_nan, jm.Hyperball(jm.SGD(jm.constant(float("nan")), momentum=0.0, wrt=jm.Param))).update(jm.Param(jnp.array([1.0, 0.0], jnp.float32))).model.value))
        )
        lin_b, lin_nb = jm.Linear(4, 4, jax.random.key(20), bias=True), jm.Linear(4, 4, jax.random.key(20), bias=False)
        with pytest.raises(AssertionError, match="PyTree structure"):
            jm.Optimizer(lin_b, jm.Hyperball(jm.SGD(jm.constant(0.1), momentum=0.0, wrt=jm.Param))).update(lin_nb, model=lin_nb)

    for rules_m in (jm.TP_VOCAB, jm.TP | {"layers": "fsdp"}):
        with jax.set_mesh(m_tp2), jm.rules(rules_m):
            m_sh = jax.tree.map(lambda a, s: jax.reshard(jnp.asarray(a, jnp.float32), s), p_mix, jm.specs(mix_ref, rules_m))
            g_sh = jax.tree.map(lambda a, s: jax.reshard(jnp.asarray(a, jnp.float32), s), g_mix, jm.specs(mix_ref, rules_m))
            _assert_tree_close(
                jax.device_get(jax.jit(lambda o, g: o.update(g))(jm.Optimizer(m_sh, jm.Hyperball(jm.SGD(jm.constant(0.1), momentum=0.0, wrt=jm.Param))), g_sh).model), want_mix, rtol=1e-5, atol=1e-5
            )
    with jax.set_mesh(m_fsdp), jm.rules(jm.FSDP):
        p_rep_np, g_rep_np = rng.standard_normal((8,)).astype(np.float32), rng.standard_normal((8,)).astype(np.float32)
        p_sh_v = jm.Param(jax.reshard(jnp.asarray(p_rep_np), jax.P("fsdp")), axes=("embed",))
        g_rep_v = jm.Param(jax.reshard(jnp.asarray(g_rep_np), jax.P()), axes=("embed",))
        got_rep = np.asarray(jax.device_get(jax.jit(lambda o, g: o.update(g))(jm.Optimizer(p_sh_v, jm.Hyperball(jm.SGD(jm.constant(0.1), momentum=0.0, wrt=jm.Param))), g_rep_v).model.value))
        np.testing.assert_allclose(got_rep, hb_ref64(p_rep_np.astype(np.float64), g_rep_np.astype(np.float64), 0), rtol=1e-5, atol=1e-5)

    # 3. Grouped scalar grad_norm (1 f32[] AR), SGD(m=0) zero-state, AdamW(step=10M, b1=0), accumulate 0-collectives + zero-weight + float0.
    with jax.set_mesh(m_tp2), jm.rules(jm.TP_VOCAB):
        layers_u = [jm.MLP(16, 32, jax.random.key(i), gated=True) for i in range(4)]
        ars = [line.strip() for line in str(jax.jit(jm.optim.grad_norm).lower(layers_u).compile().as_text()).splitlines() if "all-reduce(" in line]
        assert len(ars) == 1 and "= f32[] all-reduce(" in ars[0]
        lin_s = jm.Linear(8, 8, jax.random.key(30), axes=("embed", "mlp"), bias=False)
        assert jm.Optimizer(lin_s, jm.SGD(jm.constant(0.1), momentum=0.0, wd=0.01, wrt=jm.Param)).state == ((),)
        assert jm.Optimizer(lin_s, jm.Hyperball(jm.SGD(jm.constant(0.1), momentum=0.0, wrt=jm.Param))).state[0][0] == ()
        opt_10m = jm.Optimizer(lin_s, jm.AdamW(jm.constant(1e-2), b1=0.0, wd=0.1, wrt=jm.Param)).replace(step=jnp.int32(10_000_000))
        assert np.all(np.isfinite(np.asarray(jax.device_get(jax.jit(lambda o, g: o.update(g))(opt_10m, jax.tree.map(jnp.ones_like, lin_s)).model.w.value))))
        b_acc = jax.reshard(jnp.ones((8, 16), jnp.float32), jm.spec(("activation_batch", None), shape=(8, 16)))
        assert not any(c in str(jax.jit(jm.accumulate(lambda _, b: b, 4)).lower(None, b_acc).compile().as_text()) for c in ("all-reduce(", "all-gather(", "all-to-all(", "reduce-scatter("))
        assert float(jax.device_get(jm.accumulate(lambda m, b: jnp.mean(b), 2, weight=lambda b: jnp.float32(0.0))(None, b_acc))) == 0.0
        assert jm.accumulate(lambda m, b: (jnp.mean(b), jnp.empty((), jax.dtypes.float0)), 2)(jnp.int32(0), b_acc)[1].dtype == jax.dtypes.float0


@cpu4
def test_checkpoints_cross_topology_and_logger(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify cross-topology checkpoint load (0 warnings), async data/metadata snapshot & keep/overwrite, PerProcess async load, and Logger/WandB."""
    with tempfile.TemporaryDirectory() as d:

        def make_opt_xt() -> jm.Optimizer[jm.MLP]:
            return jm.Optimizer(jm.MLP(16, 32, jax.random.key(0), gated=True), jm.Muon(jm.constant(1e-2), wrt=".*/w"), jm.AdamW(jm.constant(1e-2), wrt=jm.Param))

        p_xt = pathlib.Path(d) / "xt"
        with jax.set_mesh(mesh((1, 4), ("data", "fsdp"))), jm.rules(jm.FSDP), jm.Checkpoints(p_xt, every=1) as ck4:
            ck4.save(1, jax.jit(make_opt_xt)(), force=True)
        for shape_t in ((1, 2), (1, 1)):
            with jax.set_mesh(mesh(shape_t, ("data", "fsdp"))), jm.rules(jm.FSDP), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", UserWarning)
                with jm.Checkpoints(p_xt, every=1) as ckt:
                    opt_t = ckt.load(jax.eval_shape(make_opt_xt), step=1)
                assert not [w for w in caught if issubclass(w.category, UserWarning)]
                x_t = jnp.ones((4, 8, 16), out_sharding=jm.sharding.activation_spec(3, "activation_embed"))
                assert int(jax.device_get(jax.jit(lambda o: o.update(jax.grad(lambda m: jnp.sum(m(x_t)))(o.model)))(opt_t).step)) == 1

        with jax.set_mesh(mesh((2, 2), ("data", "fsdp"))), jm.rules(jm.FSDP | {"layers": "fsdp"}):
            bundle = {
                "fp16_st": jax.jit(lambda: jm.Stacked(lambda k: jm.MLP(16, 32, k, dtype=jnp.float16, param_dtype=jnp.float16), 4, jax.random.key(1)))(),
                "bf16": jnp.ones((4, 8), jnp.bfloat16, out_sharding=jax.P("fsdp", None)),
                "sgd0": jm.Optimizer(jm.Linear(8, 8, jax.random.key(2), bias=False), jm.SGD(jm.constant(1e-2), momentum=0.0, wrt=jm.Param)),
                "frozen": jm.Optimizer(jm.Linear(8, 8, jax.random.key(3), bias=False), jm.Frozen(wrt=jm.Param)),
            }
            with jm.Checkpoints(pathlib.Path(d) / "mix", every=1) as ckm:
                ckm.save(0, bundle, force=True)
                got_b = ckm.load(bundle, step=0)
            for a, b in zip(jax.tree.leaves(jax.device_get(got_b)), jax.tree.leaves(jax.device_get(bundle)), strict=True):
                assert a.dtype == b.dtype and a.shape == b.shape
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

        p_safe = pathlib.Path(d) / "safe"
        with jax.set_mesh(mesh((1,), ("fsdp",))), jm.rules(jm.REPLICATED):
            tree_c = {"w": jnp.ones((2,))}
            meta: dict[str, Any] = {"tag": "before", "nested": [1, 2]}
            mut_d: dict[str, Any] = {"k": 1}
            with jm.Checkpoints(p_safe, every=1, max_to_keep=1) as ck:
                ck.save(0, tree_c, data=mut_d, metadata=meta, keep=True)
                meta["tag"], mut_d["k"] = "MUTATED", 999
                meta["nested"].append(999)
                assert ck.metadata(0) == {"tag": "before", "nested": [1, 2]} and ck.data(0) == {"k": 1}
                for step_i, val_d in enumerate((0, False, "", {}, []), start=1):
                    ck.save(step_i, tree_c, data=val_d, force=True)
                    assert ck.data(step_i) == val_d
                ck.save(1, tree_c, data=None, force=True)
                assert ck.data(1) is None
                ck.save(6, tree_c, data=jm.PerProcess({"p": 7}), force=True)
                with pytest.raises(FileNotFoundError, match="use load_data for stateful data"):
                    ck.data(6)

            async def check_async_pp() -> None:
                pp = jm.PerProcess()
                bg = await pp.load(epath.Path(p_safe) / "6" / "data")
                assert pp.value is None
                await bg
                assert pp.value == {"p": 7}

            asyncio.run(check_async_pp())
            with jm.Checkpoints(p_safe, every=1, max_to_keep=1) as ck2:
                ck2.save(7, tree_c)
                assert ck2.metadata(0) == {"tag": "before", "nested": [1, 2]} and ck2.latest == 7
            p_dig = pathlib.Path(d) / "dig"
            with jm.Checkpoints(p_dig, every=1, max_to_keep=0, keep_every=3, step_digits=6) as ck6:
                for s_i in range(7):
                    ck6.save(s_i, tree_c, keep=s_i == 2)
            assert sorted(x.name for x in p_dig.iterdir() if x.is_dir()) == ["000000", "000002", "000003", "000006"]

    events: list[tuple[str, Any]] = []
    fake_run = types.SimpleNamespace(
        log=lambda vals, step: events.append(("log", (step, dict(vals)))),
        mark_preempting=lambda: events.append(("preempt", True)),
        finish=lambda exit_code=0: events.append(("finish", exit_code)),
    )
    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(init=lambda **kw: (events.append(("init", kw)), fake_run)[1]))
    for preempt in (False, True):
        events.clear()
        lg = jm.Logger(jm.WandB("proj", run_id="r1", resume="must"), should_log=True, lag=3, lr=jm.linear(start=1.0, end=0.0, steps=10))
        buf: dict[str, Any] = {"loss": jnp.bfloat16(0.0)}
        for step in (1, 1, 0, 3):
            buf["loss"] = jnp.float16(float(step))
            lg(step, buf, position=jnp.bfloat16(float(step)))
        lg.close(preempted=preempt)
        lg.close(preempted=preempt)
        logged = [payload for kind, payload in events if kind == "log"]
        assert events[0] == ("init", {"project": "proj", "id": "r1", "resume": "must"})
        assert [(s, v["loss"]) for s, v in logged] == [(1, 1.0), (1, 1.0), (0, 0.0), (3, 3.0)]
        assert "step_time" not in logged[1][1] and "step_time" not in logged[2][1] and "step_time" in logged[3][1]
        assert (("preempt", True) in events) is preempt and ("finish", 143 if preempt else 0) in events


def test_input_validation_guards() -> None:
    """Verify all fail-loud ValueError and AssertionError input guards across layers, losses, optim, attention, sharding, logger, and checkpoints."""
    with jax.set_mesh(mesh((1,), ("fsdp",))), jm.rules(jm.REPLICATED):
        attn, x = jm.Attention(16, jax.random.key(0), heads=4, kv_heads=2), jnp.ones((1, 8, 16))
        z, w, y = jnp.ones((4, 8)), jnp.ones((8, 4)), jnp.zeros((4,), jnp.int32)
        lin = jm.Linear(4, 4, jax.random.key(1))
        g_lin, opt = jax.tree.map(jnp.ones_like, lin), jm.Optimizer(lin, jm.AdamW(jm.constant(1e-2), wrt=jm.Param))
        bad_any: Any = (4,)
        for fn_v in [
            lambda: jm.Dropout(-0.1),
            lambda: jm.Dropout(float("nan")),
            lambda: jm.Attention(15, jax.random.key(0), heads=4),
            lambda: jm.Attention(16, jax.random.key(0), heads=4, kv_heads=0),
            lambda: attn(x, v=x, is_causal=False),
            lambda: attn(x, x[:, :4], segment_ids=jnp.zeros((1, 8), jnp.int32), is_causal=False),
            lambda: jm.rope_tables((), 16),
            lambda: jm.rope_tables((jnp.arange(4), jnp.arange(4)), 14),
            lambda: jm.rope_tables((jnp.arange(4), jnp.arange(4)), 16, theta=(10_000.0,)),
            lambda: jm.rope_tables(-4, 8),
            lambda: jm.rope_tables(4, 8, theta=0.0),
            lambda: jm.rope_tables(4, 8, theta=float("nan")),
            lambda: jm.apply_rope(jnp.ones((1, 8, 4, 4)), jm.rope_tables(8, 8)),
            lambda: jm.Conv(4, 8, (3, 3), jax.random.key(0), stride=(1,)),
            lambda: jm.Conv(4, 8, (3, 3), jax.random.key(0), stride=0),
            lambda: jm.Conv(4, 8, (0, 3), jax.random.key(0)),
            lambda: jm.Stacked.from_layers(lin, 0),
            lambda: jm.Stacked.from_layers(lin, 2, unroll=0),
            lambda: jm.cross_entropy(z, y, classes=0),
            lambda: jm.cross_entropy(z, y, classes=9),
            lambda: jm.cross_entropy(z, jnp.zeros((4,), jnp.float32)),
            lambda: jm.sigmoid_cross_entropy(z, jnp.zeros((4,), jnp.float32)),
            lambda: jm.fused_cross_entropy(jnp.ones((4, 4)), y, w, chunk=0),
            lambda: jm.fused_cross_entropy(jnp.ones((4, 4)), jnp.zeros((4,), jnp.float32), w),
            lambda: jm.accumulate(lambda m, b: m, 0),
            lambda: opt.clip(g_lin, -1.0),
            lambda: opt.clip(g_lin, float("nan")),
            lambda: jm.attention.Xla(window_size=(-1, 0)),
            lambda: jm.attention.Splash(window_size=(0, -1)),
            lambda: jm.attention.Xla(window_size=bad_any),
            lambda: jm.attention.Splash(window_size=bad_any),
            lambda: jm.Logger(jm.Print(), should_log=True, lag=-1),
        ]:
            with pytest.raises(ValueError):
                fn_v()

        calls = 0

        def counting_make(k: jax.Array) -> jm.Linear:
            nonlocal calls
            calls += 1
            return jm.Linear(4, 4, k)

        with pytest.raises(ValueError, match="need n >= 1"):
            jm.Stacked(counting_make, 4, jax.random.key(0), unroll=0)
        assert calls == 0

        qkv, bad_mask, bad_str, bad_list = jnp.ones((1, 4, 2, 4)), jnp.ones((1, 1, 4, 4), jnp.int32), "embed", ["embed"]
        bad_mask_a: Any = bad_mask
        bad_str_a: Any = bad_str
        bad_list_a: Any = bad_list
        for fn_a in [
            lambda: jm.apply_rope(jnp.ones((1, 4, 2, 8)), (jnp.ones((4,)), jnp.ones((4,)))),
            lambda: jm.apply_rope(jnp.ones((1, 4, 2, 8)), (jnp.ones((4, 4)), jnp.ones((4, 2)))),
            lambda: jm.Optimizer(lin, jm.SGD(jm.constant(1e-2), momentum=0.0, wd=-0.1, wrt=jm.Param)).update(g_lin),
            lambda: jm.linear(start=1.0, end=0.0, steps=-1)(0),
            lambda: jm.warmup_cosine(peak=1.0, warmup=-1, steps=10)(0),
            lambda: jm.wsd(peak=1.0, warmup=1, steps=10, decay=-1)(0),
            lambda: jm.newton_schulz(jnp.ones((4, 4)), steps=0),
            lambda: jm.newton_schulz(jnp.ones((4, 4)), steps=5, chunk=0),
            lambda: jm.Optimizer(lin, jm.AdamW(jm.constant(1e-2), b1=1.0, wrt=jm.Param)).update(g_lin),
            lambda: jm.Optimizer(lin, jm.AdamW(jm.constant(1e-2), eps=0.0, wrt=jm.Param)).update(g_lin),
            lambda: jm.Optimizer(lin, jm.Muon(jm.constant(1e-2), ns_steps=0, wrt=jm.Param)).update(g_lin),
            lambda: jm.Optimizer(lin, jm.Muon(jm.constant(1e-2), momentum=1.0, bias_correction=True, wrt=jm.Param)).update(g_lin),
            lambda: jm.attention.Xla()(qkv, qkv, qkv, mask=bad_mask_a, is_causal=False, scale=0.5),
            lambda: jm.spec(bad_str_a),
            lambda: jm.spec(("embed",), exclude=bad_str_a),
            lambda: jm.spec(("embed",), reduced=bad_str_a),
            lambda: jm.rules(bad_list_a),
        ]:
            with pytest.raises(AssertionError):
                fn_a()

        with tempfile.TemporaryDirectory() as d:
            bad_cks: list[dict[str, Any]] = [{"every": 0}, {"every": 1, "max_to_keep": -1}, {"every": 1, "keep_every": 0}, {"every": 1, "step_digits": -1}]
            for kw in bad_cks:
                with pytest.raises(ValueError, match="invalid checkpoint schedule"):
                    jm.Checkpoints(pathlib.Path(d), **kw)
            with jm.Checkpoints(pathlib.Path(d), every=1) as ck:
                with pytest.raises(ValueError, match="step must be >= 0"):
                    ck.save(-1, {"w": jnp.ones(2)}, force=True)


@cpu4
def test_audit_and_fuzz_regressions() -> None:
    """Verify subclass repr, Logger exception exit, BatchNorm multi-axis norm, bf16 soft softmax, sigmoid rank guard, linear(steps=0), accumulate size-1/2D, and Embed.attend collectives."""
    # 1. Multi-level Module subclasses include their own fields in repr while Variable keeps its custom repr.
    assert "b1=" in repr(jm.AdamW(jm.constant(1e-3), wrt=jm.Param)) and "ns_steps=" in repr(jm.Muon(jm.constant(1e-2), wrt=jm.Param))
    assert "nesterov=" in repr(jm.SGD(jm.constant(1e-2), wrt=jm.Param))

    # 2. linear(..., steps=0)(0) returns end on both JAX and NumPy.
    assert float(jm.linear(start=1.0, end=0.0, steps=0)(0)) == 0.0 and float(jm.linear(start=1.0, end=0.0, steps=0).np(0)) == 0.0

    # 3. Logger.__exit__ does not mask exceptions or skip sink.close() when lag > 0.
    class FailOnNan(jm.Sink):
        def __init__(self) -> None:
            self.closed = False

        def log(self, step: int, values: jm.Values) -> None:
            if not np.isfinite(values["loss"]):
                raise ValueError(f"nan@{step}")

        def close(self, preempted: bool) -> None:
            self.closed = True

    sink = FailOnNan()
    with pytest.raises(ValueError, match="nan@1"), jm.Logger(sink, should_log=True, lag=3) as log:
        for i in range(5):
            log(i, {"loss": jnp.nan if i >= 1 else jnp.float32(1.0)})
    assert sink.closed

    # 4. softmax_loss accumulates bf16 soft targets in float32; sigmoid_cross_entropy rejects ambiguous 1D masks.
    rng = np.random.default_rng(7)
    with jax.set_mesh(mesh((1, 4))), jm.rules(jm.FSDP):
        z = jnp.asarray(rng.standard_normal((4, 16)), jnp.float32, out_sharding=jax.P())
        t_bf = jnp.asarray(rng.uniform(0.0, 1.0, (4, 16)), jnp.bfloat16, out_sharding=jax.P())
        loss_bf, grad_bf = jm.losses.softmax_loss(z, t_bf)
        loss_f32, grad_f32 = jm.losses.softmax_loss(z, t_bf.astype(jnp.float32))
        np.testing.assert_allclose(np.asarray(loss_bf), np.asarray(loss_f32), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.asarray(grad_bf), np.asarray(grad_f32), rtol=1e-6, atol=1e-6)
        sq_z = jnp.ones((2, 2), jnp.float32, out_sharding=jax.P())
        bad_sig_mask: Any = jnp.array([True, False], out_sharding=jax.P())
        with pytest.raises(AssertionError, match="sigmoid mask"):
            jm.sigmoid_cross_entropy(sq_z, sq_z, mask=bad_sig_mask)

        # 5. accumulate handles per-microbatch dim 0 == 1 under FSDP and preserves trailing sharding axes.
        b1 = jax.reshard(jnp.ones((1, 8), jnp.float32), jax.P())
        assert float(jax.jit(jm.accumulate(lambda m, mb: jnp.mean(mb), steps=1, weight=lambda mb: jnp.float32(1.0)))(None, b1)) == 1.0

        # 6. Embed.attend under FSDP uses 1 all-gather (no duplicate backward full-vocab gather).
        emb = jm.Embed(64, 16, jax.random.key(0), dtype=jnp.bfloat16)
        x_emb = jm.global_array(rng.standard_normal((8, 4, 16)).astype(np.float32)).astype(jnp.bfloat16)
        hlo = str(jax.jit(jax.value_and_grad(lambda e, a: jnp.mean(e.attend(a)), argnums=(0, 1))).lower(emb, x_emb).compile().as_text())
        assert hlo.count("all-gather(") == 1

    # 7. BatchNorm updates running stats cleanly when norm spans >= 2 axes including _NORM_EXCLUDE.
    with jax.set_mesh(mesh((2, 2), ("fsdp", "tp"))), jm.rules(jm.FSDP | {"norm": ("fsdp", "tp")}):
        bn = jm.BatchNorm(8)
        x_bn = jax.reshard(jnp.ones((4, 6, 8), jnp.float32), jax.P("fsdp", None, None))
        y_bn, bn2 = jax.jit(bn)(x_bn)
        assert jnp.isfinite(y_bn).all() and jax.typeof(bn2.mean.value).sharding.spec == jax.P(("fsdp", "tp"))
