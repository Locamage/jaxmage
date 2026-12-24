"""End-to-end training runs, each compared against a reference run.

Two float32 runs of the same math differ by at most ATOL in each loss: they round in another order, over 32 steps.
"""

import asyncio
from collections.abc import Callable, Sequence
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
        want = [json.loads(line) for line in two_processes(straight, "straight")]
        first = [json.loads(line) for line in two_processes(d, "first")]
        rest = [json.loads(line) for line in two_processes(d, "resume")]
        stopped = [json.loads(line) for line in two_processes(preempted, "preempt")]
        after = [json.loads(line) for line in two_processes(preempted, "resume")]
        recount = json.loads(two_processes(d, "recount", count=1)[0])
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


@cpu4
@pytest.mark.parametrize("name", ["sgd", "sgd_nesterov", "adamw", "muon_float32", "muon_bfloat16", "muon_consistent_rms"])
def test_optimizer_matches_optax(name: str) -> None:
    """Each rule, trained sharded over (2, 2), matches optax on one device.

    The losses and every weight agree to float32 rounding, and with Muon's bfloat16 Newton-Schulz (against optax's
    float32) to bfloat16 rounding, a couple of its ulps (2**-8) of each weight's scale.
    """
    rules, tx = optax_rules(name)
    with jax.set_mesh(mesh((1, 1))), jm.rules(jm.REPLICATED):
        want, reference = train_optax(tx, tokens())
        reference = jax.device_get(reference)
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
    seen = np.cumsum(np.random.default_rng(0).integers(1, 2**13 // STEPS, STEPS))
    assert seen[STEPS // 2] < 2**12 < seen[-1] and np.any(seen != seen[0] * np.arange(1, STEPS + 1))
    with jax.set_mesh(mesh()):
        batches = tokens()
        want, reference = train(jax.jit(scheduled, static_argnums=(0, 1))(rule, listed(values=tuple(float(lr.np(p)) for p in seen))), batches)
        opt, got = jax.jit(scheduled, static_argnums=(0, 1))(rule, lr), []
        compiled = positioned_step.lower(opt, batches[0], dtype(seen[0])).compile()
        for batch, p in zip(batches, seen, strict=True):
            opt, loss = compiled(opt, batch, dtype(p))
            got.append(loss)
        got, leaves, reference_leaves = np.asarray(got), jax.device_get(jax.tree.leaves(opt)), jax.device_get(jax.tree.leaves(reference))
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
    curves, temp, scans, loops, unrolled_temp = {}, {}, {}, {}, {}
    with jax.set_mesh(mesh()):
        for remat in ("manual", None, names, ()):
            state = functools.partial(init, stack=None if remat == "manual" else functools.partial(jm.Stacked, remat=remat))
            temp[remat], (curves[remat], opt) = temp_bytes(state), train(jax.jit(state)(), tokens())
            assert remat == "manual" or isinstance(opt.model.blocks, jm.Stacked)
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

        def at(w: np.ndarray, t: np.ndarray, classes: int | None) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
            return jax.tree.map(np.asarray, run(*place(w, t), classes))

        def selects(w: np.ndarray, classes: int | None) -> tuple[int, int]:
            lowered = run.lower(*place(w, t), classes)
            return lowered.as_text().count("stablehlo.select"), str(lowered.compile().as_text()).count(" select(")

        (want, (want_dx, want_dw)), (got, (dx, dw)), other, nan = at(w, t, None), at(zeros, t, 12), at(large, t, 12), at(zeros, past, 12)
        plain, padded = selects(w, None), selects(zeros, 12)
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
        assert str(hb_step.lower(hb_opt, hb_zero_g).compile().as_text()).count("all-reduce(") == 2
        hb_out = hb_step(hb_opt, hb_zero_g)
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
        opt, ema_f, ema_s = step(opt, ema_f, ema_s, x, jnp.float32(5.0))  # sched(5) = 0.75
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
            step.lower(opt, ema_f, ema_s, x, jnp.float32(6.0)).compile()(*restored, x, jnp.float32(6.0))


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
    r = np.random.default_rng(0)
    q_np = r.standard_normal((BATCH, SEQ, DIM)).astype(np.float32)
    k_np = r.standard_normal((BATCH, SEQ // 2, DIM)).astype(np.float32)
    v_np = r.standard_normal((BATCH, SEQ // 2, DIM)).astype(np.float32)
    w_out = r.standard_normal((BATCH, SEQ, DIM)).astype(np.float32)

    for kv_heads in (HEADS, 2):
        for bias in (False, True):
            for mode in ("self", "cross_shared", "cross"):
                qk_norm = mode == "self"
                with jax.set_mesh(mesh((1, 1))), jm.rules(jm.REPLICATED):
                    attn_ref = jax.jit(functools.partial(jm.Attention, DIM, jax.random.key(1), heads=HEADS, kv_heads=kv_heads, head_dim=DIM // HEADS, qk_norm=qk_norm, bias=bias))()
                    q_ref = jnp.asarray(q_np)
                    k_ref = None if mode == "self" else jnp.asarray(k_np)
                    v_ref = jnp.asarray(v_np) if mode == "cross" else None
                    wt_ref = jnp.asarray(w_out)
                    rope_ref = jm.rope_tables(SEQ, DIM // HEADS) if mode == "self" else None

                    def ref_attn(a: jm.Attention, q_in: jax.Array, k_in: jax.Array | None, v_in: jax.Array | None) -> tuple[jax.Array, jax.Array]:
                        y = reference_attention(a, q_in, k_in, v_in, is_causal=mode == "self", rope=rope_ref)
                        return jnp.mean(y * wt_ref), y

                    (_, want_y), want_grads = jax.jit(jax.value_and_grad(ref_attn, argnums=(0, 1, 2, 3), has_aux=True, allow_int=True))(attn_ref, q_ref, k_ref, v_ref)
                    want_y, want_grads = jax.device_get(want_y), jax.device_get(want_grads)

                for impl in (jm.attention.Xla(), HeadMajorXla()):
                    with jax.set_mesh(mesh(shape, axes)), jm.rules(rules):
                        attn = jax.jit(functools.partial(jm.Attention, DIM, jax.random.key(1), heads=HEADS, kv_heads=kv_heads, head_dim=DIM // HEADS, qk_norm=qk_norm, bias=bias, impl=impl))()
                        q_sh = jm.global_array(q_np)
                        k_sh = None if mode == "self" else jm.global_array(k_np)
                        v_sh = jm.global_array(v_np) if mode == "cross" else None
                        wt_sh = jm.global_array(w_out)
                        rope = jm.rope_tables(SEQ, DIM // HEADS) if mode == "self" else None

                        def run_attn(a: jm.Attention, q_in: jax.Array, k_in: jax.Array | None, v_in: jax.Array | None) -> tuple[jax.Array, jax.Array]:
                            y = a(q_in, is_causal=True, rope=rope) if k_in is None else a(q_in, k_in, v_in, is_causal=False)
                            return jnp.mean(y * wt_sh), y

                        (_, got_y), got_grads = jax.jit(jax.value_and_grad(run_attn, argnums=(0, 1, 2, 3), has_aux=True, allow_int=True))(attn, q_sh, k_sh, v_sh)
                        got_y, got_grads = jax.device_get(got_y), jax.device_get(got_grads)

                    np.testing.assert_allclose(got_y, want_y, rtol=0, atol=1e-5)
                    for a, b in zip(jax.tree.leaves(got_grads), jax.tree.leaves(want_grads), strict=True):
                        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=0, atol=1e-5)

    for gated in (False, True):
        for bias in (False, True):
            with jax.set_mesh(mesh((1, 1))), jm.rules(jm.REPLICATED):
                mlp_ref = jax.jit(functools.partial(jm.MLP, DIM, 4 * DIM, jax.random.key(2), act=jax.nn.silu, gated=gated, bias=bias))()
                x_ref, wt_ref = jnp.asarray(q_np), jnp.asarray(w_out)

                def ref_mlp(m: jm.MLP, x_in: jax.Array) -> tuple[jax.Array, jax.Array]:
                    y = m(x_in)
                    return jnp.mean(y * wt_ref), y

                (_, want_y), want_grads = jax.jit(jax.value_and_grad(ref_mlp, argnums=(0, 1), has_aux=True))(mlp_ref, x_ref)
                want_y, want_grads = jax.device_get(want_y), jax.device_get(want_grads)

            with jax.set_mesh(mesh(shape, axes)), jm.rules(rules):
                mlp = jax.jit(functools.partial(jm.MLP, DIM, 4 * DIM, jax.random.key(2), act=jax.nn.silu, gated=gated, bias=bias))()
                x_sh, wt_sh = jm.global_array(q_np), jm.global_array(w_out)

                def run_mlp(m: jm.MLP, x_in: jax.Array) -> tuple[jax.Array, jax.Array]:
                    y = m(x_in)
                    return jnp.mean(y * wt_sh), y

                (_, got_y), got_grads = jax.jit(jax.value_and_grad(run_mlp, argnums=(0, 1), has_aux=True))(mlp, x_sh)
                got_y, got_grads = jax.device_get(got_y), jax.device_get(got_grads)

            np.testing.assert_allclose(got_y, want_y, rtol=0, atol=1e-5)
            for a, b in zip(jax.tree.leaves(got_grads), jax.tree.leaves(want_grads), strict=True):
                np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=0, atol=1e-5)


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
    r = np.random.default_rng(3)
    x_np = r.standard_normal((BATCH, SEQ, DIM)).astype(np.float32)
    w_out = r.standard_normal((BATCH, SEQ, DIM)).astype(np.float32)
    policies: tuple[tuple[str, ...] | None, ...] = (None, (), ("qkv",), ("mlp_gate",), ("mlp_up",), ("weights",), ("qkv", "mlp_gate", "mlp_up", "weights"))

    for impl in (jm.attention.Xla(), HeadMajorXla()):
        make = functools.partial(Block, DIM, 4 * DIM, attn=functools.partial(jm.Attention, bias=True, impl=impl), heads=HEADS, kv_heads=2, bias=True)
        with jax.set_mesh(mesh(shape, axes)), jm.rules(rules):
            base = jax.jit(functools.partial(jm.Stacked, make, DEPTH, jax.random.key(4), remat=None))()
            base_local = jax.device_get(base)

        with jax.set_mesh(mesh((1, 1))), jm.rules(jm.REPLICATED):
            x_ref, wt_ref, rope_ref = jnp.asarray(x_np), jnp.asarray(w_out), jm.rope_tables(SEQ, DIM // HEADS)

            def ref_stack(layers: Block, x_in: jax.Array) -> tuple[jax.Array, jax.Array]:
                def step(h: jax.Array, blk: Block) -> tuple[jax.Array, None]:
                    h = h + reference_attention(blk.attn, blk.norm1(h), is_causal=True, rope=rope_ref)
                    return h + blk.mlp(blk.norm2(h)), None

                y = jax.lax.scan(step, x_in, layers)[0]
                return jnp.mean(y * wt_ref), y

            (_, want_y), want_grads = jax.jit(jax.value_and_grad(ref_stack, argnums=(0, 1), has_aux=True))(base_local.layers, x_ref)
            want_y, want_grads = jax.device_get(want_y), jax.device_get(want_grads)

        with jax.set_mesh(mesh(shape, axes)), jm.rules(rules):
            x_sh, wt_sh, rope_sh = jm.global_array(x_np), jm.global_array(w_out), jm.rope_tables(SEQ, DIM // HEADS)
            for remat in policies:
                stack = base.replace(remat=remat)

                def run_stack(s: jm.Stacked[Block], x_in: jax.Array) -> tuple[jax.Array, jax.Array]:
                    y = s(x_in, rope_sh, is_causal=True)
                    return jnp.mean(y * wt_sh), y

                (_, got_y), (got_sgrad, got_xgrad) = jax.jit(jax.value_and_grad(run_stack, argnums=(0, 1), has_aux=True))(stack, x_sh)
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
            assert "all-gather" not in str(orthogonalize.lower(x, 5, chunk=chunk).compile().as_text())
            got = jax.device_get(orthogonalize(x, 5, chunk=chunk))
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
@pytest.mark.parametrize("impl", ["xla", "splash", "splash_blocks"])
def test_tpu_v6e_train_step_compiles_sharded(impl: str) -> None:
    """The train step of packed rows compiles for a v6e:2x2, where FSDP holds at most half of data parallelism's bytes.

    FSDP's arguments are near a quarter of the state. The model has dim 512 and head_dim 128, because TPU pads the
    shards of a narrower weight to tiles of 128 lanes.
    """
    from jax.experimental import topologies
    from jax.experimental.pallas.ops.tpu import splash_attention as splash

    blocks = splash.BlockSizes(128, 128, 128, block_q_dkv=128, block_kv_dkv=128, block_kv_dkv_compute=128, block_q_dq=128, block_kv_dq=128)
    kernel = {"xla": jm.attention.Xla(), "splash": jm.attention.Splash(), "splash_blocks": jm.attention.Splash(blocks=blocks)}[impl]
    devices = topologies.get_topology_desc(topology_name="v6e:2x2", platform="tpu").devices
    args = []
    for shape in ((1, 4), (4, 1)):
        with jax.set_mesh(jax.make_mesh(shape, ("data", "fsdp"), devices=devices)):
            state = jax.eval_shape(functools.partial(init, attn=functools.partial(jm.Attention, impl=kernel), dim=512, dtype=jnp.bfloat16))
            batch = jax.ShapeDtypeStruct((BATCH, 257), jnp.int32, sharding=jax.P(("data", "fsdp")))
            memory = train_step.lower(state, batch, packed).compile().memory_analysis()
        assert memory is not None
        args.append(memory.argument_size_in_bytes)
    assert args[0] < 0.5 * args[1], args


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
            fn = jax.jit(jax.grad(lambda a, x: jnp.mean(a(x, is_causal=True) ** 2), argnums=(0, 1)))
            g4 = fn(attn4, x4)
            hlo = str(fn.lower(attn4, x4).compile().as_text())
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
        mfn = jax.jit(jax.grad(lambda m, x: jnp.mean(m(x) ** 2), argnums=(0, 1)))
        mg4 = mfn(mlp4, x4)
        mhlo = str(mfn.lower(mlp4, x4).compile().as_text())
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

        bfn = jax.jit(jax.grad(bn_loss, argnums=(0, 1)))
        _, g_bn_x = bfn(bn, bx)
        bhlo = str(bfn.lower(bn, bx).compile().as_text())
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
        efn = jax.jit(jax.value_and_grad(lambda e: jnp.sum(e(ids_s).astype(jnp.float32) * x_np)))
        ev, eg = efn(emb)
        ehlo = efn.lower(emb).as_text("hlo")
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
            fl_fn = jax.jit(lambda h, lab, w: jm.fused_loss(h, lab, w, fn, chunk=32))
            loss_got, corr_got = fl_fn(h_s, l_s, w_s)
            ref_loss = ref_fn(h_s, l_s, w_s, chunk=32)
            logits = jnp.dot(h_s, w_s.T, out_sharding=jax.P(("data", "fsdp"), None, None))
            np.testing.assert_allclose(float(loss_got), float(ref_loss), rtol=1e-6, atol=1e-5)
            np.testing.assert_array_equal(np.asarray(jax.device_get(corr_got)), np.asarray(jax.device_get(jnp.argmax(logits, axis=-1) == l_s)))
            fl_hlo = str(jax.jit(jax.grad(lambda h, w: jm.fused_loss(h, l_s, w, fn, chunk=32)[0], argnums=(0, 1))).lower(h_s, w_s).compile().as_text())
            assert sum("all-reduce(" in line for line in fl_hlo.splitlines()) == 1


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


@cpu4
def test_universal_mesh_fallback_and_bias_norm_sharding() -> None:
    """TP/TP_VOCAB fall back cleanly on 1D/2D meshes, and biases/norms shard via logical rules standalone and in Stacked."""
    with jax.set_mesh(mesh((1, 1))), jm.rules(jm.REPLICATED):
        ref_curve = train(jax.jit(functools.partial(init, stack=jm.Stacked))(), tokens(4))[0]
    for mshape, maxes in [((4,), ("fsdp",)), ((2, 2), ("data", "fsdp"))]:
        for rules in (jm.TP, jm.TP_VOCAB):
            with jax.set_mesh(mesh(mshape, maxes)), jm.rules(rules):
                curve, st = train(jax.jit(functools.partial(init, stack=jm.Stacked))(), tokens(4))
                np.testing.assert_allclose(curve, ref_curve, rtol=0, atol=ATOL)
                assert jax.typeof(st.model.embed.w.value).sharding.spec == jax.P("fsdp", None)
                assert jax.typeof(st.model.blocks.layers.mlp.up.w.value).sharding.spec == jax.P(None, None, "fsdp")
                assert jax.typeof(st.model.blocks.layers.mlp.down.w.value).sharding.spec == jax.P(None, "fsdp", None)

    rng = np.random.default_rng(13)
    x_np = rng.standard_normal((BATCH, SEQ, DIM)).astype(np.float32)
    img_np = rng.standard_normal((BATCH, 4, 4, 8)).astype(np.float32)
    make_blk = functools.partial(Block, DIM, 2 * DIM, attn=functools.partial(jm.Attention, bias=True), heads=HEADS, kv_heads=2, bias=True)

    def run_bias(mshape: tuple[int, ...], maxes: tuple[str, ...], rules: jm.Rules) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with jax.set_mesh(mesh(mshape, maxes)), jm.rules(rules):
            lin = jax.jit(functools.partial(jm.Linear, DIM, 2 * DIM, jax.random.key(0), axes=("embed", "mlp"), bias=True))()
            conv = jax.jit(functools.partial(jm.Conv, 8, 16, (3, 3), jax.random.key(1), bias=True))()
            st = jax.jit(functools.partial(jm.Stacked, make_blk, 2, jax.random.key(2)))()
            assert lin.b is not None and conv.b is not None and st.layers.mlp.up.b is not None and st.layers.attn.q.b is not None
            if rules is jm.TP:
                assert jax.typeof(lin.b.value).sharding.spec == jax.P("tp")
                assert jax.typeof(st.layers.mlp.up.b.value).sharding.spec == jax.P(None, "tp")
                assert jax.typeof(st.layers.attn.q.b.value).sharding.spec == jax.P(None, "tp")
                assert jax.typeof(st.layers.attn.out.b.value).sharding.spec == jax.P(None, "fsdp")
            elif rules is jm.FSDP:
                assert jax.typeof(lin.b.value).sharding.spec == jax.P("fsdp")
                assert jax.typeof(st.layers.mlp.up.b.value).sharding.spec == jax.P(None, "fsdp")
                moved = jax.reshard(st, jm.specs(st, jm.TP))
                assert jax.typeof(moved.layers.mlp.up.b.value).sharding.spec == jax.P(None, "tp")
                assert jax.typeof(moved.layers.attn.q.b.value).sharding.spec == jax.P(None, "tp")
            elif rules is CONV:
                assert jax.typeof(conv.b.value).sharding.spec == jax.P("fsdp")
            x, img = jm.global_array(x_np), jm.global_array(img_np)
            y_l = jax.device_get(jax.jit(lambda m, a: jax.value_and_grad(lambda n: jnp.mean(n(a) ** 2))(m))(lin, x)[0])
            y_c = jax.device_get(jax.jit(lambda m, a: jax.value_and_grad(lambda n: jnp.mean(n(a) ** 2))(m))(conv, img)[0])
            y_s = jax.device_get(jax.jit(lambda m, a: jax.value_and_grad(lambda n: jnp.mean(n(a, is_causal=True) ** 2))(m))(st, x)[0])
            return np.asarray(y_l), np.asarray(y_c), np.asarray(y_s)

    ref_b = run_bias((1, 1, 1), ("data", "fsdp", "tp"), jm.REPLICATED)
    for rules in (jm.FSDP, jm.TP, CONV):
        for got, want in zip(run_bias((1, 2, 2), ("data", "fsdp", "tp"), rules), ref_b, strict=True):
            np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)

    norm_rules = jm.FSDP | {"norm": "fsdp"}
    with jax.set_mesh(mesh((1, 1))), jm.rules(jm.REPLICATED):
        x1 = jnp.asarray(x_np)
        ln_ref = jax.device_get(jax.jit(lambda a: jax.value_and_grad(lambda m: jnp.mean(m(a) ** 2))(jm.LayerNorm(DIM)))(x1))
        rn_ref = jax.device_get(jax.jit(lambda a: jax.value_and_grad(lambda m: jnp.mean(m(a) ** 2))(jm.RMSNorm(DIM)))(x1))
        st_ref = jax.device_get(jax.jit(lambda a: jax.value_and_grad(lambda m: jnp.mean(m(a, is_causal=True) ** 2))(jm.Stacked(make_blk, 2, jax.random.key(3))))(x1))
    with jax.set_mesh(mesh((1, 4), ("data", "fsdp"))), jm.rules(norm_rules):
        x4 = jm.global_array(x_np)
        ln, rn = jax.jit(functools.partial(jm.LayerNorm, DIM))(), jax.jit(functools.partial(jm.RMSNorm, DIM))()
        st_n = jax.jit(functools.partial(jm.Stacked, make_blk, 2, jax.random.key(3)))()
        assert ln.scale is not None and ln.bias is not None and rn.scale is not None
        assert jax.typeof(ln.scale.value).sharding.spec == jax.P("fsdp")
        assert jax.typeof(ln.bias.value).sharding.spec == jax.P("fsdp")
        assert jax.typeof(rn.scale.value).sharding.spec == jax.P("fsdp")
        assert jax.typeof(st_n.layers.norm1.scale.value).sharding.spec == jax.P(None, "fsdp")
        for got, want in [
            (jax.device_get(jax.jit(lambda m, a: jax.value_and_grad(lambda n: jnp.mean(n(a) ** 2))(m))(ln, x4)), ln_ref),
            (jax.device_get(jax.jit(lambda m, a: jax.value_and_grad(lambda n: jnp.mean(n(a) ** 2))(m))(rn, x4)), rn_ref),
            (jax.device_get(jax.jit(lambda m, a: jax.value_and_grad(lambda n: jnp.mean(n(a, is_causal=True) ** 2))(m))(st_n, x4)), st_ref),
        ]:
            for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
                np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-5)


@cpu4
def test_sharded_norms_mixed_muon_batches_and_step_zero_checkpoints() -> None:
    """Verify sharded LayerNorm/RMSNorm/BatchNorm, bf16 gathers, mixed Muon batch shardings, TP_VOCAB losses, and step-0 async checkpoints."""
    rng = np.random.default_rng(19)

    # 1. LayerNorm/RMSNorm under {"norm": "tp"} + qk_norm and SP, plus BatchNorm under {"norm": "fsdp"} (train + eval).
    x_np = rng.standard_normal((BATCH, SEQ, DIM)).astype(np.float32)
    img_np = rng.standard_normal((BATCH, 4, 4, DIM)).astype(np.float32)
    with jax.set_mesh(mesh((1, 1))), jm.rules(jm.REPLICATED):
        x1, img1 = jnp.asarray(x_np), jnp.asarray(img_np)
        attn_ref = jax.device_get(
            jax.jit(
                lambda a: jax.value_and_grad(lambda m: jnp.mean(m[0](m[1](a), is_causal=True) ** 2))(
                    (jm.Attention(DIM, jax.random.key(0), heads=HEADS, kv_heads=2, head_dim=DIM // HEADS, qk_norm=True), jm.LayerNorm(DIM))
                )
            )(x1)
        )
        sp_ref = jax.device_get(jax.jit(lambda a: jax.value_and_grad(lambda m: jnp.mean(m[1](m[0](a)) ** 2))((jm.RMSNorm(DIM), jm.LayerNorm(DIM))))(x1))
        bn_ref_tr = jax.device_get(jax.jit(lambda a: jax.value_and_grad(lambda m: jnp.mean(m(a)[0] ** 2))(jm.BatchNorm(DIM)))(img1))
        bn_ref_ev = jax.device_get(jax.jit(lambda a: jm.BatchNorm(DIM)(a)[1].train(False)(a)[0])(img1))

    with jax.set_mesh(mesh((2, 2), ("fsdp", "tp"))), jm.rules(jm.TP | {"norm": "tp"}):
        x4 = jm.global_array(x_np)
        attn_m = jax.jit(functools.partial(jm.Attention, DIM, jax.random.key(0), heads=HEADS, kv_heads=2, head_dim=DIM // HEADS, qk_norm=True))()
        ln_m = jax.jit(functools.partial(jm.LayerNorm, DIM))()
        assert jax.typeof(jax.jit(lambda m, a: m(a))(ln_m, x4)).sharding.spec == jax.P("fsdp", None, None)
        got_attn = jax.device_get(jax.jit(lambda m, a: jax.value_and_grad(lambda p: jnp.mean(p[0](p[1](a), is_causal=True) ** 2))(m))((attn_m, ln_m), x4))
        for a, b in zip(jax.tree.leaves(got_attn), jax.tree.leaves(attn_ref), strict=True):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-5)

    with jax.set_mesh(mesh((2, 2), ("fsdp", "tp"))), jm.rules(jm.TP | {"activation_length": "tp", "norm": "tp"}):
        x_sp = jax.reshard(jm.global_array(x_np), jax.P("fsdp", "tp", None))
        rn_sp, ln_sp = jax.jit(functools.partial(jm.RMSNorm, DIM))(), jax.jit(functools.partial(jm.LayerNorm, DIM))()
        assert jax.typeof(jax.jit(lambda m, a: m[1](m[0](a)))((rn_sp, ln_sp), x_sp)).sharding.spec == jax.P("fsdp", "tp", None)
        got_sp = jax.device_get(jax.jit(lambda m, a: jax.value_and_grad(lambda p: jnp.mean(p[1](p[0](a)) ** 2))(m))((rn_sp, ln_sp), x_sp))
        for a, b in zip(jax.tree.leaves(got_sp), jax.tree.leaves(sp_ref), strict=True):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-5)

    with jax.set_mesh(mesh((1, 4), ("data", "fsdp"))), jm.rules(jm.FSDP | {"norm": "fsdp"}):
        img4 = jm.global_array(img_np)
        bn_m = jax.jit(functools.partial(jm.BatchNorm, DIM))()
        assert jax.typeof(bn_m.mean.value).sharding.spec == jax.P("fsdp")
        got_bn = jax.device_get(jax.jit(lambda m, a: jax.value_and_grad(lambda n: jnp.mean(n(a)[0] ** 2))(m))(bn_m, img4))
        for a, b in zip(jax.tree.leaves(got_bn), jax.tree.leaves(bn_ref_tr), strict=True):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-5)
        y_tr, bn_u = jax.jit(lambda m, a: m(a))(bn_m, img4)
        assert jax.typeof(y_tr).sharding.spec == jax.P(("data", "fsdp"), None, None, None) and jax.typeof(bn_u.mean.value).sharding.spec == jax.P("fsdp")
        y_ev = jax.device_get(jax.jit(lambda m, a: m(a)[0])(bn_u.train(False), img4))
        np.testing.assert_allclose(np.asarray(y_ev), np.asarray(bn_ref_ev), rtol=1e-5, atol=1e-5)

    # 2. Half-bandwidth bf16 bias/norm gathers in lowered HLO, depthwise Conv under CONV_IN, and input validation.
    with jax.set_mesh(mesh((2, 2), ("fsdp", "tp"))), jm.rules(jm.FSDP | {"norm": "fsdp", "conv_out": "fsdp"}):
        xb = jm.global_array(x_np.astype(jnp.bfloat16))
        lin_b = jax.jit(functools.partial(jm.Linear, DIM, DIM, jax.random.key(1), bias=True, axes=("mlp", "embed"), dtype=jnp.bfloat16, param_dtype=jnp.float32))()
        rn_b = jax.jit(functools.partial(jm.RMSNorm, DIM, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16))()
        for fn_ir in (jax.jit(lambda m, a: m(a)).lower(lin_b, xb).as_text("hlo"), jax.jit(lambda m, a: m(a)).lower(rn_b, xb).as_text("hlo")):
            assert f"bf16[{DIM}]" in fn_ir and 'custom_call_target="Sharding"' in fn_ir
    with jax.set_mesh(mesh((2, 2), ("fsdp", "tp"))), jm.rules(jm.DP | {"conv_in": "fsdp", "conv_out": "tp", "activation_conv_out": "tp"}):
        for kshape, xshape in [((3,), (BATCH, 8, 8)), ((3, 3, 3), (BATCH, 4, 4, 4, 8))]:
            c_dw = jax.jit(functools.partial(jm.Conv, 8, 8, kshape, jax.random.key(2), groups=8, bias=True, dtype=jnp.bfloat16, param_dtype=jnp.float32))()
            xc = jm.global_array(np.ones(xshape, dtype=np.float32)).astype(jnp.bfloat16)
            assert np.isfinite(float(jax.device_get(jax.jit(lambda m, a: jnp.sum(m(a).astype(jnp.float32)))(c_dw, xc))))
    for bad_rate in (-0.1, 1.5, float("nan")):
        with pytest.raises(ValueError, match="rate"):
            jm.Dropout(bad_rate)
    with pytest.raises(ValueError, match="kv_heads"):
        jm.Attention(DIM, jax.random.key(0), heads=HEADS, kv_heads=0, head_dim=DIM // HEADS)

    # 3. Mixed leading batch-sharding `b` in Muon / `_orthogonalize` and `accumulate` `steps < 1` guard.
    class MixedBatch(jm.Module):
        a: jm.Param
        b: jm.Param
        c: jm.Param
        d: jm.Param
        e: jm.Param
        f: jm.Param
        g: jm.Param

    raw_vals = [rng.standard_normal(s).astype(np.float32) for s in [(2, 16, 16), (2, 16, 16), (2, 16, 16), (2, 16, 32), (2, 16, 16), (2, 16, 16), (2, 16, 16)]]
    raw_grads = [rng.standard_normal(s).astype(np.float32) for s in [(2, 16, 16), (2, 16, 16), (2, 16, 16), (2, 16, 32), (2, 16, 16), (2, 16, 16), (2, 16, 16)]]
    m_specs = (
        jax.P(None, "tp", None),
        jax.P("fsdp", "tp", None),
        jax.P("fsdp", None, "tp"),
        jax.P("tp", "fsdp", None),
        jax.P("fsdp", None, None),
        jax.P("tp", None, None),
        jax.P(None, None, None),
    )
    with jax.set_mesh(mesh((1, 1))), jm.rules(jm.REPLICATED):
        ref_mb = MixedBatch(*(jm.Param(jnp.asarray(v), axes=("layers", None, None)) for v in raw_vals))
        ref_mg = MixedBatch(*(jm.Param(jnp.asarray(v), axes=("layers", None, None)) for v in raw_grads))
        ref_opt = jax.jit(lambda m, g: jm.Optimizer(m, jm.Muon(jm.constant(1e-2), wrt=jm.Param)).update(g))(ref_mb, ref_mg)
        ref_leaves = [np.asarray(jax.device_get(x)) for x in jax.tree.leaves(ref_opt.model)]
    with jax.set_mesh(mesh((2, 2), ("fsdp", "tp"))):
        sh_mb = MixedBatch(*(jm.Param(jax.reshard(jnp.asarray(v), p), axes=("layers", None, None)) for v, p in zip(raw_vals, m_specs, strict=True)))
        sh_mg = MixedBatch(*(jm.Param(jax.reshard(jnp.asarray(v), p), axes=("layers", None, None)) for v, p in zip(raw_grads, m_specs, strict=True)))
        opt_mb = jax.jit(lambda m: jm.Optimizer(m, jm.Muon(jm.constant(1e-2), wrt=jm.Param)))(sh_mb)
        step_mb = jax.jit(lambda o, g: o.update(g))
        hlo_mb = str(step_mb.lower(opt_mb, sh_mg).compile().as_text())
        assert "all-gather(" not in hlo_mb
        opt_mb2 = step_mb(opt_mb, sh_mg)
        for leaf, want, sp_want in zip(jax.tree.leaves(opt_mb2.model), ref_leaves, m_specs, strict=True):
            assert jax.typeof(leaf).sharding.spec == sp_want
            np.testing.assert_allclose(np.asarray(jax.device_get(leaf)), want, rtol=0, atol=1e-5)
    for bad_steps in (0, -1):
        with pytest.raises(ValueError, match="steps must be at least 1"):
            jm.accumulate(lambda m, x: (jnp.asarray(0.0), m), bad_steps)

    # 4. Losses: TP_VOCAB sigmoid_cross_entropy(mask=True, classes=12), invalid classes/chunk, and conflicting mask/label shardings.
    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(jm.TP_VOCAB):
        z_tp = jax.reshard(jnp.asarray(rng.standard_normal((BATCH, SEQ, 16)).astype(np.float32)), jax.P(("data", "fsdp"), None, "tp"))
        y_tp = jax.reshard(jnp.asarray((rng.random((BATCH, SEQ, 16)) > 0.5).astype(np.float32)), jax.P(("data", "fsdp"), None, "tp"))
        v_sig, g_sig = jax.jit(jax.value_and_grad(lambda z: losses.sigmoid_cross_entropy(z, y_tp, classes=12)))(z_tp)
        g_sig_np = np.asarray(jax.device_get(g_sig))
        assert np.isfinite(float(jax.device_get(v_sig))) and np.all(np.isfinite(g_sig_np)) and np.all(g_sig_np[..., 12:] == 0.0)

        x_f = jm.global_array(rng.standard_normal((BATCH, SEQ, DIM)).astype(np.float32))
        w_f = jax.reshard(jnp.asarray(rng.standard_normal((16, DIM)).astype(np.float32)), jax.P(("tp", "fsdp"), None))
        y_f = jm.global_array(rng.integers(0, 16, (BATCH, SEQ), dtype=np.int32))
        m_flip = jax.reshard(jnp.ones((BATCH, SEQ), dtype=bool), jax.P(None, ("data", "fsdp")))
        vf, gf = jax.jit(jax.value_and_grad(lambda a: losses.fused_cross_entropy(a, y_f, w_f, mask=m_flip)))(x_f)
        assert np.isfinite(float(jax.device_get(vf))) and np.all(np.isfinite(np.asarray(jax.device_get(gf))))

        for bad_c in (0, -1, 17):
            with pytest.raises(ValueError, match="classes"):
                losses.cross_entropy(z_tp, y_f, classes=bad_c)
            with pytest.raises(ValueError, match="classes"):
                losses.sigmoid_cross_entropy(z_tp, y_tp, classes=bad_c)
            with pytest.raises(ValueError, match="classes"):
                losses.fused_cross_entropy(x_f, y_f, w_f, classes=bad_c)
            with pytest.raises(ValueError, match="classes"):
                losses.fused_sigmoid_cross_entropy(x_f, y_tp, w_f, classes=bad_c)
            with pytest.raises(ValueError, match="classes"):
                losses.fused_loss(x_f, y_f, w_f, classes=bad_c)
        for bad_chunk in (0, -1):
            with pytest.raises(ValueError, match="chunk"):
                losses.fused_cross_entropy(x_f, y_f, w_f, chunk=bad_chunk)

    # 5. PerProcess.load async background contract and Checkpoints step-0 round-trip.
    with jax.set_mesh(mesh((1, 1))), jm.rules(jm.REPLICATED), tempfile.TemporaryDirectory() as d:
        with jm.Checkpoints(pathlib.Path(d), every=1) as ck:
            ck.save(0, {"w": jnp.ones(4, out_sharding=jax.P())}, data=jm.PerProcess({"step0": 42}), metadata={"tag": "init"}, force=True)
            ck.orbax.wait()
            ck.orbax.reload()
            assert ck.latest == 0
            assert ck.metadata(0) == {"tag": "init"}
            loaded0 = ck.load_data(jm.PerProcess(), step=0)
            assert loaded0 is not None and loaded0.value == {"step0": 42}

        async def check_async_pp() -> None:
            pp = jm.PerProcess()
            bg = await pp.load(epath.Path(d) / "0" / "data")
            assert pp.value is None
            await bg
            assert pp.value == {"step0": 42}

        asyncio.run(check_async_pp())


@cpu4
def test_size_one_sharding_conv_muon_and_schedule_guards() -> None:
    """Verify size-1 sharding specs, Conv+Muon without all-gather, schedule guards, loss masks, logger, and checkpoint edge cases."""
    rng = np.random.default_rng(23)

    # 1. Size-1 shape priority in `sharding.spec`, depthwise Conv under `conv_in=conv_out=fsdp`, and Embed with replicated ids under DP.
    with jax.set_mesh(mesh((2, 2), ("fsdp", "tp"))):
        assert jm.sharding.spec(("mlp", "embed"), jm.FSDP, shape=(1, 64)) == jax.P(None, "fsdp")
        assert jm.sharding.spec(("layers", "mlp", "embed"), jm.FSDP | {"layers": "fsdp"}, shape=(1, 64)) == jax.P(None, None)
        with jm.rules(jm.DP | {"conv_in": "fsdp", "conv_out": "fsdp"}):
            c_dw = jax.jit(functools.partial(jm.Conv, 8, 8, (3, 3), jax.random.key(0), groups=8, bias=True))()
            assert c_dw.b is not None and jax.typeof(c_dw.w.value).sharding.spec == jax.P(None, None, None, "fsdp") and jax.typeof(c_dw.b.value).sharding.spec == jax.P("fsdp")
    with jax.set_mesh(mesh((2, 2), ("data", "fsdp"))), jm.rules(jm.DP):
        emb = jax.jit(functools.partial(jm.Embed, 16, 8, jax.random.key(0), dtype=jnp.bfloat16, param_dtype=jnp.float32))()
        ids_rep = jnp.zeros((BATCH, 4), jnp.int32, out_sharding=jax.P(None, None))
        val_e, grad_e = jax.jit(jax.value_and_grad(lambda e: jnp.sum(e(ids_rep).astype(jnp.float32))))(emb)
        assert jax.typeof(jax.jit(lambda e, i: e(i))(emb, ids_rep)).sharding.spec == jax.P(("data", "fsdp"), None, None)
        assert np.isfinite(float(jax.device_get(val_e))) and np.all(np.isfinite(np.asarray(jax.device_get(grad_e.w.value))))

    # 2. Standalone and Stacked Conv with Muon under `conv_in=fsdp` and `conv_in=fsdp, conv_out=tp` (0 all-gather).
    for stacked in (False, True):
        make_c = functools.partial(jm.Conv, 4, 8, (3, 3), bias=False)
        for c_rules, want_a2a in [(jm.DP | {"conv_in": "fsdp"}, 2), (jm.DP | {"conv_in": "fsdp", "conv_out": "tp"}, 4)]:
            g_shape = (2, 3, 3, 4, 8) if stacked else (3, 3, 4, 8)
            g_np = rng.standard_normal(g_shape).astype(np.float32)
            with jax.set_mesh(mesh((1, 1))), jm.rules(jm.REPLICATED):
                m1 = jax.jit(lambda: jm.Stacked(make_c, 2, jax.random.key(1)) if stacked else make_c(jax.random.key(1)))()
                g1 = jax.tree.map(lambda _: jnp.asarray(g_np), m1)
                ref_u = np.asarray(jax.device_get(jax.tree.leaves(jax.jit(lambda m, g: jm.Optimizer(m, jm.Muon(jm.constant(1e-2), wrt=jm.Param)).update(g).model)(m1, g1))[0]))
            with jax.set_mesh(mesh((2, 2), ("fsdp", "tp"))), jm.rules(c_rules):
                m4 = jax.jit(lambda: jm.Stacked(make_c, 2, jax.random.key(1)) if stacked else make_c(jax.random.key(1)))()
                w_sp = jax.typeof(jax.tree.leaves(m4)[0]).sharding.spec
                g4 = jax.tree.map(lambda _: jax.reshard(jnp.asarray(g_np), w_sp), m4)
                opt4 = jax.jit(lambda m: jm.Optimizer(m, jm.Muon(jm.constant(1e-2), wrt=jm.Param)))(m4)
                step4 = jax.jit(lambda o, g: o.update(g))
                hlo4 = str(step4.lower(opt4, g4).compile().as_text())
                assert "all-gather(" not in hlo4 and hlo4.count("all-to-all(") == want_a2a
                out_w = jax.tree.leaves(step4(opt4, g4).model)[0]
                assert jax.typeof(out_w).sharding.spec == w_sp
                np.testing.assert_allclose(np.asarray(jax.device_get(out_w)), ref_u, rtol=0, atol=1e-5)

    # 3. `sigmoid_cross_entropy(..., classes=limit)` float64 accuracy with NaNs in padded cols + scalar-only HLO all-reduces under TP_VOCAB.
    def sig_ref_f64(z_np: np.ndarray, y_np: np.ndarray, limit: int, m_np: np.ndarray | bool = True) -> tuple[float, np.ndarray]:
        zf, yf = np.where(np.arange(z_np.shape[-1]) < limit, z_np, 0.0).astype(np.float64), np.where(np.arange(z_np.shape[-1]) < limit, y_np, 0.0).astype(np.float64)
        keep = (np.arange(z_np.shape[-1]) < limit) & (m_np if isinstance(m_np, np.ndarray) else np.bool_(m_np))
        per = np.where(keep, np.maximum(zf, 0.0) - zf * yf + np.log1p(np.exp(-np.abs(zf))), 0.0)
        rows = np.any(keep, axis=-1) if isinstance(m_np, np.ndarray) or not m_np else np.ones(z_np.shape[:-1], dtype=bool)
        denom = max(float(np.sum(rows)), 1.0)
        sig = 1.0 / (1.0 + np.exp(-zf))
        return float(np.sum(per) / denom), np.where(keep, (sig - yf) / denom, 0.0)

    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(jm.TP_VOCAB):
        for shape, sp, limit, m_mode in [
            ((16,), jax.P("tp"), 12, True),
            ((8, 16), jax.P(("data", "fsdp"), "tp"), 12, True),
            ((4, 6, 16), jax.P(("data", "fsdp"), None, "tp"), 12, True),
            ((16, 8), jax.P(None, ("data", "fsdp")), 6, True),
            ((4, 6, 16), jax.P(("data", "fsdp"), None, "tp"), 12, False),
            ((4, 6, 16), jax.P(("data", "fsdp"), None, "tp"), 12, None),
        ]:
            z_np = rng.standard_normal(shape).astype(np.float32)
            y_np = (rng.random(shape) > 0.5).astype(np.float32)
            z_np[..., limit:], y_np[..., limit:] = np.nan, np.nan
            z_s, y_s = jax.reshard(jnp.asarray(z_np), sp), jax.reshard(jnp.asarray(y_np), sp)
            m_val: np.ndarray | bool = rng.random(shape) > 0.3 if m_mode is None else m_mode
            m_arg: Any = jax.reshard(jnp.asarray(m_val), sp) if isinstance(m_val, np.ndarray) else m_val
            ref_v, ref_g = sig_ref_f64(z_np, y_np, limit, m_val)
            got_v, got_g = jax.jit(jax.value_and_grad(lambda z: jm.sigmoid_cross_entropy(z, y_s, mask=m_arg, classes=limit)))(z_s)
            got_g_np = np.asarray(jax.device_get(got_g))
            np.testing.assert_allclose(float(jax.device_get(got_v)), ref_v, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(got_g_np, ref_g, rtol=1e-5, atol=1e-5)
            assert np.all(got_g_np[..., limit:] == 0.0)

        zb = jax.reshard(jnp.asarray(rng.standard_normal((8, 16, 64)).astype(np.float32)).astype(jnp.bfloat16), jax.P(("data", "fsdp"), None, "tp"))
        yb = jax.reshard(jnp.asarray((rng.random((8, 16, 64)) > 0.5).astype(np.float32)).astype(jnp.bfloat16), jax.P(("data", "fsdp"), None, "tp"))
        hlo_sig = str(jax.jit(jax.value_and_grad(lambda z: jm.sigmoid_cross_entropy(z, yb, classes=48))).lower(zb).compile().as_text())
        ar_lines = [line.strip() for line in hlo_sig.splitlines() if "all-reduce(" in line]
        assert ar_lines and all("= f32[] all-reduce(" in line for line in ar_lines)

    # 4. Fail-fast validation in Logger (`lag < 0`) and Checkpoints schedule args.
    with pytest.raises(ValueError, match="lag must be >= 0"):
        jm.Logger(jm.Print(), should_log=True, lag=-1)
    with tempfile.TemporaryDirectory() as d:
        bad_cks: list[dict[str, Any]] = [{"every": 0}, {"every": -1}, {"every": 1, "max_to_keep": -1}, {"every": 1, "keep_every": 0}, {"every": 1, "keep_every": -1}, {"every": 1, "step_digits": -1}]
        for kw in bad_cks:
            with pytest.raises(ValueError, match="invalid checkpoint schedule"):
                jm.Checkpoints(pathlib.Path(d), **kw)
        with jm.Checkpoints(pathlib.Path(d), every=None, max_to_keep=0, step_digits=0) as ck_ok:
            assert ck_ok.latest is None

    # 5. Unified `sigmoid_loss` float64 accuracy across extreme logits (including ±inf).
    z_ext = np.array([0.0, 1e-6, -1e-6, 1.0, -1.0, 50.0, -50.0, 1e4, -1e4, np.inf, -np.inf], dtype=np.float32)
    for y_raw in (0.0, 0.25, 0.5, 0.75, 1.0, False, True):
        y_arr = jnp.full(z_ext.shape, y_raw, dtype=jnp.bool_ if isinstance(y_raw, bool) else jnp.float32)
        loss_e, grad_e = jax.jit(lambda z, y: losses.sigmoid_loss(z, y, axis=None))(jnp.asarray(z_ext), y_arr)
        g_np = np.asarray(jax.device_get(grad_e))
        yf = float(y_raw)
        zf64 = z_ext[:-2].astype(np.float64)
        e64 = np.exp(-np.abs(zf64))
        want_g = np.where(zf64 >= 0, (1.0 - yf) - yf * e64, (1.0 - yf) * e64 - yf) / (1.0 + e64)
        np.testing.assert_allclose(g_np[:-2], want_g, rtol=1e-6, atol=1e-7)
        if yf == 1.0:
            l_pos, g_pos = jax.jit(lambda: losses.sigmoid_loss(jnp.array([jnp.inf]), jnp.array([y_raw]), axis=None))()
            assert float(jax.device_get(l_pos)) == 0.0 and float(jax.device_get(g_pos)[0]) == 0.0
        if yf == 0.0:
            l_neg, g_neg = jax.jit(lambda: losses.sigmoid_loss(jnp.array([-jnp.inf]), jnp.array([y_raw]), axis=None))()
            assert float(jax.device_get(l_neg)) == 0.0 and float(jax.device_get(g_neg)[0]) == 0.0
        fin_l, _ = jax.jit(lambda z, y: losses.sigmoid_loss(z, y, axis=None))(jnp.asarray(z_ext[:-2]), y_arr[:-2])
        want_l = np.sum(np.where(zf64 >= 0, (1.0 - yf) * zf64, -yf * zf64) + np.log1p(e64))
        np.testing.assert_allclose(float(jax.device_get(fin_l)), float(want_l), rtol=1e-6, atol=1e-6)
        assert np.all(np.isfinite(g_np)) and (float(jax.device_get(loss_e)) >= 0.0 or np.isinf(float(jax.device_get(loss_e))))

    # 6. `_Weighted` + `_Opts`/`_LayerOpts` kwargs across Linear/Conv/MLP/Attention and widening `_align` bf16 gather.
    with jax.set_mesh(mesh((2, 2), ("fsdp", "tp"))), jm.rules(jm.FSDP | {"norm": "fsdp"}):
        c1, c2 = jax.nn.initializers.constant(1.0), jax.nn.initializers.constant(0.5)
        lin_o = jm.Linear(
            16, 16, jax.random.key(0), axes=("mlp", "embed"), bias=True, w_init=c1, b_init=c2, dtype=jnp.float32, param_dtype=jnp.bfloat16, preferred_element_type=jnp.float32, precision="highest"
        )
        conv_o = jm.Conv(
            4,
            8,
            (3, 3),
            jax.random.key(1),
            stride=1,
            padding="SAME",
            groups=1,
            bias=True,
            w_init=c1,
            b_init=c2,
            dtype=jnp.bfloat16,
            param_dtype=jnp.float32,
            preferred_element_type=jnp.float32,
            precision="highest",
        )
        mlp_o = jm.MLP(16, 32, jax.random.key(2), gated=True, down_init=c2, bias=True, w_init=c1, dtype=jnp.bfloat16, param_dtype=jnp.float32, preferred_element_type=jnp.float32, precision="highest")
        attn_o = jm.Attention(
            16,
            jax.random.key(3),
            heads=4,
            kv_heads=2,
            head_dim=4,
            qk_norm=True,
            out_init=c2,
            impl=jm.attention.Xla(),
            bias=True,
            w_init=c1,
            dtype=jnp.bfloat16,
            param_dtype=jnp.float32,
            preferred_element_type=jnp.float32,
            precision="highest",
        )
        assert lin_o.b is not None and conv_o.b is not None and mlp_o.up.b is not None and attn_o.q.b is not None and attn_o.q_norm is not None
        assert lin_o.w.value.dtype == jnp.bfloat16 and lin_o.dtype == jnp.float32 and lin_o.precision == "highest"
        assert np.allclose(np.asarray(jax.device_get(lin_o.b.value)), 0.5) and np.allclose(np.asarray(jax.device_get(conv_o.b.value)), 0.5)
        assert np.allclose(np.asarray(jax.device_get(mlp_o.down.w.value)), 0.5) and np.allclose(np.asarray(jax.device_get(attn_o.out.w.value)), 0.5)
        assert jm.MLP(16, 32, jax.random.key(4)).up.b is None and jm.Attention(16, jax.random.key(5), heads=4, kv_heads=2, head_dim=4).q.b is None
        x_w = jm.global_array(np.ones((BATCH, 4, 16), np.float32))
        sdy_w = jax.jit(lambda m, a: m(a)).lower(lin_o, x_w).as_text("stablehlo")
        assert "tensor<16xbf16>" in sdy_w and "sdy.sharding_constraint" in sdy_w
        assert not any("tensor<16xf32>" in line and "sdy.sharding_constraint" in line and '"fsdp"' in line for line in sdy_w.splitlines())
        assert jax.jit(lambda m, a: m(a))(lin_o, x_w).dtype == jnp.float32
        assert jax.jit(lambda m, a: m(a))(mlp_o, x_w).dtype == jnp.float32
        assert jax.jit(lambda m, a: m(a, is_causal=True))(attn_o, x_w).dtype == jnp.float32


@cpu4
def test_remat_widen_and_async_checkpoint_safety() -> None:
    """Verify Stacked bf16 remat memory, size-1 layer shapes, NaN-safe fused losses, 4D/5D newton_schulz, clip guards, and async checkpoints."""
    rng = np.random.default_rng(29)

    # 1. Stacked widening remat temp memory (bf16 weights checkpointed, not f32) + size-1 activation shapes.
    with jax.set_mesh(mesh((2, 2), ("fsdp", "tp"))):
        with jm.rules(jm.FSDP):
            st_bf16 = jm.Stacked(lambda k: jm.MLP(64, 256, k, gated=True, dtype=jnp.float32, param_dtype=jnp.bfloat16), 4, jax.random.key(0), remat=("weights",))
            st_f32 = jm.Stacked(lambda k: jm.MLP(64, 256, k, gated=True, dtype=jnp.float32, param_dtype=jnp.float32), 4, jax.random.key(0), remat=("weights",))
            x_st = jnp.ones((8, 16, 64), jnp.float32, out_sharding=jm.sharding.activation_spec(3, "activation_embed"))
            mem_bf16 = jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(x_st)))).lower(st_bf16).compile().memory_analysis()
            mem_f32 = jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(x_st)))).lower(st_f32).compile().memory_analysis()
            assert mem_bf16 is not None and mem_f32 is not None and mem_f32.temp_size_in_bytes - mem_bf16.temp_size_in_bytes >= 300_000

        with jm.rules(jm.TP):
            for bsz in (4, 1):
                for din, dout in ((1, 16), (16, 1), (1, 1)):
                    lin = jm.Linear(din, dout, jax.random.key(0), axes=("embed", "mlp"), dtype=jnp.bfloat16, preferred_element_type=jnp.float32)
                    xl = jnp.ones((bsz, 6, din), jnp.bfloat16, out_sharding=jm.sharding.activation_spec(3, "activation_embed" if din > 1 else None, shape=(bsz, 6, din)))
                    assert np.isfinite(float(jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(xl))))(lin)[0])))

        with jm.rules(jm.DP | {"conv_in": "fsdp", "conv_out": "tp", "activation_conv_out": "tp"}):
            for kshape, xshape, cin, cout, g in [((3,), (4, 8, 1), 1, 8, 1), ((3,), (4, 8, 8), 8, 1, 1), ((3, 3), (1, 4, 4, 8), 8, 8, 1), ((3, 3, 3), (4, 4, 4, 4, 4), 4, 4, 4)]:
                conv = jm.Conv(cin, cout, kshape, jax.random.key(1), groups=g, dtype=jnp.bfloat16, preferred_element_type=jnp.float32)
                xc = jnp.ones(xshape, jnp.bfloat16, out_sharding=jm.sharding.activation_spec(len(xshape), shape=xshape))
                assert np.isfinite(float(jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(xc))))(conv)[0])))

        with jm.rules(jm.TP_VOCAB | {"norm": "tp"}):
            emb1 = jm.Embed(1, 8, jax.random.key(2))
            x1 = jnp.ones((1, 4, 8), out_sharding=jax.P(None, None, None))
            assert np.isfinite(float(jax.device_get(jax.jit(jax.value_and_grad(lambda e: jnp.sum(e.attend(x1))))(emb1)[0])))
            assert jm.Dropout(0.5)(x1, jax.random.key(3)).shape == (1, 4, 8)
            x4d = jnp.ones((4, 4, 4, 8), out_sharding=jm.sharding.spec(("activation_batch", "activation_length", "activation_heads", "activation_head_dim")))
            assert jm.Dropout(0.5)(x4d, jax.random.key(4)).shape == (4, 4, 4, 8)
            xd1 = jnp.ones((4, 4, 1), out_sharding=jax.P("fsdp", None, None))
            assert np.isfinite(float(jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(xd1))))(jm.LayerNorm(1))[0])))
            assert np.isfinite(float(jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(xd1))))(jm.RMSNorm(1))[0])))
            assert np.isfinite(float(jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(xd1)[0])))(jm.BatchNorm(1))[0])))

    # 2. Losses: NaN-safe `correct` parity, widening `w_bf16` half-bandwidth gather, label validation, and `w[classes:]=NaN` under TP_VOCAB.
    for rules in (jm.FSDP, jm.TP_VOCAB):
        with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(rules):
            x_nan = rng.standard_normal((BATCH, 8)).astype(np.float32)
            x_nan[0, 0] = np.nan
            y_z = np.zeros((BATCH,), dtype=np.int32)
            w_s = jax.reshard(jnp.asarray(rng.standard_normal((16, 8)).astype(np.float32)), jm.spec(("vocab", "embed")))
            x_s, y_s = jm.global_array(x_nan), jm.global_array(y_z)
            for row_fn in (losses.softmax_loss, losses.sigmoid_loss):
                _, ok = jax.jit(lambda a: jm.fused_loss(a, y_s, w_s, row_fn))(x_s)
                assert not bool(np.asarray(jax.device_get(ok))[0])

    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(jm.FSDP):
        x32 = jm.global_array(rng.standard_normal((BATCH, 16)).astype(np.float32))
        y32 = jm.global_array(rng.integers(0, 16, (BATCH,), dtype=np.int32))
        w16 = jax.reshard(jnp.asarray(rng.standard_normal((32, 16)).astype(np.float32)).astype(jnp.bfloat16), jm.spec(("vocab", "embed")))
        sdy_f = jax.jit(lambda a, w: jm.fused_cross_entropy(a, y32, w)).lower(x32, w16).as_text("stablehlo")
        assert "tensor<32x16xbf16>" in sdy_f and not any("tensor<32x16xf32>" in line and "sdy.sharding_constraint" in line and '"fsdp"' in line for line in sdy_f.splitlines())
        for bad_y in (jnp.zeros((BATCH,), jnp.float32), jnp.zeros((BATCH, 16), jnp.float32), jnp.zeros((BATCH, 2), jnp.int32), jnp.zeros((BATCH + 1,), jnp.int32)):
            with pytest.raises(ValueError):
                jm.fused_cross_entropy(x32, bad_y, w16)

    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(jm.TP_VOCAB):
        x_tp = jm.global_array(rng.standard_normal((BATCH, 8)).astype(np.float32))
        y_tp = jm.global_array(rng.integers(0, 12, (BATCH,), dtype=np.int32))
        w_nan = rng.standard_normal((16, 8)).astype(np.float32)
        w_nan[12:] = np.nan
        w_tp = jax.reshard(jnp.asarray(w_nan), jm.spec(("vocab", "embed")))
        v_p, (dx_p, dw_p) = jax.jit(jax.value_and_grad(lambda a, w: jm.fused_cross_entropy(a, y_tp, w, classes=12), argnums=(0, 1)))(x_tp, w_tp)
        assert np.isfinite(float(jax.device_get(v_p))) and np.all(np.isfinite(np.asarray(jax.device_get(dx_p)))) and np.all(np.asarray(jax.device_get(dw_p))[12:] == 0.0)

    # 3. Optim: 4D/5D non-leading batch shard axes in `newton_schulz`, `clip` negative/NaN guard, and 1-device `accumulate` under REPLICATED.
    ns_cases = [
        ((3, 2, 16, 16), jax.P(None, "fsdp", "tp", None), 2),
        ((3, 2, 16, 16), jax.P(None, "fsdp", None, None), 0),
        ((2, 4, 16, 16), jax.P(None, ("fsdp", "tp"), None, None), 0),
        ((2, 3, 2, 16, 16), jax.P("tp", None, "fsdp", None, None), 0),
    ]
    for shape, sp, want_a2a in ns_cases:
        arr = rng.standard_normal(shape).astype(np.float32)
        with jax.set_mesh(mesh((1, 1))):
            ref_ns = np.asarray(jax.device_get(jax.jit(lambda a: jm.newton_schulz(a, 5))(jnp.asarray(arr))))
        with jax.set_mesh(mesh((2, 2), ("fsdp", "tp"))):
            sh_a = jax.reshard(jnp.asarray(arr), sp)
            ns_fn = jax.jit(lambda a: jm.newton_schulz(a, 5))
            hlo_ns = str(ns_fn.lower(sh_a).compile().as_text())
            assert "all-gather(" not in hlo_ns and hlo_ns.count("all-to-all(") == want_a2a
            got_ns = ns_fn(sh_a)
            assert jax.typeof(got_ns).sharding.spec == sp
            np.testing.assert_allclose(np.asarray(jax.device_get(got_ns)), ref_ns, rtol=0, atol=1e-5)

    with jax.set_mesh(mesh((1, 1))), jm.rules(jm.REPLICATED):
        opt_c = jm.Optimizer(jm.Linear(4, 4, jax.random.key(0)), jm.AdamW(jm.constant(1e-2), wrt=jm.Param))
        grads_c = jax.tree.map(jnp.ones_like, opt_c.model)
        for bad_norm in (-1.0, float("nan")):
            with pytest.raises(ValueError, match="non-negative"):
                opt_c.clip(grads_c, bad_norm)
        zeroed = opt_c.clip(grads_c, 0.0)
        assert all(np.all(np.asarray(jax.device_get(leaf)) == 0.0) for leaf in jax.tree.leaves(zeroed))
        acc_val = jm.accumulate(lambda m, b: jnp.mean(b) + m, 2)(jnp.float32(1.0), jnp.arange(8, dtype=jnp.float32))
        np.testing.assert_allclose(float(acc_val), 4.5, rtol=0, atol=1e-6)

    # 4. Checkpoints: falsy JSON `data` + mutation safety, immediate reads after async save, `max_to_keep=0` + `keep=True`, and `PerProcess` error.
    with jax.set_mesh(mesh((1, 1))), jm.rules(jm.REPLICATED), tempfile.TemporaryDirectory() as d:
        tree_ck = {"w": jnp.ones(4, out_sharding=jax.P())}
        with jm.Checkpoints(pathlib.Path(d) / "falsy", every=1, max_to_keep=6) as ck:
            for step_i, val_d in enumerate((0, False, "", {}, [])):
                ck.save(step_i, tree_ck, data=val_d, metadata={"s": step_i}, force=True)
                assert ck.data(step_i) == val_d and ck.metadata(step_i) == {"s": step_i}
                assert np.allclose(np.asarray(jax.device_get(ck.load(tree_ck, step=step_i)["w"])), 1.0)
            mut: dict[str, Any] = {"k": 1}
            ck.save(5, tree_ck, data=mut, force=True)
            mut["k"] = 999
            assert ck.data() == {"k": 1} and ck.data(5) == {"k": 1}

        with jm.Checkpoints(pathlib.Path(d) / "keep0", every=1, max_to_keep=0) as ck0:
            ck0.save(1, tree_ck, data=jm.PerProcess({"p": 7}), keep=True, force=True)
            loaded_p = ck0.load_data(jm.PerProcess(), step=1)
            assert loaded_p is not None and loaded_p.value == {"p": 7} and ck0.latest == 1
            with pytest.raises(FileNotFoundError, match="use load_data for stateful data"):
                ck0.data(1)


@cpu4
def test_batch_one_mqa_and_zero_momentum_sgd() -> None:
    """Verify batch=1/seq=1 GPT, MQA/single-head attention, MLP(hidden=1), zero-momentum SGD, losses, and checkpoints across sharding presets."""
    rng = np.random.default_rng(37)
    presets: tuple[jm.Rules, ...] = (jm.REPLICATED, jm.DP, jm.FSDP, jm.TP, jm.TP_VOCAB)

    # 1. Layers: batch=1/seq=1..8 GPT + MQA (kv_heads=1) + heads=1 self/cross + MLP(hidden=1, gated=True) across all 5 presets.
    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))):
        refs: dict[tuple[int, int], Any] = {}
        with jm.rules(jm.REPLICATED):
            for kv_h in (2, 1):
                m_ref = jax.jit(lambda k=kv_h: GPT(jax.random.key(0), attn=functools.partial(jm.Attention, qk_norm=True, bias=True), kv_heads=k, stack=jm.Stacked))()
                for seq in (1, 8):
                    ids = jnp.arange(seq, dtype=jnp.int32)[None, :]
                    refs[(kv_h, seq)] = jax.device_get(jax.jit(lambda mm, i: jax.value_and_grad(lambda x: jnp.mean(x.embed.attend(x(i)) ** 2))(mm))(m_ref, ids))

        for rules in presets:
            with jm.rules(rules):
                for kv_h in (2, 1):
                    m_p = jax.jit(lambda k=kv_h: GPT(jax.random.key(0), attn=functools.partial(jm.Attention, qk_norm=True, bias=True), kv_heads=k, stack=jm.Stacked))()
                    for seq in (1, 8):
                        ids = jnp.arange(seq, dtype=jnp.int32)[None, :]
                        got = jax.device_get(jax.jit(lambda mm, i: jax.value_and_grad(lambda x: jnp.mean(x.embed.attend(x(i)) ** 2))(mm))(m_p, ids))
                        for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(refs[(kv_h, seq)]), strict=True):
                            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-4)
                q1 = jnp.ones((1, 1, 16), out_sharding=jax.P(None, None, None))
                kv1 = jnp.ones((1, 4, 16), out_sharding=jax.P(None, None, None))
                for h, kvh in ((1, 1), (4, 1)):
                    attn_m = jm.Attention(16, jax.random.key(1), heads=h, kv_heads=kvh, head_dim=4, qk_norm=True, bias=True)
                    for fn in (lambda mod: mod(q1, is_causal=True), lambda mod: mod(q1, kv1, is_causal=False), lambda mod: mod(q1, kv1, kv1, is_causal=False)):
                        val_a, _ = jax.jit(jax.value_and_grad(lambda mod, f=fn: jnp.sum(f(mod))))(attn_m)
                        assert np.isfinite(float(jax.device_get(val_a)))
                mlp1 = jm.MLP(16, 1, jax.random.key(2), gated=True)
                assert np.isfinite(float(jax.device_get(jax.jit(jax.value_and_grad(lambda mod: jnp.sum(mod(q1))))(mlp1)[0])))

    # 2. Losses: `_dense` bool targets (one-hot + multi-hot), wrong-shaped/wrong-dtype validation, and batch=1/seq=1 across all 5 losses.
    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(jm.TP_VOCAB):
        z_np = (100.0 * rng.standard_normal((8, 16))).astype(np.float32)
        t_np = rng.integers(0, 12, (8,), dtype=np.int32)
        z_np[0, t_np[0]] = 200.0
        z_np[0, (t_np[0] + 1) % 12] = 200.0
        z_sh = jax.reshard(jnp.asarray(z_np), jax.P(("data", "fsdp"), "tp"))
        t_sh = jax.reshard(jnp.asarray(t_np), jax.P(("data", "fsdp")))
        oh_bool = jax.reshard(jnp.asarray(np.eye(16, dtype=bool)[t_np]), jax.P(("data", "fsdp"), "tp"))
        for zl in (0.0, 1e-4):
            v_int, g_int = jax.jit(jax.value_and_grad(lambda z: jm.cross_entropy(z, t_sh, z_loss=zl, classes=12)))(z_sh)
            v_bool, g_bool = jax.jit(jax.value_and_grad(lambda z: jm.cross_entropy(z, oh_bool, z_loss=zl, classes=12)))(z_sh)
            g_bool_np = np.asarray(jax.device_get(g_bool))
            np.testing.assert_allclose(float(jax.device_get(v_bool)), float(jax.device_get(v_int)), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(g_bool_np, np.asarray(jax.device_get(g_int)), rtol=1e-5, atol=1e-5)
            if zl == 0.0:
                assert abs(float(np.sum(g_bool_np[0, :12]))) < 1e-14
        mh_np = np.zeros((8, 16), dtype=bool)
        for i in range(8):
            mh_np[i, t_np[i]] = True
            mh_np[i, (t_np[i] + 2) % 12] = True
        mh_sh = jax.reshard(jnp.asarray(mh_np), jax.P(("data", "fsdp"), "tp"))
        z_sm = rng.standard_normal((8, 16)).astype(np.float32)
        z_sm_sh = jax.reshard(jnp.asarray(z_sm), jax.P(("data", "fsdp"), "tp"))
        v_mh, g_mh = jax.jit(jax.value_and_grad(lambda z: jm.cross_entropy(z, mh_sh, classes=12)))(z_sm_sh)
        zf64, yf64 = z_sm[:, :12].astype(np.float64), mh_np[:, :12].astype(np.float64)
        lse64 = np.log(np.sum(np.exp(zf64 - np.max(zf64, axis=-1, keepdims=True)), axis=-1)) + np.max(zf64, axis=-1)
        probs64 = np.exp(zf64 - lse64[:, None])
        want_mh_v = float(np.mean(np.sum(yf64, axis=-1) * lse64 - np.sum(yf64 * zf64, axis=-1)))
        want_mh_g = (np.sum(yf64, axis=-1, keepdims=True) * probs64 - yf64) / 8.0
        g_mh_np = np.asarray(jax.device_get(g_mh))
        np.testing.assert_allclose(float(jax.device_get(v_mh)), want_mh_v, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(g_mh_np[:, :12], want_mh_g, rtol=1e-5, atol=1e-5)
        assert np.all(g_mh_np[:, 12:] == 0.0)
        for bad_ce in (
            jnp.zeros((8,), jnp.float32, out_sharding=jax.P(("data", "fsdp"))),
            jnp.zeros((8,), jnp.bool_, out_sharding=jax.P(("data", "fsdp"))),
            jnp.zeros((8, 16), jnp.int32, out_sharding=jax.P(("data", "fsdp"), "tp")),
            jnp.zeros((8, 8), jnp.float32, out_sharding=jax.P(("data", "fsdp"), "tp")),
        ):
            with pytest.raises(ValueError):
                jm.cross_entropy(z_sh, bad_ce)
        for bad_sig in (
            jnp.zeros((8,), jnp.float32, out_sharding=jax.P(("data", "fsdp"))),
            jnp.zeros((8, 8), jnp.float32, out_sharding=jax.P(("data", "fsdp"), "tp")),
        ):
            with pytest.raises(ValueError):
                jm.sigmoid_cross_entropy(z_sh, bad_sig)

    for rules in (jm.FSDP, jm.TP_VOCAB):
        with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(rules):
            x11 = jnp.ones((1, 1, 8), out_sharding=jax.P(None, None, None))
            w16 = jax.reshard(jnp.asarray(rng.standard_normal((16, 8)).astype(np.float32)), jm.spec(("vocab", "embed")))
            y11 = jnp.zeros((1, 1), jnp.int32, out_sharding=jax.P(None, None))
            z11 = jnp.dot(x11, w16.T, out_sharding=jm.spec(("activation_batch", "activation_length", "activation_vocab"), shape=(1, 1, 16)))
            oh11 = jax.nn.one_hot(y11, 16, out_sharding=jax.typeof(z11).sharding.spec)
            for fn_l in (
                lambda z, _w: jm.cross_entropy(z, y11, classes=12),
                lambda z, _w: jm.sigmoid_cross_entropy(z, oh11, classes=12),
            ):
                vl, gl = jax.jit(jax.value_and_grad(lambda z, f=fn_l: f(z, w16)))(z11)
                assert np.isfinite(float(jax.device_get(vl))) and np.all(np.isfinite(np.asarray(jax.device_get(gl))))
            for fn_f in (
                lambda a, w: jm.fused_cross_entropy(a, y11, w, chunk=1, classes=12),
                lambda a, w: jm.fused_sigmoid_cross_entropy(a, y11, w, chunk=1, classes=12),
                lambda a, w: jm.fused_loss(a, y11, w, losses.softmax_loss, chunk=1, classes=12)[0],
            ):
                vf, (dxf, dwf) = jax.jit(jax.value_and_grad(fn_f, argnums=(0, 1)))(x11, w16)
                assert np.isfinite(float(jax.device_get(vf))) and np.all(np.isfinite(np.asarray(jax.device_get(dxf)))) and np.all(np.isfinite(np.asarray(jax.device_get(dwf))))

    # 3. Optim: `SGD(momentum=0.0)` zero-state + Hyperball + Checkpoints/specs + size-1 params across FSDP/TP_VOCAB.
    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(jm.FSDP), tempfile.TemporaryDirectory() as d:
        for nest in (False, True):
            m_s = jm.Linear(8, 8, jax.random.key(0), axes=("embed", "mlp"), bias=False)
            opt_s = jm.Optimizer(m_s, jm.SGD(jm.constant(0.1), momentum=0.0, nesterov=nest, wd=0.01, wrt=jm.Param))
            assert opt_s.state == ((),) and sum(a.nbytes for a in jax.tree.leaves(opt_s.state)) == 0
            w_before = np.asarray(jax.device_get(m_s.w.value))
            g_s = jax.tree.map(lambda a: jnp.ones_like(a) * 0.5, m_s)
            opt_s2 = jax.jit(lambda o, g: o.update(g))(opt_s, g_s)
            assert opt_s2.state == ((),)
            np.testing.assert_allclose(np.asarray(jax.device_get(opt_s2.model.w.value)), w_before - 0.1 * (0.5 + 0.01 * w_before), rtol=1e-6, atol=1e-6)
        hb_s = jm.Optimizer(jm.Linear(8, 8, jax.random.key(1), axes=("embed", "mlp"), bias=False), jm.Hyperball(jm.SGD(jm.constant(0.1), momentum=0.0, wrt=jm.Param)))
        assert hb_s.state[0][0] == () and jm.specs(hb_s, jm.FSDP).state[0][0] == ()
        with jm.Checkpoints(pathlib.Path(d) / "sgd0", every=1) as ck_s:
            ck_s.save(1, hb_s, force=True)
            hb_loaded = ck_s.load(hb_s, step=1)
            assert hb_loaded.state[0][0] == ()
            np.testing.assert_array_equal(np.asarray(jax.device_get(hb_loaded.model.w.value)), np.asarray(jax.device_get(hb_s.model.w.value)))

    class Size1Net(jm.Module):
        l1: jm.Linear
        l2: jm.Linear
        c1: jm.Conv
        c2: jm.Conv
        ln: jm.LayerNorm

        def __init__(self, key: jax.Array) -> None:
            k1, k2, k3, k4 = jax.random.split(key, 4)
            self.l1, self.l2 = jm.Linear(1, 16, k1, axes=("embed", "mlp")), jm.Linear(16, 1, k2, axes=("mlp", "embed"))
            self.c1, self.c2, self.ln = jm.Conv(1, 8, (3, 3), k3), jm.Conv(8, 1, (3, 3), k4), jm.LayerNorm(1)

        def __call__(self, x: jax.Array) -> jax.Array:
            return jnp.sum(self.l2(self.l1(self.ln(self.c2(self.c1(x))))))

    for rules in (jm.FSDP, jm.TP_VOCAB):
        with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(rules):
            net1 = Size1Net(jax.random.key(4))
            x_img = jnp.ones((4, 4, 4, 1), out_sharding=jm.sharding.activation_spec(4, shape=(4, 4, 4, 1)))
            for opt_specs in (
                (jm.AdamW(jm.constant(1e-2), wrt=jm.Param),),
                (jm.SGD(jm.constant(1e-2), momentum=0.0, wrt=jm.Param),),
                (jm.Muon(jm.constant(1e-2), wrt=".*/w"), jm.AdamW(jm.constant(1e-2), wrt=jm.Param)),
                (jm.Hyperball(jm.Muon(jm.constant(1e-2), wrt=".*/w")), jm.Hyperball(jm.AdamW(jm.constant(1e-2), wrt=jm.Param))),
            ):
                opt1, ema1 = jm.Optimizer(net1, *opt_specs), jm.EMA(net1, jm.constant(0.9))
                _, grads1 = jax.jit(jax.value_and_grad(lambda m: m(x_img)))(opt1.model)
                assert np.isfinite(float(jax.device_get(opt1.grad_norm(grads1))))
                opt1_next = jax.jit(lambda o, g: o.update(o.clip(g, 1.0)))(opt1, grads1)
                ema1_next = jax.jit(lambda e, m: e.update(m))(ema1, opt1_next.model)
                assert all(np.all(np.isfinite(np.asarray(jax.device_get(a)))) for a in jax.tree.leaves(ema1_next.model))

    # 4. Checkpoints (`step < 0` + overwrite transitions) and Attention (decode-step Xla + Splash MQA under TP).
    with jax.set_mesh(mesh((1, 1))), jm.rules(jm.REPLICATED), tempfile.TemporaryDirectory() as d:
        tree_r5 = {"w": jnp.ones(4, out_sharding=jax.P())}
        p_ov = pathlib.Path(d) / "ov"
        with jm.Checkpoints(p_ov, every=1, max_to_keep=4) as ck5:
            for force in (False, True):
                with pytest.raises(ValueError, match="step must be >= 0"):
                    ck5.save(-1, tree_r5, force=force)
            ck5.save(0, tree_r5, data={"a": 1}, metadata={"m": 1}, force=True)
            assert ck5.data(0) == {"a": 1} and ck5.metadata(0) == {"m": 1}
            ck5.save(0, tree_r5, data=None, metadata=None, force=True)
            assert ck5.data(0) is None and ck5.metadata(0) is None
            ck5.save(0, tree_r5, data=jm.PerProcess([1, 2]), force=True)
            ld5 = ck5.load_data(jm.PerProcess(), step=0)
            assert ld5 is not None and ld5.value == [1, 2]
            ck5.save(0, tree_r5, data={}, force=True)
            assert ck5.data(0) == {}
        with jm.Checkpoints(p_ov, every=1, max_to_keep=4) as ck5_re:
            assert ck5_re.latest == 0 and ck5_re.data(0) == {}

    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))):
        qd = jnp.asarray(rng.standard_normal((1, 1, 4, 8)).astype(np.float32))
        kd = jnp.asarray(rng.standard_normal((1, 8, 1, 8)).astype(np.float32))
        vd = jnp.asarray(rng.standard_normal((1, 8, 1, 8)).astype(np.float32))
        md = jnp.asarray(np.array([[True, True, True, True, False, False, False, False]]))
        sd = (jnp.zeros((1, 1), jnp.int32), jnp.array([[0, 0, 0, 1, 0, 0, 0, 0]], jnp.int32))
        for causal in (False, True):
            got_xla = jm.attention.Xla()(qd, kd, vd, md, sd, is_causal=causal, scale=8**-0.5)
            scores = np.einsum("bthk,bshk->bhts", np.asarray(qd), np.repeat(np.asarray(kd), 4, axis=2)) * (8**-0.5)
            allow = np.asarray(md)[:, None, None, :] & (np.asarray(sd[0])[:, None, :, None] == np.asarray(sd[1])[:, None, None, :])
            if causal:
                allow = allow & (np.arange(1)[None, None, :, None] >= np.arange(8)[None, None, None, :])
            scores = np.where(allow, scores, -1e30)
            probs = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
            probs = np.where(allow, probs, 0.0)
            probs = probs / np.maximum(np.sum(probs, axis=-1, keepdims=True), 1e-30)
            want_xla = np.einsum("bhts,bshk->bthk", probs, np.repeat(np.asarray(vd), 4, axis=2))
            np.testing.assert_allclose(np.asarray(got_xla), want_xla, rtol=1e-5, atol=1e-5)

        with jm.rules(jm.TP):
            q_sp = jnp.asarray(rng.standard_normal((1, 128, 32)).astype(np.float32), out_sharding=jax.P(None, None, None))
            a_sp = jm.Attention(32, jax.random.key(5), heads=4, kv_heads=1, head_dim=8, impl=jm.attention.Splash(interpret=True))
            a_xl = a_sp.replace(impl=jm.attention.Xla())
            (v_sp, g_sp) = jax.device_get(jax.jit(jax.value_and_grad(lambda mod: jnp.sum(mod(q_sp, is_causal=True))))(a_sp))
            (v_xl, g_xl) = jax.device_get(jax.jit(jax.value_and_grad(lambda mod: jnp.sum(mod(q_sp, is_causal=True))))(a_xl))
            np.testing.assert_allclose(float(v_sp), float(v_xl), rtol=1e-4, atol=1e-4)
            for a, b in zip(jax.tree.leaves(g_sp), jax.tree.leaves(g_xl), strict=True):
                np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-4)


@cpu4
def test_sharded_layers_stacked_and_grouped_grad_norm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify sharded 'layers' Stacked, grouped scalar grad_norm, Hyperball/Muon edge shapes, uint labels, Splash GQA, and Logger/WandB."""
    rng = np.random.default_rng(43)

    # 1. Stacked sharded "layers" axis (`actual == jm.specs`, fwd+bwd parity, nested Stacked, Muon/Hyperball, Checkpoints) + validation.
    with jax.set_mesh(mesh((2, 2), ("data", "fsdp"))), jm.rules(jm.FSDP):
        for n_bad, u_bad in ((0, 1), (-1, 1), (2, 0), (2, -1)):
            with pytest.raises(ValueError, match="need n >= 1"):
                jm.Stacked(lambda k: jm.Linear(8, 8, k), n_bad, jax.random.key(0), unroll=u_bad)
        assert jm.Stacked(lambda k: jm.Linear(8, 8, k), 2, jax.random.key(0), unroll=False).unroll == 1
        assert jm.Stacked(lambda k: jm.Linear(8, 8, k), 2, jax.random.key(0), unroll=True).unroll == 2

    def same_specs(tree: Any) -> bool:
        return jax.tree.leaves(jax.tree.map(lambda a: jax.typeof(a).sharding.spec, tree)) == jax.tree.leaves(jm.specs(tree))

    with jax.set_mesh(mesh((2, 2), ("data", "fsdp"))), jm.rules(jm.REPLICATED):
        x_sref = jnp.ones((4, 8, 16), out_sharding=jax.P(None, None, None))
        st_ref = jax.jit(lambda: jm.Stacked(lambda k: jm.MLP(16, 32, k, gated=True), 4, jax.random.key(0)))()
        v_sref, g_sref = jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(x_sref))))(st_ref))

    for rules, msh in (
        (jm.FSDP | {"layers": "fsdp"}, mesh((2, 2), ("data", "fsdp"))),
        (jm.FSDP | {"layers": "data"}, mesh((2, 2), ("data", "fsdp"))),
        (jm.TP | {"layers": "fsdp"}, mesh((1, 2, 2), ("data", "fsdp", "tp"))),
    ):
        with jax.set_mesh(msh), jm.rules(rules), tempfile.TemporaryDirectory() as d:
            st = jax.jit(lambda: jm.Stacked(lambda k: jm.MLP(16, 32, k, gated=True), 4, jax.random.key(0), remat=("weights",)))()
            assert same_specs(st)
            x_s = jnp.ones((4, 8, 16), out_sharding=jm.sharding.activation_spec(3, "activation_embed"))
            v_s, g_s = jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(x_s))))(st)
            np.testing.assert_allclose(float(jax.device_get(v_s)), float(v_sref), rtol=1e-4, atol=1e-4)
            for a, b in zip(jax.tree.leaves(jax.device_get(g_s)), jax.tree.leaves(g_sref), strict=True):
                np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-4)
            opt_l = jm.Optimizer(st, jm.Muon(jm.constant(1e-2), wrt=".*/w"), jm.AdamW(jm.constant(1e-2), wrt=jm.Param))
            opt_l2 = jax.jit(lambda o, g: o.update(g))(opt_l, g_s)
            assert same_specs(opt_l2.model)
            hb_l = jm.Optimizer(st, jm.Hyperball(jm.Muon(jm.constant(1e-2), wrt=".*/w")), jm.Hyperball(jm.AdamW(jm.constant(1e-2), wrt=jm.Param)))
            assert same_specs(jax.jit(lambda o, g: o.update(g))(hb_l, g_s).model)
            with jm.Checkpoints(pathlib.Path(d) / "st", every=1) as ck_l:
                ck_l.save(1, opt_l2, force=True)
                loaded_l = ck_l.load(opt_l2, step=1)
                assert same_specs(loaded_l.model)
            st_nest = jax.jit(lambda: jm.Stacked(lambda k: jm.Stacked(lambda k2: jm.MLP(16, 32, k2, gated=True), 2, k), 4, jax.random.key(1)))()
            assert same_specs(st_nest) and np.isfinite(float(jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(x_s))))(st_nest)[0])))

    # 2. Optim: grouped scalar `grad_norm` (single f32[] all-reduce), Hyperball on 0D/1D/Conv3D/nested-Stacked, zero-weight `accumulate`, Frozen=inf + float0 `clip`.
    for rules in (jm.FSDP, jm.TP_VOCAB):
        with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(rules):
            layers_u = [jm.MLP(16, 32, jax.random.key(i), gated=True) for i in range(6)]
            gn_fn = jax.jit(jm.optim.grad_norm)
            hlo_gn = str(gn_fn.lower(layers_u).compile().as_text())
            ars = [line.strip() for line in hlo_gn.splitlines() if "all-reduce(" in line]
            assert len(ars) == 1 and "= f32[] all-reduce(" in ars[0]
            gn_got = float(jax.device_get(gn_fn(layers_u)))
            gn_ref = float(np.sqrt(sum(float(np.sum(np.square(np.asarray(a, dtype=np.float64)))) for a in jax.tree.leaves(jax.device_get(layers_u)))))
            np.testing.assert_allclose(gn_got, gn_ref, rtol=1e-5, atol=1e-6)

    class EdgeOptNet(jm.Module):
        scalar: jm.Param
        vec: jm.Param
        conv3d: jm.Conv
        nested: jm.Stacked[jm.Stacked[jm.Linear]]
        frozen: jm.Variable

        def __init__(self, key: jax.Array) -> None:
            k1, k2 = jax.random.split(key)
            self.scalar = jm.Param(jnp.array(1.0, out_sharding=jax.P()))
            self.vec = jm.Param(jnp.ones((8,), out_sharding=jm.spec(("norm",))))
            self.conv3d = jm.Conv(4, 4, (3, 3, 3), k1, bias=False)
            self.nested = jm.Stacked(lambda k: jm.Stacked(lambda k2: jm.Linear(8, 8, k2, axes=("embed", "mlp"), bias=False), 2, k), 2, k2)
            self.frozen = jm.Variable(jnp.ones((4,), out_sharding=jax.P()))

        def __call__(self, x: jax.Array, v: jax.Array) -> jax.Array:
            return self.scalar.value + jnp.sum(self.vec.value) + jnp.sum(self.conv3d(v)) + jnp.sum(self.nested(x)) + jnp.sum(self.frozen.value)

    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(jm.FSDP):
        enet = EdgeOptNet(jax.random.key(7))
        xe = jnp.ones((4, 8), out_sharding=jm.sharding.activation_spec(2, "activation_embed"))
        ve = jnp.ones((4, 4, 4, 4, 4), out_sharding=jm.sharding.activation_spec(5))
        _, ge = jax.jit(jax.value_and_grad(lambda m: m(xe, ve)))(enet)
        for rules_o in (
            (jm.Hyperball(jm.SGD(jm.constant(1e-2), momentum=0.0, wrt=jm.Param)),),
            (
                jm.Hyperball(jm.Muon(jm.constant(1e-2), mu_dtype=jnp.bfloat16, bias_correction=True, lr_scale=jm.ConsistentRMS(0.2), wrt="(conv3d|nested)/.*")),
                jm.Hyperball(jm.AdamW(jm.constant(1e-2), wrt=jm.Param)),
            ),
        ):
            opt_e = jm.Optimizer(enet, *rules_o)
            ge_inf = ge.replace(frozen=ge.frozen.replace(value=jnp.full_like(ge.frozen.value, jnp.inf)))
            ge_f0 = ge.replace(frozen=ge.frozen.replace(value=jnp.empty((), jax.dtypes.float0)))
            clipped = jax.jit(lambda o, g: o.clip(g, 1.0))(opt_e, ge_inf)
            clipped_f0 = jax.jit(lambda o, g: o.clip(g, 1.0))(opt_e, ge_f0)
            assert clipped_f0.frozen.value.dtype == jax.dtypes.float0 and np.isfinite(float(jax.device_get(opt_e.grad_norm(ge_inf))))
            opt_e2 = jax.jit(lambda o, g: o.update(g))(opt_e, clipped)
            assert all(np.all(np.isfinite(np.asarray(jax.device_get(a)))) for a in jax.tree.leaves(opt_e2.model))
        acc_z, acc_g = jm.accumulate(lambda m, b: (jnp.mean(b) + m, jnp.ones_like(m)), 2, weight=lambda b: jnp.float32(0.0))(jnp.float32(1.0), jm.global_array(np.arange(8, dtype=np.float32)))
        assert float(jax.device_get(acc_z)) == 0.0 and float(jax.device_get(acc_g)) == 0.0
        acc_f0 = jm.accumulate(lambda m, b: (jnp.mean(b), jnp.empty((), jax.dtypes.float0)), 2)(jnp.int32(0), jm.global_array(np.arange(8, dtype=np.float32)))
        assert acc_f0[1].dtype == jax.dtypes.float0

    # 3. Losses: uint8/uint16 labels + OOB NaN, unusual shardings, all-excluded rows + z_loss + classes, and `_dense` zero soft targets + padded NaNs.
    x_np = rng.standard_normal((4, 4, 8)).astype(np.float32)
    w_np = rng.standard_normal((16, 8)).astype(np.float32)
    y_np = rng.integers(0, 12, (4, 4), dtype=np.int32)
    ex_np = np.zeros((4, 4, 16), dtype=bool)
    ex_np[0, 0, :] = True

    def run_excl(msh: jax.sharding.Mesh, r: jm.Rules) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        with jax.set_mesh(msh), jm.rules(r):
            xs = jm.global_array(x_np)
            ws = jax.reshard(jnp.asarray(w_np), jm.spec(("vocab", "embed")))
            ys = jm.global_array(y_np)
            exs = jm.global_array(ex_np)

            def simple(a: jax.Array, w: jax.Array) -> tuple[jax.Array, jax.Array]:
                return jm.fused_loss(
                    a,
                    ys,
                    w,
                    functools.partial(losses.softmax_loss, z_loss=0.05),
                    chunk=4,
                    classes=12,
                    exclude=(lambda rows, cols: rows["ex"][:, None] | (cols["i"][None, :] == 3), {"ex": exs[:, :, 0]}, {"i": jnp.arange(16, out_sharding=jax.P(jm.spec(("vocab",))[0]))}),
                )

            (val, ok), (dx, dw) = jax.jit(jax.value_and_grad(simple, argnums=(0, 1), has_aux=True))(xs, ws)
            return float(jax.device_get(val)), np.asarray(jax.device_get(ok)), np.asarray(jax.device_get(dx)), np.asarray(jax.device_get(dw))

    ref_ex = run_excl(mesh((1, 1)), jm.REPLICATED)
    for r_ex in (jm.FSDP, jm.TP_VOCAB):
        got_ex = run_excl(mesh((1, 2, 2), ("data", "fsdp", "tp")), r_ex)
        np.testing.assert_allclose(got_ex[0], ref_ex[0], rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(got_ex[1], ref_ex[1])
        assert not bool(got_ex[1][0, 0]) and np.all(got_ex[2][0, 0] == 0.0) and np.all(got_ex[3][12:] == 0.0)
        np.testing.assert_allclose(got_ex[2], ref_ex[2], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(got_ex[3], ref_ex[3], rtol=1e-5, atol=1e-5)

    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(jm.TP_VOCAB):
        xs = jm.global_array(x_np)
        ws = jax.reshard(jnp.asarray(w_np), jm.spec(("vocab", "embed")))
        ref_i32 = float(jax.device_get(jax.jit(lambda: jm.fused_cross_entropy(xs, jm.global_array(y_np), ws, classes=12))()))
        for dt_u in (np.uint8, np.uint16):
            got_u = float(jax.device_get(jax.jit(lambda: jm.fused_cross_entropy(xs, jm.global_array(y_np.astype(dt_u)), ws, classes=12))()))
            np.testing.assert_allclose(got_u, ref_i32, rtol=1e-6, atol=1e-6)
            y_oob = y_np.astype(dt_u).copy()
            y_oob[0, 0] = 12
            assert np.isnan(float(jax.device_get(jax.jit(lambda: jm.fused_cross_entropy(xs, jm.global_array(y_oob), ws, classes=12))())))
        x_u1 = jax.reshard(jnp.asarray(x_np), jax.P("data", None, "tp"))
        w_u1 = jax.reshard(jnp.asarray(w_np), jax.P("tp", None))
        w_u2 = jax.reshard(jnp.asarray(w_np), jax.P("tp", "fsdp"))
        for xx, ww in ((x_u1, w_u1), (xs, w_u2)):
            vu = float(jax.device_get(jax.jit(lambda a, w: jm.fused_cross_entropy(a, jm.global_array(y_np), w, chunk=3, classes=12))(xx, ww)))
            np.testing.assert_allclose(vu, ref_i32, rtol=1e-5, atol=1e-5)
        z_zero = rng.standard_normal((8, 16)).astype(np.float32)
        z_zero[:, 12:] = np.nan
        y_zero = np.zeros((8, 16), dtype=np.float32)
        y_zero[:, 12:] = np.nan
        z_zsh = jax.reshard(jnp.asarray(z_zero), jax.P(("data", "fsdp"), "tp"))
        y_zsh = jax.reshard(jnp.asarray(y_zero), jax.P(("data", "fsdp"), "tp"))
        vz, gz = jax.jit(jax.value_and_grad(lambda z: jm.cross_entropy(z, y_zsh, z_loss=0.01, classes=12)))(z_zsh)
        zf64 = z_zero[:, :12].astype(np.float64)
        lse64 = np.log(np.sum(np.exp(zf64 - np.max(zf64, axis=-1, keepdims=True)), axis=-1)) + np.max(zf64, axis=-1)
        np.testing.assert_allclose(float(jax.device_get(vz)), float(np.mean(0.01 * lse64**2)), rtol=1e-5, atol=1e-5)
        assert np.all(np.asarray(jax.device_get(gz))[:, 12:] == 0.0)

    # 4. Core: Splash `seq=384, head_dim=64` & `seq=128, head_dim=128` fwd+bwd vs Xla; Checkpoints `max_to_keep=0`/`keep_every=3`/`step_digits=6`; Logger + mocked WandB.
    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(jm.FSDP):
        for sq, hd in ((384, 64), (128, 128)):
            dim_s = 2 * hd
            q_s = jnp.asarray(rng.standard_normal((1, sq, dim_s)).astype(np.float32), out_sharding=jax.P(None, None, None))
            a_sp = jm.Attention(dim_s, jax.random.key(9), heads=2, kv_heads=1, head_dim=hd, impl=jm.attention.Splash(interpret=True))
            a_xl = a_sp.replace(impl=jm.attention.Xla())
            v_sp, g_sp = jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(q_s, is_causal=True))))(a_sp))
            v_xl, g_xl = jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(q_s, is_causal=True))))(a_xl))
            np.testing.assert_allclose(float(v_sp), float(v_xl), rtol=1e-4, atol=1e-4)
            for a, b in zip(jax.tree.leaves(g_sp), jax.tree.leaves(g_xl), strict=True):
                np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-4)

    with jax.set_mesh(mesh((1, 1))), jm.rules(jm.REPLICATED), tempfile.TemporaryDirectory() as d:
        tree_c = {"w": jnp.ones(4, out_sharding=jax.P())}
        p_c = pathlib.Path(d) / "ck6"
        ck6 = jm.Checkpoints(p_c, every=1, max_to_keep=0, keep_every=3, step_digits=6)
        for s_i in range(7):
            ck6.save(s_i, tree_c, keep=s_i == 2)
        ck6.close()
        ck6.close()
        assert sorted(p.name for p in p_c.iterdir() if p.is_dir()) == ["000000", "000002", "000003", "000006"]

    events: list[tuple[str, Any]] = []

    class FakeRun:
        def log(self, vals: dict[str, float], step: int) -> None:
            events.append(("log", (step, dict(vals))))

        def mark_preempting(self) -> None:
            events.append(("preempt", True))

        def finish(self, exit_code: int = 0) -> None:
            events.append(("finish", exit_code))

    fake_wandb = types.SimpleNamespace(init=lambda **kw: (events.append(("init", kw)), FakeRun())[1])
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    for preempt in (False, True):
        events.clear()
        lg = jm.Logger(jm.WandB("proj", run_id="r1", resume="must"), should_log=True, lag=0)
        lg(1, {"loss": 1.0})
        lg(1, {"val": 2.0})
        lg(0, {"old": 3.0})
        lg(3, {"loss": 0.5})
        lg.close(preempted=preempt)
        lg.close(preempted=preempt)
        assert events[0] == ("init", {"project": "proj", "id": "r1", "resume": "must"})
        logged = [payload for kind, payload in events if kind == "log"]
        assert [s for s, _ in logged] == [1, 1, 0, 3]
        assert "step_time" not in logged[1][1] and "step_time" not in logged[2][1] and "step_time" in logged[3][1]
        assert (("preempt", True) in events) is preempt and ("finish", 143 if preempt else 0) in events


@cpu4
def test_cross_topology_checkpoint_load_and_float16() -> None:
    """Verify Stacked short custom axes, cross-topology checkpoint load, float16/bfloat16 layers and Splash, RoPE ranks, losses, and optim."""
    rng = np.random.default_rng(53)

    # 1. Layers & Sharding: Stacked short custom axes + raw arrays, Attention(dim=1) under activation_embed=tp, 2D/1D RoPE, Embed 0D/1D/3D, BatchNorm, 1D Linear, Conv tuple pad, fp16, jm.specs(eval_shape).
    class ShortAxesBlock(jm.Module):
        w: jm.Param
        w3: jm.Param
        raw: jax.Array

        def __init__(self, key: jax.Array) -> None:
            k1, k2 = jax.random.split(key)
            self.w = jm.Param(jax.random.normal(k1, (4, 8), out_sharding=jm.spec(("embed", None))), axes=("embed",))
            self.w3 = jm.Param(jax.random.normal(k2, (4, 4, 8), out_sharding=jm.spec(("embed", None, None))), axes=("embed",))
            self.raw = jnp.ones((8,), out_sharding=jm.spec(("embed",)))

        def __call__(self, x: jax.Array) -> jax.Array:
            return x + jnp.sum(self.w.value) * 0.01 + jnp.sum(self.w3.value) * 0.01 + jnp.sum(self.raw) * 0.01

    def same_specs(tree: Any) -> bool:
        return jax.tree.leaves(jax.tree.map(lambda a: jax.typeof(a).sharding.spec, tree)) == jax.tree.leaves(jm.specs(tree))

    with jax.set_mesh(mesh((2, 2), ("data", "fsdp"))), jm.rules(jm.REPLICATED):
        x_sr = jnp.ones((4, 8), out_sharding=jax.P(None, None))
        st_sr = jax.jit(lambda: jm.Stacked(ShortAxesBlock, 4, jax.random.key(0)))()
        v_sr, g_sr = jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(x_sr))))(st_sr))

    for r_l in (jm.FSDP | {"layers": "fsdp"}, jm.FSDP | {"layers": "data"}):
        with jax.set_mesh(mesh((2, 2), ("data", "fsdp"))), jm.rules(r_l):
            st_l = jax.jit(lambda: jm.Stacked(ShortAxesBlock, 4, jax.random.key(0)))()
            assert len(st_l.layers.w.axes) == 3 and len(st_l.layers.w3.axes) == 4 and same_specs(st_l)
            x_l = jnp.ones((4, 8), out_sharding=jm.sharding.activation_spec(2, "activation_embed"))
            v_l, g_l = jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(x_l))))(st_l))
            np.testing.assert_allclose(float(v_l), float(v_sr), rtol=1e-4, atol=1e-4)
            for a, b in zip(jax.tree.leaves(g_l), jax.tree.leaves(g_sr), strict=True):
                np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-4)
            st_short = st_l.replace(layers=st_l.layers.replace(w3=st_l.layers.w3.replace(axes=("layers", "embed"))))
            assert np.isfinite(float(jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(x_l))))(st_short)[0])))

    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))):
        with jm.rules(jm.TP | {"activation_embed": "tp"}):
            for dim_a, h_a, kvh_a, hd_a in ((1, 1, 1, 1), (1, 4, 2, 4), (1, 4, 1, 4)):
                att1 = jm.Attention(dim_a, jax.random.key(1), heads=h_a, kv_heads=kvh_a, head_dim=hd_a, bias=True, qk_norm=True)
                xa1 = jnp.ones((4, 8, dim_a), out_sharding=jm.sharding.activation_spec(3, "activation_embed", shape=(4, 8, dim_a)))
                kva1 = jnp.ones((4, 4, dim_a), out_sharding=jm.sharding.activation_spec(3, "activation_embed", shape=(4, 4, dim_a)))
                assert np.isfinite(float(jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(xa1, is_causal=True))))(att1)[0])))
                assert np.isfinite(float(jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(xa1, kva1, is_causal=False))))(att1)[0])))

        with jm.rules(jm.TP):
            for impl_r, sq_r in ((jm.attention.Xla(), 8), (jm.attention.Splash(interpret=True), 128)):
                ar = jm.Attention(16, jax.random.key(2), heads=4, kv_heads=2, head_dim=4, impl=impl_r)
                xr = jnp.ones((4, sq_r, 16), out_sharding=jm.sharding.activation_spec(3, "activation_embed"))
                pos_sh = jax.reshard(jnp.broadcast_to(jnp.arange(sq_r, dtype=jnp.int32), (4, sq_r)), jm.spec(("activation_batch", "activation_length")))
                for pos_r in (pos_sh, jax.reshard(pos_sh, jax.P(None, None))):
                    rp = jm.rope_tables(pos_r, 4)
                    assert np.isfinite(float(jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(xr, is_causal=True, rope=rp))))(ar)[0])))
            ad = jm.Attention(16, jax.random.key(3), heads=4, kv_heads=2, head_dim=4)
            q_dec = jnp.ones((1, 1, 16), out_sharding=jax.P(None, None, None))
            kv_dec = jnp.ones((1, 8, 16), out_sharding=jax.P(None, None, None))
            assert np.isfinite(
                float(jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(q_dec, kv_dec, is_causal=False, rope=(jm.rope_tables(jnp.array([5]), 4), jm.rope_tables(8, 4))))))(ad)[0]))
            )

        for r_e in (jm.FSDP, jm.TP_VOCAB):
            with jm.rules(r_e):
                emb_r = jm.Embed(32, 16, jax.random.key(4))
                for shp_i, sp_i in (((), jax.P()), ((4,), jax.P(("data", "fsdp"))), ((4, 2, 8), jax.P(("data", "fsdp"), None, None))):
                    ids_i = jnp.zeros(shp_i, jnp.int32, out_sharding=sp_i)
                    assert np.isfinite(float(jax.device_get(jax.jit(jax.value_and_grad(lambda e: jnp.sum(e(ids_i))))(emb_r)[0])))
                lin1d = jm.Linear(16, 32, jax.random.key(5), axes=("embed", "mlp"))
                x1d = jnp.ones((16,), out_sharding=jm.sharding.activation_spec(1, "activation_embed"))
                assert np.isfinite(float(jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(x1d))))(lin1d)[0])))

        for r_bn in (jm.FSDP | {"norm": "fsdp"}, jm.TP | {"norm": "tp", "activation_conv_out": "tp"}):
            with jm.rules(r_bn):
                for shp_b in ((8,), (4, 8), (4, 4, 4, 8)):
                    for tr_b in (True, False):
                        bn_r = jm.BatchNorm(8, training=tr_b)
                        xb_r = jnp.ones(shp_b, out_sharding=jm.sharding.activation_spec(len(shp_b), "activation_conv_out" if len(shp_b) == 4 else None, shape=shp_b))
                        assert np.isfinite(float(jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(xb_r)[0])))(bn_r)[0])))

        for r_c in (CONV, CONV_IN):
            with jm.rules(r_c):
                for k_c, x_c, pad_c, g_c in (((3,), (4, 8, 8), ((1, 2),), 2), ((3, 3, 3), (4, 4, 4, 4, 8), ((1, 1), (0, 2), (1, 0)), 4)):
                    cc = jm.Conv(8, 8, k_c, jax.random.key(6), padding=pad_c, groups=g_c)
                    xcc = jnp.ones(x_c, out_sharding=jm.sharding.activation_spec(len(x_c)))
                    assert np.isfinite(float(jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(xcc))))(cc)[0])))

        with jm.rules(jm.TP):
            x16 = jnp.ones((4, 8, 16), jnp.float16, out_sharding=jm.sharding.activation_spec(3, "activation_embed"))
            for y16 in (
                jax.jit(lambda: jm.Linear(16, 32, jax.random.key(0), axes=("embed", "mlp"), dtype=jnp.float16)(x16))(),
                jax.jit(lambda: jm.Conv(8, 16, (3, 3), jax.random.key(0), dtype=jnp.float16)(jnp.ones((4, 4, 4, 8), jnp.float16, out_sharding=jm.sharding.activation_spec(4))))(),
                jax.jit(lambda: jm.Embed(32, 16, jax.random.key(0), dtype=jnp.float16)(jnp.zeros((4, 8), jnp.int32, out_sharding=jax.P(("data", "fsdp"), None))))(),
                jax.jit(lambda: jm.Embed(32, 16, jax.random.key(0), dtype=jnp.float16).attend(x16))(),
                jax.jit(lambda: jm.LayerNorm(16, dtype=jnp.float16)(x16))(),
                jax.jit(lambda: jm.RMSNorm(16, dtype=jnp.float16)(x16))(),
                jax.jit(lambda: jm.BatchNorm(8, dtype=jnp.float16)(jnp.ones((4, 4, 4, 8), jnp.float16, out_sharding=jm.sharding.activation_spec(4)))[0])(),
                jax.jit(lambda: jm.MLP(16, 32, jax.random.key(0), gated=True, dtype=jnp.float16)(x16))(),
                jax.jit(
                    lambda: jm.Attention(16, jax.random.key(0), heads=4, kv_heads=2, head_dim=4, qk_norm=True, bias=True, dtype=jnp.float16, preferred_element_type=jnp.float32)(x16, is_causal=True)
                )(),
                jax.jit(lambda: jm.Stacked(lambda k: jm.MLP(16, 32, k, gated=True, dtype=jnp.float16), 2, jax.random.key(0))(x16))(),
                jax.jit(lambda: jm.Dropout(0.5)(x16, jax.random.key(0)))(),
            ):
                assert np.all(np.isfinite(np.asarray(jax.device_get(y16), dtype=np.float32)))

        class UnshardedPosNet(jm.Module):
            pos: jm.Param
            lin: jm.Linear

            def __init__(self, key: jax.Array) -> None:
                self.pos = jm.Param(jnp.zeros((8, 16)))
                self.lin = jm.Linear(16, 32, key, axes=("embed", "mlp"))

        with jm.rules(jm.FSDP):
            for make_ab in (
                lambda: jm.Optimizer(GPT(jax.random.key(0), stack=jm.Stacked), jm.Muon(jm.constant(1e-2), wrt=".*/w"), jm.AdamW(jm.constant(1e-2), wrt=jm.Param)),
                lambda: jm.Optimizer(UnshardedPosNet(jax.random.key(0)), jm.SGD(jm.constant(1e-2), momentum=0.0, wrt=jm.Param)),
                lambda: jm.Optimizer(UnshardedPosNet(jax.random.key(0)), jm.Hyperball(jm.Muon(jm.constant(1e-2), wrt=".*/w")), jm.Hyperball(jm.AdamW(jm.constant(1e-2), wrt=jm.Param))),
                lambda: jm.EMA(UnshardedPosNet(jax.random.key(0)), jm.constant(0.9)),
                lambda: jax.ShapeDtypeStruct((4, 8), jnp.float32),
            ):
                ab = jax.eval_shape(make_ab)
                for target_r in (jm.FSDP, jm.TP):
                    assert all(isinstance(s, jax.P) for s in jax.tree.leaves(jm.specs(ab, target_r)))

    # 2. Checkpoints cross-topology `load(eval_shape(init))` (0 warnings!), fp16/bf16/sharded-layers/SGD(m=0)/Frozen round-trip, Logger dtypes, Splash fp16/bf16 & all-masked segment.
    with tempfile.TemporaryDirectory() as d:
        p_xt = pathlib.Path(d) / "xt"

        def make_opt_xt() -> jm.Optimizer[jm.MLP]:
            return jm.Optimizer(jm.MLP(16, 32, jax.random.key(0), gated=True), jm.Muon(jm.constant(1e-2), wrt=".*/w"), jm.AdamW(jm.constant(1e-2), wrt=jm.Param))

        with jax.set_mesh(mesh((1, 4), ("data", "fsdp"))), jm.rules(jm.FSDP):
            opt4 = jax.jit(make_opt_xt)()
            with jm.Checkpoints(p_xt, every=1) as ck4:
                ck4.save(1, opt4, force=True)

        for shape_t in ((1, 2), (1, 1)):
            with jax.set_mesh(mesh(shape_t, ("data", "fsdp"))), jm.rules(jm.FSDP), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", UserWarning)
                with jm.Checkpoints(p_xt, every=1) as ckt:
                    opt_t = ckt.load(jax.eval_shape(make_opt_xt), step=1)
                assert not [w for w in caught if issubclass(w.category, UserWarning)]
                x_t = jnp.ones((4, 8, 16), out_sharding=jm.sharding.activation_spec(3, "activation_embed"))
                g_t = jax.jit(jax.grad(lambda m: jnp.sum(m(x_t))))(opt_t.model)
                opt_t2 = jax.jit(lambda o, g: o.update(g))(opt_t, g_t)
                assert int(jax.device_get(opt_t2.step)) == 1

        p_mix = pathlib.Path(d) / "mix"
        with jax.set_mesh(mesh((2, 2), ("data", "fsdp"))), jm.rules(jm.FSDP | {"layers": "fsdp"}):
            st_mix = jax.jit(lambda: jm.Stacked(lambda k: jm.MLP(16, 32, k, dtype=jnp.float16, param_dtype=jnp.float16), 4, jax.random.key(1)))()
            bundle = {
                "fp16_st": st_mix,
                "bf16": jnp.ones((4, 8), jnp.bfloat16, out_sharding=jax.P("fsdp", None)),
                "sgd0": jm.Optimizer(jm.Linear(8, 8, jax.random.key(2), bias=False), jm.SGD(jm.constant(1e-2), momentum=0.0, wrt=jm.Param)),
                "hb_sgd0": jm.Optimizer(jm.Linear(8, 8, jax.random.key(3), bias=False), jm.Hyperball(jm.SGD(jm.constant(1e-2), momentum=0.0, wrt=jm.Param))),
                "frozen": jm.Optimizer(jm.Linear(8, 8, jax.random.key(4), bias=False), jm.Frozen(wrt=jm.Param)),
            }
            with jm.Checkpoints(p_mix, every=1) as ckm:
                ckm.save(0, bundle, force=True)
                got_b = ckm.load(bundle, step=0)
            for a, b in zip(jax.tree.leaves(jax.device_get(got_b)), jax.tree.leaves(jax.device_get(bundle)), strict=True):
                assert a.dtype == b.dtype and a.shape == b.shape
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    rec: list[tuple[int, dict[str, float]]] = []

    class RecSink(jm.Sink):
        def log(self, step: int, values: dict[str, float]) -> None:
            rec.append((step, dict(values)))

    with jm.Logger(RecSink(), should_log=True, lag=0, lr=jm.linear(start=1.0, end=0.0, steps=10)) as lg7:
        lg7(0, {"a": jnp.bfloat16(1.5), "b": jnp.float16(2.25)}, position=jnp.int32(0))
        lg7(1, {}, position=jnp.bfloat16(2.0))
    assert len(rec) == 2 and rec[0][0] == 0 and np.isclose(rec[0][1]["a"], 1.5) and np.isclose(rec[0][1]["b"], 2.25) and "step_time" in rec[1][1]

    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(jm.FSDP):
        for dt_sp, tol_sp in ((jnp.float16, 2e-3), (jnp.bfloat16, 3e-2)):
            q_s7 = jnp.asarray(rng.standard_normal((1, 128, 32)).astype(np.float32), out_sharding=jax.P(None, None, None)).astype(dt_sp)
            k_s7 = jnp.asarray(rng.standard_normal((1, 128, 16)).astype(np.float32), out_sharding=jax.P(None, None, None)).astype(dt_sp)
            v_s7 = jnp.asarray(rng.standard_normal((1, 128, 16)).astype(np.float32), out_sharding=jax.P(None, None, None)).astype(dt_sp)
            q_bhtk = jnp.swapaxes(q_s7.reshape(1, 128, 4, 8), 1, 2)
            k_bhtk = jnp.swapaxes(k_s7.reshape(1, 128, 2, 8), 1, 2)
            v_bhtk = jnp.swapaxes(v_s7.reshape(1, 128, 2, 8), 1, 2)
            run_sp = jax.shard_map(lambda q, k, v: jm.attention.Splash(interpret=True)(q, k, v, is_causal=True, scale=8**-0.5), out_specs=jax.P(), check_vma=False)
            out_sp = jax.jit(run_sp)(q_bhtk, k_bhtk, v_bhtk)
            out_xl = jax.jit(lambda q, k, v: jm.attention.Xla()(q, k, v, is_causal=True, scale=8**-0.5))(
                q_s7.reshape(1, 128, 4, 8).astype(jnp.float32), k_s7.reshape(1, 128, 2, 8).astype(jnp.float32), v_s7.reshape(1, 128, 2, 8).astype(jnp.float32)
            )
            np.testing.assert_allclose(np.asarray(jnp.swapaxes(out_sp, 1, 2), dtype=np.float32), np.asarray(out_xl, dtype=np.float32), rtol=tol_sp, atol=tol_sp)
        q_seg = jnp.ones((1, 128), jnp.int32).at[0, 0].set(99)
        kv_seg = jnp.ones((1, 128), jnp.int32)
        q_m = jnp.asarray(rng.standard_normal((1, 128, 4, 8)).astype(np.float32))
        k_m = jnp.asarray(rng.standard_normal((1, 128, 2, 8)).astype(np.float32))
        v_m = jnp.asarray(rng.standard_normal((1, 128, 2, 8)).astype(np.float32))
        run_sp_m = jax.shard_map(lambda q, k, v, qs, ks: jm.attention.Splash(interpret=True)(q, k, v, segment_ids=(qs, ks), is_causal=False, scale=8**-0.5), out_specs=jax.P(), check_vma=False)
        o_sp_m = np.asarray(jnp.swapaxes(jax.jit(run_sp_m)(jnp.swapaxes(q_m, 1, 2), jnp.swapaxes(k_m, 1, 2), jnp.swapaxes(v_m, 1, 2), q_seg, kv_seg), 1, 2))
        o_xl_m = np.asarray(jax.jit(lambda: jm.attention.Xla()(q_m, k_m, v_m, segment_ids=(q_seg, kv_seg), is_causal=False, scale=8**-0.5))())
        assert np.all(np.isfinite(o_sp_m)) and np.all(np.isfinite(o_xl_m))
        np.testing.assert_allclose(o_sp_m, o_xl_m, rtol=1e-4, atol=1e-4)

    # 3. Losses: float16 across all 5 losses, v=1 + classes=1, custom row_loss with -1 + exclude + bias + classes, sigmoid outside [0, 1] with ±1e4 logits.
    for r_loss in (jm.FSDP, jm.TP_VOCAB):
        with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(r_loss):
            x_f = rng.standard_normal((4, 4, 8)).astype(np.float32)
            w_f = rng.standard_normal((16, 8)).astype(np.float32)
            y_f = rng.integers(0, 12, (4, 4), dtype=np.int32)
            ys_f = jm.global_array(y_f)
            for dtx, dtw in ((jnp.float16, jnp.float16), (jnp.float16, jnp.float32), (jnp.float32, jnp.float16)):
                xs_f = jm.global_array(x_f).astype(dtx)
                ws_f = jax.reshard(jnp.asarray(w_f), jm.spec(("vocab", "embed"))).astype(dtw)
                zs_f = jnp.dot(xs_f.astype(jnp.float16), ws_f.T.astype(jnp.float16), out_sharding=jm.spec(("activation_batch", "activation_length", "activation_vocab")))
                oh_f = jax.nn.one_hot(ys_f, 16, dtype=jnp.float16, out_sharding=jax.typeof(zs_f).sharding.spec)
                for v_l, g_l in (
                    jax.jit(jax.value_and_grad(lambda z: jm.cross_entropy(z, ys_f, classes=12)))(zs_f),
                    jax.jit(jax.value_and_grad(lambda z: jm.sigmoid_cross_entropy(z, oh_f, classes=12)))(zs_f),
                ):
                    assert np.isfinite(float(jax.device_get(v_l))) and np.all(np.isfinite(np.asarray(jax.device_get(g_l), dtype=np.float32)))
                for fn_f in (
                    lambda a, w: jm.fused_cross_entropy(a, ys_f, w, chunk=3, classes=12),
                    lambda a, w: jm.fused_sigmoid_cross_entropy(a, ys_f, w, chunk=3, classes=12),
                    lambda a, w: jm.fused_loss(a, ys_f, w, losses.softmax_loss, chunk=3, classes=12)[0],
                ):
                    vf, (dxf, dwf) = jax.jit(jax.value_and_grad(fn_f, argnums=(0, 1)))(xs_f, ws_f)
                    assert np.isfinite(float(jax.device_get(vf))) and dxf.dtype == dtx and dwf.dtype == dtw
                    assert np.all(np.isfinite(np.asarray(jax.device_get(dxf), dtype=np.float32))) and np.all(np.isfinite(np.asarray(jax.device_get(dwf), dtype=np.float32)))
            w1 = jax.reshard(jnp.asarray(rng.standard_normal((1, 8)).astype(np.float32)), jm.spec(("vocab", "embed"), shape=(1, 8)))
            y1 = jm.global_array(np.zeros((4, 4), dtype=np.int32))
            v1, (dx1, dw1) = jax.jit(jax.value_and_grad(lambda a, w: jm.fused_cross_entropy(a, y1, w, classes=1), argnums=(0, 1)))(jm.global_array(x_f), w1)
            assert np.isfinite(float(jax.device_get(v1))) and np.all(np.isfinite(np.asarray(jax.device_get(dx1)))) and np.all(np.isfinite(np.asarray(jax.device_get(dw1))))

    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(jm.TP_VOCAB):
        xs_c = jm.global_array(rng.standard_normal((8, 8)).astype(np.float32))
        ws_c = jax.reshard(jnp.asarray(rng.standard_normal((16, 8)).astype(np.float32)), jm.spec(("vocab", "embed")))
        y_c = rng.integers(0, 12, (8,), dtype=np.int32)
        y_c[0] = -1
        ys_c = jm.global_array(y_c)

        def quad_loss(z: jax.Array, hot: jax.Array, axis: tuple[str, ...] | None = None) -> tuple[jax.Array, jax.Array]:
            diff = jnp.where(jnp.isfinite(z), z - hot.astype(jnp.float32), 0.0)
            local = jnp.sum(0.5 * jnp.square(diff), axis=-1)
            return (local if axis is None else jax.lax.psum(local, axis)), diff

        (vc, okc), (dxc, dwc) = jax.jit(
            jax.value_and_grad(
                lambda a, w: jm.fused_loss(
                    a,
                    ys_c,
                    w,
                    quad_loss,
                    chunk=4,
                    classes=12,
                    bias=jnp.float32(0.1),
                    exclude=(lambda r, c: c["i"][None, :] == 2, {}, {"i": jnp.arange(16, out_sharding=jax.P(jm.spec(("vocab",))[0]))}),
                ),
                argnums=(0, 1),
                has_aux=True,
            )
        )(xs_c, ws_c)
        assert np.isfinite(float(jax.device_get(vc))) and not bool(np.asarray(jax.device_get(okc))[0])
        assert np.all(np.asarray(jax.device_get(dxc))[0] == 0.0) and np.all(np.asarray(jax.device_get(dwc))[12:] == 0.0)

        z_ext = np.array([-1e4, -50.0, -1.0, 0.0, 1.0, 50.0, 1e4, 0.5], dtype=np.float32)[None, :].repeat(4, axis=0)
        y_ext = np.array([-1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0], dtype=np.float32)[None, :].repeat(4, axis=0)
        zs_e = jax.reshard(jnp.asarray(z_ext), jax.P(("data", "fsdp"), "tp"))
        ys_e = jax.reshard(jnp.asarray(y_ext), jax.P(("data", "fsdp"), "tp"))
        ve, ge = jax.jit(jax.value_and_grad(lambda z: jm.sigmoid_cross_entropy(z, ys_e)))(zs_e)
        zf64, yf64 = z_ext.astype(np.float64), y_ext.astype(np.float64)
        e64 = np.exp(-np.abs(zf64))
        want_ve = float(np.sum(np.where(zf64 >= 0, (1.0 - yf64) * zf64, -yf64 * zf64) + np.log1p(e64)) / 4.0)
        want_ge = np.where(zf64 >= 0, (1.0 - yf64) - yf64 * e64, (1.0 - yf64) * e64 - yf64) / (1.0 + e64) / 4.0
        np.testing.assert_allclose(float(jax.device_get(ve)), want_ve, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(jax.device_get(ge)), want_ge, rtol=1e-5, atol=1e-5)

    # 4. Optim: float16 optimizers/EMA/grad_norm/accumulate/newton_schulz, Hyperball r=0/uu=0/collinear, Muon(momentum=0, bias_correction=True), empty-predicate Muon, update(model=...).
    class BnLinear(jm.Module):
        lin: jm.Linear
        bn: jm.BatchNorm

        def __init__(self, key: jax.Array, dtype: jax.typing.DTypeLike = jnp.float16) -> None:
            self.lin = jm.Linear(8, 8, key, axes=("embed", "mlp"), dtype=dtype, param_dtype=jnp.float32)
            self.bn = jm.BatchNorm(8, dtype=dtype, param_dtype=jnp.float32)

        def __call__(self, x: jax.Array) -> tuple[jax.Array, Any]:
            y, bn2 = self.bn(self.lin(x))
            return jnp.sum(y.astype(jnp.float32)), self.replace(bn=bn2)

    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(jm.FSDP):
        m16 = BnLinear(jax.random.key(8), dtype=jnp.float16)
        x_bn16 = jnp.ones((4, 8), jnp.float16, out_sharding=jm.sharding.activation_spec(2, "activation_embed"))
        for rules_7 in (
            (jm.SGD(jm.constant(1e-2), momentum=0.0, wrt=jm.Param),),
            (jm.AdamW(jm.constant(1e-2), mu_dtype=jnp.float16, wrt=jm.Param),),
            (jm.Muon(jm.constant(1e-2), momentum=0.0, bias_correction=True, mu_dtype=jnp.float16, wrt=".*/w"), jm.AdamW(jm.constant(1e-2), wrt=jm.Param)),
            (jm.Muon(jm.constant(1e-2), wrt=lambda _p, _v: False), jm.AdamW(jm.constant(1e-2), wrt=jm.Param)),
            (jm.Hyperball(jm.SGD(jm.constant(1e-2), momentum=0.0, wrt=jm.Param)),),
        ):
            opt7, ema7 = jm.Optimizer(m16, *rules_7), jm.EMA(m16, jm.constant(0.9))
            (_, m_upd), g7 = jax.jit(jax.value_and_grad(lambda m: m(x_bn16), has_aux=True))(opt7.model)
            assert np.isfinite(float(jax.device_get(opt7.grad_norm(g7))))
            opt7_2 = jax.jit(lambda o, g, mu: o.update(g, model=mu))(opt7, g7, m_upd)
            np.testing.assert_array_equal(np.asarray(jax.device_get(opt7_2.model.bn.mean.value)), np.asarray(jax.device_get(m_upd.bn.mean.value)))
            assert all(np.all(np.isfinite(np.asarray(jax.device_get(a), dtype=np.float32))) for a in jax.tree.leaves(jax.jit(lambda e, m: e.update(m))(ema7, opt7_2.model).model))
        ns16 = jax.jit(lambda a: jm.newton_schulz(a, 5))(jnp.asarray(rng.standard_normal((8, 8)).astype(np.float16), out_sharding=jax.P("fsdp", None)))
        assert ns16.dtype == jnp.float16 and np.all(np.isfinite(np.asarray(jax.device_get(ns16), dtype=np.float32)))
        acc16 = jm.accumulate(lambda m, b: jnp.mean(b.astype(jnp.float16)), 2)(None, jm.global_array(np.arange(8, dtype=np.float16)))
        assert np.isfinite(float(jax.device_get(acc16)))

        # Hyperball edge cases: r == 0, uu == 0, collinear cancellation (lr=1.0, u == p).
        lin_z = jm.Linear(8, 8, jax.random.key(9), axes=("embed", "mlp"), bias=False, w_init=jax.nn.initializers.zeros)
        hb_z = jm.Optimizer(lin_z, jm.Hyperball(jm.SGD(jm.constant(0.1), momentum=0.0, wrt=jm.Param)))
        hb_z2 = jax.jit(lambda o, g: o.update(g))(hb_z, jax.tree.map(jnp.ones_like, lin_z))
        assert np.all(np.asarray(jax.device_get(hb_z2.model.w.value)) == 0.0)

        lin_n = jm.Linear(8, 8, jax.random.key(10), axes=("embed", "mlp"), bias=False)
        hb_n = jm.Optimizer(lin_n, jm.Hyperball(jm.SGD(jm.constant(1.0), momentum=0.0, wrt=jm.Param)))
        hb_zero_g = jax.jit(lambda o, g: o.update(g))(hb_n, jax.tree.map(jnp.zeros_like, lin_n))
        np.testing.assert_array_equal(np.asarray(jax.device_get(hb_zero_g.model.w.value)), np.asarray(jax.device_get(lin_n.w.value)))
        hb_col = jax.jit(lambda o, g: o.update(g))(hb_n, lin_n)
        assert np.all(np.isfinite(np.asarray(jax.device_get(hb_col.model.w.value))))


@cpu4
def test_single_layer_sharded_stacked_and_pytree_exclude() -> None:
    """Verify Stacked(n=1) with sharded layers, cross-attention Xla/Splash parity, Embed OOB/dtypes, pytree exclude, and 2D TP orthogonalize."""
    rng = np.random.default_rng(61)

    # 1. Layers: `Stacked(n=1)` under `FSDP|layers=fsdp` parity with plain `FSDP`, cross-attention 128x256 Xla==Splash, Embed dtypes/OOB/size-1/`DP|embed=tp`.
    with jax.set_mesh(mesh((2, 2), ("data", "fsdp"))):
        with jm.rules(jm.REPLICATED):
            st_r1 = jax.jit(lambda: jm.Stacked(lambda k: jm.MLP(16, 32, k, gated=True), 1, jax.random.key(0), remat=("qkv",)))()
            xr1 = jnp.ones((4, 8, 16), out_sharding=jax.P(None, None, None))
            vr1, gr1 = jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(xr1))))(st_r1))
        hlo_stats: dict[str, tuple[int, int]] = {}
        for rname, rules_s in (("fsdp", jm.FSDP), ("layers_fsdp", jm.FSDP | {"layers": "fsdp"})):
            with jm.rules(rules_s):
                st1 = jax.jit(lambda: jm.Stacked(lambda k: jm.MLP(16, 32, k, gated=True), 1, jax.random.key(0), remat=("qkv",)))()
                x1 = jnp.ones((4, 8, 16), out_sharding=jm.sharding.activation_spec(3, "activation_embed"))
                fn1 = jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(x1))))
                sdy1 = fn1.lower(st1).as_text("stablehlo")
                hlo1 = str(fn1.lower(st1).compile().as_text())
                hlo_stats[rname] = (sum("unreduced=" in line for line in sdy1.splitlines()), hlo1.count("all-reduce("))
                v1, g1 = jax.device_get(fn1(st1))
                np.testing.assert_allclose(float(v1), float(vr1), rtol=1e-4, atol=1e-4)
                for a, b in zip(jax.tree.leaves(g1), jax.tree.leaves(gr1), strict=True):
                    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-4)
        assert hlo_stats["layers_fsdp"] == hlo_stats["fsdp"] == (3, 1)

    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))):
        for r_att in (jm.FSDP, jm.TP):
            with jm.rules(r_att):
                qc = jax.reshard(jnp.asarray(rng.standard_normal((4, 128, 16)).astype(np.float32)), jm.sharding.activation_spec(3, "activation_embed"))
                kvc = jax.reshard(jnp.asarray(rng.standard_normal((4, 256, 16)).astype(np.float32)), jm.sharding.activation_spec(3, "activation_embed"))
                rq, rk = jm.rope_tables(128, 4), jm.rope_tables(256, 4)
                qs = jax.reshard(jnp.where(jnp.arange(128)[None, :] < 64, 0, 1).repeat(4, axis=0), jm.spec(("activation_batch", "activation_length")))
                ks = jax.reshard(jnp.where(jnp.arange(256)[None, :] < 64, 0, 1).repeat(4, axis=0), jm.spec(("activation_batch", "activation_length")))
                ax = jm.Attention(16, jax.random.key(1), heads=4, kv_heads=2, head_dim=4, impl=jm.attention.Xla())
                asp = ax.replace(impl=jm.attention.Splash(interpret=True))
                for causal in (False, True):
                    vx, gx = jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(qc, kvc, segment_ids=(qs, ks), rope=(rq, rk), is_causal=causal))))(ax))
                    vs, gs = jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(qc, kvc, segment_ids=(qs, ks), rope=(rq, rk), is_causal=causal))))(asp))
                    np.testing.assert_allclose(float(vx), float(vs), rtol=1e-4, atol=1e-4)
                    for a, b in zip(jax.tree.leaves(gx), jax.tree.leaves(gs), strict=True):
                        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-4)

        for r_emb in (jm.FSDP, jm.TP_VOCAB):
            with jm.rules(r_emb):
                emb = jm.Embed(16, 8, jax.random.key(2))
                for dt_i in (np.uint8, np.uint16, np.int64):
                    base = np.array([[0, 1, 2, 3]] * 4, dtype=dt_i)
                    oob = base.copy()
                    oob[0, 0] = 16
                    ids_o = jm.global_array(oob)
                    yo = np.asarray(jax.device_get(jax.jit(lambda e: e(ids_o))(emb)))
                    assert np.all(np.isnan(yo[0, 0])) and np.all(np.isfinite(yo[0, 1:]))
                    _, go = jax.jit(jax.value_and_grad(lambda e: jnp.sum(jnp.where(ids_o[..., None] < 16, e(ids_o), 0.0))))(emb)
                    assert np.all(np.isfinite(np.asarray(jax.device_get(go.w.value))))
                    if np.issubdtype(dt_i, np.signedinteger):
                        neg = base.copy()
                        neg[0, 0] = -1
                        ids_n = jm.global_array(neg)
                        yn = np.asarray(jax.device_get(jax.jit(lambda e: e(ids_n))(emb)))
                        assert np.all(np.isnan(yn[0, 0])) and np.all(np.isfinite(yn[0, 1:]))
                for num_e, dim_e in ((1, 32), (64, 1)):
                    em = jm.Embed(num_e, dim_e, jax.random.key(3))
                    iz = jm.global_array(np.zeros((4, 4), np.int32))
                    xa = jnp.ones((4, 4, dim_e), out_sharding=jm.sharding.activation_spec(3, "activation_embed", shape=(4, 4, dim_e)))
                    assert np.isfinite(float(jax.device_get(jax.jit(jax.value_and_grad(lambda e: jnp.sum(e(iz))))(em)[0])))
                    assert np.isfinite(float(jax.device_get(jax.jit(jax.value_and_grad(lambda e: jnp.sum(e.attend(xa))))(em)[0])))

        with jm.rules(jm.DP | {"embed": "tp"}):
            emb_tp = jm.Embed(64, 32, jax.random.key(4))
            ids_tp = jm.global_array(np.zeros((4, 8), np.int32))
            assert "all-to-all(" not in str(jax.jit(jax.value_and_grad(lambda e: jnp.sum(e(ids_tp)))).lower(emb_tp).compile().as_text())

    # 2. Losses: multi-leaf pytree `exclude` with vocab-sharded 1D/2D `cv` + scalar leaf + `classes < V` + `w[classes:] = NaN`; non-bool masks; multi-hot bool + z_loss + NaN padding.
    x_ex = rng.standard_normal((8, 8)).astype(np.float32)
    w_ex = rng.standard_normal((24, 8)).astype(np.float32)
    w_ex_nan = w_ex.copy()
    w_ex_nan[20:] = np.nan
    y_ex = rng.integers(0, 20, (8,), dtype=np.int32)
    r_doc = rng.integers(0, 4, (8,), dtype=np.int32)
    r_pos = np.arange(8, dtype=np.int32)
    c_doc = rng.integers(0, 4, (24,), dtype=np.int32)
    c_pos = np.stack([np.arange(24, dtype=np.int32), np.arange(24, dtype=np.int32) % 3], axis=-1)
    ex_mat = ((r_doc[:, None] == c_doc[None, :20]) & (r_pos[:, None] + c_pos[None, :20, 0] > 10)) & (np.arange(20)[None, :] != y_ex[:, None])
    z_ref = x_ex @ w_ex[:20].T
    z_ref_m = np.where(ex_mat, -np.inf, z_ref)

    with jax.set_mesh(mesh((1, 1))), jm.rules(jm.REPLICATED):
        ce_ref = jax.device_get(
            jax.jit(jax.value_and_grad(lambda a, w: jm.cross_entropy(jnp.where(ex_mat, -jnp.inf, a @ w.T), jnp.asarray(y_ex)), argnums=(0, 1)))(jnp.asarray(x_ex), jnp.asarray(w_ex[:20]))
        )
        sig_ref = jax.device_get(
            jax.jit(
                jax.value_and_grad(
                    lambda a, w: jm.sigmoid_cross_entropy(a @ w.T + 0.25, jax.nn.one_hot(jnp.asarray(y_ex), 20), mask=~jnp.asarray(ex_mat)),
                    argnums=(0, 1),
                )
            )(jnp.asarray(x_ex), jnp.asarray(w_ex[:20]))
        )
    assert np.all(np.isfinite(z_ref_m[np.arange(8), y_ex]))

    for r_l8 in (jm.FSDP, jm.TP_VOCAB):
        with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(r_l8):
            xs8 = jm.global_array(x_ex)
            ws8 = jax.reshard(jnp.asarray(w_ex_nan), jm.spec(("vocab", "embed")))
            ys8 = jm.global_array(y_ex)
            rv8 = (jm.global_array(r_doc), jm.global_array(r_pos), ys8)
            cv_sp = jm.spec(("vocab",))
            cv8 = (jax.reshard(jnp.asarray(c_doc), cv_sp), jax.reshard(jnp.asarray(c_pos), jax.P(cv_sp[0], None)), 10, jax.reshard(jnp.arange(24, dtype=jnp.int32), cv_sp))

            def ex_fn(r: Any, c: Any) -> jax.Array:
                return ((r[0][:, None] == c[0][None, :]) & (r[1][:, None] + c[1][None, :, 0] > c[2])) & (c[3][None, :] != r[2][:, None])

            v_ce, (dx_ce, dw_ce) = jax.device_get(jax.jit(jax.value_and_grad(lambda a, w: jm.fused_cross_entropy(a, ys8, w, chunk=5, classes=20, exclude=(ex_fn, rv8, cv8)), argnums=(0, 1)))(xs8, ws8))
            np.testing.assert_allclose(float(v_ce), float(ce_ref[0]), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(np.asarray(dx_ce), np.asarray(ce_ref[1][0]), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(np.asarray(dw_ce)[:20], np.asarray(ce_ref[1][1]), rtol=1e-5, atol=1e-5)
            assert np.all(np.asarray(dw_ce)[20:] == 0.0)
            v_sg, (dx_sg, dw_sg) = jax.device_get(
                jax.jit(jax.value_and_grad(lambda a, w: jm.fused_sigmoid_cross_entropy(a, ys8, w, chunk=5, classes=20, bias=jnp.float32(0.25), exclude=(ex_fn, rv8, cv8)), argnums=(0, 1)))(xs8, ws8)
            )
            np.testing.assert_allclose(float(v_sg), float(sig_ref[0]), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(np.asarray(dx_sg), np.asarray(sig_ref[1][0]), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(np.asarray(dw_sg)[:20], np.asarray(sig_ref[1][1]), rtol=1e-5, atol=1e-5)
            assert np.all(np.asarray(dw_sg)[20:] == 0.0)

            # Non-bool masks (`int32` / `float32`) across dense and fused losses.
            m_bool = np.array([True, False, True, True, False, True, False, True])
            z_m8 = jax.reshard(jnp.asarray(rng.standard_normal((8, 16)).astype(np.float32)), jax.P(("data", "fsdp"), "tp"))
            y_m8 = jm.global_array(rng.integers(0, 12, (8,), dtype=np.int32))
            oh_m8 = jax.nn.one_hot(y_m8, 16, out_sharding=jax.typeof(z_m8).sharding.spec)
            w_m8 = jax.reshard(jnp.asarray(rng.standard_normal((16, 8)).astype(np.float32)), jm.spec(("vocab", "embed")))
            mb = jm.global_array(m_bool)
            for m_alt in (jm.global_array(m_bool.astype(np.int32) * 3), jm.global_array(m_bool.astype(np.float32) * 2.5)):
                np.testing.assert_allclose(float(jm.cross_entropy(z_m8, y_m8, mask=m_alt, classes=12)), float(jm.cross_entropy(z_m8, y_m8, mask=mb, classes=12)), rtol=0, atol=1e-6)
                np.testing.assert_allclose(
                    float(jm.sigmoid_cross_entropy(z_m8, oh_m8, mask=m_alt[:, None], classes=12)), float(jm.sigmoid_cross_entropy(z_m8, oh_m8, mask=mb[:, None], classes=12)), rtol=0, atol=1e-6
                )
                np.testing.assert_allclose(
                    float(jm.fused_cross_entropy(xs8, y_m8, w_m8, mask=m_alt, classes=12)), float(jm.fused_cross_entropy(xs8, y_m8, w_m8, mask=mb, classes=12)), rtol=0, atol=1e-6
                )
                np.testing.assert_allclose(
                    float(jm.fused_sigmoid_cross_entropy(xs8, y_m8, w_m8, mask=m_alt, classes=12)), float(jm.fused_sigmoid_cross_entropy(xs8, y_m8, w_m8, mask=mb, classes=12)), rtol=0, atol=1e-6
                )

            # Multi-hot bool `cross_entropy` + `z_loss=0.02` + `classes=12` + `NaN` in `[..., 12:]` vs float64.
            z_mh = rng.standard_normal((8, 16)).astype(np.float32)
            z_mh[:, 12:] = np.nan
            y_mh = np.zeros((8, 16), dtype=bool)
            for i in range(8):
                y_mh[i, i % 12] = True
                y_mh[i, (i + 3) % 12] = True
                y_mh[i, 14] = True
            v_mh8, g_mh8 = jax.jit(jax.value_and_grad(lambda z: jm.cross_entropy(z, jax.reshard(jnp.asarray(y_mh), jax.typeof(z).sharding.spec), z_loss=0.02, classes=12)))(
                jax.reshard(jnp.asarray(z_mh), jax.P(("data", "fsdp"), "tp"))
            )
            zf64, yf64 = z_mh[:, :12].astype(np.float64), y_mh[:, :12].astype(np.float64)
            lse64 = np.log(np.sum(np.exp(zf64 - np.max(zf64, axis=-1, keepdims=True)), axis=-1)) + np.max(zf64, axis=-1)
            probs64 = np.exp(zf64 - lse64[:, None])
            want_v = float(np.mean(np.sum(yf64, axis=-1) * lse64 - np.sum(yf64 * zf64, axis=-1) + 0.02 * lse64**2))
            want_g = ((np.sum(yf64, axis=-1, keepdims=True) + 0.04 * lse64[:, None]) * probs64 - yf64) / 8.0
            g_mh8_np = np.asarray(jax.device_get(g_mh8))
            np.testing.assert_allclose(float(jax.device_get(v_mh8)), want_v, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(g_mh8_np[:, :12], want_g, rtol=1e-5, atol=1e-5)
            assert np.all(g_mh8_np[:, 12:] == 0.0)

    # 3. Optim: 4-subgroup disjoint 2D TP `_orthogonalize` (`a2a=4, ag=0`), `MixedShapeNet` parity, `accumulate` bool/None/dict/`steps=1, weight=0`.
    with jax.set_mesh(mesh((2, 2), ("fsdp", "tp"))):
        specs4 = [jax.P(None, "fsdp", "tp"), jax.P(None, "tp", "fsdp"), jax.P(None, ("tp", "fsdp"), None), jax.P(None, None, ("tp", "fsdp"))]
        mats4 = [jax.reshard(jnp.asarray(rng.standard_normal((2, 8, 8)).astype(np.float32)), sp) for sp in specs4]
        ortho_fn = jax.jit(lambda xs: jm.optim._orthogonalize([(a, 1) for a in xs], 5, jnp.float32, None))
        hlo_o4 = str(ortho_fn.lower(mats4).compile().as_text())
        assert hlo_o4.count("all-to-all(") == 4 and "all-gather(" not in hlo_o4
        out4 = ortho_fn(mats4)
        assert [jax.typeof(a).sharding.spec for a in out4] == specs4

    class MixedShapeNet(jm.Module):
        a: jm.Linear
        b: jm.Linear
        st: jm.Stacked[jm.Linear]
        c: jm.Conv

        def __init__(self, key: jax.Array) -> None:
            k1, k2, k3, k4 = jax.random.split(key, 4)
            self.a = jm.Linear(8, 8, k1, axes=("embed", "mlp"), bias=False)
            self.b = jm.Linear(8, 8, k2, axes=("mlp", "embed"), bias=False)
            self.st = jm.Stacked(lambda k: jm.Linear(8, 8, k, axes=("embed", "mlp"), bias=False), 2, k3)
            self.c = jm.Conv(2, 8, (2, 2), k4, bias=False)

        def __call__(self, x: jax.Array, img: jax.Array) -> jax.Array:
            return jnp.sum(self.st(self.b(self.a(x)))) + jnp.sum(self.c(img))

    with jax.set_mesh(mesh((1, 1))), jm.rules(jm.REPLICATED):
        m_ref8 = MixedShapeNet(jax.random.key(5))
        xm8, im8 = jnp.ones((4, 8), out_sharding=jax.P(None, None)), jnp.ones((4, 4, 4, 2), out_sharding=jax.P(None, None, None, None))
        opt_ref8 = jm.Optimizer(m_ref8, jm.Muon(jm.constant(1e-2), wrt=jm.Param))
        g_ref8 = jax.jit(jax.grad(lambda m: m(xm8, im8)))(opt_ref8.model)
        ref_w8 = jax.device_get(jax.jit(lambda o, g: o.update(g))(opt_ref8, g_ref8).model)

    for r_mix in (jm.FSDP, jm.FSDP | {"layers": "fsdp"}):
        with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(r_mix):
            m_tp8 = jax.jit(lambda: MixedShapeNet(jax.random.key(5)))()
            xm_tp = jnp.ones((4, 8), out_sharding=jm.sharding.activation_spec(2, "activation_embed"))
            im_tp = jnp.ones((4, 4, 4, 2), out_sharding=jm.sharding.activation_spec(4))
            opt_tp8 = jm.Optimizer(m_tp8, jm.Muon(jm.constant(1e-2), wrt=jm.Param))
            g_tp8 = jax.jit(jax.grad(lambda m: m(xm_tp, im_tp)))(opt_tp8.model)
            got_w8 = jax.device_get(jax.jit(lambda o, g: o.update(g))(opt_tp8, g_tp8).model)
            for a, b in zip(jax.tree.leaves(got_w8), jax.tree.leaves(ref_w8), strict=True):
                np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-4)

    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(jm.TP):
        lin_nb = jm.Linear(8, 8, jax.random.key(6), bias=False)
        batch_d = {"x": jm.global_array(rng.standard_normal((8, 8)).astype(np.float32)), "y": jm.global_array(rng.integers(0, 8, (8,), dtype=np.int32))}
        (loss_a, corr_a), g_a = jm.accumulate(
            lambda m, b: jax.value_and_grad(lambda mm: jm.fused_loss(b["x"], b["y"], mm.w.value), has_aux=True)(m),
            2,
        )(lin_nb, batch_d)
        assert np.isfinite(float(jax.device_get(loss_a))) and corr_a.dtype == jnp.float32 and g_a.b is None
        z_acc = jm.accumulate(lambda m, b: jnp.mean(b["x"]), 1, weight=lambda b: jnp.float32(0.0))(None, batch_d)
        assert float(jax.device_get(z_acc)) == 0.0


@cpu4
def test_grouped_conv_shard_map_and_float64_numerics() -> None:
    """Verify grouped Conv shard_map parity, BatchNorm, Hyperball/AdamW, extreme losses, Xla/Splash GQA, accumulate, and Stacked remat policies."""
    rng = np.random.default_rng(9)

    # 1. Conv(groups > 1) silent 2x dw XLA bug regression across presets, Stacked, 1D/3D, and batch=1 vs float64 NumPy.
    def np_grouped_conv_f64(x64: np.ndarray, w64: np.ndarray, b64: np.ndarray, groups: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rank = w64.ndim - 2
        kshape, cg, cout = w64.shape[:rank], w64.shape[-2], w64.shape[-1]
        og = cout // groups
        pads = [(0, 0), *[(k // 2, k - 1 - k // 2) for k in kshape], (0, 0)]
        xp = np.pad(x64, pads)
        win = np.lib.stride_tricks.sliding_window_view(xp, kshape, axis=tuple(range(1, rank + 1)))  # (B, *S, C, *K)
        win_g = win.reshape(*x64.shape[:-1], groups, cg, *kshape)
        w_g = w64.reshape(*kshape, cg, groups, og)
        s_let, k_let = "xyz"[:rank], "ijk"[:rank]
        y = np.einsum(f"b{s_let}gc{k_let},{k_let}cgo->b{s_let}go", win_g, w_g).reshape(*x64.shape[:-1], cout) + b64
        dy = (2.0 / y.size) * y
        dy_g = dy.reshape(*x64.shape[:-1], groups, og)
        db = dy.sum(axis=tuple(range(rank + 1)))
        dw = np.einsum(f"b{s_let}gc{k_let},b{s_let}go->{k_let}cgo", win_g, dy_g).reshape(w64.shape)
        dx_patch = np.einsum(f"b{s_let}go,{k_let}cgo->b{s_let}gc{k_let}", dy_g, w_g).reshape(*x64.shape, *kshape)
        dx_pad = np.zeros_like(xp)
        for off in np.ndindex(*kshape):
            sl = (slice(None), *(slice(o, o + s) for o, s in zip(off, x64.shape[1:-1])), slice(None))
            dx_pad[sl] += dx_patch[(..., *off)]
        dx = dx_pad[(slice(None), *(slice(p[0], p[0] + s) for p, s in zip(pads[1:-1], x64.shape[1:-1])), slice(None))]
        return np.asarray(np.mean(y * y)), dx, dw, db

    conv_presets = {
        "FSDP": jm.FSDP,
        "TP": jm.TP,
        "CONV_IN": jm.FSDP | {"conv_in": "fsdp"},
        "CONV_ACT_TP": jm.TP | {"conv_out": "tp", "activation_conv_out": "tp"},
        "CONV_BOTH_ACT": jm.TP | {"conv_in": "fsdp", "conv_out": "tp", "activation_conv_out": "tp"},
    }
    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))):
        for groups in (2, 8):
            x_np = rng.standard_normal((4, 6, 6, 8)).astype(np.float32)
            with jm.rules(jm.REPLICATED):
                c0 = jm.Conv(8, 8, (3, 3), jax.random.key(groups), groups=groups)
                assert c0.b is not None
                w_np, b_np = np.asarray(jax.device_get(c0.w.value), np.float32), np.asarray(jax.device_get(c0.b.value), np.float32)
            v_ref, dx_ref, dw_ref, db_ref = np_grouped_conv_f64(x_np.astype(np.float64), w_np.astype(np.float64), b_np.astype(np.float64), groups)
            for rules_c in conv_presets.values():
                with jm.rules(rules_c):
                    c = jm.Conv(8, 8, (3, 3), jax.random.key(groups), groups=groups)
                    assert c.b is not None
                    c = c.replace(
                        w=c.w.replace(value=jax.reshard(jnp.asarray(w_np), jm.spec(c.w.axes, shape=c.w.value.shape))),
                        b=c.b.replace(value=jax.reshard(jnp.asarray(b_np), jm.spec(c.b.axes, shape=c.b.value.shape))),
                    )
                    x_c = jax.reshard(jnp.asarray(x_np), jm.spec(("activation_batch", None, None, None), shape=x_np.shape))
                    v, (gm, gx) = jax.device_get(jax.jit(lambda m, a: jax.value_and_grad(lambda mm, aa: jnp.mean(mm(aa) ** 2), (0, 1))(m, a))(c, x_c))
                assert gm.b is not None
                assert float(np.max(np.abs(np.asarray(v, np.float64) - v_ref))) < 1e-4
                assert float(np.max(np.abs(np.asarray(gx, np.float64) - dx_ref))) < 1e-4
                assert float(np.max(np.abs(np.asarray(gm.w.value, np.float64) - dw_ref))) < 1e-4
                assert float(np.max(np.abs(np.asarray(gm.b.value, np.float64) - db_ref))) < 1e-4

        for kshape, sshape in [((3,), (6,)), ((3, 3, 3), (4, 4, 4))]:
            for bsz in (4, 1):
                with jm.rules(conv_presets["CONV_BOTH_ACT"]):
                    c_nd = jm.Conv(8, 8, kshape, jax.random.key(len(kshape) + bsz), groups=2)
                    assert c_nd.b is not None
                    x_nd_np = rng.standard_normal((bsz, *sshape, 8)).astype(np.float32)
                    x_nd = jax.reshard(jnp.asarray(x_nd_np), jm.spec(("activation_batch", *(None,) * len(kshape), None), shape=x_nd_np.shape))
                    v_nd, (gm_nd, gx_nd) = jax.device_get(jax.jit(lambda m, a: jax.value_and_grad(lambda mm, aa: jnp.mean(mm(aa) ** 2), (0, 1))(m, a))(c_nd, x_nd))
                    w_nd, b_nd = np.asarray(jax.device_get(c_nd.w.value), np.float64), np.asarray(jax.device_get(c_nd.b.value), np.float64)
                assert gm_nd.b is not None
                vr, dxr, dwr, dbr = np_grouped_conv_f64(x_nd_np.astype(np.float64), w_nd, b_nd, 2)
                assert (
                    max(
                        float(np.max(np.abs(np.asarray(v_nd, np.float64) - vr))),
                        float(np.max(np.abs(np.asarray(gx_nd, np.float64) - dxr))),
                        float(np.max(np.abs(np.asarray(gm_nd.w.value, np.float64) - dwr))),
                        float(np.max(np.abs(np.asarray(gm_nd.b.value, np.float64) - dbr))),
                    )
                    < 1e-4
                )

        for pname in ("FSDP", "CONV_ACT_TP"):
            with jm.rules(conv_presets[pname]):
                st = jm.Stacked(lambda k: jm.Conv(8, 8, (3, 3), k, groups=2), 2, jax.random.key(15))
                x_st_np = rng.standard_normal((4, 6, 6, 8)).astype(np.float32)
                x_st = jax.reshard(jnp.asarray(x_st_np), jm.spec(("activation_batch", None, None, "activation_conv_out"), shape=x_st_np.shape))
                v_st, (gm_st, gx_st) = jax.device_get(jax.jit(lambda m, a: jax.value_and_grad(lambda mm, aa: jnp.mean(mm(aa) ** 2), (0, 1))(m, a))(st, x_st))
                assert st.layers.b is not None and gm_st.layers.b is not None
                ws_st = np.asarray(jax.device_get(st.layers.w.value), np.float64)
                bs_st = np.asarray(jax.device_get(st.layers.b.value), np.float64)

            # Check layer-1 output & grads via numerical reference on 2-layer grouped conv.
            def np_conv_fwd(inp: np.ndarray, wt: np.ndarray, bs: np.ndarray) -> np.ndarray:
                xp = np.pad(inp, [(0, 0), (1, 1), (1, 1), (0, 0)])
                win = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(1, 2)).reshape(*inp.shape[:-1], 2, 4, 3, 3)
                return np.einsum("bhwgcxy,xycgo->bhwgo", win, wt.reshape(3, 3, 4, 2, 4)).reshape(*inp.shape[:-1], 8) + bs

            h1 = np_conv_fwd(x_st_np.astype(np.float64), ws_st[0], bs_st[0])
            v2_ref, dh1_ref, dw1_ref, db1_ref = np_grouped_conv_f64(h1, ws_st[1], bs_st[1], 2)
            assert float(np.max(np.abs(np.asarray(v_st, np.float64) - v2_ref))) < 1e-4
            assert float(np.max(np.abs(np.asarray(gm_st.layers.w.value[1], np.float64) - dw1_ref))) < 1e-4
            assert float(np.max(np.abs(np.asarray(gm_st.layers.b.value[1], np.float64) - db1_ref))) < 1e-4
            assert np.isfinite(np.asarray(gx_st)).all() and np.isfinite(np.asarray(gm_st.layers.w.value[0])).all() and float(np.max(np.abs(dh1_ref))) > 0.0

        # 2. BatchNorm fwd + dx/dscale/dbias + running mean/var vs float64 NumPy (confirming stop_gradient(mean) is exact).
        with jm.rules(jm.TP):
            bn = jm.BatchNorm(8, momentum=0.9, eps=1e-5)
            bn = bn.replace(
                scale=bn.scale.replace(value=jnp.asarray(rng.standard_normal((8,)).astype(np.float32), out_sharding=jax.P())),
                bias=bn.bias.replace(value=jnp.asarray(rng.standard_normal((8,)).astype(np.float32), out_sharding=jax.P())),
            )
            x_bn_np = rng.standard_normal((4, 3, 8)).astype(np.float32)
            w_out_np = rng.standard_normal((4, 3, 8)).astype(np.float32)
            x_bn = jax.reshard(jnp.asarray(x_bn_np), jm.spec(("activation_batch", None, None), shape=x_bn_np.shape))
            w_out = jax.reshard(jnp.asarray(w_out_np), jm.spec(("activation_batch", None, None), shape=w_out_np.shape))

            def bn_loss(mod: jm.BatchNorm, inp: jax.Array) -> tuple[jax.Array, tuple[jax.Array, jm.BatchNorm]]:
                y_bn, new_bn = mod(inp)
                return jnp.sum(y_bn * w_out), (y_bn, new_bn)

            (_, (y_bn_got, new_bn_got)), (g_bn_got, gx_bn_got) = jax.device_get(jax.jit(jax.value_and_grad(bn_loss, (0, 1), has_aux=True))(bn, x_bn))
            sc64, bi64 = np.asarray(jax.device_get(bn.scale.value), np.float64), np.asarray(jax.device_get(bn.bias.value), np.float64)
        x64, wo64 = x_bn_np.astype(np.float64), w_out_np.astype(np.float64)
        n_bn = x64.shape[0] * x64.shape[1]
        mu64 = x64.mean(axis=(0, 1))
        xc64 = x64 - mu64
        var64 = (xc64**2).mean(axis=(0, 1))
        inv64 = 1.0 / np.sqrt(var64 + 1e-5)
        xhat64 = xc64 * inv64
        y64 = xhat64 * sc64 + bi64
        dyhat64 = wo64 * sc64
        dx64 = (inv64 / n_bn) * (n_bn * dyhat64 - dyhat64.sum(axis=(0, 1)) - xhat64 * (dyhat64 * xhat64).sum(axis=(0, 1)))
        dsc64, dbi64 = (wo64 * xhat64).sum(axis=(0, 1)), wo64.sum(axis=(0, 1))
        np.testing.assert_allclose(np.asarray(y_bn_got, np.float64), y64, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(gx_bn_got, np.float64), dx64, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(g_bn_got.scale.value, np.float64), dsc64, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(g_bn_got.bias.value, np.float64), dbi64, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(new_bn_got.mean.value, np.float64), 0.1 * mu64, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(new_bn_got.var.value, np.float64), 0.9 + 0.1 * var64, atol=1e-5, rtol=1e-5)

        # 3. Hyperball(Muon) & Hyperball(AdamW) 50-step norm preservation under FSDP & TP, plus AdamW step=10M and b1=0/b2=0.
        for r_hb in (jm.FSDP, jm.TP):
            with jm.rules(r_hb):
                for make_rule in (lambda: jm.Hyperball(jm.Muon(jm.constant(0.05), wrt=jm.Param)), lambda: jm.Hyperball(jm.AdamW(jm.constant(0.05), wd=0.0, wrt=jm.Param))):
                    lin_hb = jm.Linear(8, 8, jax.random.key(21), axes=("embed", "mlp"), bias=False)
                    opt_hb = jm.Optimizer(lin_hb, make_rule())
                    n0 = float(np.linalg.norm(np.asarray(jax.device_get(lin_hb.w.value), np.float64)))
                    g_seq = jax.reshard(jnp.asarray(rng.standard_normal((50, 8, 8)).astype(np.float32)), jax.P(None, *jm.spec(("mlp", "embed")).partitions))

                    @jax.jit
                    def run_50(opt_in: jm.Optimizer[jm.Linear]) -> tuple[jm.Optimizer[jm.Linear], jax.Array]:
                        def body(o: jm.Optimizer[jm.Linear], g_arr: jax.Array) -> tuple[jm.Optimizer[jm.Linear], jax.Array]:
                            o = o.update(o.model.replace(w=o.model.w.replace(value=g_arr)))
                            return o, jm.grad_norm(o.model.w.value)

                        return jax.lax.scan(body, opt_in, g_seq)

                    _, norms = jax.device_get(run_50(opt_hb))
                    assert float(np.max(np.abs(np.asarray(norms, np.float64) - n0)) / n0) < 1e-5

        with jm.rules(jm.FSDP):
            p_aw_np = rng.standard_normal((8, 8)).astype(np.float32)
            g_aw_np = rng.standard_normal((8, 8)).astype(np.float32)
            lin_aw = jm.Linear(8, 8, jax.random.key(22), axes=("embed", "mlp"), bias=False)
            lin_aw = lin_aw.replace(w=lin_aw.w.replace(value=jax.reshard(jnp.asarray(p_aw_np), jm.spec(("mlp", "embed")))))
            g_aw = lin_aw.replace(w=lin_aw.w.replace(value=jax.reshard(jnp.asarray(g_aw_np), jm.spec(("mlp", "embed")))))
            opt_10m = jm.Optimizer(lin_aw, jm.AdamW(jm.constant(1e-2), wd=0.1, wrt=jm.Param)).replace(step=jnp.int32(10_000_000))
            p_10m = np.asarray(jax.device_get(jax.jit(lambda o, g: o.update(g))(opt_10m, g_aw).model.w.value), np.float64)
            assert np.isfinite(p_10m).all()
            m10, v10 = 0.1 * g_aw_np.astype(np.float64), 0.001 * g_aw_np.astype(np.float64) ** 2
            np.testing.assert_allclose(p_10m, p_aw_np.astype(np.float64) - 1e-2 * (m10 / (np.sqrt(v10) + 1e-8) + 0.1 * p_aw_np.astype(np.float64)), atol=1e-5, rtol=1e-5)
            for b1, b2 in ((0.0, 0.999), (0.9, 0.0), (0.0, 0.0)):
                opt_b = jm.Optimizer(lin_aw, jm.AdamW(jm.constant(1e-2), b1=b1, b2=b2, wd=0.05, wrt=jm.Param))
                got_b = np.asarray(jax.device_get(jax.jit(lambda o, g: o.update(g))(opt_b, g_aw).model.w.value), np.float64)
                mb, vb = (1.0 - b1) * g_aw_np.astype(np.float64), (1.0 - b2) * g_aw_np.astype(np.float64) ** 2
                mhat, vhat = mb / (1.0 - b1), vb / (1.0 - b2)
                want_b = p_aw_np.astype(np.float64) - 1e-2 * (mhat / (np.sqrt(vhat) + 1e-8) + 0.05 * p_aw_np.astype(np.float64))
                np.testing.assert_allclose(got_b, want_b, atol=1e-5, rtol=1e-5)

        # 4. Extreme logits (±1e6, 3-way exact tie [1e4, 1e4, 1e4, 0], z_loss=1e-4) in softmax_loss / cross_entropy / sigmoid_cross_entropy.
        z_ext_np = np.array(
            [
                [1e6, -1e6, 0.0, -1e6],
                [1e4, 1e4, 1e4, 0.0],
                [-1e6, -1e6 + 1.0, -1e6 + 2.0, -1e6 + 3.0],
                [1e4, 1e4, 1e4, 1e4],
            ],
            dtype=np.float32,
        )
        y_ext_np = np.array([0, 1, 3, 2], dtype=np.int32)
        z64 = z_ext_np.astype(np.float64)
        zm64 = z64.max(axis=-1, keepdims=True)
        lse64 = np.log(np.exp(z64 - zm64).sum(axis=-1)) + zm64[:, 0]
        p64 = np.exp(z64 - lse64[:, None])
        oh64 = np.eye(4, dtype=np.float64)[y_ext_np]
        loss_ce64 = float(np.mean(lse64 - z64[np.arange(4), y_ext_np] + 1e-4 * lse64**2))
        grad_ce64 = ((1.0 + 2e-4 * lse64[:, None]) * p64 - oh64) / 4.0
        z_sig_np = np.array([[1e6, -1e6, 0.0, 20.0], [-20.0, 1e6, -1e6, 0.5], [1e4, -1e4, 1.0, -1.0], [0.0, 1e6, -1e6, 5.0]], dtype=np.float32)
        y_sig_np = np.array([[1.0, 0.0, 0.5, 1.0], [0.0, 0.0, 1.0, 0.25], [1.0, 1.0, 0.0, 0.0], [0.5, 1.0, 0.0, 1.0]], dtype=np.float32)
        zs64, ys64 = z_sig_np.astype(np.float64), y_sig_np.astype(np.float64)
        loss_sig64 = float(np.mean(np.sum(np.maximum(zs64, 0.0) - zs64 * ys64 + np.log1p(np.exp(-np.abs(zs64))), axis=-1)))
        exp_neg = np.exp(-np.abs(zs64))
        sig_p64 = np.where(zs64 >= 0.0, 1.0 / (1.0 + exp_neg), exp_neg / (1.0 + exp_neg))
        grad_sig64 = (sig_p64 - ys64) / 4.0
        for r_l9 in (jm.FSDP, jm.TP_VOCAB):
            with jm.rules(r_l9):
                z_sp = jm.spec(("activation_batch", "activation_vocab"), shape=z_ext_np.shape)
                z_ext = jax.reshard(jnp.asarray(z_ext_np), z_sp)
                y_ext = jax.reshard(jnp.asarray(y_ext_np), jm.spec(("activation_batch",), shape=y_ext_np.shape))
                l_sl, g_sl = jax.device_get(jax.jit(lambda z, y: losses.softmax_loss(z, jax.nn.one_hot(y, 4, dtype=jnp.bool_, out_sharding=z_sp), 1e-4))(z_ext, y_ext))
                np.testing.assert_allclose(np.asarray(l_sl, np.float64).mean(), loss_ce64, rtol=1e-5, atol=1e-5)
                np.testing.assert_allclose(np.asarray(g_sl, np.float64) / 4.0, grad_ce64, rtol=1e-5, atol=1e-5)
                l_ce, g_ce = jax.device_get(jax.jit(jax.value_and_grad(lambda z: jm.cross_entropy(z, y_ext, z_loss=1e-4)))(z_ext))
                np.testing.assert_allclose(float(l_ce), loss_ce64, rtol=1e-5, atol=1e-5)
                np.testing.assert_allclose(np.asarray(g_ce, np.float64), grad_ce64, rtol=1e-5, atol=1e-5)
                z_sig = jax.reshard(jnp.asarray(z_sig_np), z_sp)
                y_sig = jax.reshard(jnp.asarray(y_sig_np), z_sp)
                l_sg, g_sg = jax.device_get(jax.jit(jax.value_and_grad(lambda z: jm.sigmoid_cross_entropy(z, y_sig)))(z_sig))
                np.testing.assert_allclose(float(l_sg), loss_sig64, rtol=1e-5, atol=1e-5)
                np.testing.assert_allclose(np.asarray(g_sg, np.float64), grad_sig64, rtol=1e-5, atol=1e-5)

        # 5. Xla & Splash(interpret=True) fwd + bwd (dq, dk, dv) vs float64 NumPy on GQA + segment_ids + scale=0.25.
        q_a_np = rng.standard_normal((2, 4, 128, 8)).astype(np.float32)
        k_a_np = rng.standard_normal((2, 2, 128, 8)).astype(np.float32)
        v_a_np = rng.standard_normal((2, 2, 128, 8)).astype(np.float32)
        do_np = rng.standard_normal((2, 4, 128, 8)).astype(np.float32)
        seg_np = np.broadcast_to(np.concatenate([np.zeros(64, np.int32), np.ones(64, np.int32)]), (2, 128)).copy()
        q64, k64, v64, do64 = q_a_np.astype(np.float64), k_a_np.astype(np.float64), v_a_np.astype(np.float64), do_np.astype(np.float64)
        k64_rep, v64_rep = np.repeat(k64, 2, axis=1), np.repeat(v64, 2, axis=1)
        s_mask = seg_np[:, None, :, None] == seg_np[:, None, None, :]
        scores64 = np.where(s_mask, np.einsum("bhqd,bhkd->bhqk", q64, k64_rep) * 0.25, -np.inf)
        probs64 = np.exp(scores64 - scores64.max(axis=-1, keepdims=True))
        probs64 /= probs64.sum(axis=-1, keepdims=True)
        out_a64 = np.einsum("bhqk,bhkd->bhqd", probs64, v64_rep)
        dv64_rep = np.einsum("bhqk,bhqd->bhkd", probs64, do64)
        dp64 = np.einsum("bhqd,bhkd->bhqk", do64, v64_rep)
        ds64 = probs64 * (dp64 - (dp64 * probs64).sum(axis=-1, keepdims=True)) * 0.25
        dq64 = np.einsum("bhqk,bhkd->bhqd", ds64, k64_rep)
        dk64 = np.einsum("bhqk,bhqd->bhkd", ds64, q64).reshape(2, 2, 2, 128, 8).sum(axis=2)
        dv64 = dv64_rep.reshape(2, 2, 2, 128, 8).sum(axis=2)
        with jm.rules(jm.FSDP):
            q_j = jax.reshard(jnp.asarray(q_a_np), jax.P("fsdp", None, None, None))
            k_j = jax.reshard(jnp.asarray(k_a_np), jax.P("fsdp", None, None, None))
            v_j = jax.reshard(jnp.asarray(v_a_np), jax.P("fsdp", None, None, None))
            do_j = jax.reshard(jnp.asarray(do_np), jax.P("fsdp", None, None, None))
            seg_j = jax.reshard(jnp.asarray(seg_np), jax.P("fsdp", None))
            for impl_k in (jm.attention.Xla(), jm.attention.Splash(interpret=True)):
                bhtk = impl_k.layout == "bhtk"
                q_in = q_j if bhtk else jnp.swapaxes(q_j, 1, 2)
                k_in = k_j if bhtk else jnp.swapaxes(k_j, 1, 2)
                v_in = v_j if bhtk else jnp.swapaxes(v_j, 1, 2)
                do_in = do_j if bhtk else jnp.swapaxes(do_j, 1, 2)

                @jax.jit
                def run_kern(qq: jax.Array, kk: jax.Array, vv: jax.Array, dd: jax.Array, ss: jax.Array) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
                    def fwd(a: jax.Array, b: jax.Array, c: jax.Array) -> tuple[jax.Array, jax.Array]:
                        fn = jax.shard_map(
                            lambda aq, ak, av, s: impl_k(aq, ak, av, None, (s, s), is_causal=False, scale=0.25),
                            out_specs=jax.P("fsdp", None, None, None),
                            check_vma=isinstance(impl_k, jm.attention.Xla),
                        )
                        out_k = fn(a, b, c, ss)
                        return jnp.sum(out_k * dd), out_k

                    (_, out_k), grads_k = jax.value_and_grad(fwd, (0, 1, 2), has_aux=True)(qq, kk, vv)
                    return out_k, grads_k

                out_k, (dq_k, dk_k, dv_k) = jax.device_get(run_kern(q_in, k_in, v_in, do_in, seg_j))
                if not bhtk:
                    out_k, dq_k, dk_k, dv_k = (np.swapaxes(a, 1, 2) for a in (out_k, dq_k, dk_k, dv_k))
                np.testing.assert_allclose(np.asarray(out_k, np.float64), out_a64, atol=1e-4, rtol=1e-4)
                np.testing.assert_allclose(np.asarray(dq_k, np.float64), dq64, atol=1e-4, rtol=1e-4)
                np.testing.assert_allclose(np.asarray(dk_k, np.float64), dk64, atol=1e-4, rtol=1e-4)
                np.testing.assert_allclose(np.asarray(dv_k, np.float64), dv64, atol=1e-4, rtol=1e-4)

        # 6. accumulate(steps=4) microbatches reshape/swapaxes emits 0 collectives under FSDP & TP_VOCAB.
        for r_acc in (jm.FSDP, jm.TP_VOCAB):
            with jm.rules(r_acc):
                b_acc = jax.reshard(jnp.ones((8, 16), jnp.float32), jm.spec(("activation_batch", None), shape=(8, 16)))
                hlo_acc = str(jax.jit(jm.accumulate(lambda _, b: b, 4)).lower(None, b_acc).compile().as_text())
                for coll in ("all-reduce(", "all-gather(", "all-to-all(", "reduce-scatter("):
                    assert coll not in hlo_acc, f"unexpected {coll} in accumulate microbatches"

        # 7. Stacked(..., remat=policy) accepts callable jax.checkpoint_policies matching remat=None in fwd+bwd under FSDP & TP.
        def mk_block(k: jax.Array) -> jm.MLP:
            return jm.MLP(16, 32, k, gated=True)

        x_rp_np = rng.standard_normal((4, 8, 16)).astype(np.float32)
        for r_pol in (jm.FSDP, jm.TP):
            with jm.rules(r_pol):
                x_rp = jax.reshard(jnp.asarray(x_rp_np), jm.spec(("activation_batch", "activation_length", "activation_embed"), shape=x_rp_np.shape))
                base_st = jm.Stacked(mk_block, 2, jax.random.key(30), remat=None)
                v_base, (gm_base, gx_base) = jax.device_get(jax.jit(jax.value_and_grad(lambda m, a: jnp.mean(m(a) ** 2), (0, 1)))(base_st, x_rp))
                for pol in (jax.checkpoint_policies.dots_with_no_batch_dims_saveable, jax.checkpoint_policies.nothing_saveable):
                    pol_st = jm.Stacked(mk_block, 2, jax.random.key(30), remat=pol)
                    v_pol, (gm_pol, gx_pol) = jax.device_get(jax.jit(jax.value_and_grad(lambda m, a: jnp.mean(m(a) ** 2), (0, 1)))(pol_st, x_rp))
                    np.testing.assert_allclose(float(v_pol), float(v_base), rtol=1e-5, atol=1e-5)
                    np.testing.assert_allclose(np.asarray(gx_pol), np.asarray(gx_base), rtol=1e-5, atol=1e-5)
                    for a_g, b_g in zip(jax.tree.leaves(gm_pol), jax.tree.leaves(gm_base), strict=True):
                        np.testing.assert_allclose(np.asarray(a_g), np.asarray(b_g), rtol=1e-5, atol=1e-5)


@cpu4
def test_sliding_window_multi_axis_rope_and_stacked_from_layers() -> None:
    """Verify sliding-window Xla/Splash attention, tuple segment_ids in self-attention, 2D/3D RoPE, and Stacked.from_layers."""
    rng = np.random.default_rng(101)

    # 1. Xla & Splash sliding window_size validation and float64 fwd+bwd parity.
    for bad_ws in ((-1, 0), (0, -1)):
        with pytest.raises(ValueError, match="window_size"):
            jm.attention.Xla(window_size=bad_ws)
        with pytest.raises(ValueError, match="window_size"):
            jm.attention.Splash(window_size=bad_ws, interpret=True)

    def ref_window_attn(
        q64: np.ndarray,
        k64: np.ndarray,
        v64: np.ndarray,
        do64: np.ndarray,
        window_size: tuple[int | None, int | None] | None,
        is_causal: bool,
        segs: tuple[np.ndarray, np.ndarray] | None,
        scale: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        b, h, q_len, d = q64.shape
        kv_h, kv_len = k64.shape[1], k64.shape[2]
        rep = h // kv_h
        kr, vr = np.repeat(k64, rep, axis=1), np.repeat(v64, rep, axis=1)
        qi, ki = np.arange(q_len)[:, None], np.arange(kv_len)[None, :]
        mask = np.ones((b, 1, q_len, kv_len), dtype=bool)
        if is_causal:
            mask &= qi >= ki
        if window_size is not None:
            left, right = window_size
            if left is not None:
                mask &= (qi - ki) <= left
            if right is not None:
                mask &= (ki - qi) <= right
        if segs is not None:
            mask &= segs[0][:, None, :, None] == segs[1][:, None, None, :]
        scores = np.where(mask, np.einsum("bhqd,bhkd->bhqk", q64, kr) * scale, -np.inf)
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        out = np.einsum("bhqk,bhkd->bhqd", probs, vr)
        dv_r = np.einsum("bhqk,bhqd->bhkd", probs, do64)
        dp = np.einsum("bhqd,bhkd->bhqk", do64, vr)
        ds = probs * (dp - (dp * probs).sum(axis=-1, keepdims=True)) * scale
        dq = np.einsum("bhqk,bhkd->bhqd", ds, kr)
        dk = np.einsum("bhqk,bhqd->bhkd", ds, q64).reshape(b, kv_h, rep, kv_len, d).sum(axis=2)
        dv = dv_r.reshape(b, kv_h, rep, kv_len, d).sum(axis=2)
        return out, dq, dk, dv

    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(jm.FSDP):
        cases: list[tuple[tuple[int | None, int | None] | None, bool, int, int, int, bool, Any, float]] = [
            ((32, 0), True, 2, 128, 128, False, jnp.float32, 1e-4),
            ((32, 32), False, 1, 128, 128, False, jnp.float32, 1e-4),
            ((32, 16), True, 2, 128, 128, True, jnp.float32, 1e-4),
            ((32, None), False, 2, 128, 128, False, jnp.float32, 1e-4),
            ((None, 32), False, 2, 128, 128, False, jnp.float32, 1e-4),
            ((None, None), False, 2, 128, 128, False, jnp.float32, 1e-4),
            ((32, 32), False, 2, 128, 256, False, jnp.float32, 1e-4),
            ((32, 0), True, 2, 128, 128, True, jnp.bfloat16, 2e-2),
        ]
        for ws, causal, kv_h, q_len, kv_len, use_seg, dt, tol in cases:
            q_np = rng.standard_normal((2, 4, q_len, 8)).astype(np.float32)
            k_np = rng.standard_normal((2, kv_h, kv_len, 8)).astype(np.float32)
            v_np = rng.standard_normal((2, kv_h, kv_len, 8)).astype(np.float32)
            do_np = rng.standard_normal((2, 4, q_len, 8)).astype(np.float32)
            q_j = jax.reshard(jnp.asarray(q_np, dt), jax.P("fsdp", None, None, None))
            k_j = jax.reshard(jnp.asarray(k_np, dt), jax.P("fsdp", None, None, None))
            v_j = jax.reshard(jnp.asarray(v_np, dt), jax.P("fsdp", None, None, None))
            do_j = jax.reshard(jnp.asarray(do_np, dt), jax.P("fsdp", None, None, None))
            segs_np: tuple[np.ndarray, np.ndarray] | None = None
            segs_j: tuple[jax.Array, jax.Array] | None = None
            if use_seg:
                qs_np = np.broadcast_to(np.concatenate([np.zeros(64, np.int32), np.ones(q_len - 64, np.int32)]), (2, q_len)).copy()
                ks_np = np.broadcast_to(np.concatenate([np.zeros(64, np.int32), np.ones(kv_len - 64, np.int32)]), (2, kv_len)).copy()
                segs_np = (qs_np, ks_np)
                segs_j = (jax.reshard(jnp.asarray(qs_np), jax.P("fsdp", None)), jax.reshard(jnp.asarray(ks_np), jax.P("fsdp", None)))
            out_r, dq_r, dk_r, dv_r = ref_window_attn(
                np.asarray(jax.device_get(q_j), np.float64),
                np.asarray(jax.device_get(k_j), np.float64),
                np.asarray(jax.device_get(v_j), np.float64),
                np.asarray(jax.device_get(do_j), np.float64),
                ws,
                causal,
                segs_np,
                0.25,
            )
            for impl in (jm.attention.Xla(window_size=ws), jm.attention.Splash(window_size=ws, interpret=True)):
                bhtk = impl.layout == "bhtk"
                qi, ki, vi, doi = (q_j, k_j, v_j, do_j) if bhtk else (jnp.swapaxes(a, 1, 2) for a in (q_j, k_j, v_j, do_j))

                @jax.jit
                def run_ws(qq: jax.Array, kk: jax.Array, vv: jax.Array, dd: jax.Array, ss: Any) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
                    def fwd(a: jax.Array, b: jax.Array, c: jax.Array) -> tuple[jax.Array, jax.Array]:
                        fn = jax.shard_map(
                            lambda aq, ak, av, s: impl(aq, ak, av, None, s, is_causal=causal, scale=0.25),
                            out_specs=jax.P("fsdp", None, None, None),
                            check_vma=isinstance(impl, jm.attention.Xla),
                        )
                        out_w = fn(a, b, c, ss)
                        return jnp.sum(out_w.astype(jnp.float32) * dd.astype(jnp.float32)), out_w

                    (_, out_w), grads_w = jax.value_and_grad(fwd, (0, 1, 2), has_aux=True)(qq, kk, vv)
                    return out_w, grads_w

                out_w, (dq_w, dk_w, dv_w) = jax.device_get(run_ws(qi, ki, vi, doi, segs_j))
                if not bhtk:
                    out_w, dq_w, dk_w, dv_w = (np.swapaxes(a, 1, 2) for a in (out_w, dq_w, dk_w, dv_w))
                np.testing.assert_allclose(np.asarray(out_w, np.float64), out_r, rtol=tol, atol=tol)
                np.testing.assert_allclose(np.asarray(dq_w, np.float64), dq_r, rtol=tol, atol=tol)
                np.testing.assert_allclose(np.asarray(dk_w, np.float64), dk_r, rtol=tol, atol=tol)
                np.testing.assert_allclose(np.asarray(dv_w, np.float64), dv_r, rtol=tol, atol=tol)

        # 2. Unified Attention.__call__ self/cross parity, single-rope cross-attention, and validation guards under FSDP & TP.
        for r_seg in (jm.FSDP, jm.TP):
            with jm.rules(r_seg):
                attn_s = jm.Attention(16, jax.random.key(3), heads=4, kv_heads=2, head_dim=4)
                x_s = jax.reshard(jnp.asarray(rng.standard_normal((4, 8, 16)).astype(np.float32)), jm.sharding.activation_spec(3, "activation_embed"))
                q_sg = jax.reshard(jnp.array([[0, 0, 0, 0, 1, 1, 1, 1]] * 4, jnp.int32), jm.spec(("activation_batch", "activation_length")))
                kv_sg = jax.reshard(jnp.array([[0, 0, 1, 1, 1, 1, 2, 2]] * 4, jnp.int32), jm.spec(("activation_batch", "activation_length")))
                rp_s = jm.rope_tables(8, 4)
                v_self, g_self = jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.mean(m(x_s, segment_ids=(q_sg, kv_sg), is_causal=False, rope=rp_s) ** 2)))(attn_s))
                v_cr, g_cr = jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.mean(m(x_s, x_s, segment_ids=(q_sg, kv_sg), is_causal=False, rope=rp_s) ** 2)))(attn_s))
                np.testing.assert_allclose(float(v_self), float(v_cr), rtol=1e-5, atol=1e-5)
                for a_s, b_s in zip(jax.tree.leaves(g_self), jax.tree.leaves(g_cr), strict=True):
                    np.testing.assert_allclose(np.asarray(a_s), np.asarray(b_s), rtol=1e-5, atol=1e-5)
                with pytest.raises(ValueError, match="pass k when passing v"):
                    attn_s(x_s, v=x_s, is_causal=False)
                with pytest.raises(ValueError, match="segment_ids tuple"):
                    attn_s(x_s, x_s[:, :4], segment_ids=q_sg, is_causal=False)

        # 3. Multi-axis 2D & 3D rope_tables + apply_rope (batched & unbatched, bthk & bhtk) + validation.
        y_pos = jnp.repeat(jnp.arange(4, dtype=jnp.int32), 4)
        x_pos = jnp.tile(jnp.arange(4, dtype=jnp.int32), 4)
        t_pos = jnp.repeat(jnp.arange(2, dtype=jnp.int32), 8)
        r2d = jm.rope_tables((y_pos, x_pos), 16)
        ry, rx = jm.rope_tables(y_pos, 8), jm.rope_tables(x_pos, 8)
        np.testing.assert_allclose(np.asarray(r2d[0]), np.concatenate([np.asarray(ry[0]), np.asarray(rx[0])], axis=-1), atol=1e-6)
        np.testing.assert_allclose(np.asarray(r2d[1]), np.concatenate([np.asarray(ry[1]), np.asarray(rx[1])], axis=-1), atol=1e-6)
        r3d = jm.rope_tables((t_pos, y_pos, x_pos), 24)
        rt = jm.rope_tables(t_pos, 8)
        np.testing.assert_allclose(np.asarray(r3d[0]), np.concatenate([np.asarray(rt[0]), np.asarray(ry[0]), np.asarray(rx[0])], axis=-1), atol=1e-6)
        r2d_b = jm.rope_tables((jnp.broadcast_to(y_pos, (4, 16)), jnp.broadcast_to(x_pos, (4, 16))), 16)
        for layout in ("bthk", "bhtk"):
            shape_r = (4, 16, 4, 16) if layout == "bthk" else (4, 4, 16, 16)
            xr = jnp.asarray(rng.standard_normal(shape_r).astype(np.float32), out_sharding=jax.P())
            np.testing.assert_allclose(np.asarray(jm.apply_rope(xr, r2d, layout)), np.asarray(jm.apply_rope(xr, r2d_b, layout)), atol=1e-6)
        with pytest.raises(ValueError, match="positive and even"):
            jm.rope_tables((), 16)
        with pytest.raises(ValueError, match="positive and even"):
            jm.rope_tables((y_pos, x_pos), 14)

    # 4. Stacked.from_layers parity, sharded 'layers', nested Stacked, Muon/Hyperball, Checkpoints, and validation.
    def same_specs(tree: Any) -> bool:
        return jax.tree.leaves(jax.tree.map(lambda a: jax.typeof(a).sharding.spec, tree)) == jax.tree.leaves(jm.specs(tree))

    def mk_mlp(k: jax.Array) -> jm.MLP:
        return jm.MLP(16, 32, k, gated=True)

    for r_fl, msh_fl in (
        (jm.FSDP | {"layers": "fsdp"}, mesh((1, 2, 2), ("data", "fsdp", "tp"))),
        (jm.TP | {"layers": "fsdp"}, mesh((1, 2, 2), ("data", "fsdp", "tp"))),
        (jm.FSDP | {"layers": "data"}, mesh((2, 2), ("data", "fsdp"))),
    ):
        with jax.set_mesh(msh_fl), jm.rules(r_fl), tempfile.TemporaryDirectory() as d:
            st_init = jax.jit(lambda: jm.Stacked(mk_mlp, 4, jax.random.key(0), remat=("weights",)))()
            raw_l = jax.jit(lambda: jax.lax.map(mk_mlp, jax.random.split(jax.random.key(0), 4)))()
            st_fl = jax.jit(lambda: jm.Stacked.from_layers(raw_l, 4, remat=("weights",)))()
            assert same_specs(st_fl)
            x_fl = jnp.ones((4, 8, 16), out_sharding=jm.sharding.activation_spec(3, "activation_embed"))
            v0, g0 = jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(x_fl))))(st_init))
            v1, g1 = jax.device_get(jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(x_fl))))(st_fl))
            np.testing.assert_allclose(float(v1), float(v0), rtol=1e-5, atol=1e-5)
            for a_f, b_f in zip(jax.tree.leaves(g1), jax.tree.leaves(g0), strict=True):
                np.testing.assert_allclose(np.asarray(a_f), np.asarray(b_f), rtol=1e-5, atol=1e-5)
            _, g_dev = jax.jit(jax.value_and_grad(lambda m: jnp.sum(m(x_fl))))(st_fl)
            opt_fl = jm.Optimizer(st_fl, jm.Hyperball(jm.Muon(jm.constant(1e-2), wrt=".*/w")), jm.Hyperball(jm.AdamW(jm.constant(1e-2), wrt=jm.Param)))
            opt_fl2 = jax.jit(lambda o, g: o.update(g))(opt_fl, g_dev)
            assert same_specs(opt_fl2.model)
            with jm.Checkpoints(pathlib.Path(d) / "fl", every=1) as ck_fl:
                ck_fl.save(1, opt_fl2, force=True)
                assert same_specs(ck_fl.load(opt_fl2, step=1).model)
            inner_l = jax.jit(lambda: jax.lax.map(lambda k: jm.Stacked.from_layers(jax.lax.map(mk_mlp, jax.random.split(k, 2)), 2), jax.random.split(jax.random.key(1), 4)))()
            nested_l = jax.jit(lambda: jm.Stacked.from_layers(inner_l, 4))()
            assert same_specs(nested_l) and np.isfinite(float(jax.device_get(jax.jit(lambda m: jnp.sum(m(x_fl)))(nested_l))))
            with pytest.raises(ValueError, match="need n >= 1"):
                jm.Stacked.from_layers(raw_l, 0)
            with pytest.raises(ValueError, match="need n >= 1"):
                jm.Stacked.from_layers(raw_l, 4, unroll=0)


@cpu4
def test_frontier_attention_gqa_and_partial_rope() -> None:
    """Verify GQA under tp > kv_heads (Xla & Splash), Attention defaults & custom scale, partial RoPE, and per-axis theta."""
    rng = np.random.default_rng(73)

    # 1. GQA under tp > kv_heads (heads=8, kv_heads=2, tp=4): exact fwd+bwd parity vs 1-device ref for Xla & Splash(interpret=True).
    dim_g, heads_g, kvh_g = 32, 8, 2
    for impl_g, seq_g, hd_g, tol in [
        (jm.attention.Xla(), 16, 4, 1e-4),
        (jm.attention.Splash(interpret=True), 128, 128, 5e-3),
    ]:
        d_in = heads_g * hd_g if hd_g > 4 else dim_g
        x_np = rng.standard_normal((2, seq_g, d_in)).astype(np.float32) * 0.2
        w_np = rng.standard_normal((2, seq_g, d_in)).astype(np.float32) * 0.2
        with jax.set_mesh(mesh((1, 1, 1), ("data", "fsdp", "tp"))), jm.rules(jm.REPLICATED):
            a_ref = jax.jit(functools.partial(jm.Attention, d_in, jax.random.key(0), heads=heads_g, kv_heads=kvh_g, head_dim=hd_g, qk_norm=True, bias=True, impl=jm.attention.Xla()))()
            rp_ref = jm.rope_tables(seq_g, hd_g)
            v_ref, (ga_ref, gx_ref) = jax.device_get(
                jax.jit(jax.value_and_grad(lambda a, xi: jnp.sum(a(xi, is_causal=True, rope=rp_ref) * jnp.asarray(w_np)), argnums=(0, 1)))(a_ref, jnp.asarray(x_np))
            )
        with jax.set_mesh(mesh((1, 1, 4), ("data", "fsdp", "tp"))), jm.rules(jm.TP):
            a_tp = jax.jit(functools.partial(jm.Attention, d_in, jax.random.key(0), heads=heads_g, kv_heads=kvh_g, head_dim=hd_g, qk_norm=True, bias=True, impl=impl_g))()
            rp_tp = jm.rope_tables(seq_g, hd_g)
            v_tp, (ga_tp, gx_tp) = jax.device_get(
                jax.jit(jax.value_and_grad(lambda a, xi: jnp.sum(a(xi, is_causal=True, rope=rp_tp) * jm.global_array(w_np)), argnums=(0, 1)))(a_tp, jm.global_array(x_np))
            )
        np.testing.assert_allclose(float(v_tp), float(v_ref), rtol=tol, atol=tol)
        np.testing.assert_allclose(np.asarray(gx_tp), np.asarray(gx_ref), rtol=tol, atol=tol)
        for got_g, want_g in zip(jax.tree.leaves(ga_tp), jax.tree.leaves(ga_ref), strict=True):
            np.testing.assert_allclose(np.asarray(got_g), np.asarray(want_g), rtol=tol, atol=tol)

    # Non-dividing kv_heads vs tp raises ValueError (heads=12, kv_heads=6, tp=4).
    with jax.set_mesh(mesh((1, 1, 4), ("data", "fsdp", "tp"))), jm.rules(jm.TP):
        a_bad = jm.Attention(48, jax.random.key(1), heads=12, kv_heads=6, head_dim=4)
        x_bad = jm.global_array(np.ones((2, 8, 48), np.float32))
        with pytest.raises(ValueError, match="must divide each other"):
            a_bad(x_bad, is_causal=True)

    # 2. Ergonomic defaults (kv_heads=None, head_dim=None) and custom scale (muP 1/head_dim) vs float64 ref.
    with jax.set_mesh(mesh((1, 4), ("data", "fsdp"))), jm.rules(jm.FSDP):
        a_def = jm.Attention(16, jax.random.key(2), heads=4)
        assert a_def.kv_heads == 4 and a_def.head_dim == 4 and np.isclose(a_def.scale, 0.5)
        with pytest.raises(ValueError, match="divisible by positive heads"):
            jm.Attention(15, jax.random.key(2), heads=4)
        a_mup = jm.Attention(16, jax.random.key(3), heads=4, scale=1.0 / 4.0)
        x_m = rng.standard_normal((4, 8, 16)).astype(np.float32)
        y_m = np.asarray(jax.device_get(jax.jit(lambda m, xi: m(xi, is_causal=False))(a_mup, jm.global_array(x_m))))
        a_host = jax.device_get(a_mup)
        q64 = (x_m.astype(np.float64) @ np.asarray(a_host.q.w.value, np.float64).T).reshape(4, 8, 4, 4)
        k64 = (x_m.astype(np.float64) @ np.asarray(a_host.k.w.value, np.float64).T).reshape(4, 8, 4, 4)
        v64 = (x_m.astype(np.float64) @ np.asarray(a_host.v.w.value, np.float64).T).reshape(4, 8, 4, 4)
        sc = np.einsum("bqhd,bkhd->bhqk", q64, k64) * 0.25
        sc = np.exp(sc - sc.max(axis=-1, keepdims=True))
        y_ref64 = (np.einsum("bhqk,bkhd->bqhd", sc / sc.sum(axis=-1, keepdims=True), v64).reshape(4, 8, 16)) @ np.asarray(a_host.out.w.value, np.float64).T
        np.testing.assert_allclose(y_m, y_ref64, rtol=1e-5, atol=1e-5)

        # 3. Partial RoPE (rotary_dim=8 on head_dim=16, bthk & bhtk) + per-axis theta=(10_000.0, 100.0).
        rp_part = jm.rope_tables(8, 8)
        for layout in ("bthk", "bhtk"):
            shape_p = (4, 8, 4, 16) if layout == "bthk" else (4, 4, 8, 16)
            xp_np = rng.standard_normal(shape_p).astype(np.float32)
            got_p = np.asarray(jax.device_get(jm.apply_rope(jnp.asarray(xp_np, out_sharding=jax.P()), rp_part, layout)))
            want_rot = np.asarray(jax.device_get(jm.apply_rope(jnp.asarray(xp_np[..., :8], out_sharding=jax.P()), rp_part, layout)))
            np.testing.assert_allclose(got_p[..., :8], want_rot, rtol=1e-6, atol=1e-6)
            np.testing.assert_array_equal(got_p[..., 8:], xp_np[..., 8:])
        with pytest.raises(ValueError, match="exceeds head_dim"):
            jm.apply_rope(jnp.ones((2, 8, 4, 4), out_sharding=jax.P()), rp_part)
        py, px = jnp.repeat(jnp.arange(4, dtype=jnp.int32), 2), jnp.tile(jnp.arange(2, dtype=jnp.int32), 4)
        r_multi = jm.rope_tables((py, px), 16, theta=(10_000.0, 100.0))
        r_y, r_x = jm.rope_tables(py, 8, theta=10_000.0), jm.rope_tables(px, 8, theta=100.0)
        np.testing.assert_allclose(np.asarray(r_multi[0]), np.concatenate([np.asarray(r_y[0]), np.asarray(r_x[0])], axis=-1), atol=1e-6)
        np.testing.assert_allclose(np.asarray(r_multi[1]), np.concatenate([np.asarray(r_y[1]), np.asarray(r_x[1])], axis=-1), atol=1e-6)
        with pytest.raises(ValueError, match="theta tuple length"):
            jm.rope_tables((py, px), 16, theta=(10_000.0,))


@cpu4
def test_sharded_layers_muon_zero_collectives_and_optim_guards() -> None:
    """Verify sharded-layers Muon packs inside shard_map with 0 reshards/collectives, plus fail-loud optim guards."""
    rng = np.random.default_rng(524)
    with jax.set_mesh(mesh((1,), ("fsdp",))), jm.rules(jm.REPLICATED):
        m_ref = jm.Stacked(lambda k: jm.MLP(32, 64, k, gated=True), 4, jax.random.key(0))
        g_host = jax.tree.map(lambda a: rng.standard_normal(a.shape).astype(np.float32) * 0.1, m_ref)
        opt_ref = jm.Optimizer(m_ref, jm.Muon(jm.constant(1e-2), wrt=jm.Param))
        opt_ref = jax.jit(lambda o, g: o.update(g))(opt_ref, jax.tree.map(jnp.asarray, g_host))
        ref_leaves = [np.asarray(x) for x in jax.tree.leaves(jax.device_get(opt_ref.model))]

    for shape, axes, rules, max_a2a in [
        ((4,), ("fsdp",), jm.FSDP | {"layers": "fsdp"}, 0),
        ((2, 2), ("data", "fsdp"), jm.FSDP | {"layers": "data"}, 2),
        ((2, 2), ("fsdp", "tp"), jm.TP | {"layers": "fsdp"}, 2),
    ]:
        with jax.set_mesh(mesh(shape, axes)), jm.rules(rules):
            m_sh = jax.reshard(jax.tree.map(lambda a: jnp.asarray(np.asarray(a)), jax.device_get(m_ref)), jm.specs(m_ref, rules))
            g_sh = jax.reshard(jax.tree.map(jnp.asarray, g_host), jm.specs(m_ref, rules))
            opt_sh = jm.Optimizer(m_sh, jm.Muon(jm.constant(1e-2), wrt=jm.Param))
            comp = jax.jit(lambda o, g: o.update(g)).lower(opt_sh, g_sh).compile()
            hlo = str(comp.as_text())
            assert hlo.count("collective-permute(") == 0 and hlo.count("all-gather(") == 0 and hlo.count("all-to-all(") <= max_a2a
            opt_out = comp(opt_sh, g_sh)
            for got, want in zip(jax.tree.leaves(jax.device_get(opt_out.model)), ref_leaves, strict=True):
                np.testing.assert_allclose(np.asarray(got), want, atol=1e-5, rtol=1e-5)

    with jax.set_mesh(mesh((1,), ("fsdp",))), jm.rules(jm.REPLICATED):
        lin = jm.Linear(4, 4, jax.random.key(1))
        g_lin = jax.tree.map(jnp.ones_like, lin)
        with pytest.raises(AssertionError):
            jm.Optimizer(lin, jm.SGD(jm.constant(1e-2), momentum=0.0, wd=-0.1, wrt=jm.Param)).update(g_lin)
        for bad_sched in [
            jm.linear(start=1.0, end=0.0, steps=-1),
            jm.warmup_cosine(peak=1.0, warmup=-1, steps=10),
            jm.warmup_cosine(peak=1.0, warmup=1, steps=-1),
            jm.wsd(peak=1.0, warmup=-1, steps=10, decay=2),
            jm.wsd(peak=1.0, warmup=1, steps=10, decay=-1),
        ]:
            with pytest.raises(AssertionError):
                bad_sched(0)
        for bad_call in [
            lambda: jm.newton_schulz(jnp.ones((4, 4)), steps=0),
            lambda: jm.newton_schulz(jnp.ones((4, 4)), steps=5, chunk=0),
            lambda: jm.Optimizer(lin, jm.AdamW(jm.constant(1e-2), b1=1.0, wrt=jm.Param)).update(g_lin),
            lambda: jm.Optimizer(lin, jm.AdamW(jm.constant(1e-2), eps=0.0, wrt=jm.Param)).update(g_lin),
            lambda: jm.Optimizer(lin, jm.Muon(jm.constant(1e-2), ns_steps=0, wrt=jm.Param)).update(g_lin),
            lambda: jm.Optimizer(lin, jm.Muon(jm.constant(1e-2), momentum=1.0, bias_correction=True, wrt=jm.Param)).update(g_lin),
        ]:
            with pytest.raises(AssertionError):
                bad_call()


@cpu4
def test_cross_topology_gqa_grouped_conv_and_layer_guards() -> None:
    """Verify Attention cross-topology GQA reloads, Conv groups < conv_out shards, and fast-fail layer guards."""
    rng = np.random.default_rng(530)
    x_np = rng.standard_normal((4, 16, 64)).astype(np.float32) * 0.2
    m_fsdp, m_tp2, m_tp4 = mesh((4,), ("fsdp",)), mesh((2, 2), ("fsdp", "tp")), mesh((1, 4), ("fsdp", "tp"))

    def attn_loss(m: Any, a: jax.Array) -> jax.Array:
        return jnp.sum(m(a, is_causal=True) ** 2)

    # 1. Attention FSDP -> TP4, TP2 -> TP4, TP4 -> TP2, Stacked FSDP -> TP4, and Splash FSDP -> TP4.
    with jax.set_mesh(m_fsdp), jm.rules(jm.FSDP):
        a_fsdp = jm.Attention(64, jax.random.key(0), heads=8, kv_heads=2, bias=True, qk_norm=True)
        xf = jax.reshard(jnp.asarray(x_np), jm.spec(("activation_batch", "activation_length", "activation_embed")))
        v_ref, g_ref = jax.device_get(jax.jit(jax.value_and_grad(attn_loss))(a_fsdp, xf))
        st_f = jm.Stacked(lambda k: jm.Attention(64, k, heads=8, kv_heads=2, bias=True, qk_norm=True), 2, jax.random.key(2))
        vst_ref, gst_ref = jax.device_get(jax.jit(jax.value_and_grad(attn_loss))(st_f, xf))
    with jax.set_mesh(m_tp2), jm.rules(jm.TP):
        a_t2_mid = jax.reshard(a_fsdp, jm.specs(a_fsdp, jm.TP))
    with jax.set_mesh(m_tp4), jm.rules(jm.TP):
        xt4 = jax.reshard(jnp.asarray(x_np), jm.spec(("activation_batch", "activation_length", "activation_embed")))
        for moved in (jax.reshard(a_fsdp, jm.specs(a_fsdp, jm.TP)), jax.reshard(a_t2_mid, jm.specs(a_t2_mid, jm.TP))):
            v_got, g_got = jax.device_get(jax.jit(jax.value_and_grad(attn_loss))(moved, xt4))
            np.testing.assert_allclose(float(v_got), float(v_ref), rtol=1e-4, atol=1e-4)
            for got_l, ref_l in zip(jax.tree.leaves(g_got), jax.tree.leaves(g_ref), strict=True):
                np.testing.assert_allclose(np.asarray(got_l), np.asarray(ref_l), rtol=1e-4, atol=1e-4)
        st_t4 = jax.reshard(st_f, jm.specs(st_f, jm.TP))
        vst_got, gst_got = jax.device_get(jax.jit(jax.value_and_grad(attn_loss))(st_t4, xt4))
        np.testing.assert_allclose(float(vst_got), float(vst_ref), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(np.asarray(gst_got.layers.k.w.value), np.asarray(gst_ref.layers.k.w.value), rtol=1e-4, atol=1e-4)
        a_t4_fresh = jm.Attention(64, jax.random.key(3), heads=8, kv_heads=2, bias=True, qk_norm=True)
    with jax.set_mesh(m_fsdp), jm.rules(jm.FSDP):
        a_f2 = jax.reshard(a_t4_fresh, jm.specs(a_t4_fresh, jm.FSDP))
        vf2, gf2 = jax.device_get(jax.jit(jax.value_and_grad(attn_loss))(a_f2, jax.reshard(jnp.asarray(x_np), jm.spec(("activation_batch", "activation_length", "activation_embed")))))
    with jax.set_mesh(m_tp2), jm.rules(jm.TP):
        a_t4_to_t2 = jax.reshard(a_t4_fresh, jm.specs(a_t4_fresh, jm.TP))
        v42, g42 = jax.device_get(jax.jit(jax.value_and_grad(attn_loss))(a_t4_to_t2, jax.reshard(jnp.asarray(x_np), jm.spec(("activation_batch", "activation_length", "activation_embed")))))
        np.testing.assert_allclose(float(v42), float(vf2), rtol=1e-4, atol=1e-4)
        for got_l, ref_l in zip(jax.tree.leaves(g42), jax.tree.leaves(gf2), strict=True):
            np.testing.assert_allclose(np.asarray(got_l), np.asarray(ref_l), rtol=1e-4, atol=1e-4)
    x_sp = rng.standard_normal((4, 128, 64)).astype(np.float32) * 0.2
    with jax.set_mesh(m_fsdp), jm.rules(jm.FSDP):
        a_sp = jm.Attention(64, jax.random.key(4), heads=8, kv_heads=2, impl=jm.attention.Splash(interpret=True))
        vsp_ref = float(jax.jit(attn_loss)(a_sp, jax.reshard(jnp.asarray(x_sp), jm.spec(("activation_batch", "activation_length", "activation_embed")))))
    with jax.set_mesh(m_tp4), jm.rules(jm.TP):
        a_sp_tp = jax.reshard(a_sp, jm.specs(a_sp, jm.TP))
        vsp_got = float(jax.jit(attn_loss)(a_sp_tp, jax.reshard(jnp.asarray(x_sp), jm.spec(("activation_batch", "activation_length", "activation_embed")))))
        np.testing.assert_allclose(vsp_got, vsp_ref, rtol=1e-3, atol=1e-3)

    # 2. Conv groups=2 < tp=4 (cin=8 & cin=6) fwd+bwd parity vs 1-device + groups=3 ValueError.
    rules_conv = jm.TP | {"conv_out": "tp", "activation_conv_out": "tp"}
    for cin, cout in ((8, 16), (6, 8)):
        cx_np = rng.standard_normal((2, 6, 6, cin)).astype(np.float32) * 0.2
        with jax.set_mesh(mesh((1,), ("fsdp",))), jm.rules(jm.REPLICATED):
            c_ref = jm.Conv(cin, cout, (3, 3), jax.random.key(5), groups=2, stride=(2, 1), padding=((1, 1), (0, 2)))
            vc_ref, gc_ref = jax.device_get(jax.jit(jax.value_and_grad(lambda m, a: jnp.sum(m(a) ** 2)))(c_ref, jnp.asarray(cx_np)))
            w_host, b_host = np.asarray(jax.device_get(c_ref.w.value)), np.asarray(jax.device_get(c_ref.b.value)) if c_ref.b is not None else None
        with jax.set_mesh(m_tp4), jm.rules(rules_conv):
            c_tp = jm.Conv(cin, cout, (3, 3), jax.random.key(5), groups=2, stride=(2, 1), padding=((1, 1), (0, 2)))
            assert c_tp.b is not None and b_host is not None
            c_tp = c_tp.replace(w=c_tp.w.replace(value=jax.reshard(jnp.asarray(w_host), jm.specs(c_tp.w.value))), b=c_tp.b.replace(value=jax.reshard(jnp.asarray(b_host), jm.specs(c_tp.b.value))))
            vc_tp, gc_tp = jax.device_get(jax.jit(jax.value_and_grad(lambda m, a: jnp.sum(m(a) ** 2)))(c_tp, jax.reshard(jnp.asarray(cx_np), jm.spec(("activation_batch", None, None, None)))))
            np.testing.assert_allclose(float(vc_tp), float(vc_ref), rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(np.asarray(gc_tp.w.value), np.asarray(gc_ref.w.value), rtol=1e-4, atol=1e-4)
            assert gc_tp.b is not None and gc_ref.b is not None
            np.testing.assert_allclose(np.asarray(gc_tp.b.value), np.asarray(gc_ref.b.value), rtol=1e-4, atol=1e-4)
    with jax.set_mesh(m_tp4), jm.rules(rules_conv):
        c_bad = jm.Conv(6, 12, (3, 3), jax.random.key(6), groups=3)
        with pytest.raises(ValueError, match="must divide each other"):
            c_bad(jax.reshard(jnp.ones((2, 4, 4, 6)), jm.spec(("activation_batch", None, None, None))))

    # 3. Fast-fail validation guards (rope_tables, apply_rope, Conv, Stacked unroll=0).
    with jax.set_mesh(mesh((1,), ("fsdp",))), jm.rules(jm.REPLICATED):
        for bad_val in [
            lambda: jm.rope_tables(-4, 8),
            lambda: jm.rope_tables(4, 8, theta=0.0),
            lambda: jm.rope_tables(4, 8, theta=-10.0),
            lambda: jm.rope_tables(4, 8, theta=float("nan")),
            lambda: jm.Conv(4, 8, (3, 3), jax.random.key(0), stride=(1,)),
            lambda: jm.Conv(4, 8, (3, 3), jax.random.key(0), stride=0),
            lambda: jm.Conv(4, 8, (0, 3), jax.random.key(0)),
        ]:
            with pytest.raises(ValueError):
                bad_val()
        for bad_rope in [(jnp.ones((4,)), jnp.ones((4,))), (jnp.ones((4, 4)), jnp.ones((4, 2)))]:
            with pytest.raises(AssertionError):
                jm.apply_rope(jnp.ones((1, 4, 2, 8)), bad_rope)
        calls = 0

        def counting_make(k: jax.Array) -> jm.Linear:
            nonlocal calls
            calls += 1
            return jm.Linear(4, 4, k)

        with pytest.raises(ValueError, match="need n >= 1"):
            jm.Stacked(counting_make, 4, jax.random.key(0), unroll=0)
        assert calls == 0


@cpu4
def test_losses_reduced_bf16_exclude_and_edge_cases() -> None:
    """Verify reduced/unreduced loss inputs, bf16 direct softmax/sigmoid float32 output, exclude shape guard, and edge cases."""
    rng = np.random.default_rng(527)
    with jax.set_mesh(mesh((2, 2), ("fsdp", "tp"))), jm.rules(jm.TP_VOCAB):
        x_np = rng.standard_normal((4, 6, 16)).astype(np.float32) * 0.2
        w_np = rng.standard_normal((32, 16)).astype(np.float32) * 0.2
        y_np = rng.integers(0, 32, (4, 6), dtype=np.int32)
        x_plain = jax.reshard(jnp.asarray(x_np), jax.P("fsdp", None, None))
        w_sh = jax.reshard(jnp.asarray(w_np), jax.P(("tp", "fsdp"), None))
        y_sh = jax.reshard(jnp.asarray(y_np), jax.P("fsdp", None))
        logits_plain = jax.reshard(jnp.asarray(x_np @ w_np.T), jax.P("fsdp", None, "tp"))

        v_ce0, g_ce0 = jax.jit(jax.value_and_grad(lambda z: jm.cross_entropy(z, y_sh)))(logits_plain)
        v_ce1, g_ce1 = jax.jit(jax.value_and_grad(lambda z: jm.cross_entropy(jax.reshard(z, jax.P("fsdp", None, None, reduced={"tp"})), y_sh)))(logits_plain)
        np.testing.assert_allclose(float(v_ce1), float(v_ce0), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.asarray(jax.device_get(g_ce1)), np.asarray(jax.device_get(g_ce0)), rtol=1e-6, atol=1e-6)

        v_fc0, (gx0, gw0) = jax.jit(jax.value_and_grad(lambda a, b: jm.fused_cross_entropy(a, y_sh, b, chunk=4), argnums=(0, 1)))(x_plain, w_sh)
        v_fc1, (gx1, gw1) = jax.jit(jax.value_and_grad(lambda a, b: jm.fused_cross_entropy(jax.reshard(a, jax.P("fsdp", None, None, reduced={"tp"})), y_sh, b, chunk=4), argnums=(0, 1)))(x_plain, w_sh)
        np.testing.assert_allclose(float(v_fc1), float(v_fc0), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.asarray(jax.device_get(gx1)), np.asarray(jax.device_get(gx0)), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.asarray(jax.device_get(gw1)), np.asarray(jax.device_get(gw0)), rtol=1e-6, atol=1e-6)

        # Unreduced inputs must fail loudly.
        x_unred = jax.reshard(x_plain, jax.P("fsdp", None, None, unreduced={"tp"}))
        logits_unred = jax.reshard(logits_plain, jax.P("fsdp", None, None, unreduced={"tp"}))
        with pytest.raises(AssertionError):
            jm.cross_entropy(logits_unred, y_sh)
        with pytest.raises(AssertionError):
            jm.fused_cross_entropy(x_unred, y_sh, w_sh, chunk=4)

        # Direct bf16 softmax_loss and sigmoid_loss return float32 matching float32 precision.
        z_f32 = jax.reshard(jnp.asarray(rng.standard_normal((4, 8)).astype(np.float32)), jax.P("fsdp", "tp"))
        z_bf16 = z_f32.astype(jnp.bfloat16)
        yt = jax.reshard(jax.nn.one_hot(jnp.asarray(rng.integers(0, 8, (4,), dtype=np.int32)), 8, dtype=jnp.bool_), jax.P("fsdp", "tp"))
        for fn in (losses.softmax_loss, losses.sigmoid_loss):
            l_bf16, g_bf16 = jax.jit(fn)(z_bf16, yt)
            l_f32, g_f32 = jax.jit(fn)(z_bf16.astype(jnp.float32), yt)
            assert l_bf16.dtype == jnp.float32 and g_bf16.dtype == jnp.float32
            np.testing.assert_allclose(np.asarray(jax.device_get(l_bf16)), np.asarray(jax.device_get(l_f32)), rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(np.asarray(jax.device_get(g_bf16)), np.asarray(jax.device_get(g_f32)), rtol=1e-6, atol=1e-6)

        # Transposed row_vals in exclude must raise AssertionError.
        bad_row = jax.reshard(jnp.ones((6, 4), jnp.int32), jax.P(None, None))
        col_ids = jax.reshard(jnp.arange(32, dtype=jnp.int32), jax.P(("tp", "fsdp")))
        with pytest.raises(AssertionError):
            jm.fused_cross_entropy(x_plain, y_sh, w_sh, chunk=4, exclude=(lambda r, c: r[:, None] == c[None, :], bad_row, col_ids))

        # classes=1 + pad > 0 + nested exclude pytree + P(None, "fsdp", None) + 0-row empty batch.
        x_p = jax.reshard(jnp.asarray(rng.standard_normal((3, 4, 8)).astype(np.float32)), jax.P(None, "fsdp", None))
        w_p = jax.reshard(jnp.asarray(rng.standard_normal((4, 8)).astype(np.float32)), jax.P(("tp", "fsdp"), None))
        y_1 = jax.reshard(jnp.zeros((3, 4), jnp.int32), jax.P(None, "fsdp"))
        ex_tree = {"a": jax.reshard(jnp.full((3, 4), 9, jnp.int32), jax.P(None, "fsdp"))}
        cols_p = jax.reshard(jnp.arange(4, dtype=jnp.int32), jax.P(("tp", "fsdp")))
        l_c1 = jm.fused_cross_entropy(x_p, y_1, w_p, classes=1, chunk=4, exclude=(lambda r, c: r["a"][:, None] == c[None, :], ex_tree, cols_p))
        ref_c1 = jm.cross_entropy(jnp.einsum("btd,vd->btv", x_p, w_p, out_sharding=jax.P(None, "fsdp", "tp")), y_1, classes=1)
        np.testing.assert_allclose(float(l_c1), float(ref_c1), rtol=1e-5, atol=1e-5)

        x_empty = jax.reshard(jnp.zeros((0, 8), jnp.float32), jax.P("fsdp", None))
        y_empty = jax.reshard(jnp.zeros((0,), jnp.int32), jax.P("fsdp"))
        assert float(jm.fused_cross_entropy(x_empty, y_empty, w_p, chunk=4)) == 0.0


def test_core_checkpoint_metadata_logger_attention_and_sharding_guards() -> None:
    """Verify async checkpoint metadata snapshot/keep/overwrite, Logger lag dict snapshot, Attention window/mask, and sharding tuple guards."""
    with jax.set_mesh(mesh((1,), ("fsdp",))), jm.rules(jm.REPLICATED):
        # 1. Checkpoints: async metadata mutation immunity, step=0 keep=True after reopen, overwrite data=None clears stale data.
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d)
            meta: dict[str, Any] = {"tag": "before", "nested": [1, 2]}
            with jm.Checkpoints(p, every=1, max_to_keep=1) as ck:
                ck.save(0, {"w": jnp.ones((2,))}, data={"s": 0}, metadata=meta, keep=True)
                meta["tag"] = "AFTER_MUTATION"
                meta["nested"].append(999)
                assert ck.metadata(0) == {"tag": "before", "nested": [1, 2]}
                ck.save(1, {"w": jnp.ones((2,)) * 2}, data={"s": 1})
                assert ck.data(1) == {"s": 1}
                ck.save(1, {"w": jnp.ones((2,)) * 3}, data=None, force=True)
                assert ck.data(1) is None
                ck.save(2, {"w": jnp.ones((2,)) * 4})
            with jm.Checkpoints(p, every=1, max_to_keep=1) as ck2:
                ck2.save(3, {"w": jnp.ones((2,)) * 5})
                assert ck2.metadata(0) == {"tag": "before", "nested": [1, 2]}
                assert ck2.latest == 3

        # 2. Logger(lag=3) reused/mutated metrics dict immunity.
        recorded: list[tuple[int, float]] = []

        class RecordSink(jm.Sink):
            def log(self, step: int, values: dict[str, float]) -> None:
                recorded.append((step, float(values["loss"])))

        with jm.Logger(RecordSink(), should_log=True, lag=3) as log:
            buf: dict[str, Any] = {"loss": jnp.array(0.0)}
            for step in range(1, 4):
                buf["loss"] = jnp.array(float(step))
                log(step, buf)
        assert recorded == [(1, 1.0), (2, 2.0), (3, 3.0)]

        # 3. Xla/Splash wrong-length window_size & Xla non-bool mask.
        for bad_w in ((), (4,), (4, 4, 4)):
            bad_any: Any = bad_w
            with pytest.raises(ValueError, match="window_size"):
                jm.attention.Xla(window_size=bad_any)
            with pytest.raises(ValueError, match="window_size"):
                jm.attention.Splash(window_size=bad_any)
        xla = jm.attention.Xla()
        qkv = jnp.ones((1, 4, 2, 4))
        bad_mask: Any = jnp.ones((1, 1, 4, 4), jnp.int32)
        with pytest.raises(AssertionError):
            xla(qkv, qkv, qkv, mask=bad_mask, is_causal=False, scale=0.5)

        # 4. sharding.spec / rules fail loudly on bare string / non-Mapping inputs.
        bad_str: Any = "embed"
        bad_list: Any = ["embed"]
        for bad_sh in [
            lambda: jm.spec(bad_str),
            lambda: jm.spec(("embed",), exclude=bad_str),
            lambda: jm.spec(("embed",), reduced=bad_str),
            lambda: jm.rules(bad_list),
        ]:
            with pytest.raises(AssertionError):
                bad_sh()


@cpu4
def test_attention_head_dim_sharding_and_hyperball_cancellation() -> None:
    """Verify activation_head_dim guard, replicated-Q/sharded-KV Attention parity, and cancellation-free coalesced Hyperball."""
    rng = np.random.default_rng(545)
    m1, m_fsdp = mesh((1,), ("fsdp",)), mesh((4,), ("fsdp",))
    m_tp2, m_tp4 = mesh((2, 2), ("fsdp", "tp")), mesh((1, 4), ("fsdp", "tp"))

    # 1. activation_head_dim sharded raises NotImplementedError.
    with jax.set_mesh(m_tp2), jm.rules(jm.TP | {"activation_head_dim": "tp"}):
        a_hd = jm.Attention(32, jax.random.key(0), heads=4, kv_heads=2)
        with pytest.raises(NotImplementedError, match="head dims"):
            a_hd(jax.reshard(jnp.ones((2, 8, 32)), jm.spec(("activation_batch", "activation_length", "activation_embed"))), is_causal=True)

    # 2. Replicated Q + sharded KV ({"activation_heads": None, "activation_kv_heads": "tp"}) on tp=2 & tp=4, Xla & Splash.
    for impl, seq in ((jm.attention.Xla(), 16), (jm.attention.Splash(interpret=True), 128)):
        x_np = rng.standard_normal((2, seq, 32)).astype(np.float32) * 0.2
        with jax.set_mesh(m1), jm.rules(jm.REPLICATED):
            a_ref = jm.Attention(32, jax.random.key(1), heads=4, kv_heads=2, bias=True, qk_norm=True, impl=impl)
            v_ref, g_ref = jax.device_get(jax.jit(jax.value_and_grad(lambda m, a: jnp.sum(m(a, is_causal=True) ** 2)))(a_ref, jnp.asarray(x_np)))
            ref_leaves = [np.asarray(leaf) for leaf in jax.tree.leaves(jax.device_get(a_ref))]
        rules_kv = jm.TP | {"activation_heads": None, "activation_kv_heads": "tp"}
        for msh in (m_tp2, m_tp4):
            with jax.set_mesh(msh), jm.rules(rules_kv):
                a_sh = jm.Attention(32, jax.random.key(1), heads=4, kv_heads=2, bias=True, qk_norm=True, impl=impl)
                a_sh = jax.tree.unflatten(jax.tree.structure(a_sh), [jax.reshard(jnp.asarray(r), s) for r, s in zip(ref_leaves, jax.tree.leaves(jm.specs(a_sh, rules_kv)), strict=True)])
                x_sh = jax.reshard(jnp.asarray(x_np), jm.spec(("activation_batch", "activation_length", "activation_embed")))
                v_sh, g_sh = jax.device_get(jax.jit(jax.value_and_grad(lambda m, a: jnp.sum(m(a, is_causal=True) ** 2)))(a_sh, x_sh))
                np.testing.assert_allclose(float(v_sh), float(v_ref), rtol=1e-4, atol=1e-4)
                for gl, rl in zip(jax.tree.leaves(g_sh), jax.tree.leaves(g_ref), strict=True):
                    np.testing.assert_allclose(np.asarray(gl), np.asarray(rl), rtol=1e-4, atol=1e-4)

    # 3. Hyperball cancellation immunity (replicated & FSDP-sharded).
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
            for p_np, u_np, lr_val, want_norm in [
                (p_vec, u_vec, 0.9999, 1.0),
                (p_orth, u_orth, 1.0, math.sqrt(1.0 + 1e-8)),
                (p_vec, u_vec, 1.0, 0.0),
            ]:
                param = jm.Param(jax.reshard(jnp.asarray(p_np), pspec), axes=("embed",))
                grad = jm.Param(jax.reshard(jnp.asarray(u_np), pspec), axes=("embed",))
                opt = jm.Optimizer(param, jm.Hyperball(jm.SGD(jm.constant(lr_val), momentum=0.0, wrt=jm.Param)))
                updated = np.asarray(jax.device_get(jax.jit(lambda o, g: o.update(g))(opt, grad).model.value))
                assert np.all(np.isfinite(updated))
                np.testing.assert_allclose(float(np.linalg.norm(updated)), want_norm, atol=1e-5, rtol=1e-5)

    # 4. Mixed-depth Hyperball (Linear + Stacked(4) + Stacked(8)) matches float64 reference under TP_VOCAB & TP | {"layers": "fsdp"}.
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
        g_mix_np = jax.tree.map(lambda a: rng.standard_normal(a.shape).astype(np.float32) * 0.3, jax.device_get(mix_ref))
        p_mix_np = jax.tree.map(lambda a: np.asarray(a, np.float64), jax.device_get(mix_ref))

        def hb_ref64(p_arr: np.ndarray, g_arr: np.ndarray, lead: int, lr_val: float = 0.1) -> np.ndarray:
            axes_red = tuple(range(lead, p_arr.ndim))
            r = np.sqrt(np.sum(p_arr**2, axis=axes_red, keepdims=True))
            un = np.sqrt(np.sum(g_arr**2, axis=axes_red, keepdims=True))
            q = p_arr - (lr_val * r / un) * g_arr
            return (r / np.sqrt(np.sum(q**2, axis=axes_red, keepdims=True))) * q

        want_leaves = [
            hb_ref64(p_mix_np.head.w.value, g_mix_np.head.w.value, 0),
            hb_ref64(p_mix_np.s4.layers.w.value, g_mix_np.s4.layers.w.value, 1),
            hb_ref64(p_mix_np.s8.layers.w.value, g_mix_np.s8.layers.w.value, 1),
        ]

    for rules_m in (jm.TP_VOCAB, jm.TP | {"layers": "fsdp"}):
        with jax.set_mesh(m_tp2), jm.rules(rules_m):
            m_sh = jax.tree.map(lambda a, s: jax.reshard(jnp.asarray(a, jnp.float32), s), p_mix_np, jm.specs(mix_ref, rules_m))
            g_sh = jax.tree.map(lambda a, s: jax.reshard(jnp.asarray(a, jnp.float32), s), g_mix_np, jm.specs(mix_ref, rules_m))
            opt_m = jm.Optimizer(m_sh, jm.Hyperball(jm.SGD(jm.constant(0.1), momentum=0.0, wrt=jm.Param)))
            out_m = jax.device_get(jax.jit(lambda o, g: o.update(g))(opt_m, g_sh).model)
            for got_arr, want_arr in zip(jax.tree.leaves(out_m), want_leaves, strict=True):
                np.testing.assert_allclose(np.asarray(got_arr), want_arr, atol=1e-5, rtol=1e-5)

    # 5. Hyperball propagates NaN updates and NaN lr loudly, and rejects mismatched replacement model PyTree structure.
    class Pair(jm.Module):
        a: jm.Linear
        b: jm.Linear

    with jax.set_mesh(m1), jm.rules(jm.REPLICATED):
        p_nan = jm.Param(jnp.array([1.0, 2.0], jnp.float32))
        opt_nan = jm.Optimizer(p_nan, jm.Hyperball(jm.SGD(jm.constant(0.1), momentum=0.0, wrt=jm.Param)))
        out_nan_g = np.asarray(opt_nan.update(jm.Param(jnp.array([np.nan, 1.0], jnp.float32))).model.value)
        assert np.all(np.isnan(out_nan_g))
        opt_nan_lr = jm.Optimizer(p_nan, jm.Hyperball(jm.SGD(jm.constant(float("nan")), momentum=0.0, wrt=jm.Param)))
        out_nan_lr = np.asarray(opt_nan_lr.update(jm.Param(jnp.array([1.0, 0.0], jnp.float32))).model.value)
        assert np.all(np.isnan(out_nan_lr))

        pair_a = Pair(jm.Linear(4, 4, jax.random.key(20), bias=True), jm.Linear(4, 4, jax.random.key(21), bias=False))
        pair_b = Pair(jm.Linear(4, 4, jax.random.key(20), bias=False), jm.Linear(4, 4, jax.random.key(21), bias=True))
        opt_pair = jm.Optimizer(pair_a, jm.Hyperball(jm.SGD(jm.constant(0.1), momentum=0.0, wrt=jm.Param)))
        with pytest.raises(AssertionError, match="PyTree structure"):
            opt_pair.update(pair_b, model=pair_b)
