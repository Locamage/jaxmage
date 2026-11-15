"""End-to-end training runs, each compared against a reference run.

Two float32 runs of the same math differ by at most ATOL in each loss: they round in another order, over 32 steps.
"""

from collections.abc import Callable, Sequence
import dataclasses
import functools
import importlib.util
import json
import math
import os
import re
import socket
import subprocess
import sys
import tempfile
import types
from typing import Any, ClassVar, Literal, NamedTuple

import jax
from jax import ad_checkpoint
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import jaxmage as jm
from jaxmage import losses, module

VOCAB, DIM, DEPTH, HEADS, SEQ, BATCH, STEPS = 64, 32, 2, 4, 16, 8, 32
cpu4 = pytest.mark.skipif(jax.device_count() < 4 or jax.default_backend() != "cpu", reason="needs 4 CPU devices")
CONV: jm.Rules = (*jm.DP, ("conv_out", "fsdp"))
CONV_IN: jm.Rules = (*jm.DP, ("conv_in", "fsdp"))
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
        kv_heads: int = HEADS,
        head_dim: int | None = None,
        stack: Any = None,
        dtype: jax.typing.DTypeLike = jnp.float32,
    ) -> None:
        k1, k2 = jax.random.split(key)
        self.head_dim = dim // HEADS if head_dim is None else head_dim
        self.embed = jm.Embed(VOCAB, dim, k1, dtype=dtype, param_dtype=jnp.float32)
        make = functools.partial(
            jm.Block,
            dim,
            4 * dim,
            norm=jm.RMSNorm,
            attn=functools.partial(attn, heads=HEADS, kv_heads=kv_heads, head_dim=self.head_dim),
            ffn=functools.partial(jm.MLP, act=jax.nn.silu, gated=True),
            dtype=dtype,
            param_dtype=jnp.float32,
        )
        self.blocks = jax.tree.map(layered, jax.vmap(make)(jax.random.split(k2, DEPTH)), is_leaf=module.is_variable) if stack is None else stack(make, DEPTH, k2)
        self.norm = jm.RMSNorm(dim, dtype=dtype, param_dtype=jnp.float32)

    def __call__(self, ids: jax.Array, mask: jax.Array | None = None, segment_ids: jax.Array | None = None, positions: jax.Array | None = None) -> jax.Array:
        x = self.embed(ids)
        rope = jm.rope_tables(ids.shape[1] if positions is None else positions, self.head_dim)
        if isinstance(self.blocks, jm.Stacked):
            return self.norm(self.blocks(x, rope, mask=mask, segment_ids=segment_ids, is_causal=mask is None))

        def step(h: jax.Array, block: jm.Block) -> tuple[jax.Array, None]:
            return block(h, rope, mask=mask, segment_ids=segment_ids, is_causal=mask is None), None

        return self.norm(jax.lax.scan(step, x, self.blocks)[0])


class Tagger(GPT):
    """The GPT with a new head, as for fine-tuning."""

    head: jm.Linear = dataclasses.field(kw_only=True)

    def __init__(self, key: jax.Array) -> None:
        super().__init__(key)
        self.head = jm.Linear(DIM, 2, jax.random.fold_in(key, 1), dtype=jnp.float32, param_dtype=jnp.float32)


def fused(m: GPT, ids: jax.Array, labels: jax.Array) -> jax.Array:
    return jm.cross_entropy(m(ids), labels, m.embed.w.value)


def chunked(m: GPT, ids: jax.Array, labels: jax.Array) -> jax.Array:
    """Chunks of 24 rows, which divide no device's rows: several steps, the last padded."""
    return jm.cross_entropy(m(ids), labels, m.embed.w.value, chunk=24)


def dense(m: GPT, ids: jax.Array, labels: jax.Array) -> jax.Array:
    return jm.cross_entropy(m.embed.attend(m(ids)), labels)


def plain(m: GPT, ids: jax.Array, labels: jax.Array) -> jax.Array:
    logits = m.embed.attend(m(ids))
    return jnp.mean(jax.nn.logsumexp(logits, axis=-1) - jnp.take_along_axis(logits, labels[..., None], axis=-1)[..., 0])


def masked(m: GPT, ids: jax.Array, labels: jax.Array) -> jax.Array:
    return jm.cross_entropy(m(ids, jnp.tril(jnp.ones((SEQ, SEQ), bool))), labels, m.embed.w.value)


def ignored(m: GPT, ids: jax.Array, labels: jax.Array) -> jax.Array:
    return jm.cross_entropy(m(ids), jnp.where(jnp.arange(SEQ) % 4 == 0, -100, labels), m.embed.w.value)


def unmasked(m: GPT, ids: jax.Array, labels: jax.Array) -> jax.Array:
    mask = jnp.broadcast_to(jnp.arange(SEQ) % 4 != 0, labels.shape)
    return jm.cross_entropy(m(ids), labels, m.embed.w.value, mask=mask)


def sparse(m: GPT, ids: jax.Array, labels: jax.Array) -> jax.Array:
    """Only the labels from VOCAB // 4 up count, a different number in each row."""
    return jm.cross_entropy(m(ids), jnp.where(labels < VOCAB // 4, -100, labels), m.embed.w.value)


def packed(m: GPT, ids: jax.Array, labels: jax.Array) -> jax.Array:
    """Each row as two sequences of half its tokens, kept apart by segment ids, each from position 0."""
    half = ids.shape[1] // 2
    segment_ids = jnp.zeros_like(ids) + jnp.arange(ids.shape[1]) // half
    return jm.cross_entropy(m(ids, segment_ids=segment_ids, positions=jnp.arange(ids.shape[1]) % half), labels, m.embed.w.value)


def tag(m: Tagger, ids: jax.Array, labels: jax.Array) -> jax.Array:
    return jm.cross_entropy(m.head(m(ids)), labels % 2)


Loss = Callable[[Any, jax.Array, jax.Array], jax.Array]


class SegmentedKV(jm.Attention):
    """Attention called with q and a copy of it as k, each side given its segment ids and rope tables: cross-attention."""

    def __call__(self, q: jax.Array, k: Any = None, v: Any = None, *, segment_ids: Any = None, rope: Any = None, **kwargs: Any) -> jax.Array:
        return super().__call__(q, q + 0, segment_ids=segment_ids, kv_segment_ids=segment_ids, rope=rope, kv_rope=rope, **kwargs)


class ReshardedKV(jm.Attention):
    """Attention given k as a copy of q split over the batch the other way round, so each device holds other rows'."""

    def __call__(self, q: jax.Array, k: Any = None, v: Any = None, *, rope: Any = None, **kwargs: Any) -> jax.Array:
        return super().__call__(q, jax.reshard(q, jax.P(("fsdp", "data"))), rope=rope, kv_rope=rope, **kwargs)


@dataclasses.dataclass(frozen=True)
class Causal:
    """A kernel of the user's: causal attention in jnp, as on one device."""

    layout: ClassVar[str] = "bthk"

    def __call__(self, q: jax.Array, k: jax.Array, v: jax.Array, mask: Any = None, segment_ids: Any = None, kv_segment_ids: Any = None, *, is_causal: bool, scale: float) -> jax.Array:
        query, key = ("bqhd", "bkhd") if self.layout == "bthk" else ("bhqd", "bhkd")
        scores = jnp.einsum(f"{query},{key}->bhqk", q * scale, k)
        scores = jnp.where(jnp.tril(jnp.ones(scores.shape[-2:], bool)), scores, -jnp.inf)
        return jnp.einsum(f"bhqk,{key}->{query}", jax.nn.softmax(scores), v)


class HeadMajor(Causal):
    """Causal in the layout "bhtk", as Splash is: q, k and v come as (batch, heads, seq, head_dim)."""

    layout: ClassVar[str] = "bhtk"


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
    placed = {jm.FSDP: [table, *[jax.P(None, "fsdp", None)] * 7], jm.TP: [table, *blocks], jm.TP_VOCAB: [jax.P(("tp", "fsdp"), None), *blocks]}
    with jax.set_mesh(mesh((1, 1))):
        want = train(jax.jit(functools.partial(init, stack=jm.Stacked))(), tokens())[0]
    curves, states = {}, {}
    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), tempfile.TemporaryDirectory() as d:
        for rules in placed:
            with jm.rules(rules):
                curves[rules], states[rules] = train(jax.jit(functools.partial(init, stack=jm.Stacked))(), tokens())
        ck = jm.Checkpoints(d, every=1)
        ck.save(STEPS, states[jm.FSDP], force=True)
        ck.close()
        with jm.rules(jm.TP):
            abstract = jax.eval_shape(functools.partial(init, stack=jm.Stacked))
        moved = (ck.load(abstract), jax.reshard(states[jm.FSDP], jm.specs(states[jm.FSDP], jm.TP)))
        hyperball = jax.jit(functools.partial(init, "hyperball", stack=jm.Stacked))()
        radii = jax.reshard(hyperball, jm.specs(hyperball, jm.TP)).state[0][1]
        with pytest.raises(ValueError, match=r"no rule for the logical axes \['hidden'\]"):
            jm.Linear(4, 4, jax.random.key(0), axes=("embed", "hidden"))
        with pytest.raises(ValueError, match=r"more than one placement for the logical axes \['mlp', 'heads'\]"), jm.rules((("mlp", "tp"), ("heads", "tp"), *jm.FSDP)):
            jm.Linear(4, 4, jax.random.key(0), axes=("embed", "mlp"))
    for rules, specs in placed.items():
        np.testing.assert_allclose(curves[rules], want, rtol=0, atol=ATOL)
        assert weight_specs(states[rules].model) == specs
    for state in moved:
        assert weight_specs(state.model) == placed[jm.TP]
        for a, b in zip(jax.tree.leaves(state), jax.tree.leaves(states[jm.FSDP])):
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
        with pytest.raises(ValueError, match=r"each device's rows of the batch \(2\) to divide into 4 microbatches"):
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
    with jax.set_mesh(mesh((1, 1))):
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
    leaves = jax.tree.leaves(jm.split(opt.model, where)[0], is_leaf=module.is_variable)
    return np.concatenate([np.ravel(jm.optim._norm(w.value, jm.optim._layers(w))) for w in leaves])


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


class Residual(jm.Module):
    """A residual MLP, run as one global program or, with local, in a shard_map over the batch that gathers its weights."""

    mlp: jm.MLP
    local: bool = jax.tree.static()

    def __init__(self, key: jax.Array, local: bool) -> None:
        self.mlp, self.local = jm.MLP(DIM, 4 * DIM, key, bias=True), local

    def __call__(self, x: jax.Array) -> jax.Array:
        if not self.local:
            return x + self.mlp(x)

        @jax.shard_map(out_specs=jax.P(("data", "fsdp")), check_vma=False)
        def run(mlp: jm.MLP, x: jax.Array) -> jax.Array:
            mlp = jm.gather_weights(mlp)
            with jm.rules(jm.REPLICATED):
                return x + mlp(x)

        return run(self.mlp, x)


@cpu4
def test_stacked_layers_that_gather_their_own_weights_reduce_scatter_their_gradients() -> None:
    """A Stacked of shard_map layers that call gather_weights, with gather=False, has the gradients of the global layers.

    On a (data, fsdp) mesh under FSDP, its backward reduce-scatters each split weight's gradient over fsdp and all-reduces
    only the shards over data, where the global layers all-reduce the whole gradients.
    """
    x = jax.random.normal(jax.random.key(1), (BATCH, SEQ, DIM))
    grads, texts = {}, {}
    with jax.set_mesh(mesh()):
        for local in (False, True):
            stack = jax.jit(lambda: jm.Stacked(lambda key: Residual(key, local), DEPTH, jax.random.key(0), gather=not local))()
            grad = jax.jit(jax.grad(lambda m, x: jnp.mean(jnp.square(m(x)))))
            xs = jax.reshard(x, jax.P(("data", "fsdp")))
            grads[local], texts[local] = grad(stack, xs), grad.lower(stack, xs).compile().as_text()
    for a, b in zip(jax.tree.leaves(grads[True]), jax.tree.leaves(grads[False]), strict=True):
        np.testing.assert_allclose(jax.device_get(a), jax.device_get(b), rtol=0, atol=ATOL)
    whole = rf"= \(?[^=]*f32\[({4 * DIM},{DIM}|{DIM},{4 * DIM})\][^=]* all-reduce\("
    reduced = {local: [line for line in text.splitlines() if re.search(whole, line)] for local, text in texts.items()}
    assert reduced[False] and not reduced[True] and "reduce-scatter(" in texts[True], reduced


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

    def __call__(self, images: jax.Array, key: jax.Array | None = None) -> tuple[jax.Array, "Vision"]:
        x, bn = self.bn(self.ln(self.conv(images)))
        x = self.drop(x, key)
        tokens = (x + self.mlp(x)).reshape(x.shape[0], -1, x.shape[-1])
        pooled = self.pooled(self.probe.value + jnp.zeros_like(tokens[:, :1]), tokens)
        return self.head(pooled[:, 0]), self.replace(bn=bn)

    def pooled(self, probe: jax.Array, tokens: jax.Array) -> jax.Array:
        return self.pool(probe, tokens)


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
            return self.pool(probe, tokens, mask=later[None, None, None])
        ids = jnp.ones(probe.shape[:2], jnp.int32), jnp.broadcast_to(later, tokens.shape[:2]).astype(jnp.int32)
        return self.pool(probe, tokens, segment_ids=ids[0], kv_segment_ids=ids[1])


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
    through Optimizer.update(grads, model). train(False) makes the model deterministic and lets it run without a key,
    while training without one raises. HalfPooled's probe, kept to half the patches by segment ids, trains as by the
    same mask from one init; both differ from Vision's, whose probe sees every patch. A HalfPooled just made, whose
    field is still the class default, runs (its call replaces bn) and switches to eval; so does the trained one.
    """
    with jax.set_mesh(mesh()):
        x = images()[0][0]
        fused_loss = train_vision(lambda: Vision(jax.random.key(0)), jm.sigmoid_cross_entropy)[0]
        full, opt = train_vision(lambda: Vision(jax.random.key(0)), plain_sigmoid)
        segments, half = train_vision(lambda: half_pooled(jax.random.key(0)), plain_sigmoid)
        masked = train_vision(lambda: half_pooled(jax.random.key(0)).replace(by_segments=False), plain_sigmoid)[0]
        model, fresh = opt.model.train(False), half_pooled(jax.random.key(0))
        a, b = (jax.jit(model.__call__)(x, jax.random.key(k))[0] for k in (1, 2))
        assert jnp.array_equal(jax.jit(lambda x: model(x)[0])(x), a)
        with pytest.raises(ValueError, match="needs a key while training"):
            opt.model(x)
        models = (jax.jit(fresh.__call__)(x, jax.random.key(0))[1], fresh.train(False), half.model.train(False))
    np.testing.assert_allclose(fused_loss, full, rtol=0, atol=1e-5)
    np.testing.assert_allclose(segments, masked, rtol=0, atol=1e-5)
    assert_learns(full, 0.7, window=4)
    assert_learns(segments, window=4)
    assert jnp.array_equal(a, b) and not jnp.allclose(model.bn.mean.value, 0.0)
    assert all(type(m) is HalfPooled and m.by_segments for m in models) and not models[1].drop.training
    assert np.abs(segments - full).max() > 1e-3


@cpu4
def test_batchnorm_axis_name_trains_in_shard_map_as_explicit() -> None:
    """Data-parallel Vision steps in a shard_map train as explicit sharding does.

    The user averages the grads, and BatchNorm(axis_name=...) the statistics, over the devices. No dropout: a shard_map
    draws it per device.
    """
    axes = ("data", "fsdp")

    def vision(axis_name: tuple[str, ...]) -> Callable[[], Vision]:
        def make() -> Vision:
            bn = jm.BatchNorm(16, momentum=0.8, axis_name=axis_name, dtype=jnp.float32, param_dtype=jnp.float32)
            return Vision(jax.random.key(0)).replace(bn=bn, drop=jm.Dropout(0.0))

        return make

    def local(opt: jm.Optimizer, x: jax.Array, y: jax.Array) -> tuple[jm.Optimizer, jax.Array]:
        def f(m: Vision) -> tuple[jax.Array, Vision]:
            logits, m = m(x)
            return plain_sigmoid(logits, y), m

        with jm.rules(jm.REPLICATED):
            (value, model), grads = jax.value_and_grad(f, has_aux=True)(opt.model)
        return opt.update(jax.tree.map(lambda g: jax.lax.pmean(g, axes), grads), model), jax.lax.pmean(value, axes)

    step = jax.jit(jax.shard_map(local, in_specs=(jax.P(), jax.P(axes), jax.P(axes)), out_specs=jax.P(), check_vma=False))
    with jax.set_mesh(mesh((2, 2), axes)):
        want = train_vision(vision(()), plain_sigmoid)[0]
        opt, got = jax.jit(lambda: jm.Optimizer(vision(axes)(), jm.AdamW(jm.constant(1e-2), wrt=jm.Param)), out_shardings=jax.P())(), []
        for x, y in images():
            opt, value = step(opt, x, y)
            got.append(value)
    np.testing.assert_allclose(np.asarray(got), want, rtol=0, atol=1e-5)
    assert_learns(want, 0.7, window=4)


def gather(x: jax.Array, spec: jax.P) -> jax.Array:
    """x inside a shard_map, all-gathered over the mesh axes spec splits it on and tagged "weights" for remat."""
    for axis, names in enumerate(spec):
        for name in (names,) if isinstance(names, str) else names or ():
            x = jax.lax.all_gather(x, name, axis=axis, tiled=True)
    return ad_checkpoint.checkpoint_name(x, "weights")


class Gathered(jm.Module):
    """A Block that gathers its own FSDP shards when called in a shard_map, by the specs its weights had when made."""

    layer: jm.Block
    specs: tuple[jax.P, ...] = jax.tree.static()

    def __init__(self, layer: jm.Block) -> None:
        self.layer, self.specs = layer, tuple(jax.typeof(a).sharding.spec for a in jax.tree.leaves(layer))

    def __call__(self, x: jax.Array, *args: Any, **kwargs: Any) -> jax.Array:
        leaves, treedef = jax.tree.flatten(self.layer)
        return treedef.unflatten(map(gather, leaves, self.specs))(x, *args, **kwargs)


def gathered_stack(remat: tuple[str, ...]) -> Callable[..., jm.Stacked]:
    def stack(make: Callable[[jax.Array], jm.Block], n: int, key: jax.Array) -> jm.Stacked:
        def layer(k: jax.Array) -> Gathered:
            return Gathered(make(k))

        return jm.Stacked(layer, n, key, remat=remat)

    return stack


@jax.jit(donate_argnums=0)
def manual_step(opt: jm.Optimizer, batch: jax.Array) -> tuple[jm.Optimizer, jax.Array]:
    specs = jax.tree.map(lambda a: jax.typeof(a).sharding.spec, opt.model)

    def local(model: GPT, batch: jax.Array) -> tuple[jax.Array, GPT]:
        def loss(m: GPT) -> jax.Array:
            m = m.replace(embed=jax.tree.map(gather, m.embed, specs.embed))
            return fused(m, batch[:, :-1], batch[:, 1:])

        def reduce(g: jax.Array, spec: jax.P) -> jax.Array:
            return jax.lax.psum(g, tuple(a for a in ("data", "fsdp") if a not in jax.tree.leaves(tuple(spec)))) / jax.lax.axis_size(("data", "fsdp"))

        with jm.rules(jm.REPLICATED):
            value, grads = jax.value_and_grad(loss)(model)
        return jax.lax.pmean(value, ("data", "fsdp")), jax.tree.map(reduce, grads, specs)

    value, grads = jax.shard_map(local, in_specs=(specs, jax.P(("data", "fsdp"))), out_specs=(jax.P(), specs), check_vma=False)(opt.model, batch)
    return opt.update(opt.clip(grads, 1.0)), value


@cpu4
def test_manual_fsdp_in_shard_map_trains_as_explicit() -> None:
    """FSDP by hand in a shard_map trains as explicit sharding does.

    Each Stacked layer gathers its shards, tagged "weights" so remat keeps them and the backward gathers nothing again;
    the tied embedding is gathered whole; the user psums each grad over the axes its weight was not gathered on and
    divides by the device count; update runs after the shard_map. In the StableHLO, the weights of bf16 layers are
    gathered in float32, and the layers cast them after: a backend can move the cast before the gather, as TPU does.
    """
    with jax.set_mesh(mesh()):
        batches = tokens()
        want = train(jax.jit(functools.partial(init, stack=jm.Stacked))(), batches)[0]
        opt, got = jax.jit(functools.partial(init, stack=gathered_stack(("weights",))))(), []
        for batch in batches:
            opt, value = manual_step(opt, batch)
            got.append(value)

        def program(remat: tuple[str, ...], dtype: jax.typing.DTypeLike) -> jax.stages.Lowered:
            return manual_step.lower(jax.eval_shape(functools.partial(init, stack=gathered_stack(remat), dtype=dtype)), batches[0])

        dtypes = set(re.findall(r"stablehlo\.all_gather.*?-> tensor<[^>]*?(bf16|f32)>", program(("weights",), jnp.bfloat16).as_text()))

        def gathers(remat: tuple[str, ...]) -> int:
            text = program(remat, jnp.float32).compile().as_text()
            assert text is not None
            return len(re.findall(r"all-gather(?:-start)?\(", text))

        saved, regathered = gathers(("weights",)), gathers(())
    np.testing.assert_allclose(np.asarray(got), want, rtol=0, atol=ATOL)
    assert_learns(want)
    assert dtypes == {"f32"}
    assert saved < regathered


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
    return 0.5 * (jm.cross_entropy(s * x, pairs(x) + shift, t) + jm.cross_entropy(s * t, pairs(t) + shift, x))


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
    return jm.sigmoid_cross_entropy(x, pairs(x) + shift, t)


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
    return jm.cross_entropy(z, t, jnp.eye(z.shape[-1]), z_loss=z_loss, chunk=5)


def logits_sigmoid(z: jax.Array, t: jax.Array) -> jax.Array:
    return jm.sigmoid_cross_entropy(z, jax.nn.one_hot(t, z.shape[-1]))


def identity_sigmoid(z: jax.Array, t: jax.Array) -> jax.Array:
    return jm.sigmoid_cross_entropy(z, t, jnp.eye(z.shape[-1]), chunk=5)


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
    return jm.cross_entropy(xw[0], t, xw[1], z_loss=z_loss, chunk=5, classes=classes)


def masked_fused_sigmoid(xw: tuple[jax.Array, jax.Array], t: jax.Array, classes: int | None = None) -> jax.Array:
    """The fused sigmoid loss of the features and the weight xw, in chunks of 5 rows. A label below 0 masks its row."""
    return jm.sigmoid_cross_entropy(xw[0], t, xw[1], mask=t >= 0, chunk=5, classes=classes)


@cpu4
@pytest.mark.parametrize(("loss", "reference"), [(masked_fused_softmax, standard), (masked_fused_sigmoid, standard_sigmoid)])
def test_fused_cross_entropy_takes_masked_nan_features(loss: Callable[..., jax.Array], reference: Callable[..., jax.Array]) -> None:
    """The fused loss matches float64 without a row of NaN features that its label masks, with no gradient to it.

    8 rows of 4 features and a weight of 8 classes. The gradients to the features and to the weight are within 2e-5, or
    1e-7 where their terms cancel. jm.cross_entropy, given a weight, raises given probabilities.
    """
    r = np.random.default_rng(0)
    x, w, t = r.standard_normal((8, 4)).astype(np.float32), r.standard_normal((8, 4)).astype(np.float32), r.integers(0, 8, 8).astype(np.int32)
    x[0], t[0] = np.nan, -100

    def want(xw: tuple[jax.Array, jax.Array], t: jax.Array) -> jax.Array:
        return reference(xw[0] @ xw[1].T, t)

    assert_matches_float64(loss, want, (x, w), t, first=1, atol=1e-7)
    with jax.set_mesh(mesh()), pytest.raises(ValueError, match="class ids"):
        jm.cross_entropy(*jm.global_array((x, jax.nn.one_hot(t, 8), w)))


def summed_softmax(xw: tuple[jax.Array, jax.Array], t: jax.Array) -> jax.Array:
    """The softmax loss from the logits x w^T, summed over the rows."""
    return jm.cross_entropy(jnp.dot(xw[0], xw[1].T, out_sharding=jax.typeof(xw[0]).sharding.spec), t) * t.size


ROWS, ROWS_TP, COLS_TP = jax.P(("data", "fsdp"), None), jax.P(("data", "fsdp", "tp"), None), jax.P(("data", "fsdp"), "tp")


@cpu4
@pytest.mark.parametrize(
    ("rules", "shape", "spec", "logits"),
    [
        pytest.param(jm.DP, (4, 6), ROWS, ROWS_TP, id="dp"),
        pytest.param(jm.FSDP, (4, 6), ROWS, ROWS_TP, id="fsdp"),
        pytest.param(jm.TP, (4, 6), ROWS, ROWS_TP, id="tp"),
        pytest.param(jm.TP_VOCAB, (4, 6), ROWS, COLS_TP, id="tp-vocab"),
        pytest.param(jm.TP, (24,), ROWS, ROWS_TP, id="tp-flat-rows"),
        pytest.param(jm.TP, (24,), COLS_TP, ROWS_TP, id="tp-features-split-by-tp"),
        pytest.param(jm.TP, (6,), ROWS, ROWS, id="tp-does-not-divide-the-rows"),
    ],
)
def test_fused_cross_entropy_splits_its_rows_over_the_mesh_axes_that_nothing_else_uses(rules: jm.Rules, shape: tuple[int, ...], spec: jax.P, logits: jax.P) -> None:
    """On a (data, fsdp, tp) mesh no two devices make the same logits, and the fused loss matches the loss from the logits.

    The rows of the features, of dim 8, are split over ("data", "fsdp"), and the weight has 16 classes. Under jm.DP,
    jm.FSDP and jm.TP, "tp" splits neither the rows nor the vocab, so it splits the rows too: the 24 of 4 sequences or
    of flat rows, also when it splits their features, but not 6 rows, 3 per device. Under jm.TP_VOCAB it splits the
    vocab. The loss, in chunks of at most 5 rows, and its gradients to the features and to the weight are within 1e-5
    (relative) or 1e-6 of those from the logits, and the gradients are split as the features and the weight.
    """
    r = np.random.default_rng(0)
    x, w, t = r.standard_normal((*shape, 8)).astype(np.float32), r.standard_normal((16, 8)).astype(np.float32), r.integers(0, 16, shape).astype(np.int32)
    placed: list[jax.P] = []

    def row_loss(z: jax.Array, hot: jax.Array) -> tuple[jax.Array, jax.Array]:
        placed.append(jax.typeof(z).sharding.spec)
        return losses.softmax_loss(z, hot, 0.0)

    def fused(xw: tuple[jax.Array, jax.Array], t: jax.Array) -> jax.Array:
        return losses.fused_cross_entropy(xw[0], xw[1], t, t >= 0, row_loss, chunk=5)

    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(rules):
        xw, t = (jm.global_array(x, spec), jm.global_array(w, jm.logical(("vocab", "embed")))), jm.global_array(t)
        got, want = (jax.tree.leaves(jax.jit(jax.value_and_grad(loss))(xw, t)) for loss in (fused, summed_softmax))
    assert set(placed) == {logits}
    for a, b in zip(got, want, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
        assert jax.typeof(a).sharding.spec == jax.typeof(b).sharding.spec


def padded_logits(xw: tuple[jax.Array, jax.Array]) -> jax.Array:
    """The logits x w^T, split as the rules place the logits of a batch."""
    return jnp.dot(xw[0], xw[1].T, out_sharding=jm.logical(("batch", "length", "act_vocab")))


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
            return (jm.global_array(x, ROWS), jm.global_array(w, jm.logical(("vocab", "embed")))), jm.global_array(t)

        def at(w: np.ndarray, t: np.ndarray, classes: int | None) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
            return jax.tree.map(np.asarray, run(*place(w, t), classes))

        def selects(w: np.ndarray, classes: int | None) -> tuple[int, int]:
            lowered = run.lower(*place(w, t), classes)
            return lowered.as_text().count("stablehlo.select"), str(lowered.compile().as_text()).count(" select(")

        (want, (want_dx, want_dw)), (got, (dx, dw)), other, nan = at(w, t, None), at(zeros, t, 12), at(large, t, 12), at(zeros, past, 12)
        plain, padded = selects(w, None), selects(zeros, 12)
        with pytest.raises(ValueError, match="classes is 17, more than"):
            at(zeros, t, 17)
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
    return jm.sigmoid_cross_entropy(x, t, w, mask=values["mask"], chunk=5, classes=12, bias=b, exclude=exclude, return_correct=True)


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
        xwb = jm.global_array(x, ROWS), jm.global_array(w, jm.logical(("vocab", "embed"))), jm.global_array(np.float32(0.25), jax.P())
        values = {"mask": jm.global_array(mask), "rows": jm.global_array({"label": t, "drop": drop}), "cols": jm.global_array({"id": np.arange(16), "valid": valid}, jax.P())}
        (loss, correct), grads = jax.jit(jax.value_and_grad(contrastive, has_aux=True))(xwb, jm.global_array(t), values)
        assert jax.typeof(correct).sharding.spec == jax.P(("data", "fsdp"), None)
        with pytest.raises(ValueError, match="need weight"):
            jm.sigmoid_cross_entropy(xwb[0], jm.global_array(np.zeros((4, 7, 8), np.float32), ROWS), bias=xwb[2])
    want = contrastive64(x, w, 0.25, t, mask, drop, valid)
    np.testing.assert_allclose(loss, want[0], rtol=1e-5)
    for got, ref in zip(grads, want[1:4], strict=True):
        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(correct, want[4])
    dx, dw, correct = np.asarray(grads[0]), np.asarray(grads[1]), np.asarray(correct)
    assert not np.any(dw[7]) and not np.any(dw[12:]) and not np.any(dx[0, 5]) and not np.any(dx[1, 2])
    assert correct[0, 0] and not correct[0, 1] and not correct[0, 5] and not correct[1, 0] and not correct[1, 1] and not correct[1, 2]


def excluded_softmax(xw: tuple[jax.Array, jax.Array], t: jax.Array, values: dict[str, Any]) -> tuple[jax.Array, jax.Array]:
    """The fused softmax loss of 12 classes of 16 rows, in chunks of 5 rows, without excluded's pairs, and correct."""
    return jm.cross_entropy(xw[0], t, xw[1], chunk=5, classes=12, exclude=(excluded, values["rows"], values["cols"]), return_correct=True)


def dense_excluded_softmax(xw: tuple[jax.Array, jax.Array], t: jax.Array, drop: jax.Array) -> jax.Array:
    """The softmax loss from the logits x w^T, with -inf where drop and 12 classes: excluded_softmax's reference."""
    z = padded_logits(xw)
    return jm.cross_entropy(jnp.where(jax.reshard(drop, jax.typeof(z).sharding.spec), -jnp.inf, z), t, classes=12)


@cpu4
@pytest.mark.parametrize("rules", [jm.DP, jm.FSDP, jm.TP, jm.TP_VOCAB], ids=["dp", "fsdp", "tp", "tp-vocab"])
def test_fused_softmax_takes_excluded_pairs_and_gives_each_rows_correct(rules: jm.Rules) -> None:
    """The fused softmax loss with excluded pairs matches the loss from the logits with -inf at those pairs.

    4 sequences of 6 rows of 8 features on a (data, fsdp, tp) mesh, and a weight of 12 classes padded to 16 rows. Each
    row excludes the other columns of its label's group, and column 7, the label of no row, is not valid. One label
    masks its row. The loss and its gradients to the features and to the weight are within 1e-5 (relative) or 1e-6 of
    those from the logits, and correct, split as the rows, is the first largest logit that counts against float64.
    Without weight, exclude raises.
    """
    r = np.random.default_rng(0)
    x, w, t = r.standard_normal((4, 6, 8)).astype(np.float32), r.standard_normal((16, 8)).astype(np.float32), r.integers(0, 12, (4, 6)).astype(np.int32)
    t[t == 7], t[0, 0] = 8, -100
    valid, col = np.arange(16) != 7, np.arange(16)
    drop = ((t[..., None] % 4 == col % 4) & (t[..., None] != col)) | ~valid
    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(rules):
        xw, labels = (jm.global_array(x, ROWS), jm.global_array(w, jm.logical(("vocab", "embed")))), jm.global_array(t)
        values = {"rows": jm.global_array({"label": t, "drop": np.zeros((4, 6), bool)}), "cols": jm.global_array({"id": col, "valid": valid}, jax.P())}
        (loss, correct), grads = jax.jit(jax.value_and_grad(excluded_softmax, has_aux=True))(xw, labels, values)
        want, want_grads = jax.jit(jax.value_and_grad(dense_excluded_softmax))(xw, labels, jm.global_array(drop, ROWS))
        assert jax.typeof(correct).sharding.spec == jax.P(("data", "fsdp"), None)
        with pytest.raises(ValueError, match="need weight"):
            jm.cross_entropy(padded_logits(xw), labels, exclude=(excluded, values["rows"], values["cols"]))
    np.testing.assert_allclose(loss, want, rtol=1e-5)
    for a, b in zip(jax.tree.leaves(grads), jax.tree.leaves(want_grads), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
    z = np.where(drop | (col >= 12), -np.inf, x.astype(np.float64) @ w.T.astype(np.float64))
    np.testing.assert_array_equal(correct, (np.argmax(z, axis=-1) == t) & (t >= 0))


def row_masked_sigmoid(xw: tuple[jax.Array, jax.Array], t: jax.Array) -> jax.Array:
    """The sigmoid loss from the logits x w^T. A label below -1 masks its row, and a label of -1 is no positive."""
    z = jnp.dot(xw[0], xw[1].T, out_sharding=jax.typeof(xw[0]).sharding.spec)
    return jm.sigmoid_cross_entropy(z, jax.nn.one_hot(t, z.shape[-1]), mask=(t >= -1)[:, None])


def row_masked_fused_sigmoid(xw: tuple[jax.Array, jax.Array], t: jax.Array) -> jax.Array:
    """The fused sigmoid loss of the features and the weight xw, in chunks of 5 rows. Labels as in row_masked_sigmoid."""
    return jm.sigmoid_cross_entropy(xw[0], t, xw[1], mask=t >= -1, chunk=5)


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
    with jax.set_mesh(mesh()), pytest.raises(ValueError, match=r"one logit per row as \(\*rows, 1\)"):
        jm.sigmoid_cross_entropy(*jm.global_array((x[:, 0], np.ones(8, np.float32))))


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
        got = [jax.device_get(jax.jit(f)(h)) for f in (plain, free, *attns)]
    params = [jax.tree.leaves(jm.split(m, jm.Param)[0], is_leaf=module.is_variable) for m in (plain, free, attns[1].q_norm, attns[1].k_norm)]
    assert free.scale is None and [len(p) for p in params] == [len(params[0]), len(params[0]) - 1, 0, 0]
    np.testing.assert_array_equal(got[1], got[0])
    np.testing.assert_array_equal(got[3], got[2])


def batch_norm(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """BatchNorm over the mesh's devices, and the batch's variance: with momentum 0, the running one."""
    y, bn = jm.BatchNorm(x.shape[-1], momentum=0.0, axis_name=("data", "fsdp"), dtype=jnp.float32, param_dtype=jnp.float32)(x)
    return y, bn.var.value


@cpu4
def test_batchnorm_axis_name_matches_float64_at_a_large_mean() -> None:
    """BatchNorm(axis_name=...) in a shard_map over four devices matches float64's statistics over the whole batch.

    32 rows of 16 unit normals plus 3e3: E[x^2] - mean^2 in float32 puts the variance off by up to 2.
    """
    axes = ("data", "fsdp")
    x = (np.random.default_rng(0).standard_normal((32, 16)) + 3e3).astype(np.float32)
    wide = x.astype(np.float64)
    with jax.set_mesh(mesh((2, 2), axes)):
        y, var = jax.jit(jax.shard_map(batch_norm, in_specs=jax.P(axes), out_specs=(jax.P(axes), jax.P())))(jm.global_array(x))
    np.testing.assert_allclose(var, wide.var(axis=0), rtol=1e-5)
    np.testing.assert_allclose(y, (wide - wide.mean(axis=0)) / np.sqrt(wide.var(axis=0) + 1e-5), rtol=0, atol=1e-3)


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


def nested(make: Callable[[jax.Array], jm.Block], n: int, key: jax.Array) -> jm.Stacked:
    """n jm.Stackeds of 2 layers each, inside one jm.Stacked."""
    return jm.Stacked(lambda k: jm.Stacked(make, 2, k), n, key)


def layer(stack: Any, i: tuple[int, ...]) -> Any:
    """Layer i of a stack's layers, or of their grads, as one made alone: without the "layers" axes."""
    return jax.tree.map(lambda x: x.replace(value=x.value[i], axes=x.axes[len(i) :]), stack, is_leaf=module.is_variable)


def stacked_and_looped(stack: Any, shape: tuple[int, ...], batch: jax.Array) -> tuple[jm.Block, list[jm.Block]]:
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
    assert stacked.norm1.scale.axes == (*("layers",) * len(shape), None)
    for i, alone in zip(np.ndindex(shape), loop, strict=True):
        for got, want in zip(jax.tree.leaves(stacked), jax.tree.leaves(alone), strict=True):
            np.testing.assert_allclose(got[i], want, rtol=1e-5, atol=1e-6)
    scale = np.linalg.norm(stacked.norm1.scale.value, axis=-1)
    np.testing.assert_allclose(scale, math.sqrt(DIM), rtol=1e-6)
    assert np.abs(stacked.norm1.scale.value - 1).max() > 1e-3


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
        got = jax.device_get(jax.jit(jm.Attention.__call__)(attn, *map(jm.global_array, given)))
    np.testing.assert_allclose(got, plain_attention(jax.device_get(attn), q, given[1 % inputs], given[-1]), rtol=0, atol=1e-5)


class Softmax:
    """Softmax attention in jnp, with no mask, in the layout "bhtk": q, k and v are (batch, heads, seq, head_dim)."""

    layout: ClassVar[str] = "bhtk"

    def __call__(self, q: jax.Array, k: jax.Array, v: jax.Array, mask: Any = None, segment_ids: Any = None, kv_segment_ids: Any = None, *, is_causal: bool, scale: float) -> jax.Array:
        return jnp.einsum("bhqk,bhkd->bhqd", jax.nn.softmax(jnp.einsum("bhqd,bhkd->bhqk", q * scale, k)), v)


def rotated(x: np.ndarray, rope: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """x (batch, seq, heads, head_dim) rotated by rope's tables, (seq, head_dim) or (batch, seq, head_dim), in f64."""
    cos, sin = (np.asarray(r, np.float64)[..., None, :] for r in rope)
    return x * cos + np.roll(x, x.shape[-1] // 2, axis=-1) * sin


def roped_cross_attention(attn: jm.Attention, q: jax.Array, k: jax.Array, q_positions: jax.Array, k_positions: jax.Array) -> jax.Array:
    """attn of q over k, with the rope tables of the queries' and of the keys' positions."""
    return attn(q, k, rope=jm.rope_tables(q_positions, attn.head_dim), kv_rope=jm.rope_tables(k_positions, attn.head_dim))


@cpu4
@pytest.mark.parametrize("impl", [jm.attention.Xla(), Softmax()], ids=["bthk", "bhtk"])
@pytest.mark.parametrize("per_row", [False, True], ids=["one-table", "a-table-per-row"])
def test_cross_attention_rotates_the_queries_and_the_keys_by_their_own_positions(impl: jm.attention.Kernel, per_row: bool) -> None:
    """Cross-attention with rope and kv_rope matches float64 numpy with each side rotated by its own positions.

    4 queries sit after 16 keys, as in a decode step after a cache: the keys at positions 0 to 15 and the queries at
    16 to 19, the same for every row, or shifted by an offset per row (tables of shape (batch, seq, head_dim)). Both
    layouts of the heads take both shapes of table. Cross-attention with only rope raises, and so does a table whose
    positions are not the queries'.
    """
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
        with pytest.raises(ValueError, match="rope and kv_rope together"):
            attn(jm.global_array(q), jm.global_array(k), rope=jm.rope_tables(positions[0], attn.head_dim))
        with pytest.raises(ValueError, match="16 positions for a seq of 4"):
            attn(jm.global_array(q), rope=jm.rope_tables(SEQ, attn.head_dim))
    np.testing.assert_allclose(got, plain_attention(jax.device_get(attn), q, k, k, tables), rtol=0, atol=1e-5)


@cpu4
def test_head_major_weights_go_where_the_heads_of_the_activations_go() -> None:
    """A "bhtk" Attention compiles with no all-to-all under rules that give "act_heads" a mesh axis that the batch takes.

    The batch takes "fsdp", so the heads of the activations are split over "tp" alone, and so are the heads of each
    weight after its reshape. A weight with its heads on "tp" and "fsdp" would move by all-to-all.
    """
    rules = (*jm.DP, ("embed", "fsdp"), ("heads", "tp"), ("act_heads", ("tp", "fsdp")))
    with jax.set_mesh(mesh((1, 2, 2), ("data", "fsdp", "tp"))), jm.rules(rules):
        attn = jax.jit(functools.partial(jm.Attention, DIM, jax.random.key(0), heads=HEADS, kv_heads=HEADS, head_dim=DIM // HEADS, impl=HeadMajor()))()
        x = jm.global_array(np.ones((BATCH, SEQ, DIM), np.float32))
        text = str(jax.jit(jax.value_and_grad(lambda attn, x: jnp.sum(attn(x, is_causal=True) ** 2))).lower(attn, x).compile().as_text())
    assert "all-to-all" not in text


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
