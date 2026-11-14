"""Checkpoints of a run with Orbax v1. Placement is the caller's: load into an abstract tree made under the mesh."""

import asyncio
from collections.abc import Awaitable, Sequence
import contextlib
import json
from typing import Any, cast

import jax
from orbax.checkpoint import v1 as ocp

type Json = None | bool | int | float | str | list[Json] | dict[str, Json]


class PerProcess(ocp.StatefulCheckpointable):
    """Checkpoint data that is this process's own JSON value, such as its data cursor in a multi-host job.

    Each process writes and reads data/process_{i}-of-{n}.json, the layout of Grain's iterators. The value is taken
    when save is called.

    Attributes:
        value: This process's JSON value: what save writes, and what load read.

    Raises:
        FileNotFoundError: On load, if this process's file is missing: the process count changed, or the data was not
            saved as a PerProcess.
    """

    def __init__(self, value: Json = None) -> None:
        self.value: Any = value

    def file(self, directory: ocp.path.Path) -> ocp.path.Path:
        return directory / f"process_{jax.process_index()}-of-{jax.process_count()}.json"

    async def save(self, directory: ocp.path.PathAwaitingCreation) -> Awaitable[None]:
        text = json.dumps(self.value)

        async def write() -> None:
            await asyncio.to_thread(self.file(await directory.await_creation()).write_text, text)

        return write()

    async def load(self, directory: ocp.path.Path) -> Awaitable[None]:
        path = self.file(directory)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: the data was saved by another number of processes, or not as jm.PerProcess")

        async def read() -> None:
            self.value = json.loads(await asyncio.to_thread(path.read_text))

        return read()


class Kept(ocp.training.preservation_policies.PreservationPolicy):
    """An Orbax preservation policy that keeps the checkpoints whose metrics have a true "keep".

    Orbax writes a checkpoint's metrics in its folder and reads them when it opens the run, so a job that starts again
    keeps them too.
    """

    def should_preserve(self, checkpoints: Sequence[Any], *, context: ocp.training.preservation_policies.PreservationContext) -> list[bool]:
        return [bool(c.metrics and c.metrics.get("keep")) for c in checkpoints]


class Checkpoints:
    """The checkpoints of a run, with Orbax v1's Checkpointer: saves a train state (any pytree) and loads it back.

    Call close when done: it commits the saves in flight, which are lost if Python exits without it. An eval job
    opens the run too and calls orbax.reload to see the steps saved since.

    Args:
        directory: An absolute path or a gs:// URL.
        every: Save every `every` steps and at a preemption; each process decides alone (see docs/performance.md
            for why there is no time-based interval). None saves only at a preemption and on save's force or keep,
            as for saves at points that the caller picks, such as fractions of the examples seen. Then give the same
            force and keep on every process.
        max_to_keep: How many of the latest checkpoints stay, next to those kept for good: by keep_every, or by
            save's keep=True.
        keep_every: Also keep for good the checkpoints of steps that are multiples of this, or None for none.
        step_digits: Name the step folders with this many digits, zero-padded (000012), so that they sort as text, or
            None for plain numbers.
            Every job that opens the run must give the same value: with another, it finds no checkpoints.
        cleanup_tmp: Delete the tmp folders of saves that never committed. Orbax starts this on opening and finishes it
            before the first save. Set it in the training job only: a job that only reads, such as an eval job, must
            leave it False, or it deletes the saves in flight.
        context: Orbax's options.

    Attributes:
        orbax: The Orbax Checkpointer, for reload, wait, should_save and the rest of its API.
    """

    def __init__(
        self,
        directory: str,
        every: int | None,
        *,
        max_to_keep: int = 1,
        keep_every: int | None = None,
        step_digits: int | None = None,
        cleanup_tmp: bool = False,
        context: ocp.Context | None = None,
    ) -> None:
        decisions, preservation = ocp.training.save_decision_policies, ocp.training.preservation_policies
        interval = [] if every is None else [decisions.FixedIntervalPolicy(every)]
        when: Any = decisions.AnySavePolicy([*interval, decisions.PreemptionCheckpointingPolicy()])
        policies: list[Any] = [preservation.LatestN(max_to_keep), Kept()] + ([] if keep_every is None else [preservation.EveryNSteps(keep_every)])
        keep: Any = preservation.AnyPreservationPolicy(policies)
        names = None if step_digits is None else ocp.path.step.standard_name_format(step_format_fixed_length=step_digits)
        self.orbax = ocp.training.Checkpointer(directory, context=context, save_decision_policy=when, preservation_policy=keep, step_name_format=names, cleanup_tmp_directories=cleanup_tmp)
        self._partial = ocp.Context(context)
        self._partial.pytree.loading.partial_load = True

    @property
    def latest(self) -> int | None:
        """The latest step this saved or found on disk (as of opening or the last orbax.reload), or None before the first."""
        found = self.orbax.latest
        return None if found is None else found.step

    def _find(self, step: int | None) -> ocp.training.CheckpointMetadata | None:
        """Returns the Orbax metadata of the latest checkpoint (or step's), or None before the first."""
        return None if step is None and self.latest is None else self.orbax.metadata(step)

    def save(self, step: int, tree: Any, *, data: Json | ocp.StatefulCheckpointable = None, metadata: dict[str, Json] | None = None, force: bool = False, keep: bool = False) -> None:
        """Saves tree asynchronously every `every` steps (if not None) and at a preemption, or now on force or keep.

        Args:
            step: The step.
            tree: The train state.
            data: The data pipeline's state: a JSON value, written by the primary process; a jm.PerProcess of this
                process's JSON value, or a Grain iterator, whose state each process writes; or None.
            metadata: A dict of JSON values (Orbax's custom metadata), written by the primary process, or None.
            force: Save now.
            keep: Save now, and keep this checkpoint for good, such as the one at the end of an epoch or at an
                evaluation: no save of a later step deletes it, in this job or in one that opens the run again. Orbax
                records it as the checkpoint's metrics {"keep": true}. A later save of the same step without keep
                replaces the checkpoint, and the mark with it.
        """
        if force or keep or self.orbax.should_save(step):
            items = {"state": tree} if data is None else {"state": tree, "data": data}
            self.orbax.save_checkpointables_async(step, items, force=True, overwrite=True, metrics={"keep": True} if keep else None, custom_metadata=metadata)

    def load[T](self, abstract: T, *, step: int | None = None, partial: bool = False) -> T:
        """Returns the train state saved at step, shaped, typed and placed as abstract.

        Args:
            abstract: A tree of jax.ShapeDtypeStruct with shardings, as jax.eval_shape(init) makes under the mesh.
            step: The checkpoint's step, or None for the latest.
            partial: Whether abstract may be part of the saved state, as {"model": jax.eval_shape(lambda: model)} for
                a saved Optimizer's weights when fine-tuning. Leaves the checkpoint lacks come back as abstract's.
        """
        target: Any = abstract
        with self._partial if partial else contextlib.nullcontext():
            return cast(T, self.orbax.load(step, target))

    def data(self, step: int | None = None, into: ocp.StatefulCheckpointable | None = None) -> Any:
        """Returns the data saved with the latest checkpoint (or step's), or None if there is none.

        Args:
            step: The checkpoint's step, or None for the latest.
            into: None to return the JSON value parsed from disk; a jm.PerProcess or a Grain iterator to restore in
                place, and return.
        """
        found = self._find(step)
        if found is None or not (found.path / "data").exists():
            return None
        return self.orbax.load_checkpointables(found.step, {"data": into})["data"]

    def metadata(self, step: int | None = None) -> dict[str, Any] | None:
        """Returns the latest checkpoint's (or step's) metadata dict, without loading arrays, or None if there is none."""
        found = self._find(step)
        return None if found is None else cast(dict[str, Any] | None, found.custom_metadata or None)

    def close(self) -> None:
        """Waits for the saves in flight to commit, and closes the Checkpointer."""
        self.orbax.close()
