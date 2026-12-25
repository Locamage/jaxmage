"""Save and load checkpoints with Orbax v1. Build an abstract tree under the target mesh to load."""

import asyncio
from collections.abc import Awaitable, Mapping, Sequence
import contextlib
import json
import os
from typing import Any, cast

import jax
from orbax.checkpoint import v1 as ocp

type Json = None | bool | int | float | str | list[Json] | dict[str, Json]
type Path = str | os.PathLike[str]


class PerProcess(ocp.StatefulCheckpointable):
    """Store JSON data for each process in `data/process_{i}-of-{n}.json`. Convert data to JSON before background I/O."""

    def __init__(self, value: Json = None, *, _shared: bool = False) -> None:
        self.value = value
        self._shared = _shared

    def _path(self, directory: ocp.path.Path) -> ocp.path.Path:
        return directory / ("data.json" if self._shared else f"process_{jax.process_index()}-of-{jax.process_count()}.json")

    async def _write(self, directory: ocp.path.PathAwaitingCreation, text: str | None) -> None:
        path = await directory.await_creation()
        if text is not None:
            await asyncio.to_thread(self._path(path).write_text, text)

    async def save(self, directory: ocp.path.PathAwaitingCreation) -> Awaitable[None]:
        return self._write(directory, None if self._shared and jax.process_index() else json.dumps(self.value))

    async def _read(self, path: ocp.path.Path) -> None:
        self.value = json.loads(await asyncio.to_thread(path.read_text))

    async def load(self, directory: ocp.path.Path) -> Awaitable[None]:
        path = self._path(directory)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: {'use load_data for stateful data' if self._shared else 'the data was saved by another number of processes, or not as jm.PerProcess'}")
        return self._read(path)


class _Kept(ocp.training.preservation_policies.PreservationPolicy):
    def should_preserve(self, checkpoints: Sequence[Any], *, context: ocp.training.preservation_policies.PreservationContext) -> list[bool]:
        return [isinstance(ckpt.metrics, Mapping) and bool(ckpt.metrics.get("keep")) for ckpt in checkpoints]


class Checkpoints(contextlib.AbstractContextManager):
    """Manage async checkpoints with Orbax v1 on local disks or `gs://`. Use a `with` block or call `close()`."""

    def __init__(
        self, directory: Path, every: int | None, *, max_to_keep: int = 1, keep_every: int | None = None, step_digits: int | None = None, cleanup_tmp: bool = False, context: ocp.Context | None = None
    ) -> None:
        if (every is not None and every < 1) or max_to_keep < 0 or (keep_every is not None and keep_every < 1) or (step_digits is not None and step_digits < 0):
            raise ValueError(f"invalid checkpoint schedule: every={every}, max_to_keep={max_to_keep}, keep_every={keep_every}, step_digits={step_digits}")
        save_policies = ocp.training.save_decision_policies
        keep_policies = ocp.training.preservation_policies
        when: Any = save_policies.AnySavePolicy(
            [save_policies.PreemptionCheckpointingPolicy()] + ([save_policies.FixedIntervalPolicy(every)] if every is not None else []),
        )
        keep: Any = keep_policies.AnyPreservationPolicy(
            [keep_policies.LatestN(max_to_keep), _Kept()] + ([keep_policies.EveryNSteps(keep_every)] if keep_every is not None else []),
        )
        names = ocp.path.step.standard_name_format(step_format_fixed_length=step_digits)
        self.orbax = ocp.training.Checkpointer(
            os.fspath(directory),
            context=context,
            save_decision_policy=when,
            preservation_policy=keep,
            step_name_format=names,
            cleanup_tmp_directories=cleanup_tmp,
        )
        self._partial = ocp.Context(context)
        self._partial.pytree.loading.partial_load = True

    @property
    def latest(self) -> int | None:
        """Return the latest committed step since open or `orbax.reload()`, or None."""
        return None if self.orbax.latest is None else self.orbax.latest.step

    def save(self, step: int, tree: object, *, data: Json | ocp.StatefulCheckpointable = None, metadata: dict[str, Json] | None = None, force: bool = False, keep: bool = False) -> bool:
        """Start an async save of `tree` when due, or when `force` or `keep` is True. Return True when a save starts."""
        if step < 0:
            raise ValueError(f"step must be >= 0, got {step}")
        if not (force or keep or self.orbax.should_save(step)):
            return False
        items: dict[str, object] = {"state": tree}
        if data is not None:
            items["data"] = data if isinstance(data, ocp.StatefulCheckpointable) else PerProcess(data, _shared=True)
        meta = None if metadata is None else json.loads(json.dumps(metadata))
        self.orbax.save_checkpointables_async(step, items, force=True, overwrite=True, metrics={"keep": True} if keep else None, custom_metadata=meta)
        return True

    def load[T](self, abstract: T, *, step: int | None = None, partial: bool = False) -> T:
        """Load state at `step` (default: latest) with the shape and sharding of `abstract`. Set `partial=True` to load a subset."""
        assert step is None or step >= 0
        self.orbax.wait()
        target: Any = jax.tree.map(lambda leaf: jax.eval_shape(lambda arr: jax.reshard(arr, jax.P()), leaf) if isinstance(leaf, jax.ShapeDtypeStruct) and leaf.sharding is None else leaf, abstract)
        with self._partial if partial else contextlib.nullcontext():
            return cast(T, self.orbax.load(step, target))

    def data(self, step: int | None = None) -> Json:
        """Load JSON `data` at `step` (default: latest). Return None if no data exists."""
        loaded = self.load_data(PerProcess(_shared=True), step=step)
        return None if loaded is None else loaded.value

    def load_data[S: ocp.StatefulCheckpointable](self, into: S, *, step: int | None = None) -> S | None:
        """Load stateful `data` at `step` (default: latest) into `into`. Return None if no data exists."""
        assert step is None or step >= 0
        self.orbax.wait()
        found = self.orbax.latest if step is None else next((ckpt for ckpt in self.orbax.checkpoints if ckpt.step == step), None)
        target = step if found is None else found.step
        return None if target is None or (found is not None and not (found.path / "data").exists()) else self.orbax.load_checkpointables(target, {"data": into})["data"]

    def metadata(self, step: int | None = None) -> dict[str, Json] | None:
        """Return custom metadata at `step` (default: latest) without array loads, or None if none exists."""
        assert step is None or step >= 0
        self.orbax.wait()
        return None if step is None and self.latest is None else cast(dict[str, Json] | None, self.orbax.metadata(step).custom_metadata or None)

    def close(self) -> None:
        """Wait for active saves to finish and close the checkpointer."""
        self.orbax.close()

    def __exit__(self, *exc: object) -> None:
        self.close()
