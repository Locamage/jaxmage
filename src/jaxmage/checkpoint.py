"""Async Orbax v1 checkpointing. Load checkpoints into an abstract tree built under the target mesh."""

import asyncio
from collections.abc import Awaitable, Sequence
import contextlib
import dataclasses
import json
from typing import Any, Self, cast

import jax
from orbax.checkpoint import v1 as ocp

type Json = None | bool | int | float | str | list[Json] | dict[str, Json]


@dataclasses.dataclass
class PerProcess(ocp.StatefulCheckpointable):
    """Per-process JSON data saved as `data/process_{i}-of-{n}.json`. Serializes eagerly before background I/O."""

    value: Any = None

    def _path(self, directory: ocp.path.Path) -> ocp.path.Path:
        return directory / f"process_{jax.process_index()}-of-{jax.process_count()}.json"

    async def save(self, directory: ocp.path.PathAwaitingCreation) -> Awaitable[None]:
        text = json.dumps(self.value)

        async def write() -> None:
            await asyncio.to_thread(self._path(await directory.await_creation()).write_text, text)

        return write()

    async def load(self, directory: ocp.path.Path) -> Awaitable[None]:
        path = self._path(directory)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: the data was saved by another number of processes, or not as jm.PerProcess")

        async def read() -> None:
            self.value = json.loads(await asyncio.to_thread(path.read_text))

        return read()


class _Kept(ocp.training.preservation_policies.PreservationPolicy):
    def should_preserve(self, checkpoints: Sequence[Any], *, context: ocp.training.preservation_policies.PreservationContext) -> list[bool]:
        return [bool(c.metrics and c.metrics.get("keep")) for c in checkpoints]


class Checkpoints:
    """Async checkpoint manager backed by Orbax v1 (local paths or `gs://`). Use as a context manager or call `close()`."""

    def __init__(
        self, directory: str, every: int | None, *, max_to_keep: int = 1, keep_every: int | None = None, step_digits: int | None = None, cleanup_tmp: bool = False, context: ocp.Context | None = None
    ) -> None:
        if every is not None and every < 1:
            raise ValueError(f"every must be at least 1, got {every}")
        if max_to_keep < 0:
            raise ValueError(f"max_to_keep must be non-negative, got {max_to_keep}")
        if keep_every is not None and keep_every < 1:
            raise ValueError(f"keep_every must be at least 1, got {keep_every}")
        if step_digits is not None and step_digits < 1:
            raise ValueError(f"step_digits must be at least 1, got {step_digits}")
        dp, pp = ocp.training.save_decision_policies, ocp.training.preservation_policies
        save_policies: list[Any] = [dp.PreemptionCheckpointingPolicy()]
        if every is not None:
            save_policies.append(dp.FixedIntervalPolicy(every))
        keep_policies: list[Any] = [pp.LatestN(max_to_keep), _Kept()]
        if keep_every is not None:
            keep_policies.append(pp.EveryNSteps(keep_every))
        when: Any = dp.AnySavePolicy(save_policies)
        keep: Any = pp.AnyPreservationPolicy(keep_policies)
        names = None if step_digits is None else ocp.path.step.standard_name_format(step_format_fixed_length=step_digits)
        self.orbax = ocp.training.Checkpointer(directory, context=context, save_decision_policy=when, preservation_policy=keep, step_name_format=names, cleanup_tmp_directories=cleanup_tmp)
        self._partial = ocp.Context(context)
        self._partial.pytree.loading.partial_load = True

    @property
    def latest(self) -> int | None:
        """Returns the latest committed step (as of open or last `orbax.reload()`), or None."""
        return None if (found := self.orbax.latest) is None else found.step

    def save(self, step: int, tree: Any, *, data: Json | ocp.StatefulCheckpointable = None, metadata: dict[str, Json] | None = None, force: bool = False, keep: bool = False) -> bool:
        """Starts an async save of `tree` if due, or if `force` or `keep` is True. Returns True if a save started."""
        if step < 0:
            raise ValueError(f"step must be non-negative, got {step}")
        if not (force or keep or self.orbax.should_save(step)):
            return False
        items = {"state": tree} if data is None else {"state": tree, "data": data}
        self.orbax.save_checkpointables_async(step, items, force=True, overwrite=True, metrics={"keep": True} if keep else None, custom_metadata=metadata)
        return True

    def load[T](self, abstract: T, *, step: int | None = None, partial: bool = False) -> T:
        """Loads state at `step` (default: latest) shaped and placed like `abstract`. Set `partial=True` to load a subset."""
        with self._partial if partial else contextlib.nullcontext():
            return cast(T, self.orbax.load(step, cast(Any, abstract)))

    def data(self, step: int | None = None, into: ocp.StatefulCheckpointable | None = None) -> Any:
        """Loads `data` saved at `step` (default: latest) into `into` or as JSON. Returns None if absent."""
        found = self.orbax.latest if step is None else next((c for c in self.orbax.checkpoints if c.step == step), None)
        if found is None or not (found.path / "data").exists():
            return None
        return self.orbax.load_checkpointables(found.step, {"data": into})["data"]

    def metadata(self, step: int | None = None) -> dict[str, Any] | None:
        """Returns custom metadata saved at `step` (default: latest) without loading arrays, or None if absent."""
        if step is None and self.latest is None:
            return None
        return cast(dict[str, Any] | None, self.orbax.metadata(step).custom_metadata or None)

    def close(self) -> None:
        """Waits for in-flight saves to commit and closes the Checkpointer."""
        self.orbax.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
