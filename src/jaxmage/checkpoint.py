"""Checkpoints of a run with Orbax v1. Placement is the caller's: load into an abstract tree made under the mesh."""

from typing import Any, cast

from orbax.checkpoint import v1 as ocp

type Json = None | bool | int | float | str | list[Json] | dict[str, Json]


class Checkpoints:
    """The checkpoints of a run, with Orbax v1's Checkpointer: saves a train state (any pytree, such as an Optimizer) and loads it back.

    Call close when done: it commits the saves in flight, which are lost if Python exits without it. An eval job
    opens the run too and calls reload to see the steps saved since. As with Orbax's own Checkpointer, the tmp
    folders of saves that never committed stay on disk.

    Args:
        directory: An absolute path or a gs:// URL.
        every: Save every `every` steps and at a preemption; each process decides alone (see docs/performance.md
            for why there is no time-based interval).
        max_to_keep: How many of the latest checkpoints stay.
        keep_every: Also keep for good the checkpoints of steps that are multiples of this, or None for none.
        context: Orbax's options.
    """

    def __init__(self, directory: str, every: int, *, max_to_keep: int = 1, keep_every: int | None = None, context: ocp.Context | None = None) -> None:
        decisions, preservation = ocp.training.save_decision_policies, ocp.training.preservation_policies
        when: Any = decisions.AnySavePolicy([decisions.FixedIntervalPolicy(every), decisions.PreemptionCheckpointingPolicy()])
        latest = preservation.LatestN(max_to_keep)
        keep: Any = latest if keep_every is None else preservation.AnyPreservationPolicy([latest, preservation.EveryNSteps(keep_every)])
        self.orbax = ocp.training.Checkpointer(directory, context=context, save_decision_policy=when, preservation_policy=keep)
        self._partial = ocp.Context(context)
        self._partial.pytree.loading.partial_load = True

    @property
    def latest(self) -> int | None:
        """The latest step this saved or found on disk (as of opening or the last reload), or None before the first."""
        found = self.orbax.latest
        return None if found is None else found.step

    def _find(self, step: int | None) -> ocp.training.CheckpointMetadata | None:
        """Returns the Orbax metadata of the latest checkpoint (or step's), or None before the first."""
        return None if step is None and self.latest is None else self.orbax.metadata(step)

    def save(self, step: int, tree: Any, *, data: Json | ocp.StatefulCheckpointable = None, metadata: dict[str, Json] | None = None, force: bool = False) -> None:
        """Saves tree asynchronously every `every` steps and at a preemption, or now on force.

        Args:
            step: The step.
            tree: The train state.
            data: The data pipeline's state: a JSON value, written by the primary process, or a Grain iterator, whose
                state each process writes; or None.
            metadata: A dict of JSON values (Orbax's custom metadata), written by the primary process, or None.
            force: Save now.
        """
        if force or self.orbax.should_save(step):
            items = {"state": tree} if data is None else {"state": tree, "data": data}
            self.orbax.save_checkpointables_async(step, items, force=True, overwrite=True, custom_metadata=metadata)

    def load[T](self, abstract: T, *, step: int | None = None, partial: bool = False) -> T:
        """Returns the train state saved at step, shaped, typed and placed as abstract.

        Args:
            abstract: A tree of jax.ShapeDtypeStruct with shardings, as jax.eval_shape(init) makes under the mesh.
            step: The checkpoint's step, or None for the latest.
            partial: Whether abstract may be part of the saved state, as {"model": jax.eval_shape(lambda: model)} for
                a saved Optimizer's weights when fine-tuning. Leaves the checkpoint lacks come back as abstract's.
        """
        target: Any = abstract
        if not partial:
            return cast(T, self.orbax.load(step, target))
        with self._partial:
            return cast(T, self.orbax.load(step, target))

    def data(self, step: int | None = None, into: ocp.StatefulCheckpointable | None = None) -> Any:
        """Returns the data saved with the latest checkpoint (or step's), or None if there is none.

        Args:
            step: The checkpoint's step, or None for the latest.
            into: None to return the JSON value parsed from disk; a Grain iterator to restore in place, and return.
        """
        found = self._find(step)
        if found is None or not (found.path / "data").exists():
            return None
        return self.orbax.load_checkpointables(found.step, {"data": into})["data"]

    def metadata(self, step: int | None = None) -> dict[str, Any] | None:
        """Returns the metadata dict saved with the latest checkpoint (or step's), or None if there is none."""
        found = self._find(step)
        return None if found is None else cast(dict[str, Any] | None, found.custom_metadata or None)

    def reload(self) -> None:
        """Lists the steps on disk again, to see those saved since opening."""
        self.orbax.reload()

    def wait(self) -> None:
        """Blocks until every save in flight is committed."""
        self.orbax.wait()

    def close(self) -> None:
        """Waits for the saves in flight to commit, and closes the Checkpointer."""
        self.orbax.close()
