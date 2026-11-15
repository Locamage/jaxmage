"""Logging metrics without stalling the accelerator, to sinks such as Print and WandB."""

import collections
import time
from typing import Any, Protocol

import jax
import numpy as np

from jaxmage import optim

type Metrics = dict[str, optim.Scalar]
type Values = dict[str, float]


class Sink(Protocol):
    """Where a Logger's metrics go. open and close do nothing unless a Sink overrides them."""

    def open(self) -> None:
        return None

    def log(self, step: int, values: Values) -> None: ...

    def close(self, preempted: bool) -> None:
        return None


class Logger:
    """Logs metrics lag calls late, so it reads them while later steps run on the accelerator.

    Args:
        *sinks: Where the values go.
        should_log: Whether this process logs, as jax.process_index() == 0 for one copy.
        lag: How many calls a step's metrics wait before they are read.
        **host: Schedules logged with every step, by their numpy versions, so nothing comes off the accelerator (a
            constant as jm.constant(x)). They are read at the step, or at the position that the call gives, as
            Optimizer.update reads them. A call's host schedule cannot be named position.
    """

    def __init__(self, *sinks: Sink, should_log: bool, lag: int = 3, **host: optim.Schedule) -> None:
        self._sinks = sinks if should_log else ()
        self._lag, self._host = lag, host
        self._queue: collections.deque[tuple[int, Metrics, dict[str, optim.Schedule], float, optim.Count | optim.Scalar | None]] = collections.deque()
        self._last: tuple[int, float] | None = None
        for sink in self._sinks:
            sink.open()

    def __call__(self, step: int, metrics: Metrics, *, position: optim.Count | optim.Scalar | None = None, **host: optim.Schedule) -> None:
        """Queues step's metrics, and logs those of lag calls before.

        Args:
            step: The step.
            metrics: Scalars, read lag calls later.
            position: Where to read the host schedules instead of at step, as given to Optimizer.update: a number or a
                scalar on the accelerator, read lag calls later too. It reads an int as an int and a float as a float.
            **host: More host schedules, for this step only.
        """
        self._queue.append((step, metrics, self._host | host, time.perf_counter(), position))
        if len(self._queue) > self._lag:
            self._flush(*self._queue.popleft())

    def close(self, preempted: bool = False) -> None:
        while self._queue:
            self._flush(*self._queue.popleft())
        for sink in self._sinks:
            sink.close(preempted)
        self._sinks = ()

    def _flush(self, step: int, metrics: Metrics, host: dict[str, optim.Schedule], at: float, position: optim.Count | optim.Scalar | None) -> None:
        if not self._sinks:
            return
        vals = jax.tree.map(float, metrics)
        where = step if position is None else np.asarray(position).item()
        vals |= {k: float(v.np(where)) for k, v in host.items()}
        if self._last is not None and step > self._last[0]:
            vals["step_time"] = (at - self._last[1]) / (step - self._last[0])
        if self._last is None or step > self._last[0]:
            self._last = step, at
        for sink in self._sinks:
            sink.log(step, vals)


class Print(Sink):
    """A Sink that prints each step and its values on one line."""

    def log(self, step: int, values: Values) -> None:
        print(f"{step}: " + ", ".join(f"{k} {v:.4g}" for k, v in values.items()), flush=True)


class WandB(Sink):
    """A Sink for Weights & Biases.

    Args:
        project: The W&B project.
        run_id: The run to continue after a restart, or None for a new run.
        **init: Other arguments of wandb.init, as config=.
    """

    def __init__(self, project: str, run_id: str | None = None, **init: Any) -> None:
        self._init: dict[str, Any] = {"project": project, "id": run_id, "resume": "allow"} | init

    def open(self) -> None:
        import wandb

        self.run = wandb.init(**self._init)

    def log(self, step: int, values: Values) -> None:
        self.run.log(values, step=step)

    def close(self, preempted: bool) -> None:
        if preempted:
            self.run.mark_preempting()
        self.run.finish(exit_code=143 if preempted else 0)
