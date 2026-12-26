"""Log metrics without blocking to sinks such as Print and WandB."""

import collections
import time
from typing import Any, Self

import jax

from jaxmage import optim

type Metrics = dict[str, optim.Scalar]
type Values = dict[str, float]


class Sink:
    """Receive logged metrics. Override `open` and `close` when needed."""

    def open(self) -> None: ...
    def log(self, step: int, values: Values) -> None: ...
    def close(self, preempted: bool) -> None: ...


class Logger:
    """Log metrics `lag` calls late so device reads do not stall training. Evaluate `host` Schedules on host with numpy."""

    def __init__(self, *sinks: Sink, should_log: bool, lag: int = 3, **host: optim.Schedule) -> None:
        if lag < 0:
            raise ValueError(f"lag must be >= 0, got {lag}")
        assert all(isinstance(sink, Sink) for sink in sinks)
        self._sinks = sinks if should_log else ()
        self._lag = lag
        self._host = host
        self._queue: collections.deque[tuple[int, Metrics, dict[str, optim.Schedule], Any, float]] = collections.deque()
        self._last: tuple[int, float] | None = None
        for sink in self._sinks:
            sink.open()

    def __call__(self, step: int, metrics: Metrics, *, position: optim.Count | optim.Scalar | None = None, **host: optim.Schedule) -> None:
        assert step >= 0
        if self._sinks:
            self._queue.append((step, dict(metrics), self._host | host, step if position is None else position, time.perf_counter()))
            self._drain(self._lag)

    def close(self, preempted: bool = False) -> None:
        """Flush queued metrics and close all sinks."""
        self._drain(0)
        for sink in self._sinks:
            sink.close(preempted)
        self._sinks = ()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        if exc[0] is not None:
            self._queue.clear()
        self.close()

    def _drain(self, keep: int) -> None:
        while len(self._queue) > keep:
            step, metrics, host, position, timestamp = self._queue.popleft()
            host_metrics, host_pos = jax.device_get((metrics, position))
            pos = host_pos.item() if hasattr(host_pos, "item") else host_pos
            values = jax.tree.map(float, host_metrics) | {name: float(sched.np(pos)) for name, sched in host.items()}
            if self._last is not None and step > self._last[0]:
                values["step_time"] = (timestamp - self._last[1]) / (step - self._last[0])
            self._last = (step, timestamp) if self._last is None or step > self._last[0] else self._last
            for sink in self._sinks:
                sink.log(step, values)


class Print(Sink):
    """Print each step and its metrics on one line."""

    def log(self, step: int, values: Values) -> None:
        print(f"{step}: " + ", ".join(f"{name} {value:.4g}" for name, value in values.items()), flush=True)


class WandB(Sink):
    """Send metrics to Weights & Biases. Pass `run_id` to resume a run; extra keyword arguments go to `wandb.init`."""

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
