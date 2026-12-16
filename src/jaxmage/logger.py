"""Non-blocking metric logging to sinks such as Print and WandB."""

import collections
import time
from typing import Any, Protocol, Self

import jax

from jaxmage import optim

type Metrics = dict[str, optim.Scalar]
type Values = dict[str, float]
type _Entry = tuple[int, Metrics, dict[str, optim.Schedule], optim.Count | optim.Scalar, float]


class Sink(Protocol):
    """Metric destination. `open` and `close` are optional."""

    def open(self) -> None:
        return None

    def log(self, step: int, values: Values) -> None: ...

    def close(self, preempted: bool) -> None:
        return None


class Logger:
    """Logs metrics `lag` calls late so device reads do not stall training. Evaluates `host` Schedules on host with numpy."""

    def __init__(self, *sinks: Sink, should_log: bool, lag: int = 3, **host: optim.Schedule) -> None:
        self._sinks = sinks if should_log else ()
        self._lag, self._host = lag, host
        self._queue: collections.deque[_Entry] = collections.deque()
        self._last: tuple[int, float] | None = None
        for sink in self._sinks:
            sink.open()

    def __call__(self, step: int, metrics: Metrics, *, position: optim.Count | optim.Scalar | None = None, **host: optim.Schedule) -> None:
        if not self._sinks:
            return
        at_pos = step if position is None else position
        self._queue.append((step, metrics, self._host | host, at_pos, time.perf_counter()))
        if len(self._queue) > self._lag:
            self._flush(*self._queue.popleft())

    def close(self, preempted: bool = False) -> None:
        while self._queue:
            self._flush(*self._queue.popleft())
        for sink in self._sinks:
            sink.close(preempted)
        self._sinks = ()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _flush(self, step: int, metrics: Metrics, host: dict[str, optim.Schedule], position: optim.Count | optim.Scalar, at: float) -> None:
        pos = position if isinstance(position, (int, float)) else float(position)
        vals = jax.tree.map(float, metrics) | {k: float(v.np(pos)) for k, v in host.items()}
        if self._last is None or step > self._last[0]:
            if self._last is not None:
                vals["step_time"] = (at - self._last[1]) / (step - self._last[0])
            self._last = step, at
        for sink in self._sinks:
            sink.log(step, vals)


class Print(Sink):
    """Prints each step and its metrics on one line."""

    def log(self, step: int, values: Values) -> None:
        print(f"{step}: " + ", ".join(f"{k} {v:.4g}" for k, v in values.items()), flush=True)


class WandB(Sink):
    """Weights & Biases sink. Pass `run_id` to resume a run; extra keyword arguments go to `wandb.init`."""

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
