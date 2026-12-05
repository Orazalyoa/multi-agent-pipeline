"""The shape of what flows through the graph.

Two design notes that matter for the measurements:

* ``results`` is **append-only**. A retry does not overwrite the failed attempt,
  it adds a new one. The Judge reads the latest attempt per subtask; the benchmark
  reads the whole log, which is how "recovered after a fault" can be counted at
  all.
* ``operator.add`` is the reducer on anything parallel Workers write. Two Workers
  finishing in the same superstep must not race to replace a dict.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict


@dataclass(frozen=True)
class Subtask:
    """One service to migrate. ``check`` is machine-verifiable by construction."""

    id: str
    service: str
    legacy: dict[str, Any]


@dataclass(frozen=True)
class WorkerResult:
    """What one Worker attempt produced.

    ``ok`` means the plan parsed, passed the guardrails, applied cleanly and the
    output satisfied the v2 schema. It does **not** mean the output is correct --
    the Worker has no access to the expected config, and neither does the Judge.
    """

    subtask_id: str
    attempt: int
    ok: bool
    config: dict[str, Any] | None = None
    failure: str | None = None
    detail: str = ""
    guardrail: str | None = None
    llm_calls: int = 1
    duration_s: float = 0.0
    plan_size: int = 0


@dataclass(frozen=True)
class Verdict:
    subtask_id: str
    accepted: bool
    reason: str


@dataclass
class Telemetry:
    """Everything the benchmark needs out of one job run."""

    job_id: str
    config: str = ""
    claimed_success: bool = False
    actual_success: bool = False
    subtasks: int = 0
    accepted: int = 0
    llm_calls: int = 0
    graph_steps: int = 0
    retries: int = 0
    faults_injected: int = 0
    recovered_subtasks: int = 0
    faulted_subtasks: int = 0
    guardrail_hits: dict[str, int] = field(default_factory=dict)
    failures: dict[str, int] = field(default_factory=dict)
    wall_clock_s: float = 0.0
    aborted: str | None = None

    @property
    def false_accept(self) -> bool:
        """Claimed the job was done while at least one config was wrong.

        The expensive kind of failure: nothing in the pipeline's own output says
        anything is amiss. This is the column the ``no-judge`` ablation exists for.
        """
        return self.claimed_success and not self.actual_success


class PipelineState(TypedDict, total=False):
    job_id: str
    subtasks: list[Subtask]
    results: Annotated[list[WorkerResult], operator.add]
    verdicts: list[Verdict]
    retry_ids: list[str]
    attempts: dict[str, int]
    rounds: int
    aborted: str | None


def latest_results(results: list[WorkerResult]) -> dict[str, WorkerResult]:
    """The newest attempt per subtask, which is what the Judge rules on."""
    newest: dict[str, WorkerResult] = {}
    for result in results:
        current = newest.get(result.subtask_id)
        if current is None or result.attempt >= current.attempt:
            newest[result.subtask_id] = result
    return newest
