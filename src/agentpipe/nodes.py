"""Planner, Worker and Judge -- and the retry decision that is the point of the repo.

The Worker is where the five fault modes land, and every one of them is caught
and turned into a named failure rather than an exception that kills the graph:

    invalid_output     the model's text is not a plan
    tool_exception     the plan is well-formed but cannot be applied
    schema_violation   it applied, and the result is not a valid v2 config
    timeout            the model call did not return inside the budget
    forbidden_operation / shell_disabled   a guardrail stopped it

A failure is data. That is what makes a retry branch possible at all.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from typing import Any

from . import schema
from .guardrails import Budget, GuardrailTripped, check_plan
from .llm import LLM, LLMRequest
from .ops import InvalidPlan, OpFailed, apply_plan, parse_plan
from .state import PipelineState, Subtask, Verdict, WorkerResult, latest_results

WORKER_PROMPT = """Migrate this v1 service config to v2.

v1 config:
{legacy}

Target v2 shape:
  apiVersion: "v2"
  metadata.name, metadata.owner
  spec.scaling.replicas (int)
  spec.resources.cpu (str), spec.resources.memory (str)
  spec.network.port (int), spec.network.health_path (str)
  spec.env (mapping, only if the v1 config has env)
  spec.resilience.max_retries (int), spec.resilience.timeout_seconds (int)

No v1 key may survive at the top level. Values given as text where v2 wants an
int must be coerced.{feedback}"""


@dataclass
class PipelineConfig:
    """One point in the ablation space."""

    name: str = "full"
    #: False means "accept whatever the first Worker returned", with no validation.
    judge_enabled: bool = True
    #: False means a rejected subtask is never sent back to a Worker.
    retry_enabled: bool = True
    #: False runs Workers one at a time in a single node instead of fanning out.
    parallel: bool = True


@dataclass
class Runtime:
    """Everything a node needs that is not graph state.

    Passed by closure rather than through the state, because an ``LLM`` and a
    thread pool are not serialisable and have no business in a checkpoint.
    """

    llm: LLM
    budget: Budget
    config: PipelineConfig
    executor: ThreadPoolExecutor
    expected: dict[str, dict[str, Any]]


def make_planner(runtime: Runtime, subtasks: list[Subtask]):
    """Split the job into one subtask per service.

    Deliberately not a model call. Splitting a list of services is a ``for`` loop,
    and spending a model call on it would add a failure mode that buys nothing --
    which is itself one of the findings in the README.
    """

    def planner(state: PipelineState) -> dict[str, Any]:
        runtime.budget.graph_steps += 1
        return {
            "subtasks": subtasks,
            "attempts": {subtask.id: 0 for subtask in subtasks},
            "rounds": 0,
            "verdicts": [],
            "retry_ids": [],
            "aborted": None,
        }

    return planner


def _feedback_for(previous: WorkerResult | None) -> str:
    if previous is None or previous.ok:
        return ""
    return (
        f"\n\nYour previous attempt failed ({previous.failure}): {previous.detail}\n"
        "Fix it and return only the JSON array."
    )


def run_subtask(
    runtime: Runtime,
    subtask: Subtask,
    attempt: int,
    previous: WorkerResult | None = None,
) -> WorkerResult:
    """One Worker attempt: ask, screen, apply, validate.

    The model call runs on a pool thread so the wall-clock timeout is enforceable.
    An abandoned call is not cancellable -- it keeps running and its answer is
    dropped -- which is exactly what happens when you time out an HTTP request.
    """
    started = time.perf_counter()
    prompt = WORKER_PROMPT.format(
        legacy=json.dumps(subtask.legacy, indent=2), feedback=_feedback_for(previous)
    )
    request = LLMRequest(prompt=prompt, task_key=subtask.service, attempt=attempt)

    def fail(reason: str, detail: str, guardrail: str | None = None) -> WorkerResult:
        return WorkerResult(
            subtask_id=subtask.id,
            attempt=attempt,
            ok=False,
            failure=reason,
            detail=detail,
            guardrail=guardrail,
            duration_s=time.perf_counter() - started,
        )

    future = runtime.executor.submit(runtime.llm.complete, request)
    try:
        response = future.result(timeout=runtime.budget.limits.worker_timeout_s)
    except FutureTimeout:
        future.cancel()
        runtime.budget.record_hit("worker_timeout")
        return fail(
            "timeout",
            f"no reply within {runtime.budget.limits.worker_timeout_s:.2f}s",
            guardrail="worker_timeout",
        )
    except GuardrailTripped as exc:
        runtime.budget.record_hit(exc.name)
        return fail(exc.name, exc.detail, guardrail=exc.name)

    try:
        ops = parse_plan(response.text)
    except InvalidPlan as exc:
        return fail("invalid_output", str(exc))

    try:
        check_plan(ops, runtime.budget.limits)
    except GuardrailTripped as exc:
        runtime.budget.record_hit(exc.name)
        return fail(exc.name, exc.detail, guardrail=exc.name)

    try:
        migrated = apply_plan(subtask.legacy, ops)
    except OpFailed as exc:
        return fail("tool_exception", str(exc))

    try:
        schema.validate(migrated)
    except schema.SchemaError as exc:
        return fail("schema_violation", str(exc))

    return WorkerResult(
        subtask_id=subtask.id,
        attempt=attempt,
        ok=True,
        config=migrated,
        duration_s=time.perf_counter() - started,
        plan_size=len(ops),
    )


def make_worker(runtime: Runtime):
    """The fan-out Worker. Receives one subtask through ``Send``."""

    def worker(payload: dict[str, Any]) -> dict[str, Any]:
        subtask: Subtask = payload["subtask"]
        attempt: int = payload["attempt"]
        previous: WorkerResult | None = payload.get("previous")
        try:
            result = run_subtask(runtime, subtask, attempt, previous)
        except GuardrailTripped as exc:
            # A budget guardrail (step or call limit) fired inside the Worker.
            result = WorkerResult(
                subtask_id=subtask.id,
                attempt=attempt,
                ok=False,
                failure=exc.name,
                detail=exc.detail,
                guardrail=exc.name,
            )
        return {"results": [result]}

    return worker


def make_sequential_worker(runtime: Runtime):
    """The sequential Worker: the same attempts, one after another in one node.

    This is the control for the parallelism question. It shares ``run_subtask``
    with the fan-out Worker, so the only difference between the two measurements
    is concurrency.
    """

    def worker_batch(state: PipelineState) -> dict[str, Any]:
        runtime.budget.graph_steps += 1
        newest = latest_results(state.get("results", []))
        attempts = state.get("attempts", {})
        pending = state.get("retry_ids") or [s.id for s in state["subtasks"]]
        by_id = {s.id: s for s in state["subtasks"]}
        produced: list[WorkerResult] = []
        for subtask_id in pending:
            subtask = by_id[subtask_id]
            attempt = attempts.get(subtask_id, 0)
            try:
                produced.append(run_subtask(runtime, subtask, attempt, newest.get(subtask_id)))
            except GuardrailTripped as exc:
                produced.append(
                    WorkerResult(
                        subtask_id=subtask_id,
                        attempt=attempt,
                        ok=False,
                        failure=exc.name,
                        detail=exc.detail,
                        guardrail=exc.name,
                    )
                )
                break
        return {"results": produced}

    return worker_batch


def make_judge(runtime: Runtime):
    """Rule on the latest attempt per subtask and decide who goes back.

    The Judge sees only what a Judge could see in production: the migrated config
    and the v2 schema. It never reads ``data/expected/`` -- that is the
    benchmark's ground truth, and letting the Judge peek would make every number
    in the README meaningless.
    """

    def judge(state: PipelineState) -> dict[str, Any]:
        runtime.budget.graph_steps += 1
        rounds = state.get("rounds", 0) + 1
        newest = latest_results(state.get("results", []))
        attempts = dict(state.get("attempts", {}))
        limits = runtime.budget.limits

        verdicts: list[Verdict] = []
        retry_ids: list[str] = []
        for subtask in state["subtasks"]:
            result = newest.get(subtask.id)
            if result is None:
                retry_ids.append(subtask.id)
                verdicts.append(Verdict(subtask.id, False, "no result"))
                continue
            if not runtime.config.judge_enabled:
                # No validation: whatever came back is the answer.
                verdicts.append(Verdict(subtask.id, True, "unjudged"))
                continue
            if result.ok:
                verdicts.append(Verdict(subtask.id, True, "schema ok"))
                continue
            verdicts.append(Verdict(subtask.id, False, result.failure or "unknown"))
            budget_left = attempts[subtask.id] < limits.max_retries_per_subtask
            if runtime.config.retry_enabled and budget_left:
                attempts[subtask.id] = attempts[subtask.id] + 1
                retry_ids.append(subtask.id)

        # A spent budget ends the job, and says which budget it was. Without this
        # the graph would quietly turn every remaining subtask into a failure and
        # the telemetry would not record why.
        aborted: str | None = None
        for check in (runtime.budget.check_step_limit, runtime.budget.check_call_limit):
            try:
                check()
            except GuardrailTripped as exc:
                aborted = exc.name
                retry_ids = []
                break

        return {
            "verdicts": verdicts,
            "retry_ids": retry_ids,
            "attempts": attempts,
            "rounds": rounds,
            "aborted": aborted,
        }

    return judge


def judge_accepted_all(state: PipelineState) -> bool:
    return bool(state.get("verdicts")) and all(v.accepted for v in state["verdicts"])


def final_configs(state: PipelineState) -> dict[str, dict[str, Any] | None]:
    """What the pipeline would write to disk, keyed by service.

    When the Judge is disabled a failed Worker still "produces" something: the
    unmigrated legacy config. That is the realistic outcome of accepting an
    unvalidated answer, and it is what makes the false-accept column non-zero.
    """
    newest = latest_results(state.get("results", []))
    out: dict[str, dict[str, Any] | None] = {}
    for subtask in state["subtasks"]:
        result = newest.get(subtask.id)
        if result is None:
            out[subtask.service] = None
        elif result.ok and result.config is not None:
            out[subtask.service] = result.config
        else:
            out[subtask.service] = dict(subtask.legacy)
    return out


__all__ = [
    "PipelineConfig",
    "Runtime",
    "final_configs",
    "judge_accepted_all",
    "make_judge",
    "make_planner",
    "make_sequential_worker",
    "make_worker",
    "run_subtask",
]
