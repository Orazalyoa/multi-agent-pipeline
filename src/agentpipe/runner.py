"""Run one job through the graph and score it against ground truth.

The split between "what the pipeline thinks happened" and "what actually
happened" lives here, and it is the whole reason the benchmark can say anything
useful:

* ``claimed_success`` -- every subtask was accepted by the Judge (or waved through
  when the Judge is off).
* ``actual_success`` -- every migrated config equals ``data/expected/``.

A run where those two disagree is a false accept. Nothing inside the graph can
see that column.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from .dataset import Dataset, Job
from .graph import CONFIGS, RECURSION_LIMIT, build_graph
from .guardrails import Budget, GuardrailTripped, Limits
from .llm import LLM, FaultInjectingLLM, FaultInjector, ScriptedLLM
from .nodes import PipelineConfig, final_configs
from .state import Subtask, Telemetry, latest_results


@dataclass
class RunOutcome:
    telemetry: Telemetry
    configs: dict[str, dict[str, Any] | None]
    state: dict[str, Any]


def build_subtasks(job: Job, dataset: Dataset) -> list[Subtask]:
    return [
        Subtask(id=f"{job.id}/{service}", service=service, legacy=dataset.legacy[service])
        for service in job.services
    ]


def run_job(
    job: Job,
    dataset: Dataset,
    llm: LLM,
    *,
    config: PipelineConfig,
    limits: Limits | None = None,
    executor: ThreadPoolExecutor | None = None,
) -> RunOutcome:
    """Execute ``job`` and return telemetry plus the configs the pipeline produced."""
    budget = Budget(limits=limits or Limits())
    subtasks = build_subtasks(job, dataset)
    owns_executor = executor is None
    pool = executor or ThreadPoolExecutor(max_workers=max(4, len(subtasks) + 2))
    try:
        graph, runtime = build_graph(
            llm=llm,
            budget=budget,
            config=config,
            subtasks=subtasks,
            executor=pool,
            expected=dataset.expected,
        )
        started = time.perf_counter()
        aborted: str | None = None
        try:
            state = graph.invoke(
                {"job_id": job.id, "results": []},
                config={"recursion_limit": RECURSION_LIMIT},
            )
        except GuardrailTripped as exc:
            # A budget guardrail stopped the graph mid-flight. The job failed, and
            # it failed loudly, which is the desired behaviour.
            aborted = exc.name
            state = {"job_id": job.id, "subtasks": subtasks, "results": [], "verdicts": []}
        except Exception as exc:  # pragma: no cover - defensive
            if "recursion" not in str(exc).lower():
                raise
            aborted = "recursion_limit"
            state = {"job_id": job.id, "subtasks": subtasks, "results": [], "verdicts": []}
        wall_clock = time.perf_counter() - started
    finally:
        if owns_executor:
            pool.shutdown(wait=False)

    state.setdefault("subtasks", subtasks)
    produced = final_configs(state)
    aborted = aborted or state.get("aborted")

    verdicts = state.get("verdicts") or []
    claimed = bool(verdicts) and all(v.accepted for v in verdicts) and aborted is None
    actual = all(produced.get(service) == dataset.expected[service] for service in job.services)

    results = state.get("results", [])
    newest = latest_results(results)
    failures: dict[str, int] = {}
    for result in results:
        if not result.ok and result.failure:
            failures[result.failure] = failures.get(result.failure, 0) + 1

    # "Recovered" means: this subtask failed on some attempt and the latest
    # attempt is both accepted and correct.
    faulted_ids = {r.subtask_id for r in results if not r.ok}
    recovered = sum(
        1
        for subtask in subtasks
        if subtask.id in faulted_ids
        and (latest := newest.get(subtask.id)) is not None
        and latest.ok
        and produced.get(subtask.service) == dataset.expected[subtask.service]
    )

    injected = len(llm.injected) if isinstance(llm, FaultInjectingLLM) else 0
    telemetry = Telemetry(
        job_id=job.id,
        config=config.name,
        claimed_success=claimed,
        actual_success=actual,
        subtasks=len(subtasks),
        accepted=sum(1 for v in verdicts if v.accepted),
        llm_calls=budget.llm_calls,
        graph_steps=budget.graph_steps,
        retries=max(0, len(results) - len(subtasks)),
        faults_injected=injected,
        recovered_subtasks=recovered,
        faulted_subtasks=len(faulted_ids),
        guardrail_hits=dict(budget.guardrail_hits),
        failures=failures,
        wall_clock_s=wall_clock,
        aborted=aborted,
    )
    return RunOutcome(telemetry=telemetry, configs=produced, state=state)


def run_job_by_name(
    job: Job,
    dataset: Dataset,
    *,
    config_name: str = "full",
    fault_rate: float = 0.0,
    seed: int = 0,
    latency_s: float = 0.0,
    limits: Limits | None = None,
    permanent_share: float = 0.15,
    executor: ThreadPoolExecutor | None = None,
) -> RunOutcome:
    """Convenience wrapper: build the scripted backend, inject faults, run."""
    if config_name not in CONFIGS:
        raise ValueError(f"unknown config {config_name!r}; one of {sorted(CONFIGS)}")
    limits = limits or Limits()
    base = ScriptedLLM.from_file(str(dataset.scripts_path), latency_s=latency_s)
    llm: LLM = base
    if fault_rate > 0.0:
        injector = FaultInjector(probability=fault_rate, seed=seed, permanent_share=permanent_share)
        llm = FaultInjectingLLM(base, injector, timeout_sleep_s=limits.worker_timeout_s * 3.0)
    return run_job(job, dataset, llm, config=CONFIGS[config_name], limits=limits, executor=executor)
