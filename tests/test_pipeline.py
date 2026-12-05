"""The graph end to end: fan-out, the retry branch, and the false-accept gap."""

from __future__ import annotations

import pytest
from helpers import ExplodingLLM, FixedLLM, SequenceLLM

from agentpipe.graph import CONFIGS, build_graph
from agentpipe.guardrails import Budget, Limits
from agentpipe.llm import Fault, FaultInjectingLLM, FaultInjector, ScriptedLLM
from agentpipe.nodes import PipelineConfig, final_configs, judge_accepted_all, run_subtask
from agentpipe.runner import build_subtasks, run_job, run_job_by_name
from agentpipe.state import Subtask, WorkerResult, latest_results

# --------------------------------------------------------------------------- #
# the happy path
# --------------------------------------------------------------------------- #


def test_a_clean_job_migrates_every_service(dataset, first_job):
    outcome = run_job_by_name(first_job, dataset, config_name="full", fault_rate=0.0)
    telemetry = outcome.telemetry
    assert telemetry.actual_success
    assert telemetry.claimed_success
    assert telemetry.accepted == telemetry.subtasks
    assert telemetry.retries == 0
    assert telemetry.llm_calls == telemetry.subtasks
    assert not telemetry.guardrail_hits


@pytest.mark.parametrize("config_name", sorted(CONFIGS))
def test_every_configuration_succeeds_with_no_faults(dataset, first_job, config_name):
    """The benchmark's own sanity check: with a correct fixture, everything passes."""
    outcome = run_job_by_name(first_job, dataset, config_name=config_name, fault_rate=0.0)
    assert outcome.telemetry.actual_success


def test_every_job_in_the_dataset_migrates_cleanly(dataset):
    for job in dataset.jobs:
        outcome = run_job_by_name(job, dataset, config_name="full", fault_rate=0.0)
        assert outcome.telemetry.actual_success, job.id


def test_the_produced_configs_match_the_expected_ones(dataset, first_job):
    outcome = run_job_by_name(first_job, dataset, config_name="full")
    for service in first_job.services:
        assert outcome.configs[service] == dataset.expected[service]


def test_one_model_call_per_subtask_when_nothing_fails(dataset, first_job):
    outcome = run_job_by_name(first_job, dataset, fault_rate=0.0)
    assert outcome.telemetry.llm_calls == len(first_job.services)


# --------------------------------------------------------------------------- #
# the retry branch -- the point of the repo
# --------------------------------------------------------------------------- #


def test_a_transient_fault_is_recovered_by_a_retry(dataset, first_job):
    outcome = run_job_by_name(
        first_job, dataset, config_name="full", fault_rate=1.0, seed=1, permanent_share=0.0
    )
    telemetry = outcome.telemetry
    assert telemetry.faults_injected >= telemetry.subtasks
    assert telemetry.retries > 0
    assert telemetry.recovered_subtasks > 0


def test_retrying_costs_extra_model_calls(dataset, first_job):
    clean = run_job_by_name(first_job, dataset, fault_rate=0.0).telemetry
    faulted = run_job_by_name(
        first_job, dataset, fault_rate=1.0, seed=1, permanent_share=0.0
    ).telemetry
    assert faulted.llm_calls > clean.llm_calls


def test_a_retried_worker_is_told_why_it_failed(dataset, first_job, make_runtime):
    """The retry is a fresh node invocation that receives the previous failure."""
    subtask = build_subtasks(first_job, dataset)[0]
    llm = SequenceLLM("not a plan", "[]")
    runtime = make_runtime(llm)
    first = run_subtask(runtime, subtask, attempt=0)
    assert not first.ok
    run_subtask(runtime, subtask, attempt=1, previous=first)
    assert "previous attempt failed" in llm.calls[1].prompt
    assert "invalid_output" in llm.calls[1].prompt


def test_a_permanent_fault_exhausts_the_retry_budget(dataset, first_job):
    outcome = run_job_by_name(
        first_job,
        dataset,
        config_name="full",
        fault_rate=1.0,
        seed=1,
        permanent_share=1.0,
        limits=Limits(max_retries_per_subtask=2),
    )
    telemetry = outcome.telemetry
    assert not telemetry.actual_success
    assert not telemetry.claimed_success
    # Three attempts per subtask: the first plus two retries, and no more.
    assert telemetry.llm_calls == telemetry.subtasks * 3


def test_retry_is_bounded_by_max_retries(dataset, first_job):
    for budget in (0, 1, 3):
        outcome = run_job_by_name(
            first_job,
            dataset,
            fault_rate=1.0,
            seed=1,
            permanent_share=1.0,
            limits=Limits(max_retries_per_subtask=budget),
        )
        assert outcome.telemetry.llm_calls == outcome.telemetry.subtasks * (budget + 1)


# --------------------------------------------------------------------------- #
# the ablations
# --------------------------------------------------------------------------- #


def test_no_judge_accepts_a_broken_migration_and_claims_success(dataset, first_job):
    """The false accept. Nothing in the pipeline's own output says anything is wrong."""
    outcome = run_job_by_name(first_job, dataset, config_name="no-judge", fault_rate=1.0, seed=1)
    telemetry = outcome.telemetry
    assert telemetry.claimed_success
    assert not telemetry.actual_success
    assert telemetry.false_accept


def test_no_retry_fails_honestly(dataset, first_job):
    outcome = run_job_by_name(first_job, dataset, config_name="no-retry", fault_rate=1.0, seed=1)
    telemetry = outcome.telemetry
    assert not telemetry.claimed_success
    assert not telemetry.actual_success
    assert not telemetry.false_accept


def test_no_judge_and_no_retry_do_the_same_work(dataset, first_job):
    """Identical by construction: neither sends anybody back.

    They differ only in whether the failure is reported, so their model-call
    counts must match exactly. If this test ever fails, the harness has invented
    a difference.
    """
    for seed in (1, 2, 3):
        unjudged = run_job_by_name(
            first_job, dataset, config_name="no-judge", fault_rate=0.5, seed=seed
        ).telemetry
        unretried = run_job_by_name(
            first_job, dataset, config_name="no-retry", fault_rate=0.5, seed=seed
        ).telemetry
        assert unjudged.llm_calls == unretried.llm_calls
        assert unjudged.actual_success == unretried.actual_success


def test_parallel_and_sequential_reach_the_same_outcome(dataset):
    """Parallelism must change the clock, not the answer."""
    for job in dataset.split("test")[:6]:
        for seed in (1, 2):
            parallel = run_job_by_name(
                job, dataset, config_name="full", fault_rate=0.3, seed=seed
            ).telemetry
            sequential = run_job_by_name(
                job, dataset, config_name="sequential", fault_rate=0.3, seed=seed
            ).telemetry
            assert parallel.actual_success == sequential.actual_success, job.id
            assert parallel.llm_calls == sequential.llm_calls, job.id


def test_sequential_uses_more_supersteps_than_parallel(dataset, first_job):
    parallel = run_job_by_name(first_job, dataset, config_name="full").telemetry
    sequential = run_job_by_name(first_job, dataset, config_name="sequential").telemetry
    assert sequential.graph_steps > parallel.graph_steps


def test_an_unknown_configuration_is_refused(dataset, first_job):
    with pytest.raises(ValueError, match="unknown config"):
        run_job_by_name(first_job, dataset, config_name="magic")


# --------------------------------------------------------------------------- #
# fan-out
# --------------------------------------------------------------------------- #


def test_every_subtask_gets_its_own_worker_invocation(dataset, first_job):
    outcome = run_job_by_name(first_job, dataset, fault_rate=0.0)
    results = outcome.state["results"]
    assert {r.subtask_id for r in results} == {
        f"{first_job.id}/{service}" for service in first_job.services
    }


def test_workers_run_in_parallel(dataset, first_job, pool):
    """With a per-call latency, N workers must not take N times as long."""
    latency = 0.08
    limits = Limits(worker_timeout_s=latency * 6)
    parallel = run_job_by_name(
        first_job, dataset, config_name="full", latency_s=latency, limits=limits, executor=pool
    ).telemetry
    subtasks = parallel.subtasks
    assert subtasks >= 3
    assert parallel.wall_clock_s < latency * subtasks * 0.7


def test_the_graph_is_a_real_cycle_not_a_loop_in_the_judge(dataset, first_job, pool):
    """A retry round must show up as extra supersteps, which is what bounds it."""
    clean = run_job_by_name(first_job, dataset, fault_rate=0.0).telemetry
    retried = run_job_by_name(
        first_job, dataset, fault_rate=1.0, seed=1, permanent_share=0.0
    ).telemetry
    assert retried.graph_steps > clean.graph_steps


# --------------------------------------------------------------------------- #
# failure handling
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("fault", "expected_failure"),
    [
        (Fault.INVALID_OUTPUT, "invalid_output"),
        (Fault.TOOL_EXCEPTION, "tool_exception"),
        (Fault.FORBIDDEN_OP, "forbidden_operation"),
        (Fault.NON_CONVERGING, "schema_violation"),
        (Fault.TIMEOUT, "timeout"),
    ],
)
def test_each_fault_mode_is_caught_as_a_named_failure(
    dataset, first_job, make_runtime, fault, expected_failure
):
    subtask = build_subtasks(first_job, dataset)[0]
    base = ScriptedLLM.from_file(str(dataset.scripts_path))
    injector = FaultInjector(probability=1.0, seed=0, permanent_share=1.0, faults=(fault,))
    llm = FaultInjectingLLM(base, injector, timeout_sleep_s=0.2)
    runtime = make_runtime(llm, limits=Limits(worker_timeout_s=0.03))
    result = run_subtask(runtime, subtask, attempt=0)
    assert not result.ok
    assert result.failure == expected_failure


def test_a_backend_that_raises_is_not_silently_swallowed(make_runtime, subtask):
    runtime = make_runtime(ExplodingLLM())
    with pytest.raises(RuntimeError, match="exploded"):
        run_subtask(runtime, subtask, attempt=0)


def test_an_empty_plan_is_a_schema_violation_not_a_crash(make_runtime, subtask):
    result = run_subtask(make_runtime(FixedLLM("[]")), subtask, attempt=0)
    assert not result.ok
    assert result.failure == "schema_violation"


def test_a_failed_worker_leaves_the_legacy_config_in_place(make_runtime, subtask):
    """What "accepting an unvalidated answer" actually costs."""
    state = {
        "subtasks": [subtask],
        "results": [WorkerResult(subtask.id, 0, ok=False, failure="invalid_output")],
    }
    assert final_configs(state)[subtask.service] == subtask.legacy


def test_final_configs_reports_none_for_a_subtask_with_no_result(subtask):
    assert final_configs({"subtasks": [subtask], "results": []})[subtask.service] is None


# --------------------------------------------------------------------------- #
# budget guardrails inside the graph
# --------------------------------------------------------------------------- #


def test_the_call_budget_aborts_the_job_loudly(dataset, first_job):
    outcome = run_job_by_name(
        first_job,
        dataset,
        fault_rate=1.0,
        seed=1,
        permanent_share=1.0,
        limits=Limits(max_llm_calls=2, max_retries_per_subtask=3),
    )
    assert outcome.telemetry.aborted == "llm_call_limit"
    assert not outcome.telemetry.claimed_success


def test_the_step_budget_aborts_the_job_loudly(dataset, first_job):
    outcome = run_job_by_name(
        first_job,
        dataset,
        fault_rate=1.0,
        seed=1,
        permanent_share=1.0,
        limits=Limits(max_graph_steps=2, max_retries_per_subtask=6),
    )
    assert outcome.telemetry.aborted in ("step_limit", "llm_call_limit")
    assert not outcome.telemetry.claimed_success


def test_an_aborted_job_never_claims_success(dataset, first_job):
    outcome = run_job_by_name(
        first_job, dataset, fault_rate=1.0, seed=2, limits=Limits(max_llm_calls=1)
    )
    assert not outcome.telemetry.claimed_success


# --------------------------------------------------------------------------- #
# state helpers
# --------------------------------------------------------------------------- #


def test_latest_results_keeps_the_newest_attempt():
    results = [
        WorkerResult("a", 0, ok=False, failure="x"),
        WorkerResult("a", 1, ok=True),
        WorkerResult("b", 0, ok=True),
    ]
    newest = latest_results(results)
    assert newest["a"].attempt == 1
    assert newest["a"].ok
    assert newest["b"].attempt == 0


def test_judge_accepted_all_is_false_with_no_verdicts():
    assert not judge_accepted_all({"verdicts": []})


def test_build_graph_accepts_both_shapes(dataset, first_job, pool):
    subtasks = build_subtasks(first_job, dataset)
    for parallel in (True, False):
        graph, runtime = build_graph(
            llm=ScriptedLLM.from_file(str(dataset.scripts_path)),
            budget=Budget(),
            config=PipelineConfig("x", parallel=parallel),
            subtasks=subtasks,
            executor=pool,
            expected=dataset.expected,
        )
        assert graph is not None
        assert runtime.config.parallel is parallel


def test_run_job_accepts_a_prebuilt_backend(dataset, first_job, pool):
    outcome = run_job(
        first_job,
        dataset,
        ScriptedLLM.from_file(str(dataset.scripts_path)),
        config=CONFIGS["full"],
        executor=pool,
    )
    assert outcome.telemetry.actual_success


def test_subtask_ids_are_unique_within_a_job(dataset):
    for job in dataset.jobs:
        subtasks = build_subtasks(job, dataset)
        assert len({s.id for s in subtasks}) == len(subtasks)


def test_a_subtask_carries_its_legacy_config(dataset, first_job):
    subtask = build_subtasks(first_job, dataset)[0]
    assert isinstance(subtask, Subtask)
    assert subtask.legacy == dataset.legacy[subtask.service]


# --------------------------------------------------------------------------- #
# why the Planner is plain code and not a model call
# --------------------------------------------------------------------------- #


def test_a_dropped_subtask_is_never_noticed(dataset, first_job, pool):
    """A bad split is invisible to everything downstream.

    This is the reason the Planner is a ``for`` loop rather than a model call.
    Nothing after the Planner knows how many subtasks there *should* have been,
    so a service the Planner silently omits is never attempted, never rejected
    and never retried -- and the Judge accepts the job. Retrying cannot fix a
    failure mode that leaves no evidence.
    """
    subtasks = build_subtasks(first_job, dataset)
    dropped = subtasks[-1]
    graph, runtime = build_graph(
        llm=ScriptedLLM.from_file(str(dataset.scripts_path)),
        budget=Budget(),
        config=CONFIGS["full"],
        subtasks=subtasks[:-1],  # the Planner "forgot" one service
        executor=pool,
        expected=dataset.expected,
    )
    state = graph.invoke({"job_id": first_job.id, "results": []})

    # The pipeline is entirely happy.
    assert judge_accepted_all(state)
    assert all(result.ok for result in state["results"])
    assert not runtime.budget.guardrail_hits

    # And the dropped service was never touched.
    produced = final_configs(state)
    assert dropped.service not in produced
    assert produced != {s: dataset.expected[s] for s in first_job.services}
