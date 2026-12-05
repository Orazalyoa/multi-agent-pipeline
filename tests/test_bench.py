"""The benchmark harness, on a deliberately tiny grid.

The suite runs a 2-job, 2-seed grid: enough to prove the aggregation, the pairing
and the gate are correct, small enough to keep ``make test`` quick. The real grid
is ``make bench``.
"""

from __future__ import annotations

import json

import pytest

from agentpipe.bench import (
    ABLATION_ORDER,
    FAULT_RATES,
    Cell,
    comparisons,
    gate,
    render_markdown,
    run_benchmark,
    run_grid,
    timing_study,
)
from agentpipe.state import Telemetry

TINY_RATES = (0.0, 0.4)
TINY_SEEDS = (1, 2)


@pytest.fixture(scope="module")
def tiny_grid():
    from agentpipe.dataset import load_dataset

    dataset = load_dataset()
    trimmed = dataset.__class__(
        jobs=dataset.split("test")[:2],
        legacy=dataset.legacy,
        expected=dataset.expected,
        scripts_path=dataset.scripts_path,
    )
    return trimmed, run_grid(trimmed, split="all", fault_rates=TINY_RATES, seeds=TINY_SEEDS)


def test_the_grid_has_a_cell_per_config_and_rate(tiny_grid):
    _, cells = tiny_grid
    assert set(cells) == {(name, rate) for name in ABLATION_ORDER for rate in TINY_RATES}


def test_every_cell_ran_the_same_number_of_jobs(tiny_grid):
    _, cells = tiny_grid
    sizes = {len(cell.runs) for cell in cells.values()}
    assert sizes == {2 * len(TINY_SEEDS)}


def test_cells_are_index_aligned_so_pairing_is_valid(tiny_grid):
    """Every comparison in the README depends on this."""
    _, cells = tiny_grid
    reference = [t.job_id for t in cells[("full", 0.4)].runs]
    for cell in cells.values():
        assert [t.job_id for t in cell.runs] == reference


def test_with_no_faults_every_configuration_is_perfect(tiny_grid):
    _, cells = tiny_grid
    for name in ABLATION_ORDER:
        assert all(cells[(name, 0.0)].success)


def test_full_beats_no_retry_under_faults(tiny_grid):
    _, cells = tiny_grid
    full = sum(cells[("full", 0.4)].success)
    no_retry = sum(cells[("no-retry", 0.4)].success)
    assert full >= no_retry


def test_no_judge_produces_false_accepts_under_faults(tiny_grid):
    _, cells = tiny_grid
    assert sum(cells[("no-judge", 0.4)].false_accepts) > 0
    assert sum(cells[("full", 0.4)].false_accepts) == 0


def test_a_summary_carries_every_reported_metric(tiny_grid):
    _, cells = tiny_grid
    summary = cells[("full", 0.4)].summary()
    for key in (
        "success",
        "false_accept",
        "recovery_rate",
        "mean_llm_calls",
        "mean_graph_steps",
        "guardrail_run_rate",
        "failures",
        "guardrail_hits",
    ):
        assert key in summary


def test_recovery_rate_is_nan_when_nothing_faulted(tiny_grid):
    _, cells = tiny_grid
    rate = cells[("full", 0.0)].recovery_rate
    assert rate != rate


def test_comparisons_cover_the_three_ablation_questions(tiny_grid):
    _, cells = tiny_grid
    pairs = comparisons(cells)
    assert {pair["variant"] for pair in pairs} == {"no-judge", "no-retry", "sequential"}
    for pair in pairs:
        assert 0.0 < pair["p_paired_bootstrap"] <= 1.0
        assert 0.0 < pair["p_mcnemar"] <= 1.0


def test_comparisons_skip_a_missing_cell():
    cell = Cell("full", 0.1, runs=[Telemetry(job_id="j", actual_success=True)])
    assert comparisons({("full", 0.1): cell}) == []


def test_an_empty_split_is_refused(tiny_grid):
    trimmed, _ = tiny_grid
    with pytest.raises(ValueError, match="no jobs"):
        run_grid(trimmed, split="dev")


def test_markdown_renders_every_table(tiny_grid):
    _, cells = tiny_grid
    summaries = [cells[key].summary() for key in sorted(cells, key=lambda k: (k[1], k[0]))]
    meta = {
        "split": "test",
        "jobs": 2,
        "seeds": 2,
        "configs": 4,
        "fault_rates": 2,
        "runs": 32,
    }
    text = render_markdown(summaries, comparisons(cells), None, meta)
    assert "Task success rate by fault rate" in text
    assert "Paired significance tests" in text
    for name in ABLATION_ORDER:
        assert name in text


def test_markdown_includes_the_timing_table(tiny_grid):
    trimmed, cells = tiny_grid
    timing = timing_study(trimmed, split="all", latency_s=0.02, seeds=(1,))
    summaries = [cells[("full", 0.0)].summary()]
    meta = {"split": "test", "jobs": 2, "seeds": 1, "configs": 1, "fault_rates": 1, "runs": 2}
    text = render_markdown(summaries, [], timing, meta)
    assert "Wall clock" in text
    assert "Speedup" in text


def test_the_timing_study_shows_parallel_beating_sequential(tiny_grid):
    trimmed, _ = tiny_grid
    timing = timing_study(trimmed, split="all", latency_s=0.06, seeds=(1, 2))
    parallel = timing["configs"]["full"]["mean_wall_clock_s"]["point"]
    sequential = timing["configs"]["sequential"]["mean_wall_clock_s"]["point"]
    assert sequential > parallel
    assert timing["speedup"] > 1.5


def test_the_gate_passes_on_a_healthy_pipeline():
    passed, detail = gate(split="dev", fault_rate=0.0, min_success=1.0, seeds=(1, 2))
    assert passed
    assert detail["success"]["point"] == 1.0
    assert detail["false_accepts"] == 0


def test_the_gate_fails_when_the_bar_is_above_what_the_pipeline_can_do():
    passed, detail = gate(split="dev", fault_rate=0.4, min_success=0.99, seeds=(1, 2))
    assert not passed
    assert detail["success"]["point"] < 0.99


def test_the_gate_refuses_a_configuration_with_false_accepts():
    """A pipeline that silently corrupts configs must never pass the gate."""
    passed, _ = gate(
        split="dev", fault_rate=0.4, min_success=0.0, seeds=(1, 2), config_name="no-judge"
    )
    assert not passed


def test_run_benchmark_writes_both_artefacts(tmp_path):
    payload = run_benchmark(
        split="dev",
        fault_rates=(0.0, 0.2),
        seeds=(1,),
        out_dir=str(tmp_path),
        timing=False,
        progress=False,
    )
    assert (tmp_path / "benchmark.json").exists()
    assert (tmp_path / "benchmark.md").exists()
    written = json.loads((tmp_path / "benchmark.json").read_text(encoding="utf-8"))
    assert written["meta"]["runs"] == payload["meta"]["runs"]
    assert written["cells"]
    assert written["comparisons"]


def test_the_headline_fault_rates_include_a_zero_control():
    """p=0 must be in the grid: it is the benchmark's check on itself."""
    assert 0.0 in FAULT_RATES
