"""The benchmark. This is the product of the repo.

Every configuration runs the identical ``(job, seed)`` grid at every fault rate,
so every comparison is paired. Nothing here is averaged over configurations: a
cell is one ``(config, fault_rate)`` pair, and a comparison is always between two
cells that saw the same jobs and the same injected faults.

What is measured, and why each one is in the table:

``success``        the migrated configs equal ``data/expected/``. Ground truth.
``false accept``   the pipeline claimed success and was wrong. The expensive failure.
``recovery``       share of subtasks that failed once and ended up correct.
``llm calls``      what reliability costs. Retries are not free.
``steps``          graph supersteps; how much orchestration the job needed.
``guardrail``      share of runs where at least one guardrail fired.
"""

from __future__ import annotations

import json
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

from .dataset import Dataset, load_dataset
from .guardrails import Limits
from .runner import run_job_by_name
from .state import Telemetry
from .stats import Interval, bootstrap_mean, mcnemar_exact, paired_bootstrap_p_value

#: The fault rates the README reports. 0.0 is the control: with a correct fixture
#: and no faults every configuration must score 1.000, which is the benchmark's
#: own sanity check.
FAULT_RATES = (0.0, 0.05, 0.1, 0.2, 0.4)
SEEDS = (1, 2, 3, 4, 5)
ABLATION_ORDER = ("full", "no-judge", "no-retry", "sequential")


@dataclass
class Cell:
    """Aggregated runs for one ``(config, fault_rate)``."""

    config: str
    fault_rate: float
    runs: list[Telemetry] = field(default_factory=list)

    @property
    def keys(self) -> list[tuple[str, int]]:
        return [(t.job_id, index) for index, t in enumerate(self.runs)]

    def vector(self, metric: str) -> list[float]:
        return [float(getattr(t, metric)) for t in self.runs]

    @property
    def success(self) -> list[float]:
        return [1.0 if t.actual_success else 0.0 for t in self.runs]

    @property
    def false_accepts(self) -> list[float]:
        return [1.0 if t.false_accept else 0.0 for t in self.runs]

    @property
    def guardrail_fired(self) -> list[float]:
        return [1.0 if t.guardrail_hits else 0.0 for t in self.runs]

    @property
    def recovery_rate(self) -> float:
        faulted = sum(t.faulted_subtasks for t in self.runs)
        if faulted == 0:
            return float("nan")
        return sum(t.recovered_subtasks for t in self.runs) / faulted

    def summary(self) -> dict[str, Any]:
        failures: dict[str, int] = {}
        guardrails: dict[str, int] = {}
        for telemetry in self.runs:
            for name, count in telemetry.failures.items():
                failures[name] = failures.get(name, 0) + count
            for name, count in telemetry.guardrail_hits.items():
                guardrails[name] = guardrails.get(name, 0) + count
        success_ci = bootstrap_mean(self.success)
        return {
            "config": self.config,
            "fault_rate": self.fault_rate,
            "runs": len(self.runs),
            "success": asdict(success_ci),
            "false_accept": asdict(bootstrap_mean(self.false_accepts)),
            "recovery_rate": self.recovery_rate,
            # The denominator, so the reader can see how thin the recovery column
            # is at low fault rates instead of reading a ratio off 16 subtasks.
            "faulted_subtasks": sum(t.faulted_subtasks for t in self.runs),
            "recovered_subtasks": sum(t.recovered_subtasks for t in self.runs),
            "mean_llm_calls": _mean(self.vector("llm_calls")),
            "mean_graph_steps": _mean(self.vector("graph_steps")),
            "mean_retries": _mean(self.vector("retries")),
            "guardrail_run_rate": _mean(self.guardrail_fired),
            "mean_wall_clock_ms": _mean(self.vector("wall_clock_s")) * 1000.0,
            "failures": failures,
            "guardrail_hits": guardrails,
        }


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def run_grid(
    dataset: Dataset,
    *,
    split: str = "test",
    configs: tuple[str, ...] = ABLATION_ORDER,
    fault_rates: tuple[float, ...] = FAULT_RATES,
    seeds: tuple[int, ...] = SEEDS,
    latency_s: float = 0.0,
    limits: Limits | None = None,
    progress: bool = False,
) -> dict[tuple[str, float], Cell]:
    """Run every ``(config, fault_rate)`` over the same jobs and seeds.

    The iteration order is ``job, seed`` inside ``config, rate``, so ``Cell.runs``
    is index-aligned across cells and the paired tests line up run for run.
    """
    jobs = dataset.split(split)
    if not jobs:
        raise ValueError(f"split {split!r} has no jobs")
    cells: dict[tuple[str, float], Cell] = {}
    total = len(configs) * len(fault_rates) * len(jobs) * len(seeds)
    done = 0
    started = time.perf_counter()
    # One pool for the whole grid: creating a ThreadPoolExecutor per job dominated
    # the wall-clock measurement before this was hoisted out.
    with ThreadPoolExecutor(max_workers=12) as pool:
        for config_name in configs:
            for rate in fault_rates:
                cell = Cell(config=config_name, fault_rate=rate)
                for job in jobs:
                    for seed in seeds:
                        outcome = run_job_by_name(
                            job,
                            dataset,
                            config_name=config_name,
                            fault_rate=rate,
                            seed=seed,
                            latency_s=latency_s,
                            limits=limits,
                            executor=pool,
                        )
                        cell.runs.append(outcome.telemetry)
                        done += 1
                        if progress and done % 200 == 0:
                            elapsed = time.perf_counter() - started
                            print(
                                f"  {done}/{total} runs ({elapsed:.0f}s)",
                                flush=True,
                            )
                cells[(config_name, rate)] = cell
    return cells


def comparisons(cells: dict[tuple[str, float], Cell]) -> list[dict[str, Any]]:
    """Paired tests that answer the three ablation questions.

    Each pair shares the ``(job, seed)`` grid and the same injected faults, so the
    difference is attributable to the one thing that changed.
    """
    pairs = (
        ("full", "no-judge", "does the Judge beat accepting the first answer?"),
        ("full", "no-retry", "does retrying beat failing on first fault?"),
        ("full", "sequential", "does parallelism change the outcome?"),
    )
    out: list[dict[str, Any]] = []
    rates = sorted({rate for _, rate in cells})
    for baseline_name, variant_name, question in pairs:
        for rate in rates:
            baseline = cells.get((baseline_name, rate))
            variant = cells.get((variant_name, rate))
            if baseline is None or variant is None:
                continue
            out.append(
                {
                    "question": question,
                    "baseline": baseline_name,
                    "variant": variant_name,
                    "fault_rate": rate,
                    "baseline_success": _mean(baseline.success),
                    "variant_success": _mean(variant.success),
                    "delta": _mean(variant.success) - _mean(baseline.success),
                    "p_paired_bootstrap": paired_bootstrap_p_value(
                        baseline.success, variant.success
                    ),
                    "p_mcnemar": mcnemar_exact(baseline.success, variant.success),
                }
            )
    return out


def timing_study(
    dataset: Dataset,
    *,
    split: str = "test",
    latency_s: float = 0.15,
    seeds: tuple[int, ...] = (1, 2),
    fault_rate: float = 0.0,
) -> dict[str, Any]:
    """Wall-clock, parallel against sequential, with a realistic per-call latency.

    Separate from the main grid on purpose. The main grid runs the fixture at zero
    latency so success rates are not polluted by timeouts; a wall-clock claim needs
    a per-call latency in the range a hosted model actually has, which makes it far
    too slow to run over the whole grid.
    """
    jobs = dataset.split(split)
    # 1.5x the healthy call latency: the value tuned in scripts/tune_timeout.py.
    limits = Limits(worker_timeout_s=latency_s * 1.5)
    out: dict[str, Any] = {"latency_s": latency_s, "fault_rate": fault_rate, "configs": {}}
    with ThreadPoolExecutor(max_workers=12) as pool:
        for config_name in ("full", "sequential"):
            walls: list[float] = []
            sizes: list[float] = []
            for job in jobs:
                for seed in seeds:
                    outcome = run_job_by_name(
                        job,
                        dataset,
                        config_name=config_name,
                        fault_rate=fault_rate,
                        seed=seed,
                        latency_s=latency_s,
                        limits=limits,
                        executor=pool,
                    )
                    walls.append(outcome.telemetry.wall_clock_s)
                    sizes.append(float(outcome.telemetry.subtasks))
            out["configs"][config_name] = {
                "mean_wall_clock_s": asdict(bootstrap_mean(walls)),
                "mean_subtasks": _mean(sizes),
                "runs": len(walls),
            }
    parallel = out["configs"]["full"]["mean_wall_clock_s"]["point"]
    sequential = out["configs"]["sequential"]["mean_wall_clock_s"]["point"]
    out["speedup"] = sequential / parallel if parallel else float("nan")
    return out


def _fmt(value: float, digits: int = 3) -> str:
    return "n/a" if value != value else f"{value:.{digits}f}"


def _ci(raw: dict[str, float]) -> str:
    return Interval(raw["point"], raw["low"], raw["high"]).md()


def render_markdown(
    summaries: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
    timing: dict[str, Any] | None,
    meta: dict[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("# Benchmark results")
    lines.append("")
    lines.append(
        f"{meta['runs']} runs: {meta['configs']} configurations x {meta['fault_rates']} "
        f"fault rates x {meta['jobs']} {meta['split']} jobs x {meta['seeds']} seeds. "
        f"Backend: scripted fixture. Generated by `make bench`."
    )
    lines.append("")

    by_rate: dict[float, list[dict[str, Any]]] = {}
    for summary in summaries:
        by_rate.setdefault(summary["fault_rate"], []).append(summary)

    lines.append("## Task success rate by fault rate")
    lines.append("")
    header = "| config | " + " | ".join(f"p={rate:g}" for rate in sorted(by_rate)) + " |"
    lines.append(header)
    lines.append("|---" * (len(by_rate) + 1) + "|")
    for config_name in ABLATION_ORDER:
        cells = []
        for rate in sorted(by_rate):
            match = next((s for s in by_rate[rate] if s["config"] == config_name), None)
            cells.append(_ci(match["success"]) if match else "-")
        lines.append(f"| {config_name} | " + " | ".join(cells) + " |")
    lines.append("")

    for rate in sorted(by_rate):
        lines.append(f"## Fault rate p = {rate:g}")
        lines.append("")
        lines.append(
            "| config | success (95% CI) | false accept | recovery | faulted subtasks | "
            "llm calls | steps | guardrail runs |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        for config_name in ABLATION_ORDER:
            match = next((s for s in by_rate[rate] if s["config"] == config_name), None)
            if match is None:
                continue
            lines.append(
                f"| {config_name} | {_ci(match['success'])} | "
                f"{match['false_accept']['point']:.3f} | {_fmt(match['recovery_rate'])} | "
                f"{match['recovered_subtasks']}/{match['faulted_subtasks']} | "
                f"{match['mean_llm_calls']:.2f} | {match['mean_graph_steps']:.2f} | "
                f"{match['guardrail_run_rate']:.3f} |"
            )
        lines.append("")
        failures: dict[str, int] = {}
        for summary in by_rate[rate]:
            for name, count in summary["failures"].items():
                failures[name] = failures.get(name, 0) + count
        if failures:
            detail = ", ".join(f"{name} {count}" for name, count in sorted(failures.items()))
            lines.append(f"Failures observed across all configurations: {detail}.")
            lines.append("")

    lines.append("## Paired significance tests")
    lines.append("")
    lines.append(
        "| question | p | baseline success | variant success | delta | paired bootstrap | McNemar |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for pair in pairs:
        lines.append(
            f"| {pair['variant']} vs {pair['baseline']} | {pair['fault_rate']:g} | "
            f"{pair['baseline_success']:.3f} | {pair['variant_success']:.3f} | "
            f"{pair['delta']:+.3f} | {pair['p_paired_bootstrap']:.4f} | "
            f"{pair['p_mcnemar']:.4f} |"
        )
    lines.append("")

    if timing:
        lines.append("## Wall clock: parallel vs sequential")
        lines.append("")
        lines.append(
            f"Per-call latency {timing['latency_s']:.2f}s, fault rate "
            f"{timing['fault_rate']:g}, mean "
            f"{timing['configs']['full']['mean_subtasks']:.2f} subtasks per job."
        )
        lines.append("")
        lines.append("| config | mean wall clock, s (95% CI) | runs |")
        lines.append("|---|---|---|")
        for config_name in ("full", "sequential"):
            entry = timing["configs"][config_name]
            lines.append(f"| {config_name} | {_ci(entry['mean_wall_clock_s'])} | {entry['runs']} |")
        lines.append("")
        lines.append(f"Speedup: **{timing['speedup']:.2f}x**.")
        lines.append("")
    return "\n".join(lines)


def run_benchmark(
    *,
    data_dir: str | None = None,
    split: str = "test",
    fault_rates: tuple[float, ...] = FAULT_RATES,
    seeds: tuple[int, ...] = SEEDS,
    configs: tuple[str, ...] = ABLATION_ORDER,
    out_dir: str = "results",
    timing: bool = True,
    timing_latency_s: float = 0.15,
    progress: bool = True,
) -> dict[str, Any]:
    """Run the grid, write ``results/benchmark.json`` and ``results/benchmark.md``."""
    dataset = load_dataset(data_dir)
    jobs = dataset.split(split)
    if progress:
        total = len(configs) * len(fault_rates) * len(jobs) * len(seeds)
        print(
            f"running {total} jobs: {len(configs)} configs x {len(fault_rates)} rates "
            f"x {len(jobs)} {split} jobs x {len(seeds)} seeds",
            flush=True,
        )
    started = time.perf_counter()
    cells = run_grid(
        dataset,
        split=split,
        configs=configs,
        fault_rates=fault_rates,
        seeds=seeds,
        progress=progress,
    )
    summaries = [cells[key].summary() for key in sorted(cells, key=lambda k: (k[1], k[0]))]
    pairs = comparisons(cells)
    timing_result = (
        timing_study(dataset, split=split, latency_s=timing_latency_s) if timing else None
    )
    elapsed = time.perf_counter() - started

    meta = {
        "split": split,
        "jobs": len(jobs),
        "seeds": len(seeds),
        "configs": len(configs),
        "fault_rates": len(fault_rates),
        "runs": sum(len(cell.runs) for cell in cells.values()),
        "elapsed_s": elapsed,
        "backend": "scripted",
    }
    payload = {
        "meta": meta,
        "cells": summaries,
        "comparisons": pairs,
        "timing": timing_result,
    }
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (out / "benchmark.md").write_text(
        render_markdown(summaries, pairs, timing_result, meta) + "\n", encoding="utf-8"
    )
    if progress:
        print(f"wrote {out / 'benchmark.json'} and {out / 'benchmark.md'} in {elapsed:.0f}s")
    return payload


def gate(
    *,
    data_dir: str | None = None,
    split: str = "test",
    min_success: float = 0.95,
    fault_rate: float = 0.2,
    seeds: tuple[int, ...] = SEEDS,
    config_name: str = "full",
) -> tuple[bool, dict[str, Any]]:
    """The CI quality gate: ``full`` must stay above ``min_success`` under faults.

    Returns ``(passed, detail)``. This is the check that fails the build, so it is
    deliberately one number with a confidence interval next to it.
    """
    dataset = load_dataset(data_dir)
    cells = run_grid(
        dataset,
        split=split,
        configs=(config_name,),
        fault_rates=(fault_rate,),
        seeds=seeds,
    )
    cell = cells[(config_name, fault_rate)]
    interval = bootstrap_mean(cell.success)
    false_accepts = sum(cell.false_accepts)
    detail = {
        "config": config_name,
        "split": split,
        "fault_rate": fault_rate,
        "runs": len(cell.runs),
        "success": asdict(interval),
        "false_accepts": int(false_accepts),
        "min_success": min_success,
    }
    return interval.point >= min_success and false_accepts == 0, detail
