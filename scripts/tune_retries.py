"""How many retries are worth paying for? Swept on the dev split only.

Every hyper-parameter in this repo is chosen here, on the 8 dev jobs. The 16 test
jobs in the README were never used to pick a value. That is the difference between
a benchmark and a leaderboard you have already overfitted to.
"""

from __future__ import annotations

import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from agentpipe.dataset import load_dataset  # noqa: E402
from agentpipe.guardrails import Limits  # noqa: E402
from agentpipe.runner import run_job_by_name  # noqa: E402
from agentpipe.stats import bootstrap_mean, paired_bootstrap_p_value  # noqa: E402

SEEDS = tuple(range(1, 9))
FAULT_RATES = (0.1, 0.2, 0.4)
RETRY_GRID = (0, 1, 2, 3, 4)
CHOSEN = 2

CONCLUSION = """Chosen: max_retries_per_subtask = 2.

The first retry is worth a great deal: at p=0.2 it takes success from 0.30 to
0.61. The second is worth a little more again, and is significant at all three
fault rates (paired p = 0.009, 0.002, 0.001).

Past two the picture splits, and the honest version is not "diminishing returns":

  At p=0.1 and p=0.2, three and four retries are NOT distinguishable from two
  (paired p = 1.000 and 0.273 for three, 1.000 and 0.063 for four).

  At p=0.4 they ARE. Four retries beat two by +0.125 at p = 0.005. When two
  fifths of subtasks fault, a deeper budget measurably pays.

So the right retry budget depends on the fault rate, which is not an answer a
single tuned constant can give. Two is chosen because the fault rates the README
headlines are 0.1 and 0.2, where the extra depth buys nothing the dev split can
resolve and each retry costs roughly 5% more model calls. A fleet that really
fails two fifths of the time should raise it -- and now has a number to raise it
by."""


def main() -> None:
    dataset = load_dataset()
    jobs = dataset.split("dev")
    print(f"max_retries sweep on {len(jobs)} dev jobs x {len(SEEDS)} seeds")
    print()
    print(f"{'retries':<9}{'p':<7}{'success (95% CI)':<26}{'calls/job':<12}{'recovery':<10}")
    print("-" * 66)

    vectors: dict[tuple[int, float], list[float]] = {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        for max_retries in RETRY_GRID:
            for rate in FAULT_RATES:
                successes: list[float] = []
                calls: list[float] = []
                faulted = recovered = 0
                limits = Limits(max_retries_per_subtask=max_retries)
                for job in jobs:
                    for seed in SEEDS:
                        outcome = run_job_by_name(
                            job,
                            dataset,
                            config_name="full",
                            fault_rate=rate,
                            seed=seed,
                            limits=limits,
                            executor=pool,
                        )
                        telemetry = outcome.telemetry
                        successes.append(1.0 if telemetry.actual_success else 0.0)
                        calls.append(float(telemetry.llm_calls))
                        faulted += telemetry.faulted_subtasks
                        recovered += telemetry.recovered_subtasks
                vectors[(max_retries, rate)] = successes
                interval = bootstrap_mean(successes)
                recovery = recovered / faulted if faulted else float("nan")
                print(
                    f"{max_retries:<9}{rate:<7g}{interval!s:<26}"
                    f"{sum(calls) / len(calls):<12.2f}{recovery:<10.3f}"
                )
            print()

    # Is a deeper retry budget distinguishable from 2 on dev? Paired, same runs.
    print("Paired tests against max_retries = 2 (dev split):")
    print()
    print(f"{'comparison':<22}{'p':<7}{'delta':<10}{'paired bootstrap':<18}")
    print("-" * 57)
    for candidate in RETRY_GRID:
        if candidate == CHOSEN:
            continue
        for rate in FAULT_RATES:
            baseline = vectors[(CHOSEN, rate)]
            variant = vectors[(candidate, rate)]
            delta = sum(variant) / len(variant) - sum(baseline) / len(baseline)
            p_value = paired_bootstrap_p_value(baseline, variant)
            flag = "" if p_value < 0.05 else " (n.s.)"
            print(f"{f'{candidate} vs 2':<22}{rate:<7g}{delta:<+10.3f}{p_value:.4f}{flag}")
        print()

    print(CONCLUSION)


if __name__ == "__main__":
    main()
