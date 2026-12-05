"""Where to put the worker timeout, relative to how slow a call normally is.

Swept on dev only. A timeout that is too tight turns healthy slow calls into
failures the Judge then pays to retry; too loose and a hung worker holds the whole
superstep. The sweep shows both failure modes, which is why it is in the repo
rather than a constant someone picked once.
"""

from __future__ import annotations

import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from agentpipe.dataset import load_dataset  # noqa: E402
from agentpipe.guardrails import Limits  # noqa: E402
from agentpipe.runner import run_job_by_name  # noqa: E402
from agentpipe.stats import bootstrap_mean  # noqa: E402

SEEDS = (1, 2, 3, 4)
#: The healthy per-call latency the scripted backend simulates.
LATENCY_S = 0.05
MULTIPLES = (0.5, 1.0, 1.5, 2.0, 4.0)

CONCLUSION = """Chosen: worker_timeout_s = 1.5x the healthy call latency.

Three things in this sweep, and only the first is obvious.

At 0.5x the timeout fires on healthy calls and success is 0.000 even with no
faults injected at all. The guardrail becomes the fault. That is the failure
mode worth having a sweep for.

At 1x it still clips. With nothing injected, the timeouts/job column is non-zero
at 1x and exactly 0.00 at 1.5x and above -- a pool thread does not always get
the CPU the instant the call is made, so a timeout set to the mean latency fires
on the slow half. How many it clips depends on machine load, so read the column
in this run rather than a number quoted from another; the sign is what is stable.

Above 1.5x success stops moving entirely -- 1.000 with no faults and 0.812 at
p=0.2, identically, at 1.5x, 2x and 4x. The only thing a looser timeout buys is
a longer wait on a worker that was never going to answer, and the wall-clock
column shows that cost rising monotonically with the multiple for no accuracy
in return.

So the right choice is the tightest value that does not clip healthy calls, and
that is 1.5x."""


def main() -> None:
    dataset = load_dataset()
    jobs = dataset.split("dev")
    print(
        f"worker timeout sweep on {len(jobs)} dev jobs x {len(SEEDS)} seeds, "
        f"healthy call latency {LATENCY_S * 1000:.0f} ms"
    )
    print()
    print(f"{'timeout':<22}{'p':<7}{'success (95% CI)':<26}{'timeouts/job':<14}{'wall ms':<9}")
    print("-" * 78)

    with ThreadPoolExecutor(max_workers=12) as pool:
        for multiple in MULTIPLES:
            timeout = LATENCY_S * multiple
            for rate in (0.0, 0.2):
                successes: list[float] = []
                timeouts: list[float] = []
                walls: list[float] = []
                limits = Limits(worker_timeout_s=timeout)
                for job in jobs:
                    for seed in SEEDS:
                        outcome = run_job_by_name(
                            job,
                            dataset,
                            config_name="full",
                            fault_rate=rate,
                            seed=seed,
                            latency_s=LATENCY_S,
                            limits=limits,
                            executor=pool,
                        )
                        telemetry = outcome.telemetry
                        successes.append(1.0 if telemetry.actual_success else 0.0)
                        timeouts.append(float(telemetry.failures.get("timeout", 0)))
                        walls.append(telemetry.wall_clock_s * 1000)
                interval = bootstrap_mean(successes)
                label = f"{multiple:g}x latency ({timeout * 1000:.0f} ms)"
                print(
                    f"{label:<22}{rate:<7g}{interval!s:<26}"
                    f"{sum(timeouts) / len(timeouts):<14.2f}{sum(walls) / len(walls):<9.1f}"
                )
            print()

    print(CONCLUSION)


if __name__ == "__main__":
    main()
