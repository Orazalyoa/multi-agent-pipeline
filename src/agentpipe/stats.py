"""Confidence intervals and paired significance tests.

16 test jobs times 5 seeds is 80 runs per cell. That sounds like plenty until you
notice that a success rate of 0.85 on 80 runs has a 95% interval roughly eight
points wide. Reporting 0.85 against 0.89 as a win, with no error bars, would be
the single most common dishonesty in agent write-ups. These two functions are what
let this repo's README say "within noise" and mean it.

Pairing is the other half. Every configuration runs the identical
``(job, seed)`` grid, so job difficulty and the exact faults injected cancel out,
and the paired test is far more sensitive than comparing two independent rates.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

DEFAULT_SEED = 20251205


@dataclass(frozen=True)
class Interval:
    point: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.point:.3f} [{self.low:.3f}, {self.high:.3f}]"

    def md(self) -> str:
        return f"{self.point:.3f} [{self.low:.2f}, {self.high:.2f}]"


def bootstrap_mean(
    values: Sequence[float],
    iterations: int = 10_000,
    confidence: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> Interval:
    """Percentile bootstrap confidence interval for the mean of ``values``."""
    if not values:
        return Interval(0.0, 0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    point = sum(values) / n
    means = []
    for _ in range(iterations):
        total = 0.0
        for _ in range(n):
            total += values[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    tail = (1.0 - confidence) / 2.0
    low = means[int(tail * iterations)]
    high = means[min(iterations - 1, int((1.0 - tail) * iterations))]
    return Interval(point=point, low=low, high=high)


def paired_bootstrap_p_value(
    baseline: Sequence[float],
    variant: Sequence[float],
    iterations: int = 10_000,
    seed: int = DEFAULT_SEED,
) -> float:
    """Two-sided p-value for ``variant`` differing from ``baseline`` on the same runs.

    The null is "the mean paired difference is zero". Differences are centred and
    resampled, so the test makes no normality assumption -- which matters when the
    metric is a 0/1 success flag.
    """
    if len(baseline) != len(variant):
        raise ValueError("paired test needs equal-length sequences")
    if not baseline:
        return 1.0

    differences = [v - b for b, v in zip(baseline, variant, strict=True)]
    observed = sum(differences) / len(differences)
    if observed == 0.0:
        return 1.0

    rng = random.Random(seed)
    n = len(differences)
    centred = [d - observed for d in differences]
    extreme = 0
    for _ in range(iterations):
        total = 0.0
        for _ in range(n):
            total += centred[rng.randrange(n)]
        if abs(total / n) >= abs(observed):
            extreme += 1
    return (extreme + 1) / (iterations + 1)


def mcnemar_exact(baseline: Sequence[float], variant: Sequence[float]) -> float:
    """Exact two-sided McNemar p-value for paired binary outcomes.

    The right test when both metrics are 0/1: only the runs where the two
    configurations disagree carry information. Reported alongside the paired
    bootstrap as a cross-check -- if the two disagree, trust neither.
    """
    if len(baseline) != len(variant):
        raise ValueError("paired test needs equal-length sequences")
    wins = sum(1 for b, v in zip(baseline, variant, strict=True) if v > b)
    losses = sum(1 for b, v in zip(baseline, variant, strict=True) if v < b)
    n = wins + losses
    if n == 0:
        return 1.0

    from math import comb

    smaller = min(wins, losses)
    tail = sum(comb(n, k) for k in range(smaller + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def significance_label(p_value: float, alpha: float = 0.05) -> str:
    return f"{p_value:.3f}" if p_value < alpha else f"{p_value:.3f} (n.s.)"
