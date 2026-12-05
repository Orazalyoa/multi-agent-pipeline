"""The statistics. If these are wrong, every number in the README is wrong."""

from __future__ import annotations

import pytest

from agentpipe.stats import (
    Interval,
    bootstrap_mean,
    mcnemar_exact,
    paired_bootstrap_p_value,
    significance_label,
)


def test_bootstrap_point_estimate_is_the_mean():
    values = [1.0, 0.0, 1.0, 1.0]
    assert bootstrap_mean(values, iterations=500).point == pytest.approx(0.75)


def test_bootstrap_interval_brackets_the_mean():
    interval = bootstrap_mean([1.0] * 60 + [0.0] * 40, iterations=2000)
    assert interval.low < interval.point < interval.high


def test_a_constant_sample_has_a_degenerate_interval():
    interval = bootstrap_mean([1.0] * 50, iterations=500)
    assert (interval.low, interval.point, interval.high) == (1.0, 1.0, 1.0)


def test_an_empty_sample_is_all_zeroes():
    assert bootstrap_mean([]) == Interval(0.0, 0.0, 0.0)


def test_a_bigger_sample_gives_a_tighter_interval():
    small = bootstrap_mean([1.0, 0.0] * 10, iterations=3000)
    large = bootstrap_mean([1.0, 0.0] * 200, iterations=3000)
    assert (large.high - large.low) < (small.high - small.low)


def test_bootstrap_is_deterministic_for_a_fixed_seed():
    values = [1.0, 0.0, 1.0, 0.0, 1.0]
    assert bootstrap_mean(values, iterations=400) == bootstrap_mean(values, iterations=400)


def test_the_interval_is_stable_across_seeds():
    """Different resampling seeds must agree to within a point or two.

    The seed is there for reproducibility, not to be tuned until the interval
    says what you wanted. If two seeds disagreed materially, the iteration count
    would be too low to report.
    """
    values = [1.0] * 55 + [0.0] * 45
    first = bootstrap_mean(values, iterations=4000, seed=1)
    second = bootstrap_mean(values, iterations=4000, seed=99)
    assert abs(first.low - second.low) < 0.03
    assert abs(first.high - second.high) < 0.03


def test_interval_formats_itself():
    assert str(Interval(0.5, 0.4, 0.6)) == "0.500 [0.400, 0.600]"
    assert Interval(0.5, 0.4, 0.6).md() == "0.500 [0.40, 0.60]"


# --------------------------------------------------------------------------- #
# paired tests
# --------------------------------------------------------------------------- #


def test_identical_vectors_are_not_significant():
    values = [1.0, 0.0, 1.0, 1.0, 0.0]
    assert paired_bootstrap_p_value(values, values) == 1.0
    assert mcnemar_exact(values, values) == 1.0


def test_a_large_consistent_difference_is_significant():
    baseline = [0.0] * 60
    variant = [1.0] * 60
    assert paired_bootstrap_p_value(baseline, variant, iterations=2000) < 0.01
    assert mcnemar_exact(baseline, variant) < 0.01


def test_a_tiny_difference_on_a_small_sample_is_not_significant():
    baseline = [1.0] * 19 + [0.0]
    variant = [1.0] * 20
    assert paired_bootstrap_p_value(baseline, variant, iterations=2000) > 0.05
    assert mcnemar_exact(baseline, variant) > 0.05


def test_mismatched_lengths_are_refused():
    with pytest.raises(ValueError, match="equal-length"):
        paired_bootstrap_p_value([1.0], [1.0, 0.0])
    with pytest.raises(ValueError, match="equal-length"):
        mcnemar_exact([1.0], [1.0, 0.0])


def test_empty_vectors_give_p_one():
    assert paired_bootstrap_p_value([], []) == 1.0
    assert mcnemar_exact([], []) == 1.0


def test_p_values_stay_in_range():
    baseline = [1.0, 0.0] * 20
    variant = [1.0, 1.0] * 20
    for p_value in (
        paired_bootstrap_p_value(baseline, variant, iterations=1000),
        mcnemar_exact(baseline, variant),
    ):
        assert 0.0 < p_value <= 1.0


def test_mcnemar_only_counts_disagreements():
    """Runs where both configurations agree carry no information."""
    baseline = [1.0, 1.0, 1.0, 0.0]
    variant = [1.0, 1.0, 1.0, 1.0]
    padded_baseline = baseline + [1.0] * 40
    padded_variant = variant + [1.0] * 40
    assert mcnemar_exact(baseline, variant) == mcnemar_exact(padded_baseline, padded_variant)


def test_the_two_paired_tests_agree_on_direction():
    baseline = [1.0] * 30 + [0.0] * 20
    variant = [1.0] * 45 + [0.0] * 5
    bootstrap = paired_bootstrap_p_value(baseline, variant, iterations=4000)
    mcnemar = mcnemar_exact(baseline, variant)
    assert (bootstrap < 0.05) == (mcnemar < 0.05)


def test_significance_label_marks_non_significant_results():
    assert "n.s." in significance_label(0.4)
    assert "n.s." not in significance_label(0.001)
