"""Statistics decide every published claim, so they are checked against known values."""
from __future__ import annotations

import math

import pytest

from eval.stats import (
    bootstrap_ci,
    mcnemar_exact,
    paired_diff_ci,
    required_sample_size,
    wilson_ci,
    z_quantile,
)


class TestZQuantile:
    @pytest.mark.parametrize(
        "p,expected",
        [
            (0.975, 1.959964),   # the 95% two-sided critical value
            (0.8, 0.8416212),    # 80% power
            (0.5, 0.0),
            (0.025, -1.959964),
            (0.995, 2.575829),
            (0.001, -3.090232),  # exercises the lower tail branch
            (0.999, 3.090232),   # exercises the upper tail branch
        ],
    )
    def test_matches_published_values(self, p, expected):
        assert z_quantile(p) == pytest.approx(expected, abs=1e-4)

    def test_is_symmetric(self):
        assert z_quantile(0.3) == pytest.approx(-z_quantile(0.7), abs=1e-9)

    @pytest.mark.parametrize("p", [0.0, 1.0, -0.1, 1.5])
    def test_rejects_out_of_range(self, p):
        with pytest.raises(ValueError):
            z_quantile(p)


class TestWilsonCI:
    def test_matches_textbook_value(self):
        # 50/100 at 95% -> (0.4038, 0.5962)
        ci = wilson_ci(50, 100)
        assert ci.point == 0.5
        assert ci.low == pytest.approx(0.4038, abs=1e-3)
        assert ci.high == pytest.approx(0.5962, abs=1e-3)

    def test_stays_in_bounds_at_the_extremes(self):
        """The normal approximation goes negative here; Wilson must not."""
        low_end = wilson_ci(0, 20)
        assert low_end.low == 0.0 and 0.0 < low_end.high < 0.2

        high_end = wilson_ci(20, 20)
        assert high_end.high == 1.0 and 0.8 < high_end.low < 1.0

    def test_interval_narrows_as_n_grows(self):
        assert wilson_ci(5, 10).width > wilson_ci(50, 100).width > wilson_ci(500, 1000).width

    def test_handles_empty_sample(self):
        assert wilson_ci(0, 0).point == 0.0

    def test_two_traps_are_uninformative(self):
        """2/2 is what the old harness reported as '100% hallucination avoidance'."""
        ci = wilson_ci(2, 2)
        # The interval spans more than half the scale — it carries almost no information.
        assert ci.low < 0.4
        assert ci.width > 0.5


class TestMcNemar:
    def test_matches_hand_computed_exact_p(self):
        # b=10, c=2 -> p = 2 * (C(12,0)+C(12,1)+C(12,2)) / 2^12 = 158/4096
        a = [True] * 10 + [False] * 2 + [True] * 5
        b = [False] * 10 + [True] * 2 + [True] * 5
        result = mcnemar_exact(a, b)
        assert (result["a_only"], result["b_only"], result["discordant"]) == (10, 2, 12)
        expected = 2 * (math.comb(12, 0) + math.comb(12, 1) + math.comb(12, 2)) / 2 ** 12
        assert expected == pytest.approx(0.03857, abs=1e-5)
        assert result["p_value"] == pytest.approx(expected, abs=1e-9)
        assert result["significant_at_05"] is True

    def test_identical_systems_are_not_significant(self):
        outcomes = [True, False, True, True, False]
        result = mcnemar_exact(outcomes, outcomes)
        assert result["discordant"] == 0
        assert result["p_value"] == 1.0
        assert result["significant_at_05"] is False

    def test_concordant_disagreement_is_ignored(self):
        """Questions both systems fail carry no signal about which is better."""
        a = [True, False, False, False]
        b = [False, False, False, False]
        assert mcnemar_exact(a, b)["discordant"] == 1

    def test_one_question_difference_is_not_significant(self):
        """The exact case that made 'meta beats flat' look real on 40 questions."""
        a = [True] * 39 + [True]
        b = [True] * 39 + [False]
        result = mcnemar_exact(a, b)
        assert result["discordant"] == 1
        assert result["p_value"] == 1.0
        assert result["significant_at_05"] is False

    def test_rejects_mismatched_lengths(self):
        with pytest.raises(ValueError):
            mcnemar_exact([True], [True, False])


class TestBootstrap:
    def test_brackets_the_point_estimate(self):
        values = [0.1, 0.4, 0.5, 0.6, 0.9] * 20
        ci = bootstrap_ci(values)
        assert ci.low < ci.point < ci.high

    def test_is_deterministic_for_a_seed(self):
        values = [float(i % 7) for i in range(100)]
        assert bootstrap_ci(values, seed=1, resamples=500) == bootstrap_ci(values, seed=1, resamples=500)

    def test_zero_variance_gives_a_point_interval(self):
        ci = bootstrap_ci([0.5] * 50, resamples=200)
        assert ci.low == ci.high == 0.5

    def test_handles_empty_input(self):
        assert bootstrap_ci([]).point == 0.0

    def test_paired_diff_sign_follows_the_better_system(self):
        a = [False] * 30 + [True] * 10
        b = [True] * 30 + [True] * 10
        ci = paired_diff_ci(a, b, resamples=2000)
        assert ci.point == pytest.approx(0.75, abs=1e-9)
        assert ci.low > 0  # b is genuinely better


class TestPowerAnalysis:
    def test_smaller_effects_need_more_questions(self):
        assert required_sample_size(0.90, 0.95) > required_sample_size(0.60, 0.90)

    def test_forty_questions_cannot_detect_the_claimed_gap(self):
        """95.0% vs 97.5% is the 'meta beats flat' claim on the synthetic set."""
        assert required_sample_size(0.950, 0.975) > 40

    def test_rejects_equal_proportions(self):
        with pytest.raises(ValueError):
            required_sample_size(0.5, 0.5)

    def test_is_symmetric_in_its_arguments(self):
        assert required_sample_size(0.6, 0.8) == required_sample_size(0.8, 0.6)

    def test_matches_a_standard_worked_example(self):
        # 0.60 vs 0.80, alpha .05, power .80 -> ~81 per group by the normal approximation
        assert required_sample_size(0.60, 0.80) == pytest.approx(81, abs=3)
