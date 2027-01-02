"""Tests for the clustered, paired bootstrap."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rageval.stats import Interval, cluster_bootstrap, paired_difference  # noqa: E402


class ClusterBootstrapTests(unittest.TestCase):
    def test_mean_and_bounds_are_ordered(self) -> None:
        values = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
        interval = cluster_bootstrap(values, range(6))
        self.assertAlmostEqual(interval.mean, 4 / 6)
        self.assertLess(interval.low, interval.mean)
        self.assertGreater(interval.high, interval.mean)

    def test_constant_values_have_no_spread(self) -> None:
        self.assertEqual(cluster_bootstrap([1.0] * 5, range(5)), Interval(1.0, 1.0, 1.0))

    def test_same_seed_gives_same_interval(self) -> None:
        values = [float(i % 3 == 0) for i in range(60)]
        self.assertEqual(
            cluster_bootstrap(values, range(60)), cluster_bootstrap(values, range(60))
        )

    def test_matches_the_normal_approximation_when_independent(self) -> None:
        # p = 0.5, n = 400: 1.96 * sqrt(0.25 / 400) = 0.049
        interval = cluster_bootstrap([float(i % 2) for i in range(400)], range(400))
        self.assertAlmostEqual(interval.high - interval.mean, 0.049, delta=0.006)
        self.assertAlmostEqual(interval.mean - interval.low, 0.049, delta=0.006)

    def test_correlated_questions_widen_the_interval(self) -> None:
        # Ten questions per document that all succeed or all fail carry the
        # evidence of one question, so clustering must widen the interval.
        values = [float(doc % 2) for doc in range(40) for _ in range(10)]
        docs = [doc for doc in range(40) for _ in range(10)]
        clustered = cluster_bootstrap(values, docs)
        naive = cluster_bootstrap(values, range(len(values)))
        self.assertGreater(
            clustered.high - clustered.low, 2.5 * (naive.high - naive.low)
        )

    def test_bad_input_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            cluster_bootstrap([], [])
        with self.assertRaises(ValueError):
            cluster_bootstrap([1.0], [1, 2])
        with self.assertRaises(ValueError):
            cluster_bootstrap([1.0], [1], confidence=1.0)
        with self.assertRaises(ValueError):
            cluster_bootstrap([1.0], [1], resamples=0)


class PairedDifferenceTests(unittest.TestCase):
    def test_consistent_small_gain_is_detected(self) -> None:
        # Unpaired intervals for 0.50 and 0.60 on 100 questions overlap; the
        # paired one does not, because the candidate never loses a question.
        baseline = [float(i < 50) for i in range(100)]
        candidate = [float(i < 60) for i in range(100)]
        gap = paired_difference(candidate, baseline, range(100))
        self.assertAlmostEqual(gap.mean, 0.10)
        self.assertTrue(gap.excludes_zero)

    def test_identical_systems_do_not_differ(self) -> None:
        gap = paired_difference([1.0, 0.0], [1.0, 0.0], range(2))
        self.assertEqual(gap, Interval(0.0, 0.0, 0.0))
        self.assertFalse(gap.excludes_zero)

    def test_misaligned_systems_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            paired_difference([1.0], [1.0, 0.0], [1, 2])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
