import unittest

import numpy as np
import pandas as pd

from research.backtest import BacktestConfig, backtest_summary, run_backtest
from research.evaluation import align_predictions, classification_metrics
from research.targets import binary_next_day_target
from research.validation import assert_no_temporal_overlap, walk_forward_splits


class ValidationTests(unittest.TestCase):
    def test_walk_forward_splits_are_chronological_and_purged(self):
        splits = list(
            walk_forward_splits(
                n_samples=20,
                train_size=10,
                validation_size=3,
                step_size=3,
                embargo_size=2,
                expanding=False,
            )
        )

        self.assertGreater(len(splits), 0)
        for split in splits:
            assert_no_temporal_overlap(split, embargo_size=2)
            self.assertEqual(len(split.train_indices), 10)
            self.assertEqual(len(split.validation_indices), 3)

    def test_expanding_split_keeps_all_prior_training_rows(self):
        split = list(
            walk_forward_splits(
                n_samples=15,
                train_size=8,
                validation_size=2,
                step_size=2,
            )
        )[0]
        np.testing.assert_array_equal(split.train_indices, np.arange(8))


class TargetAndEvaluationTests(unittest.TestCase):
    def test_target_uses_next_period_return(self):
        index = pd.date_range("2024-01-01", periods=4, freq="D")
        prices = pd.Series([100.0, 110.0, 99.0, 100.0], index=index)
        target = binary_next_day_target(prices, threshold=0.0)
        np.testing.assert_array_equal(target.iloc[:3].values, [1, 0, 1])
        self.assertTrue(pd.isna(target.iloc[-1]))

    def test_prediction_alignment_uses_exact_dates(self):
        index = pd.date_range("2024-01-01", periods=3, freq="D")
        predictions = pd.Series([0.2, 0.7, 0.9], index=index)
        targets = pd.Series([0, 1, 1], index=index)
        aligned_predictions, aligned_targets = align_predictions(
            predictions,
            targets,
        )
        np.testing.assert_array_equal(aligned_targets.values, [0, 1, 1])
        np.testing.assert_array_equal(
            aligned_predictions.index,
            aligned_targets.index,
        )

    def test_metrics_return_expected_core_values(self):
        index = pd.date_range("2024-01-01", periods=4, freq="D")
        targets = pd.Series([0, 1, 0, 1], index=index)
        probabilities = pd.Series([0.1, 0.9, 0.2, 0.8], index=index)
        metrics = classification_metrics(targets, probabilities)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["f1"], 1.0)
        self.assertEqual(metrics["roc_auc"], 1.0)


class BacktestTests(unittest.TestCase):
    def test_signal_is_executed_in_the_next_period(self):
        index = pd.date_range("2024-01-01", periods=3, freq="D")
        signals = pd.Series([1, 0, 0], index=index)
        prices = pd.Series([100.0, 110.0, 121.0], index=index)
        result = run_backtest(
            signals,
            prices,
            BacktestConfig(transaction_cost=0.0),
        )
        np.testing.assert_array_equal(result["position"].values, [0, 1, 0])
        np.testing.assert_allclose(result["strategy_return"].values, [0, 0.1, 0])

    def test_backtest_summary_reports_benchmark_and_drawdown(self):
        index = pd.date_range("2024-01-01", periods=4, freq="D")
        signals = pd.Series([1, 0, 0, 0], index=index)
        prices = pd.Series([100.0, 110.0, 99.0, 100.0], index=index)
        result = run_backtest(
            signals,
            prices,
            BacktestConfig(transaction_cost=0.0),
        )
        summary = backtest_summary(result)
        self.assertGreater(summary["total_return"], 0.0)
        self.assertLessEqual(summary["max_drawdown"], 0.0)
        self.assertEqual(summary["n_trades"], 2)


if __name__ == "__main__":
    unittest.main()
