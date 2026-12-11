"""The cost-based threshold: counting, choosing, and refusing bad input."""

from __future__ import annotations

import numpy as np
import pytest

from pdmaint.thresholds import (
    ThresholdResult,
    confusion_at,
    expected_cost,
    fit_threshold_nested,
    optimal_threshold,
    threshold_curve,
)


def test_confusion_at_counts_all_four_cells():
    y = np.array([1, 1, 0, 0, 1])
    probs = np.array([0.9, 0.2, 0.8, 0.1, 0.6])
    tp, fp, tn, fn = confusion_at(y, probs, 0.5)
    assert (tp, fp, tn, fn) == (2, 1, 1, 1)


def test_expected_cost_weights_misses_ten_to_one():
    y = np.array([1, 1, 0, 0])
    probs = np.array([0.9, 0.1, 0.6, 0.2])
    # one miss (10) and one false alarm (1)
    assert expected_cost(y, probs, 0.5) == 11.0


def test_optimal_threshold_prefers_catching_failures_when_misses_are_expensive():
    y = np.array([1, 1, 1, 0, 0, 0])
    probs = np.array([0.9, 0.55, 0.45, 0.5, 0.2, 0.1])
    result = optimal_threshold(y, probs, cost_fn=10.0, cost_fp=1.0)
    # At 0.45 all three failures are caught for one false alarm: cost 1.
    assert result.threshold <= 0.45
    assert result.false_negatives == 0
    assert result.expected_cost == pytest.approx(1.0)


def test_optimal_threshold_raises_the_bar_when_false_alarms_are_expensive():
    y = np.array([1, 1, 1, 0, 0, 0])
    probs = np.array([0.9, 0.55, 0.45, 0.5, 0.2, 0.1])
    result = optimal_threshold(y, probs, cost_fn=1.0, cost_fp=1.0)
    assert result.threshold > 0.45


def test_optimal_threshold_breaks_ties_towards_fewer_alarms():
    y = np.array([1, 0])
    probs = np.array([0.4, 0.3])
    # Any threshold in (0.3, 0.4] costs the same (one miss, no alarm).
    result = optimal_threshold(y, probs, cost_fn=1.0, cost_fp=1.0, grid=(0.31, 0.35, 0.39))
    assert result.threshold == 0.39


def test_optimal_threshold_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        optimal_threshold(np.array([1, 0, 1]), np.array([0.1, 0.2]))


def test_optimal_threshold_rejects_empty_input():
    with pytest.raises(ValueError):
        optimal_threshold(np.array([]), np.array([]))


def test_threshold_result_reports_cost_per_1000():
    result = ThresholdResult(
        threshold=0.5, expected_cost=20.0, false_negatives=2, false_positives=0, n=1000
    )
    assert result.cost_per_1000 == pytest.approx(20.0)
    assert result.as_dict()["threshold"] == 0.5


def test_threshold_curve_is_monotone_in_recall():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    probs = np.clip(y * 0.4 + rng.random(500) * 0.6, 0, 1)
    rows = threshold_curve(y, probs, grid=tuple(np.linspace(0.05, 0.95, 19)))
    recalls = [r["recall"] for r in rows]
    assert recalls == sorted(recalls, reverse=True)


def test_fit_threshold_nested_uses_every_training_row(design):
    from tests.conftest import fast_factory

    X = design.X_engineered.to_numpy(dtype=float)
    y = design.y.to_numpy()
    result = fit_threshold_nested(X, y, fast_factory, inner_splits=2)
    assert isinstance(result, ThresholdResult)
    assert result.n == len(y)
    assert 0.0 <= result.threshold <= 1.0
    assert result.false_negatives + result.false_positives < len(y)
