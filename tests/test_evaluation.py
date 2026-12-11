"""Metrics, cross-validation, holdout and per-mode heads."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pdmaint import config
from pdmaint.evaluation import (
    binary_metrics,
    cross_validate,
    mode_heads,
    per_mode_recall,
    time_ordered_holdout,
)
from tests.conftest import fast_factory


def test_binary_metrics_matches_a_hand_counted_confusion():
    y = np.array([1, 1, 0, 0, 1, 0])
    probs = np.array([0.9, 0.2, 0.8, 0.1, 0.6, 0.05])
    metrics = binary_metrics(y, probs, 0.5)
    assert (metrics["tp"], metrics["fp"], metrics["tn"], metrics["fn"]) == (2, 1, 2, 1)
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["expected_cost"] == pytest.approx(11.0)  # one miss (10) + one false alarm (1)


def test_binary_metrics_survives_a_single_class_slice():
    metrics = binary_metrics(np.zeros(10, dtype=int), np.linspace(0, 1, 10), 0.5)
    assert np.isnan(metrics["roc_auc"])
    assert metrics["recall"] == 0.0


def test_per_mode_recall_attributes_multi_mode_rows_to_both_modes():
    modes = pd.DataFrame(
        {
            "TWF": [1, 0, 0],
            "HDF": [1, 1, 0],
            "PWF": [0, 0, 0],
            "OSF": [0, 0, 1],
            "RNF": [0, 0, 0],
        }
    )
    flags = np.array([True, False, True])
    out = per_mode_recall(modes, flags)
    assert out["TWF"]["positives"] == 1 and out["TWF"]["recall"] == 1.0
    assert out["HDF"]["positives"] == 2 and out["HDF"]["recall"] == pytest.approx(0.5)
    assert out["OSF"]["recall"] == 1.0
    assert out["PWF"]["positives"] == 0 and np.isnan(out["PWF"]["recall"])


def test_per_mode_recall_tracks_unlabelled_failures():
    modes = pd.DataFrame({m: [0] for m in config.FAILURE_MODES})
    out = per_mode_recall(modes, np.array([True]), np.array([1]))
    assert out["unlabelled_failure"]["positives"] == 1
    assert out["unlabelled_failure"]["recall"] == 1.0


def test_cross_validate_covers_every_row_exactly_once(design):
    X = design.X_engineered.to_numpy(dtype=float)
    result = cross_validate(
        X,
        design.y.to_numpy(),
        design.modes,
        fast_factory,
        name="test",
        n_splits=3,
        inner_splits=2,
    )
    assert len(result.folds) == 3
    assert len(result.oof_probs) == len(design.y)
    assert not np.isnan(result.oof_probs).any()
    sizes = [len(f.y_test) for f in result.folds]
    assert sum(sizes) == len(design.y)


def test_cross_validate_fits_a_threshold_per_fold(design):
    X = design.X_engineered.to_numpy(dtype=float)
    result = cross_validate(
        X, design.y.to_numpy(), design.modes, fast_factory, name="test", n_splits=3, inner_splits=2
    )
    thresholds = [f.threshold.threshold for f in result.folds]
    assert all(0.0 < t < 1.0 for t in thresholds)
    assert result.oof_threshold.threshold in config.THRESHOLD_GRID
    summary = result.summary()
    assert "pr_auc_mean" in summary and "cost_per_1000_mean" in summary


def test_time_ordered_holdout_does_not_shuffle(design):
    X = design.X_engineered.to_numpy(dtype=float)
    out = time_ordered_holdout(
        X,
        design.y.to_numpy(),
        design.modes,
        fast_factory,
        holdout_fraction=0.25,
        inner_splits=2,
    )
    assert out["train_rows"] == int(round(len(design.y) * 0.75))
    assert out["train_rows"] + out["test_rows"] == len(design.y)
    assert out["test_failures"] == int(design.y.iloc[out["train_rows"] :].sum())


def test_time_ordered_holdout_rejects_a_degenerate_fraction(design):
    X = design.X_engineered.to_numpy(dtype=float)
    with pytest.raises(ValueError):
        time_ordered_holdout(
            X, design.y.to_numpy(), design.modes, fast_factory, holdout_fraction=0.0
        )


def test_mode_heads_skip_a_mode_with_too_few_positives(design):
    modes = design.modes.copy()
    modes["RNF"] = 0
    heads = mode_heads(
        design.X_engineered.to_numpy(dtype=float),
        modes,
        fast_factory,
        n_splits=3,
        inner_splits=2,
    )
    assert heads["RNF"]["skipped"] is True
    assert "pr_auc" not in heads["RNF"]
    assert heads["HDF"]["positives"] == int(design.modes["HDF"].sum())
