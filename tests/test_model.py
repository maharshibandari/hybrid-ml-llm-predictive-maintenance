"""Estimators and the shared model surface."""

from __future__ import annotations

import numpy as np
import pytest

from pdmaint.model import (
    AnomalyScorer,
    ModelBundle,
    final_estimator,
    isolation_forest_estimator,
    model_factories,
    permutation_importances,
    raw_gbm_estimator,
    raw_logreg_estimator,
)


def test_final_estimator_produces_probabilities(design):
    X = design.X_engineered.to_numpy(dtype=float)
    model = final_estimator()
    model.fit(X, design.y.to_numpy())
    probs = model.predict_proba(X)[:, 1]
    assert probs.shape == (len(X),)
    assert ((probs >= 0) & (probs <= 1)).all()


def test_raw_baselines_fit_the_raw_matrix(design):
    X = design.X_raw.to_numpy(dtype=float)
    y = design.y.to_numpy()
    for factory in (raw_gbm_estimator, raw_logreg_estimator):
        model = factory()
        model.fit(X, y)
        assert model.predict_proba(X)[:, 1].shape == (len(X),)


def test_isolation_forest_never_sees_the_labels(design):
    X = design.X_raw.to_numpy(dtype=float)
    scorer = isolation_forest_estimator()
    scorer.fit(X)  # no y: that is the point of the baseline
    probs = scorer.predict_proba(X)[:, 1]
    assert ((probs >= 0) & (probs <= 1)).all()


def test_anomaly_scorer_is_monotone_in_the_raw_score(design):
    X = design.X_raw.to_numpy(dtype=float)
    scorer = isolation_forest_estimator().fit(X)
    raw = scorer._score(X)
    probs = scorer.predict_proba(X)[:, 1]
    order = np.argsort(raw)
    assert np.all(np.diff(probs[order]) >= -1e-12)


def test_model_bundle_decides_at_its_threshold(design, bundle):
    X = design.X_engineered.to_numpy(dtype=float)[:20]
    probs = bundle.predict_proba(X)
    flags = bundle.decide(probs)
    assert np.array_equal(flags, probs >= bundle.threshold)


def test_model_factories_cover_the_required_models(design):
    factories = model_factories(design.feature_sets)
    assert set(factories) == {
        "final_gbm_physics",
        "baseline_logreg_raw",
        "baseline_gbm_raw",
        "baseline_isolation_forest",
    }
    assert factories["baseline_isolation_forest"][2] is False
    assert factories["final_gbm_physics"][1] == design.feature_sets["engineered"]


def test_permutation_importances_cover_every_feature(design, bundle):
    X = design.X_engineered.to_numpy(dtype=float)
    y = design.y.to_numpy()
    rows = permutation_importances(bundle, X, y, seed=3)
    assert len(rows) == X.shape[1]
    assert {r["feature"] for r in rows} == set(bundle.features)
    assert rows == sorted(rows, key=lambda r: r["cost_increase"], reverse=True)
