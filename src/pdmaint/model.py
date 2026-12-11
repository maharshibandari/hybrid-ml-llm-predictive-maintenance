"""Estimators: the final model and the three baselines.

Every model exposes the same tiny surface, ``fit`` and ``predict_proba``, so
the evaluation code does not care whether it is looking at a supervised
classifier or an unsupervised anomaly detector.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config


class SupportsFitPredict(Protocol):
    def fit(self, X, y=None): ...

    def predict_proba(self, X): ...


class AnomalyScorer:
    """Wrap an unsupervised detector so it can be scored like a classifier.

    ``IsolationForest.decision_function`` is higher for normal rows. We negate
    it (so higher means stranger) and map it to [0, 1] with the empirical CDF
    of the training scores. The mapping is monotone, so it changes nothing
    about ranking; it only puts the score on the same scale as a probability,
    which lets the same threshold search apply. It is *not* a calibrated
    probability and the README says so.
    """

    def __init__(self, estimator: IsolationForest):
        self.estimator = estimator
        self._sorted_train_scores = np.array([0.0])

    def fit(self, X, y=None):
        self.estimator.fit(X)
        scores = -self.estimator.decision_function(X)
        self._sorted_train_scores = np.sort(scores)
        return self

    def _score(self, X) -> np.ndarray:
        return -self.estimator.decision_function(X)

    def predict_proba(self, X) -> np.ndarray:
        scores = self._score(X)
        ref = self._sorted_train_scores
        upper = np.searchsorted(ref, scores, side="right")
        lower = np.searchsorted(ref, scores, side="left")
        mid = (upper + lower) / 2.0
        p = np.clip(mid / max(len(ref), 1), 0.0, 1.0)
        return np.column_stack([1.0 - p, p])


def final_estimator(seed: int = config.RANDOM_SEED) -> HistGradientBoostingClassifier:
    """Gradient boosting on the engineered feature set."""
    return HistGradientBoostingClassifier(
        max_iter=400,
        learning_rate=0.06,
        max_leaf_nodes=15,
        min_samples_leaf=25,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=seed,
    )


def raw_gbm_estimator(seed: int = config.RANDOM_SEED) -> HistGradientBoostingClassifier:
    """Same booster, raw sensors only. Isolates the value of the features."""
    return HistGradientBoostingClassifier(
        max_iter=400,
        learning_rate=0.06,
        max_leaf_nodes=15,
        min_samples_leaf=25,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=seed,
    )


def raw_logreg_estimator(seed: int = config.RANDOM_SEED) -> Pipeline:
    """Logistic regression on standardised raw sensors."""
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )


def isolation_forest_estimator(seed: int = config.RANDOM_SEED) -> AnomalyScorer:
    """Unsupervised baseline: no labels at fit time, ever."""
    return AnomalyScorer(
        IsolationForest(
            n_estimators=300,
            max_samples="auto",
            contamination=float(config.DATASET_FAILURES / config.DATASET_ROWS),
            random_state=seed,
            n_jobs=1,
        )
    )


@dataclass
class ModelBundle:
    """A fitted model, its feature list and its decision threshold."""

    name: str
    features: tuple[str, ...]
    estimator: SupportsFitPredict
    threshold: float = 0.5
    supervised: bool = True
    notes: str = ""
    extra: dict = field(default_factory=dict)

    def predict_proba(self, X) -> np.ndarray:
        return self.estimator.predict_proba(X)[:, 1]

    def decide(self, probs) -> np.ndarray:
        return np.asarray(probs) >= self.threshold


def model_factories(feature_sets: dict[str, tuple[str, ...]]):
    """Return ``{name: (factory, features, supervised)}`` for every model."""
    return {
        "final_gbm_physics": (
            final_estimator,
            feature_sets["engineered"],
            True,
        ),
        "baseline_logreg_raw": (
            raw_logreg_estimator,
            feature_sets["raw"],
            True,
        ),
        "baseline_gbm_raw": (
            raw_gbm_estimator,
            feature_sets["raw"],
            True,
        ),
        "baseline_isolation_forest": (
            isolation_forest_estimator,
            feature_sets["raw"],
            False,
        ),
    }


def permutation_importances(
    bundle: ModelBundle, X: np.ndarray, y: np.ndarray, *, seed: int = config.RANDOM_SEED
) -> list[dict]:
    """Permutation importance on a fitted bundle, as plain dicts.

    Tree impurity importance would favour the high-cardinality physics columns
    for reasons that have nothing to do with their usefulness out of sample, so
    this uses shuffled-column importance on held-out rows instead.
    """
    rng = np.random.default_rng(seed)
    base_probs = bundle.predict_proba(X)
    base_cost = float(
        np.sum((base_probs < bundle.threshold) & (y == 1)) * config.COST_FALSE_NEGATIVE
        + np.sum((base_probs >= bundle.threshold) & (y == 0)) * config.COST_FALSE_POSITIVE
    )
    rows = []
    for index, name in enumerate(bundle.features):
        permuted = X.copy()
        permuted[:, index] = permuted[rng.permutation(len(permuted)), index]
        probs = bundle.predict_proba(permuted)
        cost = float(
            np.sum((probs < bundle.threshold) & (y == 1)) * config.COST_FALSE_NEGATIVE
            + np.sum((probs >= bundle.threshold) & (y == 0)) * config.COST_FALSE_POSITIVE
        )
        rows.append({"feature": name, "cost_increase": cost - base_cost})
    rows.sort(key=lambda r: r["cost_increase"], reverse=True)
    return rows
