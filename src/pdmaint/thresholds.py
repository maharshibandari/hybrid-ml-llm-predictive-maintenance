"""Cost-based decision thresholds.

A classifier outputs a probability; a plant needs a yes/no. The cut point is a
business decision, not a modelling one: a missed failure costs roughly ten
times a false alarm here (unplanned stop and a scrapped part against one
unnecessary inspection). So the threshold minimises expected cost

    cost(t) = FN(t) * cost_fn + FP(t) * cost_fp

on predictions the model did not train on. "Did not train on" is the part that
is easy to get wrong: picking the threshold on the same rows that fitted the
model gives an optimistic cut point. ``fit_threshold_nested`` builds an inner
out-of-fold set inside the training data for exactly that reason.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedKFold

from . import config


@dataclass(frozen=True)
class ThresholdResult:
    """A chosen cut point and the numbers that justified it."""

    threshold: float
    expected_cost: float
    false_negatives: int
    false_positives: int
    n: int

    @property
    def cost_per_1000(self) -> float:
        return 1000.0 * self.expected_cost / self.n if self.n else 0.0

    def as_dict(self) -> dict:
        return {
            "threshold": round(self.threshold, 4),
            "expected_cost": round(self.expected_cost, 2),
            "false_negatives": self.false_negatives,
            "false_positives": self.false_positives,
            "cost_per_1000": round(self.cost_per_1000, 2),
        }


def confusion_at(
    y_true: np.ndarray, probs: np.ndarray, threshold: float
) -> tuple[int, int, int, int]:
    """Return ``(tp, fp, tn, fn)`` for a threshold."""
    y_true = np.asarray(y_true).astype(int)
    flags = np.asarray(probs) >= threshold
    tp = int(np.sum(flags & (y_true == 1)))
    fp = int(np.sum(flags & (y_true == 0)))
    tn = int(np.sum(~flags & (y_true == 0)))
    fn = int(np.sum(~flags & (y_true == 1)))
    return tp, fp, tn, fn


def expected_cost(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    cost_fn: float = config.COST_FALSE_NEGATIVE,
    cost_fp: float = config.COST_FALSE_POSITIVE,
) -> float:
    """Total misclassification cost at one threshold."""
    _, fp, _, fn = confusion_at(y_true, probs, threshold)
    return fn * cost_fn + fp * cost_fp


def optimal_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    cost_fn: float = config.COST_FALSE_NEGATIVE,
    cost_fp: float = config.COST_FALSE_POSITIVE,
    grid: tuple[float, ...] | None = None,
) -> ThresholdResult:
    """Threshold that minimises expected cost on the given rows.

    Ties are broken towards the higher threshold, which raises fewer alarms for
    the same cost. A grid is used rather than every observed probability so the
    chosen cut is a round number a maintenance planner can act on, and so the
    result does not depend on which rows happened to be scored.
    """
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs, dtype=float)
    if y_true.shape != probs.shape:
        raise ValueError("y_true and probs must have the same shape")
    if len(y_true) == 0:
        raise ValueError("cannot fit a threshold on zero rows")

    grid = tuple(grid or config.THRESHOLD_GRID)
    best: ThresholdResult | None = None
    for threshold in grid:
        tp, fp, tn, fn = confusion_at(y_true, probs, threshold)
        cost = fn * cost_fn + fp * cost_fp
        if best is None or cost < best.expected_cost or (
            cost == best.expected_cost and threshold > best.threshold
        ):
            best = ThresholdResult(
                threshold=float(threshold),
                expected_cost=float(cost),
                false_negatives=fn,
                false_positives=fp,
                n=int(len(y_true)),
            )
    assert best is not None
    return best


def threshold_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    cost_fn: float = config.COST_FALSE_NEGATIVE,
    cost_fp: float = config.COST_FALSE_POSITIVE,
    grid: tuple[float, ...] | None = None,
) -> list[dict]:
    """Cost, recall and alarm rate at every threshold in the grid."""
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs, dtype=float)
    positives = max(int((y_true == 1).sum()), 1)
    rows = []
    for threshold in tuple(grid or config.THRESHOLD_GRID):
        tp, fp, tn, fn = confusion_at(y_true, probs, threshold)
        rows.append(
            {
                "threshold": threshold,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "recall": tp / positives,
                "alarms_per_1000": 1000.0 * (tp + fp) / len(y_true),
                "expected_cost": fn * cost_fn + fp * cost_fp,
            }
        )
    return rows


def fit_threshold_nested(
    X,
    y,
    model_factory,
    *,
    cost_fn: float = config.COST_FALSE_NEGATIVE,
    cost_fp: float = config.COST_FALSE_POSITIVE,
    inner_splits: int = config.INNER_SPLITS,
    random_seed: int = config.RANDOM_SEED,
    grid: tuple[float, ...] | None = None,
) -> ThresholdResult:
    """Fit a threshold on inner out-of-fold predictions of the training rows.

    The model handed back to the caller is a *different* fit on all of the
    training rows, so the threshold has never seen the model it will be applied
    to. This is the nested part of the cross-validation, and it is what keeps
    the reported cost honest.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    probs = np.full(len(y), np.nan)
    splitter = StratifiedKFold(
        n_splits=inner_splits, shuffle=True, random_state=random_seed
    )
    for train_idx, test_idx in splitter.split(X, y):
        model = model_factory()
        model.fit(X[train_idx], y[train_idx])
        probs[test_idx] = model.predict_proba(X[test_idx])[:, 1]
    if np.isnan(probs).any():
        raise RuntimeError("inner out-of-fold predictions incomplete")
    return optimal_threshold(y, probs, cost_fn=cost_fn, cost_fp=cost_fp, grid=grid)
