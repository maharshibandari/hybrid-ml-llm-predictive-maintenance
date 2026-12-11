"""Evaluation: cross-validation, holdout, per-mode heads.

Three separate questions, deliberately kept apart:

1. Cross-validation, five stratified folds, with the decision threshold fitted
   *inside* each fold on inner out-of-fold predictions. This is the headline
   number and it is the only one that estimates how the pipeline behaves on
   machines it has never seen.
2. A time-ordered holdout: train on the first 70% of the run and test on the
   last 30%. Same data, different stress - it checks that the model is not
   leaning on a drift-free random split.
3. Per-mode heads: one classifier per failure mode, because "a failure" is not
   a single thing and a planner needs to know which one is likely.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from . import config
from .thresholds import (
    ThresholdResult,
    confusion_at,
    fit_threshold_nested,
    optimal_threshold,
)


def binary_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    *,
    cost_fn: float = config.COST_FALSE_NEGATIVE,
    cost_fp: float = config.COST_FALSE_POSITIVE,
) -> dict:
    """Ranking metrics plus the operating-point metrics at ``threshold``."""
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs, dtype=float)
    tp, fp, tn, fn = confusion_at(y_true, probs, threshold)
    n = len(y_true)
    positives = max(int((y_true == 1).sum()), 1)
    negatives = max(int((y_true == 0).sum()), 1)
    flagged = tp + fp
    out = {
        "n": n,
        "positives": int((y_true == 1).sum()),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "recall": tp / positives,
        "precision": tp / flagged if flagged else 0.0,
        "specificity": tn / negatives,
        "alarms_per_1000": 1000.0 * flagged / n,
        "expected_cost": fn * cost_fn + fp * cost_fp,
        "cost_per_1000": 1000.0 * (fn * cost_fn + fp * cost_fp) / n,
        "brier": float(brier_score_loss(y_true, probs)),
        "threshold": float(threshold),
    }
    # AUCs need both classes present; a single-class slice has no ranking.
    if 0 < out["positives"] < n:
        out["roc_auc"] = float(roc_auc_score(y_true, probs))
        out["pr_auc"] = float(average_precision_score(y_true, probs))
    else:
        out["roc_auc"] = float("nan")
        out["pr_auc"] = float("nan")
    return out


def per_mode_recall(
    modes: pd.DataFrame, flags: np.ndarray, y_true: np.ndarray | None = None
) -> dict:
    """Recall per failure mode, given a boolean flag per row.

    A row can carry more than one mode, so the per-mode recalls do not average
    to the overall recall. Rows flagged as a failure with no specific mode set
    are counted under ``unlabelled`` so the numbers stay traceable.
    """
    flags = np.asarray(flags).astype(bool)
    out: dict[str, dict] = {}
    for mode in config.FAILURE_MODES:
        mask = modes[mode].to_numpy().astype(bool)
        positives = int(mask.sum())
        caught = int((mask & flags).sum())
        out[mode] = {
            "label": config.MODE_LABELS[mode],
            "positives": positives,
            "caught": caught,
            "recall": caught / positives if positives else float("nan"),
        }
    if y_true is not None:
        y_true = np.asarray(y_true).astype(int)
        any_mode = modes[list(config.FAILURE_MODES)].to_numpy().sum(axis=1) > 0
        unlabelled = (y_true == 1) & ~any_mode
        out["unlabelled_failure"] = {
            "label": "failure with no mode set",
            "positives": int(unlabelled.sum()),
            "caught": int((unlabelled & flags).sum()),
            "recall": (
                float((unlabelled & flags).sum() / unlabelled.sum())
                if unlabelled.sum()
                else float("nan")
            ),
        }
    return out


@dataclass
class FoldPrediction:
    fold: int
    y_train: np.ndarray
    inner_probs: np.ndarray
    y_test: np.ndarray
    test_probs: np.ndarray
    threshold: ThresholdResult
    metrics: dict


@dataclass
class CrossValidationResult:
    name: str
    supervised: bool
    folds: list[FoldPrediction]
    oof_probs: np.ndarray
    oof_threshold: ThresholdResult
    oof_metrics: dict
    per_mode: dict
    fold_metrics: list[dict] = field(default_factory=list)

    def summary(self) -> dict:
        """Mean and spread across folds, plus the pooled out-of-fold view."""
        keys = [
            "roc_auc",
            "pr_auc",
            "recall",
            "precision",
            "alarms_per_1000",
            "cost_per_1000",
            "brier",
        ]
        out = {"model": self.name, "supervised": self.supervised}
        for key in keys:
            values = np.array([m[key] for m in self.fold_metrics], dtype=float)
            values = values[~np.isnan(values)]
            if values.size:
                out[f"{key}_mean"] = float(values.mean())
                out[f"{key}_std"] = float(values.std(ddof=1)) if values.size > 1 else 0.0
        out["threshold_mean"] = float(
            np.mean([f.threshold.threshold for f in self.folds])
        )
        out["threshold_min"] = float(min(f.threshold.threshold for f in self.folds))
        out["threshold_max"] = float(max(f.threshold.threshold for f in self.folds))
        out["oof"] = self.oof_metrics
        return out


def cross_validate(
    X: np.ndarray,
    y: np.ndarray,
    modes: pd.DataFrame,
    model_factory,
    *,
    name: str,
    supervised: bool = True,
    n_splits: int = config.N_SPLITS,
    inner_splits: int = config.INNER_SPLITS,
    random_seed: int = config.RANDOM_SEED,
    cost_fn: float = config.COST_FALSE_NEGATIVE,
    cost_fp: float = config.COST_FALSE_POSITIVE,
) -> CrossValidationResult:
    """Stratified k-fold with the threshold fitted inside every fold."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    splitter = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=random_seed
    )
    folds: list[FoldPrediction] = []
    oof = np.full(len(y), np.nan)

    for fold_index, (train_idx, test_idx) in enumerate(splitter.split(X, y)):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        # Threshold from inner out-of-fold predictions on the training rows only.
        inner_probs = np.full(len(y_train), np.nan)
        inner_splitter = StratifiedKFold(
            n_splits=inner_splits, shuffle=True, random_state=random_seed + fold_index
        )
        for inner_train, inner_test in inner_splitter.split(X_train, y_train):
            inner_model = model_factory()
            if supervised:
                inner_model.fit(X_train[inner_train], y_train[inner_train])
            else:
                inner_model.fit(X_train[inner_train])
            inner_probs[inner_test] = inner_model.predict_proba(X_train[inner_test])[:, 1]
        if np.isnan(inner_probs).any():
            raise RuntimeError("inner out-of-fold predictions incomplete")
        threshold = optimal_threshold(
            y_train, inner_probs, cost_fn=cost_fn, cost_fp=cost_fp
        )

        # The model that is actually scored is fitted on all training rows.
        model = model_factory()
        if supervised:
            model.fit(X_train, y_train)
        else:
            model.fit(X_train)
        test_probs = model.predict_proba(X_test)[:, 1]
        oof[test_idx] = test_probs

        folds.append(
            FoldPrediction(
                fold=fold_index,
                y_train=y_train,
                inner_probs=inner_probs,
                y_test=y_test,
                test_probs=test_probs,
                threshold=threshold,
                metrics=binary_metrics(
                    y_test, test_probs, threshold.threshold, cost_fn=cost_fn, cost_fp=cost_fp
                ),
            )
        )

    if np.isnan(oof).any():
        raise RuntimeError("out-of-fold predictions incomplete")

    oof_threshold = optimal_threshold(y, oof, cost_fn=cost_fn, cost_fp=cost_fp)
    oof_metrics = binary_metrics(
        y, oof, oof_threshold.threshold, cost_fn=cost_fn, cost_fp=cost_fp
    )
    flags = oof >= oof_threshold.threshold
    return CrossValidationResult(
        name=name,
        supervised=supervised,
        folds=folds,
        oof_probs=oof,
        oof_threshold=oof_threshold,
        oof_metrics=oof_metrics,
        per_mode=per_mode_recall(modes, flags, y),
        fold_metrics=[f.metrics for f in folds],
    )


def time_ordered_holdout(
    X: np.ndarray,
    y: np.ndarray,
    modes: pd.DataFrame,
    model_factory,
    *,
    holdout_fraction: float = config.HOLDOUT_FRACTION,
    inner_splits: int = config.INNER_SPLITS,
    random_seed: int = config.RANDOM_SEED,
    supervised: bool = True,
    cost_fn: float = config.COST_FALSE_NEGATIVE,
    cost_fp: float = config.COST_FALSE_POSITIVE,
) -> dict:
    """Train on the earliest rows, test on the latest.

    Rows are assumed to be in acquisition order (they are: UDI is the row
    index), so this split has no shuffle. The threshold is fitted on the
    training portion only.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    n = len(y)
    cut = int(round(n * (1.0 - holdout_fraction)))
    if cut <= 0 or cut >= n:
        raise ValueError("holdout fraction leaves an empty split")

    X_train, y_train = X[:cut], y[:cut]
    X_test, y_test = X[cut:], y[cut:]

    inner_probs = np.full(len(y_train), np.nan)
    inner_splitter = StratifiedKFold(
        n_splits=inner_splits, shuffle=True, random_state=random_seed
    )
    for inner_train, inner_test in inner_splitter.split(X_train, y_train):
        model = model_factory()
        if supervised:
            model.fit(X_train[inner_train], y_train[inner_train])
        else:
            model.fit(X_train[inner_train])
        inner_probs[inner_test] = model.predict_proba(X_train[inner_test])[:, 1]
    threshold = optimal_threshold(y_train, inner_probs, cost_fn=cost_fn, cost_fp=cost_fp)

    model = model_factory()
    if supervised:
        model.fit(X_train, y_train)
    else:
        model.fit(X_train)
    test_probs = model.predict_proba(X_test)[:, 1]
    metrics = binary_metrics(
        y_test, test_probs, threshold.threshold, cost_fn=cost_fn, cost_fp=cost_fp
    )
    return {
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "train_failures": int(y_train.sum()),
        "test_failures": int(y_test.sum()),
        "threshold": threshold.as_dict(),
        "metrics": metrics,
        "per_mode": per_mode_recall(modes.iloc[cut:], test_probs >= threshold.threshold, y_test),
    }


def mode_heads(
    X: np.ndarray,
    modes: pd.DataFrame,
    model_factory,
    *,
    n_splits: int = config.N_SPLITS,
    inner_splits: int = config.INNER_SPLITS,
    random_seed: int = config.RANDOM_SEED,
    cost_fn: float = config.COST_FALSE_NEGATIVE,
    cost_fp: float = config.COST_FALSE_POSITIVE,
) -> dict:
    """One classifier per failure mode, cross-validated the same way.

    Each head is scored on its own binary target, so a head can be useful
    (good recall for its mode) while being nearly useless as a general failure
    alarm. Both readings are reported.
    """
    X = np.asarray(X, dtype=float)
    results: dict[str, dict] = {}
    for mode in config.FAILURE_MODES:
        target = modes[mode].to_numpy().astype(int)
        positives = int(target.sum())
        if positives < n_splits:
            results[mode] = {
                "label": config.MODE_LABELS[mode],
                "positives": positives,
                "skipped": True,
                "reason": "too few positives for stratified folds",
            }
            continue
        splitter = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=random_seed
        )
        probs = np.full(len(target), np.nan)
        thresholds = []
        for fold_index, (train_idx, test_idx) in enumerate(splitter.split(X, target)):
            X_train, y_train = X[train_idx], target[train_idx]
            inner = StratifiedKFold(
                n_splits=inner_splits, shuffle=True, random_state=random_seed + fold_index
            )
            inner_probs = np.full(len(y_train), np.nan)
            for inner_train, inner_test in inner.split(X_train, y_train):
                model = model_factory()
                model.fit(X_train[inner_train], y_train[inner_train])
                inner_probs[inner_test] = model.predict_proba(X_train[inner_test])[:, 1]
            thresholds.append(
                optimal_threshold(y_train, inner_probs, cost_fn=cost_fn, cost_fp=cost_fp)
            )
            model = model_factory()
            model.fit(X_train, y_train)
            probs[test_idx] = model.predict_proba(X[test_idx])[:, 1]
        threshold = float(np.mean([t.threshold for t in thresholds]))
        flagged = probs >= threshold
        caught = int((flagged & (target == 1)).sum())
        results[mode] = {
            "label": config.MODE_LABELS[mode],
            "positives": positives,
            "pr_auc": float(average_precision_score(target, probs)),
            "roc_auc": float(roc_auc_score(target, probs)),
            "threshold": threshold,
            "recall_at_threshold": caught / positives,
            "alarms_per_1000": 1000.0 * float(flagged.mean()),
            "skipped": False,
        }
    return results
