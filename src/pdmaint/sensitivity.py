"""Sensitivity of the operating point to the cost assumption.

The 10:1 cost ratio is a judgement, not a measurement, so the pipeline reports
what the same models would do at other ratios. Nothing is refitted: the
per-fold inner out-of-fold probabilities are reused, so the only thing that
changes between rows is the cost weighting and therefore the threshold.
"""

from __future__ import annotations

import numpy as np

from . import config
from .evaluation import CrossValidationResult
from .thresholds import optimal_threshold


def cost_ratio_sweep(
    cv: CrossValidationResult,
    *,
    cost_fp: float = config.COST_FALSE_POSITIVE,
    ratios: tuple[float, ...] = config.COST_RATIOS,
) -> list[dict]:
    """Re-derive the threshold per fold at each cost ratio and score the folds."""
    rows = []
    for ratio in ratios:
        thresholds, recalls, precisions, alarms, costs = [], [], [], [], []
        for fold in cv.folds:
            result = optimal_threshold(
                fold.y_train, fold.inner_probs, cost_fn=ratio * cost_fp, cost_fp=cost_fp
            )
            flags = fold.test_probs >= result.threshold
            y = fold.y_test
            tp = int(np.sum(flags & (y == 1)))
            fp = int(np.sum(flags & (y == 0)))
            fn = int(np.sum(~flags & (y == 1)))
            positives = max(int((y == 1).sum()), 1)
            thresholds.append(result.threshold)
            recalls.append(tp / positives)
            precisions.append(tp / (tp + fp) if (tp + fp) else 0.0)
            alarms.append(1000.0 * (tp + fp) / len(y))
            costs.append(1000.0 * (fn * ratio + fp) / len(y))
        rows.append(
            {
                "cost_ratio": ratio,
                "threshold_mean": float(np.mean(thresholds)),
                "threshold_min": float(np.min(thresholds)),
                "threshold_max": float(np.max(thresholds)),
                "recall_mean": float(np.mean(recalls)),
                "precision_mean": float(np.mean(precisions)),
                "alarms_per_1000_mean": float(np.mean(alarms)),
                "cost_per_1000_mean": float(np.mean(costs)),
            }
        )
    return rows


def fixed_threshold_plateau(
    y: np.ndarray, probs: np.ndarray, thresholds: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)
) -> list[dict]:
    """What a hand-picked threshold would have done, for comparison."""
    y = np.asarray(y).astype(int)
    probs = np.asarray(probs, dtype=float)
    rows = []
    for threshold in thresholds:
        flags = probs >= threshold
        tp = int(np.sum(flags & (y == 1)))
        fp = int(np.sum(flags & (y == 0)))
        fn = int(np.sum(~flags & (y == 1)))
        rows.append(
            {
                "threshold": threshold,
                "recall": tp / max(int((y == 1).sum()), 1),
                "precision": tp / (tp + fp) if (tp + fp) else 0.0,
                "alarms_per_1000": 1000.0 * (tp + fp) / len(y),
                "cost_per_1000": 1000.0
                * (fn * config.COST_FALSE_NEGATIVE + fp * config.COST_FALSE_POSITIVE)
                / len(y),
            }
        )
    return rows


def markdown_table(rows: list[dict], columns: list[tuple[str, str]], float_fmt: str = "{:.3f}") -> str:
    """Render rows as a GitHub-flavoured markdown table."""
    header = "| " + " | ".join(label for _, label in columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, divider]
    for row in rows:
        cells = []
        for key, _ in columns:
            value = row.get(key, "")
            if isinstance(value, float):
                cells.append(float_fmt.format(value))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
