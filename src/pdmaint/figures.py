"""Figures for the README, built from the run's own outputs.

matplotlib is a development dependency, not a runtime one: the pipeline calls
this module in a try/except so a bare install still produces reports.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MODEL_LABELS = {
    "final_gbm_physics": "final: GBM + physics",
    "baseline_gbm_raw": "baseline: GBM, raw sensors",
    "baseline_logreg_raw": "baseline: logistic regression",
    "baseline_isolation_forest": "baseline: isolation forest",
}
MODEL_COLOURS = {
    "final_gbm_physics": "#1b4f9c",
    "baseline_gbm_raw": "#c46a1b",
    "baseline_logreg_raw": "#4a7a3a",
    "baseline_isolation_forest": "#8a8a8a",
}


def make_figures(results: dict, oof: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Write the three README figures and return their paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import average_precision_score, precision_recall_curve

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    # 1. Precision-recall curves, out-of-fold, one line per model.
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for name, group in oof.groupby("model"):
        precision, recall, _ = precision_recall_curve(group["y"], group["prob"])
        ap = average_precision_score(group["y"], group["prob"])
        ax.plot(
            recall,
            precision,
            color=MODEL_COLOURS.get(name, None),
            label=f"{MODEL_LABELS.get(name, name)} (AP {ap:.3f})",
            linewidth=2 if name == "final_gbm_physics" else 1.4,
        )
    base = float(oof.loc[oof["model"] == "final_gbm_physics", "y"].mean())
    ax.axhline(base, color="black", linestyle=":", linewidth=1, label=f"base rate {base:.3f}")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title("Out-of-fold precision-recall, AI4I 2020")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left", fontsize=7.5, frameon=True, framealpha=0.9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = out_dir / "pr_curves.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    # 2. Operating point: recall and cost against the cost ratio.
    sweep = pd.DataFrame(results["sensitivity"]["cost_ratio"])
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(sweep["cost_ratio"], sweep["recall_mean"], marker="o", color="#1b4f9c", label="recall")
    ax.plot(
        sweep["cost_ratio"], sweep["precision_mean"], marker="s", color="#c46a1b", label="precision"
    )
    ax.set_xscale("log")
    ax.set_xlabel("cost of a missed failure relative to a false alarm")
    ax.set_ylabel("score")
    ax.set_title("Operating point moves with the cost assumption")
    ax.grid(alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(
        sweep["cost_ratio"],
        sweep["alarms_per_1000_mean"],
        linestyle="--",
        color="#4a7a3a",
        label="alarms / 1000",
    )
    ax2.set_ylabel("alarms per 1,000 machines")
    handles, labels = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles + handles2, labels + labels2, fontsize=8, frameon=False, loc="center left")
    fig.tight_layout()
    path = out_dir / "cost_sensitivity.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    # 3. Per-mode recall of the final model, out-of-fold.
    per_mode = results["per_mode_final"]
    modes = [m for m in per_mode if m != "unlabelled_failure"]
    values = [per_mode[m]["recall"] for m in modes]
    counts = [per_mode[m]["positives"] for m in modes]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    bars = ax.bar(modes, values, color="#1b4f9c")
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"n={count}",
            ha="center",
            fontsize=8,
        )
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("recall at the fitted threshold")
    ax.set_title("Per-failure-mode recall (out-of-fold)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = out_dir / "mode_recall.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)
    return paths
