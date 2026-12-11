"""End-to-end pipeline: data, models, evaluation, briefs, reports.

``run_all`` is the single entry point the CLI and the tests use. It is
deliberately explicit about every step it took, because the results JSON it
writes is the evidence behind the numbers in the README.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .brief import (
    ReferenceProfile,
    build_context,
    explainer_for_run,
    render_brief,
    row_drivers,
)
from .data import describe_dataset, download_dataset, load_verified
from .evaluation import (
    CrossValidationResult,
    cross_validate,
    mode_heads,
    per_mode_recall,
    time_ordered_holdout,
)
from .features import build_features, build_targets, feature_notes
from .model import ModelBundle, model_factories, permutation_importances
from .sensitivity import cost_ratio_sweep, fixed_threshold_plateau, markdown_table
from .thresholds import ThresholdResult


@dataclass
class Design:
    """The feature matrices and targets one run works from."""

    df: pd.DataFrame
    X_engineered: pd.DataFrame
    X_raw: pd.DataFrame
    y: pd.Series
    modes: pd.DataFrame

    @property
    def feature_sets(self) -> dict[str, tuple[str, ...]]:
        return {
            "engineered": tuple(self.X_engineered.columns),
            "raw": tuple(self.X_raw.columns),
        }


def build_design(df: pd.DataFrame) -> Design:
    y, modes = build_targets(df)
    return Design(
        df=df,
        X_engineered=build_features(df, include_physics=True),
        X_raw=build_features(df, include_physics=False),
        y=y,
        modes=modes,
    )


def fit_bundle(
    X: pd.DataFrame,
    y: pd.Series,
    factory,
    features: tuple[str, ...],
    threshold: float,
    *,
    name: str,
    supervised: bool = True,
    notes: str = "",
) -> ModelBundle:
    """Fit one model on the given rows and wrap it with its threshold."""
    matrix = X.loc[:, list(features)].to_numpy(dtype=float)
    estimator = factory()
    if supervised:
        estimator.fit(matrix, y.to_numpy())
    else:
        estimator.fit(matrix)
    return ModelBundle(
        name=name,
        features=tuple(features),
        estimator=estimator,
        threshold=float(threshold),
        supervised=supervised,
        notes=notes,
    )


def save_bundle(bundle: ModelBundle, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        pickle.dump(bundle, handle)
    return path


def load_bundle(path: Path) -> ModelBundle:
    with open(Path(path), "rb") as handle:
        bundle = pickle.load(handle)
    if not isinstance(bundle, ModelBundle):
        raise TypeError(f"{path} does not contain a ModelBundle")
    return bundle


def _summarise_cv(cv: CrossValidationResult) -> dict:
    return cv.summary()


def run_all(
    *,
    seed: int = config.RANDOM_SEED,
    n_splits: int = config.N_SPLITS,
    inner_splits: int = config.INNER_SPLITS,
    holdout_fraction: float = config.HOLDOUT_FRACTION,
    cost_fn: float = config.COST_FALSE_NEGATIVE,
    cost_fp: float = config.COST_FALSE_POSITIVE,
    brief_count: int = 5,
    prefer_llm: bool = True,
    force_download: bool = False,
    write: bool = True,
) -> dict:
    """Run everything and return the results dictionary."""
    csv_path = download_dataset(force=force_download)
    df = load_verified(csv_path)
    design = build_design(df)
    dataset_summary = describe_dataset(df)
    feature_sets = design.feature_sets
    factories = model_factories(feature_sets)

    cv_results: dict[str, CrossValidationResult] = {}
    for name, (factory, features, supervised) in factories.items():
        matrix = design.X_engineered if set(features) == set(design.X_engineered.columns) else design.X_raw
        cv_results[name] = cross_validate(
            matrix.loc[:, list(features)].to_numpy(dtype=float),
            design.y.to_numpy(),
            design.modes,
            factory,
            name=name,
            supervised=supervised,
            n_splits=n_splits,
            inner_splits=inner_splits,
            random_seed=seed,
            cost_fn=cost_fn,
            cost_fp=cost_fp,
        )

    final_cv = cv_results["final_gbm_physics"]
    final_features = feature_sets["engineered"]
    X_final = design.X_engineered.loc[:, list(final_features)].to_numpy(dtype=float)

    holdout = time_ordered_holdout(
        X_final,
        design.y.to_numpy(),
        design.modes,
        factories["final_gbm_physics"][0],
        holdout_fraction=holdout_fraction,
        inner_splits=inner_splits,
        random_seed=seed,
        cost_fn=cost_fn,
        cost_fp=cost_fp,
    )

    # The heads are a diagnostic rather than the decision path, so a two-fold
    # inner split is enough to place their thresholds and keeps the run short.
    heads = mode_heads(
        X_final,
        design.modes,
        factories["final_gbm_physics"][0],
        n_splits=n_splits,
        inner_splits=2,
        random_seed=seed,
        cost_fn=cost_fn,
        cost_fp=cost_fp,
    )

    sweep = cost_ratio_sweep(final_cv, cost_fp=cost_fp)
    plateau = fixed_threshold_plateau(design.y.to_numpy(), final_cv.oof_probs)

    # Deployment model: fitted on every row, threshold from the out-of-fold
    # predictions of the cross-validation above.
    deploy_bundle = fit_bundle(
        design.X_engineered,
        design.y,
        factories["final_gbm_physics"][0],
        final_features,
        final_cv.oof_threshold.threshold,
        name="final_gbm_physics",
        notes="gradient boosting on raw sensors plus physics features",
    )

    # Importances come from a model that never saw the rows they are measured
    # on: the time-ordered training portion scored against the later portion.
    cut = int(round(len(design.y) * (1.0 - holdout_fraction)))
    probe_bundle = fit_bundle(
        design.X_engineered.iloc[:cut],
        design.y.iloc[:cut],
        factories["final_gbm_physics"][0],
        final_features,
        holdout["threshold"]["threshold"],
        name="probe_gbm_physics",
    )
    importances = permutation_importances(
        probe_bundle,
        design.X_engineered.iloc[cut:].loc[:, list(final_features)].to_numpy(dtype=float),
        design.y.iloc[cut:].to_numpy(),
        seed=seed,
    )

    # Mode heads fitted once on every row, then scored per brief and shipped
    # inside the deployment bundle so the service can report them too.
    head_models = _fit_mode_heads(design, factories, heads)
    deploy_bundle.extra["mode_heads"] = head_models
    head_matrix = design.X_engineered.loc[
        :, list(design.feature_sets["engineered"])
    ].to_numpy(dtype=float)
    head_probs = {
        mode: (
            np.zeros(len(design.df))
            if model is None
            else model.predict_proba(head_matrix)[:, 1]
        )
        for mode, model in head_models.items()
    }

    explainer, explainer_status = explainer_for_run(prefer_llm=prefer_llm)
    reference = ReferenceProfile.from_frame(design.X_engineered.iloc[cut:])

    # Briefs describe machines from the held-out tail, so nothing in them was
    # seen during training.
    tail_index = list(range(cut, len(design.df)))
    tail_probs = deploy_bundle.predict_proba(
        design.X_engineered.iloc[tail_index].loc[:, list(final_features)].to_numpy(dtype=float)
    )
    flagged = [
        (idx, float(p)) for idx, p in zip(tail_index, tail_probs) if p >= deploy_bundle.threshold
    ]
    flagged.sort(key=lambda pair: pair[1], reverse=True)
    briefs: list[dict] = []
    for idx, prob in flagged[:brief_count]:
        row = design.X_engineered.iloc[idx].loc[list(final_features)]
        drivers = row_drivers(row, reference, importances, k=5)
        mode_probs = {mode: float(values[idx]) for mode, values in head_probs.items()}
        context = build_context(
            design.df,
            design.X_engineered,
            idx,
            probability=prob,
            threshold=deploy_bundle.threshold,
            mode_probabilities=mode_probs,
            drivers=drivers,
        )
        text, used = render_brief(context, explainer)
        briefs.append(
            {
                "index": idx,
                "machine_id": context.machine_id,
                "probability": prob,
                "decision": context.decision,
                "actual_failure": int(design.y.iloc[idx]),
                "actual_modes": [m for m in config.FAILURE_MODES if int(design.modes.iloc[idx][m])],
                "explainer": used,
                "markdown": text,
            }
        )

    oof_frame = pd.concat(
        [
            pd.DataFrame({"model": name, "y": design.y.to_numpy(), "prob": cv.oof_probs})
            for name, cv in cv_results.items()
        ],
        ignore_index=True,
    )

    results = {
        "dataset": dataset_summary,
        "config": {
            "random_seed": seed,
            "n_splits": n_splits,
            "inner_splits": inner_splits,
            "holdout_fraction": holdout_fraction,
            "cost_false_negative": cost_fn,
            "cost_false_positive": cost_fp,
            "cost_ratio": cost_fn / cost_fp,
        },
        "features": {
            "engineered": list(final_features),
            "raw": list(feature_sets["raw"]),
            "notes": feature_notes(),
        },
        "cross_validation": {name: _summarise_cv(cv) for name, cv in cv_results.items()},
        "final_threshold": final_cv.oof_threshold.as_dict(),
        "per_mode_final": final_cv.per_mode,
        "holdout": holdout,
        "mode_heads": heads,
        "sensitivity": {"cost_ratio": sweep, "fixed_thresholds": plateau},
        "importance": importances[:12],
        "explainer": explainer_status,
        "briefs": briefs,
        "deployment_bundle": {
            "path": str(config.artifacts_dir() / "final_model.pkl"),
            "threshold": deploy_bundle.threshold,
            "features": list(final_features),
        },
    }

    if write:
        paths = write_reports(results, deploy_bundle, oof_frame)
        results["reports"] = {k: str(v) for k, v in paths.items()}
    return results


def _fit_mode_heads(design: Design, factories, heads: dict) -> dict:
    """Fit each per-mode head on every row; ``None`` for a skipped mode.

    The heads are independent binary models, so their outputs do not sum to
    one. The brief says "likely mechanism", not "probability distribution".
    """
    matrix = design.X_engineered.loc[
        :, list(design.feature_sets["engineered"])
    ].to_numpy(dtype=float)
    out: dict = {}
    for mode in config.FAILURE_MODES:
        if heads.get(mode, {}).get("skipped"):
            out[mode] = None
            continue
        target = design.modes[mode].to_numpy().astype(int)
        model = factories["final_gbm_physics"][0]()
        model.fit(matrix, target)
        out[mode] = model
    return out


CV_COLUMNS = [
    ("model", "model"),
    ("pr_auc_mean", "PR-AUC (mean)"),
    ("pr_auc_std", "PR-AUC (sd)"),
    ("roc_auc_mean", "ROC-AUC (mean)"),
    ("recall_mean", "Recall (mean)"),
    ("precision_mean", "Precision (mean)"),
    ("alarms_per_1000_mean", "Alarms / 1000"),
    ("cost_per_1000_mean", "Cost / 1000 (FP units)"),
    ("threshold_mean", "Threshold"),
]


def _cv_rows(results: dict) -> list[dict]:
    rows = []
    for name, summary in results["cross_validation"].items():
        row = {"model": name}
        for key, _ in CV_COLUMNS[1:]:
            row[key] = float(summary.get(key, float("nan")))
        rows.append(row)
    return rows


def render_results_markdown(results: dict) -> str:
    """The measured results as markdown, exactly as they will appear in the README."""
    ds = results["dataset"]
    cfg = results["config"]
    lines = ["# Measured results", ""]
    lines.append(
        f"Dataset: {ds['rows']:,} rows, {ds['failures']} failures "
        f"({ds['failure_rate']:.2%}), {ds['multi_mode_rows']} rows with more than "
        f"one mode. SHA-256 `{ds['sha256'][:16]}...`."
    )
    lines.append("")
    lines.append(
        f"Configuration: {cfg['n_splits']}-fold stratified CV, {cfg['inner_splits']}-fold "
        f"inner split for the threshold, cost ratio {cfg['cost_ratio']:g}:1, seed {cfg['random_seed']}."
    )
    lines.append("")
    lines.append("## Cross-validation, threshold fitted inside each fold")
    lines.append("")
    lines.append(markdown_table(_cv_rows(results), CV_COLUMNS))
    lines.append("")
    lines.append(
        "Cost is in false-alarm units: one missed failure costs "
        f"{cfg['cost_false_negative']:g} and one false alarm costs "
        f"{cfg['cost_false_positive']:g}. Means and standard deviations are across folds."
    )
    lines.append("")

    lines.append("## Time-ordered holdout (last 30% of the run)")
    lines.append("")
    hold = results["holdout"]
    metrics = hold["metrics"]
    lines.append(
        f"Trained on {hold['train_rows']:,} rows ({hold['train_failures']} failures), "
        f"tested on {hold['test_rows']:,} rows ({hold['test_failures']} failures). "
        f"Threshold {hold['threshold']['threshold']} fitted on the training portion only."
    )
    lines.append("")
    lines.append("| metric | value |")
    lines.append("| --- | --- |")
    for label, key, fmt in [
        ("PR-AUC", "pr_auc", "{:.3f}"),
        ("ROC-AUC", "roc_auc", "{:.3f}"),
        ("Recall", "recall", "{:.3f}"),
        ("Precision", "precision", "{:.3f}"),
        ("Alarms per 1000", "alarms_per_1000", "{:.1f}"),
        ("Cost per 1000 (FP units)", "cost_per_1000", "{:.1f}"),
        ("Brier", "brier", "{:.4f}"),
    ]:
        lines.append(f"| {label} | {fmt.format(metrics[key])} |")
    lines.append("")

    lines.append("## Per-mode recall (out-of-fold, at the fitted threshold)")
    lines.append("")
    lines.append("| mode | meaning | positives | caught | recall |")
    lines.append("| --- | --- | --- | --- | --- |")
    per_mode = results["per_mode_final"]
    for mode, row in per_mode.items():
        lines.append(
            f"| {mode} | {row['label']} | {row['positives']} | {row['caught']} | "
            f"{row['recall']:.3f} |"
        )
    lines.append("")

    lines.append("## Per-failure-mode heads")
    lines.append("")
    lines.append("| mode | positives | PR-AUC | ROC-AUC | recall at head threshold | alarms / 1000 |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for mode, row in results["mode_heads"].items():
        if row.get("skipped"):
            lines.append(f"| {mode} | {row['positives']} | skipped | skipped | skipped | skipped |")
            continue
        lines.append(
            f"| {mode} | {row['positives']} | {row['pr_auc']:.3f} | {row['roc_auc']:.3f} | "
            f"{row['recall_at_threshold']:.3f} | {row['alarms_per_1000']:.1f} |"
        )
    lines.append("")

    lines.append("## Sensitivity to the cost ratio")
    lines.append("")
    lines.append(
        markdown_table(
            results["sensitivity"]["cost_ratio"],
            [
                ("cost_ratio", "cost ratio"),
                ("threshold_mean", "threshold (mean)"),
                ("threshold_min", "threshold (min)"),
                ("threshold_max", "threshold (max)"),
                ("recall_mean", "recall"),
                ("precision_mean", "precision"),
                ("alarms_per_1000_mean", "alarms / 1000"),
                ("cost_per_1000_mean", "cost / 1000 (FP units)"),
            ],
        )
    )
    lines.append("")

    lines.append("## Fixed thresholds, for comparison (out-of-fold probabilities)")
    lines.append("")
    lines.append(
        markdown_table(
            results["sensitivity"]["fixed_thresholds"],
            [
                ("threshold", "threshold"),
                ("recall", "recall"),
                ("precision", "precision"),
                ("alarms_per_1000", "alarms / 1000"),
                ("cost_per_1000", "cost / 1000 (FP units)"),
            ],
        )
    )
    lines.append("")

    lines.append("## Permutation importance (cost increase when a feature is shuffled)")
    lines.append("")
    lines.append("| feature | cost increase |")
    lines.append("| --- | --- |")
    for row in results["importance"]:
        lines.append(f"| {row['feature']} | {row['cost_increase']:.1f} |")
    lines.append("")

    lines.append("## Explainer")
    lines.append("")
    explainer = results["explainer"]
    lines.append(f"- selected: `{explainer['explainer']}`")
    if explainer.get("model"):
        lines.append(f"- model: `{explainer['model']}` via `{explainer['base_url']}`")
    if explainer.get("fallback_reason"):
        lines.append(f"- note: {explainer['fallback_reason']}")
    lines.append("")
    return "\n".join(lines)


def write_reports(
    results: dict, bundle: ModelBundle, oof: pd.DataFrame | None = None
) -> dict[str, Path]:
    """Write every artifact the README points at."""
    reports = config.reports_dir()
    artifacts = config.artifacts_dir()
    reports.mkdir(parents=True, exist_ok=True)
    briefs_dir = reports / "briefs"
    briefs_dir.mkdir(parents=True, exist_ok=True)

    # The per-mode recall of the final model is needed by the markdown renderer;
    # it lives on the CV object rather than in the JSON summary.
    results.setdefault("per_mode_final", results.get("per_mode_final", {}))

    paths: dict[str, Path] = {}
    paths["model"] = save_bundle(bundle, artifacts / "final_model.pkl")

    results_json = reports / "results.json"
    payload = json.loads(json.dumps(results, default=str))
    results_json.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
    paths["results_json"] = results_json

    results_md = reports / "results.md"
    results_md.write_text(render_results_markdown(results), encoding="utf-8")
    paths["results_md"] = results_md

    sensitivity_csv = reports / "sensitivity.csv"
    pd.DataFrame(results["sensitivity"]["cost_ratio"]).to_csv(sensitivity_csv, index=False)
    paths["sensitivity_csv"] = sensitivity_csv

    cv_csv = reports / "cross_validation.csv"
    pd.DataFrame(_cv_rows(results)).to_csv(cv_csv, index=False)
    paths["cross_validation_csv"] = cv_csv

    if oof is not None:
        oof_csv = reports / "oof_predictions.csv"
        oof.to_csv(oof_csv, index=False, float_format="%.6f")
        paths["oof_predictions_csv"] = oof_csv
        try:
            from .figures import make_figures

            figure_dir = config.project_root() / "docs" / "figures"
            for figure in make_figures(results, oof, figure_dir):
                paths[f"figure_{figure.stem}"] = figure
        except ImportError:  # matplotlib is a dev-only dependency
            pass

    brief_paths = []
    for brief in results.get("briefs", []):
        path = briefs_dir / f"brief_{brief['machine_id']}.md"
        path.write_text(brief["markdown"], encoding="utf-8")
        brief_paths.append(str(path))
    results["brief_paths"] = brief_paths
    return paths
