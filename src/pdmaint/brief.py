"""Assemble a maintenance brief from a scored machine.

The brief is the deliverable a planner actually reads, so it is built from the
same numbers the model produced and from per-row evidence: how far each reading
sits from the training distribution, weighted by how much that feature costs
when it is shuffled. The explainer only chooses the words.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config
from .explain import (
    BriefContext,
    Explainer,
    LLMExplainerError,
    OpenAICompatibleExplainer,
    TemplateExplainer,
    default_explainer,
    llm_status,
)

DISPLAY_SENSORS = {
    "Air temperature [K]": ("air temperature", "K"),
    "Process temperature [K]": ("process temperature", "K"),
    "Rotational speed [rpm]": ("rotational speed", "rpm"),
    "Torque [Nm]": ("torque", "Nm"),
    "Tool wear [min]": ("tool wear", "min"),
}
DISPLAY_DERIVED = {
    "power_w": ("shaft power", "W"),
    "temp_gap_k": ("process-air gap", "K"),
    "wear_torque": ("wear x torque", "min*Nm"),
    "strain_index": ("torque per 1000 rpm", "Nm"),
}


@dataclass
class ReferenceProfile:
    """Median and spread of the training rows, used for per-row deviations."""

    median: dict[str, float]
    std: dict[str, float]

    @classmethod
    def from_frame(cls, X: pd.DataFrame) -> "ReferenceProfile":
        return cls(
            median={c: float(X[c].median()) for c in X.columns},
            std={c: float(X[c].std(ddof=0)) or 1.0 for c in X.columns},
        )


def row_drivers(
    row: pd.Series,
    reference: ReferenceProfile,
    importances: list[dict],
    *,
    k: int = 5,
) -> list[dict]:
    """Rank this machine's readings by deviation and by feature usefulness."""
    weight = {d["feature"]: max(d["cost_increase"], 0.0) for d in importances}
    top_weight = max(weight.values(), default=0.0) or 1.0
    rows = []
    for feature in row.index:
        value = float(row[feature])
        ref = reference.median[feature]
        spread = reference.std[feature] or 1.0
        z = (value - ref) / spread
        rows.append(
            {
                "feature": feature,
                "value": value,
                "reference": ref,
                "z": z,
                "direction": "above" if z >= 0 else "below",
                "importance_weight": weight.get(feature, 0.0) / top_weight,
                "cost_increase": weight.get(feature, 0.0),
            }
        )
    # Rank by how surprising the reading is *and* how much the model leans on it.
    rows.sort(key=lambda r: abs(r["z"]) * (0.25 + r["importance_weight"]), reverse=True)
    return rows[:k]


def build_context(
    df: pd.DataFrame,
    X: pd.DataFrame,
    index: int,
    *,
    probability: float,
    threshold: float,
    mode_probabilities: dict[str, float],
    drivers: list[dict],
    model_name: str = "final_gbm_physics",
) -> BriefContext:
    """Turn one row plus its scores into a :class:`BriefContext`."""
    row = X.iloc[index]
    raw = df.iloc[index]
    sensors = {
        DISPLAY_SENSORS.get(col, (col, ""))[0]: float(raw[col])
        for col in config.RAW_SENSORS
    }
    derived = {
        DISPLAY_DERIVED.get(col, (col, ""))[0]: float(row[col])
        for col in DISPLAY_DERIVED
    }
    return BriefContext(
        machine_id=str(raw.get("Product ID", raw.get("UDI", index))),
        product_type=str(raw[config.TYPE_COLUMN]),
        sensors=sensors,
        derived=derived,
        probability=float(probability),
        threshold=float(threshold),
        decision="flag" if probability >= threshold else "pass",
        mode_probabilities=mode_probabilities,
        drivers=drivers,
        model_name=model_name,
        cost_false_negative=config.COST_FALSE_NEGATIVE,
        cost_false_positive=config.COST_FALSE_POSITIVE,
        dataset_note=config.DATASET_CITATION,
    )


def explainer_for_run(prefer_llm: bool = True) -> tuple[Explainer, dict]:
    """Pick an explainer and report what was chosen and why.

    Returns the explainer plus a status record that lands in the results JSON,
    so a reader can tell whether a brief was written by a template or a model.
    """
    status = llm_status()
    if prefer_llm and status["configured"]:
        explainer = OpenAICompatibleExplainer.from_env()
        if explainer is not None:
            return explainer, {
                "explainer": explainer.name,
                "model": explainer.model,
                "base_url": explainer.base_url,
                "llm_configured": True,
                "fallback_reason": None,
            }
    return default_explainer(), {
        "explainer": "template",
        "model": None,
        "base_url": None,
        "llm_configured": False,
        "fallback_reason": (
            "LLM explainer not configured; set "
            + " and ".join(status["missing"])
            + " to enable it. Briefs below were rendered by the template."
        )
        if status["missing"]
        else None,
    }


def render_brief(
    context: BriefContext, explainer: Explainer | None = None
) -> tuple[str, str]:
    """Render one brief, falling back to the template if the LLM call fails."""
    explainer = explainer or default_explainer()
    try:
        return explainer.explain(context), explainer.name
    except LLMExplainerError as exc:
        template = TemplateExplainer()
        note = (
            f"\n_LLM explainer failed ({exc}); this brief was rendered by the "
            "template instead._\n"
        )
        return template.explain(context).rstrip() + "\n" + note, "template"
