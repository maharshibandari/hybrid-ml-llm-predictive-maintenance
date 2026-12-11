"""FastAPI service exposing the fitted model.

Two endpoints, both cheap: ``/health`` reports whether a model is loaded and
which one, and ``/predict`` scores one machine reading and optionally returns
the maintenance brief.

The model is loaded from ``PDM_MODEL_PATH`` (default ``artifacts/final_model.pkl``)
on first use, so importing this module never trains anything. ``set_bundle``
exists so tests can inject a small fitted model.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import config
from .brief import ReferenceProfile, build_context, render_brief, row_drivers
from .model import ModelBundle

_BUNDLE: ModelBundle | None = None
_REFERENCE: ReferenceProfile | None = None

app = FastAPI(
    title="Predictive maintenance",
    version="1.0.0",
    description=(
        "Scores one machine reading against a gradient-boosting failure model "
        "trained on the UCI AI4I 2020 dataset and returns the decision at the "
        "cost-based threshold."
    ),
)


class Reading(BaseModel):
    """One machine reading, in the dataset's units."""

    air_temperature_k: float = Field(..., ge=250, le=400, description="air temperature, K")
    process_temperature_k: float = Field(..., ge=250, le=400, description="process temperature, K")
    rotational_speed_rpm: float = Field(..., ge=0, le=10000, description="spindle speed, rpm")
    torque_nm: float = Field(..., ge=0, le=500, description="torque, Nm")
    tool_wear_min: float = Field(..., ge=0, le=1000, description="accumulated tool wear, minutes")
    product_type: str = Field("M", pattern="^[LMH]$", description="product quality variant")
    include_brief: bool = Field(False, description="render the maintenance brief")


class Prediction(BaseModel):
    probability: float
    threshold: float
    decision: str
    mode_probabilities: dict[str, float]
    brief: str | None = None


def set_bundle(bundle: ModelBundle, reference: ReferenceProfile | None = None) -> None:
    """Inject a fitted bundle (used by tests and by the CLI)."""
    global _BUNDLE, _REFERENCE
    _BUNDLE = bundle
    _REFERENCE = reference


def get_bundle() -> ModelBundle:
    """Load the deployment bundle on first use."""
    global _BUNDLE
    if _BUNDLE is not None:
        return _BUNDLE
    path = Path(os.environ.get("PDM_MODEL_PATH", config.artifacts_dir() / "final_model.pkl"))
    if not path.exists():
        raise HTTPException(
            status_code=503,
            detail=(
                f"no model at {path}; run `pdmaint all` first or set PDM_MODEL_PATH"
            ),
        )
    from .pipeline import load_bundle

    _BUNDLE = load_bundle(path)
    return _BUNDLE


def reading_to_frame(reading: Reading) -> pd.DataFrame:
    """Build the one-row frame the feature builder expects."""
    return pd.DataFrame(
        [
            {
                "UDI": 0,
                "Product ID": "API-REQUEST",
                config.TYPE_COLUMN: reading.product_type,
                "Air temperature [K]": reading.air_temperature_k,
                "Process temperature [K]": reading.process_temperature_k,
                "Rotational speed [rpm]": reading.rotational_speed_rpm,
                "Torque [Nm]": reading.torque_nm,
                "Tool wear [min]": reading.tool_wear_min,
            }
        ]
    )


def score(reading: Reading) -> Prediction:
    """Score one reading and return the decision."""
    from .features import build_features

    bundle = get_bundle()
    frame = reading_to_frame(reading)
    features = build_features(frame, include_physics=True).loc[:, list(bundle.features)]
    probability = float(bundle.predict_proba(features.to_numpy(dtype=float))[0])
    decision = "flag" if probability >= bundle.threshold else "pass"
    modes = _mode_probabilities(bundle, features)
    brief_text = None
    if reading.include_brief:
        reference = _REFERENCE or ReferenceProfile.from_frame(features)
        drivers = row_drivers(features.iloc[0], reference, [], k=5)
        context = build_context(
            frame,
            build_features(frame, include_physics=True),
            0,
            probability=probability,
            threshold=bundle.threshold,
            mode_probabilities=modes,
            drivers=drivers,
            model_name=bundle.name,
        )
        brief_text, _ = render_brief(context)
    return Prediction(
        probability=round(probability, 4),
        threshold=round(float(bundle.threshold), 4),
        decision=decision,
        mode_probabilities=modes,
        brief=brief_text,
    )


def _mode_probabilities(bundle: ModelBundle, features) -> dict[str, float]:
    """Score the per-mode heads that travel inside the bundle.

    Older bundles do not carry them, so a missing head reports 0.0 rather than
    failing the request; the brief then says no mechanism was identified.
    """
    heads = bundle.extra.get("mode_heads", {}) or {}
    out: dict[str, float] = {}
    matrix = features.to_numpy(dtype=float)
    for mode in config.FAILURE_MODES:
        model = heads.get(mode)
        out[mode] = 0.0 if model is None else float(model.predict_proba(matrix)[0, 1])
    return out


@app.get("/health")
def health() -> dict:
    """Liveness plus which model would answer.

    Loading the bundle here is deliberate: a health check that reports a model
    exists but cannot say its threshold is not much of a check.
    """
    base = {"dataset": "UCI AI4I 2020 (CC BY 4.0)"}
    try:
        bundle = get_bundle()
    except HTTPException as exc:
        return {
            **base,
            "status": "degraded",
            "model_loaded": False,
            "model": None,
            "threshold": None,
            "features": None,
            "mode_heads": None,
            "detail": exc.detail,
        }
    return {
        **base,
        "status": "ok",
        "model_loaded": True,
        "model": bundle.name,
        "threshold": round(float(bundle.threshold), 4),
        "features": len(bundle.features),
        "mode_heads": len(bundle.extra.get("mode_heads", {}) or {}),
    }


@app.post("/predict", response_model=Prediction)
def predict(reading: Reading) -> Prediction:
    """Score a single machine reading."""
    try:
        return score(reading)
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=400, detail=f"could not score reading: {exc}") from exc
