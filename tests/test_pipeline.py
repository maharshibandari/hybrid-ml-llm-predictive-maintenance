"""Pipeline plumbing that does not need the real dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pdmaint.features import ENGINEERED_FEATURES, RAW_FEATURES
from pdmaint.model import ModelBundle
from pdmaint.pipeline import build_design, fit_bundle, load_bundle, save_bundle
from tests.conftest import fast_factory


def test_build_design_exposes_both_feature_sets(design):
    assert list(design.X_engineered.columns) == list(ENGINEERED_FEATURES)
    assert list(design.X_raw.columns) == list(RAW_FEATURES)
    assert len(design.y) == len(design.df)


def test_fit_bundle_records_its_features_and_threshold(design):
    bundle = fit_bundle(
        design.X_engineered,
        design.y,
        fast_factory,
        design.feature_sets["engineered"],
        0.42,
        name="unit_test",
    )
    assert isinstance(bundle, ModelBundle)
    assert bundle.threshold == 0.42
    assert bundle.features == design.feature_sets["engineered"]


def test_bundle_round_trips_through_disk(design, tmp_path):
    bundle = fit_bundle(
        design.X_raw,
        design.y,
        fast_factory,
        design.feature_sets["raw"],
        0.3,
        name="round_trip",
    )
    path = save_bundle(bundle, tmp_path / "nested" / "bundle.pkl")
    loaded = load_bundle(path)
    X = design.X_raw.to_numpy(dtype=float)[:10]
    np.testing.assert_allclose(loaded.predict_proba(X), bundle.predict_proba(X))


def test_load_bundle_rejects_a_foreign_pickle(tmp_path):
    import pickle

    path = tmp_path / "wrong.pkl"
    path.write_bytes(pickle.dumps({"not": "a bundle"}))
    try:
        load_bundle(path)
    except TypeError as exc:
        assert "ModelBundle" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("load_bundle should reject a plain dict")
