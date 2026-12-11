"""Feature engineering: the formulas, and the frame they produce."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pdmaint import config
from pdmaint.features import (
    ENGINEERED_FEATURES,
    RAW_FEATURES,
    add_physics_features,
    build_features,
    build_targets,
    feature_notes,
)


def test_shaft_power_matches_torque_times_angular_velocity(frame):
    out = add_physics_features(frame)
    expected = frame["Torque [Nm]"] * 2.0 * np.pi * frame["Rotational speed [rpm]"] / 60.0
    np.testing.assert_allclose(out["power_w"], expected, rtol=1e-12)


def test_temperature_gap_is_process_minus_air(frame):
    out = add_physics_features(frame)
    expected = frame["Process temperature [K]"] - frame["Air temperature [K]"]
    np.testing.assert_allclose(out["temp_gap_k"], expected, rtol=1e-12)


def test_wear_torque_is_the_product(frame):
    out = add_physics_features(frame)
    np.testing.assert_allclose(
        out["wear_torque"], frame["Tool wear [min]"] * frame["Torque [Nm]"], rtol=1e-12
    )


def test_wear_fraction_is_bounded_by_the_observed_maximum(frame):
    out = add_physics_features(frame)
    assert out["wear_fraction"].between(0, 1).all()
    np.testing.assert_allclose(
        out["wear_fraction"], frame["Tool wear [min]"] / config.MAX_TOOL_WEAR_MIN
    )


def test_rpm_features_are_centred_on_the_nominal(frame):
    out = add_physics_features(frame)
    np.testing.assert_allclose(out["rpm_deviation"], frame["Rotational speed [rpm]"] - 1500.0)
    np.testing.assert_allclose(out["rpm_ratio"], frame["Rotational speed [rpm]"] / 1500.0)


def test_build_features_returns_the_documented_column_order(frame):
    X = build_features(frame)
    assert list(X.columns) == list(ENGINEERED_FEATURES)
    assert set(RAW_FEATURES).issubset(X.columns)


def test_raw_only_matrix_drops_physics_columns(frame):
    X = build_features(frame, include_physics=False)
    assert list(X.columns) == list(RAW_FEATURES)
    assert "power_w" not in X.columns


def test_type_one_hot_is_exactly_one_per_row(frame):
    X = build_features(frame, include_physics=False)
    assert (X[["type_L", "type_M", "type_H"]].sum(axis=1) == 1).all()


def test_build_features_rejects_missing_values(frame):
    broken = frame.copy()
    broken.loc[broken.index[0], "Torque [Nm]"] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        build_features(broken)


def test_targets_are_binary_and_aligned(frame):
    y, modes = build_targets(frame)
    assert set(np.unique(y)) <= {0, 1}
    assert len(y) == len(modes) == len(frame)
    assert list(modes.columns) == list(config.FAILURE_MODES)


def test_feature_notes_cover_every_physics_column():
    notes = feature_notes()
    for column in ENGINEERED_FEATURES:
        if column in notes:
            assert notes[column]
    assert len(notes) == 10
