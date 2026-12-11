"""Shared fixtures.

The tests never touch the network and never need the real 10,000-row CSV. They
run on a synthetic frame generated with the same rules the AI4I dataset uses,
which keeps the suite fast and makes the expected values checkable by hand.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pdmaint import config  # noqa: E402
from pdmaint.features import build_features, build_targets  # noqa: E402
from pdmaint.model import ModelBundle  # noqa: E402


def make_frame(n: int = 600, seed: int = 7) -> pd.DataFrame:
    """A synthetic frame with the AI4I schema and the same failure rules."""
    rng = np.random.default_rng(seed)
    product = rng.choice(["L", "M", "H"], size=n, p=[0.6, 0.3, 0.1])
    air = rng.normal(300.0, 2.0, n)
    process = air + rng.normal(10.0, 1.1, n)
    rpm = rng.normal(1539.0, 179.0, n)
    torque = rng.normal(40.0, 10.0, n)
    wear = rng.integers(0, 254, n).astype(float)

    power = torque * 2.0 * np.pi * rpm / 60.0
    gap = process - air
    wear_torque = wear * torque
    limit = np.where(product == "L", 11_000.0, np.where(product == "M", 12_000.0, 13_000.0))

    hdf = (gap < 8.6) & (rpm < 1380)
    pwf = (power < 3500) | (power > 9000)
    osf = wear_torque > limit
    twf = (wear > 200) & (rng.random(n) < 0.15)
    rnf = rng.random(n) < 0.002
    failure = (hdf | pwf | osf | twf | rnf).astype(int)

    return pd.DataFrame(
        {
            "UDI": np.arange(1, n + 1),
            "Product ID": [f"M{1000 + i}" for i in range(n)],
            "Type": product,
            "Air temperature [K]": air,
            "Process temperature [K]": process,
            "Rotational speed [rpm]": rpm,
            "Torque [Nm]": torque,
            "Tool wear [min]": wear,
            "Machine failure": failure,
            "TWF": twf.astype(int),
            "HDF": hdf.astype(int),
            "PWF": pwf.astype(int),
            "OSF": osf.astype(int),
            "RNF": rnf.astype(int),
        }
    )


def fast_factory():
    """A cheap booster: the tests check plumbing, not accuracy."""
    return HistGradientBoostingClassifier(
        max_iter=25, learning_rate=0.15, max_leaf_nodes=7, random_state=0
    )


@pytest.fixture(scope="session")
def frame() -> pd.DataFrame:
    return make_frame()


@pytest.fixture(scope="session")
def design(frame):
    from pdmaint.pipeline import build_design

    return build_design(frame)


@pytest.fixture(scope="session")
def bundle(design) -> ModelBundle:
    X = design.X_engineered.to_numpy(dtype=float)
    model = fast_factory()
    model.fit(X, design.y.to_numpy())
    return ModelBundle(
        name="test_gbm",
        features=tuple(design.X_engineered.columns),
        estimator=model,
        threshold=0.5,
    )


@pytest.fixture
def toy_csv(tmp_path, frame) -> Path:
    path = tmp_path / config.DATASET_FILENAME
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path
