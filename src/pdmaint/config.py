"""Configuration for the predictive-maintenance pipeline.

Everything that a reader might want to argue with (costs, seeds, split sizes,
the dataset pin) lives here rather than being buried in the code that uses it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# --- Dataset ---------------------------------------------------------------
# UCI Machine Learning Repository, dataset 601, "AI4I 2020 Predictive
# Maintenance Dataset", licensed CC BY 4.0. The CSV is downloaded at run time
# and verified against a pinned digest instead of being committed, so the repo
# stays small and the provenance of the numbers is checkable.
DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/601/"
    "ai4i+2020+predictive+maintenance+dataset.zip"
)
DATASET_FILENAME = "ai4i2020.csv"
DATASET_SHA256 = "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"
DATASET_ROWS = 10_000
DATASET_FAILURES = 339
DATASET_CITATION = (
    "Matzka, S. (2020). AI4I 2020 Predictive Maintenance Dataset. "
    "UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C"
)

# --- Columns ---------------------------------------------------------------
TARGET = "Machine failure"
ID_COLUMNS = ("UDI", "Product ID")
TYPE_COLUMN = "Type"
RAW_SENSORS = (
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)
FAILURE_MODES = ("TWF", "HDF", "PWF", "OSF", "RNF")
MODE_LABELS = {
    "TWF": "tool wear failure",
    "HDF": "heat dissipation failure",
    "PWF": "power failure",
    "OSF": "overstrain failure",
    "RNF": "random failure",
}
PRODUCT_TYPES = ("L", "M", "H")

# --- Physics constants used by the feature builder --------------------------
# Nominal operating point of the simulated line. 1500 rpm is the rounded mean
# of the recorded speed, and it is the anchor the deviation features use.
NOMINAL_RPM = 1500.0
MAX_TOOL_WEAR_MIN = 253.0  # observed maximum in the dataset
RATED_POWER_W = 6_000.0  # mid-band of the power-failure window (3.5-9 kW)

# --- Experiment defaults ---------------------------------------------------
RANDOM_SEED = 20240517
N_SPLITS = 5
INNER_SPLITS = 3
HOLDOUT_FRACTION = 0.30
# A missed failure costs ten times a false alarm: an unplanned stop, a ruined
# part and a late order against one unnecessary inspection.
COST_FALSE_NEGATIVE = 10.0
COST_FALSE_POSITIVE = 1.0
COST_RATIOS = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0)

# Threshold search grid. Coarse enough to be quick, fine enough that the
# selected threshold is not an artefact of the grid spacing.
THRESHOLD_GRID = tuple(round(0.001 * i, 3) for i in range(1, 1000))


def project_root() -> Path:
    """Repository root, resolved from this file's location."""
    return Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    return Path(os.environ.get("PDM_DATA_DIR", project_root() / "data"))


def reports_dir() -> Path:
    return Path(os.environ.get("PDM_REPORTS_DIR", project_root() / "reports"))


def artifacts_dir() -> Path:
    return Path(os.environ.get("PDM_ARTIFACTS_DIR", project_root() / "artifacts"))


@dataclass(frozen=True)
class ExperimentConfig:
    """One run of the pipeline, fully specified.

    A frozen dataclass so that the same object can be logged, hashed and
    replayed. ``as_dict`` is what lands in the results JSON.
    """

    cost_false_negative: float = COST_FALSE_NEGATIVE
    cost_false_positive: float = COST_FALSE_POSITIVE
    n_splits: int = N_SPLITS
    inner_splits: int = INNER_SPLITS
    holdout_fraction: float = HOLDOUT_FRACTION
    random_seed: int = RANDOM_SEED
    threshold_grid: tuple[float, ...] = field(default=THRESHOLD_GRID, repr=False)

    @property
    def cost_ratio(self) -> float:
        return self.cost_false_negative / self.cost_false_positive

    def as_dict(self) -> dict:
        return {
            "cost_false_negative": self.cost_false_negative,
            "cost_false_positive": self.cost_false_positive,
            "cost_ratio": self.cost_ratio,
            "n_splits": self.n_splits,
            "inner_splits": self.inner_splits,
            "holdout_fraction": self.holdout_fraction,
            "random_seed": self.random_seed,
            "threshold_grid_size": len(self.threshold_grid),
        }
