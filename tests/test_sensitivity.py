"""The cost-ratio sweep and its table rendering."""

from __future__ import annotations

from pdmaint.sensitivity import cost_ratio_sweep, fixed_threshold_plateau, markdown_table


def test_cost_ratio_sweep_raises_recall_as_misses_get_more_expensive(design):
    from pdmaint.evaluation import cross_validate
    from tests.conftest import fast_factory

    cv = cross_validate(
        design.X_engineered.to_numpy(dtype=float),
        design.y.to_numpy(),
        design.modes,
        fast_factory,
        name="test",
        n_splits=3,
        inner_splits=2,
    )
    rows = cost_ratio_sweep(cv, ratios=(1.0, 10.0, 50.0))
    assert [r["cost_ratio"] for r in rows] == [1.0, 10.0, 50.0]
    recalls = [r["recall_mean"] for r in rows]
    assert recalls[0] <= recalls[1] <= recalls[2]
    thresholds = [r["threshold_mean"] for r in rows]
    assert thresholds[0] >= thresholds[1] >= thresholds[2]


def test_fixed_threshold_plateau_costs_more_as_the_threshold_rises(design):
    import numpy as np

    probs = np.linspace(0.01, 0.99, len(design.y))
    rows = fixed_threshold_plateau(design.y.to_numpy(), probs, thresholds=(0.1, 0.5, 0.9))
    costs = [r["cost_per_1000"] for r in rows]
    assert costs == sorted(costs)
    assert rows[0]["alarms_per_1000"] >= rows[-1]["alarms_per_1000"]


def test_markdown_table_renders_header_and_rows():
    table = markdown_table(
        [{"a": 1, "b": 0.5}], [("a", "first"), ("b", "second")], float_fmt="{:.1f}"
    )
    lines = table.splitlines()
    assert lines[0] == "| first | second |"
    assert lines[1] == "| --- | --- |"
    assert lines[2] == "| 1 | 0.5 |"
