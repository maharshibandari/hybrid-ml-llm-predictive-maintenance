"""The command line surface."""

from __future__ import annotations

import json

import pytest

from pdmaint import service
from pdmaint.cli import build_parser, main
from pdmaint.pipeline import save_bundle


def test_parser_exposes_every_subcommand():
    parser = build_parser()
    actions = [a for a in parser._actions if a.dest == "command"]
    choices = set(actions[0].choices)
    assert choices == {"download", "all", "brief", "predict", "serve"}


def test_all_subcommand_defaults_come_from_config():
    from pdmaint import config

    args = build_parser().parse_args(["all"])
    assert args.folds == config.N_SPLITS
    assert args.cost_ratio == pytest.approx(config.COST_FALSE_NEGATIVE)
    assert args.briefs == 5


def test_predict_requires_the_sensor_flags():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["predict"])


def test_predict_runs_end_to_end_with_a_saved_bundle(bundle, tmp_path, monkeypatch, capsys):
    path = save_bundle(bundle, tmp_path / "final_model.pkl")
    monkeypatch.setenv("PDM_MODEL_PATH", str(path))
    monkeypatch.setattr(service, "_BUNDLE", None)
    exit_code = main(
        [
            "predict",
            "--air",
            "298.1",
            "--process",
            "308.6",
            "--rpm",
            "1400",
            "--torque",
            "60",
            "--wear",
            "210",
            "--type",
            "L",
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["decision"] in {"flag", "pass"}
