"""Dataset loading, schema and checksum behaviour."""

from __future__ import annotations

import hashlib

import pandas as pd
import pytest

from pdmaint import config
from pdmaint.data import (
    DatasetIntegrityError,
    DatasetSchemaError,
    describe_dataset,
    load_raw,
    sha256_of,
    validate_schema,
    verify_checksum,
)


def test_sha256_matches_hashlib(tmp_path):
    path = tmp_path / "blob.bin"
    path.write_bytes(b"ai4i")
    assert sha256_of(path) == hashlib.sha256(b"ai4i").hexdigest()


def test_verify_checksum_accepts_matching_digest(toy_csv):
    assert verify_checksum(toy_csv, expected=sha256_of(toy_csv)) == sha256_of(toy_csv)


def test_verify_checksum_rejects_mismatch(toy_csv):
    with pytest.raises(DatasetIntegrityError):
        verify_checksum(toy_csv, expected="0" * 64)


def test_verify_checksum_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        verify_checksum(tmp_path / "absent.csv")


def test_load_raw_handles_bom_and_strips_names(toy_csv):
    df = load_raw(toy_csv)
    assert list(df.columns)[0] == "UDI"
    assert df["UDI"].is_monotonic_increasing
    assert df[config.TARGET].dtype.kind in "iu"


def test_validate_schema_names_the_missing_column(frame):
    broken = frame.drop(columns=["Torque [Nm]"])
    with pytest.raises(DatasetSchemaError, match="Torque"):
        validate_schema(broken)


def test_describe_dataset_counts_modes_and_multi_mode_rows(frame):
    info = describe_dataset(frame)
    assert info["rows"] == len(frame)
    assert info["failures"] == int(frame[config.TARGET].sum())
    assert info["multi_mode_rows"] == int(
        (frame[list(config.FAILURE_MODES)].sum(axis=1) > 1).sum()
    )
    assert set(info["modes"]) == set(config.FAILURE_MODES)


def test_load_raw_raises_helpfully_when_file_absent(tmp_path):
    with pytest.raises(FileNotFoundError, match="pdmaint download"):
        load_raw(tmp_path / "nothing.csv")


def test_synthetic_frame_matches_expected_dtypes(frame):
    assert isinstance(frame, pd.DataFrame)
    for column in config.RAW_SENSORS:
        assert frame[column].dtype.kind == "f"
