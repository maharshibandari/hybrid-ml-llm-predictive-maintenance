"""Dataset acquisition and loading.

The AI4I 2020 CSV is not committed. It is fetched from UCI and verified
against a pinned SHA-256, so every number in the README can be traced to a
byte-identical input file. If UCI ever republishes the archive, the checksum
check fails loudly instead of silently changing the results.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from . import config

CHECKSUM_CHUNK = 1 << 20


class DatasetIntegrityError(RuntimeError):
    """Raised when the downloaded file does not match the pinned digest."""


class DatasetSchemaError(RuntimeError):
    """Raised when a loaded frame is missing required columns."""


def sha256_of(path: Path) -> str:
    """Streaming SHA-256 of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(CHECKSUM_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checksum(path: Path, expected: str = config.DATASET_SHA256) -> str:
    """Return the digest, or raise ``DatasetIntegrityError`` on a mismatch."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"dataset not found: {path}")
    actual = sha256_of(path)
    if actual != expected:
        raise DatasetIntegrityError(
            f"checksum mismatch for {path.name}: expected {expected}, got {actual}"
        )
    return actual


def download_dataset(
    dest_dir: Path | None = None,
    *,
    force: bool = False,
    timeout: int = 120,
    url: str = config.DATASET_URL,
) -> Path:
    """Download and verify the CSV, returning its path.

    An existing file that already matches the pinned digest is reused, so a
    second run does no network work.
    """
    dest_dir = Path(dest_dir or config.data_dir())
    dest_dir.mkdir(parents=True, exist_ok=True)
    csv_path = dest_dir / config.DATASET_FILENAME

    if csv_path.exists() and not force:
        try:
            verify_checksum(csv_path)
            return csv_path
        except DatasetIntegrityError:
            pass  # fall through and re-download

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        archive = tmp / "ai4i.zip"
        with urllib.request.urlopen(url, timeout=timeout) as response:
            with open(archive, "wb") as out:
                shutil.copyfileobj(response, out)
        with zipfile.ZipFile(archive) as zf:
            members = [n for n in zf.namelist() if n.endswith(".csv")]
            if not members:
                raise DatasetIntegrityError("archive contains no CSV")
            zf.extract(members[0], tmp)
            extracted = tmp / members[0]
        verify_checksum(extracted)
        shutil.move(str(extracted), csv_path)
    return csv_path


def validate_schema(df: pd.DataFrame) -> None:
    """Check the frame has the columns the pipeline expects."""
    required = set(config.RAW_SENSORS) | set(config.FAILURE_MODES) | {
        config.TARGET,
        config.TYPE_COLUMN,
        "UDI",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise DatasetSchemaError(f"missing columns: {', '.join(missing)}")


def load_raw(path: Path | None = None) -> pd.DataFrame:
    """Load the CSV with normalised column names.

    The published file carries a UTF-8 BOM, which would otherwise turn the
    first column name into ``"\\ufeffUDI"``.
    """
    path = Path(path or (config.data_dir() / config.DATASET_FILENAME))
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing; run `pdmaint download` or `pdmaint all` first"
        )
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    validate_schema(df)
    for column in config.RAW_SENSORS:
        df[column] = pd.to_numeric(df[column], errors="raise")
    for column in (config.TARGET, *config.FAILURE_MODES):
        df[column] = df[column].astype(int)
    df[config.TYPE_COLUMN] = df[config.TYPE_COLUMN].astype(str).str.strip().str.upper()
    return df.reset_index(drop=True)


def load_verified(path: Path | None = None) -> pd.DataFrame:
    """Load the CSV and confirm its digest before use."""
    path = Path(path or (config.data_dir() / config.DATASET_FILENAME))
    verify_checksum(path)
    return load_raw(path)


def describe_dataset(df: pd.DataFrame) -> dict:
    """Small factual summary used in the report and in tests."""
    modes = {m: int(df[m].sum()) for m in config.FAILURE_MODES}
    multi = int((df[list(config.FAILURE_MODES)].sum(axis=1) > 1).sum())
    return {
        "rows": int(len(df)),
        "failures": int(df[config.TARGET].sum()),
        "failure_rate": float(df[config.TARGET].mean()),
        "modes": modes,
        "multi_mode_rows": multi,
        "types": {k: int(v) for k, v in df[config.TYPE_COLUMN].value_counts().items()},
        "sha256": config.DATASET_SHA256,
        "citation": config.DATASET_CITATION,
    }
