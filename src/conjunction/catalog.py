"""Catalog ingestion: download, cache, parse, deduplicate, and build Satrec objects.

Data source is CelesTrak GP data in CSV (OMM field) form, which, unlike classic
TLEs, can represent catalog numbers above 99999.
"""

from __future__ import annotations

import argparse
import logging
import os
import tempfile
import time
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
import truststore
from sgp4 import omm
from sgp4.api import Satrec

logger = logging.getLogger(__name__)

CELESTRAK_URL = "https://celestrak.org/NORAD/elements/gp.php?GROUP={group}&FORMAT=csv"
USER_AGENT = "conjunction-predictor/0.1 (portfolio project)"
CSV_HEADER_PREFIX = "OBJECT_NAME,OBJECT_ID,EPOCH"
DEFAULT_CACHE_DIR = Path("data/cache")
REQUEST_TIMEOUT_S = 30.0

#: Column holding each row's raw OMM field dict (all strings, as produced by
#: ``omm.parse_csv``). Satrecs are initialized from these, never from the typed columns.
OMM_FIELDS_COL = "omm_fields"

_FLOAT_COLUMNS = (
    "MEAN_MOTION",
    "ECCENTRICITY",
    "INCLINATION",
    "RA_OF_ASC_NODE",
    "ARG_OF_PERICENTER",
    "MEAN_ANOMALY",
    "BSTAR",
    "MEAN_MOTION_DOT",
    "MEAN_MOTION_DDOT",
)


class CelesTrakError(RuntimeError):
    """CelesTrak returned a response that is not GP CSV data."""


def _use_os_trust_store() -> None:
    """Make HTTPS certificate verification use the operating system's trust store.

    ``requests`` otherwise uses its bundled ``certifi`` roots, which fail behind
    TLS-inspecting software (antivirus, corporate proxies) whose root certificate
    is installed only in the OS store. Verification stays fully enabled.
    Idempotent; called only right before a real download.
    """
    truststore.inject_into_ssl()


def cache_path(group: str, cache_dir: Path) -> Path:
    """Return the cache file path for a CelesTrak group."""
    return Path(cache_dir) / f"{group}.csv"


def _is_fresh(path: Path, max_age_hours: float) -> bool:
    """True if ``path`` exists and was modified less than ``max_age_hours`` ago."""
    if not path.is_file():
        return False
    age_s = time.time() - path.stat().st_mtime
    return age_s < max_age_hours * 3600.0


def _validate_body(text: str, group: str) -> None:
    """Raise CelesTrakError unless ``text`` starts with the expected CSV header.

    CelesTrak answers bad queries with plain-text messages and HTTP 200.
    """
    first_line = text.lstrip("﻿").split("\n", 1)[0].strip()
    if not first_line.startswith(CSV_HEADER_PREFIX):
        raise CelesTrakError(
            f"CelesTrak response for group {group!r} is not GP CSV data. "
            f"First 200 characters: {text[:200]!r}"
        )


def _write_atomic(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` via a temp file in the same directory, then rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def fetch_group(
    group: str, cache_dir: Path = DEFAULT_CACHE_DIR, max_age_hours: float = 2.0
) -> Path:
    """Return a local CSV path for a CelesTrak group, downloading only if needed.

    A cached file younger than ``max_age_hours`` is returned without any network
    call (CelesTrak updates every few hours and blocks clients that download too
    often). A response that is not GP CSV data raises ``CelesTrakError`` and leaves
    any existing cache untouched.
    """
    path = cache_path(group, cache_dir)
    if _is_fresh(path, max_age_hours):
        logger.info("Using cached %s", path)
        return path

    url = CELESTRAK_URL.format(group=group)
    logger.info("Downloading %s", url)
    _use_os_trust_store()
    response = requests.get(url, timeout=REQUEST_TIMEOUT_S, headers={"User-Agent": USER_AGENT})
    response.raise_for_status()
    _validate_body(response.text, group)
    _write_atomic(path, response.content)
    return path


def _read_omm_records(path: Path) -> list[dict[str, str]]:
    """Read one GP CSV file into a list of raw OMM field dicts (string values)."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return [dict(row) for row in omm.parse_csv(fh)]


def load_catalog(paths: Iterable[Path]) -> pd.DataFrame:
    """Load GP CSV files into one deduplicated catalog DataFrame.

    Duplicates on ``NORAD_CAT_ID`` (the same object appears in several groups)
    keep the row with the newest ``EPOCH``. Rows are then sorted by
    ``NORAD_CAT_ID`` so the global object index is deterministic regardless of
    file order. ``EPOCH`` is a tz-aware UTC datetime column; the raw string
    fields of each row are kept in the ``omm_fields`` column.
    """
    records: list[dict[str, str]] = []
    for path in paths:
        records.extend(_read_omm_records(Path(path)))
    if not records:
        raise ValueError("No catalog rows found in the given files")

    df = pd.DataFrame.from_records(records)
    df[OMM_FIELDS_COL] = records
    df["NORAD_CAT_ID"] = df["NORAD_CAT_ID"].astype("int64")
    df["EPOCH"] = pd.to_datetime(df["EPOCH"], format="ISO8601", utc=True)
    for col in _FLOAT_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype("float64")

    df = df.sort_values("EPOCH", ascending=False, kind="mergesort")
    df = df.drop_duplicates(subset="NORAD_CAT_ID", keep="first")
    df = df.sort_values("NORAD_CAT_ID", kind="mergesort").reset_index(drop=True)
    return df


def satrec_from_omm(fields: dict[str, str]) -> Satrec | None:
    """One Satrec from a raw OMM record, or None if initialization fails or sets an error."""
    sat = Satrec()
    try:
        omm.initialize(sat, fields)
    except (ValueError, KeyError, TypeError) as exc:
        logger.debug("Init failed for %s: %s", fields.get("NORAD_CAT_ID"), exc)
        return None
    return sat if sat.error == 0 else None


def build_satrecs(df: pd.DataFrame) -> tuple[pd.DataFrame, list[Satrec]]:
    """Build one Satrec per catalog row from its raw OMM fields.

    Rows that raise during initialization or end with ``satrec.error != 0`` are
    dropped with a logged count. Returns the filtered DataFrame (index reset)
    and the Satrec list; both are index-aligned.
    """
    satrecs: list[Satrec] = []
    keep: list[bool] = []
    for fields in df[OMM_FIELDS_COL]:
        sat = satrec_from_omm(fields)
        keep.append(sat is not None)
        if sat is not None:
            satrecs.append(sat)

    n_dropped = len(keep) - len(satrecs)
    if n_dropped:
        logger.warning("Dropped %d of %d objects that failed to initialize", n_dropped, len(keep))
    out = df.loc[keep].reset_index(drop=True)
    return out, satrecs


def epoch_age_days(df: pd.DataFrame, at: datetime) -> pd.Series:
    """Age of each row's element epoch relative to ``at`` (tz-aware UTC), in days."""
    if at.tzinfo is None:
        raise ValueError("'at' must be timezone-aware")
    return (pd.Timestamp(at) - df["EPOCH"]).dt.total_seconds() / 86400.0


def main(argv: list[str] | None = None) -> None:
    """CLI: fetch groups, then print object count and epoch-age statistics."""
    parser = argparse.ArgumentParser(description="Fetch and summarize CelesTrak GP groups.")
    parser.add_argument("--group", action="append", required=True, help="CelesTrak group name")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--max-age-hours", type=float, default=2.0)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    paths = [fetch_group(g, args.cache_dir, args.max_age_hours) for g in args.group]
    df, satrecs = build_satrecs(load_catalog(paths))
    ages = epoch_age_days(df, datetime.now(timezone.utc))
    print(f"Objects: {len(satrecs)}")
    print(
        f"Epoch age (days): min {ages.min():.3f}, "
        f"median {ages.median():.3f}, max {ages.max():.3f}"
    )


if __name__ == "__main__":
    main()
