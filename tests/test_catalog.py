"""Offline tests for catalog ingestion. No test here touches the network."""

from __future__ import annotations

import csv
import logging
import os
import time
from pathlib import Path

import pandas as pd
import pytest

from conjunction import catalog
from conjunction.catalog import (
    OMM_FIELDS_COL,
    CelesTrakError,
    build_satrecs,
    cache_path,
    fetch_group,
    load_catalog,
)

FIXTURE = Path(__file__).parent / "fixtures" / "sample_gp.csv"
FIXTURE_ROWS = 40
ISS_NORAD = 25544
GOOD_BODY = FIXTURE.read_bytes()
ERROR_BODY = b"Invalid query: GROUP=not-a-group"


# --------------------------------------------------------------------------- load


def test_fixture_loads_with_unique_ids() -> None:
    df = load_catalog([FIXTURE])
    assert len(df) == FIXTURE_ROWS
    assert df["NORAD_CAT_ID"].is_unique
    assert ISS_NORAD in set(df["NORAD_CAT_ID"])


def test_epoch_is_tz_aware_utc() -> None:
    df = load_catalog([FIXTURE])
    assert isinstance(df["EPOCH"].dtype, pd.DatetimeTZDtype)
    assert str(df["EPOCH"].dt.tz) == "UTC"


def test_rows_sorted_by_norad_and_index_reset() -> None:
    df = load_catalog([FIXTURE])
    assert df["NORAD_CAT_ID"].is_monotonic_increasing
    assert list(df.index) == list(range(len(df)))


def test_loading_same_file_twice_has_no_duplicates() -> None:
    df = load_catalog([FIXTURE, FIXTURE])
    assert len(df) == FIXTURE_ROWS
    assert df["NORAD_CAT_ID"].is_unique


def _write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize("older_first", [True, False])
def test_dedupe_keeps_newest_epoch(tmp_path: Path, older_first: bool) -> None:
    with open(FIXTURE, newline="", encoding="utf-8") as fh:
        iss = next(r for r in csv.DictReader(fh) if int(r["NORAD_CAT_ID"]) == ISS_NORAD)
    older = dict(iss, EPOCH="2000-01-01T00:00:00.000000", MEAN_ANOMALY="1.0000")
    older_csv = tmp_path / "older.csv"
    _write_rows(older_csv, [older])

    paths = [older_csv, FIXTURE] if older_first else [FIXTURE, older_csv]
    df = load_catalog(paths)
    row = df[df["NORAD_CAT_ID"] == ISS_NORAD]
    assert len(row) == 1
    assert row[OMM_FIELDS_COL].iloc[0]["EPOCH"] == iss["EPOCH"]
    assert row[OMM_FIELDS_COL].iloc[0]["MEAN_ANOMALY"] == iss["MEAN_ANOMALY"]


def test_omm_fields_are_raw_strings() -> None:
    df = load_catalog([FIXTURE])
    for fields in df[OMM_FIELDS_COL]:
        assert all(isinstance(v, str) for v in fields.values())


# ---------------------------------------------------------------------- satrecs


def test_build_satrecs_aligned_and_error_free() -> None:
    df, sats = build_satrecs(load_catalog([FIXTURE]))
    assert len(sats) == len(df) == FIXTURE_ROWS
    assert all(s.error == 0 for s in sats)
    assert [s.satnum for s in sats] == list(df["NORAD_CAT_ID"])


def test_build_satrecs_drops_bad_rows_and_stays_aligned(
    caplog: pytest.LogCaptureFixture,
) -> None:
    df = load_catalog([FIXTURE])
    bad_norad = int(df["NORAD_CAT_ID"].iloc[5])
    fields = list(df[OMM_FIELDS_COL])
    fields[5] = dict(fields[5], MEAN_MOTION="not-a-number")
    df[OMM_FIELDS_COL] = fields

    with caplog.at_level(logging.WARNING, logger="conjunction.catalog"):
        out, sats = build_satrecs(df)

    assert len(out) == len(sats) == FIXTURE_ROWS - 1
    assert bad_norad not in set(out["NORAD_CAT_ID"])
    assert [s.satnum for s in sats] == list(out["NORAD_CAT_ID"])
    assert list(out.index) == list(range(len(out)))
    assert "Dropped 1 of 40" in caplog.text


# ------------------------------------------------------------------------ fetch


class _FakeResponse:
    def __init__(self, content: bytes, status_code: int = 200) -> None:
        self.content = content
        self.text = content.decode("utf-8")
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _FakeGet:
    """Stand-in for ``requests.get`` that records calls and returns a fixed body."""

    def __init__(self, content: bytes) -> None:
        self.content = content
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, url: str, **kwargs: object) -> _FakeResponse:
        self.calls.append((url, kwargs))
        return _FakeResponse(self.content)


@pytest.fixture
def fake_get(monkeypatch: pytest.MonkeyPatch):
    """Patch network access in the catalog module; returns a factory for fakes."""
    monkeypatch.setattr(catalog, "_use_os_trust_store", lambda: None)

    def install(content: bytes) -> _FakeGet:
        fake = _FakeGet(content)
        monkeypatch.setattr(catalog.requests, "get", fake)
        return fake

    return install


def _make_stale(path: Path, hours: float = 5.0) -> None:
    old = time.time() - hours * 3600.0
    os.utime(path, (old, old))


def test_fetch_good_body_is_cached(tmp_path: Path, fake_get) -> None:
    fake = fake_get(GOOD_BODY)
    path = fetch_group("active", tmp_path)

    assert path == cache_path("active", tmp_path)
    assert path.read_bytes() == GOOD_BODY
    assert len(fake.calls) == 1
    url, kwargs = fake.calls[0]
    assert "GROUP=active" in url and "FORMAT=csv" in url
    assert kwargs["timeout"] == 30
    assert kwargs["headers"]["User-Agent"] == catalog.USER_AGENT
    assert list(tmp_path.iterdir()) == [path]  # no temp files left behind


def test_fetch_error_body_raises_and_keeps_cache(tmp_path: Path, fake_get) -> None:
    path = cache_path("active", tmp_path)
    path.write_bytes(GOOD_BODY)
    _make_stale(path)
    fake = fake_get(ERROR_BODY)

    with pytest.raises(CelesTrakError, match="Invalid query"):
        fetch_group("active", tmp_path)

    assert len(fake.calls) == 1
    assert path.read_bytes() == GOOD_BODY
    assert list(tmp_path.iterdir()) == [path]


def test_fetch_error_body_without_cache_writes_nothing(tmp_path: Path, fake_get) -> None:
    fake_get(ERROR_BODY)
    with pytest.raises(CelesTrakError):
        fetch_group("active", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_fresh_cache_makes_zero_calls(tmp_path: Path, fake_get) -> None:
    path = cache_path("active", tmp_path)
    path.write_bytes(GOOD_BODY)
    fake = fake_get(ERROR_BODY)

    assert fetch_group("active", tmp_path, max_age_hours=2.0) == path
    assert fake.calls == []


def test_stale_cache_is_refreshed(tmp_path: Path, fake_get) -> None:
    path = cache_path("active", tmp_path)
    path.write_bytes(b"OBJECT_NAME,OBJECT_ID,EPOCH\n")
    _make_stale(path)
    fake = fake_get(GOOD_BODY)

    fetch_group("active", tmp_path, max_age_hours=2.0)
    assert len(fake.calls) == 1
    assert path.read_bytes() == GOOD_BODY
