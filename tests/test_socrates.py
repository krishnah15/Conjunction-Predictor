"""Offline tests for the SOCRATES report parser and comparison logic."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from conjunction import socrates
from conjunction.catalog import build_satrecs, load_catalog
from conjunction.pipeline import run_screening
from conjunction.screening import ScreenParams
from conjunction.socrates import compare, fetch_socrates, parse_events, parse_meta
from conjunction.timegrid import TimeGrid

FIXTURES = Path(__file__).parent / "fixtures"
SAMPLE_HTML = (FIXTURES / "socrates_sample.html").read_text(encoding="utf-8")
START = datetime(2026, 12, 11, tzinfo=timezone.utc)


# ---------------------------------------------------------------------- parse


def test_parse_meta() -> None:
    meta = parse_meta(SAMPLE_HTML)
    assert meta.data_current_utc == datetime(2026, 12, 10, 0, 13, 59, tzinfo=timezone.utc)
    assert meta.start_utc == datetime(2026, 12, 10, tzinfo=timezone.utc)
    assert meta.stop_utc == datetime(2026, 12, 17, tzinfo=timezone.utc)
    assert meta.threshold_km == 5.0


def test_parse_events_two_rows_per_event() -> None:
    df = parse_events(SAMPLE_HTML)
    assert len(df) == 3
    first = df.iloc[0]
    assert (first.norad_1, first.norad_2) == (53239, 101512)
    assert first.name_1 == "CSS (WENTIAN) [+]"
    assert first.tca_utc == datetime(2026, 12, 15, 23, 49, 33, 975000, tzinfo=timezone.utc)
    assert first.min_range_km == 0.0 and first.rel_speed_kms == 0.0
    assert first.max_prob == 1.0 and first.dse_1 == pytest.approx(6.655)


def test_parse_events_ignores_rows_outside_the_table_and_rejects_bad_layout() -> None:
    # The run-information box also uses <tr align=center>; it must not be parsed as data.
    assert "Data current as of" in SAMPLE_HTML
    assert len(parse_events(SAMPLE_HTML)) == 3  # info-box row not counted
    truncated = SAMPLE_HTML[: SAMPLE_HTML.rfind("<tr")] + "</table>"  # drop the last data row
    with pytest.raises(ValueError, match="odd number"):
        parse_events(truncated)
    with pytest.raises(ValueError):
        parse_events("<html>no table</html>")


# ---------------------------------------------------------------------- fetch


class _Resp:
    def __init__(self, text: str) -> None:
        self.text = text
        self.content = text.encode()

    def raise_for_status(self) -> None:
        pass


def test_fetch_caches_and_validates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(socrates, "_use_os_trust_store", lambda: None)

    def fake_get(url: str, **kwargs):
        calls.append(url)
        return _Resp(SAMPLE_HTML)

    monkeypatch.setattr(socrates.requests, "get", fake_get)
    path = fetch_socrates(order="RELSPEED", max_rows=10, cache_dir=tmp_path)
    assert path.read_text(encoding="utf-8") == SAMPLE_HTML
    assert len(calls) == 1 and "ORDER=RELSPEED" in calls[0] and "MAX=10" in calls[0]
    fetch_socrates(order="RELSPEED", max_rows=10, cache_dir=tmp_path)
    assert len(calls) == 1  # fresh cache: no second request

    monkeypatch.setattr(socrates.requests, "get", lambda url, **kw: _Resp("Error: bad query"))
    with pytest.raises(RuntimeError, match="Unexpected SOCRATES response"):
        fetch_socrates(order="TCA", max_rows=10, cache_dir=tmp_path)
    assert not (tmp_path / "socrates-tca-10.html").exists()


# -------------------------------------------------------------------- compare


@pytest.fixture(scope="module")
def fixture_case():
    df, sats = build_satrecs(load_catalog([FIXTURES / "sample_gp.csv"]))
    grid = TimeGrid.from_horizon(START, 2 * 3600.0, 10.0)
    events, _ = run_screening(sats, df, grid, ScreenParams(50.0, 10.0))
    return df, sats, events


def _row(n1, n2, tca, rng, speed=10.0):
    return {
        "norad_1": n1, "name_1": "A", "dse_1": 1.0, "norad_2": n2, "name_2": "B", "dse_2": 1.0,
        "tca_utc": tca, "min_range_km": rng, "rel_speed_kms": speed, "max_prob": 0.0,
        "dilution_km": 0.0,
    }


def test_compare_classifies_each_case(fixture_case) -> None:
    df, sats, events = fixture_case
    threshold_km = 20.0
    close = next(e for e in events if e.miss_km <= threshold_km)  # 10.9 km in this fixture
    beyond = next(e for e in events if threshold_km < e.miss_km <= 50.0)  # 35.8 km
    rows = [
        # Reported by "SOCRATES" with object order swapped and a 2 s TCA offset.
        _row(close.norad_b, close.norad_a, close.tca_utc + timedelta(seconds=2), close.miss_km - 0.1),
        _row(beyond.norad_a, beyond.norad_b, beyond.tca_utc, 4.0),
        _row(25544, 99999999, START + timedelta(minutes=30), 1.0),  # not in our catalog
        _row(25544, 49044, START + timedelta(minutes=30), 0.0, speed=0.0),  # docked
        _row(close.norad_a, close.norad_b, close.tca_utc + timedelta(hours=1, minutes=1), 1.0),
        _row(close.norad_a, close.norad_b, START - timedelta(minutes=5), 1.0),  # outside window
    ]
    soc = pd.DataFrame(rows)
    out = compare(soc, df, sats, START, hours=2.0, threshold_km=threshold_km)

    assert len(out) == 5  # the event before the window is excluded
    status = out["status"].tolist()
    assert status[0] == "found"
    assert out["dtca_s"].iloc[0] == pytest.approx(-2.0, abs=1e-3)
    assert out["dmiss_km"].iloc[0] == pytest.approx(0.1, abs=1e-6)
    assert status[1] == "found_beyond_threshold"
    assert out["our_miss_km"].iloc[1] == pytest.approx(beyond.miss_km)
    assert status[2] == "not_in_catalog"
    assert status[3] == "co_orbit"
    assert status[4] == "not_found"


def test_compare_flags_stale_elements(fixture_case) -> None:
    df, sats, events = fixture_case
    ev = events[0]
    late = START + timedelta(days=60)
    soc = pd.DataFrame([_row(ev.norad_a, ev.norad_b, late + timedelta(minutes=10), 1.0)])
    out = compare(soc, df, sats, late, hours=1.0)
    assert out["status"].tolist() == ["stale_elements"]
