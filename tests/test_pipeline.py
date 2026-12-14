"""End-to-end pipeline and CLI tests on the committed fixture (offline)."""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from conjunction import cli
from conjunction.catalog import build_satrecs, load_catalog
from conjunction.pipeline import CSV_COLUMNS, run_screening, write_events_csv
from conjunction.probability import PcParams, RtnSigma, pc_isotropic
from conjunction.screening import ScreenParams
from conjunction.timegrid import TimeGrid

FIXTURE = Path(__file__).parent / "fixtures" / "sample_gp.csv"
START = datetime(2026, 12, 11, tzinfo=timezone.utc)
THRESHOLD_KM = 200.0
ISS_STACK = {25544, 49044, 100057, 100882}


@pytest.fixture(scope="module")
def catalog():
    return build_satrecs(load_catalog([FIXTURE]))


@pytest.fixture(scope="module")
def grid() -> TimeGrid:
    return TimeGrid.from_horizon(START, horizon_s=2 * 3600.0, step_s=10.0)


@pytest.fixture(scope="module")
def params() -> ScreenParams:
    return ScreenParams(threshold_km=THRESHOLD_KM, step_s=10.0)


@pytest.fixture(scope="module")
def run_default(catalog, grid, params):
    df, sats = catalog
    return run_screening(sats, df, grid, params)


def _key(ev):
    return (ev.norad_a, ev.norad_b, round(ev.tca_offset_s, 6), round(ev.miss_km, 9))


def test_end_to_end_sorted_events(run_default, grid) -> None:
    events, stats = run_default
    assert len(events) > 0
    misses = [e.miss_km for e in events]
    assert misses == sorted(misses)
    for e in events:
        assert e.norad_a < e.norad_b
        assert e.miss_km <= THRESHOLD_KM
        assert e.rel_speed_kms >= 0.05
        assert 0.0 <= e.tca_offset_s <= grid.last_offset_s
        assert e.tca_utc.tzinfo is not None and e.tca_utc.utcoffset().total_seconds() == 0
        assert e.pc is None
    assert stats.n_objects == 40 and stats.n_steps == grid.n_steps
    assert stats.n_events == len(events)
    assert stats.n_candidates >= stats.n_events
    assert stats.t_total_s > 0


def test_co_orbiting_iss_stack_is_counted_not_reported(run_default) -> None:
    events, stats = run_default
    assert not any({e.norad_a, e.norad_b} <= ISS_STACK for e in events)
    assert stats.n_slow_pairs_screened_out == 6  # C(4, 2) pairs within the ISS stack


def test_csv_columns_and_round_trip(run_default, tmp_path: Path) -> None:
    events, _ = run_default
    path = write_events_csv(events, tmp_path / "sub" / "events.csv")
    df = pd.read_csv(path)
    assert list(df.columns) == CSV_COLUMNS
    assert len(df) == len(events)
    assert df["event_id"].tolist() == list(range(1, len(events) + 1))
    assert df["pc"].isna().all()
    assert df["tca_utc"].str.endswith("Z").all()
    parsed = pd.to_datetime(df["tca_utc"], utc=True)
    first = events[0]
    assert abs((parsed[0] - pd.Timestamp(first.tca_utc)).total_seconds()) < 1e-6
    assert df["miss_km"].iloc[0] == pytest.approx(first.miss_km, rel=1e-12)
    assert df["norad_a"].iloc[0] == first.norad_a


def test_determinism(catalog, grid, params, run_default, tmp_path: Path) -> None:
    df, sats = catalog
    events2, _ = run_screening(sats, df, grid, params)
    a = write_events_csv(run_default[0], tmp_path / "a.csv").read_bytes()
    b = write_events_csv(events2, tmp_path / "b.csv").read_bytes()
    assert a == b


def test_block_size_does_not_change_result(catalog, grid, params) -> None:
    df, sats = catalog
    small, s_stats = run_screening(sats, df, grid, params, block_steps=10)
    large, l_stats = run_screening(sats, df, grid, params, block_steps=1000)
    assert s_stats.n_blocks > 1 and l_stats.n_blocks == 1
    assert [_key(e) for e in small] == [_key(e) for e in large]
    assert s_stats.n_candidates == l_stats.n_candidates


def test_rejects_mismatched_inputs(catalog, grid) -> None:
    df, sats = catalog
    with pytest.raises(ValueError):
        run_screening(sats[:-1], df, grid, ScreenParams(THRESHOLD_KM, 10.0))
    with pytest.raises(ValueError):
        run_screening(sats, df, grid, ScreenParams(THRESHOLD_KM, 20.0))
    with pytest.raises(ValueError):
        run_screening(sats, df, grid, ScreenParams(THRESHOLD_KM, 10.0), workers=0)


# ------------------------------------------------------------------------ CLI


def test_cli_run_on_fixture(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "events.csv"
    code = cli.main([
        "run", "--csv", str(FIXTURE), "--start", "2026-12-11T00:00:00Z",
        "--hours", "2", "--step", "10", "--threshold", "200", "--out", str(out),
    ])
    assert code == 0
    df = pd.read_csv(out)
    assert list(df.columns) == CSV_COLUMNS
    assert len(df) > 0
    text = capsys.readouterr().out
    assert "Run statistics:" in text and "n_slow_pairs_screened_out: 6" in text
    assert f"Wrote {len(df)} events" in text


def test_cli_epoch_age_filter_reports_dropped(tmp_path: Path, capsys) -> None:
    code = cli.main([
        "run", "--csv", str(FIXTURE), "--start", "2027-06-01T00:00:00Z", "--hours", "0.1",
        "--max-epoch-age-days", "30", "--out", str(tmp_path / "e.csv"),
    ])
    assert code == 1  # every fixture epoch is > 30 days before the start
    assert "dropped 40 objects with epoch older than 30 days" in capsys.readouterr().out


def test_cli_requires_a_source(capsys) -> None:
    assert cli.main(["run"]) == 2
    assert "at least one --group or --csv" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2026-12-12T00:00:00Z", datetime(2026, 12, 12, tzinfo=timezone.utc)),
        ("2026-12-12T02:30:00+02:00", datetime(2026, 12, 12, 0, 30, tzinfo=timezone.utc)),
        ("2026-12-12T00:00:00", datetime(2026, 12, 12, tzinfo=timezone.utc)),
    ],
)
def test_parse_utc(text: str, expected: datetime) -> None:
    got = cli.parse_utc(text)
    assert got == expected and got.utcoffset().total_seconds() == 0


def test_pc_params_fill_pc_and_change_nothing_else(catalog, grid, params, run_default) -> None:
    df, sats = catalog
    pc_params = PcParams(sigma_km=50.0, hbr_km=0.1)
    with_pc, _ = run_screening(sats, df, grid, params, pc_params=pc_params)
    base, _ = run_default
    assert len(with_pc) == len(base)
    for a, b in zip(with_pc, base):
        assert a.pc == pc_isotropic(a.miss_km, 50.0, 0.1)
        assert replace(a, pc=None) == b
    assert any(e.pc > 0 for e in with_pc)


def test_cli_pc_column(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "events.csv"
    code = cli.main([
        "run", "--csv", str(FIXTURE), "--start", "2026-12-11T00:00:00Z", "--hours", "2",
        "--threshold", "200", "--pc", "--sigma-km", "50", "--hbr-m", "100", "--out", str(out),
    ])
    assert code == 0
    df = pd.read_csv(out)
    assert df["pc"].notna().all()
    assert df["pc"].between(0.0, 1.0).all()
    assert df["pc"].is_monotonic_decreasing  # sorted by miss, same sigma and radius
    for miss, pc in zip(df["miss_km"], df["pc"]):
        assert pc == pytest.approx(pc_isotropic(miss, 50.0, 0.1), rel=1e-12, abs=1e-300)
    text = capsys.readouterr().out
    assert "ILLUSTRATIVE ONLY" in text and "PC (illus.)" in text


def test_rtn_pc_params(catalog, grid, params, run_default) -> None:
    df, sats = catalog
    base, _ = run_default
    # Equal per-object RTN sigmas s reduce to the isotropic Pc with sigma s * sqrt(2).
    s = 50.0 / math.sqrt(2.0)
    iso_rtn, _ = run_screening(
        sats, df, grid, params, pc_params=PcParams(hbr_km=0.1, sigma_rtn=RtnSigma(s, s, s))
    )
    # Not exact: the Foster path uses the miss projected onto the encounter plane,
    # which drops the up-to-3 m along-velocity part left by the 1 ms TCA tolerance
    # (measured: Pc differs by at most 2e-7 relative on both fixtures, 10 and 20 s steps).
    for a, b in zip(iso_rtn, base, strict=True):
        assert a.pc == pytest.approx(pc_isotropic(a.miss_km, 50.0, 0.1), rel=1e-7, abs=1e-300)
        assert replace(a, pc=None) == b
    # Anisotropic sigmas change Pc (and nothing else).
    aniso, _ = run_screening(
        sats, df, grid, params,
        pc_params=PcParams(hbr_km=0.1, sigma_rtn=RtnSigma(5.0, 80.0, 20.0)),
    )
    assert all(0.0 <= e.pc <= 1.0 for e in aniso)
    assert any(e.pc > 0 for e in aniso)
    assert any(
        e.pc != pytest.approx(f.pc, rel=0.01) for e, f in zip(aniso, iso_rtn, strict=True)
    )
    for a, b in zip(aniso, base, strict=True):
        assert replace(a, pc=None) == b


def test_cli_sigma_rtn(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "events.csv"
    s = 50.0 / math.sqrt(2.0)
    code = cli.main([
        "run", "--csv", str(FIXTURE), "--start", "2026-12-11T00:00:00Z", "--hours", "2",
        "--threshold", "200", "--pc", "--sigma-rtn-km", str(s), str(s), str(s),
        "--hbr-m", "100", "--out", str(out),
    ])
    assert code == 0
    df = pd.read_csv(out)
    assert df["pc"].notna().all()
    for miss, pc in zip(df["miss_km"], df["pc"]):  # tolerance: see test_rtn_pc_params
        assert pc == pytest.approx(pc_isotropic(miss, 50.0, 0.1), rel=1e-7, abs=1e-300)
    text = capsys.readouterr().out
    assert "Foster 2D Pc" in text and "ILLUSTRATIVE ONLY" in text and "per-object RTN sigma" in text


@pytest.mark.parametrize(
    "extra",
    [
        ["--sigma-rtn-km", "1", "1", "1"],  # needs --pc
        ["--sigma-km", "1"],  # needs --pc
        ["--pc", "--sigma-km", "1", "--sigma-rtn-km", "1", "1", "1"],  # one model only
    ],
)
def test_cli_sigma_option_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], extra: list[str]
) -> None:
    code = cli.main(["run", "--csv", str(FIXTURE), "--out", str(tmp_path / "e.csv"), *extra])
    assert code == 2
    assert "error:" in capsys.readouterr().err
    assert not (tmp_path / "e.csv").exists()


@pytest.mark.parametrize(
    "extra",
    [
        ["--pc", "--sigma-rtn-km", "1", "1"],
        ["--pc", "--sigma-rtn-km", "1", "inf", "1"],
        ["--pc", "--sigma-rtn-km", "1", "0", "1"],
        ["--pc", "--sigma-km", "nan"],
        ["--pc", "--hbr-m", "inf"],
    ],
)
def test_cli_sigma_bad_values(tmp_path: Path, extra: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "--csv", str(FIXTURE), "--out", str(tmp_path / "e.csv"), *extra])
    assert exc.value.code == 2
