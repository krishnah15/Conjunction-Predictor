"""Tests for the manoeuvre what-if (``conjunction.maneuver``) and the ``whatif`` command."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conjunction import cli
from conjunction.catalog import build_satrecs, load_catalog
from conjunction.filters import MU_EARTH_KM3_S2
from conjunction.maneuver import (
    DIRECTIONS,
    burn_offset,
    rtn_basis,
    sweep,
    unit_burn_mps,
    what_if,
)
from conjunction.pipeline import run_screening, write_events_csv
from conjunction.screening import ScreenParams
from conjunction.timegrid import TimeGrid

DEBRIS = Path(__file__).parent / "fixtures" / "debris_300.csv"
NORAD_A, NORAD_B = 34613, 36453  # both COSMOS 2251 DEB; a ~1.1 km event in this fixture
TCA_GUESS = datetime(2026, 12, 12, 5, 59, 0, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def pair():
    df, sats = build_satrecs(load_catalog([DEBRIS]))
    by = {int(n): s for n, s in zip(df["NORAD_CAT_ID"], sats)}
    return by[NORAD_A], by[NORAD_B]


def _sgp4_r(sat, t_utc0: datetime, t_rel_s: np.ndarray) -> np.ndarray:
    jd, fr = TimeGrid(start=t_utc0, step_s=1.0, n_steps=1).jd_fr_at_offsets(t_rel_s)
    err, r, _ = sat.sgp4_array(jd, fr)
    assert (err == 0).all()
    return np.asarray(r)


@pytest.fixture(scope="module")
def nominal(pair):
    """Independent reference: brute-force SGP4 closest approach, 1 ms then 1 us sampling.

    At ~14.6 km/s relative speed, a 1 us sample is within 7 mm of the true TCA,
    so the sampled minimum overstates the miss by under 1e-10 km.
    """
    sat_a, sat_b = pair

    def brute(center_s: float, half_n: int, step_s: float) -> tuple[float, float]:
        t = center_s + np.arange(-half_n, half_n + 1) * step_s
        sep = np.linalg.norm(_sgp4_r(sat_b, TCA_GUESS, t) - _sgp4_r(sat_a, TCA_GUESS, t), axis=1)
        k = int(np.argmin(sep))
        assert 0 < k < t.size - 1
        return float(t[k]), float(sep[k])

    t_ms, _ = brute(0.0, 60_000, 1e-3)  # TCA_GUESS +/- 60 s
    t_us, miss = brute(t_ms, 2_000, 1e-6)  # +/- 2 ms around it
    return TCA_GUESS + timedelta(seconds=t_us), miss


# ------------------------------------------------------------------ the model


def _hcw(dv_kms: np.ndarray, n: float, t: np.ndarray) -> np.ndarray:
    """Clohessy-Wiltshire offset (radial, in-track, cross-track) after an impulse at t = 0."""
    dr, dt, dn = dv_kms
    x = dr / n * np.sin(n * t) + 2 * dt / n * (1 - np.cos(n * t))
    y = 2 * dr / n * (np.cos(n * t) - 1) + 4 * dt / n * np.sin(n * t) - 3 * dt * t
    z = dn / n * np.sin(n * t)
    return np.stack([x, y, z], axis=1)


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_offset_matches_clohessy_wiltshire(direction: str) -> None:
    """Two-body, circular orbit, tiny burn: the integrated offset is the CW solution."""
    radius = 7000.0
    n = np.sqrt(MU_EARTH_KM3_S2 / radius**3)
    speed = np.sqrt(MU_EARTH_KM3_S2 / radius)
    r0, v0 = np.array([radius, 0.0, 0.0]), np.array([0.0, speed, 0.0])
    dv_rtn = np.array(unit_burn_mps(direction, 0.001)) / 1000.0
    span = 3 * 2 * np.pi / n
    offset = burn_offset(r0, v0, dv_rtn @ rtn_basis(r0, v0), span, j2=0.0)

    t = np.linspace(0.0, span, 300)
    ref_r = radius * np.stack([np.cos(n * t), np.sin(n * t), 0 * t], axis=1)
    ref_v = speed * np.stack([-np.sin(n * t), np.cos(n * t), 0 * t], axis=1)
    got = np.array([rtn_basis(r, v) @ d for r, v, d in zip(ref_r, ref_v, offset(t))])
    want = _hcw(dv_rtn, n, t)
    # CW is first order; the measured gap is ~4e-6 relative at 1 mm/s.
    assert np.abs(got - want).max() <= 2e-5 * np.abs(want).max()


def test_offset_is_linear_for_small_burns(pair) -> None:
    sat_a, _ = pair
    r, v = _sgp4_states(sat_a)
    basis = rtn_basis(r, v)
    t = np.linspace(0.0, 6 * 3600.0, 50)
    d1 = burn_offset(r, v, np.array([0.0, 1e-5, 0.0]) @ basis, 6 * 3600.0)(t)
    d2 = burn_offset(r, v, np.array([0.0, 2e-5, 0.0]) @ basis, 6 * 3600.0)(t)
    assert np.abs(d2 - 2 * d1).max() <= 1e-3 * np.abs(d1).max()


def _sgp4_states(sat) -> tuple[np.ndarray, np.ndarray]:
    jd, fr = TimeGrid(start=TCA_GUESS, step_s=1.0, n_steps=1).jd_fr_at_offsets(0.0)
    err, r, v = sat.sgp4(float(jd[0]), float(fr[0]))
    assert err == 0
    return np.array(r), np.array(v)


def test_offset_is_zero_before_the_burn_and_bounded_in_time(pair) -> None:
    r, v = _sgp4_states(pair[0])
    offset = burn_offset(r, v, np.array([1e-3, 0.0, 0.0]), 100.0)
    assert not offset(np.array([-50.0, 0.0])).any()
    assert np.abs(offset(np.array([100.0]))).max() > 0
    with pytest.raises(ValueError):
        offset(np.array([101.0]))
    assert not burn_offset(r, v, np.zeros(3), 100.0)(np.array([50.0])).any()
    with pytest.raises(ValueError):
        burn_offset(r, v, np.zeros(3), 0.0)


def test_unit_burn_mps() -> None:
    assert unit_burn_mps("radial", 0.5) == (0.5, 0.0, 0.0)
    assert unit_burn_mps("intrack", -1.0) == (0.0, -1.0, 0.0)
    assert unit_burn_mps("crosstrack", 2.0) == (0.0, 0.0, 2.0)
    with pytest.raises(ValueError):
        unit_burn_mps("prograde", 1.0)


# ----------------------------------------------------------------- what_if


def test_zero_burn_reproduces_the_nominal_closest_approach(pair, nominal) -> None:
    tca, miss = nominal
    for burner in ("a", "b"):
        res = what_if(*pair, TCA_GUESS, (0.0, 0.0, 0.0), 6 * 3600.0, burner)
        assert res.miss_km == pytest.approx(miss, abs=1e-6)  # measured: 3e-7 km (TCA 6e-5 s) apart
        assert abs((res.tca_utc - tca).total_seconds()) <= 2e-3
        assert not res.at_window_edge
        assert np.hypot(np.hypot(res.radial_km, res.intrack_km), res.crosstrack_km) == pytest.approx(
            res.miss_km, rel=1e-9
        )


def test_burn_at_tca_cannot_change_the_miss(pair, nominal) -> None:
    tca, miss = nominal
    res = what_if(*pair, tca, (0.0, 1.0, 0.0), 0.0)
    assert res.miss_km == pytest.approx(miss, abs=1e-6)


def test_intrack_burn_dominates_and_earlier_burns_do_more(pair, nominal) -> None:
    _, miss = nominal
    change = {
        d: abs(what_if(*pair, TCA_GUESS, unit_burn_mps(d, 0.1), 6 * 3600.0).miss_km - miss)
        for d in DIRECTIONS
    }
    assert change["intrack"] > 3 * max(change["radial"], change["crosstrack"])
    early = what_if(*pair, TCA_GUESS, unit_burn_mps("intrack", 0.1), 12 * 3600.0).miss_km
    late = what_if(*pair, TCA_GUESS, unit_burn_mps("intrack", 0.1), 2 * 3600.0).miss_km
    assert early > late > miss


@pytest.mark.parametrize("burner", ["a", "b"])
def test_offset_is_applied_to_the_burning_object(pair, burner: str) -> None:
    """Recompute the new separation by hand: only the burning object moves."""
    sat_a, sat_b = pair
    lead = 3 * 3600.0
    res = what_if(sat_a, sat_b, TCA_GUESS, (0.0, 0.5, 0.0), lead, burner)
    burning = sat_a if burner == "a" else sat_b
    r0 = _sgp4_r(burning, TCA_GUESS, np.array([-lead]))[0]
    jd, fr = TimeGrid(start=TCA_GUESS, step_s=1.0, n_steps=1).jd_fr_at_offsets(-lead)
    _, _, v0 = burning.sgp4(float(jd[0]), float(fr[0]))
    v0 = np.array(v0)
    dv = np.array([0.0, 0.5e-3, 0.0]) @ rtn_basis(r0, v0)
    t = res.tca_shift_s
    d = burn_offset(r0, v0, dv, lead + t + 1.0)(np.array([lead + t]))[0]
    ra = _sgp4_r(sat_a, TCA_GUESS, np.array([t]))[0] + (d if burner == "a" else 0.0)
    rb = _sgp4_r(sat_b, TCA_GUESS, np.array([t]))[0] + (d if burner == "b" else 0.0)
    assert np.linalg.norm(rb - ra) == pytest.approx(res.miss_km, abs=1e-9)
    assert abs(res.miss_km - 1.119) > 0.5  # the burn really moved the closest approach


def test_window_edge_is_flagged(pair) -> None:
    # 5 m/s in-track for 24 h moves object A ~1,300 km along track: far outside +/- 20 s.
    res = what_if(*pair, TCA_GUESS, (0.0, 5.0, 0.0), 24 * 3600.0, window_s=20.0)
    assert res.at_window_edge


def test_what_if_validates_inputs(pair) -> None:
    with pytest.raises(ValueError):
        what_if(*pair, TCA_GUESS, (0, 0, 0), 3600.0, burner="c")
    with pytest.raises(ValueError):
        what_if(*pair, TCA_GUESS, (0, 0, 0), -1.0)
    with pytest.raises(ValueError):
        what_if(*pair, TCA_GUESS, (0, 0, 0), 3600.0, window_s=0.0)
    with pytest.raises(ValueError):
        what_if(*pair, TCA_GUESS, (0, 0), 3600.0)
    with pytest.raises(ValueError):
        what_if(*pair, TCA_GUESS, (0, float("nan"), 0), 3600.0)


def test_sweep_shapes_and_zero_point(pair, nominal) -> None:
    tca, miss = nominal
    sw = sweep(*pair, tca, "a", 3600.0, (0.0, 0.1, 0.0),
               max_dv_mps=0.2, n_dv=3, max_lead_h=1.0, n_lead=2)
    assert sw.dv_mps.tolist() == [-0.2, 0.0, 0.2]
    for d in DIRECTIONS:
        assert sw.miss_by_direction_km[d][1] == pytest.approx(miss, abs=1e-6)
    assert sw.lead_h.tolist() == [0.0, 1.0]
    assert sw.miss_by_lead_km[0] == pytest.approx(miss, abs=1e-6)  # burn at TCA
    assert not sw.any_at_window_edge


# ----------------------------------------------------------------------- CLI


@pytest.fixture(scope="module")
def events_csv(tmp_path_factory, pair):
    """A real events CSV: the pipeline run on just this pair, 20 min around the TCA."""
    df = load_catalog([DEBRIS])
    df = df[df["NORAD_CAT_ID"].isin([NORAD_A, NORAD_B])].reset_index(drop=True)
    df, sats = build_satrecs(df)
    grid = TimeGrid.from_horizon(TCA_GUESS - timedelta(minutes=10), 1200.0, 10.0)
    events, _ = run_screening(sats, df, grid, ScreenParams(threshold_km=5.0, step_s=10.0))
    assert len(events) == 1
    out = tmp_path_factory.mktemp("whatif") / "events.csv"
    write_events_csv(events, out)
    return out


def test_cli_whatif_prints_the_result(events_csv: Path, pair, nominal, capsys) -> None:
    _, miss = nominal
    code = cli.main([
        "whatif", "--events", str(events_csv), "--csv", str(DEBRIS),
        "--dv-mps", "0.1", "--lead-hours", "6", "--no-plot",
    ])
    out = capsys.readouterr().out
    assert code == 0
    assert f"miss {miss:.3f} km" in out  # nominal line
    want = what_if(*pair, TCA_GUESS, (0, 0.1, 0), 6 * 3600.0).miss_km
    assert f"miss {want:.3f} km" in out and want > miss
    assert "+0.100 m/s in-track, 6 h before TCA" in out
    assert "ILLUSTRATIVE" in out


def test_cli_whatif_errors(events_csv: Path, tmp_path: Path, capsys) -> None:
    assert cli.main(["whatif", "--events", str(events_csv), "--no-plot"]) == 2
    assert "--group and/or --csv" in capsys.readouterr().err
    assert cli.main(["whatif", "--events", str(tmp_path / "none.csv"), "--csv", str(DEBRIS)]) == 2
    assert cli.main(["whatif", "--events", str(events_csv), "--csv", str(DEBRIS), "--rank", "9"]) == 2
    assert "no event_id 9" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["whatif", "--events", str(events_csv), "--csv", str(DEBRIS), "--dv-mps", "inf"])
    with pytest.raises(SystemExit):
        cli.main(["whatif", "--events", str(events_csv), "--csv", str(DEBRIS), "--direction", "up"])


def test_events_csv_fixture_is_the_brute_force_event(events_csv: Path, nominal) -> None:
    tca, miss = nominal
    row = pd.read_csv(events_csv).iloc[0]
    assert (int(row["norad_a"]), int(row["norad_b"])) == (NORAD_A, NORAD_B)
    assert float(row["miss_km"]) == pytest.approx(miss, abs=1e-5)  # pipeline xatol is 1 ms
    got = pd.Timestamp(row["tca_utc"]).to_pydatetime()
    assert abs((got - tca).total_seconds()) <= 2e-3
