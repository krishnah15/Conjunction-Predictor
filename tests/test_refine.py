"""Tests for TCA refinement, the RTN frame, Encounter construction and filters."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conjunction.catalog import build_satrecs, load_catalog
from conjunction.filters import dedupe_events, epoch_age_days
from conjunction.refine import (
    EARTH_RADIUS_KM,
    Encounter,
    RefinedState,
    make_encounter,
    refine_pair,
    rtn_components,
    satrec_state_fn,
)
from conjunction.timegrid import TimeGrid

FIXTURE = Path(__file__).parent / "fixtures" / "sample_gp.csv"
START = datetime(2026, 12, 12, tzinfo=timezone.utc)


# ------------------------------------------------------------------ helpers


class LinearPair:
    """Two objects in straight-line motion with a prescribed TCA and miss distance."""

    def __init__(self, tca_s: float, miss_km: float, v_a: np.ndarray, dv: np.ndarray) -> None:
        dv = np.asarray(dv, dtype=np.float64)
        normal = np.cross(dv, [0.3, -0.7, 0.2])
        normal /= np.linalg.norm(normal)
        self.r0 = np.array([[7000.0, 0.0, 0.0], [7000.0, 0.0, 0.0]]) + np.vstack(
            [np.zeros(3), normal * miss_km]
        )
        self.v = np.vstack([v_a, np.asarray(v_a) + dv])
        self.tca_s = tca_s

    def state(self, idx: int, t_s: float) -> tuple[np.ndarray, np.ndarray]:
        return self.r0[idx] + self.v[idx] * (t_s - self.tca_s), self.v[idx].copy()


class CircularMotion:
    """Objects on circular paths in the xy-plane at a common angular rate (synthetic)."""

    def __init__(self, radii_km: list[float], phase_rad: list[float], z_km: list[float]) -> None:
        self.radii = np.asarray(radii_km)
        self.phase = np.asarray(phase_rad)
        self.z = np.asarray(z_km)
        self.w = np.sqrt(398600.4418 / 7000.0**3)  # rad/s

    def state(self, idx: int, t_s: float) -> tuple[np.ndarray, np.ndarray]:
        ang = self.w * t_s + self.phase[idx]
        r = self.radii[idx]
        pos = np.array([r * np.cos(ang), r * np.sin(ang), self.z[idx]])
        vel = np.array([-r * self.w * np.sin(ang), r * self.w * np.cos(ang), 0.0])
        return pos, vel


def _state(i: int, j: int, tca: float, miss: float) -> RefinedState:
    z = np.zeros(3)
    return RefinedState(i, j, tca, miss, 10.0, z, z, z, z)


# ---------------------------------------------------------------- refinement


@pytest.mark.parametrize(
    ("tca_s", "miss_km", "dv"),
    [
        (53.217, 2.345, [-15.0, 0.0, 0.0]),
        (55.0, 4.99, [0.0, 14.0, 3.0]),  # exactly midway between samples
        (47.9, 0.0, [1.0, -2.0, 0.5]),  # zero miss distance
        (50.0, 0.8, [0.2, 0.0, 0.0]),  # slow pair, TCA on a sample
    ],
)
def test_linear_motion_analytic_tca_and_miss(tca_s: float, miss_km: float, dv: list) -> None:
    pair = LinearPair(tca_s, miss_km, v_a=np.array([0.0, 7.5, 0.0]), dv=np.array(dv))
    step_s = 10.0
    t_center = round(tca_s / step_s) * step_s
    res = refine_pair(pair.state, 0, 1, t_center, horizon_s=600.0, step_s=step_s)
    assert res is not None
    assert res.tca_offset_s == pytest.approx(tca_s, abs=1e-3)
    assert res.miss_km == pytest.approx(miss_km, abs=1e-6)
    assert res.rel_speed_kms == pytest.approx(np.linalg.norm(dv), rel=1e-12)
    assert np.allclose(res.rel_pos_km, res.r_j_km - res.r_i_km)


def test_window_is_clipped_to_horizon() -> None:
    pair = LinearPair(3.0, 1.0, v_a=np.array([0.0, 7.5, 0.0]), dv=np.array([10.0, 0.0, 0.0]))
    res = refine_pair(pair.state, 0, 1, t_center_s=0.0, horizon_s=600.0, step_s=10.0)
    assert res is not None
    assert res.tca_offset_s == pytest.approx(3.0, abs=1e-3)


@pytest.mark.parametrize(("tca_s", "t_center"), [(-4.0, 0.0), (604.0, 600.0)])
def test_minimum_outside_horizon_is_discarded(tca_s: float, t_center: float) -> None:
    pair = LinearPair(tca_s, 1.0, v_a=np.array([0.0, 7.5, 0.0]), dv=np.array([10.0, 0.0, 0.0]))
    assert refine_pair(pair.state, 0, 1, t_center, horizon_s=600.0, step_s=10.0) is None


@pytest.mark.parametrize("tca_s", [0.0005, 599.9995])
def test_minimum_just_inside_horizon_edge_is_kept(tca_s: float) -> None:
    pair = LinearPair(tca_s, 1.0, v_a=np.array([0.0, 7.5, 0.0]), dv=np.array([10.0, 0.0, 0.0]))
    t_center = 0.0 if tca_s < 1 else 600.0
    res = refine_pair(pair.state, 0, 1, t_center, horizon_s=600.0, step_s=10.0)
    assert res is not None
    assert res.miss_km == pytest.approx(1.0, abs=1e-6)


def test_center_outside_horizon_returns_none() -> None:
    pair = LinearPair(50.0, 1.0, v_a=np.array([0.0, 7.5, 0.0]), dv=np.array([10.0, 0.0, 0.0]))
    assert refine_pair(pair.state, 0, 1, -1.0, horizon_s=600.0, step_s=10.0) is None
    assert refine_pair(pair.state, 0, 1, 601.0, horizon_s=600.0, step_s=10.0) is None


def test_failing_state_provider_returns_none() -> None:
    assert refine_pair(lambda idx, t: None, 0, 1, 50.0, 600.0, 10.0) is None

    pair = LinearPair(50.0, 1.0, v_a=np.array([0.0, 7.5, 0.0]), dv=np.array([10.0, 0.0, 0.0]))

    def flaky(idx: int, t: float):
        return None if (idx == 1 and t > 52.0) else pair.state(idx, t)

    assert refine_pair(flaky, 0, 1, 50.0, 600.0, 10.0) is None


def test_refine_requires_ordered_pair() -> None:
    pair = LinearPair(50.0, 1.0, v_a=np.array([0.0, 7.5, 0.0]), dv=np.array([10.0, 0.0, 0.0]))
    with pytest.raises(ValueError):
        refine_pair(pair.state, 1, 0, 50.0, 600.0, 10.0)


# ---------------------------------------------------------------------- RTN


def test_rtn_object_directly_above_primary() -> None:
    motion = CircularMotion(radii_km=[7000.0, 7010.0], phase_rad=[0.0, 0.0], z_km=[0.0, 0.0])
    res = refine_pair(motion.state, 0, 1, 50.0, horizon_s=600.0, step_s=10.0)
    assert res is not None
    radial, intrack, crosstrack = rtn_components(res.r_i_km, res.v_i_kms, res.rel_pos_km)
    assert radial == pytest.approx(10.0, abs=1e-9)
    assert intrack == pytest.approx(0.0, abs=1e-9)
    assert crosstrack == pytest.approx(0.0, abs=1e-9)


def test_rtn_axes_directions() -> None:
    r = np.array([7000.0, 0.0, 0.0])
    v = np.array([0.0, 7.5, 0.0])  # prograde in +y, orbit normal +z
    assert rtn_components(r, v, np.array([0.0, 5.0, 0.0])) == pytest.approx((0.0, 5.0, 0.0))
    assert rtn_components(r, v, np.array([0.0, 0.0, 3.0])) == pytest.approx((0.0, 0.0, 3.0))
    rel = np.array([1.0, -2.0, 4.0])
    assert np.linalg.norm(rtn_components(r, v, rel)) == pytest.approx(np.linalg.norm(rel))


# ---------------------------------------------------------------- Encounter


@dataclass
class _FakeSat:
    jdsatepoch: float
    jdsatepochF: float


def test_encounter_orders_pair_by_norad_id() -> None:
    """Catalog deliberately NOT sorted by NORAD ID: index 0 has the larger ID."""
    grid = TimeGrid(start=START, step_s=10.0, n_steps=61)
    df = pd.DataFrame({"NORAD_CAT_ID": [90000, 12345], "OBJECT_NAME": ["HIGH", "LOW"]})
    sats = [_FakeSat(grid.jd0, grid.fr0), _FakeSat(grid.jd0, grid.fr0 - 2.0)]
    motion = CircularMotion(radii_km=[7010.0, 7000.0], phase_rad=[0.0, 0.0], z_km=[0.0, 0.0])
    state = refine_pair(motion.state, 0, 1, 50.0, horizon_s=grid.last_offset_s, step_s=10.0)
    assert state is not None

    enc = make_encounter(state, df, sats, grid)

    assert (enc.norad_a, enc.norad_b) == (12345, 90000)
    assert (enc.name_a, enc.name_b) == ("LOW", "HIGH")
    assert (enc.i, enc.j) == (1, 0)
    # A (index 1, radius 7000) is the RTN origin, so B (radius 7010) is 10 km above it.
    assert enc.radial_km == pytest.approx(10.0, abs=1e-9)
    assert enc.alt_a_km == pytest.approx(7000.0 - EARTH_RADIUS_KM)
    assert enc.alt_b_km == pytest.approx(7010.0 - EARTH_RADIUS_KM)
    tca_days = enc.tca_offset_s / 86400.0
    assert enc.epoch_age_a_days == pytest.approx(2.0 + tca_days, abs=1e-9)
    assert enc.epoch_age_b_days == pytest.approx(tca_days, abs=1e-9)
    assert enc.pc is None


def test_encounter_from_fixture_satrecs() -> None:
    df, sats = build_satrecs(load_catalog([FIXTURE]))
    start = df["EPOCH"].max().to_pydatetime().replace(microsecond=0)
    grid = TimeGrid.from_horizon(start, horizon_s=600.0, step_s=10.0)
    state_fn = satrec_state_fn(sats, grid)
    state = refine_pair(state_fn, 0, 1, 300.0, grid.last_offset_s, grid.step_s)
    assert state is not None
    enc = make_encounter(state, df, sats, grid, pc=0.5)

    assert isinstance(enc, Encounter)
    assert enc.norad_a < enc.norad_b
    assert enc.tca_utc.tzinfo is not None and enc.tca_utc.utcoffset() == timedelta(0)
    assert enc.tca_utc == start + timedelta(seconds=enc.tca_offset_s)
    assert np.hypot(np.hypot(enc.radial_km, enc.intrack_km), enc.crosstrack_km) == pytest.approx(
        enc.miss_km, rel=1e-9
    )
    assert enc.epoch_age_a_days >= 0 and enc.epoch_age_b_days >= 0
    assert enc.pc == 0.5


# -------------------------------------------------------------------- filters


def test_dedupe_merges_close_events_keeping_smaller_miss() -> None:
    events = [_state(0, 1, 100.0, 3.0), _state(0, 1, 105.0, 2.0)]
    out = dedupe_events(events, step_s=10.0)
    assert len(out) == 1 and out[0].miss_km == 2.0


def test_dedupe_keeps_distant_events_and_other_pairs() -> None:
    events = [
        _state(0, 1, 100.0, 3.0),
        _state(0, 1, 200.0, 2.0),
        _state(0, 2, 101.0, 1.0),
    ]
    out = dedupe_events(events, step_s=10.0)
    assert [(e.i, e.j, e.tca_offset_s) for e in out] == [(0, 1, 100.0), (0, 1, 200.0), (0, 2, 101.0)]


def test_dedupe_chains_and_is_order_independent() -> None:
    events = [_state(0, 1, 100.0, 3.0), _state(0, 1, 108.0, 1.5), _state(0, 1, 116.0, 2.5)]
    for perm in (events, events[::-1], [events[1], events[2], events[0]]):
        out = dedupe_events(perm, step_s=10.0)
        assert len(out) == 1 and out[0].miss_km == 1.5


def test_epoch_age_is_absolute_days() -> None:
    sat = _FakeSat(2461000.5, 0.25)
    assert epoch_age_days(sat, 2461001.5, 0.25) == pytest.approx(1.0)
    assert epoch_age_days(sat, 2460999.5, 0.75) == pytest.approx(0.5)
