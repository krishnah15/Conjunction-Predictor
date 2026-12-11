"""Tests for TimeGrid and chunked propagation (fixture data, offline)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from sgp4.api import SatrecArray, jday

from conjunction.catalog import build_satrecs, load_catalog
from conjunction.propagate import (
    MIN_BLOCK_STEPS,
    block_steps_for_budget,
    propagate_block,
    validity_mask,
)
from conjunction.timegrid import TimeGrid

FIXTURE = Path(__file__).parent / "fixtures" / "sample_gp.csv"
ISS_NORAD = 25544
EARTH_RADIUS_KM = 6378.137
LEO_MIN_MEAN_MOTION_REV_PER_DAY = 11.25  # period below ~128 minutes


@pytest.fixture(scope="module")
def catalog():
    df, sats = build_satrecs(load_catalog([FIXTURE]))
    return df, sats


@pytest.fixture(scope="module")
def iss_epoch(catalog) -> datetime:
    df, _ = catalog
    return df.loc[df["NORAD_CAT_ID"] == ISS_NORAD, "EPOCH"].iloc[0].to_pydatetime()


# ------------------------------------------------------------------- physics


def test_iss_altitude_and_speed_at_epoch(catalog) -> None:
    df, sats = catalog
    sat = sats[int(np.flatnonzero(df["NORAD_CAT_ID"] == ISS_NORAD)[0])]
    err, r, v = sat.sgp4(sat.jdsatepoch, sat.jdsatepochF)
    assert err == 0
    alt_km = np.linalg.norm(r) - EARTH_RADIUS_KM
    speed_kms = np.linalg.norm(v)
    assert 300.0 <= alt_km <= 500.0
    assert 7.5 <= speed_kms <= 7.8


def test_leo_objects_above_earth_radius_at_epoch(catalog) -> None:
    df, sats = catalog
    leo = np.flatnonzero(df["MEAN_MOTION"] > LEO_MIN_MEAN_MOTION_REV_PER_DAY)
    assert len(leo) > 0
    for idx in leo:
        sat = sats[idx]
        err, r, _ = sat.sgp4(sat.jdsatepoch, sat.jdsatepochF)
        assert err == 0, f"index {idx} error {err}"
        assert np.linalg.norm(r) >= 6378.0


# ----------------------------------------------------------------- propagation


def test_block_shapes_and_dtypes(catalog, iss_epoch) -> None:
    _, sats = catalog
    grid = TimeGrid(start=iss_epoch, step_s=10.0, n_steps=10)
    pos, vel, valid = propagate_block(SatrecArray(sats), grid, 0, 10)
    assert pos.shape == vel.shape == (len(sats), 10, 3)
    assert valid.shape == (len(sats), 10)
    assert pos.dtype == vel.dtype == np.float64
    assert valid.dtype == np.bool_
    assert np.isfinite(pos[valid]).all()


def test_block_consistency_split_equals_whole(catalog, iss_epoch) -> None:
    _, sats = catalog
    arr = SatrecArray(sats)
    grid = TimeGrid(start=iss_epoch, step_s=10.0, n_steps=10)

    whole = propagate_block(arr, grid, 0, 10)
    first = propagate_block(arr, grid, 0, 5)
    second = propagate_block(arr, grid, 5, 10)

    for w, a, b in zip(whole, first, second):
        joined = np.concatenate([a, b], axis=1)
        assert np.array_equal(w, joined, equal_nan=w.dtype != np.bool_)


def test_scalar_matches_array(catalog, iss_epoch) -> None:
    _, sats = catalog
    grid = TimeGrid(start=iss_epoch + timedelta(microseconds=123456), step_s=37.5, n_steps=6)
    pos, vel, valid = propagate_block(SatrecArray(sats), grid, 0, grid.n_steps)
    jd, fr = grid.jd_fr(0, grid.n_steps)
    for i, sat in enumerate(sats):
        for k in range(grid.n_steps):
            err, r, v = sat.sgp4(jd[k], fr[k])
            assert (err == 0) == valid[i, k]
            if err == 0:
                assert np.max(np.abs(np.array(r) - pos[i, k])) <= 1e-9
                assert np.max(np.abs(np.array(v) - vel[i, k])) <= 1e-12


# ---------------------------------------------------------------- validity mask


def test_validity_mask_synthetic() -> None:
    err = np.zeros((3, 4), dtype=np.uint8)
    pos = np.ones((3, 4, 3))
    vel = np.ones((3, 4, 3))
    err[0, 1] = 6  # nonzero SGP4 error code
    pos[1, 2, 0] = np.nan
    vel[2, 3, 2] = np.inf
    pos[2, 0, 1] = -np.inf

    valid = validity_mask(err, pos, vel)

    expected = np.ones((3, 4), dtype=bool)
    expected[0, 1] = expected[1, 2] = expected[2, 3] = expected[2, 0] = False
    assert np.array_equal(valid, expected)


class _FakeSatArray:
    """SatrecArray stand-in returning preset (err, r, v) to test NaN masking."""

    def __init__(self, err: np.ndarray, r: np.ndarray, v: np.ndarray) -> None:
        self._out = (err, r, v)

    def sgp4(self, jd: np.ndarray, fr: np.ndarray):
        return tuple(a.copy() for a in self._out)


def test_propagate_block_sets_invalid_entries_to_nan(iss_epoch) -> None:
    err = np.array([[0, 1], [0, 0]], dtype=np.uint8)
    r = np.full((2, 2, 3), 7000.0)
    v = np.full((2, 2, 3), 7.0)
    v[1, 1, 0] = np.nan
    grid = TimeGrid(start=iss_epoch, step_s=10.0, n_steps=2)

    pos, vel, valid = propagate_block(_FakeSatArray(err, r, v), grid, 0, 2)

    assert np.array_equal(valid, [[True, False], [True, False]])
    assert np.isnan(pos[~valid]).all() and np.isnan(vel[~valid]).all()
    assert np.isfinite(pos[valid]).all() and np.isfinite(vel[valid]).all()


# -------------------------------------------------------------- memory guard


def test_block_steps_for_budget() -> None:
    n = 20_000
    steps = block_steps_for_budget(n, memory_budget_bytes=int(1.5e9))
    assert n * steps * 3 * 8 * 2 <= 1.5e9
    assert n * (steps + 1) * 3 * 8 * 2 > 1.5e9
    assert block_steps_for_budget(10**9, memory_budget_bytes=1000) == MIN_BLOCK_STEPS


# -------------------------------------------------------------------- TimeGrid


@pytest.mark.parametrize("step_s", [1.0, 10.0, 0.5, 37.3])
def test_jd_fr_agrees_with_datetime_at(step_s: float) -> None:
    start = datetime(2026, 12, 11, 23, 59, 30, 654321, tzinfo=timezone.utc)
    grid = TimeGrid(start=start, step_s=step_s, n_steps=5000)
    jd, fr = grid.jd_fr(0, grid.n_steps)
    offsets = grid.offsets_s(0, grid.n_steps)
    for k in range(0, grid.n_steps, 97):
        dt = grid.datetime_at(offsets[k])
        jd_dt, fr_dt = jday(
            dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second + dt.microsecond / 1e6
        )
        diff_s = ((jd_dt - jd[k]) + (fr_dt - fr[k])) * 86400.0
        assert abs(diff_s) <= 1e-6


def test_jd_fr_slices_match_full_range() -> None:
    grid = TimeGrid(start=datetime(2026, 1, 1, tzinfo=timezone.utc), step_s=10.0, n_steps=20)
    jd, fr = grid.jd_fr(0, 20)
    jd2, fr2 = grid.jd_fr(7, 13)
    assert np.array_equal(jd[7:13], jd2) and np.array_equal(fr[7:13], fr2)
    assert np.all(jd == grid.jd0)


def test_from_horizon_step_count() -> None:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    assert TimeGrid.from_horizon(start, 7200.0, 10.0).n_steps == 721
    assert TimeGrid.from_horizon(start, 7205.0, 10.0).n_steps == 721
    assert TimeGrid.from_horizon(start, 0.3, 0.1).n_steps == 4
    assert TimeGrid.from_horizon(start, 0.0, 10.0).n_steps == 1


def test_timegrid_rejects_naive_and_normalizes_to_utc() -> None:
    with pytest.raises(ValueError):
        TimeGrid(start=datetime(2026, 1, 1), step_s=10.0, n_steps=3)
    plus_two = timezone(timedelta(hours=2))
    grid = TimeGrid(start=datetime(2026, 1, 1, 2, 0, tzinfo=plus_two), step_s=10.0, n_steps=3)
    assert grid.start == datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    assert grid.start.tzinfo == timezone.utc
    assert grid.datetime_at(20.0) == datetime(2026, 1, 1, 0, 0, 20, tzinfo=timezone.utc)


def test_offsets_out_of_range_raise() -> None:
    grid = TimeGrid(start=datetime(2026, 1, 1, tzinfo=timezone.utc), step_s=10.0, n_steps=5)
    with pytest.raises(IndexError):
        grid.offsets_s(0, 6)
    with pytest.raises(IndexError):
        grid.offsets_s(-1, 3)
