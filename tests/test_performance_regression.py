"""Phase 9 regression checks: optimizations must not change the event set.

- workers=1 vs workers=N (spawn processes),
- apogee/perigee filter on vs off,
- linear prefilter on vs off,
- any block size,
plus soundness of the linear prefilter bound on synthetic accelerated motion.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from conjunction.catalog import build_satrecs, load_catalog
from conjunction.pipeline import run_screening
from conjunction.screening import ScreenParams, linear_prefilter_mask
from conjunction.timegrid import TimeGrid

FIXTURES = Path(__file__).parent / "fixtures"
START = datetime(2026, 12, 11, 6, tzinfo=timezone.utc)


def _keys(events):
    return [(e.norad_a, e.norad_b, e.tca_offset_s, e.miss_km, e.rel_speed_kms) for e in events]


@pytest.fixture(scope="module")
def debris():
    """300 real debris objects, 3 h, 30 km threshold: enough events to compare."""
    df, sats = build_satrecs(load_catalog([FIXTURES / "debris_300.csv"]))
    grid = TimeGrid.from_horizon(START, 3 * 3600.0, 10.0)
    params = ScreenParams(threshold_km=30.0, step_s=10.0)
    events, stats = run_screening(sats, df, grid, params)
    assert len(events) >= 5
    return df, sats, grid, params, events, stats


def test_workers_do_not_change_events(debris) -> None:
    df, sats, grid, params, ref, _ = debris
    events, stats = run_screening(sats, df, grid, params, workers=2, block_steps=150)
    assert stats.workers == 2 and stats.n_blocks == 8
    assert _keys(events) == _keys(ref)


def test_ap_filter_does_not_change_events(debris) -> None:
    df, sats, grid, params, ref, stats_on = debris
    events, stats_off = run_screening(sats, df, grid, params, ap_filter=False)
    assert _keys(events) == _keys(ref)
    assert stats_off.n_ap_filtered_pair_steps == 0
    assert stats_on.n_ap_filtered_pair_steps > 0  # the filter really removed pairs
    assert stats_on.n_candidates <= stats_off.n_candidates


def test_linear_prefilter_does_not_change_events(debris) -> None:
    df, sats, grid, params, ref, stats_on = debris
    events, stats_off = run_screening(sats, df, grid, params, linear_prefilter=False)
    assert _keys(events) == _keys(ref)
    assert stats_off.n_linear_prefiltered == 0
    assert stats_on.n_linear_prefiltered > 0
    assert stats_on.n_candidates == stats_off.n_candidates


def test_all_optimizations_off_matches(debris) -> None:
    df, sats, grid, params, ref, _ = debris
    events, _ = run_screening(
        sats, df, grid, params, ap_filter=False, linear_prefilter=False, block_steps=7
    )
    assert _keys(events) == _keys(ref)


@pytest.mark.parametrize("block_steps", [1, 2, 64, 5000])
def test_block_size_does_not_change_events(debris, block_steps: int) -> None:
    df, sats, grid, params, ref, _ = debris
    events, _ = run_screening(sats, df, grid, params, block_steps=block_steps)
    assert _keys(events) == _keys(ref)


def test_workers_need_omm_fields(debris) -> None:
    df, sats, grid, params, _, _ = debris
    with pytest.raises(ValueError, match="omm_fields"):
        run_screening(sats, df.drop(columns=["omm_fields"]), grid, params, workers=2)
    with pytest.raises(ValueError, match="workers"):
        run_screening(sats, df, grid, params, workers=0)


# ------------------------------------------------------- linear prefilter soundness


def test_linear_prefilter_never_rejects_a_reachable_miss() -> None:
    """Random accelerated relative motion within A_REL_MAX: if the true window
    minimum is <= d, the mask must keep the candidate."""
    rng = np.random.default_rng(9)
    params = ScreenParams(threshold_km=5.0, step_s=10.0)
    m = 5000
    v = rng.normal(size=(m, 3))
    v *= rng.uniform(0.0, 16.0, (m, 1)) / np.linalg.norm(v, axis=1, keepdims=True)
    acc = rng.normal(size=(m, 3))
    acc *= rng.uniform(0.0, params.a_rel_max_kms2, (m, 1)) / np.linalg.norm(
        acc, axis=1, keepdims=True
    )
    # Place the true closest approach near the window, with misses around d.
    t_ca = rng.uniform(-12.0, 12.0, m)
    miss = rng.normal(size=(m, 3))
    miss -= (np.einsum("ij,ij->i", miss, v) / np.maximum(np.einsum("ij,ij->i", v, v), 1e-12))[
        :, None
    ] * v
    miss *= rng.uniform(0.0, 9.0, (m, 1)) / np.maximum(
        np.linalg.norm(miss, axis=1, keepdims=True), 1e-12
    )
    rho0 = miss - v * t_ca[:, None]  # linear part passes `miss` at t_ca
    # Mostly full windows; 20% clipped at the start (as at the beginning of the horizon).
    tau_lo = np.where(rng.uniform(size=m) < 0.2, -rng.uniform(0.0, 10.0, m), -10.0)
    tau_hi = np.full(m, 10.0)

    taus = np.linspace(-10.0, 10.0, 801)  # sampled min >= true min, so the check is sound
    traj = (
        rho0[:, None, :]
        + v[:, None, :] * taus[None, :, None]
        + 0.5 * acc[:, None, :] * taus[None, :, None] ** 2
    )
    dist = np.linalg.norm(traj, axis=2)
    in_window = (taus[None, :] >= tau_lo[:, None]) & (taus[None, :] <= tau_hi[:, None])
    true_min = np.where(in_window, dist, np.inf).min(axis=1)

    keep = linear_prefilter_mask(rho0, v, tau_lo, tau_hi, params)
    reachable = true_min <= params.threshold_km
    assert reachable.sum() > 300 and (~keep).sum() > 300  # both cases exercised
    assert np.all(keep[reachable])


def test_linear_prefilter_edge_cases() -> None:
    params = ScreenParams(threshold_km=5.0, step_s=10.0)
    rho = np.array([[100.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 50.0, 0.0], [0.0, 50.0, 0.0]])
    v = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, -10.0, 0.0], [0.0, -10.0, 0.0]])
    lo = np.array([-10.0, -10.0, -10.0, -10.0])
    hi = np.array([10.0, 10.0, 10.0, 3.0])  # last: window ends before closest approach
    keep = linear_prefilter_mask(rho, v, lo, hi, params)
    # zero velocity far / near; crossing through 0 at tau=5; clipped at tau=3 -> 20 km.
    np.testing.assert_array_equal(keep, [False, True, True, False])
