"""Tests for the brute-force oracle using synthetic straight-line motion."""

from __future__ import annotations

from datetime import timezone
from pathlib import Path

import numpy as np
import pytest

from conjunction.bruteforce import (
    brute_force_events,
    pair_distances,
    refine_and_filter,
    scan_local_minima,
)
from conjunction.catalog import build_satrecs, load_catalog
from conjunction.filters import dedupe_events
from conjunction.refine import RefinedState, refine_pair
from conjunction.timegrid import TimeGrid

FIXTURE = Path(__file__).parent / "fixtures" / "sample_gp.csv"


class LinearMotion:
    """Objects moving in straight lines: ``r(t) = r0 + v * t`` (km, km/s)."""

    def __init__(self, r0_km: np.ndarray, v_kms: np.ndarray) -> None:
        self.r0_km = np.asarray(r0_km, dtype=np.float64)
        self.v_kms = np.asarray(v_kms, dtype=np.float64)

    def state(self, idx: int, t_s: float) -> tuple[np.ndarray, np.ndarray]:
        return self.r0_km[idx] + self.v_kms[idx] * t_s, self.v_kms[idx].copy()

    def sample(self, n_steps: int, step_s: float) -> np.ndarray:
        """Positions of shape (N, n_steps, 3)."""
        t = np.arange(n_steps) * step_s
        return self.r0_km[:, None, :] + self.v_kms[:, None, :] * t[None, :, None]


def _steps(pos_km: np.ndarray, valid: np.ndarray):
    for k in range(pos_km.shape[1]):
        yield pos_km[:, k, :], valid[:, k]


def _run_synthetic(
    motion: LinearMotion,
    n_steps: int,
    step_s: float,
    threshold_km: float,
    min_rel_speed_kms: float,
    valid: np.ndarray | None = None,
) -> list[RefinedState]:
    pos = motion.sample(n_steps, step_s)
    if valid is None:
        valid = np.ones(pos.shape[:2], dtype=bool)
    pos = np.where(valid[..., None], pos, np.nan)
    i, j, k = scan_local_minima(_steps(pos, valid), len(pos), threshold_km + 20.0 * step_s)
    horizon_s = (n_steps - 1) * step_s

    def refine_fn(ii: int, jj: int, t: float) -> RefinedState | None:
        return refine_pair(motion.state, ii, jj, t, horizon_s, step_s)

    return refine_and_filter(i, j, k, step_s, refine_fn, threshold_km, min_rel_speed_kms)


def three_objects(miss_km: float = 3.0) -> LinearMotion:
    """A (+x, 7 km/s) and B (-x, 8 km/s, offset ``miss_km`` in y) meet at t = 50 s.

    C is a slow object 1000 km away and never comes close.
    """
    return LinearMotion(
        r0_km=[[-350.0, 0.0, 0.0], [400.0, miss_km, 0.0], [0.0, 1000.0, 0.0]],
        v_kms=[[7.0, 0.0, 0.0], [-8.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    )


def test_three_objects_known_event() -> None:
    events = _run_synthetic(three_objects(3.0), 101, 1.0, threshold_km=5.0, min_rel_speed_kms=0.05)
    assert len(events) == 1
    ev = events[0]
    assert (ev.i, ev.j) == (0, 1)
    assert ev.tca_offset_s == pytest.approx(50.0, abs=1e-3)
    assert ev.miss_km == pytest.approx(3.0, abs=1e-6)
    assert ev.rel_speed_kms == pytest.approx(15.0, abs=1e-9)
    assert np.allclose(ev.rel_pos_km, [0.0, 3.0, 0.0])


def three_objects_tca(tca_s: float, miss_km: float) -> LinearMotion:
    """Like ``three_objects`` but with the A/B closest approach at ``tca_s``."""
    return LinearMotion(
        r0_km=[[-7.0 * tca_s, 0.0, 0.0], [8.0 * tca_s, miss_km, 0.0], [0.0, 1000.0, 0.0]],
        v_kms=[[7.0, 0.0, 0.0], [-8.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    )


@pytest.mark.parametrize("tca_s", [50.5, 50.37, 12.81])
def test_off_sample_tca_refined_exactly_and_not_duplicated(tca_s: float) -> None:
    motion = three_objects_tca(tca_s, 2.5)
    events = _run_synthetic(motion, 101, 1.0, threshold_km=5.0, min_rel_speed_kms=0.05)
    events = dedupe_events(events, 1.0)
    assert len(events) == 1
    assert events[0].tca_offset_s == pytest.approx(tca_s, abs=1e-3)
    assert events[0].miss_km == pytest.approx(2.5, abs=1e-6)


def test_event_beyond_threshold_is_rejected() -> None:
    events = _run_synthetic(three_objects(6.0), 101, 1.0, threshold_km=5.0, min_rel_speed_kms=0.05)
    assert events == []


def test_slow_pair_removed_by_speed_filter() -> None:
    motion = LinearMotion(
        r0_km=[[0.0, 0.0, 0.0], [-0.05, 1.0, 0.0]],
        v_kms=[[0.0, 0.0, 0.0], [0.001, 0.0, 0.0]],
    )
    assert _run_synthetic(motion, 101, 1.0, threshold_km=5.0, min_rel_speed_kms=0.05) == []
    kept = _run_synthetic(motion, 101, 1.0, threshold_km=5.0, min_rel_speed_kms=0.0)
    assert len(kept) == 1
    assert kept[0].tca_offset_s == pytest.approx(50.0)
    assert kept[0].miss_km == pytest.approx(1.0)


def test_invalid_steps_do_not_crash_or_produce_candidates() -> None:
    motion = three_objects(3.0)
    n_steps = 101
    valid = np.ones((3, n_steps), dtype=bool)
    valid[1, 45:56] = False  # B invalid around the encounter

    pos = np.where(valid[..., None], motion.sample(n_steps, 1.0), np.nan)
    i, j, k = scan_local_minima(_steps(pos, valid), 3, 25.0)
    involves_b = (i == 1) | (j == 1)
    assert not np.any(involves_b & (k >= 45) & (k <= 55))


def test_minima_at_grid_edges_use_infinite_neighbors() -> None:
    # Pair 0-1 recedes from t = 0 (minimum at k = 0);
    # pair 0-2 approaches until the end (minimum at the last step).
    motion = LinearMotion(
        r0_km=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 30.0, 0.0]],
        v_kms=[[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, -0.2, 0.0]],
    )
    n_steps = 11
    pos = motion.sample(n_steps, 1.0)
    valid = np.ones((3, n_steps), dtype=bool)
    i, j, k = scan_local_minima(_steps(pos, valid), 3, 100.0)
    rows = set(zip(i.tolist(), j.tolist(), k.tolist()))
    assert (0, 1, 0) in rows
    assert (0, 2, n_steps - 1) in rows


def test_scan_output_ordering_and_uniqueness() -> None:
    rng = np.random.default_rng(0)
    n, n_steps = 12, 40
    motion = LinearMotion(rng.uniform(-50, 50, (n, 3)), rng.uniform(-3, 3, (n, 3)))
    pos = motion.sample(n_steps, 1.0)
    valid = np.ones((n, n_steps), dtype=bool)
    i, j, k = scan_local_minima(_steps(pos, valid), n, 1e9)
    assert len(i) > 0
    assert np.all(i < j)
    assert len(set(zip(i.tolist(), j.tolist(), k.tolist()))) == len(i)


def test_pair_distances_invalid_is_inf() -> None:
    pos = np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [np.nan, 0.0, 0.0]])
    valid = np.array([True, True, False])
    d = pair_distances(pos, valid)
    assert d[0] == pytest.approx(5.0)
    assert np.isinf(d[1]) and np.isinf(d[2])


def test_brute_force_runs_on_fixture() -> None:
    df, sats = build_satrecs(load_catalog([FIXTURE]))
    start = df["EPOCH"].max().to_pydatetime().replace(microsecond=0)
    grid = TimeGrid.from_horizon(start, horizon_s=600.0, step_s=1.0)
    assert start.tzinfo == timezone.utc
    events = brute_force_events(sats, grid, threshold_km=500.0, min_rel_speed_kms=0.05)
    assert len(events) > 0
    for ev in events:
        assert ev.i < ev.j
        assert ev.miss_km <= 500.0
        assert ev.rel_speed_kms >= 0.05
        assert 0.0 <= ev.tca_offset_s <= grid.last_offset_s
    # Deduplicated: no two events of the same pair within one step of each other.
    assert dedupe_events(events, grid.step_s) == events
