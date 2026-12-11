"""Tests for KD-tree screening with synthetic straight-line motion (no SGP4)."""

from __future__ import annotations

import numpy as np
import pytest

from conjunction.screening import (
    MINIMA_DTYPE,
    BlockRange,
    ScreenParams,
    block_ranges,
    candidates_at_step,
    screen_block,
)

THRESHOLD_KM = 5.0


# ----------------------------------------------------------------- helpers


def sample_linear(
    r_tca_km: np.ndarray, v_kms: np.ndarray, tca_s: np.ndarray, n_steps: int, step_s: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Objects with ``r(t) = r_tca + v * (t - tca)``; returns pos, vel (N, T, 3) and valid (N, T)."""
    r_tca_km = np.asarray(r_tca_km, dtype=np.float64)
    v_kms = np.asarray(v_kms, dtype=np.float64)
    tca_s = np.broadcast_to(np.asarray(tca_s, dtype=np.float64), (len(r_tca_km),))
    t = np.arange(n_steps) * step_s
    dt = t[None, :] - tca_s[:, None]
    pos = r_tca_km[:, None, :] + v_kms[:, None, :] * dt[..., None]
    vel = np.broadcast_to(v_kms[:, None, :], pos.shape).copy()
    return pos, vel, np.ones((len(r_tca_km), n_steps), dtype=bool)


def screen_all(
    pos: np.ndarray, vel: np.ndarray, valid: np.ndarray, params: ScreenParams, own_steps: int
) -> list[tuple[int, int, int]]:
    """Run screen_block over halo blocks; return (i, j, k_global) rows in output order."""
    rows: list[tuple[int, int, int]] = []
    for br in block_ranges(valid.shape[1], own_steps):
        out = screen_block(
            pos[:, br.k0 : br.k1], vel[:, br.k0 : br.k1], valid[:, br.k0 : br.k1],
            params, br.own_lo, br.own_hi,
        )
        rows.extend(zip(out["i"].tolist(), out["j"].tolist(), (out["k_local"] + br.k0).tolist()))
    return rows


def head_on_pair(miss_km: float, tca_s: float, n_steps: int, step_s: float):
    """Spec scenario: A at origin at TCA moving +x at 7 km/s; B moving -x at 8 km/s,
    offset ``miss_km`` in y."""
    return sample_linear(
        r_tca_km=[[0.0, 0.0, 0.0], [0.0, miss_km, 0.0]],
        v_kms=[[7.0, 0.0, 0.0], [-8.0, 0.0, 0.0]],
        tca_s=tca_s,
        n_steps=n_steps,
        step_s=step_s,
    )


# --------------------------------------------------------------- parameters


def test_screen_params_formulas() -> None:
    p = ScreenParams(threshold_km=5.0, step_s=10.0)
    assert p.h_s == 5.0
    assert p.screening_radius_km == pytest.approx(5.0 + 20.0 * 5.0 + 0.5 * 0.02 * 25.0 + 2.0)
    assert p.pair_bound_km(15.0) == pytest.approx(5.0 + 15.0 * 5.0 + 0.25 + 2.0)
    assert p.pair_bound_km(-3.0) == p.pair_bound_km(3.0)
    assert np.allclose(p.pair_bound_km(np.array([0.0, 20.0])), [7.25, p.screening_radius_km])


@pytest.mark.parametrize("kwargs", [{"threshold_km": 0.0}, {"step_s": 0.0}, {"min_rel_speed_kms": -1}])
def test_screen_params_validation(kwargs) -> None:
    base = {"threshold_km": 5.0, "step_s": 10.0}
    with pytest.raises(ValueError):
        ScreenParams(**{**base, **kwargs})


# ------------------------------------------------------------ known encounter


@pytest.mark.parametrize("step_s", [1.0, 10.0, 30.0])
def test_head_on_midway_between_samples_is_found(step_s: float) -> None:
    n_steps = 21
    tca_s = 10.5 * step_s  # exactly midway between samples 10 and 11 (worst case)
    pos, vel, valid = head_on_pair(THRESHOLD_KM - 0.01, tca_s, n_steps, step_s)
    params = ScreenParams(threshold_km=THRESHOLD_KM, step_s=step_s)

    rows = screen_all(pos, vel, valid, params, n_steps)

    assert len(rows) == 1
    i, j, k = rows[0]
    assert (i, j) == (0, 1)
    assert abs(k * step_s - tca_s) <= step_s  # TCA inside the refinement window


def test_head_on_beyond_threshold_superset_of_truth() -> None:
    """Miss = threshold + 5: not a true event. Screening may still report it;
    only the superset property (found >= true) is required."""
    step_s, n_steps = 10.0, 21
    pos, vel, valid = head_on_pair(THRESHOLD_KM + 5.0, 10.5 * step_s, n_steps, step_s)
    rows = screen_all(pos, vel, valid, ScreenParams(THRESHOLD_KM, step_s), n_steps)
    true_set: set[tuple[int, int]] = set()
    assert {(i, j) for i, j, _ in rows} >= true_set


@pytest.mark.parametrize("step_s", [5.0, 10.0, 20.0, 30.0])
def test_random_encounters_never_missed(step_s: float) -> None:
    """Many isolated pairs with random geometry: every true event (miss <= d,
    |v_rel| >= min speed, TCA inside the grid) is reported within one step of TCA."""
    rng = np.random.default_rng(int(step_s))
    n_pairs, n_steps = 300, 41
    horizon_s = (n_steps - 1) * step_s
    params = ScreenParams(threshold_km=THRESHOLD_KM, step_s=step_s)

    centers = np.zeros((n_pairs, 3))
    centers[:, 0] = np.arange(n_pairs) * 1.0e6  # pairs far apart from each other
    v_a = rng.uniform(-7.5, 7.5, (n_pairs, 3))
    dv_dir = rng.normal(size=(n_pairs, 3))
    dv_dir /= np.linalg.norm(dv_dir, axis=1, keepdims=True)
    dv_kms = dv_dir * rng.uniform(0.06, 19.5, (n_pairs, 1))
    normal = np.cross(dv_dir, rng.normal(size=(n_pairs, 3)))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    miss_km = rng.uniform(0.0, 1.5 * THRESHOLD_KM, n_pairs)
    # Half the TCAs exactly midway between samples (worst case), half random.
    tca_s = rng.uniform(0.0, horizon_s, n_pairs)
    tca_s[::2] = (rng.integers(0, n_steps - 1, n_pairs)[::2] + 0.5) * step_s

    r_tca = np.empty((2 * n_pairs, 3))
    r_tca[0::2] = centers
    r_tca[1::2] = centers + normal * miss_km[:, None]
    v = np.empty((2 * n_pairs, 3))
    v[0::2] = v_a
    v[1::2] = v_a + dv_kms
    pos, vel, valid = sample_linear(r_tca, v, np.repeat(tca_s, 2), n_steps, step_s)

    rows = screen_all(pos, vel, valid, params, own_steps=7)
    found: dict[tuple[int, int], list[int]] = {}
    for i, j, k in rows:
        found.setdefault((i, j), []).append(k)

    n_true = 0
    for p in range(n_pairs):
        if miss_km[p] <= THRESHOLD_KM:
            n_true += 1
            ks = found.get((2 * p, 2 * p + 1), [])
            assert any(abs(k * step_s - tca_s[p]) <= step_s for k in ks), (
                f"missed pair {p}: miss={miss_km[p]:.3f} tca={tca_s[p]:.2f} found k={ks}"
            )
    assert n_true > 50


# ------------------------------------------------------------ co-orbit filter


def test_slow_co_moving_pair_excluded_unless_filter_disabled() -> None:
    step_s, n_steps = 10.0, 11
    # 1 km apart, relative speed 0.001 km/s (separating slowly: minimum at k = 0).
    pos, vel, valid = sample_linear(
        r_tca_km=[[7000.0, 0.0, 0.0], [7001.0, 0.0, 0.0]],
        v_kms=[[0.0, 7.5, 0.0], [0.001, 7.5, 0.0]],
        tca_s=0.0,
        n_steps=n_steps,
        step_s=step_s,
    )
    default = ScreenParams(threshold_km=THRESHOLD_KM, step_s=step_s)
    assert screen_all(pos, vel, valid, default, n_steps) == []
    ci, *_ = candidates_at_step(pos[:, 0], vel[:, 0], valid[:, 0], default)
    assert ci.size == 0

    no_filter = ScreenParams(threshold_km=THRESHOLD_KM, step_s=step_s, min_rel_speed_kms=0.0)
    assert screen_all(pos, vel, valid, no_filter, n_steps) == [(0, 1, 0)]
    ci, cj, cd, cv = candidates_at_step(pos[:, 0], vel[:, 0], valid[:, 0], no_filter)
    assert (ci.tolist(), cj.tolist()) == ([0], [1])
    assert cd[0] == pytest.approx(1.0) and cv[0] == pytest.approx(0.001)


def test_slow_pairs_are_reported_not_silently_dropped() -> None:
    step_s, n_steps = 10.0, 11
    pos, vel, valid = sample_linear(
        r_tca_km=[[7000.0, 0.0, 0.0], [7001.0, 0.0, 0.0], [9000.0, 0.0, 0.0]],
        v_kms=[[0.0, 7.5, 0.0], [0.001, 7.5, 0.0], [0.0, -7.0, 0.0]],
        tca_s=0.0,
        n_steps=n_steps,
        step_s=step_s,
    )
    params = ScreenParams(threshold_km=THRESHOLD_KM, step_s=step_s)
    slow: list[np.ndarray] = []
    out = screen_block(pos, vel, valid, params, 1, 10, slow_keys=slow)
    assert out.size == 0
    keys = np.concatenate(slow)
    assert len(keys) == 9  # one entry per owned step (1..9)
    assert set(keys.tolist()) == {0 * 3 + 1}  # only pair (0, 1)


# --------------------------------------------------------------- invalid data


def test_nan_rows_do_not_crash_and_never_produce_candidates() -> None:
    step_s, n_steps = 10.0, 21
    pos, vel, valid = head_on_pair(1.0, 10.0 * step_s, n_steps, step_s)
    bad = slice(8, 13)  # object 1 invalid around the encounter
    valid[1, bad] = False
    pos[1, bad] = np.nan
    vel[1, bad] = np.nan
    params = ScreenParams(threshold_km=THRESHOLD_KM, step_s=step_s)

    for t in range(n_steps):
        ci, cj, cd, cv = candidates_at_step(pos[:, t], vel[:, t], valid[:, t], params)
        assert np.isfinite(cd).all() and np.isfinite(cv).all()
        if not valid[1, t]:
            assert 1 not in set(ci.tolist()) | set(cj.tolist())
            assert ci.size == 0
    rows = screen_all(pos, vel, valid, params, 7)
    assert all(not (8 <= k < 13) for _, _, k in rows)


def test_fewer_than_two_valid_objects_returns_typed_empties() -> None:
    params = ScreenParams(threshold_km=THRESHOLD_KM, step_s=10.0)
    pos = np.array([[0.0, 0.0, 0.0], [np.nan, np.nan, np.nan]])
    out = candidates_at_step(pos, np.zeros((2, 3)), np.array([True, False]), params)
    assert [a.dtype for a in out] == [np.int64, np.int64, np.float64, np.float64]
    assert all(a.size == 0 for a in out)
    empty = candidates_at_step(np.empty((0, 3)), np.empty((0, 3)), np.empty(0, bool), params)
    assert all(a.size == 0 for a in empty)


# ----------------------------------------------------------- chunk invariance


def _busy_scene(step_s: float, n_steps: int):
    """Random cluster with many encounters, plus events exactly at steps 6 and 7
    (the last owned step of block 0 and first owned step of block 1 for size 7).

    The boundary pairs are slow (1.0 km/s) so they stay candidates at
    the neighboring steps too: only then does a missing halo create a spurious
    minimum on the other side of the boundary.
    """
    rng = np.random.default_rng(42)
    n_rand = 40
    r_tca = rng.uniform(-150.0, 150.0, (n_rand, 3))
    v = rng.uniform(-6.0, 6.0, (n_rand, 3))
    tca = np.zeros(n_rand)
    far = np.array([5.0e5, 0.0, 0.0])
    boundary = [
        ([0.0, 0.0, 0.0], [0.5, 0.0, 0.0], 6 * step_s),
        ([0.0, 2.0, 0.0], [-0.5, 0.0, 0.0], 6 * step_s),
        ([0.0, 0.0, 1.0e3], [0.0, 0.5, 0.0], 7 * step_s),
        ([3.0, 0.0, 1.0e3], [0.0, -0.5, 0.0], 7 * step_s),
    ]
    r_b = np.array([b[0] for b in boundary]) + far
    v_b = np.array([b[1] for b in boundary])
    tca_b = np.array([b[2] for b in boundary])
    pos, vel, valid = sample_linear(
        np.vstack([r_tca, r_b]), np.vstack([v, v_b]), np.concatenate([tca, tca_b]), n_steps, step_s
    )
    return pos, vel, valid, n_rand


def test_chunk_invariance_and_boundary_events_found_once() -> None:
    step_s, n_steps = 10.0, 60
    pos, vel, valid, n_rand = _busy_scene(step_s, n_steps)
    params = ScreenParams(threshold_km=THRESHOLD_KM, step_s=step_s)

    results = {size: screen_all(pos, vel, valid, params, size) for size in (7, 50, n_steps)}
    for rows in results.values():
        assert len(rows) == len(set(rows)), "duplicate (i, j, k) rows"
    sets = {size: set(rows) for size, rows in results.items()}
    assert sets[7] == sets[50] == sets[n_steps]
    assert len(sets[n_steps]) > 10  # the scene is genuinely busy

    a, b, c, d = n_rand, n_rand + 1, n_rand + 2, n_rand + 3
    # Precondition: boundary pairs are candidates on both sides of their minimum.
    for (p, q), k_min in (((a, b), 6), ((c, d), 7)):
        for t in (k_min - 1, k_min, k_min + 1):
            ci, cj, *_ = candidates_at_step(pos[:, t], vel[:, t], valid[:, t], params)
            assert (p, q) in set(zip(ci.tolist(), cj.tolist())), (p, q, t)

    for size, rows in results.items():
        assert rows.count((a, b, 6)) == 1, size
        assert rows.count((c, d, 7)) == 1, size
        assert not any((i, j) == (a, b) and k != 6 for i, j, k in rows)
        assert not any((i, j) == (c, d) and k != 7 for i, j, k in rows)


def test_block_ranges_cover_each_step_once_with_halo() -> None:
    for n_steps, own in [(60, 7), (60, 50), (60, 60), (1, 5), (8, 1)]:
        owned: list[int] = []
        for br in block_ranges(n_steps, own):
            assert isinstance(br, BlockRange)
            assert 0 <= br.k0 < br.k1 <= n_steps
            g_lo, g_hi = br.k0 + br.own_lo, br.k0 + br.own_hi
            owned.extend(range(g_lo, g_hi))
            assert br.k0 == max(g_lo - 1, 0)
            assert br.k1 == min(g_hi + 1, n_steps)
        assert owned == list(range(n_steps))


# -------------------------------------------------------------- invariants


def test_output_invariants() -> None:
    step_s, n_steps = 10.0, 60
    pos, vel, valid, _ = _busy_scene(step_s, n_steps)
    params = ScreenParams(threshold_km=THRESHOLD_KM, step_s=step_s, min_rel_speed_kms=0.0)
    for br in block_ranges(n_steps, 7):
        out = screen_block(
            pos[:, br.k0 : br.k1], vel[:, br.k0 : br.k1], valid[:, br.k0 : br.k1],
            params, br.own_lo, br.own_hi,
        )
        assert out.dtype == MINIMA_DTYPE
        assert np.all(out["i"] < out["j"])  # also excludes self-pairs
        assert np.all((out["k_local"] >= br.own_lo) & (out["k_local"] < br.own_hi))
        keys = list(zip(out["i"].tolist(), out["j"].tolist(), out["k_local"].tolist()))
        assert len(keys) == len(set(keys))


def test_screen_block_rejects_bad_owned_range() -> None:
    params = ScreenParams(threshold_km=THRESHOLD_KM, step_s=10.0)
    pos, vel, valid = head_on_pair(1.0, 0.0, 5, 10.0)
    with pytest.raises(ValueError):
        screen_block(pos, vel, valid, params, 0, 6)
    assert screen_block(pos, vel, valid, params, 2, 2).size == 0
