"""Brute-force O(N^2) conjunction oracle, used to validate the fast pipeline.

Deliberately simple and independent of the KD-tree screening: at every step it
computes *all* pairwise distances, flags sampled local minima within a loose
radius, and refines each with the shared refinement function. Intended for
N up to about 500 objects, a 1 s step and a 1-2 hour horizon.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence

import numpy as np
from scipy.spatial.distance import pdist
from sgp4.api import Satrec, SatrecArray

from conjunction.filters import dedupe_events
from conjunction.propagate import block_steps_for_budget, propagate_block
from conjunction.refine import RefinedState, RefineFn, refine_pair, satrec_state_fn
from conjunction.timegrid import TimeGrid

V_MAX_KMS = 20.0


def pair_distances(pos_km: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Condensed all-pairs distances (km) at one step; pairs with an invalid object are +inf.

    Args:
        pos_km: Positions, shape (N, 3).
        valid: Validity mask, shape (N,).

    Returns:
        Array of length N*(N-1)/2 in ``np.triu_indices(N, 1)`` order.
    """
    clean = np.where(valid[:, None], pos_km, np.nan)
    dist_km = pdist(clean)
    dist_km[~np.isfinite(dist_km)] = np.inf
    return dist_km


def scan_local_minima(
    steps: Iterable[tuple[np.ndarray, np.ndarray]],
    n_objects: int,
    flag_radius_km: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find sampled local minima of every pair's distance over a stream of steps.

    A pair is flagged at step ``k`` when ``d[k] < d[k-1]``, ``d[k] <= d[k+1]``
    and ``d[k] <= flag_radius_km``. Missing neighbors (before the first or after
    the last step) and pairs with an invalid object count as +inf. Only a
    rolling window of three steps is kept in memory.

    Args:
        steps: Iterable of ``(pos_km (N, 3), valid (N,))`` for k = 0, 1, 2, ...
        n_objects: N.
        flag_radius_km: Loose screening radius applied to ``d[k]``.

    Returns:
        ``(i, j, k)`` int64 arrays with ``i < j``, sorted by ``(k, i, j)``.
    """
    iu, ju = np.triu_indices(n_objects, k=1)
    n_pairs = len(iu)
    found: list[tuple[np.ndarray, int]] = []

    def check(prev: np.ndarray, cur: np.ndarray, nxt: np.ndarray, k: int) -> None:
        hit = (cur < prev) & (cur <= nxt) & (cur <= flag_radius_km)
        idx = np.flatnonzero(hit)
        if idx.size:
            found.append((idx, k))

    inf = np.full(n_pairs, np.inf)
    prev, cur = inf, None
    k = -1
    for k, (pos_km, valid) in enumerate(steps):
        nxt = pair_distances(pos_km, valid)
        if cur is not None:
            check(prev, cur, nxt, k - 1)
            prev = cur
        cur = nxt
    if cur is not None:
        check(prev, cur, inf, k)

    if not found:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty.copy(), empty.copy()
    pair_idx = np.concatenate([idx for idx, _ in found])
    ks = np.concatenate([np.full(len(idx), kk, dtype=np.int64) for idx, kk in found])
    return iu[pair_idx].astype(np.int64), ju[pair_idx].astype(np.int64), ks


def iter_satrec_steps(
    satrecs: Sequence[Satrec], grid: TimeGrid, block_steps: int | None = None
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(pos_km (N, 3), valid (N,))`` for every grid step, propagating in blocks."""
    sat_array = SatrecArray(list(satrecs))
    if block_steps is None:
        block_steps = block_steps_for_budget(len(satrecs))
    for k0 in range(0, grid.n_steps, block_steps):
        k1 = min(k0 + block_steps, grid.n_steps)
        pos_km, _, valid = propagate_block(sat_array, grid, k0, k1)
        for t in range(k1 - k0):
            yield pos_km[:, t, :], valid[:, t]


def refine_and_filter(
    i: np.ndarray,
    j: np.ndarray,
    k: np.ndarray,
    step_s: float,
    refine_fn: RefineFn,
    threshold_km: float,
    min_rel_speed_kms: float,
) -> list[RefinedState]:
    """Refine each flagged ``(i, j, k)`` and keep events within threshold and speed limits."""
    events: list[RefinedState] = []
    for ii, jj, kk in zip(i.tolist(), j.tolist(), k.tolist()):
        state = refine_fn(ii, jj, kk * step_s)
        if state is None:
            continue
        if state.miss_km <= threshold_km and state.rel_speed_kms >= min_rel_speed_kms:
            events.append(state)
    return events


def brute_force_events(
    satrecs: Sequence[Satrec],
    grid: TimeGrid,
    threshold_km: float,
    min_rel_speed_kms: float,
    v_max_kms: float = V_MAX_KMS,
) -> list[RefinedState]:
    """All conjunctions among ``satrecs`` on ``grid`` by exhaustive pairwise search.

    Flags sampled local minima with ``d <= threshold_km + v_max_kms * step_s``
    (intentionally looser and simpler than the production bound), refines each
    with the shared ``refine_pair``, keeps ``miss_km <= threshold_km`` and
    ``rel_speed_kms >= min_rel_speed_kms``, and merges same-pair duplicates.

    Returns:
        Refined events sorted by ``(i, j, tca_offset_s)``. Convert to
        ``Encounter`` with ``refine.make_encounter`` when catalog data is needed.
    """
    flag_radius_km = threshold_km + v_max_kms * grid.step_s
    i, j, k = scan_local_minima(iter_satrec_steps(satrecs, grid), len(satrecs), flag_radius_km)
    state_fn = satrec_state_fn(satrecs, grid)
    horizon_s = grid.last_offset_s

    def refine_fn(ii: int, jj: int, t_center_s: float) -> RefinedState | None:
        return refine_pair(state_fn, ii, jj, t_center_s, horizon_s, grid.step_s)

    events = refine_and_filter(i, j, k, grid.step_s, refine_fn, threshold_km, min_rel_speed_kms)
    return dedupe_events(events, grid.step_s)
