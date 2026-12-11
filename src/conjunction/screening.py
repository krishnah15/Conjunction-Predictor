"""KD-tree conjunction screening and chunk-safe sampled local minima (spec 5.2 - 5.4).

This module is free of SGP4: it works on position/velocity arrays only, so it
can be tested with synthetic motion. Units: km, km/s, seconds.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from conjunction.filters import AP_PAD_KM, ap_compatible

#: Row layout of screening output: global object indices (i < j), block-local
#: step index, and sampled distance in km.
MINIMA_DTYPE = np.dtype(
    [("i", np.int64), ("j", np.int64), ("k_local", np.int64), ("dist_km", np.float64)]
)


@dataclass(frozen=True)
class ScreenParams:
    """Screening configuration (spec Section 5.1).

    Attributes:
        threshold_km: Conjunction threshold d, km.
        step_s: Grid step, s.
        v_max_kms: Upper bound on relative speed of any two Earth-orbiting objects, km/s.
        a_rel_max_kms2: Upper bound on relative acceleration, km/s^2.
        pad_km: Safety margin, km.
        min_rel_speed_kms: Co-orbit filter; pairs slower than this are dropped (0 disables).
        ap_pad_km: Margin of the apogee/perigee pair filter, km.
    """

    threshold_km: float
    step_s: float
    v_max_kms: float = 20.0
    a_rel_max_kms2: float = 0.02
    pad_km: float = 2.0
    min_rel_speed_kms: float = 0.05
    ap_pad_km: float = AP_PAD_KM

    def __post_init__(self) -> None:
        if not self.threshold_km > 0:
            raise ValueError(f"threshold_km must be > 0, got {self.threshold_km}")
        if not self.step_s > 0:
            raise ValueError(f"step_s must be > 0, got {self.step_s}")
        if self.min_rel_speed_kms < 0:
            raise ValueError("min_rel_speed_kms must be >= 0")
        if self.ap_pad_km < 0:
            raise ValueError("ap_pad_km must be >= 0")

    @property
    def h_s(self) -> float:
        """Half step h = step_s / 2, in seconds (max distance from any time to a sample)."""
        return self.step_s / 2.0

    @property
    def screening_radius_km(self) -> float:
        """Global KD-tree radius R = d + V_MAX*h + 0.5*A_REL_MAX*h^2 + PAD (km)."""
        return float(self.pair_bound_km(self.v_max_kms))

    def pair_bound_km(self, v_rel_kms: np.ndarray | float) -> np.ndarray | float:
        """Pair-specific bound d + |v_rel|*h + 0.5*A_REL_MAX*h^2 + PAD (km)."""
        h = self.h_s
        return (
            self.threshold_km
            + np.abs(v_rel_kms) * h
            + 0.5 * self.a_rel_max_kms2 * h * h
            + self.pad_km
        )


def _empty_candidates() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    e_i = np.empty(0, dtype=np.int64)
    e_f = np.empty(0, dtype=np.float64)
    return e_i, e_i.copy(), e_f, e_f.copy()


def candidates_at_step(
    pos_k: np.ndarray,
    vel_k: np.ndarray,
    valid_k: np.ndarray,
    params: ScreenParams,
    slow_keys: list[np.ndarray] | None = None,
    ap_radii: tuple[np.ndarray, np.ndarray] | None = None,
    ap_rejected: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Candidate pairs at one step (spec Section 5.3).

    Args:
        pos_k: Positions (N, 3), km. Invalid rows may hold NaN; they are never used.
        vel_k: Velocities (N, 3), km/s.
        valid_k: Validity mask (N,).
        params: Screening parameters.
        slow_keys: If given, receives an int64 array of pair keys ``i * N + j``
            for pairs inside their bound but removed by the co-orbit speed
            filter, so callers can report them instead of dropping them silently.
        ap_radii: Optional ``(perigee_km, apogee_km)`` per object (global
            index). If given, KD-tree pairs whose radial shells are more than
            ``threshold_km + ap_pad_km`` apart are dropped (``filters.ap_compatible``).
        ap_rejected: If given, receives the number of pairs the AP filter dropped.

    Returns:
        ``(i, j, dist_km, vrel_kms)`` with global indices ``i < j``, sorted by
        ``(i, j)``, keeping only pairs that pass the AP filter (if enabled),
        lie within their pair-specific bound and are at or above the
        co-orbit relative-speed limit.
    """
    idx = np.flatnonzero(valid_k)
    if idx.size < 2:
        return _empty_candidates()

    tree = cKDTree(pos_k[idx])  # only valid (finite) positions enter the tree
    local = tree.query_pairs(r=params.screening_radius_km, output_type="ndarray")
    if local.size == 0:
        return _empty_candidates()

    # idx is increasing and local i < j, so global i < j as well.
    gi = idx[local[:, 0]]
    gj = idx[local[:, 1]]
    if ap_radii is not None:
        ok = ap_compatible(
            gi, gj, ap_radii[0], ap_radii[1], params.threshold_km, params.ap_pad_km
        )
        if ap_rejected is not None:
            ap_rejected.append(int(ok.size - np.count_nonzero(ok)))
        gi, gj = gi[ok], gj[ok]
    dist_km = np.linalg.norm(pos_k[gj] - pos_k[gi], axis=1)
    vrel_kms = np.linalg.norm(vel_k[gj] - vel_k[gi], axis=1)

    in_bound = dist_km <= params.pair_bound_km(vrel_kms)
    fast = vrel_kms >= params.min_rel_speed_kms
    if slow_keys is not None:
        slow = in_bound & ~fast
        slow_keys.append(gi[slow] * np.int64(len(valid_k)) + gj[slow])
    keep = in_bound & fast
    gi, gj, dist_km, vrel_kms = gi[keep], gj[keep], dist_km[keep], vrel_kms[keep]

    order = np.lexsort((gj, gi))
    return gi[order], gj[order], dist_km[order], vrel_kms[order]


def screen_block(
    pos: np.ndarray,
    vel: np.ndarray,
    valid: np.ndarray,
    params: ScreenParams,
    own_lo: int,
    own_hi: int,
    slow_keys: list[np.ndarray] | None = None,
    ap_radii: tuple[np.ndarray, np.ndarray] | None = None,
    ap_rejected: list[int] | None = None,
) -> np.ndarray:
    """Sampled local minima at the block's owned steps (spec Section 5.4).

    The caller passes arrays for the block *including* halo steps (one before
    and one after the owned range, except at the global start/end). A pair has
    a minimum at step k if ``d[k] < d[k-1]`` and ``d[k] <= d[k+1]``, where a
    neighbor absent from the candidate list counts as +inf.

    Args:
        pos, vel: Shape (N, T, 3), km and km/s.
        valid: Shape (N, T).
        params: Screening parameters.
        own_lo, own_hi: Owned local steps ``[own_lo, own_hi)``.
        slow_keys: Optional collector for co-orbit-filtered pair keys at owned
            steps (see ``candidates_at_step``).
        ap_radii: Optional per-object ``(perigee_km, apogee_km)`` for the AP filter.
        ap_rejected: Optional collector of AP-filtered pair counts at owned steps.

    Returns:
        Structured array (``MINIMA_DTYPE``) of minima at owned steps, sorted by
        ``(i, j, k_local)``; ``k_local`` is relative to the block start.
    """
    n_obj, n_t = valid.shape
    if not 0 <= own_lo <= own_hi <= n_t:
        raise ValueError(f"owned range [{own_lo}, {own_hi}) outside block of {n_t} steps")
    if own_lo == own_hi:
        return np.empty(0, dtype=MINIMA_DTYPE)

    # Steps whose candidates are needed: owned steps plus one neighbor each side.
    t_lo, t_hi = max(own_lo - 1, 0), min(own_hi + 1, n_t)
    parts_i, parts_j, parts_k, parts_d = [], [], [], []
    for t in range(t_lo, t_hi):
        owned = own_lo <= t < own_hi
        ci, cj, cd, _ = candidates_at_step(
            pos[:, t, :], vel[:, t, :], valid[:, t], params,
            slow_keys=slow_keys if owned else None,
            ap_radii=ap_radii,
            ap_rejected=ap_rejected if owned else None,
        )
        parts_i.append(ci)
        parts_j.append(cj)
        parts_d.append(cd)
        parts_k.append(np.full(ci.size, t, dtype=np.int64))

    i = np.concatenate(parts_i)
    if i.size == 0:
        return np.empty(0, dtype=MINIMA_DTYPE)
    j = np.concatenate(parts_j)
    k = np.concatenate(parts_k)
    d = np.concatenate(parts_d)

    key = i * np.int64(n_obj) + j
    order = np.lexsort((k, key))
    key, i, j, k, d = key[order], i[order], j[order], k[order], d[order]

    inf = np.array([np.inf])
    same_prev = np.concatenate([[False], (key[1:] == key[:-1]) & (k[1:] - k[:-1] == 1)])
    same_next = np.concatenate([(key[1:] == key[:-1]) & (k[1:] - k[:-1] == 1), [False]])
    d_prev = np.where(same_prev, np.concatenate([inf, d[:-1]]), np.inf)
    d_next = np.where(same_next, np.concatenate([d[1:], inf]), np.inf)

    is_min = (d < d_prev) & (d <= d_next) & (k >= own_lo) & (k < own_hi)

    out = np.empty(int(is_min.sum()), dtype=MINIMA_DTYPE)
    out["i"], out["j"], out["k_local"], out["dist_km"] = i[is_min], j[is_min], k[is_min], d[is_min]
    return out


def linear_prefilter_mask(
    rho_km: np.ndarray,
    vrel_kms: np.ndarray,
    tau_lo_s: np.ndarray,
    tau_hi_s: np.ndarray,
    params: ScreenParams,
) -> np.ndarray:
    """Which candidates can still have a miss <= d inside their refinement window.

    For a candidate at sample time t_k with relative position ``rho`` and
    relative velocity ``v``, and any offset ``tau`` in the window
    ``[tau_lo, tau_hi]`` (seconds, ``tau_lo <= 0 <= tau_hi``):

        |rho(t_k + tau)| >= |rho + v*tau| - 0.5 * A_REL_MAX * tau^2

    (Taylor expansion with the spec's relative-acceleration bound). The
    minimum of ``|rho + v*tau|`` over the window is at the clipped linear
    closest-approach time. If even that lower bound exceeds
    ``d + PAD_KM``, no point of the window is within ``d``, so refinement
    could only return ``miss > d`` and the candidate can be skipped without
    changing the events.

    Args:
        rho_km, vrel_kms: Relative position and velocity (M, 3) at the sample.
        tau_lo_s, tau_hi_s: Window bounds relative to the sample, (M,), seconds.
        params: Screening parameters (threshold, A_REL_MAX, PAD).

    Returns:
        Boolean mask (M,): True = refine, False = provably no event in the window.
    """
    vv = np.einsum("ij,ij->i", vrel_kms, vrel_kms)
    rv = np.einsum("ij,ij->i", rho_km, vrel_kms)
    moving = vv > 0.0
    tau = np.where(moving, -rv / np.where(moving, vv, 1.0), 0.0)
    tau = np.clip(tau, tau_lo_s, tau_hi_s)
    lin_min_km = np.linalg.norm(rho_km + vrel_kms * tau[:, None], axis=1)
    tau_max = np.maximum(np.abs(tau_lo_s), np.abs(tau_hi_s))
    lower_km = lin_min_km - 0.5 * params.a_rel_max_kms2 * tau_max**2
    return lower_km <= params.threshold_km + params.pad_km


@dataclass(frozen=True)
class BlockRange:
    """One time block with halo.

    Attributes:
        k0, k1: Global steps to propagate, ``[k0, k1)`` (includes halo).
        own_lo, own_hi: Owned steps relative to ``k0``.
    """

    k0: int
    k1: int
    own_lo: int
    own_hi: int


def block_ranges(n_steps: int, own_steps: int) -> Iterator[BlockRange]:
    """Split ``[0, n_steps)`` into owned blocks of ``own_steps`` with one halo step per side.

    No halo is added beyond the global start or end; there the missing neighbor
    counts as +inf in ``screen_block``.
    """
    if own_steps < 1:
        raise ValueError(f"own_steps must be >= 1, got {own_steps}")
    for a in range(0, n_steps, own_steps):
        b = min(a + own_steps, n_steps)
        k0 = max(a - 1, 0)
        k1 = min(b + 1, n_steps)
        yield BlockRange(k0=k0, k1=k1, own_lo=a - k0, own_hi=b - k0)
