"""Time-of-closest-approach refinement, RTN frame, and the Encounter record.

Implements spec Sections 5.5 (refinement) and 5.6 (RTN frame). Positions and
velocities are TEME, km and km/s; time offsets are seconds after the grid start.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sgp4.api import Satrec

from conjunction.filters import epoch_age_days
from conjunction.timegrid import TimeGrid

#: Earth equatorial radius (WGS-84), km. Altitudes are ``|r| - EARTH_RADIUS_KM``.
EARTH_RADIUS_KM = 6378.137

#: Bounded-minimizer absolute tolerance on the TCA, seconds (spec 5.5).
TCA_XATOL_S = 1e-3

#: Tolerance used to decide that a minimum sits on the horizon edge, seconds.
_EDGE_TOL_S = 10 * TCA_XATOL_S

#: State provider: ``state_fn(obj_index, t_offset_s) -> (r_km, v_kms)`` in TEME,
#: or ``None`` if the state is unavailable (propagation error or non-finite).
StateFn = Callable[[int, float], tuple[np.ndarray, np.ndarray] | None]


@dataclass(frozen=True)
class RefinedState:
    """States of pair ``(i, j)`` (``i < j``) at the refined TCA.

    Attributes:
        i, j: Global object indices, ``i < j``.
        tca_offset_s: TCA as seconds after the grid start.
        miss_km: Separation at TCA, km.
        rel_speed_kms: Relative speed ``|v_j - v_i|`` at TCA, km/s.
        r_i_km, v_i_kms: State of object ``i`` at TCA (TEME).
        r_j_km, v_j_kms: State of object ``j`` at TCA (TEME).
    """

    i: int
    j: int
    tca_offset_s: float
    miss_km: float
    rel_speed_kms: float
    r_i_km: np.ndarray
    v_i_kms: np.ndarray
    r_j_km: np.ndarray
    v_j_kms: np.ndarray

    @property
    def rel_pos_km(self) -> np.ndarray:
        """``r_j - r_i`` at TCA (TEME, km)."""
        return self.r_j_km - self.r_i_km


#: Refinement callable as used by scanners: ``(i, j, t_center_s) -> RefinedState | None``.
RefineFn = Callable[[int, int, float], RefinedState | None]


@dataclass(frozen=True)
class Encounter:
    """One predicted conjunction. Object A is the one with the smaller NORAD ID.

    Attributes:
        i, j: Global catalog indices of A and B.
        norad_a, norad_b: NORAD catalog numbers, ``norad_a < norad_b``.
        name_a, name_b: Object names.
        tca_offset_s: TCA in seconds after the grid start.
        tca_utc: TCA as a tz-aware UTC datetime.
        miss_km: Separation at TCA, km.
        rel_speed_kms: Relative speed at TCA, km/s.
        radial_km, intrack_km, crosstrack_km: ``r_B - r_A`` in A's RTN frame, km.
        alt_a_km, alt_b_km: ``|r| - EARTH_RADIUS_KM`` at TCA, km.
        epoch_age_a_days, epoch_age_b_days: ``|TCA - element epoch|``, days.
        pc: Illustrative collision probability, or None if not computed.
    """

    i: int
    j: int
    norad_a: int
    norad_b: int
    name_a: str
    name_b: str
    tca_offset_s: float
    tca_utc: datetime
    miss_km: float
    rel_speed_kms: float
    radial_km: float
    intrack_km: float
    crosstrack_km: float
    alt_a_km: float
    alt_b_km: float
    epoch_age_a_days: float
    epoch_age_b_days: float
    pc: float | None = None


class _StateUnavailable(Exception):
    """Raised inside the objective when a state cannot be computed."""


def satrec_state_fn(satrecs: Sequence[Satrec], grid: TimeGrid) -> StateFn:
    """Build a ``StateFn`` backed by scalar ``Satrec.sgp4`` calls at grid offsets."""

    def state(idx: int, t_offset_s: float) -> tuple[np.ndarray, np.ndarray] | None:
        jd, fr = grid.jd_fr_at_offsets(t_offset_s)
        err, r, v = satrecs[idx].sgp4(float(jd[0]), float(fr[0]))
        r_km = np.asarray(r, dtype=np.float64)
        v_kms = np.asarray(v, dtype=np.float64)
        if err != 0 or not (np.isfinite(r_km).all() and np.isfinite(v_kms).all()):
            return None
        return r_km, v_kms

    return state


def rtn_components(
    r_a_km: np.ndarray, v_a_kms: np.ndarray, rel_pos_km: np.ndarray
) -> tuple[float, float, float]:
    """Components of ``rel_pos_km`` in the RTN frame of primary ``(r_a, v_a)`` (spec 5.6).

    ``R = r/|r|``, ``N = (r x v)/|r x v|``, ``T = N x R``.

    Returns:
        ``(radial_km, intrack_km, crosstrack_km)``.
    """
    r_hat = r_a_km / np.linalg.norm(r_a_km)
    h = np.cross(r_a_km, v_a_kms)
    n_hat = h / np.linalg.norm(h)
    t_hat = np.cross(n_hat, r_hat)
    return (
        float(np.dot(rel_pos_km, r_hat)),
        float(np.dot(rel_pos_km, t_hat)),
        float(np.dot(rel_pos_km, n_hat)),
    )


def _pair_states(
    state_fn: StateFn, i: int, j: int, t_s: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sa = state_fn(i, t_s)
    sb = state_fn(j, t_s)
    if sa is None or sb is None:
        raise _StateUnavailable
    return sa[0], sa[1], sb[0], sb[1]


def _true_tca_outside_horizon(
    tca_s: float, rel_pos_km: np.ndarray, rel_vel_kms: np.ndarray, horizon_s: float
) -> bool:
    """True if a minimum found on a horizon edge is only the clipped edge of a TCA outside.

    Uses the linear-motion TCA estimate ``t* = tca - (rho . v_rel) / |v_rel|^2``.
    Only applies when ``tca_s`` lies within a small tolerance of 0 or ``horizon_s``.
    """
    at_start = tca_s <= _EDGE_TOL_S
    at_end = tca_s >= horizon_s - _EDGE_TOL_S
    if not (at_start or at_end):
        return False
    v2 = float(np.dot(rel_vel_kms, rel_vel_kms))
    if v2 == 0.0:
        return False
    t_star = tca_s - float(np.dot(rel_pos_km, rel_vel_kms)) / v2
    return (at_start and t_star < 0.0) or (at_end and t_star > horizon_s)


def refine_pair(
    state_fn: StateFn,
    i: int,
    j: int,
    t_center_s: float,
    horizon_s: float,
    step_s: float,
) -> RefinedState | None:
    """Refine the closest approach of objects ``i < j`` near ``t_center_s`` (spec 5.5).

    Minimizes ``|r_i(tau) - r_j(tau)|^2`` over ``[t_center_s - step_s,
    t_center_s + step_s]`` clipped to ``[0, horizon_s]`` with a bounded scalar
    minimizer (``xatol = 1e-3 s``).

    Returns ``None`` if any state evaluation fails, if ``t_center_s`` is
    outside ``[0, horizon_s]``, or if the minimum sits on a horizon edge while
    the pair is still closing beyond it (true TCA outside the horizon).
    """
    if i >= j:
        raise ValueError(f"expected i < j, got i={i}, j={j}")
    if not 0.0 <= t_center_s <= horizon_s:
        return None
    lo = max(t_center_s - step_s, 0.0)
    hi = min(t_center_s + step_s, horizon_s)

    def dist2(tau: float) -> float:
        r_i, _, r_j, _ = _pair_states(state_fn, i, j, tau)
        d = r_j - r_i
        return float(np.dot(d, d))

    try:
        if hi > lo:
            res = minimize_scalar(
                dist2, bounds=(lo, hi), method="bounded", options={"xatol": TCA_XATOL_S}
            )
            tca_s = float(res.x)
        else:
            tca_s = lo
        r_i, v_i, r_j, v_j = _pair_states(state_fn, i, j, tca_s)
    except _StateUnavailable:
        return None

    rel_pos = r_j - r_i
    rel_vel = v_j - v_i
    if _true_tca_outside_horizon(tca_s, rel_pos, rel_vel, horizon_s):
        return None

    return RefinedState(
        i=i,
        j=j,
        tca_offset_s=tca_s,
        miss_km=float(np.linalg.norm(rel_pos)),
        rel_speed_kms=float(np.linalg.norm(rel_vel)),
        r_i_km=r_i,
        v_i_kms=v_i,
        r_j_km=r_j,
        v_j_kms=v_j,
    )


def make_encounter(
    state: RefinedState,
    catalog_df: pd.DataFrame,
    satrecs: Sequence[Satrec],
    grid: TimeGrid,
    pc: float | None = None,
) -> Encounter:
    """Build an ``Encounter`` from a refined state, ordering the pair by NORAD ID.

    The primary A (RTN frame origin) is the object with the smaller NORAD ID.
    """
    norad_i = int(catalog_df["NORAD_CAT_ID"].iloc[state.i])
    norad_j = int(catalog_df["NORAD_CAT_ID"].iloc[state.j])
    if norad_i <= norad_j:
        a, b = state.i, state.j
        r_a, v_a, r_b = state.r_i_km, state.v_i_kms, state.r_j_km
    else:
        a, b = state.j, state.i
        r_a, v_a, r_b = state.r_j_km, state.v_j_kms, state.r_i_km

    radial, intrack, crosstrack = rtn_components(r_a, v_a, r_b - r_a)
    jd, fr = grid.jd_fr_at_offsets(state.tca_offset_s)
    tca_jd, tca_fr = float(jd[0]), float(fr[0])

    return Encounter(
        i=a,
        j=b,
        norad_a=int(catalog_df["NORAD_CAT_ID"].iloc[a]),
        norad_b=int(catalog_df["NORAD_CAT_ID"].iloc[b]),
        name_a=str(catalog_df["OBJECT_NAME"].iloc[a]),
        name_b=str(catalog_df["OBJECT_NAME"].iloc[b]),
        tca_offset_s=state.tca_offset_s,
        tca_utc=grid.datetime_at(state.tca_offset_s),
        miss_km=state.miss_km,
        rel_speed_kms=state.rel_speed_kms,
        radial_km=radial,
        intrack_km=intrack,
        crosstrack_km=crosstrack,
        alt_a_km=float(np.linalg.norm(r_a)) - EARTH_RADIUS_KM,
        alt_b_km=float(np.linalg.norm(r_b)) - EARTH_RADIUS_KM,
        epoch_age_a_days=epoch_age_days(satrecs[a], tca_jd, tca_fr),
        epoch_age_b_days=epoch_age_days(satrecs[b], tca_jd, tca_fr),
        pc=pc,
    )
