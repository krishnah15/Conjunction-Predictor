"""Manoeuvre what-if: how one small burn changes a conjunction (illustrative).

One object of a predicted event fires an impulsive burn ``dv`` (given in its own
RTN frame at the burn time) ``lead_s`` seconds before the nominal TCA. The other
object is untouched. We then search for the new closest approach.

**Model.** SGP4 propagates mean elements and has no way to add an impulse, so
the burn is applied as a *correction* to the SGP4 trajectory:

    r_burned(t) = r_sgp4(t) + delta_r(t)

``delta_r`` is the difference between two numerically integrated trajectories
(two-body gravity plus J2) that start from the SGP4 state at the burn time, one
with and one without ``dv``. The offset is integrated directly,
``delta_r'' = a(r + delta_r) - a(r)``, alongside the unburned trajectory, so it
is not the difference of two large numbers. Zero ``dv`` gives exactly zero offset.

Model errors in the reference trajectory (drag, higher harmonics, SGP4's own
theory) affect both trajectories almost equally, so they largely cancel in the
difference. What is ignored: the drag change caused by the burn, and burn
duration (the burn is instantaneous). Like the rest of this project, the result
is illustrative and must not be used for real collision avoidance.

Units: km, km/s and s internally; burns are given in m/s for readability.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
from sgp4.api import Satrec

from conjunction.filters import MU_EARTH_KM3_S2
from conjunction.refine import EARTH_RADIUS_KM, TCA_XATOL_S, rtn_components
from conjunction.timegrid import TimeGrid

#: Earth's J2 zonal harmonic (EGM-96 / WGS-84 value), dimensionless.
J2 = 1.08262668e-3

#: Integrator tolerances. The offset (delta) components get their own, tighter
#: absolute tolerance so metre-level offsets are resolved.
RTOL = 1e-10
ATOL_STATE_KM = 1e-6
ATOL_DELTA_KM = 1e-9

#: Sample spacing used to find the new closest approach, seconds.
SEARCH_STEP_S = 1.0

#: Default half-width of the search window around the nominal TCA, seconds.
DEFAULT_SEARCH_WINDOW_S = 600.0

#: Names of the three burn directions, in RTN order.
DIRECTIONS = ("radial", "intrack", "crosstrack")

#: Printed with every what-if result.
WHATIF_DISCLAIMER = (
    "ILLUSTRATIVE: instantaneous burn, two-body + J2 offset added to SGP4, no covariance. "
    "Not for real collision avoidance."
)


def rtn_basis(r_km: np.ndarray, v_kms: np.ndarray) -> np.ndarray:
    """Rows ``R, T, N`` of the RTN frame of state ``(r, v)`` (same convention as spec 5.6).

    ``R = r/|r|``, ``N = (r x v)/|r x v|``, ``T = N x R``. ``T`` is the in-track
    direction; it equals the velocity direction only for a circular orbit.
    """
    r_hat = r_km / np.linalg.norm(r_km)
    h = np.cross(r_km, v_kms)
    n_hat = h / np.linalg.norm(h)
    return np.vstack([r_hat, np.cross(n_hat, r_hat), n_hat])


def gravity_j2_kms2(r_km: np.ndarray, j2: float = J2) -> np.ndarray:
    """Two-body plus J2 acceleration at TEME position ``r_km`` (3,), km/s^2."""
    x, y, z = r_km
    r2 = x * x + y * y + z * z
    r = np.sqrt(r2)
    a = -MU_EARTH_KM3_S2 * r_km / (r2 * r)
    if j2:
        k = 1.5 * j2 * MU_EARTH_KM3_S2 * EARTH_RADIUS_KM**2 / (r2 * r2 * r)
        zz = 5.0 * z * z / r2
        a = a + k * np.array([x * (zz - 1.0), y * (zz - 1.0), z * (zz - 3.0)])
    return a


def _rhs(_t: float, y: np.ndarray, j2: float) -> np.ndarray:
    """State ``[r, v, dr, dv]`` (12,): reference trajectory plus the burn offset."""
    r, v, dr, dv = y[0:3], y[3:6], y[6:9], y[9:12]
    a_ref = gravity_j2_kms2(r, j2)
    a_burn = gravity_j2_kms2(r + dr, j2)
    return np.concatenate([v, a_ref, dv, a_burn - a_ref])


@dataclass(frozen=True)
class BurnOffset:
    """Position offset caused by a burn, as a function of time after the burn.

    Call it with seconds after the burn; times before the burn give zero.
    """

    duration_s: float
    _sol: object | None  # scipy OdeSolution, or None for a zero burn

    def __call__(self, t_after_burn_s: np.ndarray | float) -> np.ndarray:
        t = np.atleast_1d(np.asarray(t_after_burn_s, dtype=np.float64))
        out = np.zeros((t.size, 3))
        if self._sol is None:
            return out
        after = t > 0.0
        if after.any():
            if t[after].max() > self.duration_s * (1 + 1e-12):
                raise ValueError("offset requested beyond the integrated span")
            out[after] = self._sol(t[after]).T[:, 6:9]
        return out


def burn_offset(
    r0_km: np.ndarray, v0_kms: np.ndarray, dv_kms: np.ndarray, duration_s: float, j2: float = J2
) -> BurnOffset:
    """Integrate the offset caused by an impulsive ``dv_kms`` (TEME) at state ``(r0, v0)``.

    Args:
        r0_km, v0_kms: State of the burning object at the burn time (TEME).
        dv_kms: Velocity change, TEME, km/s.
        duration_s: Integrate this long after the burn (> 0).
        j2: J2 coefficient; 0 gives pure two-body motion (used in tests).
    """
    if not duration_s > 0:
        raise ValueError("duration_s must be > 0")
    dv = np.asarray(dv_kms, dtype=np.float64)
    if not dv.any():
        return BurnOffset(duration_s, None)
    y0 = np.concatenate([r0_km, v0_kms, np.zeros(3), dv])
    atol = np.array([ATOL_STATE_KM] * 3 + [ATOL_STATE_KM * 1e-3] * 3
                    + [ATOL_DELTA_KM] * 3 + [ATOL_DELTA_KM * 1e-3] * 3)
    sol = solve_ivp(_rhs, (0.0, duration_s), y0, method="DOP853", rtol=RTOL, atol=atol,
                    dense_output=True, args=(j2,))
    if not sol.success:
        raise RuntimeError(f"burn integration failed: {sol.message}")
    return BurnOffset(duration_s, sol.sol)


def _sgp4_states(sat: Satrec, t_utc0: datetime, t_rel_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """SGP4 positions and velocities at ``t_utc0 + t_rel_s``; raises on any SGP4 error."""
    grid = TimeGrid(start=t_utc0, step_s=1.0, n_steps=1)
    jd, fr = grid.jd_fr_at_offsets(np.atleast_1d(t_rel_s))
    err, r, v = sat.sgp4_array(jd, fr)
    r, v = np.asarray(r, dtype=np.float64), np.asarray(v, dtype=np.float64)
    if (err != 0).any() or not (np.isfinite(r).all() and np.isfinite(v).all()):
        raise ValueError(f"SGP4 failed for NORAD {sat.satnum} near {t_utc0.isoformat()}")
    return r, v


@dataclass(frozen=True)
class WhatIfResult:
    """Closest approach after a hypothetical burn.

    Attributes:
        dv_rtn_mps: Burn in the burning object's RTN frame at burn time, m/s.
        lead_s: Burn time before the nominal TCA, seconds.
        burner_norad: NORAD ID of the object that burns.
        tca_utc: New TCA (UTC).
        tca_shift_s: New TCA minus nominal TCA, seconds.
        miss_km: New miss distance, km.
        radial_km, intrack_km, crosstrack_km: New ``r_B - r_A`` in A's RTN frame
            (A = smaller NORAD ID, as in the events CSV), km.
        at_window_edge: True if the minimum is on the search-window edge, so the
            true closest approach may lie outside it (then ``miss_km`` is an upper bound).
    """

    dv_rtn_mps: tuple[float, float, float]
    lead_s: float
    burner_norad: int
    tca_utc: datetime
    tca_shift_s: float
    miss_km: float
    radial_km: float
    intrack_km: float
    crosstrack_km: float
    at_window_edge: bool


def what_if(
    sat_a: Satrec,
    sat_b: Satrec,
    tca_utc: datetime,
    dv_rtn_mps: Sequence[float],
    lead_s: float,
    burner: str = "a",
    window_s: float = DEFAULT_SEARCH_WINDOW_S,
    j2: float = J2,
) -> WhatIfResult:
    """New closest approach of A and B when one of them burns ``lead_s`` before TCA.

    Args:
        sat_a, sat_b: Objects A and B (A has the smaller NORAD ID).
        tca_utc: Nominal TCA (tz-aware UTC).
        dv_rtn_mps: Burn ``(radial, in-track, cross-track)`` in m/s, in the
            burning object's RTN frame at the burn time.
        lead_s: Seconds before the nominal TCA at which the burn happens (>= 0).
        burner: ``"a"`` or ``"b"``: which object burns.
        window_s: Search the new TCA within nominal TCA +/- this many seconds.
        j2: J2 coefficient used for the burn offset.
    """
    if burner not in ("a", "b"):
        raise ValueError("burner must be 'a' or 'b'")
    if not lead_s >= 0:
        raise ValueError("lead_s must be >= 0")
    if not window_s > 0:
        raise ValueError("window_s must be > 0")
    dv_rtn = np.asarray(dv_rtn_mps, dtype=np.float64)
    if dv_rtn.shape != (3,) or not np.isfinite(dv_rtn).all():
        raise ValueError("dv_rtn_mps must be three finite numbers")

    burning = sat_a if burner == "a" else sat_b
    r0, v0 = _sgp4_states(burning, tca_utc, np.array([-lead_s]))
    dv_teme_kms = (dv_rtn / 1000.0) @ rtn_basis(r0[0], v0[0])
    duration = lead_s + window_s + 2.0 * SEARCH_STEP_S
    offset = burn_offset(r0[0], v0[0], dv_teme_kms, duration, j2)

    def positions(t_rel: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ra, va = _sgp4_states(sat_a, tca_utc, t_rel)
        rb, _ = _sgp4_states(sat_b, tca_utc, t_rel)
        d = offset(t_rel + lead_s)
        if burner == "a":
            ra = ra + d
        else:
            rb = rb + d
        return ra, va, rb

    n = int(np.floor(window_s / SEARCH_STEP_S + 1e-9))
    t_rel = np.arange(-n, n + 1, dtype=np.float64) * SEARCH_STEP_S
    ra, _, rb = positions(t_rel)
    sep = np.linalg.norm(rb - ra, axis=1)
    k = int(np.argmin(sep))
    at_edge = k in (0, t_rel.size - 1)

    def separation_km(t: float) -> float:
        pa, _, pb = positions(np.array([t]))
        return float(np.linalg.norm(pb[0] - pa[0]))

    lo, hi = t_rel[max(k - 1, 0)], t_rel[min(k + 1, t_rel.size - 1)]
    res = minimize_scalar(
        separation_km, bounds=(lo, hi), method="bounded", options={"xatol": TCA_XATOL_S}
    )
    t_best = float(res.x) if res.fun <= sep[k] else float(t_rel[k])
    ra, va, rb = positions(np.array([t_best]))
    radial, intrack, cross = rtn_components(ra[0], va[0], rb[0] - ra[0])
    return WhatIfResult(
        dv_rtn_mps=(float(dv_rtn[0]), float(dv_rtn[1]), float(dv_rtn[2])),
        lead_s=float(lead_s),
        burner_norad=int(burning.satnum),
        tca_utc=tca_utc + timedelta(seconds=t_best),
        tca_shift_s=t_best,
        miss_km=float(np.linalg.norm(rb[0] - ra[0])),
        radial_km=radial, intrack_km=intrack, crosstrack_km=cross,
        at_window_edge=at_edge,
    )


def unit_burn_mps(direction: str, dv_mps: float) -> tuple[float, float, float]:
    """``(radial, in-track, cross-track)`` burn of ``dv_mps`` along one named RTN direction."""
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}")
    out = [0.0, 0.0, 0.0]
    out[DIRECTIONS.index(direction)] = float(dv_mps)
    return out[0], out[1], out[2]


@dataclass(frozen=True)
class WhatIfSweep:
    """Miss distance over a range of burns, for the what-if plot.

    Attributes:
        dv_mps: Burn magnitudes of the first sweep (signed), m/s (K,).
        miss_by_direction_km: Direction name -> new miss for each ``dv_mps`` (K,).
        dv_lead_sweep_mps: The fixed burn used in the second sweep, RTN m/s.
        lead_h: Burn lead times of the second sweep, hours (L,).
        miss_by_lead_km: New miss for each lead time (L,).
        lead_for_dv_sweep_s: Lead time used in the first sweep, seconds.
        any_at_window_edge: True if any result in either sweep hit the window edge.
    """

    dv_mps: np.ndarray
    miss_by_direction_km: dict[str, np.ndarray]
    lead_for_dv_sweep_s: float
    dv_lead_sweep_mps: tuple[float, float, float]
    lead_h: np.ndarray
    miss_by_lead_km: np.ndarray
    any_at_window_edge: bool


def sweep(
    sat_a: Satrec,
    sat_b: Satrec,
    tca_utc: datetime,
    burner: str,
    lead_s: float,
    dv_rtn_mps: Sequence[float],
    max_dv_mps: float = 1.0,
    n_dv: int = 21,
    max_lead_h: float = 24.0,
    n_lead: int = 25,
    window_s: float = DEFAULT_SEARCH_WINDOW_S,
) -> WhatIfSweep:
    """Two sweeps for the plot.

    1. Each RTN direction, ``dv`` from ``-max_dv_mps`` to ``+max_dv_mps``, burning
       ``lead_s`` before TCA.
    2. The burn ``dv_rtn_mps`` at lead times from 0 to ``max_lead_h`` hours.
    """
    if not (max_dv_mps > 0 and max_lead_h > 0 and n_dv >= 2 and n_lead >= 2):
        raise ValueError("sweep ranges must be positive with at least 2 points")
    dvs = np.linspace(-max_dv_mps, max_dv_mps, n_dv)
    edge = False
    by_dir: dict[str, np.ndarray] = {}
    for direction in DIRECTIONS:
        misses = []
        for dv in dvs:
            r = what_if(sat_a, sat_b, tca_utc, unit_burn_mps(direction, dv), lead_s, burner, window_s)
            misses.append(r.miss_km)
            edge |= r.at_window_edge
        by_dir[direction] = np.array(misses)
    leads_h = np.linspace(0.0, max_lead_h, n_lead)
    lead_misses = []
    for lead_h in leads_h:
        r = what_if(sat_a, sat_b, tca_utc, dv_rtn_mps, lead_h * 3600.0, burner, window_s)
        lead_misses.append(r.miss_km)
        edge |= r.at_window_edge
    dv = tuple(float(x) for x in dv_rtn_mps)
    return WhatIfSweep(dvs, by_dir, float(lead_s), (dv[0], dv[1], dv[2]), leads_h,
                       np.array(lead_misses), edge)
