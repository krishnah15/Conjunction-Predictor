"""Filters: apogee/perigee pair filter, event deduplication, element-set epoch age."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol, TypeVar

import numpy as np
from sgp4.api import Satrec

#: Earth gravitational parameter used for the semi-major axis, km^3/s^2 (spec Phase 9).
MU_EARTH_KM3_S2 = 398600.4418
#: Default margin of the apogee/perigee filter, km (spec Phase 9): covers mean vs
#: osculating radius for almost all objects; ``widen_with_sampled_radii`` covers the rest.
AP_PAD_KM = 30.0
_SECONDS_PER_DAY = 86400.0


def perigee_apogee_km(
    mean_motion_rev_day: np.ndarray, eccentricity: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Mean perigee and apogee radii (km, from Earth's centre).

    ``a = (mu / n^2)^(1/3)`` with ``n`` in rad/s; ``perigee = a(1 - e)``,
    ``apogee = a(1 + e)``.

    Args:
        mean_motion_rev_day: OMM ``MEAN_MOTION``, revolutions per day (> 0).
        eccentricity: OMM ``ECCENTRICITY`` (0 <= e < 1).
    """
    n_rad_s = np.asarray(mean_motion_rev_day, dtype=np.float64) * (2.0 * np.pi / _SECONDS_PER_DAY)
    ecc = np.asarray(eccentricity, dtype=np.float64)
    a_km = np.cbrt(MU_EARTH_KM3_S2 / n_rad_s**2)
    return a_km * (1.0 - ecc), a_km * (1.0 + ecc)


def widen_with_sampled_radii(
    perigee_km: np.ndarray,
    apogee_km: np.ndarray,
    pos_km: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Widen each object's mean [perigee, apogee] band to its sampled radii.

    Mean elements do not bound the propagated radius for every object: Phase 9
    measured objects leaving their mean band by more than ``AP_PAD_KM`` within
    24 h (fast decay, negative BSTAR, high eccentricity; see docs/BENCHMARKS.md).
    Taking the union with the radii actually sampled in the block keeps the
    filter safe for them. Between samples the radius can exceed the sampled
    extremes only by ``0.5 * |r''| * h^2`` (about 0.4 km at a 10 s step and
    3.4 km at 30 s, with ``|r''| <= 0.03 km/s^2``), which the pad covers.

    Args:
        perigee_km, apogee_km: Mean radii per object (N,), km.
        pos_km: Sampled positions (N, T, 3), km; invalid entries may be NaN.
        valid: Validity mask (N, T).

    Returns:
        ``(perigee_eff, apogee_eff)`` with ``perigee_eff <= perigee`` and
        ``apogee_eff >= apogee``.
    """
    r = np.linalg.norm(np.where(valid[..., None], pos_km, 0.0), axis=2)
    r_min = np.where(valid, r, np.inf).min(axis=1)
    r_max = np.where(valid, r, -np.inf).max(axis=1)
    return np.minimum(perigee_km, r_min), np.maximum(apogee_km, r_max)


def ap_compatible(
    i: np.ndarray,
    j: np.ndarray,
    perigee_km: np.ndarray,
    apogee_km: np.ndarray,
    threshold_km: float,
    pad_km: float = AP_PAD_KM,
) -> np.ndarray:
    """Boolean mask of pairs whose radial shells can come within ``threshold_km``.

    A pair is rejected (False) if ``perigee_j - apogee_i > d + pad`` or
    ``perigee_i - apogee_j > d + pad``. Vectorized over the candidate pairs;
    ``i`` and ``j`` index into the per-object radius arrays.
    """
    gap = threshold_km + pad_km
    return ~(
        (perigee_km[j] - apogee_km[i] > gap) | (perigee_km[i] - apogee_km[j] > gap)
    )


class _PairEvent(Protocol):
    i: int
    j: int
    tca_offset_s: float
    miss_km: float


E = TypeVar("E", bound=_PairEvent)


def dedupe_events(events: Iterable[E], step_s: float) -> list[E]:
    """Merge same-pair events whose TCAs differ by less than ``step_s`` seconds.

    Events of one pair are sorted by TCA and chained into clusters (each event
    joins the cluster if it is within ``step_s`` of the previous one); each
    cluster keeps the event with the smallest ``miss_km``. Works on any object
    with ``i``, ``j``, ``tca_offset_s`` and ``miss_km``.

    Returns:
        Kept events sorted by ``(i, j, tca_offset_s)``.
    """
    ordered = sorted(events, key=lambda e: (e.i, e.j, e.tca_offset_s))
    kept: list[E] = []
    prev: E | None = None
    for ev in ordered:
        same_cluster = (
            prev is not None
            and (ev.i, ev.j) == (prev.i, prev.j)
            and ev.tca_offset_s - prev.tca_offset_s < step_s
        )
        if same_cluster:
            if ev.miss_km < kept[-1].miss_km:
                kept[-1] = ev
        else:
            kept.append(ev)
        prev = ev
    return kept


def epoch_age_days(sat: Satrec, jd: float, fr: float) -> float:
    """Absolute time between ``(jd, fr)`` and the satellite's element epoch, in days."""
    return abs((jd - sat.jdsatepoch) + (fr - sat.jdsatepochF))
