"""Illustrative probability of collision (spec Section 5.7).

ILLUSTRATIVE ONLY. Public GP data comes without covariance, so the
uncertainty here is an assumed number, not a measured one. The model:

- At TCA the miss vector lies in the encounter plane (perpendicular to the
  relative velocity), so the encounter is treated as two-dimensional.
- The combined position uncertainty of both objects in that plane is an
  isotropic Gaussian with standard deviation ``sigma_km`` (default 1 km).
- Both objects together are a sphere of combined hard-body radius ``hbr_km``
  (default 0.01 km = 10 m).

Pc is the probability mass of that Gaussian, centred at miss distance ``d``,
inside a disk of radius ``hbr_km`` centred at the origin. ``|X|^2 / sigma^2``
of a 2D Gaussian offset by ``d`` follows a non-central chi-square with 2
degrees of freedom and non-centrality ``(d / sigma)^2``, so

    Pc = ncx2.cdf((hbr_km / sigma_km)**2, df=2, nc=(miss_km / sigma_km)**2)

This is not an operational Pc: real screening uses per-object, anisotropic
(RTN-aligned) covariances, which are not available from GP data.

Anisotropic variant (Phase 12, ``pc_rtn``): each object gets an assumed
Gaussian position uncertainty that is diagonal in its own RTN frame
(``RtnSigma``). The two covariances are rotated to TEME and summed (the objects
are independent), projected onto the encounter plane, and Pc is the 2D
Gaussian mass inside the hard-body disk (Foster's method, ``pc_2d``). With
equal sigmas on every axis it reduces to ``pc_isotropic`` with
``sigma_km = sqrt(sigma_a**2 + sigma_b**2)``. The sigmas are still assumptions,
so this Pc is still illustrative.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.integrate import IntegrationWarning, quad
from scipy.special import ndtr
from scipy.stats import ncx2

#: Default combined 1-sigma position uncertainty in the encounter plane, km.
DEFAULT_SIGMA_KM = 1.0
#: Default combined hard-body radius, km (10 m).
DEFAULT_HBR_KM = 0.01

PC_DISCLAIMER = (
    "Pc is ILLUSTRATIVE ONLY: isotropic 2D Gaussian with an assumed combined "
    "sigma and hard-body radius, not real covariance (GP data has none)."
)

PC_RTN_DISCLAIMER = (
    "Pc is ILLUSTRATIVE ONLY: Foster 2D Pc with assumed per-object RTN sigmas "
    "(the same for every object) and an assumed hard-body radius, not real "
    "covariance (GP data has none)."
)

#: Relative tolerance of the 1D Foster integral (``quad``; absolute tolerance 0).
PC_2D_EPSREL = 1e-10
#: Subinterval limit of the 1D Foster integral.
PC_2D_LIMIT = 200
#: The Foster integral is restricted to where both Gaussian factors exceed
#: ``exp(-PC_2D_CUTOFF_SIGMA**2 / 2)`` (about 1e-348, below the smallest double)
#: relative to their peak, so a narrow peak inside a large disk is not missed.
PC_2D_CUTOFF_SIGMA = 40.0


@dataclass(frozen=True)
class RtnSigma:
    """Assumed 1-sigma position uncertainty of one object, diagonal in its RTN frame.

    Attributes:
        radial_km, intrack_km, crosstrack_km: 1-sigma along R, T, N, km (finite, > 0).
    """

    radial_km: float
    intrack_km: float
    crosstrack_km: float

    def __post_init__(self) -> None:
        for name in ("radial_km", "intrack_km", "crosstrack_km"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be finite and > 0, got {value!r}")

    def as_array_km(self) -> np.ndarray:
        """``[radial, intrack, crosstrack]`` in km."""
        return np.array([self.radial_km, self.intrack_km, self.crosstrack_km], dtype=np.float64)


@dataclass(frozen=True)
class PcParams:
    """Assumptions for the illustrative Pc.

    Attributes:
        sigma_km: Combined isotropic 1-sigma uncertainty in the encounter plane,
            km (> 0). Ignored when ``sigma_rtn`` is set.
        hbr_km: Combined hard-body radius, km (>= 0).
        sigma_rtn: If set, use the anisotropic ``pc_rtn`` with these per-object
            RTN sigmas for both objects.
    """

    sigma_km: float = DEFAULT_SIGMA_KM
    hbr_km: float = DEFAULT_HBR_KM
    sigma_rtn: RtnSigma | None = None

    def __post_init__(self) -> None:
        _check_params(self.sigma_km, self.hbr_km)

    def pc_for_states(
        self,
        r_a_km: np.ndarray,
        v_a_kms: np.ndarray,
        r_b_km: np.ndarray,
        v_b_kms: np.ndarray,
        miss_km: float,
    ) -> float:
        """Pc for one encounter: ``pc_rtn`` if ``sigma_rtn`` is set (same sigmas
        for both objects, so the result does not depend on which is A),
        otherwise ``pc_isotropic(miss_km, sigma_km, hbr_km)``."""
        if self.sigma_rtn is None:
            return pc_isotropic(miss_km, self.sigma_km, self.hbr_km)
        return pc_rtn(
            r_a_km, v_a_kms, r_b_km, v_b_kms, self.sigma_rtn, self.sigma_rtn, self.hbr_km
        )


def _check_params(sigma_km: float, hbr_km: float) -> None:
    if not (math.isfinite(sigma_km) and sigma_km > 0):
        raise ValueError(f"sigma_km must be finite and > 0, got {sigma_km!r}")
    if not (math.isfinite(hbr_km) and hbr_km >= 0):
        raise ValueError(f"hbr_km must be finite and >= 0, got {hbr_km!r}")


def pc_isotropic(miss_km: float, sigma_km: float, hbr_km: float) -> float:
    """Illustrative probability of collision for an isotropic 2D Gaussian.

    Args:
        miss_km: Miss distance at TCA, km (finite, >= 0).
        sigma_km: Combined isotropic 1-sigma uncertainty, km (finite, > 0).
        hbr_km: Combined hard-body radius, km (finite, >= 0).

    Returns:
        Probability in [0, 1]. Very small values are returned as 0.0: with
        scipy 1.17.1, ``ncx2.cdf`` is accurate down to about 1e-47 (miss 14
        sigma, default radius) and returns exactly 0 at 15 sigma, where the
        true value is about 7e-54.

    Raises:
        ValueError: If any argument is out of range (scipy would return NaN).
    """
    if not (math.isfinite(miss_km) and miss_km >= 0):
        raise ValueError(f"miss_km must be finite and >= 0, got {miss_km!r}")
    _check_params(sigma_km, hbr_km)
    if hbr_km == 0:
        return 0.0
    pc = float(ncx2.cdf((hbr_km / sigma_km) ** 2, df=2, nc=(miss_km / sigma_km) ** 2))
    return min(max(pc, 0.0), 1.0)


def _rtn_rows(r_km: np.ndarray, v_kms: np.ndarray) -> np.ndarray:
    """Rows ``R, T, N``: ``R = r/|r|``, ``N = (r x v)/|r x v|``, ``T = N x R`` (spec 5.6)."""
    r_hat = r_km / np.linalg.norm(r_km)
    h = np.cross(r_km, v_kms)
    n_hat = h / np.linalg.norm(h)
    return np.array([r_hat, np.cross(n_hat, r_hat), n_hat])


def rtn_covariance_km2(r_km: np.ndarray, v_kms: np.ndarray, sigma: RtnSigma) -> np.ndarray:
    """3x3 TEME covariance, km^2, of a Gaussian that is diagonal in the RTN frame of ``(r, v)``."""
    r_km = np.asarray(r_km, dtype=np.float64)
    v_kms = np.asarray(v_kms, dtype=np.float64)
    if not (np.isfinite(r_km).all() and np.isfinite(v_kms).all()):
        raise ValueError("state must be finite")
    if np.linalg.norm(np.cross(r_km, v_kms)) == 0.0:
        raise ValueError("RTN frame undefined: r and v are parallel or zero")
    m = _rtn_rows(r_km, v_kms)
    return m.T @ np.diag(sigma.as_array_km() ** 2) @ m


def encounter_plane(rel_pos_km: np.ndarray, rel_vel_kms: np.ndarray) -> np.ndarray:
    """Orthonormal basis (2x3 rows ``x, y``) of the plane perpendicular to ``rel_vel``.

    ``x`` points along the part of ``rel_pos`` perpendicular to ``rel_vel`` (at
    TCA that is the whole miss vector), and ``y = (rel_vel/|rel_vel|) x x``. For
    a zero miss any perpendicular ``x`` is used: Pc does not depend on it then.
    """
    rel_pos_km = np.asarray(rel_pos_km, dtype=np.float64)
    rel_vel_kms = np.asarray(rel_vel_kms, dtype=np.float64)
    if not (np.isfinite(rel_pos_km).all() and np.isfinite(rel_vel_kms).all()):
        raise ValueError("relative state must be finite")
    speed = float(np.linalg.norm(rel_vel_kms))
    if speed == 0.0:
        raise ValueError("encounter plane undefined: zero relative velocity")
    z = rel_vel_kms / speed
    p = rel_pos_km - np.dot(rel_pos_km, z) * z
    norm_p = float(np.linalg.norm(p))
    if norm_p == 0.0:
        # Any unit vector perpendicular to z: cross with the axis least aligned with it.
        p = np.cross(z, np.eye(3)[int(np.argmin(np.abs(z)))])
        norm_p = float(np.linalg.norm(p))
    x = p / norm_p
    return np.array([x, np.cross(z, x)])


def _ndtr_diff(hi: float, lo: float) -> float:
    """``Phi(hi) - Phi(lo)`` for ``hi >= lo``, using upper tails when both are
    positive so that the difference does not cancel."""
    if lo > 0.0:
        return float(ndtr(-lo) - ndtr(-hi))
    return float(ndtr(hi) - ndtr(lo))


def pc_2d(miss_xy_km: np.ndarray, cov_xy_km2: np.ndarray, hbr_km: float) -> float:
    """Mass of a 2D Gaussian with mean ``miss_xy_km`` and covariance ``cov_xy_km2``
    inside the disk of radius ``hbr_km`` centred at the origin (Foster's Pc).

    The Gaussian is rotated to its principal axes (the disk is unchanged by a
    rotation), so it factorizes into independent ``x`` and ``y`` parts. With
    ``x = hbr sin(theta)`` the chord half-length is ``hbr cos(theta)`` and

        Pc = int_{-pi/2}^{pi/2} phi(x; m1, s1)
             * [Phi((hbr cos(theta) - m2) / s2) - Phi((-hbr cos(theta) - m2) / s2)]
             * hbr cos(theta) dtheta,

    a smooth 1D integral evaluated with ``scipy.integrate.quad``. The range of
    ``theta`` is cut to where ``|x - m1| <= 40 s1`` and the chord reaches within
    ``40 s2`` of ``m2`` (elsewhere the integrand is below the smallest double
    times its peak), and the peak ``x = m1`` is passed to ``quad`` as a break
    point. Without this, a disk much larger than the sigmas can leave the
    whole peak between ``quad``'s sample points.

    Args:
        miss_xy_km: Mean of the relative position in the plane, km (2 finite values).
        cov_xy_km2: Symmetric positive-definite 2x2 covariance, km^2.
        hbr_km: Combined hard-body radius, km (finite, >= 0).

    Returns:
        Probability in [0, 1]. Values below about 1e-300 come out as 0.0.

    Raises:
        ValueError: On bad input or a covariance that is not positive definite.
        RuntimeError: If ``quad`` reports that the integral did not converge.
    """
    m = np.asarray(miss_xy_km, dtype=np.float64)
    c = np.asarray(cov_xy_km2, dtype=np.float64)
    if m.shape != (2,) or not np.isfinite(m).all():
        raise ValueError(f"miss_xy_km must be 2 finite values, got {miss_xy_km!r}")
    if c.shape != (2, 2) or not np.isfinite(c).all():
        raise ValueError("cov_xy_km2 must be a finite 2x2 matrix")
    if not np.allclose(c, c.T, rtol=1e-12, atol=0.0):
        raise ValueError("cov_xy_km2 must be symmetric")
    if not (math.isfinite(hbr_km) and hbr_km >= 0):
        raise ValueError(f"hbr_km must be finite and >= 0, got {hbr_km!r}")
    eigvals, eigvecs = np.linalg.eigh(c)
    if not eigvals[0] > 0.0:
        raise ValueError(f"cov_xy_km2 must be positive definite, eigenvalues {eigvals}")
    if hbr_km == 0:
        return 0.0

    m1, m2 = eigvecs.T @ m
    s1, s2 = math.sqrt(eigvals[0]), math.sqrt(eigvals[1])
    norm1 = 1.0 / (s1 * math.sqrt(2.0 * math.pi))

    def theta_of_x(x: float) -> float:
        return math.asin(min(max(x / hbr_km, -1.0), 1.0))

    cut = PC_2D_CUTOFF_SIGMA
    lo = theta_of_x(m1 - cut * s1)
    hi = theta_of_x(m1 + cut * s1)
    # The chord half-length hbr cos(theta) must reach |m2| - cut s2.
    reach = (abs(m2) - cut * s2) / hbr_km
    if reach >= 1.0:
        return 0.0
    if reach > 0.0:
        theta_max = math.acos(reach)
        lo, hi = max(lo, -theta_max), min(hi, theta_max)
    if not lo < hi:
        return 0.0
    peak = theta_of_x(m1)
    points = [peak] if lo < peak < hi else None

    def integrand(theta: float) -> float:
        half_chord = hbr_km * math.cos(theta)
        x = hbr_km * math.sin(theta)
        g = norm1 * math.exp(-0.5 * ((x - m1) / s1) ** 2)
        if g == 0.0:
            return 0.0
        return g * _ndtr_diff((half_chord - m2) / s2, (-half_chord - m2) / s2) * half_chord

    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)
        try:
            value, _ = quad(
                integrand, lo, hi,
                epsabs=0.0, epsrel=PC_2D_EPSREL, limit=PC_2D_LIMIT, points=points,
            )
        except IntegrationWarning as exc:
            raise RuntimeError(f"Foster Pc integral did not converge: {exc}") from exc
    return min(max(float(value), 0.0), 1.0)


def pc_rtn(
    r_a_km: np.ndarray,
    v_a_kms: np.ndarray,
    r_b_km: np.ndarray,
    v_b_kms: np.ndarray,
    sigma_a: RtnSigma,
    sigma_b: RtnSigma,
    hbr_km: float,
) -> float:
    """Illustrative Pc with anisotropic, RTN-aligned position uncertainty (Foster 2D).

    Each object's covariance is diagonal in its own RTN frame. The two are
    summed in TEME, projected onto the encounter plane (perpendicular to
    ``v_b - v_a``), and ``pc_2d`` integrates the Gaussian centred at the miss
    vector over the hard-body disk. Straight-line relative motion near TCA is
    assumed, as in the isotropic model.

    Args:
        r_a_km, v_a_kms, r_b_km, v_b_kms: TEME states of A and B at TCA (km, km/s).
        sigma_a, sigma_b: Assumed RTN 1-sigma of A and B.
        hbr_km: Combined hard-body radius, km (finite, >= 0).

    Returns:
        Probability in [0, 1].
    """
    r_a_km, v_a_kms, r_b_km, v_b_kms = (
        np.asarray(x, dtype=np.float64) for x in (r_a_km, v_a_kms, r_b_km, v_b_kms)
    )
    rel_pos = r_b_km - r_a_km
    basis = encounter_plane(rel_pos, v_b_kms - v_a_kms)
    cov = rtn_covariance_km2(r_a_km, v_a_kms, sigma_a) + rtn_covariance_km2(
        r_b_km, v_b_kms, sigma_b
    )
    cov_xy = basis @ cov @ basis.T
    cov_xy = 0.5 * (cov_xy + cov_xy.T)  # exact symmetry after rounding
    return pc_2d(basis @ rel_pos, cov_xy, hbr_km)
