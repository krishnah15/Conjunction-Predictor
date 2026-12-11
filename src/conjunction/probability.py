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
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.stats import ncx2

#: Default combined 1-sigma position uncertainty in the encounter plane, km.
DEFAULT_SIGMA_KM = 1.0
#: Default combined hard-body radius, km (10 m).
DEFAULT_HBR_KM = 0.01

PC_DISCLAIMER = (
    "Pc is ILLUSTRATIVE ONLY: isotropic 2D Gaussian with an assumed combined "
    "sigma and hard-body radius, not real covariance (GP data has none)."
)


@dataclass(frozen=True)
class PcParams:
    """Assumptions for the illustrative Pc.

    Attributes:
        sigma_km: Combined isotropic 1-sigma uncertainty in the encounter plane, km (> 0).
        hbr_km: Combined hard-body radius, km (>= 0).
    """

    sigma_km: float = DEFAULT_SIGMA_KM
    hbr_km: float = DEFAULT_HBR_KM

    def __post_init__(self) -> None:
        _check_params(self.sigma_km, self.hbr_km)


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
