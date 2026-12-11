"""Tests for the illustrative collision probability (spec Phase 8)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from conjunction.probability import (
    DEFAULT_HBR_KM,
    DEFAULT_SIGMA_KM,
    PcParams,
    pc_isotropic,
)


def test_defaults_match_spec() -> None:
    assert DEFAULT_SIGMA_KM == 1.0
    assert DEFAULT_HBR_KM == 0.01
    assert PcParams() == PcParams(sigma_km=1.0, hbr_km=0.01)


@pytest.mark.parametrize("miss_km", [0.0, 0.001, 0.5, 1.0, 3.0, 10.0, 50.0, 1e4])
@pytest.mark.parametrize("hbr_km", [0.0, 0.01, 0.5, 2.0, 100.0])
def test_in_unit_interval(miss_km: float, hbr_km: float) -> None:
    pc = pc_isotropic(miss_km, 1.0, hbr_km)
    assert isinstance(pc, float)
    assert 0.0 <= pc <= 1.0


def test_decreases_with_miss_distance() -> None:
    # Strictly decreasing while the value is resolvable (scipy flushes to 0 near 15 sigma).
    misses = np.linspace(0.0, 12.0, 121)
    pcs = [pc_isotropic(float(d), 1.0, 0.01) for d in misses]
    assert all(a > b for a, b in itertools.pairwise(pcs))
    assert pc_isotropic(100.0, 1.0, 0.01) == 0.0


def test_increases_with_hard_body_radius() -> None:
    radii = np.linspace(0.001, 3.0, 100)
    for miss in (0.0, 0.5, 2.0):
        pcs = [pc_isotropic(miss, 1.0, float(r)) for r in radii]
        assert all(a < b for a, b in itertools.pairwise(pcs))
    assert pc_isotropic(1.0, 1.0, 0.0) == 0.0


@pytest.mark.parametrize("sigma_km", [0.2, 1.0, 5.0])
@pytest.mark.parametrize("ratio", [0.01, 0.003, 0.0005])
def test_small_radius_approximation(sigma_km: float, ratio: float) -> None:
    hbr_km = ratio * sigma_km
    for k in np.linspace(0.0, 10.0, 41):
        d = float(k) * sigma_km
        approx = hbr_km**2 / (2 * sigma_km**2) * math.exp(-(d**2) / (2 * sigma_km**2))
        assert pc_isotropic(d, sigma_km, hbr_km) == pytest.approx(approx, rel=0.01)


def test_matches_monte_carlo() -> None:
    sigma, hbr, miss, n = 1.0, 0.5, 1.0, 2_000_000
    rng = np.random.default_rng(20261212)
    xy = rng.normal(0.0, sigma, size=(n, 2))
    xy[:, 0] += miss  # Gaussian centred at the miss vector; disk at the origin
    p_mc = float(np.mean(np.einsum("ij,ij->i", xy, xy) <= hbr**2))
    se = math.sqrt(p_mc * (1 - p_mc) / n)
    assert abs(pc_isotropic(miss, sigma, hbr) - p_mc) < 3 * se


@pytest.mark.parametrize("sigma_km", [0.1, 1.0, 7.0])
@pytest.mark.parametrize("hbr_km", [0.001, 0.01, 0.5, 1.0, 3.0])
def test_zero_miss_closed_form(sigma_km: float, hbr_km: float) -> None:
    expected = -math.expm1(-(hbr_km**2) / (2 * sigma_km**2))
    assert pc_isotropic(0.0, sigma_km, hbr_km) == pytest.approx(expected, rel=1e-12)


def test_scale_invariance() -> None:
    base = pc_isotropic(1.3, 0.8, 0.2)
    for k in (0.001, 10.0, 1000.0):
        assert pc_isotropic(1.3 * k, 0.8 * k, 0.2 * k) == pytest.approx(base, rel=1e-12)


@pytest.mark.parametrize(
    ("miss_km", "sigma_km", "hbr_km"),
    [
        (-0.1, 1.0, 0.01),
        (math.nan, 1.0, 0.01),
        (math.inf, 1.0, 0.01),
        (1.0, 0.0, 0.01),
        (1.0, -1.0, 0.01),
        (1.0, math.nan, 0.01),
        (1.0, 1.0, -0.01),
        (1.0, 1.0, math.inf),
    ],
)
def test_rejects_invalid_inputs(miss_km: float, sigma_km: float, hbr_km: float) -> None:
    with pytest.raises(ValueError):
        pc_isotropic(miss_km, sigma_km, hbr_km)


def test_params_validated() -> None:
    with pytest.raises(ValueError):
        PcParams(sigma_km=0.0)
    with pytest.raises(ValueError):
        PcParams(hbr_km=-1.0)
