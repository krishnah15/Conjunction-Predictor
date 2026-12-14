"""Tests for the anisotropic (RTN) Foster Pc (Phase 12 stretch goal)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy.integrate import dblquad
from scipy.special import i1
from scipy.stats import multivariate_normal

from conjunction.probability import (
    PcParams,
    RtnSigma,
    encounter_plane,
    pc_2d,
    pc_isotropic,
    pc_rtn,
    rtn_covariance_km2,
)


def _rot2(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def _brute_disk_integral(mean: np.ndarray, cov: np.ndarray, hbr: float) -> float:
    """Independent check: Cartesian 2D integral of the full (correlated) pdf over the disk."""
    rv = multivariate_normal(mean=mean, cov=cov)

    def chord(x: float) -> float:
        return math.sqrt(max(hbr * hbr - x * x, 0.0))

    value, _ = dblquad(
        lambda y, x: rv.pdf([x, y]), -hbr, hbr, lambda x: -chord(x), chord,
        epsabs=0.0, epsrel=1e-11,
    )
    return value


def _hand_rtn_rows(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    """RTN rows written out again (spec 5.6), independent of probability._rtn_rows."""
    radial = r / np.linalg.norm(r)
    normal = np.cross(r, v)
    normal = normal / np.linalg.norm(normal)
    return np.vstack([radial, np.cross(normal, radial), normal])


# Two LEO states crossing at a large angle (relative speed ~10 km/s), miss ~0.3 km.
R_A = np.array([7000.0, 0.0, 0.0])
V_A = np.array([0.0, 7.546, 0.0])
R_B = np.array([7000.2, 0.15, -0.1])
V_B = np.array([0.01, -3.0, 6.9])


def _at_tca(r_a, v_a, r_b, v_b):
    """Shift B along the relative velocity so that the relative position is perpendicular to it."""
    rel_v = v_b - v_a
    rel_p = r_b - r_a
    shift = np.dot(rel_p, rel_v) / np.dot(rel_v, rel_v) * rel_v
    return r_a, v_a, r_b - shift, v_b


R_A, V_A, R_B, V_B = _at_tca(R_A, V_A, R_B, V_B)


# --- RtnSigma -------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [0.0, -1.0, math.inf, math.nan])
def test_rtn_sigma_rejects_bad_values(bad: float) -> None:
    for args in ((bad, 1.0, 1.0), (1.0, bad, 1.0), (1.0, 1.0, bad)):
        with pytest.raises(ValueError):
            RtnSigma(*args)


def test_rtn_covariance_matches_hand_rotation() -> None:
    sigma = RtnSigma(0.1, 0.7, 0.3)
    m = _hand_rtn_rows(R_B, V_B)
    expected = m.T @ np.diag([0.01, 0.49, 0.09]) @ m
    got = rtn_covariance_km2(R_B, V_B, sigma)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-15)
    # The variance along each RTN axis is the sigma squared.
    for axis, s in zip(m, (0.1, 0.7, 0.3)):
        assert axis @ got @ axis == pytest.approx(s * s, rel=1e-12)


def test_rtn_covariance_rejects_degenerate_state() -> None:
    with pytest.raises(ValueError):
        rtn_covariance_km2(R_A, 2.0 * R_A, RtnSigma(1.0, 1.0, 1.0))
    with pytest.raises(ValueError):
        rtn_covariance_km2(np.array([np.nan, 0, 0]), V_A, RtnSigma(1.0, 1.0, 1.0))


# --- encounter plane ------------------------------------------------------------------


def test_encounter_plane_is_orthonormal_and_perpendicular() -> None:
    rel_p, rel_v = R_B - R_A, V_B - V_A
    basis = encounter_plane(rel_p, rel_v)
    np.testing.assert_allclose(basis @ basis.T, np.eye(2), atol=1e-15)
    np.testing.assert_allclose(basis @ rel_v, 0.0, atol=1e-12)
    # x points along the miss vector, y has no miss component.
    xy = basis @ rel_p
    assert xy[0] == pytest.approx(np.linalg.norm(rel_p), rel=1e-12)
    assert abs(xy[1]) < 1e-12


def test_encounter_plane_drops_the_along_velocity_part() -> None:
    # Off TCA, the relative position has a component along the relative velocity.
    # The plane and the in-plane miss must not depend on it.
    rel_v = V_B - V_A
    rel_p_tca = R_B - R_A
    for dt_s in (-0.5, 1e-3, 2.0):
        rel_p = rel_p_tca + dt_s * rel_v
        basis = encounter_plane(rel_p, rel_v)
        np.testing.assert_allclose(basis @ basis.T, np.eye(2), atol=1e-12)
        np.testing.assert_allclose(basis @ rel_v, 0.0, atol=1e-9)
        np.testing.assert_allclose(basis, encounter_plane(rel_p_tca, rel_v), atol=1e-9)
        np.testing.assert_allclose(basis @ rel_p, basis @ rel_p_tca, atol=1e-9)


def test_pc_rtn_ignores_offset_along_relative_velocity() -> None:
    # Straight-line encounter model: moving B along the relative velocity by 1 ms
    # (about 10 m) gives the same Pc; only B's RTN axes tilt, by ~1e-6 rad.
    sigma = RtnSigma(0.05, 0.6, 0.2)
    base = pc_rtn(R_A, V_A, R_B, V_B, sigma, sigma, 0.02)
    shifted = pc_rtn(R_A, V_A, R_B + 1e-3 * (V_B - V_A), V_B, sigma, sigma, 0.02)
    assert shifted == pytest.approx(base, rel=1e-4)


def test_encounter_plane_zero_miss() -> None:
    rel_v = V_B - V_A
    basis = encounter_plane(np.zeros(3), rel_v)
    np.testing.assert_allclose(basis @ basis.T, np.eye(2), atol=1e-15)
    np.testing.assert_allclose(basis @ rel_v, 0.0, atol=1e-12)


def test_encounter_plane_rejects_zero_relative_velocity() -> None:
    with pytest.raises(ValueError):
        encounter_plane(R_B - R_A, np.zeros(3))


# --- pc_2d ----------------------------------------------------------------------------


@pytest.mark.parametrize("sigma_km", [0.1, 1.0, 7.0])
@pytest.mark.parametrize("hbr_ratio", [0.001, 0.01, 0.5, 2.0])
def test_pc_2d_isotropic_reduces_to_ncx2(sigma_km: float, hbr_ratio: float) -> None:
    hbr = hbr_ratio * sigma_km
    for k in (0.0, 0.001, 0.3, 1.0, 2.5, 5.0, 8.0, 12.0):
        d = k * sigma_km
        direction = _rot2(0.7 * k) @ np.array([1.0, 0.0])  # direction must not matter
        got = pc_2d(d * direction, sigma_km**2 * np.eye(2), hbr)
        # measured worst: 9e-14 relative
        assert got == pytest.approx(pc_isotropic(d, sigma_km, hbr), rel=1e-11)


def test_pc_2d_matches_independent_cartesian_integral() -> None:
    rng = np.random.default_rng(20261214)
    for _ in range(12):
        s1, s2 = rng.uniform(0.05, 3.0, 2)
        rot = _rot2(rng.uniform(0.0, math.pi))
        cov = rot @ np.diag([s1 * s1, s2 * s2]) @ rot.T
        cov = 0.5 * (cov + cov.T)
        mean = rng.uniform(-2.0, 2.0, 2)
        hbr = float(rng.uniform(0.01, 1.0))
        # measured worst: 8e-15 relative
        assert pc_2d(mean, cov, hbr) == pytest.approx(
            _brute_disk_integral(mean, cov, hbr), rel=1e-9
        )


@pytest.mark.parametrize(
    ("s1", "s2", "angle", "mean"),
    [
        (0.01, 10.0, 0.0, (0.2, 1.0)),  # 1000:1, axis-aligned
        (10.0, 0.01, 0.4, (0.1, -0.2)),  # 1000:1, rotated
        (0.3, 3.0, 1.1, (0.0, 0.0)),
    ],
)
def test_pc_2d_matches_monte_carlo(s1: float, s2: float, angle: float, mean) -> None:
    hbr, n = 0.5, 2_000_000
    rot = _rot2(angle)
    cov = rot @ np.diag([s1 * s1, s2 * s2]) @ rot.T
    cov = 0.5 * (cov + cov.T)
    rng = np.random.default_rng(7)
    xy = rng.multivariate_normal(np.asarray(mean, dtype=float), cov, size=n)
    p_mc = float(np.mean(np.einsum("ij,ij->i", xy, xy) <= hbr * hbr))
    se = math.sqrt(p_mc * (1 - p_mc) / n)
    assert p_mc > 0.001  # the check must have something to compare
    assert abs(pc_2d(np.asarray(mean, dtype=float), cov, hbr) - p_mc) < 3 * se


def test_pc_2d_rotation_invariant() -> None:
    cov = np.array([[0.5, 0.2], [0.2, 0.09]])
    mean = np.array([0.3, -0.4])
    base = pc_2d(mean, cov, 0.2)
    for angle in (0.3, 1.7, 3.0):
        rot = _rot2(angle)
        rotated = rot @ cov @ rot.T
        assert pc_2d(rot @ mean, 0.5 * (rotated + rotated.T), 0.2) == pytest.approx(base, rel=1e-10)


def test_pc_2d_far_tail_matches_small_radius_approximation() -> None:
    # ncx2 flushes to 0 from 15 sigma; the Foster integral keeps going.
    # Small radius: Pc ~ pi hbr^2 pdf(0) times the disk average of exp(k x),
    # k = d / var, which is 2 I1(k hbr) / (k hbr).
    cov = np.diag([1.0, 4.0])
    hbr = 0.01
    for d in (15.0, 20.0, 30.0, 36.0):
        for mean, var in (((d, 0.0), 1.0), ((0.0, d), 4.0)):
            kr = d / var * hbr
            approx = (
                hbr * hbr / (2 * math.sqrt(np.linalg.det(cov)))
                * math.exp(-0.5 * d * d / var)
                * 2 * i1(kr) / kr
            )
            assert approx > 1e-290
            assert pc_2d(np.array(mean), cov, hbr) == pytest.approx(approx, rel=1e-4)


def test_pc_2d_properties() -> None:
    cov = np.array([[0.04, 0.03], [0.03, 1.0]])
    direction = np.array([0.6, 0.8])
    pcs = [pc_2d(d * direction, cov, 0.05) for d in np.linspace(0.0, 3.0, 61)]
    assert all(0.0 <= p <= 1.0 for p in pcs)
    assert all(a > b for a, b in itertools.pairwise(pcs))
    radii = np.linspace(0.001, 2.0, 50)
    pcs = [pc_2d(0.4 * direction, cov, float(r)) for r in radii]
    assert all(a < b for a, b in itertools.pairwise(pcs))
    assert pc_2d(direction, cov, 0.0) == 0.0
    assert pc_2d(np.zeros(2), cov, 1e3) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("hbr_ratio", [1e-4, 1e-2, 1.0, 1e2, 1e4])
def test_pc_2d_wide_radius_range_matches_ncx2(hbr_ratio: float) -> None:
    # Regression: before the integration range was cut to the Gaussian's support,
    # a disk 1000x the sigma returned 8e-64 instead of 1 (quad missed the peak).
    for k in (0.0, 0.01, 1.0, 5.0, 10.0):
        got = pc_2d(np.array([k * 0.6, k * 0.8]), np.eye(2), hbr_ratio)
        # measured worst over 2046 cases (ratio 1e-4..1e4, miss 0..14 sigma): 3.4e-12
        assert got == pytest.approx(pc_isotropic(k, 1.0, hbr_ratio), rel=1e-10)


def test_pc_2d_narrow_peak_inside_large_disk() -> None:
    assert pc_2d(np.array([3.0, -2.0]), np.diag([1e-6, 1.0]), 1000.0) == pytest.approx(1.0, abs=1e-12)
    assert pc_2d(np.zeros(2), np.diag([1e-8, 1e-4]), 1e4) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("s", [1e-3, 1e-5, 1e-7])
def test_pc_2d_gaussian_centred_on_disk_edge(s: float) -> None:
    # Half the mass is inside, less the boundary's curvature: 0.5 - phi(0) s / (2 hbr) + O(s^2).
    expected = 0.5 - s / (2.0 * math.sqrt(2.0 * math.pi))
    assert pc_2d(np.array([0.0, 1.0]), s * s * np.eye(2), 1.0) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize(
    ("mean", "cov", "hbr"),
    [
        (np.array([0.0, 0.0, 0.0]), np.eye(2), 0.01),
        (np.array([np.nan, 0.0]), np.eye(2), 0.01),
        (np.zeros(2), np.eye(3), 0.01),
        (np.zeros(2), np.array([[1.0, 0.5], [0.4, 1.0]]), 0.01),  # not symmetric
        (np.zeros(2), np.array([[1.0, 2.0], [2.0, 1.0]]), 0.01),  # not positive definite
        (np.zeros(2), np.diag([1.0, 0.0]), 0.01),  # singular
        (np.zeros(2), np.eye(2), -0.01),
        (np.zeros(2), np.eye(2), math.inf),
    ],
)
def test_pc_2d_rejects_bad_input(mean, cov, hbr) -> None:
    with pytest.raises(ValueError):
        pc_2d(mean, cov, hbr)


# --- pc_rtn ---------------------------------------------------------------------------


@pytest.mark.parametrize("sigma", [0.05, 0.7071, 3.0])
@pytest.mark.parametrize("hbr", [0.005, 0.02, 0.5])
def test_pc_rtn_isotropic_reduces_to_phase8(sigma: float, hbr: float) -> None:
    s = RtnSigma(sigma, sigma, sigma)
    miss = float(np.linalg.norm(R_B - R_A))
    got = pc_rtn(R_A, V_A, R_B, V_B, s, s, hbr)
    assert got == pytest.approx(pc_isotropic(miss, math.sqrt(2.0) * sigma, hbr), rel=1e-10)


def test_pc_rtn_unequal_isotropic_sigmas_add_in_quadrature() -> None:
    sa, sb = RtnSigma(0.3, 0.3, 0.3), RtnSigma(0.4, 0.4, 0.4)
    miss = float(np.linalg.norm(R_B - R_A))
    got = pc_rtn(R_A, V_A, R_B, V_B, sa, sb, 0.02)
    assert got == pytest.approx(pc_isotropic(miss, 0.5, 0.02), rel=1e-10)


def test_pc_rtn_symmetric_in_a_and_b() -> None:
    sa, sb = RtnSigma(0.1, 0.9, 0.2), RtnSigma(0.3, 0.4, 0.05)
    ab = pc_rtn(R_A, V_A, R_B, V_B, sa, sb, 0.02)
    ba = pc_rtn(R_B, V_B, R_A, V_A, sb, sa, 0.02)
    assert ab == pytest.approx(ba, rel=1e-10)
    assert ab > 1e-6


def _head_on_geometry(dx: float, dz: float):
    """A at +x moving +y; B crosses head-on (moving -y) offset by (dx, 0, dz).

    The relative velocity is along y, which is A's in-track direction and minus
    B's in-track direction (exactly, for any dx, dz). So the encounter plane is
    the x-z plane: radial (x) and cross-track (z) of A.
    """
    r_a = np.array([7000.0, 0.0, 0.0])
    v_a = np.array([0.0, 7.5, 0.0])
    r_b = np.array([7000.0 + dx, 0.0, dz])
    v_b = np.array([0.0, -7.5, 0.0])
    return r_a, v_a, r_b, v_b


def test_pc_rtn_in_track_sigma_is_irrelevant_for_head_on() -> None:
    state = _head_on_geometry(0.05, 0.02)
    base = pc_rtn(*state, RtnSigma(0.1, 0.1, 0.3), RtnSigma(0.1, 0.1, 0.3), 0.02)
    for st in (0.001, 1.0, 100.0):
        sigma = RtnSigma(0.1, st, 0.3)
        assert pc_rtn(*state, sigma, sigma, 0.02) == pytest.approx(base, rel=1e-9)


def test_pc_rtn_maps_radial_and_crosstrack_onto_the_plane() -> None:
    # Hand mapping: plane x = radial, plane y = cross-track (up to sign).
    dx, dz = 0.05, 0.02
    state = _head_on_geometry(dx, dz)
    sigma = RtnSigma(0.04, 5.0, 0.3)
    got = pc_rtn(*state, sigma, sigma, 0.02)
    # B's radial axis is tilted by dz / 7000 rad from A's; that changes Pc by far less than 1e-6.
    expected = pc_2d(np.array([dx, dz]), np.diag([2 * 0.04**2, 2 * 0.3**2]), 0.02)
    assert got == pytest.approx(expected, rel=1e-6)
    swapped = pc_2d(np.array([dx, dz]), np.diag([2 * 0.3**2, 2 * 0.04**2]), 0.02)
    assert abs(got - swapped) > 0.1 * got  # the check can tell radial from cross-track


def test_pc_rtn_matches_3d_monte_carlo() -> None:
    """Sample each object's RTN error in 3D, then count straight-line passes inside the radius."""
    sa, sb, hbr, n = RtnSigma(0.05, 0.6, 0.2), RtnSigma(0.15, 0.3, 0.1), 0.1, 2_000_000
    rng = np.random.default_rng(42)
    err_a = (rng.standard_normal((n, 3)) * sa.as_array_km()) @ _hand_rtn_rows(R_A, V_A)
    err_b = (rng.standard_normal((n, 3)) * sb.as_array_km()) @ _hand_rtn_rows(R_B, V_B)
    rel = (R_B - R_A) + err_b - err_a
    v_hat = (V_B - V_A) / np.linalg.norm(V_B - V_A)
    closest = rel - np.outer(rel @ v_hat, v_hat)  # straight-line closest approach
    p_mc = float(np.mean(np.einsum("ij,ij->i", closest, closest) <= hbr * hbr))
    se = math.sqrt(p_mc * (1 - p_mc) / n)
    assert p_mc > 0.001
    assert abs(pc_rtn(R_A, V_A, R_B, V_B, sa, sb, hbr) - p_mc) < 3 * se


def test_pc_params_dispatch() -> None:
    miss = float(np.linalg.norm(R_B - R_A))
    iso = PcParams(sigma_km=0.4, hbr_km=0.02)
    assert iso.pc_for_states(R_A, V_A, R_B, V_B, miss) == pc_isotropic(miss, 0.4, 0.02)
    sigma = RtnSigma(0.1, 0.5, 0.2)
    rtn = PcParams(hbr_km=0.02, sigma_rtn=sigma)
    assert rtn.pc_for_states(R_A, V_A, R_B, V_B, miss) == pc_rtn(
        R_A, V_A, R_B, V_B, sigma, sigma, 0.02
    )
