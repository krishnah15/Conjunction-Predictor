"""Tests for the apogee/perigee pair filter (spec Phase 9, step 3)."""

from __future__ import annotations

import numpy as np
import pytest

from conjunction.filters import (
    AP_PAD_KM,
    MU_EARTH_KM3_S2,
    ap_compatible,
    perigee_apogee_km,
    widen_with_sampled_radii,
)

EARTH_RADIUS_KM = 6378.137


def test_circular_orbit_altitudes() -> None:
    sidereal_rev_per_day = 86400.0 / 86164.0905
    peri, apo = perigee_apogee_km(np.array([15.5, sidereal_rev_per_day]), np.array([0.0, 0.0]))
    np.testing.assert_array_equal(peri, apo)
    assert peri[0] - EARTH_RADIUS_KM == pytest.approx(416.7, abs=0.1)  # ISS-like
    assert peri[1] - EARTH_RADIUS_KM == pytest.approx(35786.0, abs=1.0)  # GEO


def test_kepler_third_law_and_eccentricity() -> None:
    n_rev_day = np.array([14.2, 2.0, 1.1])
    ecc = np.array([0.001, 0.7, 0.3])
    peri, apo = perigee_apogee_km(n_rev_day, ecc)
    a = (peri + apo) / 2.0
    n_rad_s = n_rev_day * 2.0 * np.pi / 86400.0
    np.testing.assert_allclose(np.sqrt(MU_EARTH_KM3_S2 / a**3), n_rad_s, rtol=1e-12)
    np.testing.assert_allclose((apo - peri) / (apo + peri), ecc, rtol=1e-12)
    assert np.all(peri < apo)


def test_ap_compatible_rejects_only_separated_shells() -> None:
    d = 5.0
    gap = d + AP_PAD_KM
    # object 0: 7000-7010 km; object 1 sits exactly at the limit above it;
    # object 2 just beyond; object 3 overlaps; object 4 is far below.
    peri = np.array([7000.0, 7010.0 + gap, 7010.0 + gap + 0.001, 7005.0, 6600.0])
    apo = np.array([7010.0, 7100.0, 7100.0, 7020.0, 6700.0])
    i = np.array([0, 0, 0, 0, 4, 1])
    j = np.array([1, 2, 3, 4, 0, 2])
    keep = ap_compatible(i, j, peri, apo, d)
    np.testing.assert_array_equal(keep, [True, False, True, False, False, True])


def test_ap_compatible_is_symmetric_and_pad_matters() -> None:
    rng = np.random.default_rng(3)
    peri = rng.uniform(6600, 8000, 200)
    apo = peri + rng.uniform(0, 500, 200)
    i, j = np.triu_indices(200, 1)
    a = ap_compatible(i, j, peri, apo, 5.0)
    b = ap_compatible(j, i, peri, apo, 5.0)
    np.testing.assert_array_equal(a, b)
    wider = ap_compatible(i, j, peri, apo, 5.0, pad_km=200.0)
    assert np.all(wider[a])  # a larger pad never rejects more
    assert wider.sum() > a.sum()


def test_widen_with_sampled_radii_covers_excursions() -> None:
    peri = np.array([6700.0, 6800.0, 7000.0])
    apo = np.array([6710.0, 6810.0, 7010.0])
    # object 0 decays 200 km below its mean perigee; object 1 stays inside;
    # object 2 climbs above its apogee but its highest sample is invalid (NaN).
    r = np.array(
        [[6705.0, 6600.0, 6500.0], [6805.0, 6806.0, 6804.0], [7005.0, 7050.0, np.nan]]
    )
    valid = np.isfinite(r)
    pos = np.zeros((3, 3, 3))
    pos[..., 0] = r
    p2, a2 = widen_with_sampled_radii(peri, apo, pos, valid)
    np.testing.assert_allclose(p2, [6500.0, 6800.0, 7000.0])
    np.testing.assert_allclose(a2, [6710.0, 6810.0, 7050.0])
    # A pair with a 6500 km object is no longer rejected against a 6550 km shell.
    peri_x = np.append(p2, 6550.0)
    apo_x = np.append(a2, 6555.0)
    assert ap_compatible(np.array([0]), np.array([3]), peri_x, apo_x, 5.0)[0]
    assert not ap_compatible(np.array([0]), np.array([3]), np.append(peri, 6550.0),
                             np.append(apo, 6555.0), 5.0)[0]


def test_widen_ignores_objects_never_valid() -> None:
    peri, apo = np.array([7000.0]), np.array([7010.0])
    pos = np.full((1, 4, 3), np.nan)
    p2, a2 = widen_with_sampled_radii(peri, apo, pos, np.zeros((1, 4), dtype=bool))
    assert p2[0] == 7000.0 and a2[0] == 7010.0
