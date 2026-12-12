"""Tests for degree-exact math, O(n^6) auxiliary latitude series, and DClenshaw."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pygeodesy.auxilats import Aux, AuxLat, AuxPhi
from pygeodesy.ellipsoids import Ellipsoids

from dromic._auxlat import (
    chi_to_mu,
    chi_to_phi,
    chi_to_psi,
    clenshaw_sin6,
    convert_aux,
    dclenshaw_sin6,
    mu_to_chi,
    mu_to_phi,
    phi_to_chi,
    phi_to_mu,
    phi_to_psi,
    psi_to_chi,
    psi_to_phi,
)
from dromic._constants import (
    C_CHI_MU,
    C_CHI_PHI,
    C_MU_CHI,
    C_MU_PHI,
    C_PHI_CHI,
    C_PHI_MU,
    WGS84_E,
    WGS84_RQ,
)
from dromic._math import ang_diff, atan2d, sincosd


def test_sincosd_exact_cardinals_and_near_pole() -> None:
    """sincosd must be exact at multiples of 90 deg and accurate near ±90 deg."""
    degs = np.array([-360.0, -270.0, -180.0, -90.0, 0.0, 90.0, 180.0, 270.0, 360.0])
    s, c = sincosd(degs)
    np.testing.assert_array_equal(s, [0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0])
    np.testing.assert_array_equal(c, [1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0])

    # Near-pole relative accuracy: cosd(x) == sin(deg2rad(90.0 - x)) to full float64 precision
    deltas = np.array([1e-3, 1e-6, 1e-9, 1e-12])
    lat_near = 90.0 - deltas
    _, c_np = sincosd(lat_near)
    expected = np.sin(np.deg2rad(90.0 - lat_near))
    np.testing.assert_allclose(c_np, expected, rtol=1e-15, atol=0.0)


def test_atan2d_exact_octants_and_infinities() -> None:
    """atan2d must be exact at cardinal/octant angles and handle ±inf cleanly."""
    cases = [
        (0.0, 1.0, 0.0),
        (1.0, 1.0, 45.0),
        (1.0, 0.0, 90.0),
        (1.0, -1.0, 135.0),
        (0.0, -1.0, 180.0),
        (-1.0, 0.0, -90.0),
        (-1.0, 1.0, -45.0),
        (0.0, 0.0, 0.0),
        (1.0, np.inf, 0.0),
        (1.0, -np.inf, 180.0),
        (np.inf, 1.0, 90.0),
        (-np.inf, 1.0, -90.0),
    ]
    ys = np.array([c[0] for c in cases])
    xs = np.array([c[1] for c in cases])
    exp = np.array([c[2] for c in cases])
    np.testing.assert_array_equal(atan2d(ys, xs), exp)


def test_ang_diff_antimeridian_and_tiebreak() -> None:
    """ang_diff preserves sub-ULP antimeridian precision and GeographicLib 2.0+ ±180 signs."""
    from fractions import Fraction

    lon1 = np.array([179.999999999, -179.999999999, 0.0, 0.0, 10.0, -10.0, -179.0, 370.0])
    lon2 = np.array([-179.999999999, 179.999999999, 180.0, -180.0, -170.0, 170.0, 179.0, 10.0])
    got = ang_diff(lon1, lon2)
    exp = []
    for a, b in zip(lon1, lon2, strict=True):
        raw = Fraction(float(b)) - Fraction(float(a))
        diff = raw % 360
        if diff > 180:
            diff -= 360
        elif diff == 180 and raw < 0:
            diff = Fraction(-180)
        exp.append(float(diff))
    np.testing.assert_allclose(got, exp, rtol=0.0, atol=1e-16)


def test_rectifying_radius_matches_pygeodesy() -> None:
    """WGS84 rectifying radius R_q matches PyGeodesy exact Ellipsoid."""
    ellps = Ellipsoids.WGS84
    expected_rq = ellps.L / (math.pi / 2.0)  # QuarterMeridian / (pi/2)
    assert abs(WGS84_RQ - expected_rq) < 1e-9


def test_auxlat_roundtrips_globe_and_near_poles() -> None:
    """Forward + inverse auxiliary latitude conversions round-trip to < 1e-13 deg."""
    k_exps = np.arange(1, 13, dtype=np.float64)
    near_north = 90.0 - 10.0 ** (-k_exps)
    near_south = -near_north
    grid = np.linspace(-90.0, 90.0, 1801)
    lats = np.concatenate([grid, near_north, near_south])

    for fwd, inv in [
        (phi_to_chi, chi_to_phi),
        (phi_to_mu, mu_to_phi),
        (chi_to_mu, mu_to_chi),
        (phi_to_psi, psi_to_phi),
        (chi_to_psi, psi_to_chi),
    ]:
        mid = fwd(lats)
        back = inv(mid)
        max_err = float(np.max(np.abs(back - lats)))
        assert max_err < 1e-13, f"{fwd.__name__}->{inv.__name__} max err {max_err:.3e} deg"


def test_auxlat_matches_pygeodesy_exact_and_analytic_psi() -> None:
    """phi -> chi, mu, psi match PyGeodesy exact AuxLat and exact analytic psi(phi)."""
    aux = AuxLat(Ellipsoids.WGS84)
    k_exps = np.arange(1, 11, dtype=np.float64)
    lats = np.concatenate([np.linspace(-89.5, 89.5, 359), 90.0 - 10.0 ** (-k_exps), [-90.0, 90.0]])

    got_chi = phi_to_chi(lats)
    got_mu = phi_to_mu(lats)
    got_psi = phi_to_psi(lats)

    ref_chi = np.empty_like(lats)
    ref_mu = np.empty_like(lats)
    for i, phi_d in enumerate(lats):
        ang = AuxPhi.fromDegrees(float(phi_d))
        ref_chi[i] = aux.convert(Aux.CHI, ang, exact=True).toDegrees
        ref_mu[i] = aux.convert(Aux.MU, ang, exact=True).toDegrees

    # 3e-14 deg is ~2 ULP at 90 deg (~3.3 nanometers on Earth)
    assert float(np.max(np.abs(got_chi - ref_chi))) < 3e-14
    assert float(np.max(np.abs(got_mu - ref_mu))) < 3e-14

    # Exact analytic isometric latitude psi(phi) = asinh(tan(phi)) - e*atanh(e*sin(phi))
    finite_mask = np.abs(lats) < 90.0
    lat_f = lats[finite_mask]
    s_phi, c_phi = sincosd(lat_f)
    psi_analytic = np.arcsinh(s_phi / c_phi) - WGS84_E * np.arctanh(WGS84_E * s_phi)
    assert float(np.max(np.abs(got_psi[finite_mask] - psi_analytic))) < 2e-14

    # Poles map to ±inf in psi and ±90 in chi/mu
    assert np.isneginf(got_psi[-2]) and np.isposinf(got_psi[-1])
    assert got_chi[-2] == -90.0 and got_chi[-1] == 90.0
    assert got_mu[-2] == -90.0 and got_mu[-1] == 90.0


@pytest.mark.parametrize(
    "coeffs",
    [C_CHI_PHI, C_PHI_CHI, C_MU_PHI, C_PHI_MU, C_MU_CHI, C_CHI_MU],
)
def test_dclenshaw_sin6_divided_diff_and_derivative_limit(coeffs: tuple[float, ...]) -> None:
    """dclenshaw_sin6 matches direct divided difference for large d and derivative as d -> 0."""
    # 1. Well-separated pairs (including opposite poles -90 to +90!)
    eta1_deg = np.array([-90.0, -75.0, -30.0, 0.0, 22.5, 45.0, 89.0])
    eta2_deg = np.array([90.0, 60.0, -10.0, 50.0, 67.5, 46.0, 89.9])
    y1, x1 = sincosd(eta1_deg)
    y2, x2 = sincosd(eta2_deg)
    d = np.deg2rad(eta2_deg - eta1_deg)

    got = dclenshaw_sin6(coeffs, y1, x1, y2, x2, d)
    direct = (clenshaw_sin6(coeffs, y2, x2) - clenshaw_sin6(coeffs, y1, x1)) / d
    np.testing.assert_allclose(got, direct, rtol=1e-13, atol=1e-15)

    # 2. Tiny d -> 0 limit matches exact analytic derivative sum_{k=1..6} 2*k*c_k*cos(2*k*eta)
    base_deg = np.array([-89.999, -60.0, -15.0, 0.0, 30.0, 72.5, 89.999, 90.0])
    yb, xb = sincosd(base_deg)
    eta_rad = np.deg2rad(base_deg)
    exact_deriv = np.zeros_like(eta_rad)
    for k, ck in enumerate(coeffs, start=1):
        exact_deriv += (2 * k) * ck * np.cos(2 * k * eta_rad)

    for d_tiny in [0.0, 1e-15, 1e-12, 1e-9]:
        d_arr = np.full_like(base_deg, d_tiny)
        y2t, x2t = sincosd(base_deg + np.rad2deg(d_arr))
        got_t = dclenshaw_sin6(coeffs, yb, xb, y2t, x2t, d_arr)
        tol = 1e-14 if d_tiny <= 1e-12 else 1e-9
        np.testing.assert_allclose(got_t, exact_deriv, rtol=0.0, atol=tol)


def test_convert_aux_preserves_polar_colatitude_precision() -> None:
    """AuxAngle conversion retains full relative accuracy in cos(chi) near the pole."""
    deltas = np.array([1e-6, 1e-9, 1e-12])
    y_phi, x_phi = sincosd(90.0 - deltas)
    _, x_chi = convert_aux(C_CHI_PHI, y_phi, x_phi)

    # Exact asymptotic limit: as phi -> 90 deg, cos(chi)/cos(phi) -> ((1+e)/(1-e))^(e/2)
    e = WGS84_E
    asymp_ratio = ((1.0 + e) / (1.0 - e)) ** (0.5 * e)
    np.testing.assert_allclose(x_chi / x_phi, asymp_ratio, rtol=1e-10, atol=0.0)
