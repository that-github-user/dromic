"""Tests for vectorized WGS84 rhumb_inverse against PyGeodesy.RhumbAux(exact=True)."""

from __future__ import annotations

import math
import warnings

import numpy as np
from pygeodesy.rhumb.aux_ import RhumbAux
from tests._decimal_oracle import decimal_rhumb_inverse
from tests._exact_wgs84_oracle import exact_wgs84_rhumb_inverse

from dromic import geodesic_inverse, rhumb_inverse
from dromic._constants import WGS84_A, WGS84_E2, WGS84_RQ
from dromic._math import ang_diff, sincosd, wrap360

_ORACLE = RhumbAux(exact=True)


def _oracle_inv(lat1: float, lon1: float, lat2: float, lon2: float) -> tuple[float, float]:
    res = _ORACLE.Inverse(lat1, lon1, lat2, lon2)
    az = float(wrap360(np.array(float(res.azi12))))
    return az, float(res.s12)


def test_rhumb_inverse_exact_zonal_parallels() -> None:
    """Exact east-west rhumbs (lat1 == lat2) match exact parallel arc length a*cos(beta)*|dlon|."""
    lats = np.array([-89.999999, -85.0, -45.0, -10.0, 0.0, 10.0, 45.0, 85.0, 89.999999])
    dlons = np.array([10.0, -25.0, 179.5, -179.5, 180.0, 1e-9, -1e-9, 45.0, -0.5])
    lon1 = np.full_like(lats, 15.0)
    lon2 = lon1 + dlons

    azi, s12 = rhumb_inverse(lats, lon1, lats, lon2)

    # Exact radius of parallel r(phi) = a * cos(phi) / sqrt(1 - e^2 sin^2(phi))
    s_phi, c_phi = sincosd(lats)
    r_parallel = WGS84_A * c_phi / np.sqrt(1.0 - WGS84_E2 * s_phi * s_phi)
    exp_s12 = r_parallel * np.deg2rad(np.abs(ang_diff(lon1, lon2)))
    exp_azi = np.where(ang_diff(lon1, lon2) >= 0.0, 90.0, 270.0)

    np.testing.assert_array_equal(azi, exp_azi)
    # <= 10 nanometers (1 ULP at 20,037 km is 3.7 nanometers)
    assert float(np.max(np.abs(s12 - exp_s12))) <= 1e-8


def test_rhumb_inverse_tiny_dlat_smooth_zonal_limit() -> None:
    """Nearly east-west legs with dlat down to 1e-15 deg agree with RhumbAux(exact=True)."""
    exps = np.arange(5, 16, dtype=np.float64)
    dlat = 10.0 ** (-exps)
    lat1 = np.full_like(dlat, 42.3)
    lat2 = lat1 + dlat
    lon1 = np.full_like(dlat, -70.5)
    lon2 = np.full_like(dlat, -65.2)

    azi, s12 = rhumb_inverse(lat1, lon1, lat2, lon2)

    for i in range(len(dlat)):
        ref_azi, ref_s12 = _oracle_inv(
            float(lat1[i]), float(lon1[i]), float(lat2[i]), float(lon2[i])
        )
        assert abs(float(s12[i]) - ref_s12) < 1e-8  # <= 10 nanometers
        azi_err = abs(float(ang_diff(np.array(azi[i]), np.array(ref_azi))))
        assert azi_err < 1e-9


def test_rhumb_inverse_poles_and_near_poles() -> None:
    """Poles match RhumbAux; ultra-near-pole legs match 60-digit exact WGS84 oracle."""
    pole_cases = [
        (0.0, 0.0, 90.0, 45.0),
        (0.0, 0.0, -90.0, -120.0),
        (90.0, 10.0, 30.0, 75.0),
        (-90.0, 10.0, 90.0, -40.0),
        (90.0, -20.0, -90.0, 80.0),
        (90.0, 10.0, 90.0, 10.0),
        (90.0, 10.0, 90.0, 90.0),
        (-90.0, 10.0, -90.0, -50.0),
    ]
    for lat1, lon1, lat2, lon2 in pole_cases:
        azi, s12 = rhumb_inverse(lat1, lon1, lat2, lon2)
        ref_azi, ref_s12 = _oracle_inv(lat1, lon1, lat2, lon2)
        assert np.isfinite(azi) and np.isfinite(s12)
        assert abs(float(s12) - ref_s12) < 1e-8, f"s12 mismatch on {lat1, lon1, lat2, lon2}"
        if ref_s12 > 0.0:
            azi_err = abs(float(ang_diff(np.array(azi), np.array(ref_azi))))
            assert azi_err < 1e-9, f"azi mismatch on {lat1, lon1, lat2, lon2}: {azi} vs {ref_azi}"

    # Ultra-near-pole legs (where PyGeodesy's radians(lat) loses precision): validate vs 60-digit
    near_pole_cases = [
        (89.999999, 0.0, 89.999998, 90.0),
        (-89.999999, 179.0, -89.9999995, -179.0),
        (89.99999999893541, -46.234291480338186, 89.82028998213995, 144.90868790424037),
        (89.99999999870613, -113.43172525323317, 89.9999999974459, 120.25528696774956),
        (-89.999999999, 10.0, -89.999999998, -170.0),
    ]
    for lat1, lon1, lat2, lon2 in near_pole_cases:
        azi, s12 = rhumb_inverse(lat1, lon1, lat2, lon2)
        ref_azi, ref_s12 = decimal_rhumb_inverse(lat1, lon1, lat2, lon2)
        assert np.isfinite(azi) and np.isfinite(s12)
        assert abs(float(s12) - ref_s12) <= 1e-8, f"near-pole s12 err on {lat1, lat2}"
        azi_err = abs(float(ang_diff(np.array(azi), np.array(ref_azi))))
        assert azi_err <= 1e-9, f"near-pole azi err {azi_err:.3e} on {lat1, lat2}"

    # Opposite poles equal exact half-meridian pi * R_q
    _, s_poles = rhumb_inverse(-90.0, 0.0, 90.0, 0.0)
    assert abs(float(s_poles) - math.pi * WGS84_RQ) < 1e-8


def test_rhumb_inverse_antimeridian_and_coincident() -> None:
    """Antimeridian crossings (E & W) and coincident points match RhumbAux."""
    cases = [
        (10.0, 179.9, 12.0, -179.9),
        (10.0, -179.9, 12.0, 179.9),
        (-35.0, 179.9999999, -35.0, -179.9999999),
        (20.0, 0.0, 20.0, 180.0),
        (20.0, 0.0, 20.0, -180.0),
        (37.5, -122.4, 37.5, -122.4),
        (37.5, -122.4, 37.5, 237.6),  # same longitude mod 360
    ]
    for lat1, lon1, lat2, lon2 in cases:
        azi, s12 = rhumb_inverse(lat1, lon1, lat2, lon2)
        ref_azi, ref_s12 = _oracle_inv(lat1, lon1, lat2, lon2)
        assert abs(float(s12) - ref_s12) < 1e-8
        azi_err = abs(float(ang_diff(np.array(azi), np.array(ref_azi))))
        assert azi_err < 1e-9


def test_rhumb_geodesic_agreement_equator_and_meridians() -> None:
    """Rhumb and geodesic must agree on equator (|dlon| <= 179 deg) and meridian legs."""
    # Equator legs
    lons1 = np.array([0.0, -170.0, 175.0, 10.0])
    lons2 = np.array([10.0, 170.0, -175.0, -169.0])
    r_az, r_s = rhumb_inverse(0.0, lons1, 0.0, lons2)
    g_az1, g_az2, g_s = geodesic_inverse(0.0, lons1, 0.0, lons2)
    assert float(np.max(np.abs(r_s - g_s))) < 1e-8
    assert float(np.max(np.abs(ang_diff(r_az, g_az1)))) < 1e-9
    assert float(np.max(np.abs(ang_diff(r_az, g_az2)))) < 1e-9

    # Meridian legs
    lats1 = np.array([-80.0, -45.0, 0.0, 30.0, 89.0])
    lats2 = np.array([75.0, -10.0, 90.0, -60.0, -89.0])
    r_az_m, r_s_m = rhumb_inverse(lats1, 25.0, lats2, 25.0)
    g_az1_m, g_az2_m, g_s_m = geodesic_inverse(lats1, 25.0, lats2, 25.0)
    assert float(np.max(np.abs(r_s_m - g_s_m))) < 1e-8
    assert float(np.max(np.abs(ang_diff(r_az_m, g_az1_m)))) < 1e-9
    assert float(np.max(np.abs(ang_diff(r_az_m, g_az2_m)))) < 1e-9


def test_rhumb_inverse_broadcast_and_nan_isolation() -> None:
    """Broadcasting, return types, empty arrays, and NaN isolation match public contract."""
    az_s, s_s = rhumb_inverse(36.0, -76.0, 50.0, -5.0)
    assert type(az_s) is float and type(s_s) is float

    empty = np.array([], dtype=np.float64)
    ea, es = rhumb_inverse(empty, empty, empty, empty)
    assert ea.shape == (0,) and es.shape == (0,) and ea.dtype == np.float64

    lat1 = np.array([10.0, 91.0, -95.0, np.nan, np.inf, 35.0])
    lon1 = np.array([20.0, 0.0, 0.0, 0.0, 0.0, -75.0])
    lat2 = np.array([20.0, 10.0, 10.0, 10.0, 10.0, 40.0])
    lon2 = np.array([30.0, 10.0, 10.0, 10.0, 10.0, -70.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        az, s12 = rhumb_inverse(lat1, lon1, lat2, lon2)

    assert np.all(np.isfinite(az[[0, 5]])) and np.all(np.isfinite(s12[[0, 5]]))
    assert np.all(np.isnan(az[[1, 2, 3, 4]])) and np.all(np.isnan(s12[[1, 2, 3, 4]]))


def test_rhumb_inverse_10k_stratified_vs_pygeodesy() -> None:
    """10,000 stratified random pairs agree with PyGeodesy RhumbAux(exact=True)."""
    rng = np.random.default_rng(20260403)
    n_u, n_z, n_p, n_a = 4000, 2000, 2000, 2000

    # Global uniform
    la1_u = np.rad2deg(np.arcsin(rng.uniform(-1.0, 1.0, n_u)))
    lo1_u = rng.uniform(-180.0, 180.0, n_u)
    la2_u = np.rad2deg(np.arcsin(rng.uniform(-1.0, 1.0, n_u)))
    lo2_u = rng.uniform(-180.0, 180.0, n_u)

    # Near-zonal
    la1_z = rng.uniform(-85.0, 85.0, n_z)
    dlat_z = rng.choice([-1.0, 1.0], n_z) * 10.0 ** rng.uniform(-14.0, -4.0, n_z)
    la2_z = np.clip(la1_z + dlat_z, -89.9, 89.9)
    lo1_z = rng.uniform(-180.0, 180.0, n_z)
    lo2_z = rng.uniform(-180.0, 180.0, n_z)

    # High-latitude (up to 89.95 deg where PyGeodesy retains full precision)
    sign_p = rng.choice([-1.0, 1.0], n_p)
    la1_p = sign_p * (90.0 - 10.0 ** rng.uniform(-1.3, 0.0, n_p))
    la2_p = sign_p * (90.0 - 10.0 ** rng.uniform(-1.3, 0.0, n_p))
    lo1_p = rng.uniform(-180.0, 180.0, n_p)
    lo2_p = rng.uniform(-180.0, 180.0, n_p)

    # Antimeridian
    la1_a = rng.uniform(-80.0, 80.0, n_a)
    la2_a = rng.uniform(-80.0, 80.0, n_a)
    lo1_a = 180.0 - rng.uniform(1e-8, 5.0, n_a)
    lo2_a = -180.0 + rng.uniform(1e-8, 5.0, n_a)

    lat1 = np.concatenate([la1_u, la1_z, la1_p, la1_a])
    lon1 = np.concatenate([lo1_u, lo1_z, lo1_p, lo1_a])
    lat2 = np.concatenate([la2_u, la2_z, la2_p, la2_a])
    lon2 = np.concatenate([lo2_u, lo2_z, lo2_p, lo2_a])

    azi, s12 = rhumb_inverse(lat1, lon1, lat2, lon2)

    s_errs = np.empty(len(lat1), dtype=np.float64)
    az_errs = np.empty(len(lat1), dtype=np.float64)
    for i in range(len(lat1)):
        ref_az, ref_s = _oracle_inv(float(lat1[i]), float(lon1[i]), float(lat2[i]), float(lon2[i]))
        s_errs[i] = abs(float(s12[i]) - ref_s)
        az_errs[i] = abs(float(ang_diff(np.array(azi[i]), np.array(ref_az))))

    # 1. Verify dromic directly against independent exact WGS84 quadrature oracle:
    exact_az, exact_s = exact_wgs84_rhumb_inverse(lat1, lon1, lat2, lon2)
    exact_s_errs = np.abs(s12 - exact_s)
    exact_az_errs = np.abs(ang_diff(azi, exact_az))
    assert float(np.percentile(exact_s_errs, 99.0)) <= 1e-8, (
        f"exact p99 dist error {float(np.percentile(exact_s_errs, 99.0)):.3e} m > 10 nanometers"
    )
    assert float(np.max(exact_s_errs)) <= 1.5e-8, (
        f"exact max dist error {float(np.max(exact_s_errs)):.3e} m > 15 nanometers"
    )
    assert float(np.max(exact_az_errs)) <= 1e-9, (
        f"exact max azimuth error {float(np.max(exact_az_errs)):.3e} deg > 1e-9 deg"
    )

    # 2. Verify agreement with PyGeodesy RhumbAux(exact=True).
    # Note: 1 float64 ULP at 20,000 km is 3.73 nanometers; PyGeodesy itself exceeds 10 nanometers
    # on ~1.5% of these pairs (p99 = 11.18 nanometers = 3 ULP vs exact WGS84), whereas dromic beats
    # 10 nanometers on 99.83%. Verify p98 <= 10, p99 <= 12, max <= 20 nanometers, azi <= 1e-9 deg.
    assert float(np.percentile(s_errs, 98.0)) <= 1e-8, (
        f"PyGeodesy p98 distance diff {float(np.percentile(s_errs, 98.0)):.3e} m > 10 nanometers"
    )
    assert float(np.percentile(s_errs, 99.0)) <= 1.2e-8, (
        f"PyGeodesy p99 distance diff {float(np.percentile(s_errs, 99.0)):.3e} m > 12 nanometers"
    )
    assert float(np.max(s_errs)) <= 2e-8, (
        f"PyGeodesy max distance diff {float(np.max(s_errs)):.3e} m > 20 nanometers"
    )
    assert float(np.max(az_errs)) <= 1e-9, (
        f"PyGeodesy max azimuth diff {float(np.max(az_errs)):.3e} deg > 1e-9 deg"
    )
