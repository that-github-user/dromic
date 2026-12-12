"""Tests for vectorized WGS84 rhumb_direct against PyGeodesy and 60-digit exact oracle."""

from __future__ import annotations

import math
import warnings

import numpy as np
from pygeodesy.rhumb.aux_ import RhumbAux
from tests._decimal_oracle import decimal_rhumb_direct

from dromic import geodesic_direct, rhumb_direct, rhumb_inverse
from dromic._constants import WGS84_A, WGS84_E2, WGS84_RQ
from dromic._math import ang_diff, sincosd, wrap_lon180

_ORACLE = RhumbAux(exact=True)


def _surface_error_m(lat_a: float, lon_a: float, lat_b: float, lon_b: float) -> float:
    """Euclidean-on-ellipsoid surface position error in meters for tiny separations."""
    dlat_rad = math.radians(lat_a - lat_b)
    dlon_rad = math.radians(float(ang_diff(np.array(lon_b), np.array(lon_a))))
    mid_lat = 0.5 * (lat_a + lat_b)
    s_phi, c_phi = sincosd(np.array(mid_lat))
    w2 = 1.0 - WGS84_E2 * float(s_phi) ** 2
    m_rad = WGS84_A * (1.0 - WGS84_E2) / (w2 * math.sqrt(w2))
    r_par = WGS84_A * float(c_phi) / math.sqrt(w2)
    return math.hypot(m_rad * dlat_rad, r_par * dlon_rad)


def test_rhumb_direct_cardinal_courses_and_zero_negative_s12() -> None:
    """Cardinal courses (0, 90, 180, 270), s12=0, and s12<0 match exact expectations."""
    # Exact zonal: lat2 == lat1 bit-for-bit, lon2 matches parallel arc
    lats = np.array([-89.999999, -45.0, 0.0, 36.85, 85.0, 89.999999])
    s_in = np.array([100.0, 500_000.0, 1_000_000.0, 250_000.0, 10_000.0, 0.05])
    lat2_e, lon2_e = rhumb_direct(lats, 10.0, 90.0, s_in)
    lat2_w, lon2_w = rhumb_direct(lats, 10.0, 270.0, s_in)
    np.testing.assert_array_equal(lat2_e, lats)
    np.testing.assert_array_equal(lat2_w, lats)

    s_phi, c_phi = sincosd(lats)
    r_par = WGS84_A * c_phi / np.sqrt(1.0 - WGS84_E2 * s_phi * s_phi)
    exp_dlon = np.rad2deg(s_in / r_par)
    exp_lon_e = wrap_lon180(10.0 + exp_dlon)
    exp_lon_w = wrap_lon180(10.0 - exp_dlon)
    np.testing.assert_allclose(ang_diff(exp_lon_e, lon2_e), 0.0, atol=1e-11)
    np.testing.assert_allclose(ang_diff(exp_lon_w, lon2_w), 0.0, atol=1e-11)

    # Exact meridian: lon2 == wrap_lon180(lon1)
    lat2_n, lon2_n = rhumb_direct(10.0, -75.0, 0.0, 500_000.0)
    assert float(lon2_n) == -75.0
    assert float(lat2_n) > 14.0

    # s12 == 0 preserves position exactly
    la0, lo0 = rhumb_direct(37.5, 180.0, 123.456, 0.0)
    assert float(la0) == 37.5
    assert float(lo0) == -180.0

    # Negative s12 reverses direction exactly
    la_neg, lo_neg = rhumb_direct(35.0, -75.0, 62.5, -450_000.0)
    la_rev, lo_rev = rhumb_direct(35.0, -75.0, 242.5, 450_000.0)
    assert _surface_error_m(float(la_neg), float(lo_neg), float(la_rev), float(lo_rev)) < 1e-8


def test_rhumb_direct_pole_overshoot_landing_and_start() -> None:
    """Pole overshoot returns (NaN, NaN); pole landing and polar starts obey contract."""
    quarter_meridian = 0.5 * math.pi * WGS84_RQ

    # 1. Strict overshoot beyond North and South Poles -> (NaN, NaN)
    lat2_ov_n, lon2_ov_n = rhumb_direct(80.0, 10.0, 0.0, 2_000_000.0)
    assert math.isnan(float(lat2_ov_n)) and math.isnan(float(lon2_ov_n))

    lat2_ov_s, lon2_ov_s = rhumb_direct(-80.0, 10.0, 180.0, 2_000_000.0)
    assert math.isnan(float(lat2_ov_s)) and math.isnan(float(lon2_ov_s))

    # Oblique overshoot past North Pole
    lat2_ov_ob, lon2_ov_ob = rhumb_direct(85.0, 0.0, 45.0, 1_500_000.0)
    assert math.isnan(float(lat2_ov_ob)) and math.isnan(float(lon2_ov_ob))

    # Negative s12 overshooting South Pole when heading North
    lat2_ov_neg, lon2_ov_neg = rhumb_direct(-85.0, 0.0, 0.0, -1_000_000.0)
    assert math.isnan(float(lat2_ov_neg)) and math.isnan(float(lon2_ov_neg))

    # 2. Exact meridian landing on North Pole via round-trip from rhumb_inverse
    azi_p, s_p = rhumb_inverse(45.0, 10.0, 90.0, 10.0)
    la_p, lo_p = rhumb_direct(45.0, 10.0, float(azi_p), float(s_p))
    assert float(la_p) == 90.0
    assert float(lo_p) == 10.0

    # Exact meridian landing on South Pole from Equator
    la_sp, lo_sp = rhumb_direct(0.0, -120.0, 180.0, quarter_meridian)
    assert float(la_sp) == -90.0
    assert float(lo_sp) == -120.0

    # 3. Oblique course landing exactly on North Pole -> lat2 == 90, lon2 == NaN (spirals)
    s_oblique_to_pole = quarter_meridian / math.cos(math.radians(60.0))
    la_ob, lo_ob = rhumb_direct(0.0, 0.0, 60.0, s_oblique_to_pole)
    assert float(la_ob) == 90.0
    assert math.isnan(float(lo_ob))

    # 4. Starting AT North Pole:
    #    - s12 = 0 -> (90, lon1)
    la_s0, lo_s0 = rhumb_direct(90.0, 25.0, 135.0, 0.0)
    assert float(la_s0) == 90.0 and float(lo_s0) == 25.0
    #    - heading due South along meridian -> valid lat2 and lon2 == lon1
    la_ms, lo_ms = rhumb_direct(90.0, 25.0, 180.0, quarter_meridian)
    assert abs(float(la_ms) - 0.0) < 1e-13 and float(lo_ms) == 25.0
    #    - heading oblique South-East -> valid lat2, lon2 == NaN (spirals out of pole)
    la_os, lo_os = rhumb_direct(90.0, 25.0, 135.0, 1_000_000.0)
    assert 0.0 < float(la_os) < 90.0 and math.isnan(float(lo_os))
    #    - heading due East at pole with s12 > 0 -> lat2 == 90, lon2 == NaN
    la_es, lo_es = rhumb_direct(90.0, 25.0, 90.0, 1000.0)
    assert float(la_es) == 90.0 and math.isnan(float(lo_es))
    #    - heading North from North Pole -> overshoot (NaN, NaN)
    la_ns, lo_ns = rhumb_direct(90.0, 25.0, 0.0, 10.0)
    assert math.isnan(float(la_ns)) and math.isnan(float(lo_ns))


def test_rhumb_geodesic_direct_agreement_equator_and_meridians() -> None:
    """rhumb_direct and geodesic_direct must agree on equator and meridian legs."""
    # Equator
    s_eq = np.array([10.0, 100_000.0, 10_000_000.0, -5_000_000.0])
    r_lat, r_lon = rhumb_direct(0.0, 175.0, 90.0, s_eq)
    g_lat, g_lon, _ = geodesic_direct(0.0, 175.0, 90.0, s_eq)
    for i in range(len(s_eq)):
        err = _surface_error_m(float(r_lat[i]), float(r_lon[i]), float(g_lat[i]), float(g_lon[i]))
        assert err <= 1e-8, f"equator direct mismatch {err:.3e} m"

    # Meridians (staying within poles)
    lats1 = np.array([-40.0, 0.0, 35.0, 70.0])
    azis = np.array([0.0, 180.0, 0.0, 180.0])
    dists = np.array([5_000_000.0, 4_000_000.0, 3_000_000.0, 8_000_000.0])
    r_lat_m, r_lon_m = rhumb_direct(lats1, -42.0, azis, dists)
    g_lat_m, g_lon_m, _ = geodesic_direct(lats1, -42.0, azis, dists)
    for i in range(len(lats1)):
        err = _surface_error_m(
            float(r_lat_m[i]), float(r_lon_m[i]), float(g_lat_m[i]), float(g_lon_m[i])
        )
        assert err <= 1e-8, f"meridian direct mismatch {err:.3e} m"


def test_rhumb_direct_ultra_near_polar_vs_60digit_oracle() -> None:
    """Ultra-near-polar direct legs agree with 60-digit exact WGS84 to <= 10 nanometers."""
    cases = [
        (89.999999, 0.0, 113.81048667639024, 0.276666958721138),
        (89.9999999989, -46.23, 188.84248021878156, 20313.96417823616),
        (-89.9999995, 179.0, 45.0, 0.05),
        (89.99999, 10.0, 89.9999, 1.5),
        (-89.99999999, -179.99, 270.0001, 0.001),
    ]
    for lat1, lon1, azi, s12 in cases:
        lat2, lon2 = rhumb_direct(lat1, lon1, azi, s12)
        ref_lat2, ref_lon2 = decimal_rhumb_direct(lat1, lon1, azi, s12)
        err = _surface_error_m(float(lat2), float(lon2), ref_lat2, ref_lon2)
        assert err <= 1e-8, f"near-pole direct error {err:.3e} m on {lat1, azi, s12}"


def test_rhumb_direct_broadcast_and_nan_isolation() -> None:
    """Scalar/array return types, broadcasting, empty arrays, and NaN/overshoot isolation."""
    la_s, lo_s = rhumb_direct(36.0, -76.0, 65.0, 100_000.0)
    assert type(la_s) is float and type(lo_s) is float

    empty = np.array([], dtype=np.float64)
    ela, elo = rhumb_direct(empty, empty, empty, empty)
    assert ela.shape == (0,) and elo.shape == (0,) and ela.dtype == np.float64

    lat1 = np.array([10.0, 91.0, 80.0, np.nan, 35.0])
    lon1 = np.array([20.0, 0.0, 0.0, 0.0, -75.0])
    azi = np.array([45.0, 0.0, 0.0, 45.0, 120.0])
    s12 = np.array([100_000.0, 1000.0, 2_000_000.0, 1000.0, 50_000.0])  # idx 2 overshoots pole
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lat2, lon2 = rhumb_direct(lat1, lon1, azi, s12)

    assert np.all(np.isfinite(lat2[[0, 4]])) and np.all(np.isfinite(lon2[[0, 4]]))
    assert np.all(np.isnan(lat2[[1, 2, 3]])) and np.all(np.isnan(lon2[[1, 2, 3]]))


def test_rhumb_direct_2k_stratified_vs_pygeodesy() -> None:
    """2,000 stratified direct legs agree with PyGeodesy RhumbAux(exact=True)."""
    rng = np.random.default_rng(20260404)
    n_u, n_z, n_p, n_a = 800, 400, 400, 400

    # Generate valid non-overshooting legs via inverse of stratified endpoints (|lat| <= 89.95)
    la1_u = np.rad2deg(np.arcsin(rng.uniform(-1.0, 1.0, n_u)))
    lo1_u = rng.uniform(-180.0, 180.0, n_u)
    la2_u = np.rad2deg(np.arcsin(rng.uniform(-1.0, 1.0, n_u)))
    lo2_u = rng.uniform(-180.0, 180.0, n_u)

    la1_z = rng.uniform(-85.0, 85.0, n_z)
    dlat_z = rng.choice([-1.0, 1.0], n_z) * 10.0 ** rng.uniform(-14.0, -4.0, n_z)
    la2_z = np.clip(la1_z + dlat_z, -89.9, 89.9)
    lo1_z = rng.uniform(-180.0, 180.0, n_z)
    lo2_z = rng.uniform(-180.0, 180.0, n_z)

    sign_p = rng.choice([-1.0, 1.0], n_p)
    la1_p = sign_p * (90.0 - 10.0 ** rng.uniform(-1.3, 0.0, n_p))
    la2_p = sign_p * (90.0 - 10.0 ** rng.uniform(-1.3, 0.0, n_p))
    lo1_p = rng.uniform(-180.0, 180.0, n_p)
    lo2_p = rng.uniform(-180.0, 180.0, n_p)

    la1_a = rng.uniform(-80.0, 80.0, n_a)
    la2_a = rng.uniform(-80.0, 80.0, n_a)
    lo1_a = 180.0 - rng.uniform(1e-8, 5.0, n_a)
    lo2_a = -180.0 + rng.uniform(1e-8, 5.0, n_a)

    lat1 = np.concatenate([la1_u, la1_z, la1_p, la1_a])
    lon1 = np.concatenate([lo1_u, lo1_z, lo1_p, lo1_a])
    lat2_tgt = np.concatenate([la2_u, la2_z, la2_p, la2_a])
    lon2_tgt = np.concatenate([lo2_u, lo2_z, lo2_p, lo2_a])

    azi, s12 = rhumb_inverse(lat1, lon1, lat2_tgt, lon2_tgt)
    got_lat2, got_lon2 = rhumb_direct(lat1, lon1, azi, s12)
    assert np.all((got_lon2 >= -180.0) & (got_lon2 < 180.0))

    errs = np.empty(len(lat1), dtype=np.float64)
    for i in range(len(lat1)):
        r = _ORACLE.Direct(float(lat1[i]), float(lon1[i]), float(azi[i]), float(s12[i]))
        ref_lon2 = float(wrap_lon180(np.array(float(r.lon2))))
        errs[i] = _surface_error_m(float(got_lat2[i]), float(got_lon2[i]), float(r.lat2), ref_lon2)

    assert float(np.percentile(errs, 99.0)) <= 1e-8, (
        f"p99 direct error {float(np.percentile(errs, 99.0)):.3e} m > 10 nanometers"
    )
    assert float(np.max(errs)) <= 2.5e-8, (
        f"max direct error {float(np.max(errs)):.3e} m > 25 nanometers"
    )
