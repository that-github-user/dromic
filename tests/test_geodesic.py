"""Tests for WGS84 geodesic_inverse and geodesic_direct wrapper over pyproj.Geod."""

from __future__ import annotations

import array
import math

import numpy as np
import pytest

from dromic import (
    geodesic_azimuth,
    geodesic_azimuth_scalar,
    geodesic_cross_track,
    geodesic_cross_track_scalar,
    geodesic_direct,
    geodesic_direct_scalar,
    geodesic_distance,
    geodesic_distance_scalar,
    geodesic_intermediate,
    geodesic_inverse,
    geodesic_inverse_scalar,
    geodesic_leg_lengths,
    geodesic_path_length,
    geodesic_polygon_area_perimeter,
    get_geodesic_backend,
    get_geodesic_threads,
    set_geodesic_threads,
)
from dromic._math import ang_diff, wrap360, wrap_lon180

try:
    import pyproj
except ImportError:  # zero-pyproj CI job (`test-numpy-only`, free-threaded legs)
    pyproj = None

HAS_PYPROJ = pyproj is not None
requires_pyproj = pytest.mark.skipif(not HAS_PYPROJ, reason="pyproj not installed")

_GEOD = pyproj.Geod(ellps="WGS84") if HAS_PYPROJ else None


@requires_pyproj
def test_lat_lon_swap_proof() -> None:
    """Explicitly prove latitude-first signatures swap to pyproj's lon-first order."""
    # Asymmetric coordinates where lat is valid (10, 25) and lon is > 90 (120, 135).
    # Unswapped calls into pyproj.Geod(lon, lat) would pass 120/135 as latitude!
    lat1, lon1, lat2, lon2 = 10.0, 120.0, 25.0, 135.0
    az1, az2, s12 = geodesic_inverse(lat1, lon1, lat2, lon2)
    ref_az1, ref_az2, ref_s12 = _GEOD.inv(lon1, lat1, lon2, lat2, return_back_azimuth=False)

    assert np.isclose(az1, float(wrap360(np.array(ref_az1))), rtol=0.0, atol=1e-12)
    assert np.isclose(az2, float(wrap360(np.array(ref_az2))), rtol=0.0, atol=1e-12)
    assert np.isclose(s12, ref_s12, rtol=0.0, atol=1.5e-8)

    # Prove swapped coordinates yield a completely different leg
    lat_a, lon_a, lat_b, lon_b = 10.0, 80.0, 20.0, 85.0
    _, _, s_lat_first = geodesic_inverse(lat_a, lon_a, lat_b, lon_b)
    _, _, s_wrong_order = _GEOD.inv(lat_a, lon_a, lat_b, lon_b, return_back_azimuth=False)
    assert abs(float(s_lat_first) - float(s_wrong_order)) > 1e5

    # Direct lat-first swap proof
    d_lat2, d_lon2, d_az2 = geodesic_direct(lat1, lon1, float(az1), float(s12))
    assert np.isclose(d_lat2, lat2, atol=1e-12)
    assert np.isclose(d_lon2, lon2, atol=1e-12)
    assert np.isclose(d_az2, az2, atol=1e-11)


def test_forward_azi2_convention_equator_and_meridian() -> None:
    """azi2 must be the forward azimuth at destination (matching Karney/rhumb on cardinal legs)."""
    # Equator eastbound: azi1 == azi2 == 90
    az1, az2, s12 = geodesic_inverse(0.0, 0.0, 0.0, 10.0)
    assert np.isclose(az1, 90.0, atol=1e-14)
    assert np.isclose(az2, 90.0, atol=1e-14)
    assert s12 > 1_110_000.0

    # Equator westbound: azi1 == azi2 == 270
    az1_w, az2_w, _ = geodesic_inverse(0.0, 10.0, 0.0, 0.0)
    assert np.isclose(az1_w, 270.0, atol=1e-14)
    assert np.isclose(az2_w, 270.0, atol=1e-14)

    # Meridian northbound: azi1 == azi2 == 0
    az1_n, az2_n, _ = geodesic_inverse(10.0, 25.0, 40.0, 25.0)
    assert np.isclose(az1_n, 0.0, atol=1e-14)
    assert np.isclose(az2_n, 0.0, atol=1e-14)

    # Meridian southbound: azi1 == azi2 == 180
    az1_s, az2_s, _ = geodesic_inverse(40.0, 25.0, 10.0, 25.0)
    assert np.isclose(az1_s, 180.0, atol=1e-14)
    assert np.isclose(az2_s, 180.0, atol=1e-14)

    # Direct matches forward azi2 as well
    _, _, daz2_e = geodesic_direct(0.0, 0.0, 90.0, 100_000.0)
    assert np.isclose(daz2_e, 90.0, atol=1e-14)


@requires_pyproj
def test_exact_match_pyproj_batch() -> None:
    """Batch geodesic_inverse and geodesic_direct match pyproj.Geod exactly."""
    rng = np.random.default_rng(20260401)
    n = 10_000
    lat1 = rng.uniform(-90.0, 90.0, size=n)
    lon1 = rng.uniform(-180.0, 180.0, size=n)
    lat2 = rng.uniform(-90.0, 90.0, size=n)
    lon2 = rng.uniform(-180.0, 180.0, size=n)

    az1, az2, s12 = geodesic_inverse(lat1, lon1, lat2, lon2)
    ref_az1, ref_az2, ref_s12 = _GEOD.inv(lon1, lat1, lon2, lat2, return_back_azimuth=False)
    ref_s12_arr = np.asarray(ref_s12, dtype=np.float64) + 0.0
    ref_az1_arr = wrap360(np.asarray(ref_az1, dtype=np.float64))
    ref_az2_arr = wrap360(np.asarray(ref_az2, dtype=np.float64))

    if get_geodesic_backend() == "pyproj":
        np.testing.assert_array_equal(s12, ref_s12_arr)
        np.testing.assert_array_equal(az1, ref_az1_arr)
        np.testing.assert_array_equal(az2, ref_az2_arr)
    else:
        np.testing.assert_allclose(s12, ref_s12_arr, rtol=0.0, atol=1.5e-8, equal_nan=True)
        assert float(np.max(np.abs(ang_diff(az1, ref_az1_arr)))) <= 1e-10
        assert float(np.max(np.abs(ang_diff(az2, ref_az2_arr)))) <= 1e-10
    assert np.all((az1 >= 0.0) & (az1 < 360.0))
    assert np.all((az2 >= 0.0) & (az2 < 360.0))

    d_lat2, d_lon2, d_az2 = geodesic_direct(lat1, lon1, az1, s12)
    ref_lon2, ref_lat2, ref_daz2 = _GEOD.fwd(lon1, lat1, az1, s12, return_back_azimuth=False)
    ref_lat2_arr = np.asarray(ref_lat2, dtype=np.float64) + 0.0
    ref_lon2_arr = wrap_lon180(np.asarray(ref_lon2, dtype=np.float64))
    ref_daz2_arr = wrap360(np.asarray(ref_daz2, dtype=np.float64))

    if get_geodesic_backend() == "pyproj":
        np.testing.assert_array_equal(d_lat2, ref_lat2_arr)
        np.testing.assert_array_equal(d_lon2, ref_lon2_arr)
        np.testing.assert_array_equal(d_az2, ref_daz2_arr)
    else:
        np.testing.assert_allclose(d_lat2, ref_lat2_arr, rtol=0.0, atol=1e-10, equal_nan=True)
        assert float(np.max(np.abs(ang_diff(d_lon2, ref_lon2_arr)))) <= 1e-10
        assert float(np.max(np.abs(ang_diff(d_az2, ref_daz2_arr)))) <= 1e-10
    assert np.all((d_lon2 >= -180.0) & (d_lon2 < 180.0))
    assert np.all((d_az2 >= 0.0) & (d_az2 < 360.0))


@requires_pyproj
def test_nearly_antipodal_and_antimeridian_geodesics() -> None:
    """Nearly antipodal and antimeridian geodesics match pyproj and stay finite."""
    cases = [
        (0.0, 0.0, 0.001, 179.999),
        (0.0, 0.0, 0.0, 180.0),
        (30.0, 10.0, -30.0, -170.0),
        (30.0, 10.0, -29.999999, -169.999999),
        (10.0, 179.9, 10.0, -179.9),
        (10.0, -179.9, 10.0, 179.9),
        (-45.0, 179.9999, -45.0, -179.9999),
    ]
    is_pyproj = get_geodesic_backend() == "pyproj"
    for lat1, lon1, lat2, lon2 in cases:
        az1, az2, s12 = geodesic_inverse(lat1, lon1, lat2, lon2)
        ref_az1, ref_az2, ref_s12 = _GEOD.inv(lon1, lat1, lon2, lat2, return_back_azimuth=False)
        assert np.isfinite(az1) and np.isfinite(az2) and np.isfinite(s12)
        ref_az1_w = float(wrap360(np.array(ref_az1)))
        ref_az2_w = float(wrap360(np.array(ref_az2)))
        if is_pyproj:
            assert az1 == ref_az1_w
            assert az2 == ref_az2_w
            assert s12 == ref_s12
        else:
            assert abs(math.remainder(float(az1) - ref_az1_w, 360.0)) <= 1e-10
            assert abs(math.remainder(float(az2) - ref_az2_w, 360.0)) <= 1e-10
            assert abs(float(s12) - float(ref_s12)) <= 1.5e-8


def test_coincident_zero_negative_s12_and_poles() -> None:
    """Coincident points, s12=0, negative s12, and polar endpoints work cleanly."""
    az1, az2, s12 = geodesic_inverse(37.5, -122.4, 37.5, -122.4)
    assert s12 == 0.0
    assert 0.0 <= float(az1) < 360.0 and 0.0 <= float(az2) < 360.0

    # s12 = 0 direct
    lat2, lon2, az2_d = geodesic_direct(37.5, 180.0, 123.4, 0.0)
    assert lat2 == 37.5
    assert lon2 == -180.0
    assert np.isclose(az2_d, 123.4, atol=1e-14)

    # Negative s12 reverses direction
    lat2_neg, lon2_neg, az2_neg = geodesic_direct(35.0, -75.0, 42.0, -250_000.0)
    lat2_rev, lon2_rev, az2_rev = geodesic_direct(35.0, -75.0, 222.0, 250_000.0)
    assert np.isclose(lat2_neg, lat2_rev, atol=1e-13)
    assert np.isclose(lon2_neg, lon2_rev, atol=1e-13)
    assert np.isclose((float(az2_neg) + 180.0) % 360.0, float(az2_rev), atol=1e-12)

    # Poles
    az1_p, az2_p, s_p = geodesic_inverse(0.0, 0.0, 90.0, 45.0)
    assert np.isclose(az1_p, 0.0, atol=1e-14)
    assert np.isclose(s_p, 10_001_965.72931272, rtol=0.0, atol=1e-8)
    assert 0.0 <= float(az2_p) < 360.0


def test_geodesic_tiny_1d_parity_and_nan_isolation() -> None:
    """Tiny-1D geodesic fast paths (N<=12 inv/dist/azi, N<=10 dir) and batch N<=20 match 0-ULP."""
    rng = np.random.default_rng(20261207)
    base_la1 = np.concatenate(
        [[0.0, 91.0, -90.1, np.nan, 37.5, -0.0], rng.uniform(-89.0, 89.0, 14)]
    )
    base_lo1 = np.concatenate(
        [[180.0, 0.0, 0.0, 0.0, -122.4, np.inf], rng.uniform(-180.0, 180.0, 14)]
    )
    base_la2 = np.concatenate([[0.0, 10.0, 10.0, 10.0, 37.5, 10.0], rng.uniform(-89.0, 89.0, 14)])
    base_lo2 = np.concatenate(
        [[-180.0, 10.0, 10.0, 10.0, -122.4, 10.0], rng.uniform(-180.0, 180.0, 14)]
    )
    base_az = np.concatenate([[90.0, 0.0, 45.0, np.nan, 123.4, 0.0], rng.uniform(0.0, 360.0, 14)])
    base_s = np.concatenate(
        [[0.0, 1000.0, 1000.0, 1000.0, 0.0, np.inf], rng.uniform(-5e5, 5e5, 14)]
    )

    for n in range(1, 21):
        la1 = base_la1[:n].copy()
        lo1 = base_lo1[:n].copy()
        la2 = base_la2[:n].copy()
        lo2 = base_lo2[:n].copy()
        az = base_az[:n].copy()
        s = base_s[:n].copy()

        got_az1, got_az2, got_s12 = geodesic_inverse(la1, lo1, la2, lo2)
        ref_inv = [
            geodesic_inverse_scalar(float(la1[i]), float(lo1[i]), float(la2[i]), float(lo2[i]))
            for i in range(n)
        ]
        ref_az1 = np.array([r[0] for r in ref_inv], dtype=np.float64)
        ref_az2 = np.array([r[1] for r in ref_inv], dtype=np.float64)
        ref_s12 = np.array([r[2] for r in ref_inv], dtype=np.float64)
        got_dist = geodesic_distance(la1, lo1, la2, lo2)
        got_azi = geodesic_azimuth(la1, lo1, la2, lo2)
        np.testing.assert_array_equal(got_dist, got_s12)
        np.testing.assert_array_equal(got_azi, got_az1)

        got_dla, got_dlo, got_daz = geodesic_direct(la1, lo1, az, s)
        ref_dir = [
            geodesic_direct_scalar(float(la1[i]), float(lo1[i]), float(az[i]), float(s[i]))
            for i in range(n)
        ]
        ref_dla = np.array([r[0] for r in ref_dir], dtype=np.float64)
        ref_dlo = np.array([r[1] for r in ref_dir], dtype=np.float64)
        ref_daz = np.array([r[2] for r in ref_dir], dtype=np.float64)

        if get_geodesic_backend() == "pyproj" or (get_geodesic_backend() == "rust" and n == 1):
            np.testing.assert_array_equal(got_az1, ref_az1)
            np.testing.assert_array_equal(got_az2, ref_az2)
            np.testing.assert_array_equal(got_s12, ref_s12)
            np.testing.assert_array_equal(got_dla, ref_dla)
            np.testing.assert_array_equal(got_dlo, ref_dlo)
            np.testing.assert_array_equal(got_daz, ref_daz)
        else:
            np.testing.assert_allclose(got_s12, ref_s12, rtol=0.0, atol=1.5e-8, equal_nan=True)
            for g_ang, r_ang in (
                (got_az1, ref_az1),
                (got_az2, ref_az2),
                (got_dlo, ref_dlo),
                (got_daz, ref_daz),
            ):
                assert np.array_equal(np.isnan(g_ang), np.isnan(r_ang))
                fin = np.isfinite(r_ang)
                if np.any(fin):
                    assert float(np.max(np.abs(ang_diff(g_ang[fin], r_ang[fin])))) <= 1e-10
            np.testing.assert_allclose(got_dla, ref_dla, rtol=0.0, atol=1e-10, equal_nan=True)
        # Check canonical +0.0 on zero values
        for arr in (got_az1, got_az2, got_s12, got_dla, got_dlo, got_daz):
            zeros = arr == 0.0
            if np.any(zeros):
                assert all(math.copysign(1.0, float(v)) == 1.0 for v in arr[zeros])


def test_geodesic_float32_and_aliased_input_safety() -> None:
    """float32 zero-recopy, buffer views, and aliased inputs match 0-ULP without mutating inputs."""
    rng = np.random.default_rng(20261208)
    n = 64
    la1_f32 = rng.uniform(-80.0, 80.0, n).astype(np.float32)
    lo1_f32 = rng.uniform(-180.0, 180.0, n).astype(np.float32)
    la2_f32 = rng.uniform(-80.0, 80.0, n).astype(np.float32)
    lo2_f32 = rng.uniform(-180.0, 180.0, n).astype(np.float32)
    az_f32 = rng.uniform(0.0, 360.0, n).astype(np.float32)
    s_f32 = rng.uniform(1e3, 1e6, n).astype(np.float32)

    la1_f64 = la1_f32.astype(np.float64)
    lo1_f64 = lo1_f32.astype(np.float64)
    la2_f64 = la2_f32.astype(np.float64)
    lo2_f64 = lo2_f32.astype(np.float64)
    az_f64 = az_f32.astype(np.float64)
    s_f64 = s_f32.astype(np.float64)

    # float32 matched-shape batch
    r_az1, r_az2, r_s12 = geodesic_inverse(la1_f64, lo1_f64, la2_f64, lo2_f64)
    g_az1, g_az2, g_s12 = geodesic_inverse(la1_f32, lo1_f32, la2_f32, lo2_f32)
    np.testing.assert_array_equal(g_az1, r_az1)
    np.testing.assert_array_equal(g_az2, r_az2)
    np.testing.assert_array_equal(g_s12, r_s12)

    r_dla, r_dlo, r_daz = geodesic_direct(la1_f64, lo1_f64, az_f64, s_f64)
    g_dla, g_dlo, g_daz = geodesic_direct(la1_f32, lo1_f32, az_f32, s_f32)
    np.testing.assert_array_equal(g_dla, r_dla)
    np.testing.assert_array_equal(g_dlo, r_dlo)
    np.testing.assert_array_equal(g_daz, r_daz)

    # Mixed float64 + float32 must never mutate caller's float64 input
    la1_orig = la1_f64.copy()
    m_az1, m_az2, m_s12 = geodesic_inverse(la1_f64, lo1_f32, la2_f32, lo2_f32)
    np.testing.assert_array_equal(la1_f64, la1_orig)
    np.testing.assert_array_equal(m_az1, r_az1)
    np.testing.assert_array_equal(m_az2, r_az2)
    np.testing.assert_array_equal(m_s12, r_s12)

    # Non-owning buffer protocol input (array.array('d')) must never be mutated
    buf_la1 = array.array("d", la1_f64.tolist())
    buf_lo1 = array.array("d", lo1_f64.tolist())
    buf_la2 = array.array("d", la2_f64.tolist())
    buf_lo2 = array.array("d", lo2_f64.tolist())
    snap_lo1 = list(buf_lo1)
    b_az1, b_az2, b_s12 = geodesic_inverse(buf_la1, buf_lo1, buf_la2, buf_lo2)
    assert list(buf_lo1) == snap_lo1
    np.testing.assert_array_equal(b_az1, r_az1)
    np.testing.assert_array_equal(b_az2, r_az2)
    np.testing.assert_array_equal(b_s12, r_s12)

    # Aliased inputs: geodesic_inverse(a, b, a, b) for both float64 and float32
    a64 = la1_f64.copy()
    b64 = lo1_f64.copy()
    a64_snap = a64.copy()
    b64_snap = b64.copy()
    al_az1, al_az2, al_s12 = geodesic_inverse(a64, b64, a64, b64)
    np.testing.assert_array_equal(a64, a64_snap)
    np.testing.assert_array_equal(b64, b64_snap)
    np.testing.assert_array_equal(al_s12, np.zeros(n, dtype=np.float64))
    assert not np.may_share_memory(al_az1, al_az2)
    assert not np.may_share_memory(al_az1, al_s12)
    assert not np.may_share_memory(al_az2, al_s12)

    a32 = la1_f32.copy()
    b32 = lo1_f32.copy()
    a32_snap = a32.copy()
    b32_snap = b32.copy()
    al32_az1, al32_az2, al32_s12 = geodesic_inverse(a32, b32, a32, b32)
    np.testing.assert_array_equal(a32, a32_snap)
    np.testing.assert_array_equal(b32, b32_snap)
    np.testing.assert_array_equal(al32_az1, al_az1)
    np.testing.assert_array_equal(al32_az2, al_az2)
    np.testing.assert_array_equal(al32_s12, al_s12)

    # Aliased inputs in geodesic_direct(a, b, a, b)
    da_ref = geodesic_direct(a64.copy(), b64.copy(), a64.copy(), np.abs(b64) * 100.0)
    da_got = geodesic_direct(a64, b64, a64, np.abs(b64) * 100.0)
    np.testing.assert_array_equal(a64, a64_snap)
    np.testing.assert_array_equal(b64, b64_snap)
    for g, r in zip(da_got, da_ref, strict=True):
        np.testing.assert_array_equal(g, r)


def test_geodesic_multithreaded_zero_ulp_parity_and_config() -> None:
    """Multi-threaded geodesic batch execution matches 1T 0-ULP and validates parameters."""
    orig_workers, orig_thr = get_geodesic_threads()
    assert (orig_workers, orig_thr) == (1, 16_384)

    with pytest.raises(ValueError, match="workers"):
        set_geodesic_threads(0)
    with pytest.raises(ValueError, match="workers"):
        set_geodesic_threads(-2)
    with pytest.raises(ValueError, match="workers"):
        set_geodesic_threads(True)
    with pytest.raises(ValueError, match="threshold"):
        set_geodesic_threads(2, threshold=0)
    with pytest.raises(ValueError, match="threshold"):
        set_geodesic_threads(2, threshold=False)
    with pytest.raises(ValueError, match="threads"):
        geodesic_inverse(0.0, 0.0, 1.0, 1.0, threads=0)
    with pytest.raises(ValueError, match="threads"):
        geodesic_direct(0.0, 0.0, 45.0, 1000.0, threads=False)

    rng = np.random.default_rng(20261209)
    n = 70_000
    la1 = rng.uniform(-90.0, 90.0, n)
    lo1 = rng.uniform(-180.0, 180.0, n)
    la2 = rng.uniform(-90.0, 90.0, n)
    lo2 = rng.uniform(-180.0, 180.0, n)
    az = rng.uniform(0.0, 360.0, n)
    s = rng.uniform(-1e6, 1e6, n)

    try:
        ref_inv = geodesic_inverse(la1, lo1, la2, lo2, threads=1)
        ref_dir = geodesic_direct(la1, lo1, az, s, threads=1)

        # Explicit threads=4 kwarg above default 16_384 threshold
        kw_inv = geodesic_inverse(la1, lo1, la2, lo2, threads=4)
        kw_dir = geodesic_direct(la1, lo1, az, s, threads=4)
        for g, r in zip(kw_inv, ref_inv, strict=True):
            np.testing.assert_array_equal(g, r)
        for g, r in zip(kw_dir, ref_dir, strict=True):
            np.testing.assert_array_equal(g, r)

        # Global set_geodesic_threads(4)
        set_geodesic_threads(4)
        assert get_geodesic_threads() == (4, 16_384)
        cfg_inv = geodesic_inverse(la1, lo1, la2, lo2)
        cfg_dir = geodesic_direct(la1, lo1, az, s)
        for g, r in zip(cfg_inv, ref_inv, strict=True):
            np.testing.assert_array_equal(g, r)
        for g, r in zip(cfg_dir, ref_dir, strict=True):
            np.testing.assert_array_equal(g, r)

        # 2-D array with invalid/NaN lanes under multi-threading
        set_geodesic_threads(4, threshold=1_000)
        assert get_geodesic_threads() == (4, 1_000)
        la1_2d = la1[:2000].reshape(50, 40).copy()
        lo1_2d = lo1[:2000].reshape(50, 40).copy()
        la2_2d = la2[:2000].reshape(50, 40).copy()
        lo2_2d = lo2[:2000].reshape(50, 40).copy()
        az_2d = az[:2000].reshape(50, 40).copy()
        s_2d = s[:2000].reshape(50, 40).copy()
        la1_2d[0, 0] = 95.0
        lo1_2d[12, 7] = np.nan
        s_2d[33, 19] = np.inf

        ref_2d_inv = geodesic_inverse(la1_2d, lo1_2d, la2_2d, lo2_2d, threads=1)
        mt_2d_inv = geodesic_inverse(la1_2d, lo1_2d, la2_2d, lo2_2d)
        for g, r in zip(mt_2d_inv, ref_2d_inv, strict=True):
            assert g.shape == (50, 40)
            np.testing.assert_array_equal(g, r)

        ref_2d_dir = geodesic_direct(la1_2d, lo1_2d, az_2d, s_2d, threads=1)
        mt_2d_dir = geodesic_direct(la1_2d, lo1_2d, az_2d, s_2d)
        for g, r in zip(mt_2d_dir, ref_2d_dir, strict=True):
            assert g.shape == (50, 40)
            np.testing.assert_array_equal(g, r)
    finally:
        set_geodesic_threads(orig_workers, threshold=orig_thr)


def test_geodesic_distance_scalar_and_batch_bit_identical() -> None:
    """geodesic_distance[_scalar] is 0-ULP identical to geodesic_inverse(...)[2]."""
    assert geodesic_distance_scalar(10.0, 20.0, 30.0, 40.0) == geodesic_inverse(10, 20, 30, 40)[2]
    assert type(geodesic_distance_scalar(10, 20, 30, 40)) is float
    assert math.isnan(geodesic_distance_scalar(95.0, 0.0, 0.0, 0.0))
    assert math.isnan(geodesic_distance_scalar(0.0, math.inf, 0.0, 0.0))
    s0 = geodesic_distance_scalar(37.5, -122.4, 37.5, -122.4)
    assert s0 == 0.0 and math.copysign(1.0, s0) == 1.0

    d_sc = geodesic_distance(10.0, 20.0, 30.0, 40.0)
    assert type(d_sc) is float and d_sc == geodesic_inverse(10.0, 20.0, 30.0, 40.0)[2]
    assert type(geodesic_distance(np.float32(10), 20, np.array(30.0), 40)) is float

    rng = np.random.default_rng(20261211)
    for n in (1, 5, 16, 17, 1000, 70_001):
        la1 = rng.uniform(-90.0, 90.0, n)
        lo1 = rng.uniform(-180.0, 180.0, n)
        la2 = rng.uniform(-90.0, 90.0, n)
        lo2 = rng.uniform(-180.0, 180.0, n)
        if n >= 5:
            la1[1] = 91.0
            lo2[3] = np.nan
            la2[4] = -np.inf
        ref = geodesic_inverse(la1, lo1, la2, lo2)[2]
        got = geodesic_distance(la1, lo1, la2, lo2)
        assert got.shape == (n,) and got.dtype == np.float64
        np.testing.assert_array_equal(got, ref)
        got_t = geodesic_distance(la1, lo1, la2, lo2, threads=4)
        np.testing.assert_array_equal(got_t, ref)

    # Broadcasting 1 -> K and (M, 1) x (1, K) with non-contiguous broadcast views
    la2 = rng.uniform(-80.0, 80.0, 40_000)
    lo2 = rng.uniform(-180.0, 180.0, 40_000)
    np.testing.assert_array_equal(
        geodesic_distance(37.5, -122.4, la2, lo2), geodesic_inverse(37.5, -122.4, la2, lo2)[2]
    )
    la_m = rng.uniform(-80.0, 80.0, (30, 1))
    lo_k = rng.uniform(-180.0, 180.0, (1, 25))
    got_mk = geodesic_distance(la_m, 0.0, 10.0, lo_k)
    assert got_mk.shape == (30, 25)
    np.testing.assert_array_equal(got_mk, geodesic_inverse(la_m, 0.0, 10.0, lo_k)[2])
    empty = geodesic_distance(np.empty(0), np.empty(0), np.empty(0), np.empty(0))
    assert empty.shape == (0,) and empty.dtype == np.float64


def test_geodesic_distance_out_validation_and_aliasing() -> None:
    """geodesic_distance(out=...) fills/returns the exact buffer and survives input aliasing."""
    rng = np.random.default_rng(20261212)
    n = 50
    la1 = rng.uniform(-80.0, 80.0, n)
    lo1 = rng.uniform(-180.0, 180.0, n)
    la2 = rng.uniform(-80.0, 80.0, n)
    lo2 = rng.uniform(-180.0, 180.0, n)
    ref = geodesic_inverse(la1, lo1, la2, lo2)[2]

    buf = np.empty(n)
    res = geodesic_distance(la1, lo1, la2, lo2, out=buf)
    assert res is buf
    np.testing.assert_array_equal(buf, ref)

    alias = lo2.copy()
    res_alias = geodesic_distance(la1, lo1, la2, alias, out=alias)
    assert res_alias is alias
    np.testing.assert_array_equal(alias, ref)
    alias1 = la1.copy()
    geodesic_distance(alias1, lo1, la2, lo2, out=alias1)
    np.testing.assert_array_equal(alias1, ref)

    with pytest.raises(ValueError, match="scalar or 0-D"):
        geodesic_distance(1.0, 2.0, 3.0, 4.0, out=np.empty(1))
    with pytest.raises(ValueError, match="scalar or 0-D"):
        geodesic_distance(np.array(1.0), 2.0, 3.0, 4.0, out=np.empty(()))
    with pytest.raises(TypeError):
        geodesic_distance(la1, lo1, la2, lo2, out=[0.0] * n)  # type: ignore[call-overload]
    with pytest.raises(TypeError):
        geodesic_distance(la1, lo1, la2, lo2, out=np.empty(n, dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        geodesic_distance(la1, lo1, la2, lo2, out=np.empty(n + 1))
    with pytest.raises(ValueError, match="C-contiguous"):
        geodesic_distance(la1, lo1, la2, lo2, out=np.empty(2 * n)[::2])
    ro = np.empty(n)
    ro.flags.writeable = False
    with pytest.raises(ValueError, match="writeable"):
        geodesic_distance(la1, lo1, la2, lo2, out=ro)
    with pytest.raises(ValueError, match="threads"):
        geodesic_distance(la1, lo1, la2, lo2, threads=0)


def test_geodesic_inverse_direct_out_buffers() -> None:
    """out= on geodesic_inverse/direct: identity, parity, NaN lanes, aliasing, validation."""
    rng = np.random.default_rng(20261213)
    n = 40
    la1 = rng.uniform(-80.0, 80.0, n)
    lo1 = rng.uniform(-180.0, 180.0, n)
    la2 = rng.uniform(-80.0, 80.0, n)
    lo2 = rng.uniform(-180.0, 180.0, n)
    la1[2] = 95.0
    lo2[7] = np.nan
    ref_inv = geodesic_inverse(la1, lo1, la2, lo2)

    outs = (np.empty(n), np.empty(n), np.empty(n))
    la2_snap = la2.copy()
    res = geodesic_inverse(la1, lo1, la2, lo2, out=outs)
    np.testing.assert_array_equal(la2, la2_snap)
    assert all(r is o for r, o in zip(res, outs, strict=True))
    for g, r in zip(res, ref_inv, strict=True):
        np.testing.assert_array_equal(g, r)

    # Input aliasing: out=(lat1, lon1, lat2) must not corrupt unread inputs
    a, b, c, d = la1.copy(), lo1.copy(), la2.copy(), lo2.copy()
    res_al = geodesic_inverse(a, b, c, d, out=(a, b, c))
    assert res_al[0] is a and res_al[1] is b and res_al[2] is c
    for g, r in zip(res_al, ref_inv, strict=True):
        np.testing.assert_array_equal(g, r)

    az = rng.uniform(0.0, 360.0, n)
    s = rng.uniform(-1e6, 1e6, n)
    s[5] = np.inf
    ref_dir = geodesic_direct(la1, lo1, az, s)
    douts = (np.empty(n), np.empty(n), np.empty(n))
    s_snap = s.copy()
    dres = geodesic_direct(la1, lo1, az, s, out=douts)
    np.testing.assert_array_equal(s, s_snap)
    assert all(r is o for r, o in zip(dres, douts, strict=True))
    for g, r in zip(dres, ref_dir, strict=True):
        np.testing.assert_array_equal(g, r)
    a2, b2, c2, d2 = la1.copy(), lo1.copy(), az.copy(), s.copy()
    dres_al = geodesic_direct(a2, b2, c2, d2, out=(b2, a2, d2))
    assert dres_al[0] is b2 and dres_al[1] is a2 and dres_al[2] is d2
    for g, r in zip(dres_al, ref_dir, strict=True):
        np.testing.assert_array_equal(g, r)

    # Broadcast + threads with out=
    la_m = rng.uniform(-80.0, 80.0, (300, 1))
    lo_k = rng.uniform(-180.0, 180.0, (1, 250))
    ref_mk = geodesic_inverse(la_m, 0.0, 10.0, lo_k)
    mk_out = (np.empty((300, 250)), np.empty((300, 250)), np.empty((300, 250)))
    geodesic_inverse(la_m, 0.0, 10.0, lo_k, out=mk_out, threads=4)
    for g, r in zip(mk_out, ref_mk, strict=True):
        np.testing.assert_array_equal(g, r)

    # Empty
    e = np.empty(0)
    e_out = (np.empty(0), np.empty(0), np.empty(0))
    assert geodesic_inverse(e, e, e, e, out=e_out)[0] is e_out[0]

    # Validation
    with pytest.raises(ValueError, match="scalar or 0-D"):
        geodesic_inverse(1.0, 2.0, 3.0, 4.0, out=(np.empty(()), np.empty(()), np.empty(())))
    with pytest.raises(ValueError, match="scalar or 0-D"):
        geodesic_direct(1.0, 2.0, 3.0, 4.0, out=(np.empty(1), np.empty(1), np.empty(1)))
    with pytest.raises(ValueError, match="exactly 3 arrays"):
        geodesic_inverse(la1, lo1, la2, lo2, out=(np.empty(n), np.empty(n)))  # type: ignore[arg-type]
    shared = np.empty(n)
    with pytest.raises(ValueError, match="must not share memory"):
        geodesic_inverse(la1, lo1, la2, lo2, out=(shared, shared, np.empty(n)))
    with pytest.raises(TypeError):
        geodesic_inverse(la1, lo1, la2, lo2, out=np.empty((3, n)))  # type: ignore[call-overload]
    with pytest.raises(TypeError):
        geodesic_direct(
            la1, lo1, az, s, out=(np.empty(n), np.empty(n, dtype=np.float32), np.empty(n))
        )
    with pytest.raises(ValueError, match="shape"):
        geodesic_direct(la1, lo1, az, s, out=(np.empty(n), np.empty(n), np.empty(n + 1)))


def test_geodesic_intermediate_modes_and_edges() -> None:
    """geodesic_intermediate matches pyproj/geodesic_direct across n_points/max_del_s modes."""
    lat1, lon1, lat2, lon2 = 37.5, -122.4, 35.6762, 139.6503
    _, _, s12 = geodesic_inverse(lat1, lon1, lat2, lon2)
    az1 = geodesic_inverse(lat1, lon1, lat2, lon2)[0]

    for n in (2, 5, 50):
        lats, lons = geodesic_intermediate(lat1, lon1, lat2, lon2, n_points=n)
        assert lats.shape == (n,) and lons.shape == (n,) and lats.dtype == np.float64
        dists = np.linspace(0.0, s12, n)
        ref_la, ref_lo, _ = geodesic_direct(np.full(n, lat1), np.full(n, lon1), az1, dists)
        np.testing.assert_allclose(lats, ref_la, rtol=0.0, atol=1e-9)
        d_lo = ((lons - ref_lo + 180.0) % 360.0) - 180.0
        assert float(np.max(np.abs(d_lo))) <= 1e-9
        assert np.all((lons >= -180.0) & (lons < 180.0))
        assert lats[0] == lat1 and lats[-1] == lat2
        assert lons[0] == lon1 and lons[-1] == lon2

    # Endpoint inclusion variants
    la_ex, _ = geodesic_intermediate(lat1, lon1, lat2, lon2, n_points=3, include_start=False)
    la_full, _ = geodesic_intermediate(lat1, lon1, lat2, lon2, n_points=4)
    np.testing.assert_allclose(la_ex, la_full[1:], rtol=0.0, atol=1e-12)
    la_s1, lo_s1 = geodesic_intermediate(lat1, lon1, lat2, lon2, n_points=1, include_end=False)
    assert la_s1.tolist() == [lat1] and abs(lo_s1[0] - lon1) <= 1e-12
    la_e1, lo_e1 = geodesic_intermediate(lat1, lon1, lat2, lon2, n_points=1, include_start=False)
    assert abs(la_e1[0] - lat2) <= 1e-12 and abs(lo_e1[0] - lon2) <= 1e-12
    la_m1, _ = geodesic_intermediate(
        lat1, lon1, lat2, lon2, n_points=1, include_start=False, include_end=False
    )
    assert la_m1.shape == (1,)

    e_la, e_lo = geodesic_intermediate(lat1, lon1, lat2, lon2, n_points=0)
    assert e_la.shape == (0,) and e_lo.shape == (0,) and e_la.dtype == np.float64

    # max_del_s mode: ceil(s12 / max_del_s) equal segments
    max_ds = 500_000.0
    n_seg = math.ceil(s12 / max_ds)
    la_d, lo_d = geodesic_intermediate(lat1, lon1, lat2, lon2, max_del_s=max_ds)
    assert la_d.shape == (n_seg + 1,)
    la_n, lo_n = geodesic_intermediate(lat1, lon1, lat2, lon2, n_points=n_seg + 1)
    np.testing.assert_allclose(la_d, la_n, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(lo_d, lo_n, rtol=0.0, atol=1e-12)
    spacing = geodesic_leg_lengths(la_d, lo_d)
    assert float(np.max(spacing)) <= max_ds
    la_i, _ = geodesic_intermediate(
        lat1, lon1, lat2, lon2, max_del_s=max_ds, include_start=False, include_end=False
    )
    assert la_i.shape == (n_seg - 1,)
    big_la, _ = geodesic_intermediate(
        lat1, lon1, lat2, lon2, max_del_s=1e9, include_start=False, include_end=False
    )
    assert big_la.shape == (0,)

    # Coincident endpoints
    c_la, c_lo = geodesic_intermediate(5.0, 5.0, 5.0, 5.0, max_del_s=1000.0)
    assert c_la.tolist() == [5.0, 5.0] and c_lo.tolist() == [5.0, 5.0]
    c1_la, _ = geodesic_intermediate(5.0, 5.0, 5.0, 5.0, max_del_s=1000.0, include_end=False)
    assert c1_la.tolist() == [5.0]
    c0_la, _ = geodesic_intermediate(
        5.0, 5.0, 5.0, 5.0, max_del_s=1000.0, include_start=False, include_end=False
    )
    assert c0_la.shape == (0,)
    cn_la, _ = geodesic_intermediate(5.0, 5.0, 5.0, 5.0, n_points=3)
    assert cn_la.tolist() == [5.0, 5.0, 5.0]

    # Antimeridian / lon normalization / +0.0
    _, am_lo = geodesic_intermediate(0.0, 179.0, 0.0, -179.0, n_points=3)
    assert am_lo.tolist() == [179.0, -180.0, -179.0]
    z_la, z_lo = geodesic_intermediate(-0.0, -0.0, 0.0, 10.0, n_points=2)
    assert math.copysign(1.0, float(z_la[0])) == 1.0
    assert math.copysign(1.0, float(z_lo[0])) == 1.0

    # Domain-invalid inputs -> NaN arrays
    for bad in ((95.0, 0.0, 0.0, 0.0), (0.0, math.nan, 0.0, 0.0), (0.0, 0.0, 0.0, math.inf)):
        nb_la, nb_lo = geodesic_intermediate(*bad, n_points=4)
        assert nb_la.shape == (4,) and np.all(np.isnan(nb_la)) and np.all(np.isnan(nb_lo))
        db_la, _ = geodesic_intermediate(*bad, max_del_s=1000.0)
        assert db_la.shape == (1,) and np.isnan(db_la[0])

    # Argument validation
    with pytest.raises(ValueError, match="Exactly one"):
        geodesic_intermediate(lat1, lon1, lat2, lon2)
    with pytest.raises(ValueError, match="Exactly one"):
        geodesic_intermediate(lat1, lon1, lat2, lon2, n_points=3, max_del_s=1000.0)
    with pytest.raises(ValueError, match="n_points must be >= 0"):
        geodesic_intermediate(lat1, lon1, lat2, lon2, n_points=-1)
    with pytest.raises(ValueError, match="n_points must be an int"):
        geodesic_intermediate(lat1, lon1, lat2, lon2, n_points=True)
    with pytest.raises(ValueError, match="n_points must be an int"):
        geodesic_intermediate(lat1, lon1, lat2, lon2, n_points=2.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_points must be >= 2"):
        geodesic_intermediate(lat1, lon1, lat2, lon2, n_points=1)
    for bad_ds in (0.0, -5.0, math.inf, math.nan, True):
        with pytest.raises(ValueError, match="max_del_s"):
            geodesic_intermediate(lat1, lon1, lat2, lon2, max_del_s=bad_ds)


@requires_pyproj
def test_geodesic_leg_lengths_path_length_and_polygon() -> None:
    """Polyline leg/path lengths and polygon area/perimeter wrap pyproj with clean edges."""
    lats = np.array([0.0, 10.0, 20.0, 15.0])
    lons = np.array([0.0, 5.0, 15.0, 30.0])
    legs = geodesic_leg_lengths(lats, lons)
    ref_legs = geodesic_inverse(lats[:-1], lons[:-1], lats[1:], lons[1:])[2]
    assert legs.shape == (3,) and legs.dtype == np.float64
    np.testing.assert_allclose(legs, ref_legs, rtol=1e-15, atol=1e-8)
    total = geodesic_path_length(lats, lons)
    assert type(total) is float
    assert abs(total - float(np.sum(ref_legs))) <= 1e-6
    assert geodesic_path_length(lats.tolist(), lons.tolist()) == total

    assert geodesic_leg_lengths([], []).shape == (0,)
    assert geodesic_leg_lengths([1.0], [1.0]).shape == (0,)
    assert geodesic_path_length([], []) == 0.0
    assert geodesic_path_length([1.0], [2.0]) == 0.0

    bad_lats = np.array([0.0, 95.0, 20.0, 15.0, 10.0])
    bad_lons = np.array([0.0, 5.0, 15.0, np.nan, 40.0])
    bad_legs = geodesic_leg_lengths(bad_lats, bad_lons)
    assert np.all(np.isnan(bad_legs))
    mixed_legs = geodesic_leg_lengths([0.0, 1.0, 95.0, 2.0, 3.0], [0.0, 1.0, 1.0, 2.0, 3.0])
    assert np.isfinite(mixed_legs[0]) and np.isnan(mixed_legs[1]) and np.isnan(mixed_legs[2])
    assert np.isfinite(mixed_legs[3])
    assert math.isnan(geodesic_path_length(bad_lats, bad_lons))

    with pytest.raises(ValueError, match="1-D arrays of equal length"):
        geodesic_leg_lengths(np.zeros(3), np.zeros(4))
    with pytest.raises(ValueError, match="1-D arrays of equal length"):
        geodesic_path_length(np.zeros((2, 2)), np.zeros((2, 2)))
    with pytest.raises(ValueError, match="1-D arrays of equal length"):
        geodesic_polygon_area_perimeter(np.zeros(3), np.zeros(2))

    # Polygon: 1x1 deg box at equator, CCW positive, CW negative
    p_lats = [0.0, 0.0, 1.0, 1.0]
    p_lons = [0.0, 1.0, 1.0, 0.0]
    area, perim = geodesic_polygon_area_perimeter(p_lats, p_lons)
    ref_area, ref_perim = _GEOD.polygon_area_perimeter(p_lons, p_lats)
    assert type(area) is float and type(perim) is float
    assert area > 0.0
    if get_geodesic_backend() == "pyproj":
        assert area == ref_area and perim == ref_perim
    else:
        assert abs(area - ref_area) <= max(1e-6, 1e-14 * abs(ref_area))
        assert abs(perim - ref_perim) <= 1.5e-8
    cw_area, cw_perim = geodesic_polygon_area_perimeter(p_lats[::-1], p_lons[::-1])
    assert cw_area == -area and cw_perim == perim
    assert geodesic_polygon_area_perimeter([], []) == (0.0, 0.0)
    assert geodesic_polygon_area_perimeter([1.0], [1.0]) == (0.0, 0.0)
    nan_area, nan_perim = geodesic_polygon_area_perimeter([0.0, 95.0, 1.0], [0.0, 1.0, 1.0])
    assert math.isnan(nan_area) and math.isnan(nan_perim)
    inf_area, _ = geodesic_polygon_area_perimeter([0.0, 1.0, 1.0], [0.0, math.inf, 1.0])
    assert math.isnan(inf_area)


def _assert_cross_track_orthogonal(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    lat3: float,
    lon3: float,
    xtd: float,
    atd: float,
    *,
    tol_deg: float = 1e-8,
) -> None:
    """Directly verify intercept orthogonality and distance match (pyproj.Geod when installed)."""
    if _GEOD is not None:
        az1, _, _ = _GEOD.inv(lon1, lat1, lon2, lat2, return_back_azimuth=False)
        plon, plat, az_line = _GEOD.fwd(lon1, lat1, az1, atd, return_back_azimuth=False)
        az_p3, _, r = _GEOD.inv(plon, plat, lon3, lat3, return_back_azimuth=False)
    else:
        az1, _, _ = geodesic_inverse_scalar(lat1, lon1, lat2, lon2)
        plat, plon, az_line = geodesic_direct_scalar(lat1, lon1, az1, atd)
        az_p3, _, r = geodesic_inverse_scalar(plat, plon, lat3, lon3)
    assert abs(abs(xtd) - r) <= 1e-7 * max(1.0, r)
    if r > 1e-6:
        d_az = math.remainder(az_p3 - az_line, 360.0)
        assert abs(abs(d_az) - 90.0) <= tol_deg
        if xtd > 0.0:
            assert d_az > 0.0
        else:
            assert d_az < 0.0


def test_geodesic_cross_track_cardinal_oblique_poles_and_antipodal() -> None:
    """geodesic_cross_track_scalar satisfies sign, symmetry, orthogonality, and edge contracts."""
    # Equatorial eastbound: north is port (-), south is starboard (+)
    x_n, a_n = geodesic_cross_track_scalar(0.0, 0.0, 0.0, 10.0, 1.0, 5.0)
    x_s, a_s = geodesic_cross_track_scalar(0.0, 0.0, 0.0, 10.0, -1.0, 5.0)
    assert type(x_n) is float and type(a_n) is float
    assert x_n < 0.0 and x_s > 0.0 and abs(x_n + x_s) <= 1e-12
    assert abs(a_n - a_s) <= 1e-12
    assert abs(abs(x_n) - geodesic_distance_scalar(0.0, 5.0, 1.0, 5.0)) <= 1e-8
    assert abs(a_n - geodesic_distance_scalar(0.0, 0.0, 0.0, 5.0)) <= 1e-8
    _assert_cross_track_orthogonal(0.0, 0.0, 0.0, 10.0, 1.0, 5.0, x_n, a_n)

    # Behind start point gives negative atd
    x_b, a_b = geodesic_cross_track_scalar(0.0, 0.0, 0.0, 10.0, 1.0, -5.0)
    assert abs(x_b - x_n) <= 1e-9 and abs(a_b + a_n) <= 1e-9

    # Point on track, coincident with p1, coincident with p2
    x_on, a_on = geodesic_cross_track_scalar(0.0, 0.0, 0.0, 10.0, 0.0, 5.0)
    assert abs(x_on) <= 1e-8 and abs(a_on - a_n) <= 1e-8
    x_p1, a_p1 = geodesic_cross_track_scalar(37.5, -122.4, 35.6762, 139.6503, 37.5, -122.4)
    assert x_p1 == 0.0 and a_p1 == 0.0
    assert math.copysign(1.0, x_p1) == 1.0 and math.copysign(1.0, a_p1) == 1.0
    s12_ref = geodesic_distance_scalar(37.5, -122.4, 35.6762, 139.6503)
    x_p2, a_p2 = geodesic_cross_track_scalar(37.5, -122.4, 35.6762, 139.6503, 35.6762, 139.6503)
    assert x_p2 == 0.0 and abs(a_p2 - s12_ref) <= 1e-8

    # Meridional northbound: east is starboard (+), west is port (-)
    xm_e, am_e = geodesic_cross_track_scalar(10.0, 20.0, 40.0, 20.0, 25.0, 22.0)
    xm_w, am_w = geodesic_cross_track_scalar(10.0, 20.0, 40.0, 20.0, 25.0, 18.0)
    assert xm_e > 0.0 and xm_w < 0.0 and abs(xm_e + xm_w) <= 1e-9
    assert abs(am_e - am_w) <= 1e-9
    _assert_cross_track_orthogonal(10.0, 20.0, 40.0, 20.0, 25.0, 22.0, xm_e, am_e)

    # Oblique leg reversal flips xtd sign and complements atd to s12
    la1, lo1, la2, lo2, la3, lo3 = 37.5, -122.4, 51.5, -0.1, 48.8, -60.0
    x_f, a_f = geodesic_cross_track_scalar(la1, lo1, la2, lo2, la3, lo3)
    x_r, a_r = geodesic_cross_track_scalar(la2, lo2, la1, lo1, la3, lo3)
    s_leg = geodesic_distance_scalar(la1, lo1, la2, lo2)
    assert abs(x_f + x_r) <= 1e-7
    assert abs((a_f + a_r) - s_leg) <= 1e-7
    _assert_cross_track_orthogonal(la1, lo1, la2, lo2, la3, lo3, x_f, a_f)

    # Polar overflight, pole query, start/end at pole, antimeridian, near-antipodal (s13 > 15 Mm)
    hard_cases = [
        (80.0, 0.0, 80.0, 180.0, 85.0, 90.0),  # polar overflight
        (80.0, 0.0, 80.0, 180.0, 90.0, 45.0),  # query on North Pole
        (0.0, 0.0, 0.0, 10.0, 90.0, 0.0),  # North Pole vs Equator
        (0.0, 0.0, 0.0, 10.0, -90.0, 0.0),  # South Pole vs Equator
        (90.0, 0.0, 80.0, 45.0, 85.0, 90.0),  # start at North Pole
        (80.0, 45.0, 90.0, 0.0, 85.0, 90.0),  # end at North Pole
        (10.0, 179.0, 10.0, -179.0, 11.0, 180.0),  # antimeridian
        (10.0, 20.0, 15.0, 30.0, -9.9, -159.8),  # near-antipodal (s13 > 19.9 Mm)
        (37.5, -122.4, 35.7, 139.7, -33.9, 151.2),  # far global (> 11.9 Mm)
        (0.0, 0.0, 1.0, 10.0, 89.5, 5.0),  # near 90 deg from leg
    ]
    for c in hard_cases:
        xc, ac = geodesic_cross_track_scalar(*c)
        assert math.isfinite(xc) and math.isfinite(ac)
        _assert_cross_track_orthogonal(*c, xc, ac)

    # Zero-length leg and invalid domains -> (nan, nan)
    for bad in (
        (37.5, -122.4, 37.5, -122.4, 38.0, -121.0),
        (95.0, 0.0, 10.0, 10.0, 5.0, 5.0),
        (0.0, 0.0, -95.0, 10.0, 5.0, 5.0),
        (0.0, 0.0, 10.0, 10.0, 95.0, 5.0),
        (0.0, math.nan, 10.0, 10.0, 5.0, 5.0),
        (0.0, 0.0, 10.0, math.inf, 5.0, 5.0),
        (0.0, 0.0, 10.0, 10.0, 5.0, -math.inf),
    ):
        bx, ba = geodesic_cross_track_scalar(*bad)
        assert math.isnan(bx) and math.isnan(ba)


def test_geodesic_cross_track_random_orthogonality_and_array_out() -> None:
    """200 random global legs pass <=1e-8 deg orthogonality; array/broadcast/out= match scalar."""
    rng = np.random.default_rng(20261218)
    n = 200
    la1 = rng.uniform(-89.5, 89.5, n)
    lo1 = rng.uniform(-180.0, 180.0, n)
    la2 = rng.uniform(-89.5, 89.5, n)
    lo2 = rng.uniform(-180.0, 180.0, n)
    la3 = rng.uniform(-89.5, 89.5, n)
    lo3 = rng.uniform(-180.0, 180.0, n)

    x_arr, a_arr = geodesic_cross_track(la1, lo1, la2, lo2, la3, lo3)
    assert x_arr.shape == (n,) and a_arr.shape == (n,) and x_arr.dtype == np.float64
    for i in range(n):
        xs, as_ = geodesic_cross_track_scalar(
            float(la1[i]), float(lo1[i]), float(la2[i]), float(lo2[i]), float(la3[i]), float(lo3[i])
        )
        assert abs(float(x_arr[i]) - xs) <= 1.5e-8
        assert abs(float(a_arr[i]) - as_) <= 1.5e-8
        _assert_cross_track_orthogonal(
            float(la1[i]),
            float(lo1[i]),
            float(la2[i]),
            float(lo2[i]),
            float(la3[i]),
            float(lo3[i]),
            float(x_arr[i]),
            float(a_arr[i]),
        )

    # Scalar & 0-D unboxing to native float
    xs0, as0 = geodesic_cross_track(0, 0, 0, 10, -1, 5)
    assert type(xs0) is float and type(as0) is float
    xs1, as1 = geodesic_cross_track(np.array(0.0), 0.0, 0.0, 10.0, np.array(-1.0), 5.0)
    assert type(xs1) is float and type(as1) is float and xs1 == xs0 and as1 == as0

    # Hoisted single reference leg -> K query points (2-D broadcast + invalid lane)
    la3_2d = la3[:12].reshape(3, 4).copy()
    lo3_2d = lo3[:12].reshape(3, 4).copy()
    la3_2d[1, 2] = 95.0
    hx, ha = geodesic_cross_track(37.5, -122.4, 35.7, 139.7, la3_2d, lo3_2d)
    assert hx.shape == (3, 4) and ha.shape == (3, 4)
    assert math.isnan(float(hx[1, 2])) and math.isnan(float(ha[1, 2]))
    rx, ra = geodesic_cross_track(
        np.full((3, 4), 37.5),
        np.full((3, 4), -122.4),
        np.full((3, 4), 35.7),
        np.full((3, 4), 139.7),
        la3_2d,
        lo3_2d,
    )
    np.testing.assert_array_equal(hx, rx)
    np.testing.assert_array_equal(ha, ra)

    # Hoisted degenerate / invalid leg fills NaN
    bad_hx, bad_ha = geodesic_cross_track(10.0, 20.0, 10.0, 20.0, la3[:4], lo3[:4])
    assert np.all(np.isnan(bad_hx)) and np.all(np.isnan(bad_ha))
    inv_hx, inv_ha = geodesic_cross_track(95.0, 20.0, 10.0, 20.0, la3[:4], lo3[:4])
    assert np.all(np.isnan(inv_hx)) and np.all(np.isnan(inv_ha))

    # Empty array
    e = np.empty(0)
    ex, ea = geodesic_cross_track(e, e, e, e, e, e)
    assert ex.shape == (0,) and ea.shape == (0,)

    # out= buffer identity, input aliasing (both general and hoisted), and validation
    ox, oa = np.empty(n), np.empty(n)
    gx, ga = geodesic_cross_track(la1, lo1, la2, lo2, la3, lo3, out=(ox, oa))
    assert gx is ox and ga is oa
    np.testing.assert_array_equal(ox, x_arr)
    np.testing.assert_array_equal(oa, a_arr)

    al_la3, al_lo3 = la3.copy(), lo3.copy()
    al_gx, al_ga = geodesic_cross_track(la1, lo1, la2, lo2, al_la3, al_lo3, out=(al_la3, al_lo3))
    assert al_gx is al_la3 and al_ga is al_lo3
    np.testing.assert_array_equal(al_la3, x_arr)
    np.testing.assert_array_equal(al_lo3, a_arr)

    h_al1, h_al2 = la3_2d.copy(), lo3_2d.copy()
    geodesic_cross_track(37.5, -122.4, 35.7, 139.7, h_al1, h_al2, out=(h_al1, h_al2))
    np.testing.assert_array_equal(h_al1, hx)
    np.testing.assert_array_equal(h_al2, ha)

    with pytest.raises(ValueError, match="scalar or 0-D"):
        geodesic_cross_track(0.0, 0.0, 0.0, 10.0, 1.0, 5.0, out=(np.empty(1), np.empty(1)))
    with pytest.raises(ValueError, match="scalar or 0-D"):
        geodesic_cross_track(
            np.array(0.0), 0.0, 0.0, 10.0, 1.0, 5.0, out=(np.empty(()), np.empty(()))
        )
    shared = np.empty(n)
    with pytest.raises(ValueError, match="must not share memory"):
        geodesic_cross_track(la1, lo1, la2, lo2, la3, lo3, out=(shared, shared))
    with pytest.raises(ValueError, match="shape"):
        geodesic_cross_track(la1, lo1, la2, lo2, la3, lo3, out=(np.empty(n), np.empty(n + 1)))
    with pytest.raises(TypeError):
        geodesic_cross_track(
            la1, lo1, la2, lo2, la3, lo3, out=(np.empty(n), np.empty(n, dtype=np.float32))
        )


def test_geodesic_azimuth_scalar_and_batch_contracts() -> None:
    """geodesic_azimuth[_scalar] matches geodesic_inverse(...)[0] across all paths."""
    # Scalar cardinal, oblique, coincident, and invalid cases
    cases = [
        (0.0, 0.0, 10.0, 0.0),  # due North -> +0.0
        (0.0, 0.0, 0.0, 0.0),  # coincident -> +0.0
        (0.0, 0.0, 0.0, 10.0),  # due East -> 90.0
        (10.0, 20.0, -10.0, 20.0),  # due South -> 180.0
        (0.0, 10.0, 0.0, 0.0),  # due West -> 270.0
        (36.85, -76.29, 50.80, -1.09),  # oblique NE
        (50.80, -1.09, 36.85, -76.29),  # oblique SW (negative pyproj -> wrapped to [0, 360))
        (35.0, 179.0, 35.0, -179.0),  # antimeridian
    ]
    for la1_s, lo1_s, la2_s, lo2_s in cases:
        ref = geodesic_inverse_scalar(la1_s, lo1_s, la2_s, lo2_s)[0]
        got_sc = geodesic_azimuth_scalar(la1_s, lo1_s, la2_s, lo2_s)
        got_u = geodesic_azimuth(la1_s, lo1_s, la2_s, lo2_s)
        assert type(got_sc) is float and type(got_u) is float
        assert got_sc == ref and got_u == ref
        assert 0.0 <= got_sc < 360.0
        if got_sc == 0.0:
            assert math.copysign(1.0, got_sc) == 1.0
            assert math.copysign(1.0, got_u) == 1.0

    # Non-float scalar coercion & 0-D ndarray unboxing
    a_int = geodesic_azimuth_scalar(0, 0, 0, 1)  # type: ignore[arg-type]
    a_0d = geodesic_azimuth(np.array(0.0), 0, np.array(0.0), np.int64(1))
    assert type(a_int) is float and type(a_0d) is float and a_int == a_0d == 90.0

    # Domain-invalid scalars -> NaN
    for bad in [
        (91.0, 0.0, 0.0, 1.0),
        (0.0, 0.0, -90.1, 1.0),
        (0.0, math.nan, 0.0, 1.0),
        (0.0, 0.0, 0.0, math.inf),
        (0.0, -math.inf, 0.0, 1.0),
    ]:
        assert math.isnan(geodesic_azimuth_scalar(*bad))
        assert math.isnan(geodesic_azimuth(*bad))

    # Tiny-1D fast path (N = 8 <= 16)
    rng = np.random.default_rng(20261206)
    t_la1 = rng.uniform(-89.0, 89.0, 8)
    t_lo1 = rng.uniform(-180.0, 180.0, 8)
    t_la2 = rng.uniform(-89.0, 89.0, 8)
    t_lo2 = rng.uniform(-180.0, 180.0, 8)
    t_la1[3] = 95.0
    t_ref = geodesic_inverse(t_la1, t_lo1, t_la2, t_lo2)[0]
    t_got = geodesic_azimuth(t_la1, t_lo1, t_la2, t_lo2)
    np.testing.assert_array_equal(t_got, t_ref)

    # Multi-tile batch (N = 70,000 > 32,768 tile and > 65,536 thread threshold) with invalid lanes
    n = 70_000
    la1 = rng.uniform(-85.0, 85.0, n)
    lo1 = rng.uniform(-180.0, 180.0, n)
    la2 = rng.uniform(-85.0, 85.0, n)
    lo2 = rng.uniform(-180.0, 180.0, n)
    # Inject invalid lanes across multiple tiles (first, middle, last tile)
    la1[0] = 91.0
    lo1[100] = np.nan
    la2[32_768] = -95.0
    lo2[50_000] = np.inf
    la1[69_999] = -np.inf

    ref_batch = geodesic_inverse(la1, lo1, la2, lo2)[0]
    got_1t = geodesic_azimuth(la1, lo1, la2, lo2, threads=1)
    got_4t = geodesic_azimuth(la1, lo1, la2, lo2, threads=4)
    np.testing.assert_array_equal(got_1t, ref_batch)
    np.testing.assert_array_equal(got_4t, ref_batch)
    finite_mask = np.isfinite(got_1t)
    assert np.all((got_1t[finite_mask] >= 0.0) & (got_1t[finite_mask] < 360.0))
    for idx in (0, 100, 32_768, 50_000, 69_999):
        assert math.isnan(float(got_1t[idx])) and math.isnan(float(got_4t[idx]))

    # 2-D broadcasting, float32, and strided AoS inputs
    b_la1 = rng.uniform(-60.0, 60.0, (5, 1))
    b_lo1 = rng.uniform(-180.0, 180.0, (5, 1))
    b_la2 = rng.uniform(-60.0, 60.0, (1, 7))
    b_lo2 = rng.uniform(-180.0, 180.0, (1, 7))
    np.testing.assert_array_equal(
        geodesic_azimuth(b_la1, b_lo1, b_la2, b_lo2),
        geodesic_inverse(b_la1, b_lo1, b_la2, b_lo2)[0],
    )

    f32_la1 = la1[:200].astype(np.float32)
    f32_lo1 = lo1[:200].astype(np.float32)
    f32_la2 = la2[:200].astype(np.float32)
    f32_lo2 = lo2[:200].astype(np.float32)
    np.testing.assert_array_equal(
        geodesic_azimuth(f32_la1, f32_lo1, f32_la2, f32_lo2),
        geodesic_inverse(f32_la1, f32_lo1, f32_la2, f32_lo2)[0],
    )

    aos = np.column_stack([la1[:200], lo1[:200], la2[:200], lo2[:200]])
    np.testing.assert_array_equal(
        geodesic_azimuth(aos[:, 0], aos[:, 1], aos[:, 2], aos[:, 3]),
        geodesic_inverse(aos[:, 0], aos[:, 1], aos[:, 2], aos[:, 3])[0],
    )

    # Empty array
    e = np.empty(0, dtype=np.float64)
    ez = geodesic_azimuth(e, e, e, e)
    assert ez.shape == (0,) and ez.dtype == np.float64

    # out= buffer identity, input-output aliasing safety, and validation errors
    out_buf = np.empty(200, dtype=np.float64)
    ret_out = geodesic_azimuth(la1[:200], lo1[:200], la2[:200], lo2[:200], out=out_buf)
    assert ret_out is out_buf
    np.testing.assert_array_equal(out_buf, ref_batch[:200])

    alias_lo1 = lo1[:200].copy()
    ret_alias = geodesic_azimuth(la1[:200], alias_lo1, la2[:200], lo2[:200], out=alias_lo1)
    assert ret_alias is alias_lo1
    np.testing.assert_array_equal(alias_lo1, ref_batch[:200])

    alias_la1 = la1[:200].copy()
    ret_alias2 = geodesic_azimuth(alias_la1, lo1[:200], la2[:200], lo2[:200], out=alias_la1)
    assert ret_alias2 is alias_la1
    np.testing.assert_array_equal(alias_la1, ref_batch[:200])

    with pytest.raises(ValueError, match="scalar or 0-D"):
        geodesic_azimuth(0.0, 0.0, 0.0, 1.0, out=np.empty(1))
    with pytest.raises(ValueError, match="scalar or 0-D"):
        geodesic_azimuth(np.array(0.0), 0.0, 0.0, 1.0, out=np.empty(()))
    with pytest.raises(ValueError, match="threads"):
        geodesic_azimuth(la1[:10], lo1[:10], la2[:10], lo2[:10], threads=0)
    with pytest.raises(ValueError, match="threads"):
        geodesic_azimuth(la1[:10], lo1[:10], la2[:10], lo2[:10], threads=True)


def test_geodesic_cartesian_invalid_domain_1t_batch_parity() -> None:
    """1T inplace=False fast path matches scalar 0-ULP on exhaustive domain-corner combos."""
    vals = np.array(
        [-95.0, -90.0, -0.0, 0.0, 45.0, 90.0, 95.0, -180.0, 180.0, -math.inf, math.inf, math.nan]
    )
    a, b, c, d = (x.ravel().copy() for x in np.meshgrid(vals, vals, vals, vals, indexing="ij"))
    # Subsample deterministically to ~1,000 combos including all invalid & boundary categories
    step = max(1, a.size // 1_000)
    la1, lo1, la2, lo2 = a[::step], b[::step], c[::step], d[::step]

    az1, az2, s12 = geodesic_inverse(la1, lo1, la2, lo2)
    dist = geodesic_distance(la1, lo1, la2, lo2)
    azi = geodesic_azimuth(la1, lo1, la2, lo2)
    la2_d, lo2_d, az2_d = geodesic_direct(la1, lo1, la2, lo2)

    np.testing.assert_array_equal(dist, s12)
    np.testing.assert_array_equal(azi, az1)
    is_pyproj = get_geodesic_backend() == "pyproj"
    for i in range(la1.size):
        r_az1, r_az2, r_s12 = geodesic_inverse_scalar(
            float(la1[i]), float(lo1[i]), float(la2[i]), float(lo2[i])
        )
        r_la, r_lo, r_da = geodesic_direct_scalar(
            float(la1[i]), float(lo1[i]), float(la2[i]), float(lo2[i])
        )
        if is_pyproj:
            np.testing.assert_array_equal(
                np.array([az1[i], az2[i], s12[i]]), np.array([r_az1, r_az2, r_s12])
            )
            np.testing.assert_array_equal(
                np.array([la2_d[i], lo2_d[i], az2_d[i]]), np.array([r_la, r_lo, r_da])
            )
        else:
            for g_v, r_v, tol in (
                (float(s12[i]), r_s12, 1.5e-8),
                (float(la2_d[i]), r_la, 1e-10),
            ):
                assert math.isnan(g_v) == math.isnan(r_v)
                if not math.isnan(r_v):
                    assert abs(g_v - r_v) <= tol
            for g_a, r_a in (
                (float(az1[i]), r_az1),
                (float(az2[i]), r_az2),
                (float(lo2_d[i]), r_lo),
                (float(az2_d[i]), r_da),
            ):
                assert math.isnan(g_a) == math.isnan(r_a)
                if not math.isnan(r_a):
                    assert abs(math.remainder(g_a - r_a, 360.0)) <= 1e-10


def test_geodesic_cross_track_batch_edge_cases_and_threshold() -> None:
    """Batch cross-track across N=1,4,7,8,10,100 handles polar, near-antipodal, and invalid."""
    rng = np.random.default_rng(20261221)
    edge_rows = [
        (89.2, 0.0, 89.2, 180.0, 89.5, 90.0),  # polar fallback (|lat| > 88)
        (-89.0, 10.0, -88.5, -170.0, -89.3, 45.0),  # south polar fallback
        (10.0, 0.0, -10.0, 179.0, -9.5, 178.5),  # near-antipodal (s13 > 4.5M m)
        (0.0, 0.0, 0.0, 10.0, 0.0, 0.0),  # at start (s13 == 0)
        (0.0, 0.0, 0.0, 10.0, 0.0, 10.0),  # at end (p3 == p2)
        (0.0, 0.0, 0.0, 10.0, 0.0, 370.0),  # at end wrapped (+360)
        (37.5, -122.4, 37.5, -122.4, 38.0, -121.0),  # zero-length leg -> NaN
        (95.0, 0.0, 10.0, 10.0, 5.0, 5.0),  # invalid lat1 -> NaN
        (10.0, 0.0, 20.0, 10.0, 95.0, 5.0),  # invalid lat3 -> NaN
        (10.0, 0.0, 20.0, 10.0, 15.0, math.nan),  # NaN lon3 -> NaN
    ]
    rand_n = 90
    la1_all = np.concatenate([[r[0] for r in edge_rows], rng.uniform(-80.0, 80.0, rand_n)])
    lo1_all = np.concatenate([[r[1] for r in edge_rows], rng.uniform(-180.0, 180.0, rand_n)])
    la2_all = np.concatenate([[r[2] for r in edge_rows], rng.uniform(-80.0, 80.0, rand_n)])
    lo2_all = np.concatenate([[r[3] for r in edge_rows], rng.uniform(-180.0, 180.0, rand_n)])
    la3_all = np.concatenate([[r[4] for r in edge_rows], rng.uniform(-80.0, 80.0, rand_n)])
    lo3_all = np.concatenate([[r[5] for r in edge_rows], rng.uniform(-180.0, 180.0, rand_n)])

    for n in (1, 4, 7, 8, 10, 100):
        x_b, a_b = geodesic_cross_track(
            la1_all[:n], lo1_all[:n], la2_all[:n], lo2_all[:n], la3_all[:n], lo3_all[:n]
        )
        assert x_b.shape == (n,) and a_b.shape == (n,)
        for i in range(n):
            xs, as_ = geodesic_cross_track_scalar(
                float(la1_all[i]),
                float(lo1_all[i]),
                float(la2_all[i]),
                float(lo2_all[i]),
                float(la3_all[i]),
                float(lo3_all[i]),
            )
            if math.isnan(xs):
                assert math.isnan(float(x_b[i])) and math.isnan(float(a_b[i]))
            else:
                assert abs(float(x_b[i]) - xs) <= 1.5e-8
                assert abs(float(a_b[i]) - as_) <= 1.5e-8
