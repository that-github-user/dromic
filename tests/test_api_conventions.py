"""API convention, broadcasting, dtype, wrapping, and batch NaN-safety tests."""

from __future__ import annotations

import importlib
import math
import os
import subprocess
import sys
import threading
import warnings
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest

import dromic
from dromic import geodesic_direct, geodesic_inverse
from dromic._math import wrap360, wrap360_scalar, wrap_lon180, wrap_lon180_scalar

_BACKENDS = ["numpy", "numba"]


@pytest.fixture(autouse=True)
def _preserve_process_backend() -> Iterator[None]:
    """Restore the process-wide backend/parallel state after each test (for `DROMIC_BACKEND`)."""
    orig_be = dromic.get_rhumb_backend()
    orig_geod_be = dromic.get_geodesic_backend()
    orig_par, orig_thr = dromic.get_numba_parallel()
    try:
        yield
    finally:
        dromic.set_rhumb_backend(orig_be, parallel=orig_par, parallel_threshold=orig_thr)
        dromic.set_geodesic_backend(orig_geod_be)


@pytest.fixture
def backend(request: pytest.FixtureRequest) -> Iterator[str]:
    """Run under the requested process-wide backend, restoring previous state afterwards."""
    name: str = request.param
    if name == "numba":
        pytest.importorskip("numba")
    orig_be = dromic.get_rhumb_backend()
    orig_par, orig_thr = dromic.get_numba_parallel()
    dromic.set_rhumb_backend(name)  # type: ignore[arg-type]
    try:
        yield name
    finally:
        dromic.set_numba_parallel(orig_par, threshold=orig_thr)
        dromic.set_rhumb_backend(orig_be)


def _ang_err(a: Any, b: Any) -> float:
    d = (
        (np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64) + 180.0) % 360.0
    ) - 180.0
    return float(np.nanmax(np.abs(d))) if np.size(d) else 0.0


def test_runtime_import_isolation() -> None:
    """Importing dromic never eagerly imports pyproj/numba/dev deps; auto-Rust only if installed."""
    code_default = (
        "import importlib.util, sys, dromic; "
        "has_rs = importlib.util.find_spec('dromic_rs') is not None; "
        "has_pp = importlib.util.find_spec('pyproj') is not None; "
        "assert dromic.get_rhumb_backend() == ('rust' if has_rs else 'numpy'); "
        "assert dromic.get_geodesic_backend() == ("
        "'rust' if has_rs else ('pyproj' if has_pp else 'numpy')); "
        "assert 'pyproj' not in sys.modules; "
        "assert 'pygeodesy' not in sys.modules; "
        "assert 'numba' not in sys.modules; "
        "assert 'pytest' not in sys.modules; "
        "assert ('dromic_rs' in sys.modules) == has_rs"
    )
    env = os.environ.copy()
    env.pop("DROMIC_BACKEND", None)
    proc = subprocess.run(
        [sys.executable, "-c", code_default], env=env, capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr

    # Explicit DROMIC_BACKEND=numpy activates pure-NumPy (numpy, numpy) with zero optional imports
    code_numpy = (
        "import sys, dromic; "
        "assert dromic.get_rhumb_backend() == 'numpy'; "
        "assert dromic.get_geodesic_backend() == 'numpy'; "
        "assert not ({'pyproj', 'pygeodesy', 'numba', 'dromic_rs', 'pytest'} & set(sys.modules))"
    )
    env_np = env.copy()
    env_np["DROMIC_BACKEND"] = "numpy"
    proc_np = subprocess.run(
        [sys.executable, "-c", code_numpy], env=env_np, capture_output=True, text=True, check=False
    )
    assert proc_np.returncode == 0, proc_np.stderr


def test_wrap360_ieee_boundaries() -> None:
    """wrap360 must strictly return values in [0, 360) and preserve NaN."""
    vals = np.array(
        [
            0.0,
            -0.0,
            -1e-17,
            -1e-300,
            360.0,
            -360.0,
            720.0,
            -90.0,
            359.99999999999994,
            np.nan,
            np.inf,
            -np.inf,
        ],
        dtype=np.float64,
    )
    wrapped = wrap360(vals)
    finite_mask = np.isfinite(vals)
    assert np.all(wrapped[finite_mask] >= 0.0)
    assert np.all(wrapped[finite_mask] < 360.0)
    assert np.all(np.isnan(wrapped[~finite_mask]))
    # Guard specifically against -1e-17 % 360.0 == 360.0 and -0.0
    assert wrapped[2] == 0.0
    assert math.copysign(1.0, float(wrapped[1])) == 1.0

    for x in vals:
        s = wrap360_scalar(float(x))
        if math.isfinite(float(x)):
            assert 0.0 <= float(s) < 360.0
            if float(s) == 0.0:
                assert math.copysign(1.0, float(s)) == 1.0
        else:
            assert math.isnan(float(s))


def test_wrap_lon180_ieee_boundaries() -> None:
    """wrap_lon180 must strictly return values in [-180, 180) and preserve NaN."""
    vals = np.array(
        [
            -180.0,
            180.0,
            540.0,
            -540.0,
            -360.0 - 1e-17,
            -0.0,
            0.0,
            179.9999999999999,
            np.nan,
            np.inf,
        ],
        dtype=np.float64,
    )
    wrapped = wrap_lon180(vals)
    finite_mask = np.isfinite(vals)
    assert np.all(wrapped[finite_mask] >= -180.0)
    assert np.all(wrapped[finite_mask] < 180.0)
    assert np.all(np.isnan(wrapped[~finite_mask]))
    assert wrapped[1] == -180.0
    assert math.copysign(1.0, float(wrapped[5])) == 1.0

    for x in vals:
        s = wrap_lon180_scalar(float(x))
        if math.isfinite(float(x)):
            assert -180.0 <= float(s) < 180.0
        else:
            assert math.isnan(float(s))


def test_scalar_and_broadcast_return_types() -> None:
    """Scalar inputs return native Python float; array inputs broadcast to float64 ndarray."""
    az1, az2, s12 = geodesic_inverse(10, 20, 30, 40)
    assert type(az1) is float
    assert type(az2) is float
    assert type(s12) is float

    lat2, lon2, az2_d = geodesic_direct(10, 20, 45.0, 10000.0)
    assert type(lat2) is float
    assert type(lon2) is float
    assert type(az2_d) is float

    # 2D broadcast: (3, 1) with (1, 4) and scalars -> (3, 4)
    lats1 = np.array([[0.0], [10.0], [20.0]], dtype=np.float32)
    lons2 = np.array([[5.0, 15.0, 25.0, 35.0]], dtype=np.int32)
    a1, a2, dist = geodesic_inverse(lats1, 0.0, 15.0, lons2)
    assert isinstance(a1, np.ndarray) and a1.shape == (3, 4) and a1.dtype == np.float64
    assert isinstance(a2, np.ndarray) and a2.shape == (3, 4) and a2.dtype == np.float64
    assert isinstance(dist, np.ndarray) and dist.shape == (3, 4) and dist.dtype == np.float64

    # Empty array preserves shape and dtype
    empty = np.array([], dtype=np.float64)
    ea1, ea2, es12 = geodesic_inverse(empty, empty, empty, empty)
    assert ea1.shape == (0,) and ea1.dtype == np.float64
    assert ea2.shape == (0,) and es12.shape == (0,)

    el2, elo2, eaz2 = geodesic_direct(empty, empty, empty, empty)
    assert el2.shape == (0,) and elo2.shape == (0,) and eaz2.shape == (0,)

    # Incompatible broadcast shapes raise ValueError
    with pytest.raises(ValueError, match="shape mismatch"):
        geodesic_inverse(np.zeros(3), np.zeros(4), 0.0, 0.0)


def test_batch_nan_and_invalid_isolation_geodesic() -> None:
    """Invalid lanes return NaN without warnings or affecting valid batch lanes."""
    lat1 = np.array([10.0, 91.0, -90.1, np.nan, np.inf, 35.0])
    lon1 = np.array([20.0, 0.0, 0.0, 0.0, 0.0, -75.0])
    lat2 = np.array([20.0, 10.0, 10.0, 10.0, 10.0, 40.0])
    lon2 = np.array([30.0, 10.0, 10.0, 10.0, 10.0, -70.0])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        az1, az2, s12 = geodesic_inverse(lat1, lon1, lat2, lon2)

    valid_idx = [0, 5]
    invalid_idx = [1, 2, 3, 4]
    assert np.all(np.isfinite(az1[valid_idx]))
    assert np.all(np.isfinite(az2[valid_idx]))
    assert np.all(np.isfinite(s12[valid_idx]))
    assert np.all(np.isnan(az1[invalid_idx]))
    assert np.all(np.isnan(az2[invalid_idx]))
    assert np.all(np.isnan(s12[invalid_idx]))

    # Valid lanes match a clean batch call bit-for-bit (0-ULP NaN isolation) and scalar to <= 1 ULP
    b_az1, b_az2, b_s12 = geodesic_inverse(
        lat1[valid_idx], lon1[valid_idx], lat2[valid_idx], lon2[valid_idx]
    )
    assert az1[0] == b_az1[0] and az1[5] == b_az1[1]
    assert az2[0] == b_az2[0] and az2[5] == b_az2[1]
    assert s12[0] == b_s12[0] and s12[5] == b_s12[1]
    ref_az1, ref_az2, ref_s12 = geodesic_inverse(35.0, -75.0, 40.0, -70.0)
    assert abs(float(az1[5]) - float(ref_az1)) <= 1e-13
    assert abs(float(az2[5]) - float(ref_az2)) <= 1e-13
    assert abs(float(s12[5]) - float(ref_s12)) <= 1e-8

    # Direct batch NaN isolation
    azi_in = np.array([45.0, 0.0, 0.0, np.nan, 90.0, 120.0])
    s_in = np.array([1000.0, 1000.0, 1000.0, 1000.0, np.inf, 50000.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d_lat2, d_lon2, d_az2 = geodesic_direct(lat1, lon1, azi_in, s_in)

    assert np.all(np.isfinite(d_lat2[valid_idx]))
    assert np.all(np.isfinite(d_lon2[valid_idx]))
    assert np.all(np.isfinite(d_az2[valid_idx]))
    assert np.all(np.isnan(d_lat2[invalid_idx]))
    assert np.all(np.isnan(d_lon2[invalid_idx]))
    assert np.all(np.isnan(d_az2[invalid_idx]))

    # Scalar invalid inputs return NaN without raising
    sa1, sa2, ss12 = geodesic_inverse(95.0, 0.0, 0.0, 10.0)
    assert math.isnan(float(sa1)) and math.isnan(float(sa2)) and math.isnan(float(ss12))
    dl2, dlo2, daz2 = geodesic_direct(-95.0, 0.0, 45.0, 1000.0)
    assert math.isnan(float(dl2)) and math.isnan(float(dlo2)) and math.isnan(float(daz2))


def test_public_reexports_and_all_contract() -> None:
    """Top-level `dromic` exposes all public functions, classes, and controls in `__all__`."""
    import dromic

    expected = [
        "CLARKE1866",
        "FAI_SPHERE",
        "GRS80",
        "MARS",
        "MOON",
        "NAD83",
        "WGS84",
        "Ellipsoid",
        "GeoArrowGeometries",
        "GeoArrowPointArray",
        "GeodesicBackend",
        "GeodesicLine",
        "PolygonCoords",
        "RhumbBackend",
        "RhumbLine",
        "RhumbPoint",
        "RhumbPointTable",
        "__version__",
        "aer_to_geodetic",
        "aer_to_geodetic_scalar",
        "backend",
        "ecef_to_enu",
        "ecef_to_enu_scalar",
        "ecef_to_geodetic",
        "ecef_to_geodetic_scalar",
        "enu_to_ecef",
        "enu_to_ecef_scalar",
        "enu_to_geodetic",
        "enu_to_geodetic_scalar",
        "from_geo_interface",
        "from_geoarrow",
        "from_lonlat",
        "from_wkb",
        "geodesic_azimuth",
        "geodesic_azimuth_scalar",
        "geodesic_backend",
        "geodesic_cdist",
        "geodesic_cpa",
        "geodesic_cpa_scalar",
        "geodesic_cross_track",
        "geodesic_cross_track_scalar",
        "geodesic_direct",
        "geodesic_direct_scalar",
        "geodesic_distance",
        "geodesic_distance_scalar",
        "geodesic_enclosing_circle",
        "geodesic_intermediate",
        "geodesic_intersect",
        "geodesic_intersections_within",
        "geodesic_inverse",
        "geodesic_inverse_full",
        "geodesic_inverse_full_scalar",
        "geodesic_inverse_scalar",
        "geodesic_leg_lengths",
        "geodesic_mean",
        "geodesic_median",
        "geodesic_nearest_on_path",
        "geodesic_path_length",
        "geodesic_pdist",
        "geodesic_polygon_area_perimeter",
        "geodesic_rhumb_intersect",
        "geodesic_rhumb_intersect_next",
        "geodesic_rhumb_intersect_next_scalar",
        "geodesic_rhumb_intersect_scalar",
        "geodesic_rhumb_intersections_within",
        "geodesic_rhumb_segment_intersect",
        "geodesic_rhumb_segment_intersect_scalar",
        "geodesic_rhumb_segment_intersections",
        "geodesic_segment_intersect",
        "geodetic_horizon",
        "geodetic_horizon_scalar",
        "geodetic_line_of_sight",
        "geodetic_line_of_sight_scalar",
        "geodetic_to_aer",
        "geodetic_to_aer_scalar",
        "geodetic_to_ecef",
        "geodetic_to_ecef_scalar",
        "geodetic_to_enu",
        "geodetic_to_enu_scalar",
        "geodetic_to_ned",
        "geodetic_to_ned_scalar",
        "get_backend",
        "get_geodesic_backend",
        "get_geodesic_threads",
        "get_numba_parallel",
        "get_rhumb_backend",
        "get_rhumb_threads",
        "ned_to_geodetic",
        "ned_to_geodetic_scalar",
        "ray_ellipsoid_intersect",
        "ray_ellipsoid_intersect_scalar",
        "rhumb_azimuth",
        "rhumb_azimuth_scalar",
        "rhumb_backend",
        "rhumb_cdist",
        "rhumb_cpa",
        "rhumb_cpa_scalar",
        "rhumb_cross_track",
        "rhumb_cross_track_scalar",
        "rhumb_direct",
        "rhumb_direct_scalar",
        "rhumb_distance",
        "rhumb_distance_scalar",
        "rhumb_intermediate",
        "rhumb_intersect",
        "rhumb_intersect_scalar",
        "rhumb_inverse",
        "rhumb_inverse_scalar",
        "rhumb_leg_lengths",
        "rhumb_nearest_on_path",
        "rhumb_path_length",
        "rhumb_pdist",
        "rhumb_polygon_area_perimeter",
        "rhumb_segment_intersect",
        "rhumb_segment_intersect_scalar",
        "rhumb_segment_intersections",
        "set_backend",
        "set_geodesic_backend",
        "set_geodesic_threads",
        "set_numba_parallel",
        "set_rhumb_backend",
        "set_rhumb_threads",
        "to_geoarrow",
        "to_lonlat",
    ]
    assert len(expected) == 124
    assert dromic.__all__ == expected
    for name in expected:
        assert hasattr(dromic, name), f"Missing top-level export {name!r}"

    # Verify dromic.rust.__all__ contract when the optional dromic-rs extra is installed
    try:
        dromic_rs: Any = importlib.import_module("dromic_rs")

        import dromic.rust as drs
    except ImportError:
        return
    expected_rust_m1 = [
        "cpu_isa",
        "pack_ellipsoid",
        "pack_rhumb_line",
        "pack_rhumb_point",
        "rhumb_azimuth_ellipsoid_scalar",
        "rhumb_azimuth_scalar",
        "rhumb_direct_ellipsoid_scalar",
        "rhumb_direct_scalar",
        "rhumb_distance_ellipsoid_scalar",
        "rhumb_distance_scalar",
        "rhumb_inverse_ellipsoid_scalar",
        "rhumb_inverse_scalar",
        "rhumb_line_position_packed",
        "rhumb_point_azimuth_packed",
        "rhumb_point_distance_packed",
        "rhumb_point_inverse_packed",
    ]
    expected_rust_m2 = sorted(
        [
            *expected_rust_m1,
            "geodesic_azimuth_ellipsoid_scalar",
            "geodesic_azimuth_scalar",
            "geodesic_cross_track_scalar",
            "geodesic_direct_ellipsoid_scalar",
            "geodesic_direct_scalar",
            "geodesic_distance_ellipsoid_scalar",
            "geodesic_distance_scalar",
            "geodesic_intersect_scalar",
            "geodesic_inverse_ellipsoid_scalar",
            "geodesic_inverse_scalar",
            "geodesic_line_position_packed",
            "geodesic_segment_intersect_scalar",
            "pack_geodesic_line",
            "rhumb_cross_track_scalar",
        ]
    )
    expected_rust_m3 = sorted(
        [
            *expected_rust_m2,
            "geodesic_rhumb_intersect_next_scalar",
            "geodesic_rhumb_intersect_scalar",
            "geodesic_rhumb_intersections_within_scalar",
            "geodesic_rhumb_segment_intersect_scalar",
            "geodesic_rhumb_segment_intersections_scalar",
        ]
    )
    assert len(expected_rust_m3) == 35
    expected_rust_m4 = sorted(
        [
            *expected_rust_m3,
            "geodesic_inverse_full_ellipsoid_scalar",
            "geodesic_inverse_full_scalar",
            "geodesic_nearest_on_path_scalar",
            "rhumb_nearest_on_path_full_scalar",
        ]
    )
    assert len(expected_rust_m4) == 39
    expected_rust_m5 = sorted(
        [
            *expected_rust_m4,
            "geodesic_intersections_within_scalar",
            "rhumb_intersect_scalar",
            "rhumb_segment_intersect_scalar",
            "rhumb_segment_intersections_scalar",
        ]
    )
    assert len(expected_rust_m5) == 43
    expected_rust_m8 = sorted(
        [
            *expected_rust_m5,
            "aer_to_geodetic_scalar",
            "ecef_to_enu_scalar",
            "ecef_to_geodetic_scalar",
            "enu_to_ecef_scalar",
            "enu_to_geodetic_scalar",
            "geodesic_cpa_scalar",
            "geodetic_horizon_scalar",
            "geodetic_line_of_sight_scalar",
            "geodetic_to_aer_scalar",
            "geodetic_to_ecef_scalar",
            "geodetic_to_enu_scalar",
            "geodetic_to_ned_scalar",
            "ned_to_geodetic_scalar",
            "ray_ellipsoid_intersect_scalar",
            "rhumb_cpa_scalar",
        ]
    )
    assert len(expected_rust_m8) == 58
    abi = int(getattr(dromic_rs, "__abi_version__", 1))
    expected_rust = (
        expected_rust_m8
        if abi >= 8
        else (
            expected_rust_m5
            if abi >= 5
            else (
                expected_rust_m4
                if abi >= 4
                else (
                    expected_rust_m3
                    if abi >= 3
                    else (expected_rust_m2 if abi >= 2 else expected_rust_m1)
                )
            )
        )
    )
    assert drs.__all__ == expected_rust
    for name in expected_rust:
        assert hasattr(drs, name), f"Missing dromic.rust export {name!r}"


def test_rhumb_broadcast_hoisting_1tok_and_mxk() -> None:
    """1 -> K fan-out and (M, 1) x (1, K) matrix broadcasts match explicit broadcast arrays."""
    from dromic import rhumb_direct, rhumb_inverse

    rng = np.random.default_rng(20260409)
    k = 96
    la2 = np.concatenate([[90.0, -90.0, 37.5, 95.0, np.nan], rng.uniform(-85.0, 85.0, k - 5)])
    lo2 = np.concatenate([[10.0, -170.0, 1e308, 0.0, 0.0], rng.uniform(-180.0, 180.0, k - 5)])
    az_k = np.concatenate([[0.0, 90.0, 180.0, 270.0, np.nan], rng.uniform(0.0, 360.0, k - 5)])
    s_k = np.concatenate([[0.0, 1e5, 2e7, -5e5, 1e4], rng.uniform(1e3, 1e6, k - 5)])

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # 1 -> K fan-out (allow <= 8 ULP for scalar libm vs AVX2 SIMD trig on start point)
        h_az, h_s = rhumb_inverse(37.5, -122.4, la2, lo2)
        b_az, b_s = rhumb_inverse(np.full(k, 37.5), np.full(k, -122.4), la2, lo2)
        assert h_az.shape == (k,) and h_s.shape == (k,)
        np.testing.assert_allclose(h_az, b_az, rtol=0.0, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(h_s, b_s, rtol=0.0, atol=1e-8, equal_nan=True)

        h_la, h_lo = rhumb_direct(37.5, -122.4, az_k, s_k)
        b_la, b_lo = rhumb_direct(np.full(k, 37.5), np.full(k, -122.4), az_k, s_k)
        assert h_la.shape == (k,) and h_lo.shape == (k,)
        np.testing.assert_allclose(h_la, b_la, rtol=0.0, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(h_lo, b_lo, rtol=0.0, atol=1e-12, equal_nan=True)

        # 1 -> K with scalar azimuth
        h_la1, h_lo1 = rhumb_direct(37.5, -122.4, 65.0, s_k)
        b_la1, b_lo1 = rhumb_direct(np.full(k, 37.5), np.full(k, -122.4), np.full(k, 65.0), s_k)
        np.testing.assert_allclose(h_la1, b_la1, rtol=0.0, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(h_lo1, b_lo1, rtol=0.0, atol=1e-12, equal_nan=True)

        # (M, 1) x (1, K) matrix
        m = 12
        la1_m = rng.uniform(-80.0, 80.0, m)[:, None]
        lo1_m = rng.uniform(-180.0, 180.0, m)[:, None]
        la2_r = la2[None, :20]
        lo2_r = lo2[None, :20]
        az_r = az_k[None, :20]
        s_r = s_k[None, :20]

        m_az, m_s = rhumb_inverse(la1_m, lo1_m, la2_r, lo2_r)
        ba1, bo1, ba2, bo2 = np.broadcast_arrays(la1_m, lo1_m, la2_r, lo2_r)
        ref_az, ref_s = rhumb_inverse(ba1.copy(), bo1.copy(), ba2.copy(), bo2.copy())
        assert m_az.shape == (m, 20) and m_s.shape == (m, 20)
        np.testing.assert_allclose(m_az, ref_az, rtol=0.0, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(m_s, ref_s, rtol=0.0, atol=1e-8, equal_nan=True)

        m_la, m_lo = rhumb_direct(la1_m, lo1_m, az_r, s_r)
        dba1, dbo1, dbaz, dbs = np.broadcast_arrays(la1_m, lo1_m, az_r, s_r)
        ref_la, ref_lo = rhumb_direct(dba1.copy(), dbo1.copy(), dbaz.copy(), dbs.copy())
        assert m_la.shape == (m, 20) and m_lo.shape == (m, 20)
        np.testing.assert_allclose(m_la, ref_la, rtol=0.0, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(m_lo, ref_lo, rtol=0.0, atol=1e-12, equal_nan=True)


def test_set_rhumb_backend_thread_safety() -> None:
    """Concurrent backend/parallel toggling across 8 threads causes zero races or errors."""
    pytest.importorskip("numba")

    from dromic import (
        get_numba_parallel,
        get_rhumb_backend,
        rhumb_direct,
        rhumb_direct_scalar,
        rhumb_inverse,
        rhumb_inverse_scalar,
        set_numba_parallel,
        set_rhumb_backend,
    )

    orig_par, orig_thr = get_numba_parallel()

    rng = np.random.default_rng(20261206)
    n = 128
    la1 = rng.uniform(-80.0, 80.0, n)
    lo1 = rng.uniform(-180.0, 180.0, n)
    la2 = rng.uniform(-80.0, 80.0, n)
    lo2 = rng.uniform(-180.0, 180.0, n)
    az = rng.uniform(0.0, 360.0, n)
    dist = rng.uniform(1e3, 5e5, n)

    s_la1, s_lo1, s_la2, s_lo2 = 37.5, -122.4, 35.6762, 139.6503
    s_az, s_dist = 265.0, 500_000.0

    try:
        set_rhumb_backend("numpy", parallel=False, parallel_threshold=65_536)
        ref_inv_az, ref_inv_s = rhumb_inverse(la1, lo1, la2, lo2)
        ref_dir_la, ref_dir_lo = rhumb_direct(la1, lo1, az, dist)
        ref_sc_inv_az, ref_sc_inv_s = rhumb_inverse_scalar(s_la1, s_lo1, s_la2, s_lo2)
        ref_sc_dir_la, ref_sc_dir_lo = rhumb_direct_scalar(s_la1, s_lo1, s_az, s_dist)

        # Warm up Numba kernels so all 8 threads contend on dispatch/switching, not JIT compile.
        set_rhumb_backend("numba", parallel=True, parallel_threshold=32_768)
        rhumb_inverse(la1, lo1, la2, lo2)
        rhumb_direct(la1, lo1, az, dist)
        rhumb_inverse_scalar(s_la1, s_lo1, s_la2, s_lo2)
        rhumb_direct_scalar(s_la1, s_lo1, s_az, s_dist)
        set_rhumb_backend("numpy", parallel=False, parallel_threshold=65_536)

        barrier = threading.Barrier(8)
        stop_event = threading.Event()
        valid_par_pairs = {(True, 32_768), (False, 65_536)}

        def toggler(iterations: int, toggle_parallel_api: bool) -> None:
            barrier.wait(timeout=10.0)
            for i in range(iterations):
                if i & 1:
                    set_rhumb_backend("numba", parallel=True, parallel_threshold=32_768)
                else:
                    set_rhumb_backend("numpy", parallel=False, parallel_threshold=65_536)
                if toggle_parallel_api and (i % 7 == 0):
                    set_numba_parallel(bool(i & 1), threshold=32_768 if (i & 1) else 65_536)
                assert get_rhumb_backend() in ("numpy", "numba")
                assert get_numba_parallel() in valid_par_pairs

        def inv_batch_worker() -> None:
            barrier.wait(timeout=10.0)
            iters = 0
            while not stop_event.is_set() or iters < 50:
                got_az, got_s = rhumb_inverse(la1, lo1, la2, lo2)
                assert got_az.shape == (n,) and got_s.shape == (n,)
                assert np.all((got_az >= 0.0) & (got_az < 360.0))
                d_az = ((got_az - ref_inv_az + 180.0) % 360.0) - 180.0
                assert float(np.max(np.abs(d_az))) <= 1e-12
                np.testing.assert_allclose(got_s, ref_inv_s, rtol=0.0, atol=1e-8)

                t_az, t_s = rhumb_inverse(la1[:8], lo1[:8], la2[:8], lo2[:8])
                dt_az = ((t_az - ref_inv_az[:8] + 180.0) % 360.0) - 180.0
                assert float(np.max(np.abs(dt_az))) <= 1e-12
                np.testing.assert_allclose(t_s, ref_inv_s[:8], rtol=0.0, atol=1e-8)
                assert get_numba_parallel() in valid_par_pairs
                iters += 1

        def dir_batch_worker() -> None:
            barrier.wait(timeout=10.0)
            iters = 0
            while not stop_event.is_set() or iters < 50:
                got_la, got_lo = rhumb_direct(la1, lo1, az, dist)
                assert got_la.shape == (n,) and got_lo.shape == (n,)
                assert np.all((got_lo >= -180.0) & (got_lo < 180.0))
                np.testing.assert_allclose(got_la, ref_dir_la, rtol=0.0, atol=1e-12)
                d_lo = ((got_lo - ref_dir_lo + 180.0) % 360.0) - 180.0
                assert float(np.max(np.abs(d_lo))) <= 1e-12

                t_la, t_lo = rhumb_direct(la1[:8], lo1[:8], az[:8], dist[:8])
                np.testing.assert_allclose(t_la, ref_dir_la[:8], rtol=0.0, atol=1e-12)
                dt_lo = ((t_lo - ref_dir_lo[:8] + 180.0) % 360.0) - 180.0
                assert float(np.max(np.abs(dt_lo))) <= 1e-12
                assert get_numba_parallel() in valid_par_pairs
                iters += 1

        def inv_scalar_worker() -> None:
            barrier.wait(timeout=10.0)
            iters = 0
            while not stop_event.is_set() or iters < 200:
                got_az, got_s = rhumb_inverse_scalar(s_la1, s_lo1, s_la2, s_lo2)
                assert type(got_az) is float and type(got_s) is float
                assert abs(got_az - ref_sc_inv_az) <= 1e-12
                assert abs(got_s - ref_sc_inv_s) <= 1e-8
                iters += 1

        def dir_scalar_worker() -> None:
            barrier.wait(timeout=10.0)
            iters = 0
            while not stop_event.is_set() or iters < 200:
                got_la, got_lo = rhumb_direct_scalar(s_la1, s_lo1, s_az, s_dist)
                assert type(got_la) is float and type(got_lo) is float
                assert abs(got_la - ref_sc_dir_la) <= 1e-12
                assert abs(got_lo - ref_sc_dir_lo) <= 1e-12
                iters += 1

        with ThreadPoolExecutor(max_workers=8) as pool:
            t_futs = [
                pool.submit(toggler, 400, True),
                pool.submit(toggler, 400, False),
            ]
            w_futs = [
                pool.submit(inv_batch_worker),
                pool.submit(inv_batch_worker),
                pool.submit(dir_batch_worker),
                pool.submit(dir_batch_worker),
                pool.submit(inv_scalar_worker),
                pool.submit(dir_scalar_worker),
            ]
            try:
                for f in t_futs:
                    f.result()
            finally:
                stop_event.set()
            for f in w_futs:
                f.result()
    finally:
        set_numba_parallel(orig_par, threshold=orig_thr)
        set_rhumb_backend("numpy")


def test_default_numba_parallel_and_geodesic_threads() -> None:
    """Default parallel thresholds match v0.8.0 tuning (`2048` rhumb/Numba, `16_384` geodesic)."""
    from dromic import (
        get_geodesic_threads,
        get_numba_parallel,
        set_numba_parallel,
    )

    assert get_numba_parallel() == (True, 2048)
    assert get_geodesic_threads() == (1, 16_384)

    orig_par, orig_thr = get_numba_parallel()
    try:
        set_numba_parallel(False)
        assert get_numba_parallel() == (False, 2048)
    finally:
        set_numba_parallel(orig_par, threshold=orig_thr)


def test_tiny_1_to_k_k_to_1_and_float32_public_dispatch() -> None:
    """Public rhumb_inverse/rhumb_direct dispatch tiny 1->K, K->1, and float32 accurately."""
    from dromic import rhumb_direct, rhumb_inverse, set_rhumb_backend

    rng = np.random.default_rng(20261210)
    set_rhumb_backend("numpy")

    for k in (1, 8, 48, 49):
        la2_f32 = rng.uniform(-80.0, 80.0, k).astype(np.float32)
        lo2_f32 = rng.uniform(-180.0, 180.0, k).astype(np.float32)
        az_f32 = rng.uniform(0.0, 360.0, k).astype(np.float32)
        s_f32 = rng.uniform(1e3, 5e5, k).astype(np.float32)

        la2 = la2_f32.astype(np.float64)
        lo2 = lo2_f32.astype(np.float64)
        az = az_f32.astype(np.float64)
        s = s_f32.astype(np.float64)

        # 1 -> K inverse (f64 and f32)
        g_az, g_s = rhumb_inverse(37.5, -122.4, la2, lo2)
        g32_az, g32_s = rhumb_inverse(37.5, -122.4, la2_f32, lo2_f32)
        r_az, r_s = rhumb_inverse(np.full(k, 37.5), np.full(k, -122.4), la2, lo2)
        assert g_az.dtype == np.float64 and g32_az.dtype == np.float64
        np.testing.assert_allclose(g_az, r_az, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(g_s, r_s, rtol=0.0, atol=1e-8)
        np.testing.assert_array_equal(g32_az, g_az)
        np.testing.assert_array_equal(g32_s, g_s)

        # K -> 1 inverse (f64 and f32)
        k_az, k_s = rhumb_inverse(la2, lo2, 37.5, -122.4)
        k32_az, k32_s = rhumb_inverse(la2_f32, lo2_f32, 37.5, -122.4)
        kr_az, kr_s = rhumb_inverse(la2, lo2, np.full(k, 37.5), np.full(k, -122.4))
        assert k_az.dtype == np.float64 and k32_az.dtype == np.float64
        np.testing.assert_allclose(k_az, kr_az, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(k_s, kr_s, rtol=0.0, atol=1e-8)
        np.testing.assert_array_equal(k32_az, k_az)
        np.testing.assert_array_equal(k32_s, k_s)

        # 1 -> K direct: (arr, arr), (scalar, arr), (arr, scalar)
        d1_la, d1_lo = rhumb_direct(37.5, -122.4, az_f32, s_f32)
        r1_la, r1_lo = rhumb_direct(np.full(k, 37.5), np.full(k, -122.4), az, s)
        np.testing.assert_allclose(d1_la, r1_la, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(d1_lo, r1_lo, rtol=0.0, atol=1e-12)

        d2_la, d2_lo = rhumb_direct(37.5, -122.4, 65.0, s_f32)
        r2_la, r2_lo = rhumb_direct(np.full(k, 37.5), np.full(k, -122.4), np.full(k, 65.0), s)
        np.testing.assert_allclose(d2_la, r2_la, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(d2_lo, r2_lo, rtol=0.0, atol=1e-12)

        d3_la, d3_lo = rhumb_direct(37.5, -122.4, az_f32, 50_000.0)
        r3_la, r3_lo = rhumb_direct(np.full(k, 37.5), np.full(k, -122.4), az, np.full(k, 50_000.0))
        np.testing.assert_allclose(d3_la, r3_la, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(d3_lo, r3_lo, rtol=0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Tier 2: rhumb distance / azimuth / polyline / intermediate / out= public APIs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", _BACKENDS, indirect=True)
def test_rhumb_distance_and_azimuth_public_parity(backend: str) -> None:
    """rhumb_distance/azimuth[_scalar] match rhumb_inverse across scalar/tiny/fan/batch paths."""
    rng = np.random.default_rng(20261214)

    for args in (
        (37.5, -122.4, 35.6762, 139.6503),
        (10.0, 20.0, 40.0, 20.0),
        (0.0, 0.0, 0.0, 10.0),
    ):
        sc_az, sc_s = dromic.rhumb_inverse_scalar(*args)
        s = dromic.rhumb_distance_scalar(*args)
        a = dromic.rhumb_azimuth_scalar(*args)
        assert type(s) is float and type(a) is float
        assert abs(s - sc_s) <= 1e-8 * max(1.0, sc_s) and _ang_err(a, sc_az) <= 1e-12
        assert dromic.rhumb_distance(*args) == s
        assert dromic.rhumb_azimuth(*args) == a
        assert dromic.rhumb_distance(np.float32(args[0]), int(args[1]), args[2], args[3]) == (
            dromic.rhumb_distance_scalar(float(np.float32(args[0])), int(args[1]), args[2], args[3])
        )
    assert math.isnan(dromic.rhumb_distance_scalar(95.0, 0.0, 0.0, 0.0))
    assert math.isnan(dromic.rhumb_azimuth(np.array(95.0), 0.0, 0.0, 0.0))

    for n in (1, 8, 40, 41, 3000):
        la1 = rng.uniform(-80.0, 80.0, n)
        lo1 = rng.uniform(-180.0, 180.0, n)
        la2 = rng.uniform(-80.0, 80.0, n)
        lo2 = rng.uniform(-180.0, 180.0, n)
        if n >= 8:
            lo2[1] = lo1[1]  # meridional
            la2[2] = la1[2]  # zonal
            la2[3] = 90.0  # polar
            la1[4] = 95.0  # invalid
        ref_az, ref_s = dromic.rhumb_inverse(la1, lo1, la2, lo2)
        got_s = dromic.rhumb_distance(la1, lo1, la2, lo2)
        got_a = dromic.rhumb_azimuth(la1, lo1, la2, lo2)
        assert got_s.shape == (n,) and got_s.dtype == np.float64
        np.testing.assert_allclose(got_s, ref_s, rtol=1e-15, atol=1e-8, equal_nan=True)
        assert np.array_equal(np.isnan(got_a), np.isnan(ref_az))
        assert _ang_err(got_a, ref_az) <= 1e-12
        got_s32 = dromic.rhumb_distance(
            la1.astype(np.float32), lo1.astype(np.float32), la2.astype(np.float32), lo2
        )
        ref_s32 = dromic.rhumb_distance(
            la1.astype(np.float32).astype(np.float64),
            lo1.astype(np.float32).astype(np.float64),
            la2.astype(np.float32).astype(np.float64),
            lo2,
        )
        np.testing.assert_allclose(got_s32, ref_s32, rtol=1e-15, atol=1e-8, equal_nan=True)

    # Tiny 1 -> K and K -> 1 fan-out / fan-in
    for k in (1, 8, 48, 49):
        la2 = rng.uniform(-80.0, 80.0, k)
        lo2 = rng.uniform(-180.0, 180.0, k)
        ref_az, ref_s = dromic.rhumb_inverse(np.full(k, 37.5), np.full(k, -122.4), la2, lo2)
        np.testing.assert_allclose(
            dromic.rhumb_distance(37.5, -122.4, la2, lo2), ref_s, rtol=1e-15, atol=1e-8
        )
        assert _ang_err(dromic.rhumb_azimuth(37.5, -122.4, la2, lo2), ref_az) <= 1e-12
        rref_az, rref_s = dromic.rhumb_inverse(la2, lo2, np.full(k, 37.5), np.full(k, -122.4))
        np.testing.assert_allclose(
            dromic.rhumb_distance(la2, lo2, 37.5, -122.4), rref_s, rtol=1e-15, atol=1e-8
        )
        assert _ang_err(dromic.rhumb_azimuth(la2, lo2, 37.5, -122.4), rref_az) <= 1e-12

    # out= identity, aliasing, scalar rejection
    n = 100
    la1 = rng.uniform(-80.0, 80.0, n)
    lo1 = rng.uniform(-180.0, 180.0, n)
    la2 = rng.uniform(-80.0, 80.0, n)
    lo2 = rng.uniform(-180.0, 180.0, n)
    ref_az, ref_s = dromic.rhumb_inverse(la1, lo1, la2, lo2)
    buf = np.empty(n)
    assert dromic.rhumb_distance(la1, lo1, la2, lo2, out=buf) is buf
    np.testing.assert_allclose(buf, ref_s, rtol=1e-15, atol=1e-8)
    abuf = np.empty(n)
    assert dromic.rhumb_azimuth(la1, lo1, la2, lo2, out=abuf) is abuf
    assert _ang_err(abuf, ref_az) <= 1e-12
    alias = lo2.copy()
    assert dromic.rhumb_distance(la1, lo1, la2, alias, out=alias) is alias
    np.testing.assert_allclose(alias, ref_s, rtol=1e-15, atol=1e-8)
    with pytest.raises(ValueError, match="scalar or 0-D"):
        dromic.rhumb_distance(1.0, 2.0, 3.0, 4.0, out=np.empty(1))
    with pytest.raises(ValueError, match="scalar or 0-D"):
        dromic.rhumb_azimuth(np.array(1.0), 2.0, 3.0, 4.0, out=np.empty(()))
    with pytest.raises((TypeError, ValueError)):
        dromic.rhumb_distance(la1, lo1, la2, lo2, out=np.empty(n + 1))


@pytest.mark.parametrize("backend", _BACKENDS, indirect=True)
def test_rhumb_inverse_direct_out_buffers(backend: str) -> None:
    """out= on rhumb_inverse/direct fills and returns caller buffers, safe under aliasing."""
    rng = np.random.default_rng(20261215)
    n = 64
    la1 = rng.uniform(-80.0, 80.0, n)
    lo1 = rng.uniform(-180.0, 180.0, n)
    la2 = rng.uniform(-80.0, 80.0, n)
    lo2 = rng.uniform(-180.0, 180.0, n)
    ref_az, ref_s = dromic.rhumb_inverse(la1, lo1, la2, lo2)
    o1, o2 = np.empty(n), np.empty(n)
    r1, r2 = dromic.rhumb_inverse(la1, lo1, la2, lo2, out=(o1, o2))
    assert r1 is o1 and r2 is o2
    assert _ang_err(o1, ref_az) <= 1e-12
    np.testing.assert_allclose(o2, ref_s, rtol=1e-15, atol=1e-8)
    a, b = la1.copy(), lo1.copy()
    r1a, r2a = dromic.rhumb_inverse(a, b, la2, lo2, out=(a, b))
    assert r1a is a and r2a is b
    assert _ang_err(a, ref_az) <= 1e-12
    np.testing.assert_allclose(b, ref_s, rtol=1e-15, atol=1e-8)

    az = rng.uniform(0.0, 360.0, n)
    s = rng.uniform(1e3, 1e6, n)
    ref_la, ref_lo = dromic.rhumb_direct(la1, lo1, az, s)
    d1, d2 = np.empty(n), np.empty(n)
    q1, q2 = dromic.rhumb_direct(la1, lo1, az, s, out=(d1, d2))
    assert q1 is d1 and q2 is d2
    np.testing.assert_allclose(d1, ref_la, rtol=0.0, atol=1e-12)
    assert _ang_err(d2, ref_lo) <= 1e-12
    c, d = az.copy(), s.copy()
    q1a, q2a = dromic.rhumb_direct(la1, lo1, c, d, out=(d, c))
    assert q1a is d and q2a is c
    np.testing.assert_allclose(d, ref_la, rtol=0.0, atol=1e-12)
    assert _ang_err(c, ref_lo) <= 1e-12

    # 1 -> K broadcast with out=
    k1, k2 = np.empty(n), np.empty(n)
    dromic.rhumb_inverse(37.5, -122.4, la2, lo2, out=(k1, k2))
    f_az, f_s = dromic.rhumb_inverse(np.full(n, 37.5), np.full(n, -122.4), la2, lo2)
    assert _ang_err(k1, f_az) <= 1e-12
    np.testing.assert_allclose(k2, f_s, rtol=1e-15, atol=1e-8)

    with pytest.raises(ValueError, match="scalar or 0-D"):
        dromic.rhumb_inverse(1.0, 2.0, 3.0, 4.0, out=(np.empty(1), np.empty(1)))
    with pytest.raises(ValueError, match="scalar or 0-D"):
        dromic.rhumb_direct(1, 2, 3, 4, out=(np.empty(1), np.empty(1)))
    with pytest.raises(ValueError, match="scalar or 0-D"):
        dromic.rhumb_direct(np.array(1.0), 2.0, 3.0, 4.0, out=(np.empty(()), np.empty(())))
    shared = np.empty(n)
    with pytest.raises((TypeError, ValueError)):
        dromic.rhumb_inverse(la1, lo1, la2, lo2, out=(shared, shared))
    with pytest.raises((TypeError, ValueError)):
        dromic.rhumb_inverse(la1, lo1, la2, lo2, out=(np.empty(n), np.empty(n, dtype=np.float32)))


@pytest.mark.parametrize("backend", _BACKENDS, indirect=True)
def test_rhumb_leg_lengths_and_path_length(backend: str) -> None:
    """rhumb_leg_lengths/path_length match consecutive rhumb_inverse legs with NaN isolation."""
    rng = np.random.default_rng(20261216)
    for m in (2, 10, 48, 49, 500):
        lats = rng.uniform(-80.0, 80.0, m)
        lons = rng.uniform(-180.0, 180.0, m)
        if m >= 10:
            lons[3] = lons[2]  # meridional leg
            lats[6] = lats[5]  # zonal leg
        ref = dromic.rhumb_inverse(lats[:-1], lons[:-1], lats[1:], lons[1:])[1]
        legs = dromic.rhumb_leg_lengths(lats, lons)
        assert legs.shape == (m - 1,) and legs.dtype == np.float64
        np.testing.assert_allclose(legs, ref, rtol=1e-14, atol=1e-8)
        total = dromic.rhumb_path_length(lats, lons)
        assert type(total) is float
        assert abs(total - float(np.sum(ref))) <= 1e-9 * max(1.0, total)
        legs32 = dromic.rhumb_leg_lengths(lats.astype(np.float32), lons.astype(np.float32))
        ref32 = dromic.rhumb_leg_lengths(
            lats.astype(np.float32).astype(np.float64), lons.astype(np.float32).astype(np.float64)
        )
        np.testing.assert_allclose(legs32, ref32, rtol=1e-14, atol=1e-8)

    assert dromic.rhumb_leg_lengths([], []).shape == (0,)
    assert dromic.rhumb_leg_lengths([1.0], [2.0]).shape == (0,)
    assert dromic.rhumb_path_length([], []) == 0.0
    assert dromic.rhumb_path_length([1.0], [2.0]) == 0.0
    bad = dromic.rhumb_leg_lengths([0.0, 1.0, 95.0, 2.0, 3.0], [0.0, 1.0, 1.0, 2.0, 3.0])
    assert np.isfinite(bad[0]) and np.isnan(bad[1]) and np.isnan(bad[2]) and np.isfinite(bad[3])
    assert math.isnan(dromic.rhumb_path_length([0.0, 1.0, 95.0], [0.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="1-D arrays of equal length"):
        dromic.rhumb_leg_lengths(np.zeros(3), np.zeros(4))
    with pytest.raises(ValueError, match="1-D arrays of equal length"):
        dromic.rhumb_path_length(np.zeros((2, 2)), np.zeros((2, 2)))


@pytest.mark.parametrize("backend", _BACKENDS, indirect=True)
def test_rhumb_intermediate_modes_and_edges(backend: str) -> None:
    """rhumb_intermediate samples the rhumb line with pinned endpoints in both modes."""
    lat1, lon1, lat2, lon2 = 37.5, -122.4, 35.6762, 139.6503
    azi, s12 = dromic.rhumb_inverse_scalar(lat1, lon1, lat2, lon2)
    for n in (2, 5, 50, 70):
        lats, lons = dromic.rhumb_intermediate(lat1, lon1, lat2, lon2, n_points=n)
        assert lats.shape == (n,) and lons.dtype == np.float64
        ref_la, ref_lo = dromic.rhumb_direct(
            np.full(n, lat1), np.full(n, lon1), np.full(n, azi), np.linspace(0.0, s12, n)
        )
        np.testing.assert_allclose(lats, ref_la, rtol=0.0, atol=1e-9)
        assert _ang_err(lons, ref_lo) <= 1e-9
        assert lats[0] == lat1 and lons[0] == lon1 and lats[-1] == lat2 and lons[-1] == lon2
        assert np.all((lons >= -180.0) & (lons < 180.0))

    la_ex, _ = dromic.rhumb_intermediate(lat1, lon1, lat2, lon2, n_points=3, include_start=False)
    la_full, _ = dromic.rhumb_intermediate(lat1, lon1, lat2, lon2, n_points=4)
    np.testing.assert_allclose(la_ex, la_full[1:], rtol=0.0, atol=1e-12)
    la_s, lo_s = dromic.rhumb_intermediate(lat1, lon1, lat2, lon2, n_points=1, include_end=False)
    assert la_s.tolist() == [lat1] and lo_s.tolist() == [lon1]
    la_e, lo_e = dromic.rhumb_intermediate(lat1, lon1, lat2, lon2, n_points=1, include_start=False)
    assert la_e.tolist() == [lat2] and lo_e.tolist() == [lon2]
    la_m, _ = dromic.rhumb_intermediate(
        lat1, lon1, lat2, lon2, n_points=1, include_start=False, include_end=False
    )
    mid_la, _ = dromic.rhumb_direct_scalar(lat1, lon1, azi, s12 / 2.0)
    assert abs(la_m[0] - mid_la) <= 1e-9
    assert dromic.rhumb_intermediate(lat1, lon1, lat2, lon2, n_points=0)[0].shape == (0,)

    max_ds = 750_000.0
    n_seg = math.ceil(s12 / max_ds)
    d_la, d_lo = dromic.rhumb_intermediate(lat1, lon1, lat2, lon2, max_del_s=max_ds)
    assert d_la.shape == (n_seg + 1,)
    assert float(np.max(dromic.rhumb_leg_lengths(d_la, d_lo))) <= max_ds * (1.0 + 1e-12)
    i_la, _ = dromic.rhumb_intermediate(
        lat1, lon1, lat2, lon2, max_del_s=max_ds, include_start=False, include_end=False
    )
    assert i_la.shape == (n_seg - 1,)
    assert dromic.rhumb_intermediate(
        lat1, lon1, lat2, lon2, max_del_s=1e9, include_start=False, include_end=False
    )[0].shape == (0,)

    # Coincident, pole endpoint, antimeridian wrap, -0.0, invalid domain
    c_la, c_lo = dromic.rhumb_intermediate(5.0, 5.0, 5.0, 5.0, max_del_s=1000.0)
    assert c_la.tolist() == [5.0, 5.0] and c_lo.tolist() == [5.0, 5.0]
    p_la, p_lo = dromic.rhumb_intermediate(10.0, 20.0, 90.0, 20.0, n_points=6)
    assert p_la[-1] == 90.0 and p_lo[-1] == 20.0 and np.all(np.isfinite(p_la))
    _, w_lo = dromic.rhumb_intermediate(0.0, 179.0, 0.0, -179.0, n_points=3)
    assert w_lo[0] == 179.0 and w_lo[-1] == -179.0 and abs(w_lo[1] - (-180.0)) <= 1e-9
    z_la, z_lo = dromic.rhumb_intermediate(-0.0, -0.0, 1.0, 1.0, n_points=2)
    assert math.copysign(1.0, float(z_la[0])) == 1.0 and math.copysign(1.0, float(z_lo[0])) == 1.0
    _, b_lo = dromic.rhumb_intermediate(0.0, 540.0, 0.0, 10.0, n_points=2)
    assert b_lo[0] == -180.0
    for bad in ((95.0, 0.0, 0.0, 0.0), (0.0, math.nan, 0.0, 0.0), (0.0, 0.0, 0.0, math.inf)):
        nb_la, nb_lo = dromic.rhumb_intermediate(*bad, n_points=4)
        assert nb_la.shape == (4,) and np.all(np.isnan(nb_la)) and np.all(np.isnan(nb_lo))
        assert np.isnan(dromic.rhumb_intermediate(*bad, max_del_s=10.0)[0]).tolist() == [True]

    with pytest.raises(ValueError, match="Exactly one"):
        dromic.rhumb_intermediate(lat1, lon1, lat2, lon2)
    with pytest.raises(ValueError, match="Exactly one"):
        dromic.rhumb_intermediate(lat1, lon1, lat2, lon2, n_points=2, max_del_s=1.0)
    with pytest.raises(ValueError, match="n_points must be >= 2"):
        dromic.rhumb_intermediate(lat1, lon1, lat2, lon2, n_points=1)
    with pytest.raises(ValueError, match="n_points must be an int"):
        dromic.rhumb_intermediate(lat1, lon1, lat2, lon2, n_points=False)
    with pytest.raises(ValueError, match="max_del_s"):
        dromic.rhumb_intermediate(lat1, lon1, lat2, lon2, max_del_s=-1.0)


# ---------------------------------------------------------------------------
# Tier 2: `with rhumb_backend(...)` scoped backend context manager
# ---------------------------------------------------------------------------


def _assert_no_active_scope() -> None:
    from dromic import _lines
    from dromic._rhumb_scalar import (
        rhumb_azimuth_scalar_math,
        rhumb_direct_scalar_math,
        rhumb_distance_scalar_math,
        rhumb_inverse_scalar_math,
    )

    assert dromic._ACTIVE_CTX_COUNT == 0
    assert dromic._CTX_BUNDLE.get() is None
    assert _lines._LINES_CTX_GETTER is None
    # Zero-overhead invariant: direct kernel pointers when no scope is active
    assert dromic._RHUMB_INV_SCALAR_IMPL is rhumb_inverse_scalar_math
    assert dromic._RHUMB_DIR_SCALAR_IMPL is rhumb_direct_scalar_math
    assert dromic._RHUMB_DIST_SCALAR_IMPL is rhumb_distance_scalar_math
    assert dromic._RHUMB_AZI_SCALAR_IMPL is rhumb_azimuth_scalar_math


def test_rhumb_backend_scope_dispatch_nesting_and_exceptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scoped backend dispatches to Numba, nests, restores on exceptions, keeps 0-overhead."""
    pytest.importorskip("numba")
    import dromic._rhumb_numba as nbmod

    dromic.set_rhumb_backend("numpy")
    _assert_no_active_scope()
    assert dromic.get_numba_parallel() == (True, 2048)

    calls = {"dist": 0, "inv": 0}
    real_dist = nbmod.rhumb_distance_scalar_numba
    real_inv = nbmod.rhumb_inverse_numba

    def spy_dist(a: float, b: float, c: float, d: float) -> float:
        calls["dist"] += 1
        return real_dist(a, b, c, d)

    def spy_inv(*args: Any, **kwargs: Any) -> Any:
        calls["inv"] += 1
        return real_inv(*args, **kwargs)

    monkeypatch.setattr(nbmod, "rhumb_distance_scalar_numba", spy_dist)
    monkeypatch.setattr(nbmod, "rhumb_inverse_numba", spy_inv)

    ref_s = dromic.rhumb_distance_scalar(10.0, 20.0, 30.0, 40.0)
    arr = np.linspace(-50.0, 50.0, 100)
    with dromic.rhumb_backend("numba", parallel=False, parallel_threshold=4_096):
        assert dromic.get_rhumb_backend() == "numba"
        assert dromic.get_numba_parallel() == (False, 4_096)
        assert dromic.rhumb_distance_scalar(10.0, 20.0, 30.0, 40.0) == pytest.approx(
            ref_s, rel=0.0, abs=1e-8
        )
        dromic.rhumb_inverse(arr, arr, arr[::-1], arr[::-1].copy())
        assert calls == {"dist": 1, "inv": 1}

        with dromic.rhumb_backend("numpy"):
            assert dromic.get_rhumb_backend() == "numpy"
            assert dromic.get_numba_parallel() == (False, 4_096)  # inherited
            dromic.rhumb_distance_scalar(10.0, 20.0, 30.0, 40.0)
            dromic.rhumb_inverse(arr, arr, arr[::-1], arr[::-1].copy())
            assert calls == {"dist": 1, "inv": 1}
            assert dromic._ACTIVE_CTX_COUNT == 2

        assert dromic.get_rhumb_backend() == "numba"
        dromic.rhumb_distance(10.0, 20.0, 30.0, 40.0)
        assert calls["dist"] == 2

        # Process-wide changes inside a scope do not leak into the scope
        dromic.set_numba_parallel(True, threshold=123)
        assert dromic.get_numba_parallel() == (False, 4_096)

    assert dromic.get_rhumb_backend() == "numpy"
    assert dromic.get_numba_parallel() == (True, 123)
    dromic.set_numba_parallel(True, threshold=2048)
    dromic.rhumb_distance_scalar(10.0, 20.0, 30.0, 40.0)
    assert calls["dist"] == 2
    _assert_no_active_scope()

    with pytest.raises(RuntimeError, match="boom"), dromic.rhumb_backend("numba"):
        assert dromic.get_rhumb_backend() == "numba"
        raise RuntimeError("boom")
    assert dromic.get_rhumb_backend() == "numpy"
    _assert_no_active_scope()

    # set_rhumb_backend inside a scope changes the process default only
    try:
        with dromic.rhumb_backend("numpy"):
            dromic.set_rhumb_backend("numba")
            assert dromic.get_rhumb_backend() == "numpy"
        assert dromic.get_rhumb_backend() == "numba"
        assert dromic._RHUMB_DIST_SCALAR_IMPL is nbmod.rhumb_distance_scalar_numba
    finally:
        dromic.set_rhumb_backend("numpy")
    _assert_no_active_scope()

    with pytest.raises(ValueError, match="Unsupported rhumb backend"):
        dromic.rhumb_backend("bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="parallel_threshold"):
        dromic.rhumb_backend("numpy", parallel_threshold=0)
    _assert_no_active_scope()


def test_rhumb_backend_scope_lines_and_points_isolation() -> None:
    """RhumbLine/RhumbPoint follow the scoped backend; other threads stay on the default."""
    pytest.importorskip("numba")
    from dromic import _lines

    dromic.set_rhumb_backend("numpy")
    line = dromic.RhumbLine(37.5, -122.4, 65.0)
    p1 = dromic.RhumbPoint(37.5, -122.4)
    p2 = dromic.RhumbPoint(35.6762, 139.6503)
    dists = np.linspace(0.0, 5e6, 300)
    ref_pos = line.position(dists)
    ref_inv = p1.inverse_to(p2)
    ref_scalar = line.position_scalar(1.5e6)

    seen_other: list[Any] = []

    def other_thread() -> None:
        getter = _lines._LINES_CTX_GETTER
        seen_other.append(None if getter is None else getter()[0])
        seen_other.append(dromic.get_rhumb_backend())

    with dromic.rhumb_backend("numba"):
        getter = _lines._LINES_CTX_GETTER
        assert getter is not None and getter()[0] is not None
        got_pos = line.position(dists)
        got_inv = p1.inverse_to(p2)
        got_scalar = line.position_scalar(1.5e6)
        t = threading.Thread(target=other_thread)
        t.start()
        t.join()

    assert seen_other == [None, "numpy"]
    np.testing.assert_allclose(got_pos[0], ref_pos[0], rtol=0.0, atol=1e-12)
    assert _ang_err(got_pos[1], ref_pos[1]) <= 1e-12
    assert _ang_err(got_inv[0], ref_inv[0]) <= 1e-12
    assert abs(got_inv[1] - ref_inv[1]) <= 1e-8
    assert abs(got_scalar[0] - ref_scalar[0]) <= 1e-12
    _assert_no_active_scope()


def test_rhumb_backend_scope_8_threads_isolated() -> None:
    """8 threads with interleaved scopes each observe only their own backend."""
    pytest.importorskip("numba")
    dromic.set_rhumb_backend("numpy")
    rng = np.random.default_rng(20261217)
    n = 256
    la1 = rng.uniform(-80.0, 80.0, n)
    lo1 = rng.uniform(-180.0, 180.0, n)
    la2 = rng.uniform(-80.0, 80.0, n)
    lo2 = rng.uniform(-180.0, 180.0, n)
    ref_az, ref_s = dromic.rhumb_inverse(la1, lo1, la2, lo2)
    ref_sc = dromic.rhumb_inverse_scalar(37.5, -122.4, 35.6762, 139.6503)
    with dromic.rhumb_backend("numba"):  # warm JIT outside the race
        dromic.rhumb_inverse(la1, lo1, la2, lo2)
        dromic.rhumb_inverse_scalar(37.5, -122.4, 35.6762, 139.6503)
        dromic.rhumb_distance(la1, lo1, la2, lo2)
    barrier = threading.Barrier(8)

    def worker(idx: int) -> int:
        barrier.wait(timeout=10.0)
        checks = 0
        for it in range(60):
            mode = (idx + it) % 3
            if mode == 2:
                name = dromic.get_rhumb_backend()
                assert name == "numpy"
                az, s = dromic.rhumb_inverse(la1, lo1, la2, lo2)
            else:
                want = "numba" if mode == 0 else "numpy"
                with dromic.rhumb_backend(want, parallel=bool(idx & 1)):  # type: ignore[arg-type]
                    assert dromic.get_rhumb_backend() == want
                    assert dromic.get_numba_parallel()[0] is bool(idx & 1)
                    az, s = dromic.rhumb_inverse(la1, lo1, la2, lo2)
                    sc = dromic.rhumb_inverse_scalar(37.5, -122.4, 35.6762, 139.6503)
                    assert _ang_err(sc[0], ref_sc[0]) <= 1e-12
                    assert abs(sc[1] - ref_sc[1]) <= 1e-8
                    d = dromic.rhumb_distance(la1, lo1, la2, lo2)
                    np.testing.assert_allclose(d, ref_s, rtol=1e-15, atol=1e-8)
                    assert dromic.get_rhumb_backend() == want
            assert _ang_err(az, ref_az) <= 1e-12
            np.testing.assert_allclose(s, ref_s, rtol=1e-15, atol=1e-8)
            checks += 1
        return checks

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = [f.result() for f in [pool.submit(worker, i) for i in range(8)]]
    assert results == [60] * 8
    assert dromic.get_rhumb_backend() == "numpy"
    _assert_no_active_scope()


def test_rhumb_backend_scope_asyncio_tasks_isolated() -> None:
    """Interleaved coroutine tasks keep independent scoped backends across awaits.

    Mirrors asyncio Task semantics (each task steps inside its own copied
    `contextvars.Context`) with a socket-free round-robin scheduler, since the
    Windows Proactor event loop requires a loopback socketpair.
    """
    pytest.importorskip("numba")
    import contextvars
    import types

    dromic.set_rhumb_backend("numpy")

    @types.coroutine
    def _yield() -> Iterator[None]:
        yield None

    async def task(want: str, steps: int) -> list[str]:
        seen: list[str] = []
        with dromic.rhumb_backend(want):  # type: ignore[arg-type]
            for _ in range(steps):
                await _yield()
                seen.append(dromic.get_rhumb_backend())
                dromic.rhumb_distance_scalar(10.0, 20.0, 30.0, 40.0)
        seen.append(dromic.get_rhumb_backend())
        return seen

    specs = [("numba", 5), ("numpy", 7), ("numba", 3), ("numpy", 4)]
    running = [(contextvars.copy_context(), task(w, s)) for w, s in specs]
    results: list[list[str] | None] = [None] * len(running)
    pending = list(range(len(running)))
    while pending:
        for idx in list(pending):
            ctx, coro = running[idx]
            try:
                ctx.run(coro.send, None)
            except StopIteration as stop:
                results[idx] = stop.value
                pending.remove(idx)
        # The driver's own context never sees any task's scope
        assert dromic.get_rhumb_backend() == "numpy"

    assert results[0] == ["numba"] * 5 + ["numpy"]
    assert results[1] == ["numpy"] * 7 + ["numpy"]
    assert results[2] == ["numba"] * 3 + ["numpy"]
    assert results[3] == ["numpy"] * 4 + ["numpy"]
    _assert_no_active_scope()


def test_masked_array_propagates_nan_rhumb_and_geodesic() -> None:
    """Masked entries in `np.ma.MaskedArray` become `NaN` without mutating valid lanes."""
    raw_la1 = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    raw_lo1 = np.array([5.0, 15.0, 25.0, 35.0], dtype=np.float64)
    raw_la2 = np.array([15.0, 25.0, 35.0, 45.0], dtype=np.float64)
    raw_lo2 = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    m_la1: Any = np.ma.masked_array(raw_la1, mask=[False, True, False, False])
    m_lo2: Any = np.ma.masked_array(raw_lo2, mask=[False, False, True, False])
    # Masking an integer array also converts cleanly to float64 with NaN
    m_az: Any = np.ma.masked_array(np.array([45, 90, 135, 180]), mask=[False, True, False, False])
    m_s: Any = np.ma.masked_array(
        np.array([1e4, 2e4, 3e4, 4e4], dtype=np.float32), mask=[False, False, True, False]
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r_az, r_s = dromic.rhumb_inverse(m_la1, raw_lo1, raw_la2, m_lo2)
        r_d = dromic.rhumb_distance(m_la1, raw_lo1, raw_la2, m_lo2)
        r_a = dromic.rhumb_azimuth(m_la1, raw_lo1, raw_la2, m_lo2)
        r_l2, r_o2 = dromic.rhumb_direct(m_la1, raw_lo1, m_az, m_s)

        g_a1, g_a2, g_s = dromic.geodesic_inverse(m_la1, raw_lo1, raw_la2, m_lo2)
        g_d = dromic.geodesic_distance(m_la1, raw_lo1, raw_la2, m_lo2)
        g_a = dromic.geodesic_azimuth(m_la1, raw_lo1, raw_la2, m_lo2)
        g_l2, g_o2, g_az2 = dromic.geodesic_direct(m_la1, raw_lo1, m_az, m_s)

        gx, ga = dromic.geodesic_cross_track(0.0, 0.0, 0.0, 10.0, m_la1, raw_lo1)
        rx, ra = dromic.rhumb_cross_track(0.0, 0.0, 0.0, 10.0, m_la1, raw_lo1)

    for arr in (r_az, r_s, r_d, r_a, r_l2, r_o2, g_a1, g_a2, g_s, g_d, g_a, g_l2, g_o2, g_az2):
        assert type(arr) is np.ndarray
        assert arr.dtype == np.float64
        assert np.isfinite(arr[0]) and np.isfinite(arr[3])
        assert np.isnan(arr[1]) and np.isnan(arr[2])

    for arr in (gx, ga, rx, ra):
        assert type(arr) is np.ndarray
        assert np.isfinite(arr[0]) and np.isfinite(arr[2]) and np.isfinite(arr[3])
        assert np.isnan(arr[1])

    # Unmasked lanes match unmasked baseline to 0 ULP
    ref_az, ref_s = dromic.rhumb_inverse(raw_la1, raw_lo1, raw_la2, raw_lo2)
    assert r_az[0] == ref_az[0] and r_az[3] == ref_az[3]
    assert r_s[0] == ref_s[0] and r_s[3] == ref_s[3]


def test_rhumb_threads_api_validation_and_zero_ulp_parity() -> None:
    """Pure-NumPy `set_rhumb_threads` / `threads=` validates inputs and matches 1T to 0 ULP."""
    orig_w, orig_t = dromic.get_rhumb_threads()
    assert orig_w == 1 and orig_t == 32_768

    for bad in (0, -1, True, False, 1.5):
        with pytest.raises(ValueError):
            dromic.set_rhumb_threads(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            dromic.rhumb_inverse(
                np.zeros(4),
                np.zeros(4),
                np.ones(4),
                np.ones(4),
                threads=bad,  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError):
        dromic.set_rhumb_threads(2, threshold=0)
    with pytest.raises(ValueError):
        dromic.set_rhumb_threads(2, threshold=True)

    rng = np.random.default_rng(20261208)
    n = 160_000
    la1 = rng.uniform(-85.0, 85.0, n)
    lo1 = rng.uniform(-180.0, 180.0, n)
    la2 = rng.uniform(-85.0, 85.0, n)
    lo2 = rng.uniform(-180.0, 180.0, n)
    az = rng.uniform(0.0, 360.0, n)
    s12 = rng.uniform(1e2, 5e5, n)
    # Inject poles, invalid lanes, and extreme longitudes across chunk boundaries
    la1[0], lo1[0] = 90.0, 1e308
    la2[65_536], lo2[65_536] = 95.0, np.nan
    s12[131_072] = 3e7  # pole overshoot

    try:
        dromic.set_rhumb_backend("numpy")
        ref_inv = dromic.rhumb_inverse(la1, lo1, la2, lo2, threads=1)
        ref_dir = dromic.rhumb_direct(la1, lo1, az, s12, threads=1)
        ref_dist = dromic.rhumb_distance(la1, lo1, la2, lo2, threads=1)
        ref_azi = dromic.rhumb_azimuth(la1, lo1, la2, lo2, threads=1)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            t4_inv = dromic.rhumb_inverse(la1, lo1, la2, lo2, threads=4)
            t4_dir = dromic.rhumb_direct(la1, lo1, az, s12, threads=4)
            t4_dist = dromic.rhumb_distance(la1, lo1, la2, lo2, threads=4)
            t4_azi = dromic.rhumb_azimuth(la1, lo1, la2, lo2, threads=4)

            dromic.set_rhumb_threads(4, threshold=65_536)
            assert dromic.get_rhumb_threads() == (4, 65_536)
            g_inv = dromic.rhumb_inverse(la1, lo1, la2, lo2)
            g_dir = dromic.rhumb_direct(la1, lo1, az, s12)

        np.testing.assert_array_equal(t4_inv[0], ref_inv[0])
        np.testing.assert_array_equal(t4_inv[1], ref_inv[1])
        np.testing.assert_array_equal(t4_dir[0], ref_dir[0])
        np.testing.assert_array_equal(t4_dir[1], ref_dir[1])
        np.testing.assert_array_equal(t4_dist, ref_dist)
        np.testing.assert_array_equal(t4_azi, ref_azi)
        np.testing.assert_array_equal(g_inv[0], ref_inv[0])
        np.testing.assert_array_equal(g_inv[1], ref_inv[1])
        np.testing.assert_array_equal(g_dir[0], ref_dir[0])
        np.testing.assert_array_equal(g_dir[1], ref_dir[1])
    finally:
        dromic.set_rhumb_threads(orig_w, threshold=orig_t)
        assert dromic.get_rhumb_threads() == (orig_w, orig_t)


def test_lines_bundle_atomic_no_torn_reads_8_threads() -> None:
    """Concurrent backend flips cause zero torn reads on RhumbLine/RhumbPoint/RhumbPointTable."""
    pytest.importorskip("numba")

    rng = np.random.default_rng(20261209)
    v_lats = rng.uniform(-80.0, 80.0, 64)
    v_lons = rng.uniform(-180.0, 180.0, 64)
    u_idx = rng.integers(0, 64, 256)
    v_idx = rng.integers(0, 64, 256)
    dists = np.linspace(0.0, 2e6, 128)

    dromic.set_rhumb_backend("numpy")
    line = dromic.RhumbLine(36.85, -76.29, 62.5)
    p1 = dromic.RhumbPoint(36.85, -76.29)
    p2 = dromic.RhumbPoint(50.11, -5.53)
    table = dromic.RhumbPointTable(v_lats, v_lons)

    ref_line = line.position(dists)
    ref_pt_inv = p1.inverse_to(p2)
    ref_pt_azi = p1.azimuth_to(p2)
    ref_tbl_d = table.distance_edges(u_idx, v_idx)

    # Warm JIT outside contention (threshold > batch size avoids concurrent Numba workqueue prange)
    with dromic.rhumb_backend("numba", parallel=True, parallel_threshold=32_768):
        line.position(dists)
        line.position_scalar(500_000.0)
        p1.inverse_to(p2)
        p1.distance_to(p2)
        p1.azimuth_to(p2)
        table.distance_edges(u_idx, v_idx)
        table.inverse_from(0, v_idx[:32])
        dromic.RhumbPointTable(v_lats, v_lons)

    barrier = threading.Barrier(8)
    stop_event = threading.Event()
    orig_par, orig_thr = dromic.get_numba_parallel()

    def toggler() -> None:
        barrier.wait(timeout=10.0)
        for i in range(400):
            if i & 1:
                dromic.set_rhumb_backend("numba", parallel=True, parallel_threshold=32_768)
            else:
                dromic.set_rhumb_backend("numpy", parallel=False, parallel_threshold=512)

    def reader(worker_id: int) -> None:
        barrier.wait(timeout=10.0)
        iters = 0
        while not stop_event.is_set() or iters < 40:
            if (worker_id + iters) % 3 == 0:
                with dromic.rhumb_backend(
                    "numba" if (iters & 1) else "numpy", parallel_threshold=32_768
                ):
                    got_l = line.position(dists)
                    got_a = p1.azimuth_to(p2)
                    got_d = table.distance_edges(u_idx, v_idx)
            else:
                got_l = line.position(dists)
                got_a = p1.azimuth_to(p2)
                got_d = table.distance_edges(u_idx, v_idx)
            np.testing.assert_allclose(got_l[0], ref_line[0], rtol=0.0, atol=1e-12)
            assert _ang_err(got_l[1], ref_line[1]) <= 1e-12
            assert _ang_err(got_a, ref_pt_azi) <= 1e-12
            got_i = p1.inverse_to(p2)
            assert abs(got_i[1] - ref_pt_inv[1]) <= 1e-8
            np.testing.assert_allclose(got_d, ref_tbl_d, rtol=0.0, atol=1e-8)
            iters += 1

    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            t_futs = [pool.submit(toggler), pool.submit(toggler)]
            r_futs = [pool.submit(reader, idx) for idx in range(6)]
            try:
                for fut in t_futs:
                    fut.result()
            finally:
                stop_event.set()
            for fut in r_futs:
                fut.result()
    finally:
        dromic.set_numba_parallel(orig_par, threshold=orig_thr)
        dromic.set_rhumb_backend("numpy")
    _assert_no_active_scope()
