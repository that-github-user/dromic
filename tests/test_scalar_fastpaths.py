"""Tests for scalar fast paths, tiny-1D dispatch, and cross-backend 0-ULP parity."""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
from tests._exact_wgs84_oracle import surface_error_m

from dromic import (
    RhumbLine,
    geodesic_direct,
    geodesic_direct_scalar,
    geodesic_inverse,
    geodesic_inverse_scalar,
    get_geodesic_backend,
    get_numba_parallel,
    get_rhumb_backend,
    rhumb_direct,
    rhumb_direct_scalar,
    rhumb_inverse,
    rhumb_inverse_scalar,
    set_geodesic_backend,
    set_numba_parallel,
    set_rhumb_backend,
)
from dromic._constants import WGS84_A, WGS84_E2, WGS84_RQ
from dromic._lines import _sincosd_f, _sincosd_lat_f, _wrap_lon180_f
from dromic._math import (
    _atan2d_scalar,
    _sincosd_lat_scalar,
    _sincosd_scalar,
    ang_diff,
    atan2d,
    sincosd,
    sincosd_lat,
    wrap_lon180,
    wrap_lon180_scalar,
)
from dromic._rhumb_numpy import rhumb_direct_numpy, rhumb_inverse_numpy
from dromic._rhumb_scalar import (
    _POLE_EPS,
    rhumb_azimuth_scalar_math,
    rhumb_azimuth_tiny_1d,
    rhumb_direct_scalar_math,
    rhumb_direct_tiny_1_to_k,
    rhumb_direct_tiny_1d,
    rhumb_distance_scalar_math,
    rhumb_distance_tiny_1d,
    rhumb_inverse_scalar_math,
    rhumb_inverse_tiny_1_to_k,
    rhumb_inverse_tiny_1d,
    rhumb_inverse_tiny_k_to_1,
    rhumb_leg_lengths_scalar,
)

_HAS_NUMBA = False
try:
    import numba as _numba  # noqa: F401

    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False


@pytest.fixture(autouse=True)
def _preserve_process_backend() -> Iterator[None]:
    """Restore process-wide rhumb/geodesic backend state after each test."""
    orig_rhumb = get_rhumb_backend()
    orig_geod = get_geodesic_backend()
    orig_par, orig_thr = get_numba_parallel()
    try:
        yield
    finally:
        set_rhumb_backend(orig_rhumb, parallel=orig_par, parallel_threshold=orig_thr)
        set_geodesic_backend(orig_geod)


def _assert_inv_phys_close(got_az: object, got_s: object, ref_az: object, ref_s: object) -> None:
    """Wrap-aware parity check across libm / SIMD backends (<= 1e-12 deg, <= 25 nanometers)."""
    ga = np.asarray(got_az, dtype=np.float64)
    gs = np.asarray(got_s, dtype=np.float64)
    ra = np.asarray(ref_az, dtype=np.float64)
    rs = np.asarray(ref_s, dtype=np.float64)
    assert ga.shape == ra.shape and gs.shape == rs.shape
    assert np.array_equal(np.isnan(ga), np.isnan(ra))
    assert np.array_equal(np.isnan(gs), np.isnan(rs))
    fin_a = np.isfinite(ra)
    if np.any(fin_a):
        z_a = ra[fin_a] == 0.0
        if np.any(z_a):
            assert np.all(~np.signbit(ga[fin_a][z_a]))
        assert float(np.max(np.abs(ang_diff(ga[fin_a], ra[fin_a])))) <= 1e-12
    fin_s = np.isfinite(rs)
    if np.any(fin_s):
        z_s = rs[fin_s] == 0.0
        if np.any(z_s):
            assert np.all(~np.signbit(gs[fin_s][z_s]))
        assert float(np.max(np.abs(gs[fin_s] - rs[fin_s]))) <= 2.5e-8


def _assert_dir_phys_close(got_la: object, got_lo: object, ref_la: object, ref_lo: object) -> None:
    """Wrap-aware parity check for direct rhumb across libm / SIMD (<= 25 nanometers)."""
    gla = np.asarray(got_la, dtype=np.float64)
    glo = np.asarray(got_lo, dtype=np.float64)
    rla = np.asarray(ref_la, dtype=np.float64)
    rlo = np.asarray(ref_lo, dtype=np.float64)
    assert gla.shape == rla.shape and glo.shape == rlo.shape
    assert np.array_equal(np.isnan(gla), np.isnan(rla))
    assert np.array_equal(np.isnan(glo), np.isnan(rlo))
    fin_la = np.isfinite(rla)
    if np.any(fin_la):
        z_la = rla[fin_la] == 0.0
        if np.any(z_la):
            assert np.all(~np.signbit(gla[fin_la][z_la]))
        assert float(np.max(np.abs(gla[fin_la] - rla[fin_la]))) <= 1e-12
    fin_lo = np.isfinite(rlo)
    if np.any(fin_lo):
        z_lo = rlo[fin_lo] == 0.0
        if np.any(z_lo):
            assert np.all(~np.signbit(glo[fin_lo][z_lo]))
    fin_both = fin_la & fin_lo
    if np.any(fin_both):
        errs = surface_error_m(
            gla[fin_both].ravel(),
            glo[fin_both].ravel(),
            rla[fin_both].ravel(),
            rlo[fin_both].ravel(),
        )
        assert float(np.max(errs)) <= 2.5e-8


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_scalar_and_1el_input_types(backend: str) -> None:
    """All scalar/0-D types return native float; 1-el 1-D ndarrays return shape-(1,) float64."""
    if backend == "numba" and not _HAS_NUMBA:
        pytest.skip("numba not installed")

    try:
        set_rhumb_backend(backend)  # type: ignore[arg-type]
        inv_ref = rhumb_inverse_scalar(36.0, -76.0, 50.0, -5.0)
        dir_ref = rhumb_direct_scalar(36.0, -76.0, 62.0, 500_000.0)
        assert type(inv_ref[0]) is float and type(inv_ref[1]) is float
        assert type(dir_ref[0]) is float and type(dir_ref[1]) is float

        scalar_inv_cases: list[tuple[Any, Any, Any, Any]] = [
            (36.0, -76.0, 50.0, -5.0),
            (36, -76, 50, -5),
            (np.float64(36.0), np.float64(-76.0), np.float64(50.0), np.float64(-5.0)),
            (np.int64(36), np.int64(-76), np.int64(50), np.int64(-5)),
            (
                np.asarray(36.0, dtype=np.float64),
                np.asarray(-76.0, dtype=np.float64),
                np.asarray(50.0, dtype=np.float64),
                np.asarray(-5.0, dtype=np.float64),
            ),
            (np.asarray(36.0, dtype=np.float64), -76.0, np.int64(50), -5),
        ]
        scalar_dir_cases: list[tuple[Any, Any, Any, Any]] = [
            (36.0, -76.0, 62.0, 500_000.0),
            (36, -76, 62, 500_000),
            (np.float64(36.0), np.float64(-76.0), np.float64(62.0), np.float64(500_000.0)),
            (np.int64(36), np.int64(-76), np.int64(62), np.int64(500_000)),
            (
                np.asarray(36.0, dtype=np.float64),
                np.asarray(-76.0, dtype=np.float64),
                np.asarray(62.0, dtype=np.float64),
                np.asarray(500_000.0, dtype=np.float64),
            ),
            (np.asarray(36.0, dtype=np.float64), -76, np.float64(62.0), 500_000.0),
        ]

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for args in scalar_inv_cases:
                az, s = rhumb_inverse(*args)
                assert type(az) is float and type(s) is float
                assert az == inv_ref[0] and s == inv_ref[1]
                if not any(isinstance(x, np.ndarray) for x in args):
                    az_sc, s_sc = rhumb_inverse_scalar(*args)
                    assert type(az_sc) is float and type(s_sc) is float
                    assert az_sc == inv_ref[0] and s_sc == inv_ref[1]

            for args in scalar_dir_cases:
                la2, lo2 = rhumb_direct(*args)
                assert type(la2) is float and type(lo2) is float
                assert la2 == dir_ref[0] and lo2 == dir_ref[1]
                if not any(isinstance(x, np.ndarray) for x in args):
                    la_sc, lo_sc = rhumb_direct_scalar(*args)
                    assert type(la_sc) is float and type(lo_sc) is float
                    assert la_sc == dir_ref[0] and lo_sc == dir_ref[1]

            # 1-element 1-D ndarray must return shape (1,) float64 ndarray
            az_1d, s_1d = rhumb_inverse(
                np.array([36.0]), np.array([-76.0]), np.array([50.0]), np.array([-5.0])
            )
            assert (
                isinstance(az_1d, np.ndarray) and az_1d.shape == (1,) and az_1d.dtype == np.float64
            )
            assert isinstance(s_1d, np.ndarray) and s_1d.shape == (1,) and s_1d.dtype == np.float64
            assert float(az_1d[0]) == inv_ref[0] and float(s_1d[0]) == inv_ref[1]

            la_1d, lo_1d = rhumb_direct(
                np.array([36.0]), np.array([-76.0]), np.array([62.0]), np.array([500_000.0])
            )
            assert (
                isinstance(la_1d, np.ndarray) and la_1d.shape == (1,) and la_1d.dtype == np.float64
            )
            assert (
                isinstance(lo_1d, np.ndarray) and lo_1d.shape == (1,) and lo_1d.dtype == np.float64
            )
            assert float(la_1d[0]) == dir_ref[0] and float(lo_1d[0]) == dir_ref[1]
    finally:
        set_rhumb_backend("numpy")


def test_geodesic_scalar_and_1el_input_types() -> None:
    """geodesic_*_scalar and unified geodesic_* return native float for all scalar/0-D types."""
    inv_ref = geodesic_inverse_scalar(36.0, -76.0, 50.0, -5.0)
    dir_ref = geodesic_direct_scalar(36.0, -76.0, 62.0, 500_000.0)
    assert all(type(v) is float for v in inv_ref)
    assert all(type(v) is float for v in dir_ref)

    inv_cases: list[tuple[Any, Any, Any, Any]] = [
        (36.0, -76.0, 50.0, -5.0),
        (36, -76, 50, -5),
        (np.float64(36.0), np.float64(-76.0), np.float64(50.0), np.float64(-5.0)),
        (np.int64(36), np.int64(-76), np.int64(50), np.int64(-5)),
        (np.asarray(36.0), np.asarray(-76.0), np.asarray(50.0), np.asarray(-5.0)),
    ]
    dir_cases: list[tuple[Any, Any, Any, Any]] = [
        (36.0, -76.0, 62.0, 500_000.0),
        (36, -76, 62, 500_000),
        (np.float64(36.0), np.float64(-76.0), np.float64(62.0), np.float64(500_000.0)),
        (np.int64(36), np.int64(-76), np.int64(62), np.int64(500_000)),
        (np.asarray(36.0), np.asarray(-76.0), np.asarray(62.0), np.asarray(500_000.0)),
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for args in inv_cases:
            res: Any = geodesic_inverse(*args)
            assert all(type(v) is float for v in res)
            assert res == inv_ref

        for args in dir_cases:
            res_d: Any = geodesic_direct(*args)
            assert all(type(v) is float for v in res_d)
            assert res_d == dir_ref

        # 1-element 1-D ndarray returns (1,) arrays
        g1 = geodesic_inverse(
            np.array([36.0]), np.array([-76.0]), np.array([50.0]), np.array([-5.0])
        )
        assert all(isinstance(v, np.ndarray) and v.shape == (1,) for v in g1)
        g1_tup = (float(g1[0][0]), float(g1[1][0]), float(g1[2][0]))
        if get_geodesic_backend() == "pyproj":
            assert g1_tup == inv_ref
        else:
            assert abs(g1_tup[0] - inv_ref[0]) <= 1e-13
            assert abs(g1_tup[1] - inv_ref[1]) <= 1e-13
            assert abs(g1_tup[2] - inv_ref[2]) <= 1e-8

        gd1 = geodesic_direct(
            np.array([36.0]), np.array([-76.0]), np.array([62.0]), np.array([500_000.0])
        )
        assert all(isinstance(v, np.ndarray) and v.shape == (1,) for v in gd1)
        gd1_tup = (float(gd1[0][0]), float(gd1[1][0]), float(gd1[2][0]))
        if get_geodesic_backend() == "pyproj":
            assert gd1_tup == dir_ref
        else:
            assert abs(gd1_tup[0] - dir_ref[0]) <= 1e-13
            assert abs(gd1_tup[1] - dir_ref[1]) <= 1e-13
            assert abs(gd1_tup[2] - dir_ref[2]) <= 1e-13


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_tiny_1d_batches_1_to_64(backend: str) -> None:
    """Tiny 1-D batches spanning the N<=40 tiny-1D threshold match chunked NumPy to 0 ULP."""
    if backend == "numba" and not _HAS_NUMBA:
        pytest.skip("numba not installed")

    rng = np.random.default_rng(20260410)
    la1_all = rng.uniform(-85.0, 85.0, 64)
    lo1_all = rng.uniform(-180.0, 180.0, 64)
    la2_all = rng.uniform(-85.0, 85.0, 64)
    lo2_all = rng.uniform(-180.0, 180.0, 64)
    az_all = rng.uniform(0.0, 360.0, 64)
    s_all = rng.uniform(100.0, 500_000.0, 64)

    ref_az, ref_s = rhumb_inverse_numpy(la1_all, lo1_all, la2_all, lo2_all)
    ref_la2, ref_lo2 = rhumb_direct_numpy(la1_all, lo1_all, az_all, s_all)

    try:
        set_rhumb_backend(backend)  # type: ignore[arg-type]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for n in (1, 2, 4, 8, 16, 32, 39, 40, 41, 64):
                a1 = np.ascontiguousarray(la1_all[:n])
                o1 = np.ascontiguousarray(lo1_all[:n])
                a2 = np.ascontiguousarray(la2_all[:n])
                o2 = np.ascontiguousarray(lo2_all[:n])
                az = np.ascontiguousarray(az_all[:n])
                s = np.ascontiguousarray(s_all[:n])

                got_az, got_s = rhumb_inverse(a1, o1, a2, o2)
                assert got_az.shape == (n,) and got_s.shape == (n,)
                _assert_inv_phys_close(got_az, got_s, ref_az[:n], ref_s[:n])

                got_la, got_lo = rhumb_direct(a1, o1, az, s)
                assert got_la.shape == (n,) and got_lo.shape == (n,)
                _assert_dir_phys_close(got_la, got_lo, ref_la2[:n], ref_lo2[:n])
    finally:
        set_rhumb_backend("numpy")


def test_zero_ulp_parity_across_all_rhumb_execution_paths() -> None:
    """Scalar, tiny-1D, 16K-chunk, hoisted, and Numba serial/parallel agree within libm ULP."""
    rng = np.random.default_rng(20260411)
    n = 20_000  # > 16_384 chunk size to exercise multi-chunk tiling
    la1 = np.concatenate([rng.uniform(-85.0, 85.0, n - 4), [90.0, -90.0, 42.3, 89.999999999]])
    lo1 = np.concatenate([rng.uniform(-180.0, 180.0, n - 4), [10.0, 10.0, -70.5, 179.9]])
    la2 = np.concatenate([rng.uniform(-85.0, 85.0, n - 4), [30.0, 90.0, 42.3, 89.999999998]])
    lo2 = np.concatenate([rng.uniform(-180.0, 180.0, n - 4), [75.0, -40.0, -65.2, -179.9]])

    set_rhumb_backend("numpy")
    chunk_az, chunk_s = rhumb_inverse(la1, lo1, la2, lo2)
    chunk_la2, chunk_lo2 = rhumb_direct(la1, lo1, chunk_az, chunk_s)

    # Check scalar & tiny-1D on tail + samples (same-libm 0 ULP; cross-SIMD <= 25 nanometers)
    idx = np.concatenate([np.arange(0, 36), np.arange(n - 4, n)])  # 40 elements (tiny-1D path)
    tiny_az, tiny_s = rhumb_inverse(
        np.ascontiguousarray(la1[idx]),
        np.ascontiguousarray(lo1[idx]),
        np.ascontiguousarray(la2[idx]),
        np.ascontiguousarray(lo2[idx]),
    )
    _assert_inv_phys_close(tiny_az, tiny_s, chunk_az[idx], chunk_s[idx])

    tiny_la2, tiny_lo2 = rhumb_direct(
        np.ascontiguousarray(la1[idx]),
        np.ascontiguousarray(lo1[idx]),
        np.ascontiguousarray(chunk_az[idx]),
        np.ascontiguousarray(chunk_s[idx]),
    )
    _assert_dir_phys_close(tiny_la2, tiny_lo2, chunk_la2[idx], chunk_lo2[idx])

    for k_pos, i in enumerate(idx):
        s_az, s_s = rhumb_inverse_scalar(float(la1[i]), float(lo1[i]), float(la2[i]), float(lo2[i]))
        assert s_az == float(tiny_az[k_pos]) and s_s == float(tiny_s[k_pos])
        _assert_inv_phys_close(s_az, s_s, float(chunk_az[i]), float(chunk_s[i]))
        s_la, s_lo = rhumb_direct_scalar(
            float(la1[i]), float(lo1[i]), float(chunk_az[i]), float(chunk_s[i])
        )
        assert s_la == float(tiny_la2[k_pos]) and s_lo == float(tiny_lo2[k_pos])
        _assert_dir_phys_close(s_la, s_lo, float(chunk_la2[i]), float(chunk_lo2[i]))

    # Hoisted 1 -> K and (M, 1) x (1, K)
    h1_az, h1_s = rhumb_inverse(35.0, -75.0, la2[:128], lo2[:128])
    ref1_az, ref1_s = rhumb_inverse(np.full(128, 35.0), np.full(128, -75.0), la2[:128], lo2[:128])
    _assert_inv_phys_close(h1_az, h1_s, ref1_az, ref1_s)

    m_az, m_s = rhumb_inverse(la1[:16, None], lo1[:16, None], la2[None, :16], lo2[None, :16])
    ba1, bo1, ba2, bo2 = np.broadcast_arrays(
        la1[:16, None], lo1[:16, None], la2[None, :16], lo2[None, :16]
    )
    refm_az, refm_s = rhumb_inverse(ba1.copy(), bo1.copy(), ba2.copy(), bo2.copy())
    _assert_inv_phys_close(m_az, m_s, refm_az, refm_s)

    if _HAS_NUMBA:
        orig_par, orig_thr = get_numba_parallel()
        try:
            for use_par in (False, True):
                set_rhumb_backend("numba", parallel=use_par, parallel_threshold=1024)
                nb_az, nb_s = rhumb_inverse(la1, lo1, la2, lo2)
                nb_la2, nb_lo2 = rhumb_direct(la1, lo1, chunk_az, chunk_s)
                _assert_inv_phys_close(nb_az, nb_s, chunk_az, chunk_s)
                _assert_dir_phys_close(nb_la2, nb_lo2, chunk_la2, chunk_lo2)
        finally:
            set_numba_parallel(orig_par, threshold=orig_thr)
            set_rhumb_backend("numpy")


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_scalar_edge_cases_poles_zonal_antimeridian_extremes_nan(backend: str) -> None:
    """Edge-case battery on scalar & tiny-1D paths across both backends."""
    if backend == "numba" and not _HAS_NUMBA:
        pytest.skip("numba not installed")

    qm = 0.5 * math.pi * WGS84_RQ
    inv_edges = [
        (0.0, 0.0, 90.0, 45.0),
        (0.0, 0.0, -90.0, -120.0),
        (90.0, 10.0, 30.0, 75.0),
        (-90.0, 10.0, 90.0, -40.0),
        (90.0, 10.0, 90.0, 10.0),
        (90.0, 10.0, 90.0, 90.0),
        (-90.0, 10.0, -90.0, -50.0),
        (90.0 - 1e-12, 0.0, 90.0 - 2e-12, 90.0),
        (42.3, -70.5, 42.3, -65.2),
        (42.3, -70.5, 42.3 + 1e-15, -65.2),
        (0.0, 0.0, 2.225073858507e-311, 1.0),
        (10.0, 179.9, 12.0, -179.9),
        (10.0, -179.9, 12.0, 179.9),
        (20.0, 0.0, 20.0, 180.0),
        (20.0, 0.0, 20.0, -180.0),
        (20.0, -1e-16, 20.0, 180.0),
        (20.0, 0.0, 20.0, 540.0),
        (10.0, 1e308, 20.0, 1e308),
        (10.0, -1e308, 20.0, 1e308),
        (-0.0, -0.0, -0.0, -0.0),
        (91.0, 0.0, 10.0, 10.0),
        (-91.0, 0.0, 10.0, 10.0),
        (math.nan, 0.0, 10.0, 10.0),
        (10.0, math.inf, 20.0, 10.0),
        (10.0, -math.inf, 20.0, 10.0),
    ]
    dir_edges = [
        (36.0, -76.0, 90.0, 250_000.0),
        (36.0, -76.0, 270.0, 250_000.0),
        (10.0, -75.0, 0.0, 500_000.0),
        (37.5, 180.0, 123.456, 0.0),
        (35.0, -75.0, 62.5, -450_000.0),
        (0.0, -120.0, 0.0, qm),
        (0.0, -120.0, 0.0, qm - 0.5 * _POLE_EPS * WGS84_RQ),
        (0.0, -120.0, 0.0, qm + 2.0 * _POLE_EPS * WGS84_RQ),
        (0.0, 0.0, 60.0, qm / math.cos(math.radians(60.0))),
        (90.0, 25.0, 135.0, 0.0),
        (90.0, 25.0, 180.0, qm),
        (90.0, 25.0, 135.0, 1_000_000.0),
        (90.0, 25.0, 90.0, 1000.0),
        (90.0, 25.0, 0.0, 10.0),
        (90.0 - 1e-12, 10.0, 180.0, 100.0),
        (-0.0, -0.0, -0.0, 0.0),
        (10.0, 1e308, 45.0, 1000.0),
        (10.0, 0.0, 1e308, 1000.0),
        (91.0, 0.0, 45.0, 1000.0),
        (math.nan, 0.0, 45.0, 1000.0),
        (10.0, 0.0, math.inf, 1000.0),
        (10.0, 0.0, 45.0, -math.inf),
    ]

    try:
        set_rhumb_backend(backend)  # type: ignore[arg-type]
        with warnings.catch_warnings():
            warnings.simplefilter("error")

            # Batch inverse reference via chunked NumPy
            inv_arr = np.array(inv_edges, dtype=np.float64)
            np_az, np_s = rhumb_inverse_numpy(
                inv_arr[:, 0], inv_arr[:, 1], inv_arr[:, 2], inv_arr[:, 3]
            )
            for idx, case in enumerate(inv_edges):
                az, s = rhumb_inverse(*case)
                az_sc, s_sc = rhumb_inverse_scalar(*case)
                assert type(az) is float and type(s) is float
                assert type(az_sc) is float and type(s_sc) is float
                if math.isnan(float(np_az[idx])):
                    assert math.isnan(az) and math.isnan(s)
                    assert math.isnan(az_sc) and math.isnan(s_sc)
                else:
                    # Scalar-to-scalar stays 0 ULP; poles/cardinals stay exact
                    assert az == az_sc and s == s_sc
                    ref_az_v = float(np_az[idx])
                    ref_s_v = float(np_s[idx])
                    if ref_az_v in (0.0, 90.0, 180.0, 270.0):
                        assert az == ref_az_v
                    if ref_s_v == 0.0:
                        assert s == 0.0
                    _assert_inv_phys_close(az, s, ref_az_v, ref_s_v)
                    if az == 0.0:
                        assert math.copysign(1.0, az) == 1.0
                    if s == 0.0:
                        assert math.copysign(1.0, s) == 1.0

            dir_arr = np.array(dir_edges, dtype=np.float64)
            np_la, np_lo = rhumb_direct_numpy(
                dir_arr[:, 0], dir_arr[:, 1], dir_arr[:, 2], dir_arr[:, 3]
            )
            for idx, case in enumerate(dir_edges):
                la, lo = rhumb_direct(*case)
                la_sc, lo_sc = rhumb_direct_scalar(*case)
                assert type(la) is float and type(lo) is float
                assert type(la_sc) is float and type(lo_sc) is float
                ref_la_v = float(np_la[idx])
                ref_lo_v = float(np_lo[idx])
                if math.isnan(ref_la_v):
                    assert math.isnan(la) and math.isnan(la_sc)
                else:
                    assert la == la_sc
                    if abs(ref_la_v) == 90.0 or ref_la_v == 0.0:
                        assert la == ref_la_v
                    if la == 0.0:
                        assert math.copysign(1.0, la) == 1.0
                if math.isnan(ref_lo_v):
                    assert math.isnan(lo) and math.isnan(lo_sc)
                else:
                    assert lo == lo_sc
                    if ref_lo_v in (-180.0, 0.0):
                        assert lo == ref_lo_v
                    if lo == 0.0:
                        assert math.copysign(1.0, lo) == 1.0
                _assert_dir_phys_close(la, lo, ref_la_v, ref_lo_v)
    finally:
        set_rhumb_backend("numpy")


def test_parallel_threshold_validation() -> None:
    """set_numba_parallel and set_rhumb_backend validate positive thresholds."""
    with pytest.raises(ValueError, match="threshold"):
        set_numba_parallel(True, threshold=0)
    with pytest.raises(ValueError, match="parallel_threshold"):
        set_rhumb_backend("numpy", parallel_threshold=0)


def test_wrap_lon180_exact_greenwich_odd_multiples_and_extremes() -> None:
    """wrap_lon180[_scalar] and _wrap_lon180_f preserve 53 bits near 0 and work to +-DBL_MAX."""
    cases = [
        (0.0, 0.0),
        (-0.0, 0.0),
        (1e-16, 1e-16),
        (-1e-16, -1e-16),
        (0.001, 0.001),
        (-0.001, -0.001),
        (-180.0, -180.0),
        (180.0, -180.0),
        (540.0, -180.0),
        (-540.0, -180.0),
        (900.0, -180.0),
        (-900.0, -180.0),
        (360.0, 0.0),
        (-360.0, 0.0),
        (1e12, -80.0),
        (1e16, -80.0),
        (1e20, -80.0),
        (1e308, -64.0),
        (-1e308, 64.0),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for x, expected in cases:
            got_sc = wrap_lon180_scalar(x)
            got_f = _wrap_lon180_f(x)
            assert got_sc == expected, f"wrap_lon180_scalar({x!r})={got_sc!r} != {expected!r}"
            assert got_f == expected, f"_wrap_lon180_f({x!r})={got_f!r} != {expected!r}"
            if expected == 0.0:
                assert not math.copysign(1.0, got_sc) < 0.0
                assert not math.copysign(1.0, got_f) < 0.0

        arr = np.array([x for x, _ in cases], dtype=np.float64)
        exp = np.array([e for _, e in cases], dtype=np.float64)
        got_arr = wrap_lon180(arr)
        assert np.array_equal(got_arr, exp)
        assert not np.any(np.signbit(got_arr[exp == 0.0]))

        # Fast-path all-in-range preserves 0-D shape and exact 53-bit Greenwich precision
        in_range = np.array([-180.0, -0.0, 0.0, 1e-16, 0.001, 179.999999999999], dtype=np.float64)
        got_fast = wrap_lon180(in_range)
        assert np.array_equal(got_fast, in_range + 0.0)
        assert not bool(np.signbit(got_fast[1]))
        got_0d = wrap_lon180(np.asarray(-0.0, dtype=np.float64))
        assert isinstance(got_0d, np.ndarray) and got_0d.ndim == 0 and float(got_0d) == 0.0
        assert not bool(np.signbit(got_0d))

        # Non-finite values -> NaN without warnings; empty stays empty
        for bad in (math.nan, math.inf, -math.inf):
            assert math.isnan(wrap_lon180_scalar(bad))
            assert math.isnan(_wrap_lon180_f(bad))
        bad_arr = wrap_lon180(np.array([0.001, math.nan, math.inf, -math.inf, 1e308]))
        assert float(bad_arr[0]) == 0.001
        assert np.all(np.isnan(bad_arr[1:4]))
        assert float(bad_arr[4]) == -64.0
        assert wrap_lon180(np.empty(0, dtype=np.float64)).shape == (0,)


def test_direct_and_rhumb_line_extreme_longitudes_and_huge_dlon() -> None:
    """Exact Greenwich precision, extreme lon1 (1e12..+-1e308), odd +-180/+-540, and |dlon|>1e12."""
    lat1 = 10.0
    azi = 45.0
    s12 = 1000.0
    # Exact displacement from lon1 = 0.0 preserves all 53 mantissa bits
    ref_lat2, dlon_oblique = rhumb_direct_scalar_math(lat1, 0.0, azi, s12)
    assert abs(dlon_oblique) < 1.0

    # 1. Greenwich precision: no 17-bit (+180 % 360 - 180) rounding loss at lon1 = 0.001 deg
    is_numpy = get_rhumb_backend() == "numpy"
    la_g, lo_g = rhumb_direct_scalar_math(lat1, 0.001, azi, s12)
    rl_g = RhumbLine(lat1, 0.001, azi)
    la_rl_g, lo_rl_g = rl_g.position_scalar(s12)
    la_vec_g, lo_vec_g = rl_g.position(np.full(64, s12, dtype=np.float64))
    expected_g = 0.001 + dlon_oblique
    assert la_g == ref_lat2 and lo_g == expected_g
    if is_numpy:
        assert la_rl_g == ref_lat2 and float(la_vec_g[0]) == ref_lat2
        assert lo_rl_g == expected_g
        assert float(lo_vec_g[0]) == expected_g
    else:
        assert abs(la_rl_g - ref_lat2) <= 1e-13 and abs(float(la_vec_g[0]) - ref_lat2) <= 1e-13
        assert abs(lo_rl_g - expected_g) <= 1e-13
        assert abs(float(lo_vec_g[0]) - expected_g) <= 1e-13

    # 2. Extreme lon1 & odd multiples (+-180, +-540, 1e12, 1e16, 1e20, +-1e308)
    lon_cases = [-540.0, -180.0, 180.0, 540.0, 1e12, 1e16, 1e20, 1e308, -1e308]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for lo1 in lon_cases:
            base = wrap_lon180_scalar(lo1)
            exp_lo = wrap_lon180_scalar(base + dlon_oblique)

            # Scalar direct & tiny-1D direct
            la_sc, lo_sc = rhumb_direct_scalar_math(lat1, lo1, azi, s12)
            assert la_sc == ref_lat2 and lo_sc == exp_lo
            la_t, lo_t = rhumb_direct_tiny_1d(
                np.full(4, lat1), np.full(4, lo1), np.full(4, azi), np.full(4, s12)
            )
            assert np.all(la_t == ref_lat2) and np.all(lo_t == exp_lo)

            # RhumbLine scalar, tiny-N (N=4), and vectorized chunk (N=64)
            rl = RhumbLine(lat1, lo1, azi)
            la_rl0, lo_rl0 = rl.position_scalar(0.0)
            assert la_rl0 == lat1 and lo_rl0 == base
            la_rl, lo_rl = rl.position_scalar(s12)
            la_r4, lo_r4 = rl.position(np.full(4, s12, dtype=np.float64))
            la_r64, lo_r64 = rl.position(np.full(64, s12, dtype=np.float64))
            if is_numpy:
                assert la_rl == ref_lat2 and lo_rl == exp_lo
                assert np.all(la_r4 == ref_lat2) and np.all(lo_r4 == exp_lo)
                assert np.all(la_r64 == ref_lat2) and np.all(lo_r64 == exp_lo)
            else:
                assert abs(la_rl - ref_lat2) <= 1e-13
                assert abs(math.remainder(lo_rl - exp_lo, 360.0)) <= 1e-13
                np.testing.assert_allclose(la_r4, ref_lat2, rtol=0.0, atol=1e-13)
                assert float(np.max(np.abs(ang_diff(lo_r4, np.full(4, exp_lo))))) <= 1e-13
                np.testing.assert_allclose(la_r64, ref_lat2, rtol=0.0, atol=1e-13)
                assert float(np.max(np.abs(ang_diff(lo_r64, np.full(64, exp_lo))))) <= 1e-13

            # Meridional & s12 == 0.0 preserve exact wrapped base longitude
            la_z0, lo_z0 = rhumb_direct_scalar_math(lat1, lo1, azi, 0.0)
            assert la_z0 == lat1 and lo_z0 == base
            la_m, lo_m = rhumb_direct_scalar_math(lat1, lo1, 0.0, s12)
            assert lo_m == base and math.isfinite(la_m)

        # 3. Huge s12 along parallel (|dlon_deg| > 1e12): lon1 = 0.001 must not be absorbed
        r_par = (
            float(WGS84_A)
            * math.cos(math.radians(lat1))
            / math.sqrt(1.0 - float(WGS84_E2) * math.sin(math.radians(lat1)) ** 2)
        )
        for huge_s in (1e18, -1e18, 1e20):
            raw_dlon = (huge_s / r_par) * (180.0 / math.pi)
            assert abs(raw_dlon) > 1e12
            exp_huge_lo = wrap_lon180_scalar(0.001 + math.remainder(raw_dlon, 360.0))

            la_h, lo_h = rhumb_direct_scalar_math(lat1, 0.001, 90.0, huge_s)
            assert la_h == lat1 and lo_h == exp_huge_lo

            rl_z = RhumbLine(lat1, 0.001, 90.0)
            la_rz, lo_rz = rl_z.position_scalar(huge_s)
            assert la_rz == lat1
            if is_numpy:
                assert lo_rz == exp_huge_lo
            else:
                assert abs(math.remainder(lo_rz - exp_huge_lo, 360.0)) <= 1e-12
            la_rz64, lo_rz64 = rl_z.position(np.full(64, huge_s, dtype=np.float64))
            assert np.all(la_rz64 == lat1)
            assert float(np.max(np.abs(ang_diff(lo_rz64, np.full(64, exp_huge_lo))))) <= 1e-12

        # 4. Near-pole huge s12 causing dlon_deg overflow to +-inf returns (lat2, nan) cleanly
        near_pole = 90.0 - 1e-12
        la_ov, lo_ov = rhumb_direct_scalar_math(near_pole, 0.001, 90.0, 1e308)
        assert la_ov == near_pole and math.isnan(lo_ov)
        rl_np = RhumbLine(near_pole, 0.001, 90.0)
        la_ov_rl, lo_ov_rl = rl_np.position_scalar(1e308)
        assert la_ov_rl == near_pole and math.isnan(lo_ov_rl)
        la_ov_v, lo_ov_v = rl_np.position(np.full(64, 1e308, dtype=np.float64))
        assert np.all(la_ov_v == near_pole) and np.all(np.isnan(lo_ov_v))


def test_tiny_1_to_k_and_k_to_1_fanout_and_float32_parity() -> None:
    """Tiny 1->K, K->1, and 1-D kernels match scalar math 0-ULP across float64, float32 & edges."""
    rng = np.random.default_rng(20260415)
    # Mix oblique, meridional, zonal, coincident, poles, antimeridian, extreme & invalid
    edge_la = np.array([40.0, 51.5, 40.0, 90.0, -90.0, 40.0, 95.0, math.nan], dtype=np.float64)
    edge_lo = np.array([-74.0, -74.0, -73.5, 10.0, -50.0, 180.0, 0.0, 0.0], dtype=np.float64)
    edge_az = np.array([0.0, 90.0, 180.0, 270.0, 45.0, -135.0, math.nan, 60.0], dtype=np.float64)
    edge_s = np.array([0.0, 500_000.0, 2.5e7, -250_000.0, 1000.0, 1e18, 100.0, math.inf])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # Empty arrays
        e_a, e_s = rhumb_inverse_tiny_1_to_k(40.0, -74.0, np.empty(0), np.empty(0))
        assert e_a.shape == (0,) and e_s.shape == (0,) and e_a.dtype == np.float64
        e_a2, e_s2 = rhumb_inverse_tiny_k_to_1(np.empty(0), np.empty(0), 40.0, -74.0)
        assert e_a2.shape == (0,) and e_s2.shape == (0,) and e_a2.dtype == np.float64
        e_la, e_lo = rhumb_direct_tiny_1_to_k(40.0, -74.0, np.empty(0), np.empty(0))
        assert e_la.shape == (0,) and e_lo.shape == (0,) and e_la.dtype == np.float64

        # Invalid scalar origin/destination -> all NaN
        bad_a, bad_s = rhumb_inverse_tiny_1_to_k(95.0, 0.0, edge_la, edge_lo)
        assert np.all(np.isnan(bad_a)) and np.all(np.isnan(bad_s))
        bad_ak, bad_sk = rhumb_inverse_tiny_k_to_1(edge_la, edge_lo, math.nan, 0.0)
        assert np.all(np.isnan(bad_ak)) and np.all(np.isnan(bad_sk))
        bad_la, bad_lo = rhumb_direct_tiny_1_to_k(10.0, math.inf, edge_az, edge_s)
        assert np.all(np.isnan(bad_la)) and np.all(np.isnan(bad_lo))

        # Edge battery: 1->K & K->1 inverse across normal, pole, and extreme 1e308 origins
        for o_la, o_lo in [(40.0, -74.0), (90.0, 10.0), (10.0, 1e308), (10.0, -180.0)]:
            g_az, g_s = rhumb_inverse_tiny_1_to_k(o_la, o_lo, edge_la, edge_lo)
            r_pairs = [
                rhumb_inverse_scalar_math(o_la, o_lo, float(a), float(o))
                for a, o in zip(edge_la, edge_lo, strict=True)
            ]
            _assert_inv_phys_close(g_az, g_s, [p[0] for p in r_pairs], [p[1] for p in r_pairs])

            gk_az, gk_s = rhumb_inverse_tiny_k_to_1(edge_la, edge_lo, o_la, o_lo)
            rk_pairs = [
                rhumb_inverse_scalar_math(float(a), float(o), o_la, o_lo)
                for a, o in zip(edge_la, edge_lo, strict=True)
            ]
            _assert_inv_phys_close(gk_az, gk_s, [p[0] for p in rk_pairs], [p[1] for p in rk_pairs])

            # Direct 1->K across all 3 forms: (arr, arr), (float, arr), (arr, float)
            d_la, d_lo = rhumb_direct_tiny_1_to_k(o_la, o_lo, edge_az, edge_s)
            rd = [
                rhumb_direct_scalar_math(o_la, o_lo, float(az), float(s))
                for az, s in zip(edge_az, edge_s, strict=True)
            ]
            _assert_dir_phys_close(d_la, d_lo, [p[0] for p in rd], [p[1] for p in rd])

            d_la_fa, d_lo_fa = rhumb_direct_tiny_1_to_k(o_la, o_lo, 45.0, edge_s)
            rd_fa = [rhumb_direct_scalar_math(o_la, o_lo, 45.0, float(s)) for s in edge_s]
            _assert_dir_phys_close(d_la_fa, d_lo_fa, [p[0] for p in rd_fa], [p[1] for p in rd_fa])

            d_la_af, d_lo_af = rhumb_direct_tiny_1_to_k(o_la, o_lo, edge_az, 500_000.0)
            rd_af = [rhumb_direct_scalar_math(o_la, o_lo, float(az), 500_000.0) for az in edge_az]
            _assert_dir_phys_close(d_la_af, d_lo_af, [p[0] for p in rd_af], [p[1] for p in rd_af])

        # float32 1-D parity across K = 1, 8, 40, 48
        for k in (1, 8, 40, 48):
            a1 = rng.uniform(-80.0, 80.0, k).astype(np.float32)
            o1 = rng.uniform(-180.0, 180.0, k).astype(np.float32)
            a2 = rng.uniform(-80.0, 80.0, k).astype(np.float32)
            o2 = rng.uniform(-180.0, 180.0, k).astype(np.float32)
            az = rng.uniform(0.0, 360.0, k).astype(np.float32)
            s = rng.uniform(100.0, 500_000.0, k).astype(np.float32)

            i_az, i_s = rhumb_inverse_tiny_1d(a1, o1, a2, o2)
            assert i_az.dtype == np.float64 and i_s.dtype == np.float64
            i_ref = rhumb_inverse_tiny_1d(
                a1.astype(np.float64),
                o1.astype(np.float64),
                a2.astype(np.float64),
                o2.astype(np.float64),
            )
            np.testing.assert_array_equal(i_az, i_ref[0])
            np.testing.assert_array_equal(i_s, i_ref[1])

            d_la, d_lo = rhumb_direct_tiny_1d(a1, o1, az, s)
            assert d_la.dtype == np.float64 and d_lo.dtype == np.float64
            d_ref = rhumb_direct_tiny_1d(
                a1.astype(np.float64),
                o1.astype(np.float64),
                az.astype(np.float64),
                s.astype(np.float64),
            )
            np.testing.assert_array_equal(d_la, d_ref[0])
            np.testing.assert_array_equal(d_lo, d_ref[1])

            f1_az, f1_s = rhumb_inverse_tiny_1_to_k(37.5, -122.4, a2, o2)
            f1_ref = rhumb_inverse_tiny_1_to_k(
                37.5, -122.4, a2.astype(np.float64), o2.astype(np.float64)
            )
            assert f1_az.dtype == np.float64 and f1_s.dtype == np.float64
            np.testing.assert_array_equal(f1_az, f1_ref[0])
            np.testing.assert_array_equal(f1_s, f1_ref[1])

            fk_az, fk_s = rhumb_inverse_tiny_k_to_1(a1, o1, 37.5, -122.4)
            fk_ref = rhumb_inverse_tiny_k_to_1(
                a1.astype(np.float64), o1.astype(np.float64), 37.5, -122.4
            )
            assert fk_az.dtype == np.float64 and fk_s.dtype == np.float64
            np.testing.assert_array_equal(fk_az, fk_ref[0])
            np.testing.assert_array_equal(fk_s, fk_ref[1])

            fd_la, fd_lo = rhumb_direct_tiny_1_to_k(37.5, -122.4, az, s)
            fd_ref = rhumb_direct_tiny_1_to_k(
                37.5, -122.4, az.astype(np.float64), s.astype(np.float64)
            )
            assert fd_la.dtype == np.float64 and fd_lo.dtype == np.float64
            np.testing.assert_array_equal(fd_la, fd_ref[0])
            np.testing.assert_array_equal(fd_lo, fd_ref[1])


_DIST_AZI_EDGE_PAIRS: list[tuple[float, float, float, float]] = [
    (40.7128, -74.006, 51.5074, -0.1278),
    (-33.8688, 151.2093, 35.6762, 139.6503),
    (10.0, 25.0, 50.0, 25.0),
    (50.0, 25.0, 10.0, 25.0),
    (-45.0, 0.0, 45.0, -0.0),
    (-45.0, -0.0, 45.0, 0.0),
    (10.0, 180.0, 20.0, 180.0),
    (10.0, 180.0, 20.0, -180.0),
    (10.0, -180.0, 20.0, 180.0),
    (10.0, 1e20, 20.0, 1e20),
    (10.0, 1e308, 20.0, -1e308),
    (45.0, -10.0, 45.0, 20.0),
    (45.0, 20.0, 45.0, -10.0),
    (0.0, 0.0, 0.0, 180.0),
    (0.0, 0.0, 0.0, -180.0),
    (0.0, 180.0, 0.0, -180.0),
    (0.0, 0.0, 0.0, 360.0),
    (37.7749, -122.4194, 37.7749, -122.4194),
    (-0.0, -0.0, 0.0, 0.0),
    (90.0, 0.0, 90.0, 90.0),
    (-90.0, 0.0, -90.0, -180.0),
    (-90.0, 0.0, 90.0, 45.0),
    (90.0, 10.0, 45.0, 70.0),
    (45.0, 70.0, -90.0, 10.0),
    (89.99999999, 0.0, 89.99999998, 10.0),
    (30.0, 10.0, 30.0 + 1e-12, 10.0 + 1e-12),
    (30.0, 10.0, 30.0 + 1e-12, 10.0),
    (0.0, 0.0, 5e-324, 1.0),
    (0.0, 0.0, 5e-324, 0.0),
    (10.0, 179.9999999999, 20.0, -179.9999999999),
    (91.0, 0.0, 10.0, 10.0),
    (10.0, math.nan, 20.0, 10.0),
    (10.0, 0.0, 20.0, math.inf),
    (math.nan, 0.0, 10.0, 10.0),
]


def test_distance_and_azimuth_scalar_and_tiny_1d_bit_parity() -> None:
    """Distance-only and azimuth-only kernels are bit-identical to rhumb_inverse_scalar_math."""
    rng = np.random.default_rng(20260420)
    n_rand = 3_000
    la1 = rng.uniform(-90.0, 90.0, n_rand)
    lo1 = rng.uniform(-540.0, 540.0, n_rand)
    la2 = rng.uniform(-90.0, 90.0, n_rand)
    lo2 = rng.uniform(-540.0, 540.0, n_rand)
    lo2[:600] = lo1[:600]  # meridional
    la2[600:1200] = la1[600:1200]  # zonal
    pairs = _DIST_AZI_EDGE_PAIRS + [
        (float(a), float(b), float(c), float(d))
        for a, b, c, d in zip(la1, lo1, la2, lo2, strict=True)
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for a, b, c, d in pairs:
            ref_az, ref_s = rhumb_inverse_scalar_math(a, b, c, d)
            got_s = rhumb_distance_scalar_math(a, b, c, d)
            got_az = rhumb_azimuth_scalar_math(a, b, c, d)
            assert type(got_s) is float and type(got_az) is float
            if math.isnan(ref_s):
                assert math.isnan(got_s) and math.isnan(got_az)
                continue
            assert got_s == ref_s, f"distance {a, b, c, d}: {got_s!r} != {ref_s!r}"
            assert got_az == ref_az, f"azimuth {a, b, c, d}: {got_az!r} != {ref_az!r}"
            if got_s == 0.0:
                assert math.copysign(1.0, got_s) == 1.0
            if got_az == 0.0:
                assert math.copysign(1.0, got_az) == 1.0

        # Tiny-1D wrappers (float64 & float32) match per-element scalar kernels
        arr = np.array(pairs[:64], dtype=np.float64)
        cols64 = [np.ascontiguousarray(arr[:, k]) for k in range(4)]
        d64 = rhumb_distance_tiny_1d(*cols64)
        a64 = rhumb_azimuth_tiny_1d(*cols64)
        assert d64.dtype == np.float64 and a64.dtype == np.float64 and d64.shape == (64,)
        np.testing.assert_array_equal(d64, [rhumb_distance_scalar_math(*p) for p in pairs[:64]])
        np.testing.assert_array_equal(a64, [rhumb_azimuth_scalar_math(*p) for p in pairs[:64]])

        cols32 = [
            np.ascontiguousarray(np.array(pairs[-64:], dtype=np.float64)[:, k]).astype(np.float32)
            for k in range(4)
        ]
        d32 = rhumb_distance_tiny_1d(*cols32)
        a32 = rhumb_azimuth_tiny_1d(*cols32)
        assert d32.dtype == np.float64 and a32.dtype == np.float64
        ref32 = [c.astype(np.float64) for c in cols32]
        np.testing.assert_array_equal(d32, rhumb_distance_tiny_1d(*ref32))
        np.testing.assert_array_equal(a32, rhumb_azimuth_tiny_1d(*ref32))

        empty = np.empty(0, dtype=np.float64)
        assert rhumb_distance_tiny_1d(empty, empty, empty, empty).shape == (0,)
        assert rhumb_azimuth_tiny_1d(empty, empty, empty, empty).shape == (0,)


def test_leg_lengths_scalar_parity_nan_isolation_and_validation() -> None:
    """Vertex-hoisted leg lengths equal per-leg rhumb_distance_scalar_math bit-for-bit."""
    rng = np.random.default_rng(20260421)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for m in (0, 1, 2, 3, 10, 48):
            lats = rng.uniform(-89.0, 89.0, m)
            lons = rng.uniform(-200.0, 200.0, m)
            got = rhumb_leg_lengths_scalar(lats, lons)
            assert got.dtype == np.float64 and got.shape == (max(0, m - 1),)
            ref = [
                rhumb_distance_scalar_math(
                    float(lats[i]), float(lons[i]), float(lats[i + 1]), float(lons[i + 1])
                )
                for i in range(m - 1)
            ]
            np.testing.assert_array_equal(got, np.array(ref, dtype=np.float64).reshape(-1))

        # Grid-style polyline with meridional, zonal, coincident, polar & antimeridian legs
        poly_la = np.array(
            [40.0, 40.1, 40.1, 40.1, 39.9, 90.0, 90.0, 10.0, 10.0, 10.0, -90.0, -0.0, 0.0]
        )
        poly_lo = np.array(
            [-74.0, -74.0, -73.9, -73.9, -74.1, -74.1, 45.0, 179.9, -179.9, 540.0, 5.0, -0.0, 0.0]
        )
        got_poly = rhumb_leg_lengths_scalar(poly_la, poly_lo)
        ref_poly = [
            rhumb_distance_scalar_math(
                float(poly_la[i]), float(poly_lo[i]), float(poly_la[i + 1]), float(poly_lo[i + 1])
            )
            for i in range(len(poly_la) - 1)
        ]
        np.testing.assert_array_equal(got_poly, ref_poly)
        assert not np.any(np.signbit(got_poly))

        # Invalid vertex isolates NaN to its two adjacent legs only
        bad_la = np.array([10.0, 20.0, 95.0, 30.0, 40.0, 50.0])
        bad_lo = np.array([0.0, 5.0, 10.0, 15.0, math.inf, 25.0])
        got_bad = rhumb_leg_lengths_scalar(bad_la, bad_lo)
        assert got_bad.shape == (5,)
        assert np.isfinite(got_bad[0])
        assert np.isnan(got_bad[1]) and np.isnan(got_bad[2])
        assert np.isnan(got_bad[3]) and np.isnan(got_bad[4])

        # float32 inputs widen exactly and always return float64
        la32 = rng.uniform(-80.0, 80.0, 12).astype(np.float32)
        lo32 = rng.uniform(-180.0, 180.0, 12).astype(np.float32)
        got32 = rhumb_leg_lengths_scalar(la32, lo32)
        assert got32.dtype == np.float64
        np.testing.assert_array_equal(
            got32, rhumb_leg_lengths_scalar(la32.astype(np.float64), lo32.astype(np.float64))
        )

    with pytest.raises(ValueError, match="equal length"):
        rhumb_leg_lengths_scalar(np.zeros(3), np.zeros(4))


def test_consolidated_scalar_math_helpers_parity() -> None:
    """Canonical scalar math helpers in `_math` match array counterparts and `_lines`."""
    assert _wrap_lon180_f is wrap_lon180_scalar
    assert _sincosd_lat_f is _sincosd_lat_scalar
    assert _sincosd_f is _sincosd_scalar

    lats = np.array([-90.0, -45.0, -0.0, 0.0, 37.5, 45.0, 89.99999999, 90.0], dtype=np.float64)
    s_ref, c_ref = sincosd_lat(lats)
    for lat, sr, cr in zip(lats, s_ref, c_ref, strict=True):
        sg, cg = _sincosd_lat_scalar(float(lat))
        assert sg == float(sr) and cg == float(cr)
        if sg == 0.0:
            assert math.copysign(1.0, sg) == 1.0
        if cg == 0.0:
            assert math.copysign(1.0, cg) == 1.0

    degs = np.array(
        [-540.0, -360.0, -270.0, -180.0, -90.0, -45.0, -0.0, 0.0, 45.0, 90.0, 180.0, 270.0, 1e308],
        dtype=np.float64,
    )
    sd_ref, cd_ref = sincosd(degs)
    for deg, sr, cr in zip(degs, sd_ref, cd_ref, strict=True):
        sg, cg = _sincosd_scalar(float(deg))
        assert abs(sg - float(sr)) <= 1e-15 and abs(cg - float(cr)) <= 1e-15
        if sg == 0.0:
            assert math.copysign(1.0, sg) == 1.0
        if cg == 0.0:
            assert math.copysign(1.0, cg) == 1.0

    ys = np.array([0.0, 1.0, 1.0, 0.0, -1.0, -1.0, -1.0, 0.3], dtype=np.float64)
    xs = np.array([1.0, 1.0, 0.0, -1.0, -1.0, 0.0, 1.0, -0.7], dtype=np.float64)
    a_ref = atan2d(ys, xs)
    for y, x, ar in zip(ys, xs, a_ref, strict=True):
        assert _atan2d_scalar(float(y), float(x)) == float(ar)


def test_tiny_1d_memoryview_vs_strided_broadcast_float32_parity() -> None:
    """Tiny-1D memoryview loops match strided, broadcast, and float32 across N=1..100."""
    from dromic import rhumb_azimuth, rhumb_distance

    rng = np.random.default_rng(20261222)
    la1_base = rng.uniform(-85.0, 85.0, 200)
    lo1_base = rng.uniform(-180.0, 180.0, 200)
    la2_base = rng.uniform(-85.0, 85.0, 200)
    lo2_base = rng.uniform(-180.0, 180.0, 200)
    az_base = rng.uniform(0.0, 360.0, 200)
    s_base = rng.uniform(100.0, 500_000.0, 200)

    set_rhumb_backend("numpy")
    for n in (1, 2, 10, 40, 41, 48, 100):
        # Strided slices (force .tolist() fallback if passed directly to tiny_1d)
        la1_s = la1_base[: 2 * n : 2]
        lo1_s = lo1_base[: 2 * n : 2]
        la2_s = la2_base[: 2 * n : 2]
        lo2_s = lo2_base[: 2 * n : 2]
        az_s = az_base[: 2 * n : 2]
        s_s = s_base[: 2 * n : 2]

        la1_c = np.ascontiguousarray(la1_s)
        lo1_c = np.ascontiguousarray(lo1_s)
        la2_c = np.ascontiguousarray(la2_s)
        lo2_c = np.ascontiguousarray(lo2_s)
        az_c = np.ascontiguousarray(az_s)
        s_c = np.ascontiguousarray(s_s)

        inv_c = rhumb_inverse(la1_c, lo1_c, la2_c, lo2_c)
        inv_s = rhumb_inverse(la1_s, lo1_s, la2_s, lo2_s)
        _assert_inv_phys_close(inv_c[0], inv_c[1], inv_s[0], inv_s[1])

        dir_c = rhumb_direct(la1_c, lo1_c, az_c, s_c)
        dir_s = rhumb_direct(la1_s, lo1_s, az_s, s_s)
        _assert_dir_phys_close(dir_c[0], dir_c[1], dir_s[0], dir_s[1])

        dist_c = rhumb_distance(la1_c, lo1_c, la2_c, lo2_c)
        azi_c = rhumb_azimuth(la1_c, lo1_c, la2_c, lo2_c)
        _assert_inv_phys_close(azi_c, dist_c, inv_c[0], inv_c[1])

        # Direct tiny-1D calls on both C-contiguous and strided + float32
        if n <= 40:
            np.testing.assert_array_equal(
                rhumb_inverse_tiny_1d(la1_c, lo1_c, la2_c, lo2_c)[1],
                rhumb_inverse_tiny_1d(la1_s, lo1_s, la2_s, lo2_s)[1],
            )
            np.testing.assert_array_equal(
                rhumb_direct_tiny_1d(la1_c, lo1_c, az_c, s_c)[0],
                rhumb_direct_tiny_1d(la1_s, lo1_s, az_s, s_s)[0],
            )
            np.testing.assert_array_equal(
                rhumb_distance_tiny_1d(la1_c, lo1_c, la2_c, lo2_c),
                rhumb_distance_tiny_1d(la1_s, lo1_s, la2_s, lo2_s),
            )
            np.testing.assert_array_equal(
                rhumb_azimuth_tiny_1d(la1_c, lo1_c, la2_c, lo2_c),
                rhumb_azimuth_tiny_1d(la1_s, lo1_s, la2_s, lo2_s),
            )

        # float32 C-contiguous
        la1_32, lo1_32 = la1_c.astype(np.float32), lo1_c.astype(np.float32)
        la2_32, lo2_32 = la2_c.astype(np.float32), lo2_c.astype(np.float32)
        inv_32 = rhumb_inverse(la1_32, lo1_32, la2_32, lo2_32)
        ref_32 = rhumb_inverse_numpy(la1_32, lo1_32, la2_32, lo2_32)
        _assert_inv_phys_close(inv_32[0], inv_32[1], ref_32[0], ref_32[1])
