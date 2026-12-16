"""Tests for the optional Numba rhumb backend (strictly `fastmath=False`)."""

from __future__ import annotations

import ast
import importlib.util
import inspect
import math
import os
import warnings
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests._exact_wgs84_oracle import surface_error_m

from dromic import (
    get_geodesic_backend,
    get_numba_parallel,
    get_rhumb_backend,
    rhumb_direct,
    rhumb_inverse,
    set_geodesic_backend,
    set_numba_parallel,
    set_rhumb_backend,
)
from dromic._math import ang_diff
from dromic._rhumb_numpy import rhumb_direct_numpy, rhumb_inverse_numpy

numba = pytest.importorskip("numba")

FIXTURE_NPZ = Path(__file__).resolve().parent / "fixtures" / "rhumb_oracle.npz"
NUMBA_SRC = Path(__file__).resolve().parents[1] / "src" / "dromic" / "_rhumb_numba.py"


def test_numba_fastmath_strictly_disabled_ast_and_runtime() -> None:
    """Every Numba JIT decorator across all `src/dromic/*.py` sets `fastmath=False, cache=True`."""
    src_dir = NUMBA_SRC.parent
    ast_njit_names: set[str] = set()
    for py_path in sorted(src_dir.glob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                for dec in node.decorator_list:
                    if isinstance(dec, ast.Call):
                        func = dec.func
                        name = (
                            func.attr
                            if isinstance(func, ast.Attribute)
                            else (func.id if isinstance(func, ast.Name) else "")
                        )
                        if name in {"njit", "jit", "vectorize", "guvectorize"}:
                            ast_njit_names.add(node.name)
                            kw = {k.arg: k.value for k in dec.keywords}
                            assert "fastmath" in kw, (
                                f"{py_path.name}:{node.name} missing explicit fastmath=False"
                            )
                            val = kw["fastmath"]
                            assert isinstance(val, ast.Constant), (
                                f"{py_path.name}:{node.name} must set fastmath=False"
                            )
                            assert val.value is False, (
                                f"{py_path.name}:{node.name} must set fastmath=False"
                            )
                            assert "cache" in kw, (
                                f"{py_path.name}:{node.name} missing explicit cache=True"
                            )
                            cval = kw["cache"]
                            assert isinstance(cval, ast.Constant), (
                                f"{py_path.name}:{node.name} must set cache=True"
                            )
                            assert cval.value is True, (
                                f"{py_path.name}:{node.name} must set cache=True"
                            )
                            if "inline" in kw:
                                ival = kw["inline"]
                                is_always = (
                                    isinstance(ival, ast.Constant) and ival.value == "always"
                                )
                                assert not is_always, (
                                    f"{py_path.name}:{node.name} must not set inline='always'"
                                )
    assert len(ast_njit_names) >= 35

    import dromic._rhumb_numba as rnb

    runtime_dispatchers = {
        attr_name: attr_val
        for attr_name, attr_val in vars(rnb).items()
        if hasattr(attr_val, "targetoptions") and isinstance(attr_val.targetoptions, dict)
    }
    assert ast_njit_names.issubset(runtime_dispatchers.keys())
    for fn_name, fn in runtime_dispatchers.items():
        assert fn.targetoptions.get("fastmath") is False, (
            f"Runtime dispatcher {fn_name} does not enforce fastmath=False"
        )

    for fn in (
        rnb.rhumb_inverse_numba,
        rnb.rhumb_direct_numba,
        rnb.rhumb_distance_numba,
        rnb.rhumb_azimuth_numba,
        rnb.rhumb_leg_lengths_numba,
        rnb.rhumb_line_pos_array_numba,
        rnb.rhumb_line_pos_array_packed_numba,
    ):
        assert inspect.signature(fn).parameters["parallel_threshold"].default == 2048


@pytest.fixture(autouse=True)
def _preserve_process_backend() -> Iterator[None]:
    """Restore the process-wide backend/parallel state after each test (for `DROMIC_BACKEND`)."""
    orig_be = get_rhumb_backend()
    orig_geod = get_geodesic_backend()
    orig_par, orig_thr = get_numba_parallel()
    try:
        yield
    finally:
        set_numba_parallel(orig_par, threshold=orig_thr)
        set_rhumb_backend(orig_be, parallel=orig_par, parallel_threshold=orig_thr)
        set_geodesic_backend(orig_geod)


def test_backend_selection_and_parallel_controls() -> None:
    """Backend switcher and Numba parallel controls validate and restore cleanly."""
    orig_backend = get_rhumb_backend()
    env_backend = os.environ.get("DROMIC_BACKEND", "").strip().lower()
    has_rs = importlib.util.find_spec("dromic_rs") is not None
    if env_backend == "auto":
        expected_initial = "rust" if has_rs else "numba"
    elif env_backend:
        expected_initial = env_backend
    else:
        expected_initial = "rust" if has_rs else "numpy"
    assert orig_backend == expected_initial
    default_par, default_thr = get_numba_parallel()
    assert default_par is True
    assert default_thr > 0

    with pytest.raises(ValueError, match="Unsupported rhumb backend"):
        set_rhumb_backend("invalid")  # type: ignore[arg-type]

    try:
        set_rhumb_backend("numba", parallel=False)
        assert get_rhumb_backend() == "numba"
        assert get_numba_parallel()[0] is False

        set_rhumb_backend("numba", parallel=True, parallel_threshold=4_096)
        assert get_numba_parallel() == (True, 4_096)

        set_numba_parallel(False, threshold=16_384)
        assert get_numba_parallel() == (False, 16_384)

        set_numba_parallel(True, threshold=32_768)
        assert get_numba_parallel() == (True, 32_768)
    finally:
        set_numba_parallel(default_par, threshold=default_thr)
        set_rhumb_backend(orig_backend)
        assert get_rhumb_backend() == orig_backend


def test_numba_scalar_native_float_and_extreme_longitudes() -> None:
    """Direct scalar Numba kernels and public scalar calls return native `float` up to ±1e308."""
    import dromic._rhumb_numba as rnb

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # Direct scalar entrypoints return native Python float
        az_s, s_s = rnb.rhumb_inverse_scalar_numba(36.0, -76.0, 50.0, -5.0)
        assert type(az_s) is float
        assert type(s_s) is float
        la_s, lo_s = rnb.rhumb_direct_scalar_numba(36.0, -76.0, az_s, s_s)
        assert type(la_s) is float
        assert type(lo_s) is float
        assert abs(la_s - 50.0) < 1e-12
        assert abs(lo_s - (-5.0)) < 1e-12

        # -0.0 canonicalization
        az_z, s_z = rnb.rhumb_inverse_scalar_numba(-0.0, -0.0, -0.0, -0.0)
        assert type(az_z) is float
        assert type(s_z) is float
        assert math.copysign(1.0, az_z) == 1.0
        assert math.copysign(1.0, s_z) == 1.0
        la_z, lo_z = rnb.rhumb_direct_scalar_numba(-0.0, -0.0, 90.0, 0.0)
        assert math.copysign(1.0, la_z) == 1.0
        assert math.copysign(1.0, lo_z) == 1.0

        # Extreme longitudes (±1e308): finite exact remainder matching NumPy and GeographicLib
        az_ext, s_ext = rnb.rhumb_inverse_scalar_numba(10.0, 1e308, 20.0, -1e308)
        assert math.isfinite(az_ext)
        assert math.isfinite(s_ext)
        np_az_ext, np_s_ext = rhumb_inverse_numpy(
            np.array([10.0]), np.array([1e308]), np.array([20.0]), np.array([-1e308])
        )
        assert abs(az_ext - float(np_az_ext[0])) <= 1e-12
        assert abs(s_ext - float(np_s_ext[0])) <= 1e-8

        la_ext, lo_ext = rnb.rhumb_direct_scalar_numba(10.0, -1e308, 1e308, 1000.0)
        np_la_ext, np_lo_ext = rhumb_direct_numpy(
            np.array([10.0]), np.array([-1e308]), np.array([1e308]), np.array([1000.0])
        )
        assert abs(la_ext - float(np_la_ext[0])) <= 1e-12
        assert abs(lo_ext - float(np_lo_ext[0])) <= 1e-12

    # Public API under Numba backend also returns native Python floats
    try:
        set_rhumb_backend("numba")
        p_az, p_s = rhumb_inverse(36.0, -76.0, 50.0, -5.0)
        p_la, p_lo = rhumb_direct(36.0, -76.0, p_az, p_s)
        assert type(p_az) is float
        assert type(p_s) is float
        assert type(p_la) is float
        assert type(p_lo) is float
    finally:
        set_rhumb_backend("numpy")


def test_numba_matches_numpy_on_fixtures_and_edge_cases() -> None:
    """Numba backend agrees with pure-NumPy backend on fixtures, poles, subnormals, and NaNs."""
    data = np.load(FIXTURE_NPZ)
    lat1 = np.concatenate([data["pyg_lat1"], data["dec_lat1"]])
    lon1 = np.concatenate([data["pyg_lon1"], data["dec_lon1"]])
    lat2 = np.concatenate([data["pyg_lat2"], data["dec_lat2"]])
    lon2 = np.concatenate([data["pyg_lon2"], data["dec_lon2"]])

    orig_par, orig_thr = get_numba_parallel()
    try:
        set_rhumb_backend("numpy")
        np_az, np_s = rhumb_inverse(lat1, lon1, lat2, lon2)
        np_dla2, np_dlo2 = rhumb_direct(lat1, lon1, np_az, np_s)

        for use_par in (False, True):
            set_rhumb_backend("numba", parallel=use_par, parallel_threshold=64)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                nb_az, nb_s = rhumb_inverse(lat1, lon1, lat2, lon2)
                nb_dla2, nb_dlo2 = rhumb_direct(lat1, lon1, np_az, np_s)

            s_diff = np.abs(nb_s - np_s)
            assert float(np.percentile(s_diff, 99.0)) <= 1e-8
            assert float(np.max(s_diff)) <= 2.5e-8
            assert float(np.max(np.abs(ang_diff(nb_az, np_az)))) <= 1e-12

            valid_dir = np.isfinite(np_dla2) & np.isfinite(np_dlo2)
            assert np.array_equal(valid_dir, np.isfinite(nb_dla2) & np.isfinite(nb_dlo2))
            pos_diff = surface_error_m(
                nb_dla2[valid_dir], nb_dlo2[valid_dir], np_dla2[valid_dir], np_dlo2[valid_dir]
            )
            assert float(np.percentile(pos_diff, 99.0)) <= 1e-8
            assert float(np.max(pos_diff)) <= 2.5e-8

        # Edge cases: subnormal, pole overshoot, meridian pole landing, NaN lane
        az_sub, s_sub = rhumb_inverse(0.0, 0.0, 2.225073858507e-311, 1.0)
        la_sub, lo_sub = rhumb_direct(0.0, 0.0, float(az_sub), float(s_sub))
        assert (
            float(
                surface_error_m(
                    np.array([float(la_sub)]),
                    np.array([float(lo_sub)]),
                    np.array([2.225073858507e-311]),
                    np.array([1.0]),
                )[0]
            )
            <= 1e-8
        )

        ov_la, ov_lo = rhumb_direct(80.0, 0.0, 0.0, 2_000_000.0)
        assert math.isnan(float(ov_la))
        assert math.isnan(float(ov_lo))

        inv_la = np.array([10.0, 95.0, np.nan])
        inv_lo = np.array([20.0, 0.0, 0.0])
        az_b, s_b = rhumb_inverse(inv_la, inv_lo, 20.0, 30.0)
        assert np.isfinite(az_b[0])
        assert np.isfinite(s_b[0])
        assert np.all(np.isnan(az_b[1:]))
        assert np.all(np.isnan(s_b[1:]))
    finally:
        set_numba_parallel(orig_par, threshold=orig_thr)
        set_rhumb_backend("numpy")


def _assert_inv_parity(
    got_az: np.ndarray[tuple[int, ...], np.dtype[np.float64]],
    got_s: np.ndarray[tuple[int, ...], np.dtype[np.float64]],
    ref_az: np.ndarray[tuple[int, ...], np.dtype[np.float64]],
    ref_s: np.ndarray[tuple[int, ...], np.dtype[np.float64]],
) -> None:
    assert got_az.shape == ref_az.shape
    assert got_s.shape == ref_s.shape
    assert np.array_equal(np.isnan(got_az), np.isnan(ref_az))
    assert np.array_equal(np.isnan(got_s), np.isnan(ref_s))
    fin_az = np.isfinite(ref_az)
    if np.any(fin_az):
        assert float(np.max(np.abs(ang_diff(got_az[fin_az], ref_az[fin_az])))) <= 1e-12
    fin_s = np.isfinite(ref_s)
    if np.any(fin_s):
        assert float(np.max(np.abs(got_s[fin_s] - ref_s[fin_s]))) <= 2.5e-8


def _assert_dir_parity(
    got_la: np.ndarray[tuple[int, ...], np.dtype[np.float64]],
    got_lo: np.ndarray[tuple[int, ...], np.dtype[np.float64]],
    ref_la: np.ndarray[tuple[int, ...], np.dtype[np.float64]],
    ref_lo: np.ndarray[tuple[int, ...], np.dtype[np.float64]],
) -> None:
    assert got_la.shape == ref_la.shape
    assert got_lo.shape == ref_lo.shape
    assert np.array_equal(np.isnan(got_la), np.isnan(ref_la))
    assert np.array_equal(np.isnan(got_lo), np.isnan(ref_lo))
    fin_la = np.isfinite(ref_la)
    if np.any(fin_la):
        assert float(np.max(np.abs(got_la[fin_la] - ref_la[fin_la]))) <= 1e-12
    fin_lo = np.isfinite(ref_lo)
    if np.any(fin_lo):
        assert float(np.max(np.abs(ang_diff(got_lo[fin_lo], ref_lo[fin_lo])))) <= 1e-11


def test_numba_hoisted_broadcast_and_parallel_parity() -> None:
    """Hoisted `1 -> K` (incl. scalar azi) and `(M,1) x (1,K)` match NumPy in serial & parallel."""
    import dromic._rhumb_numba as rnb

    rng = np.random.default_rng(20260405)
    k = 128
    la2 = np.concatenate([[90.0, -90.0, 37.5, 95.0, np.nan], rng.uniform(-89.0, 89.0, k - 5)])
    lo2 = np.concatenate([[10.0, -170.0, 1e308, 0.0, 0.0], rng.uniform(-180.0, 180.0, k - 5)])
    az_k = np.concatenate([[0.0, 90.0, 180.0, 270.0, np.nan], rng.uniform(0.0, 360.0, k - 5)])
    s_k = np.concatenate([[0.0, 1e5, 2e7, -5e5, 1e4], rng.uniform(1e3, 1e6, k - 5)])

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # 1 -> K fan-out (normal, pole, invalid start)
        for s_lat, s_lon in [(37.5, -122.4), (90.0, 15.0), (95.0, 0.0)]:
            la1_0d = np.asarray(s_lat, dtype=np.float64)
            lo1_0d = np.asarray(s_lon, dtype=np.float64)
            np_az, np_s = rhumb_inverse_numpy(la1_0d, lo1_0d, la2, lo2)
            np_la, np_lo = rhumb_direct_numpy(la1_0d, lo1_0d, az_k, s_k)
            np_la_1az, np_lo_1az = rhumb_direct_numpy(
                la1_0d, lo1_0d, np.asarray(65.0, dtype=np.float64), s_k
            )

            for use_par in (False, True):
                nb_az, nb_s = rnb.rhumb_inverse_numba(
                    la1_0d, lo1_0d, la2, lo2, parallel=use_par, parallel_threshold=16
                )
                _assert_inv_parity(nb_az, nb_s, np_az, np_s)

                nb_la, nb_lo = rnb.rhumb_direct_numba(
                    la1_0d, lo1_0d, az_k, s_k, parallel=use_par, parallel_threshold=16
                )
                _assert_dir_parity(nb_la, nb_lo, np_la, np_lo)

                nb_la_1az, nb_lo_1az = rnb.rhumb_direct_numba(
                    la1_0d,
                    lo1_0d,
                    np.asarray(65.0, dtype=np.float64),
                    s_k,
                    parallel=use_par,
                    parallel_threshold=16,
                )
                _assert_dir_parity(nb_la_1az, nb_lo_1az, np_la_1az, np_lo_1az)

        # (M, 1) x (1, K) pairwise matrices (both M < 64 and M >= 64 parallel branches)
        for m in (8, 72):
            m_la1 = np.concatenate([[90.0, -90.0, 95.0], rng.uniform(-85.0, 85.0, m - 3)])[:, None]
            m_lo1 = np.concatenate([[10.0, 1e308, 0.0], rng.uniform(-180.0, 180.0, m - 3)])[:, None]
            k_la2 = la2[None, :64]
            k_lo2 = lo2[None, :64]
            k_az = az_k[None, :64]
            k_s = s_k[None, :64]

            np_az, np_s = rhumb_inverse_numpy(m_la1, m_lo1, k_la2, k_lo2)
            np_la, np_lo = rhumb_direct_numpy(m_la1, m_lo1, k_az, k_s)
            for use_par in (False, True):
                nb_az, nb_s = rnb.rhumb_inverse_numba(
                    m_la1, m_lo1, k_la2, k_lo2, parallel=use_par, parallel_threshold=16
                )
                assert nb_az.shape == (m, 64)
                assert nb_s.shape == (m, 64)
                _assert_inv_parity(nb_az, nb_s, np_az, np_s)

                nb_la, nb_lo = rnb.rhumb_direct_numba(
                    m_la1, m_lo1, k_az, k_s, parallel=use_par, parallel_threshold=16
                )
                assert nb_la.shape == (m, 64)
                assert nb_lo.shape == (m, 64)
                _assert_dir_parity(nb_la, nb_lo, np_la, np_lo)


def test_numba_meshgrid_copy_false_no_future_warning() -> None:
    """`np.meshgrid(..., copy=False, indexing="ij")` emits zero FutureWarnings under Numba."""
    lats1 = np.linspace(-50.0, 50.0, 10)
    lons1 = np.linspace(-120.0, 120.0, 10)
    lats2 = np.linspace(-40.0, 60.0, 12)
    lons2 = np.linspace(-100.0, 140.0, 12)
    azs = np.linspace(15.0, 345.0, 12)
    dists = np.linspace(1e3, 2e5, 12)

    la1_mg, la2_mg = np.meshgrid(lats1, lats2, copy=False, indexing="ij")
    lo1_mg, lo2_mg = np.meshgrid(lons1, lons2, copy=False, indexing="ij")
    la1_d_mg, az_mg = np.meshgrid(lats1, azs, copy=False, indexing="ij")
    lo1_d_mg, s_mg = np.meshgrid(lons1, dists, copy=False, indexing="ij")
    mg4_inv = np.meshgrid(lats1[:3], lons1[:3], lats2[:4], lons2[:4], copy=False, indexing="ij")
    mg4_dir = np.meshgrid(lats1[:3], lons1[:3], azs[:4], dists[:4], copy=False, indexing="ij")
    ba_inv = np.broadcast_arrays(lats1, lons1, lats2[:10], lons2[:10])

    # Pure-NumPy references
    ref_inv_2d = rhumb_inverse_numpy(la1_mg, lo1_mg, la2_mg, lo2_mg)
    ref_dir_2d = rhumb_direct_numpy(la1_d_mg, lo1_d_mg, az_mg, s_mg)
    ref_inv_4d = rhumb_inverse_numpy(*mg4_inv)
    ref_dir_4d = rhumb_direct_numpy(*mg4_dir)
    ref_inv_1d = rhumb_inverse_numpy(*ba_inv)

    orig_par, orig_thr = get_numba_parallel()
    try:
        for use_par in (False, True):
            set_rhumb_backend("numba", parallel=use_par, parallel_threshold=16)
            with warnings.catch_warnings():
                warnings.simplefilter("error", FutureWarning)

                got_inv_2d = rhumb_inverse(la1_mg, lo1_mg, la2_mg, lo2_mg)
                got_dir_2d = rhumb_direct(la1_d_mg, lo1_d_mg, az_mg, s_mg)
                got_inv_4d = rhumb_inverse(*mg4_inv)
                got_dir_4d = rhumb_direct(*mg4_dir)
                got_inv_1d = rhumb_inverse(*ba_inv)

            _assert_inv_parity(got_inv_2d[0], got_inv_2d[1], ref_inv_2d[0], ref_inv_2d[1])
            _assert_dir_parity(got_dir_2d[0], got_dir_2d[1], ref_dir_2d[0], ref_dir_2d[1])
            _assert_inv_parity(got_inv_4d[0], got_inv_4d[1], ref_inv_4d[0], ref_inv_4d[1])
            _assert_dir_parity(got_dir_4d[0], got_dir_4d[1], ref_dir_4d[0], ref_dir_4d[1])
            _assert_inv_parity(got_inv_1d[0], got_inv_1d[1], ref_inv_1d[0], ref_inv_1d[1])
    finally:
        set_numba_parallel(orig_par, threshold=orig_thr)
        set_rhumb_backend("numpy")

    # Caller's owned arrays must remain writeable
    assert lats1.flags.writeable is True
    assert lons1.flags.writeable is True
    assert azs.flags.writeable is True


def _expected_wrapped_lon(lon1: float, dlon_deg: float) -> float:
    base = 0.0 if lon1 == 0.0 else lon1
    if not (-180.0 <= base < 180.0):
        r = math.remainder(lon1, 360.0)
        base = -180.0 if r >= 180.0 else (0.0 if r == 0.0 else r)
    dl = dlon_deg if abs(dlon_deg) < 180.0 else math.remainder(dlon_deg, 360.0)
    s = base + dl
    if s >= 180.0:
        s -= 360.0
    elif s < -180.0:
        s += 360.0
    return 0.0 if s == 0.0 else s


def test_direct_exact_wrap_lon180_and_extreme_longitudes() -> None:
    """Exact wrap_lon180 and pre-wrapped lon1/dlon across NumPy & Numba direct paths."""
    import dromic._rhumb_numba as rnb

    # Reference dlon_deg at lat1=10, lon1=0, azi=45, s12=1000 m
    _, ref_dlon_arr = rhumb_direct_numpy(
        np.array([10.0]), np.array([0.0]), np.array([45.0]), np.array([1000.0])
    )
    dlon_oblique = float(ref_dlon_arr[0])
    assert 0.0064 < dlon_oblique < 0.0065

    test_lons = np.array(
        [0.001, 1e12, 1e16, 1e20, 1e308, -1e308, 180.0, -180.0, 540.0, -540.0, -0.0, 360.0, -360.0],
        dtype=np.float64,
    )
    n = test_lons.size
    lat1_vec = np.full(n, 10.0, dtype=np.float64)
    azi_vec = np.full(n, 45.0, dtype=np.float64)
    s_vec = np.full(n, 1000.0, dtype=np.float64)
    expected_oblique = np.array(
        [_expected_wrapped_lon(float(lo), dlon_oblique) for lo in test_lons], dtype=np.float64
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # 1. General path: NumPy, Numba serial & parallel, and scalar Numba
        np_la, np_lo = rhumb_direct_numpy(lat1_vec, test_lons, azi_vec, s_vec)
        assert np.all((np_lo >= -180.0) & (np_lo < 180.0))
        assert float(np.max(np.abs(np_lo - expected_oblique))) <= 1e-15
        # Greenwich (lon1 = 0.001°): no 17-bit +180 % 360 - 180 precision loss
        assert abs(float(np_lo[0]) - (0.001 + dlon_oblique)) <= 1e-16

        for use_par in (False, True):
            nb_la, nb_lo = rnb.rhumb_direct_numba(
                lat1_vec, test_lons, azi_vec, s_vec, parallel=use_par, parallel_threshold=4
            )
            assert np.all((nb_lo >= -180.0) & (nb_lo < 180.0))
            assert float(np.max(np.abs(nb_lo - expected_oblique))) <= 1e-15
            assert abs(float(nb_lo[0]) - (0.001 + dlon_oblique)) <= 1e-16
            _assert_dir_parity(nb_la, nb_lo, np_la, np_lo)

        for idx, lo in enumerate(test_lons):
            _, sc_lo = rnb.rhumb_direct_scalar_numba(10.0, float(lo), 45.0, 1000.0)
            assert -180.0 <= sc_lo < 180.0
            assert abs(sc_lo - float(expected_oblique[idx])) <= 1e-15

        # 2. Odd multiples ±180°, ±540° with zero distance and meridional legs -> exact -180.0
        odd_lons = np.array([180.0, -180.0, 540.0, -540.0], dtype=np.float64)
        for azi_c, s_c in [(45.0, 0.0), (0.0, 1000.0)]:
            _, np_odd = rhumb_direct_numpy(
                np.full(4, 10.0), odd_lons, np.full(4, azi_c), np.full(4, s_c)
            )
            assert np.array_equal(np_odd, np.full(4, -180.0))
            for use_par in (False, True):
                _, nb_odd = rnb.rhumb_direct_numba(
                    np.full(4, 10.0),
                    odd_lons,
                    np.full(4, azi_c),
                    np.full(4, s_c),
                    parallel=use_par,
                    parallel_threshold=2,
                )
                assert np.array_equal(nb_odd, np.full(4, -180.0))

        # 3. Hoisted 1 -> K (both varying azimuth and constant azimuth)
        k_az = np.array([0.0, 45.0, 90.0, 270.0, 45.0, 90.0], dtype=np.float64)
        k_s = np.array([0.0, 1000.0, 1000.0, 1000.0, 5000.0, 1e20], dtype=np.float64)
        k_s_oblique = np.array([0.0, 1000.0, 2000.0, 5000.0, 1e5, 5e5], dtype=np.float64)
        for s_lon in (0.001, 1e12, 1e16, 1e20, 1e308, -1e308, 180.0, -180.0, 540.0, -540.0):
            la0 = np.asarray(10.0, dtype=np.float64)
            lo0 = np.asarray(s_lon, dtype=np.float64)
            np_la_1k, np_lo_1k = rhumb_direct_numpy(la0, lo0, k_az, k_s)
            assert np.all((np_lo_1k >= -180.0) & (np_lo_1k < 180.0))
            assert abs(float(np_lo_1k[1]) - _expected_wrapped_lon(s_lon, dlon_oblique)) <= 1e-15

            # Constant azimuth 1 -> K (oblique and huge-distance zonal)
            az0 = np.asarray(45.0, dtype=np.float64)
            np_la_ca, np_lo_ca = rhumb_direct_numpy(la0, lo0, az0, k_s_oblique)
            assert np.all((np_lo_ca >= -180.0) & (np_lo_ca < 180.0))
            assert abs(float(np_lo_ca[1]) - _expected_wrapped_lon(s_lon, dlon_oblique)) <= 1e-15

            az90 = np.asarray(90.0, dtype=np.float64)
            np_la_z, np_lo_z = rhumb_direct_numpy(la0, lo0, az90, k_s)
            assert np.all((np_lo_z >= -180.0) & (np_lo_z < 180.0))

            for use_par in (False, True):
                nb_la_1k, nb_lo_1k = rnb.rhumb_direct_numba(
                    la0, lo0, k_az, k_s, parallel=use_par, parallel_threshold=2
                )
                assert np.all((nb_lo_1k >= -180.0) & (nb_lo_1k < 180.0))
                _assert_dir_parity(nb_la_1k, nb_lo_1k, np_la_1k, np_lo_1k)

                nb_la_ca, nb_lo_ca = rnb.rhumb_direct_numba(
                    la0, lo0, az0, k_s_oblique, parallel=use_par, parallel_threshold=2
                )
                assert np.all((nb_lo_ca >= -180.0) & (nb_lo_ca < 180.0))
                _assert_dir_parity(nb_la_ca, nb_lo_ca, np_la_ca, np_lo_ca)

                nb_la_z, nb_lo_z = rnb.rhumb_direct_numba(
                    la0, lo0, az90, k_s, parallel=use_par, parallel_threshold=2
                )
                assert np.all((nb_lo_z >= -180.0) & (nb_lo_z < 180.0))
                _assert_dir_parity(nb_la_z, nb_lo_z, np_la_z, np_lo_z)

        # 4. Hoisted (M, 1) x (1, K) matrix (incl. 2-D non-hoisted azi branch in NumPy)
        m_la1 = np.full((n, 1), 10.0, dtype=np.float64)
        m_lo1 = test_lons[:, None]
        np_la_mk, np_lo_mk = rhumb_direct_numpy(m_la1, m_lo1, k_az[None, :], k_s[None, :])
        assert np.all((np_lo_mk >= -180.0) & (np_lo_mk < 180.0))
        assert float(np.max(np.abs(np_lo_mk[:, 1] - expected_oblique))) <= 1e-15

        # Non-hoisted 2-D azimuth matrix in _rhumb_direct_mxk_numpy
        az_2d = np.broadcast_to(k_az[None, :], (n, k_az.size)).copy()
        np_la_mk2, np_lo_mk2 = rhumb_direct_numpy(m_la1, m_lo1, az_2d, k_s[None, :])
        _assert_dir_parity(np_la_mk2, np_lo_mk2, np_la_mk, np_lo_mk)

        for use_par in (False, True):
            nb_la_mk, nb_lo_mk = rnb.rhumb_direct_numba(
                m_la1, m_lo1, k_az[None, :], k_s[None, :], parallel=use_par, parallel_threshold=4
            )
            assert np.all((nb_lo_mk >= -180.0) & (nb_lo_mk < 180.0))
            _assert_dir_parity(nb_la_mk, nb_lo_mk, np_la_mk, np_lo_mk)

        # 5. Huge s12 (|dlon_deg| > 1e14) + mixed valid / polar-spiral / NaN lanes
        mix_la = np.array([0.0, 10.0, 90.0, 95.0, 10.0], dtype=np.float64)
        mix_lo = np.array([10.0, 1e308, 0.0, np.nan, 0.001], dtype=np.float64)
        mix_az = np.array([90.0, 45.0, 45.0, 45.0, 45.0], dtype=np.float64)
        mix_s = np.array([1e20, 1000.0, 1000.0, 1000.0, 1000.0], dtype=np.float64)
        np_mla, np_mlo = rhumb_direct_numpy(mix_la, mix_lo, mix_az, mix_s)
        assert math.isfinite(float(np_mlo[0]))
        assert -180.0 <= float(np_mlo[0]) < 180.0
        assert abs(float(np_mlo[1]) - _expected_wrapped_lon(1e308, dlon_oblique)) <= 1e-15
        assert math.isnan(float(np_mlo[2]))
        assert math.isnan(float(np_mlo[3]))
        assert abs(float(np_mlo[4]) - (0.001 + dlon_oblique)) <= 1e-16
        for use_par in (False, True):
            nb_mla, nb_mlo = rnb.rhumb_direct_numba(
                mix_la, mix_lo, mix_az, mix_s, parallel=use_par, parallel_threshold=2
            )
            _assert_dir_parity(nb_mla, nb_mlo, np_mla, np_mlo)


def test_float32_and_aos_strided_zero_ulp_parity() -> None:
    """`float32` and AoS strided inputs match promoted `float64` to 0 ULP on NumPy & Numba."""
    import dromic._rhumb_numba as rnb

    rng = np.random.default_rng(20261206)
    for n in (32, 20_000):
        pts1_64 = np.column_stack([rng.uniform(-85.0, 85.0, n), rng.uniform(-180.0, 180.0, n)])
        pts2_64 = np.column_stack([rng.uniform(-85.0, 85.0, n), rng.uniform(-180.0, 180.0, n)])
        az_s_64 = np.column_stack([rng.uniform(0.0, 360.0, n), rng.uniform(1e2, 5e5, n)])
        # Inject edge cases into the first few rows
        pts1_64[0] = [90.0, 10.0]
        pts2_64[0] = [-90.0, -50.0]
        pts1_64[1] = [95.0, 0.0]
        pts2_64[2] = [30.0, np.nan]
        az_s_64[3] = [0.0, 2e7]  # pole overshoot

        pts1_32 = pts1_64.astype(np.float32)
        pts2_32 = pts2_64.astype(np.float32)
        az_s_32 = az_s_64.astype(np.float32)

        la1_32c = pts1_32[:, 0].copy()
        lo1_32c = pts1_32[:, 1].copy()
        la2_32c = pts2_32[:, 0].copy()
        lo2_32c = pts2_32[:, 1].copy()
        az_32c = az_s_32[:, 0].copy()
        s_32c = az_s_32[:, 1].copy()

        # Promoted float64 references (must match 0 ULP!)
        la1_p, lo1_p = la1_32c.astype(np.float64), lo1_32c.astype(np.float64)
        la2_p, lo2_p = la2_32c.astype(np.float64), lo2_32c.astype(np.float64)
        az_p, s_p = az_32c.astype(np.float64), s_32c.astype(np.float64)

        with warnings.catch_warnings():
            warnings.simplefilter("error")

            # NumPy: float32 contiguous, float32 AoS strided, float64 AoS strided
            np_inv_ref = rhumb_inverse_numpy(la1_p, lo1_p, la2_p, lo2_p)
            np_inv_32c = rhumb_inverse_numpy(la1_32c, lo1_32c, la2_32c, lo2_32c)
            np_inv_32s = rhumb_inverse_numpy(
                pts1_32[:, 0], pts1_32[:, 1], pts2_32[:, 0], pts2_32[:, 1]
            )
            assert np_inv_32c[0].dtype == np.float64
            assert np_inv_32c[1].dtype == np.float64
            assert np.array_equal(np_inv_32c[0], np_inv_ref[0], equal_nan=True)
            assert np.array_equal(np_inv_32c[1], np_inv_ref[1], equal_nan=True)
            assert np.array_equal(np_inv_32s[0], np_inv_ref[0], equal_nan=True)
            assert np.array_equal(np_inv_32s[1], np_inv_ref[1], equal_nan=True)

            np_inv_64c = rhumb_inverse_numpy(
                pts1_64[:, 0].copy(),
                pts1_64[:, 1].copy(),
                pts2_64[:, 0].copy(),
                pts2_64[:, 1].copy(),
            )
            np_inv_64s = rhumb_inverse_numpy(
                pts1_64[:, 0], pts1_64[:, 1], pts2_64[:, 0], pts2_64[:, 1]
            )
            assert np.array_equal(np_inv_64s[0], np_inv_64c[0], equal_nan=True)
            assert np.array_equal(np_inv_64s[1], np_inv_64c[1], equal_nan=True)

            np_dir_ref = rhumb_direct_numpy(la1_p, lo1_p, az_p, s_p)
            np_dir_32c = rhumb_direct_numpy(la1_32c, lo1_32c, az_32c, s_32c)
            np_dir_32s = rhumb_direct_numpy(
                pts1_32[:, 0], pts1_32[:, 1], az_s_32[:, 0], az_s_32[:, 1]
            )
            assert np_dir_32c[0].dtype == np.float64
            assert np_dir_32c[1].dtype == np.float64
            assert np.array_equal(np_dir_32c[0], np_dir_ref[0], equal_nan=True)
            assert np.array_equal(np_dir_32c[1], np_dir_ref[1], equal_nan=True)
            assert np.array_equal(np_dir_32s[0], np_dir_ref[0], equal_nan=True)
            assert np.array_equal(np_dir_32s[1], np_dir_ref[1], equal_nan=True)

            # Numba: serial & parallel, 0 ULP vs Numba on promoted float64!
            for use_par in (False, True):
                nb_inv_ref = rnb.rhumb_inverse_numba(
                    la1_p, lo1_p, la2_p, lo2_p, parallel=use_par, parallel_threshold=2_048
                )
                nb_inv_32c = rnb.rhumb_inverse_numba(
                    la1_32c, lo1_32c, la2_32c, lo2_32c, parallel=use_par, parallel_threshold=2_048
                )
                nb_inv_32s = rnb.rhumb_inverse_numba(
                    pts1_32[:, 0],
                    pts1_32[:, 1],
                    pts2_32[:, 0],
                    pts2_32[:, 1],
                    parallel=use_par,
                    parallel_threshold=2_048,
                )
                assert nb_inv_32c[0].dtype == np.float64
                assert nb_inv_32c[1].dtype == np.float64
                assert np.array_equal(nb_inv_32c[0], nb_inv_ref[0], equal_nan=True)
                assert np.array_equal(nb_inv_32c[1], nb_inv_ref[1], equal_nan=True)
                assert np.array_equal(nb_inv_32s[0], nb_inv_ref[0], equal_nan=True)
                assert np.array_equal(nb_inv_32s[1], nb_inv_ref[1], equal_nan=True)

                nb_inv_64c = rnb.rhumb_inverse_numba(
                    pts1_64[:, 0].copy(),
                    pts1_64[:, 1].copy(),
                    pts2_64[:, 0].copy(),
                    pts2_64[:, 1].copy(),
                    parallel=use_par,
                    parallel_threshold=2_048,
                )
                nb_inv_64s = rnb.rhumb_inverse_numba(
                    pts1_64[:, 0],
                    pts1_64[:, 1],
                    pts2_64[:, 0],
                    pts2_64[:, 1],
                    parallel=use_par,
                    parallel_threshold=2_048,
                )
                assert np.array_equal(nb_inv_64s[0], nb_inv_64c[0], equal_nan=True)
                assert np.array_equal(nb_inv_64s[1], nb_inv_64c[1], equal_nan=True)

                nb_dir_ref = rnb.rhumb_direct_numba(
                    la1_p, lo1_p, az_p, s_p, parallel=use_par, parallel_threshold=2_048
                )
                nb_dir_32c = rnb.rhumb_direct_numba(
                    la1_32c, lo1_32c, az_32c, s_32c, parallel=use_par, parallel_threshold=2_048
                )
                nb_dir_32s = rnb.rhumb_direct_numba(
                    pts1_32[:, 0],
                    pts1_32[:, 1],
                    az_s_32[:, 0],
                    az_s_32[:, 1],
                    parallel=use_par,
                    parallel_threshold=2_048,
                )
                assert nb_dir_32c[0].dtype == np.float64
                assert nb_dir_32c[1].dtype == np.float64
                assert np.array_equal(nb_dir_32c[0], nb_dir_ref[0], equal_nan=True)
                assert np.array_equal(nb_dir_32c[1], nb_dir_ref[1], equal_nan=True)
                assert np.array_equal(nb_dir_32s[0], nb_dir_ref[0], equal_nan=True)
                assert np.array_equal(nb_dir_32s[1], nb_dir_ref[1], equal_nan=True)


def test_numpy_workspace_pool_threads_and_reentrancy() -> None:
    """Thread-local workspace pool is 0-ULP safe across 8 threads and same-thread re-entrancy."""
    import dromic._rhumb_numpy as rnp

    rng = np.random.default_rng(777)
    sizes = (64, 512, 8_192, 16_384, 20_000)
    datasets = []
    golden_inv = []
    golden_dir = []
    for n in sizes:
        la1 = rng.uniform(-85.0, 85.0, n)
        lo1 = rng.uniform(-180.0, 180.0, n)
        la2 = rng.uniform(-85.0, 85.0, n)
        lo2 = rng.uniform(-180.0, 180.0, n)
        az = rng.uniform(0.0, 360.0, n)
        s = rng.uniform(1e3, 1e6, n)
        datasets.append((la1, lo1, la2, lo2, az, s))
        golden_inv.append(rhumb_inverse_numpy(la1, lo1, la2, lo2))
        golden_dir.append(rhumb_direct_numpy(la1, lo1, az, s))

    def _worker(tid: int) -> None:
        for step in range(15):
            idx = (tid + step) % len(sizes)
            la1, lo1, la2, lo2, az, s = datasets[idx]
            got_i = rhumb_inverse_numpy(la1, lo1, la2, lo2)
            got_d = rhumb_direct_numpy(la1, lo1, az, s)
            assert np.array_equal(got_i[0], golden_inv[idx][0], equal_nan=True)
            assert np.array_equal(got_i[1], golden_inv[idx][1], equal_nan=True)
            assert np.array_equal(got_d[0], golden_dir[idx][0], equal_nan=True)
            assert np.array_equal(got_d[1], golden_dir[idx][1], equal_nan=True)

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_worker, t) for t in range(8)]
        for f in futs:
            f.result()

    # Same-thread re-entrancy: nested call falls back cleanly without corrupting active pool
    la1, lo1, la2, lo2, az, s = datasets[2]
    with rnp._checkout_workspace(22, 4, 8_192) as (fp_outer, _):
        fp_outer.fill(42.5)
        re_inv = rhumb_inverse_numpy(la1, lo1, la2, lo2)
        re_dir = rhumb_direct_numpy(la1, lo1, az, s)
        assert np.all(fp_outer == 42.5)
        assert np.array_equal(re_inv[0], golden_inv[2][0], equal_nan=True)
        assert np.array_equal(re_inv[1], golden_inv[2][1], equal_nan=True)
        assert np.array_equal(re_dir[0], golden_dir[2][0], equal_nan=True)
        assert np.array_equal(re_dir[1], golden_dir[2][1], equal_nan=True)

    assert getattr(rnp._POOL_TLS, "in_use", False) is False

    # Exception inside checkout must always release `in_use`
    with pytest.raises(RuntimeError, match="sentinel"), rnp._checkout_workspace(18, 4, 64):
        raise RuntimeError("sentinel")
    assert getattr(rnp._POOL_TLS, "in_use", False) is False


def test_broadcast_hoisting_all_four_gaps_parity() -> None:
    """All 4 hoisted broadcast shapes match explicit broadcast on NumPy & Numba (f64 & f32)."""
    import dromic._rhumb_numba as rnb

    rng = np.random.default_rng(20261207)

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # 1. K -> 1 reversed fan-in (normal, pole, invalid destination, float32)
        k = 128
        la1_k = np.concatenate([[90.0, -90.0, 95.0, np.nan], rng.uniform(-85.0, 85.0, k - 4)])
        lo1_k = np.concatenate([[10.0, -170.0, 1e308, 0.0], rng.uniform(-180.0, 180.0, k - 4)])
        for d_lat, d_lon in [(37.5, -122.4), (90.0, 15.0), (-90.0, 1e308), (95.0, 0.0)]:
            la2_0 = np.asarray(d_lat, dtype=np.float64)
            lo2_0 = np.asarray(d_lon, dtype=np.float64)
            ref = rhumb_inverse_numpy(la1_k, lo1_k, np.full(k, d_lat), np.full(k, d_lon))
            np_k1 = rhumb_inverse_numpy(la1_k, lo1_k, la2_0, lo2_0)
            _assert_inv_parity(np_k1[0], np_k1[1], ref[0], ref[1])
            for use_par in (False, True):
                nb_k1 = rnb.rhumb_inverse_numba(
                    la1_k, lo1_k, la2_0, lo2_0, parallel=use_par, parallel_threshold=16
                )
                _assert_inv_parity(nb_k1[0], nb_k1[1], ref[0], ref[1])

        # K -> 1 float32
        la1_k32 = rng.uniform(-80.0, 80.0, k).astype(np.float32)
        lo1_k32 = rng.uniform(-180.0, 180.0, k).astype(np.float32)
        la2_32 = np.asarray(35.0, dtype=np.float32)
        lo2_32 = np.asarray(-120.0, dtype=np.float32)
        ref_k1_32 = rhumb_inverse_numpy(
            la1_k32.astype(np.float64),
            lo1_k32.astype(np.float64),
            np.full(k, float(la2_32)),
            np.full(k, float(lo2_32)),
        )
        np_k1_32 = rhumb_inverse_numpy(la1_k32, lo1_k32, la2_32, lo2_32)
        assert np.array_equal(np_k1_32[0], ref_k1_32[0], equal_nan=True)
        assert np.array_equal(np_k1_32[1], ref_k1_32[1], equal_nan=True)
        nb_k1_32 = rnb.rhumb_inverse_numba(
            la1_k32, lo1_k32, la2_32, lo2_32, parallel=True, parallel_threshold=16
        )
        _assert_inv_parity(nb_k1_32[0], nb_k1_32[1], ref_k1_32[0], ref_k1_32[1])

        # 2. (1, K) x (M, 1) via meshgrid(..., copy=False, indexing="xy") (both M < 64 & M >= 64)
        for m_dim, k_dim in ((10, 16), (72, 24)):
            la1_1 = np.concatenate([[90.0, 95.0], rng.uniform(-80.0, 80.0, k_dim - 2)])
            lo1_1 = np.concatenate([[1e308, 0.0], rng.uniform(-180.0, 180.0, k_dim - 2)])
            la2_1 = np.concatenate([[-90.0, np.nan], rng.uniform(-80.0, 80.0, m_dim - 2)])
            lo2_1 = np.concatenate([[-180.0, 0.0], rng.uniform(-180.0, 180.0, m_dim - 2)])
            az_1 = np.concatenate([[0.0, np.nan], rng.uniform(0.0, 360.0, m_dim - 2)])
            s_1 = np.concatenate([[0.0, 1e5], rng.uniform(1e3, 2e5, m_dim - 2)])

            mg_la1, mg_la2 = np.meshgrid(la1_1, la2_1, copy=False, indexing="xy")
            mg_lo1, mg_lo2 = np.meshgrid(lo1_1, lo2_1, copy=False, indexing="xy")
            ref_xy_inv = rhumb_inverse_numpy(
                mg_la1.copy(), mg_lo1.copy(), mg_la2.copy(), mg_lo2.copy()
            )
            np_xy_inv = rhumb_inverse_numpy(mg_la1, mg_lo1, mg_la2, mg_lo2)
            assert np_xy_inv[0].flags.c_contiguous
            assert np_xy_inv[0].shape == (m_dim, k_dim)
            _assert_inv_parity(np_xy_inv[0], np_xy_inv[1], ref_xy_inv[0], ref_xy_inv[1])

            mg_la1d, mg_az = np.meshgrid(la1_1, az_1, copy=False, indexing="xy")
            mg_lo1d, mg_s = np.meshgrid(lo1_1, s_1, copy=False, indexing="xy")
            ref_xy_dir = rhumb_direct_numpy(
                mg_la1d.copy(), mg_lo1d.copy(), mg_az.copy(), mg_s.copy()
            )
            np_xy_dir = rhumb_direct_numpy(mg_la1d, mg_lo1d, mg_az, mg_s)
            assert np_xy_dir[0].flags.c_contiguous
            assert np_xy_dir[0].shape == (m_dim, k_dim)
            _assert_dir_parity(np_xy_dir[0], np_xy_dir[1], ref_xy_dir[0], ref_xy_dir[1])

            for use_par in (False, True):
                nb_xy_inv = rnb.rhumb_inverse_numba(
                    mg_la1, mg_lo1, mg_la2, mg_lo2, parallel=use_par, parallel_threshold=16
                )
                assert nb_xy_inv[0].flags.c_contiguous
                assert nb_xy_inv[0].shape == (m_dim, k_dim)
                _assert_inv_parity(nb_xy_inv[0], nb_xy_inv[1], ref_xy_inv[0], ref_xy_inv[1])

                nb_xy_dir = rnb.rhumb_direct_numba(
                    mg_la1d, mg_lo1d, mg_az, mg_s, parallel=use_par, parallel_threshold=16
                )
                assert nb_xy_dir[0].flags.c_contiguous
                assert nb_xy_dir[0].shape == (m_dim, k_dim)
                _assert_dir_parity(nb_xy_dir[0], nb_xy_dir[1], ref_xy_dir[0], ref_xy_dir[1])

        # 3. Isochrone wavefront: (M, 1) x (1, K) x scalar s12 (and scalar azi x (1, K) s12)
        m_iso, k_iso = 72, 32
        iso_la = rng.uniform(-70.0, 70.0, (m_iso, 1))
        iso_lo = rng.uniform(-180.0, 180.0, (m_iso, 1))
        iso_az = rng.uniform(0.0, 360.0, (1, k_iso))
        iso_s0 = np.asarray(50_000.0, dtype=np.float64)
        iso_az0 = np.asarray(62.5, dtype=np.float64)
        iso_sk = rng.uniform(1e3, 2e5, (1, k_iso))

        ref_iso_s = rhumb_direct_numpy(
            np.broadcast_to(iso_la, (m_iso, k_iso)).copy(),
            np.broadcast_to(iso_lo, (m_iso, k_iso)).copy(),
            np.broadcast_to(iso_az, (m_iso, k_iso)).copy(),
            np.full((m_iso, k_iso), 50_000.0),
        )
        np_iso_s = rhumb_direct_numpy(iso_la, iso_lo, iso_az, iso_s0)
        _assert_dir_parity(np_iso_s[0], np_iso_s[1], ref_iso_s[0], ref_iso_s[1])

        ref_iso_az = rhumb_direct_numpy(
            np.broadcast_to(iso_la, (m_iso, k_iso)).copy(),
            np.broadcast_to(iso_lo, (m_iso, k_iso)).copy(),
            np.full((m_iso, k_iso), 62.5),
            np.broadcast_to(iso_sk, (m_iso, k_iso)).copy(),
        )
        np_iso_az = rhumb_direct_numpy(iso_la, iso_lo, iso_az0, iso_sk)
        _assert_dir_parity(np_iso_az[0], np_iso_az[1], ref_iso_az[0], ref_iso_az[1])

        for use_par in (False, True):
            nb_iso_s = rnb.rhumb_direct_numba(
                iso_la, iso_lo, iso_az, iso_s0, parallel=use_par, parallel_threshold=16
            )
            _assert_dir_parity(nb_iso_s[0], nb_iso_s[1], ref_iso_s[0], ref_iso_s[1])

            nb_iso_az = rnb.rhumb_direct_numba(
                iso_la, iso_lo, iso_az0, iso_sk, parallel=use_par, parallel_threshold=16
            )
            _assert_dir_parity(nb_iso_az[0], nb_iso_az[1], ref_iso_az[0], ref_iso_az[1])

        # 4. Batched N-D: (B, M, 1) x (B, 1, K), 4-D (B1, B2, M, 1) x (B1, B2, 1, K), and xy 3-D
        for b_shape, m_b, k_b in (((4,), 10, 12), ((2, 3), 14, 10)):
            b_la1 = rng.uniform(-75.0, 75.0, (*b_shape, m_b, 1))
            b_lo1 = rng.uniform(-180.0, 180.0, (*b_shape, m_b, 1))
            b_la2 = rng.uniform(-75.0, 75.0, (*b_shape, 1, k_b))
            b_lo2 = rng.uniform(-180.0, 180.0, (*b_shape, 1, k_b))
            b_az = rng.uniform(0.0, 360.0, (*b_shape, 1, k_b))
            b_s = np.asarray(25_000.0, dtype=np.float64)

            ba1, bo1, ba2, bo2 = [a.copy() for a in np.broadcast_arrays(b_la1, b_lo1, b_la2, b_lo2)]
            ref_bi = rhumb_inverse_numpy(ba1, bo1, ba2, bo2)
            np_bi = rhumb_inverse_numpy(b_la1, b_lo1, b_la2, b_lo2)
            assert np_bi[0].shape == (*b_shape, m_b, k_b)
            _assert_inv_parity(np_bi[0], np_bi[1], ref_bi[0], ref_bi[1])

            da1, do1, daz, ds = [a.copy() for a in np.broadcast_arrays(b_la1, b_lo1, b_az, b_s)]
            ref_bd = rhumb_direct_numpy(da1, do1, daz, ds)
            np_bd = rhumb_direct_numpy(b_la1, b_lo1, b_az, b_s)
            assert np_bd[0].shape == (*b_shape, m_b, k_b)
            _assert_dir_parity(np_bd[0], np_bd[1], ref_bd[0], ref_bd[1])

            # Also test 3-D/4-D xy orientation (..., 1, K) x (..., M, 1)
            xa1, xo1, xa2, xo2 = [a.copy() for a in np.broadcast_arrays(b_la2, b_lo2, b_la1, b_lo1)]
            ref_bxy = rhumb_inverse_numpy(xa1, xo1, xa2, xo2)
            np_bxy = rhumb_inverse_numpy(b_la2, b_lo2, b_la1, b_lo1)
            _assert_inv_parity(np_bxy[0], np_bxy[1], ref_bxy[0], ref_bxy[1])

            for use_par in (False, True):
                nb_bi = rnb.rhumb_inverse_numba(
                    b_la1, b_lo1, b_la2, b_lo2, parallel=use_par, parallel_threshold=16
                )
                assert nb_bi[0].shape == (*b_shape, m_b, k_b)
                _assert_inv_parity(nb_bi[0], nb_bi[1], ref_bi[0], ref_bi[1])

                nb_bd = rnb.rhumb_direct_numba(
                    b_la1, b_lo1, b_az, b_s, parallel=use_par, parallel_threshold=16
                )
                assert nb_bd[0].shape == (*b_shape, m_b, k_b)
                _assert_dir_parity(nb_bd[0], nb_bd[1], ref_bd[0], ref_bd[1])

                nb_bxy = rnb.rhumb_inverse_numba(
                    b_la2, b_lo2, b_la1, b_lo1, parallel=use_par, parallel_threshold=16
                )
                _assert_inv_parity(nb_bxy[0], nb_bxy[1], ref_bxy[0], ref_bxy[1])


def test_numba_rhumb_line_and_point_kernels_direct() -> None:
    """Exported `rhumb_line_*_numba` and `rhumb_point_*_numba` match Python classes."""
    import dromic._rhumb_numba as rnb
    from dromic._lines import RhumbLine, RhumbPoint

    # RhumbLine scalar + array (float64, float32, 2-D, empty, invalid, meridional, zonal, polar)
    line_cases = [
        (36.0, -76.0, 45.0),
        (10.0, 1e308, 0.0),
        (10.0, 0.001, 90.0),
        (90.0, 25.0, 180.0),
        (90.0, 25.0, 45.0),
        (95.0, 0.0, 45.0),
    ]
    dists_f64 = np.array([0.0, 1000.0, -5000.0, 1e6, 2e7, np.nan], dtype=np.float64)
    dists_f32 = np.array([0.0, 1000.0, -5000.0, 1e6], dtype=np.float32)

    for lat1, lon1, azi in line_cases:
        line = RhumbLine(lat1, lon1, azi)
        args = (
            line._valid,
            line._lat1,
            line._lat1_canon,
            line._lon1_wrapped,
            line._s_azi,
            line._c_azi,
            line._tan_azi,
            line._y_mu1,
            line._x_mu1,
            line._inv_x_chi1,
            line._cos2mu1,
            line._xymu1,
            line._dist_n,
            line._dist_s,
            line._r_par,
            line._at_pole_start,
            line._is_meridional,
            line._is_zonal,
        )
        for d in dists_f64:
            ref_la, ref_lo = line.position_scalar(float(d))
            nb_la, nb_lo = rnb.rhumb_line_pos_scalar_numba(float(d), *args)
            assert type(nb_la) is float
            assert type(nb_lo) is float
            assert math.isnan(nb_la) == math.isnan(ref_la)
            assert math.isnan(nb_lo) == math.isnan(ref_lo)
            if math.isfinite(ref_la):
                assert abs(nb_la - ref_la) <= 1e-12
            if math.isfinite(ref_lo):
                assert abs(float(ang_diff(np.array([nb_lo]), np.array([ref_lo]))[0])) <= 1e-12

        ref_arr = line.position(dists_f64)
        for use_par in (False, True):
            nb_arr = rnb.rhumb_line_pos_array_numba(
                dists_f64, *args, parallel=use_par, parallel_threshold=2
            )
            _assert_dir_parity(nb_arr[0], nb_arr[1], ref_arr[0], ref_arr[1])

            # 2-D float32 array
            d2d = dists_f32.reshape(2, 2)
            ref_2d = line.position(d2d.astype(np.float64))
            nb_2d = rnb.rhumb_line_pos_array_numba(
                d2d, *args, parallel=use_par, parallel_threshold=2
            )
            assert nb_2d[0].shape == (2, 2)
            assert nb_2d[0].dtype == np.float64
            _assert_dir_parity(nb_2d[0], nb_2d[1], ref_2d[0], ref_2d[1])

        # Empty array
        emp = np.empty((0, 3), dtype=np.float64)
        nb_emp = rnb.rhumb_line_pos_array_numba(emp, *args)
        assert nb_emp[0].shape == (0, 3)
        assert nb_emp[1].shape == (0, 3)

    # RhumbPoint inverse & distance (oblique, meridional, zonal, polar, antimeridian, extreme)
    pts = [
        RhumbPoint(36.0, -76.0),
        RhumbPoint(50.0, -76.0),  # meridional (lo1 == lo2)
        RhumbPoint(36.0, -5.0),  # zonal
        RhumbPoint(36.0, 179.5),
        RhumbPoint(36.0, -179.5),
        RhumbPoint(90.0, 0.0),
        RhumbPoint(-90.0, 45.0),
        RhumbPoint(10.0, 1e308),
        RhumbPoint(20.0, -1e308),
    ]
    for p1 in pts:
        for p2 in pts:
            ref_az, ref_s = p1.inverse_to(p2)
            ref_d = p1.distance_to(p2)
            pt_args = (
                p1._lat,
                p1._lon,
                p1._lon_in_180,
                p1._rem_lon,
                p1._at_pole,
                p1._y_phi,
                p1._x_phi,
                p1._inv_x_chi,
                p1._cos2phi,
                p1._xy_phi,
                p1._r_par,
                p2._lat,
                p2._lon,
                p2._lon_in_180,
                p2._rem_lon,
                p2._at_pole,
                p2._y_phi,
                p2._x_phi,
                p2._inv_x_chi,
                p2._cos2phi,
            )
            nb_az, nb_s = rnb.rhumb_point_inverse_numba(*pt_args)
            nb_d = rnb.rhumb_point_distance_numba(*pt_args)
            assert type(nb_az) is float
            assert type(nb_s) is float
            assert type(nb_d) is float
            assert abs(float(ang_diff(np.array([nb_az]), np.array([ref_az]))[0])) <= 1e-12
            assert abs(nb_s - ref_s) <= 2.5e-8
            assert abs(nb_d - ref_d) <= 2.5e-8


def test_distance_and_azimuth_numpy_numba_parity() -> None:
    """Dedicated `rhumb_distance_*` and `rhumb_azimuth_*` match `rhumb_inverse_*`."""
    import dromic._rhumb_numba as rnb
    from dromic._rhumb_numpy import rhumb_azimuth_numpy, rhumb_distance_numpy

    # Scalar edge cases
    scalar_cases = [
        (36.0, -76.0, 50.0, -5.0),
        (10.0, 20.0, 40.0, 20.0),  # meridional
        (35.0, -10.0, 35.0, 25.0),  # zonal
        (35.0, 10.0, 35.0, 10.0),  # coincident
        (90.0, 0.0, 90.0, 10.0),  # same pole
        (90.0, 0.0, -90.0, 45.0),  # pole-to-pole
        (10.0, 1e308, 20.0, -1e308),  # extreme lon
        (0.0, 0.0, 0.0, 180.0),  # exact antimeridian
        (0.0, 0.0, 0.0, -180.0),
        (95.0, 0.0, 10.0, 20.0),  # invalid lat
        (10.0, math.nan, 20.0, 30.0),  # NaN
    ]
    for la1, lo1, la2, lo2 in scalar_cases:
        ref_az, ref_s = rnb.rhumb_inverse_scalar_numba(la1, lo1, la2, lo2)
        got_s = rnb.rhumb_distance_scalar_numba(la1, lo1, la2, lo2)
        got_az = rnb.rhumb_azimuth_scalar_numba(la1, lo1, la2, lo2)
        assert type(got_s) is float
        assert type(got_az) is float
        assert math.isnan(got_s) == math.isnan(ref_s)
        assert math.isnan(got_az) == math.isnan(ref_az)
        if math.isfinite(ref_s):
            assert abs(got_s - ref_s) <= 2.5e-8
        if math.isfinite(ref_az):
            assert abs(float(ang_diff(np.array([got_az]), np.array([ref_az]))[0])) <= 1e-12

    # Batch parity: 20k (multi-chunk + parallel), float32, AoS strided, 1->K, K->1, MxK
    rng = np.random.default_rng(20261208)
    n = 20_000
    pts1 = np.column_stack([rng.uniform(-85.0, 85.0, n), rng.uniform(-180.0, 180.0, n)])
    pts2 = np.column_stack([rng.uniform(-85.0, 85.0, n), rng.uniform(-180.0, 180.0, n)])
    # Mix meridional, zonal, polar, and invalid rows
    pts2[:200, 1] = pts1[:200, 1]
    pts2[200:400, 0] = pts1[200:400, 0]
    pts1[400] = [90.0, 0.0]
    pts2[400] = [90.0, 15.0]
    pts1[401] = [95.0, 0.0]
    pts2[402] = [10.0, np.nan]

    la1_c, lo1_c = pts1[:, 0].copy(), pts1[:, 1].copy()
    la2_c, lo2_c = pts2[:, 0].copy(), pts2[:, 1].copy()
    ref_az_np, ref_s_np = rhumb_inverse_numpy(la1_c, lo1_c, la2_c, lo2_c)

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        np_d = rhumb_distance_numpy(la1_c, lo1_c, la2_c, lo2_c)
        np_a = rhumb_azimuth_numpy(la1_c, lo1_c, la2_c, lo2_c)
        assert np.array_equal(np_d, ref_s_np, equal_nan=True)
        assert np.array_equal(np_a, ref_az_np, equal_nan=True)

        # AoS strided & float32 (0 ULP vs promoted float64)
        np_d_str = rhumb_distance_numpy(pts1[:, 0], pts1[:, 1], pts2[:, 0], pts2[:, 1])
        np_a_str = rhumb_azimuth_numpy(pts1[:, 0], pts1[:, 1], pts2[:, 0], pts2[:, 1])
        assert np.array_equal(np_d_str, ref_s_np, equal_nan=True)
        assert np.array_equal(np_a_str, ref_az_np, equal_nan=True)

        pts1_32 = pts1.astype(np.float32)
        pts2_32 = pts2.astype(np.float32)
        ref_az32, ref_s32 = rhumb_inverse_numpy(
            pts1_32[:, 0].astype(np.float64),
            pts1_32[:, 1].astype(np.float64),
            pts2_32[:, 0].astype(np.float64),
            pts2_32[:, 1].astype(np.float64),
        )
        assert np.array_equal(
            rhumb_distance_numpy(pts1_32[:, 0], pts1_32[:, 1], pts2_32[:, 0], pts2_32[:, 1]),
            ref_s32,
            equal_nan=True,
        )
        assert np.array_equal(
            rhumb_azimuth_numpy(pts1_32[:, 0], pts1_32[:, 1], pts2_32[:, 0], pts2_32[:, 1]),
            ref_az32,
            equal_nan=True,
        )

        for use_par in (False, True):
            nb_d = rnb.rhumb_distance_numba(
                la1_c, lo1_c, la2_c, lo2_c, parallel=use_par, parallel_threshold=2_048
            )
            nb_a = rnb.rhumb_azimuth_numba(
                la1_c, lo1_c, la2_c, lo2_c, parallel=use_par, parallel_threshold=2_048
            )
            _assert_inv_parity(nb_a, nb_d, ref_az_np, ref_s_np)

            # float32 0 ULP vs Numba on promoted float64
            nb_d_p = rnb.rhumb_distance_numba(
                pts1_32[:, 0].astype(np.float64),
                pts1_32[:, 1].astype(np.float64),
                pts2_32[:, 0].astype(np.float64),
                pts2_32[:, 1].astype(np.float64),
                parallel=use_par,
                parallel_threshold=2_048,
            )
            nb_d_32 = rnb.rhumb_distance_numba(
                pts1_32[:, 0],
                pts1_32[:, 1],
                pts2_32[:, 0],
                pts2_32[:, 1],
                parallel=use_par,
                parallel_threshold=2_048,
            )
            assert np.array_equal(nb_d_32, nb_d_p, equal_nan=True)

            # 1 -> K, K -> 1, and (M, 1) x (1, K)
            s0, l0 = np.asarray(37.5), np.asarray(-122.4)
            ref_1k = rhumb_inverse_numpy(s0, l0, la2_c[:128], lo2_c[:128])
            _assert_inv_parity(
                rnb.rhumb_azimuth_numba(
                    s0, l0, la2_c[:128], lo2_c[:128], parallel=use_par, parallel_threshold=16
                ),
                rnb.rhumb_distance_numba(
                    s0, l0, la2_c[:128], lo2_c[:128], parallel=use_par, parallel_threshold=16
                ),
                ref_1k[0],
                ref_1k[1],
            )
            ref_k1 = rhumb_inverse_numpy(la1_c[:128], lo1_c[:128], s0, l0)
            _assert_inv_parity(
                rnb.rhumb_azimuth_numba(
                    la1_c[:128], lo1_c[:128], s0, l0, parallel=use_par, parallel_threshold=16
                ),
                rnb.rhumb_distance_numba(
                    la1_c[:128], lo1_c[:128], s0, l0, parallel=use_par, parallel_threshold=16
                ),
                ref_k1[0],
                ref_k1[1],
            )
            m_la, m_lo = la1_c[:16, None], lo1_c[:16, None]
            k_la, k_lo = la2_c[None, :20], lo2_c[None, :20]
            ref_mk = rhumb_inverse_numpy(m_la, m_lo, k_la, k_lo)
            _assert_inv_parity(
                rnb.rhumb_azimuth_numba(
                    m_la, m_lo, k_la, k_lo, parallel=use_par, parallel_threshold=16
                ),
                rnb.rhumb_distance_numba(
                    m_la, m_lo, k_la, k_lo, parallel=use_par, parallel_threshold=16
                ),
                ref_mk[0],
                ref_mk[1],
            )


def test_polyline_leg_lengths_and_path_length() -> None:
    """Vertex-hoisted `rhumb_leg_lengths_*` and `rhumb_path_length_numba` parity & edge cases."""
    import dromic._rhumb_numba as rnb
    from dromic._rhumb_numpy import rhumb_distance_numpy, rhumb_leg_lengths_numpy

    # Empty and single-vertex paths
    for m in (0, 1):
        la = np.array([95.0][:m], dtype=np.float64)
        lo = np.array([0.0][:m], dtype=np.float64)
        assert rhumb_leg_lengths_numpy(la, lo).shape == (0,)
        assert rnb.rhumb_leg_lengths_numba(la, lo).shape == (0,)
        assert rnb.rhumb_path_length_numba(la, lo) == 0.0

    # Validation errors on non-1-D or mismatched shapes
    for fn in (rhumb_leg_lengths_numpy, rnb.rhumb_leg_lengths_numba, rnb.rhumb_path_length_numba):
        with pytest.raises(ValueError, match="1-D arrays of equal length"):
            fn(np.zeros((2, 2)), np.zeros((2, 2)))
        with pytest.raises(ValueError, match="1-D arrays of equal length"):
            fn(np.zeros(3), np.zeros(4))

    # Multi-tile (20,000 vertices > 16,383 tile & > parallel_threshold) + float32 + AoS strided
    rng = np.random.default_rng(20261209)
    m = 20_000
    pts = np.column_stack([rng.uniform(-85.0, 85.0, m), rng.uniform(-180.0, 180.0, m)])
    pts[10] = [90.0, 0.0]
    pts[11] = [90.0, 30.0]
    pts[12] = [-90.0, 30.0]
    pts[13] = [10.0, 1e308]
    pts[14] = [10.0, -1e308]
    la_c, lo_c = pts[:, 0].copy(), pts[:, 1].copy()

    ref_legs = rhumb_distance_numpy(la_c[:-1], lo_c[:-1], la_c[1:], lo_c[1:])
    np_legs = rhumb_leg_lengths_numpy(la_c, lo_c)
    assert float(np.max(np.abs(np_legs - ref_legs))) <= 1e-8
    assert np.array_equal(rhumb_leg_lengths_numpy(pts[:, 0], pts[:, 1]), np_legs)

    for use_par in (False, True):
        nb_legs = rnb.rhumb_leg_lengths_numba(
            la_c, lo_c, parallel=use_par, parallel_threshold=2_048
        )
        assert float(np.max(np.abs(nb_legs - ref_legs))) <= 2.5e-8
        assert np.array_equal(
            rnb.rhumb_leg_lengths_numba(
                pts[:, 0], pts[:, 1], parallel=use_par, parallel_threshold=2_048
            ),
            nb_legs,
        )

    tot = rnb.rhumb_path_length_numba(la_c, lo_c)
    assert type(tot) is float
    assert abs(tot - float(np.sum(ref_legs))) <= 1e-3

    # float32 0 ULP vs promoted float64
    pts_sub = pts[:512].copy()
    pts_sub[13:15] = [[10.0, 179.0], [10.0, -179.0]]
    pts32 = pts_sub.astype(np.float32)
    np_32 = rhumb_leg_lengths_numpy(pts32[:, 0], pts32[:, 1])
    np_p64 = rhumb_leg_lengths_numpy(pts32[:, 0].astype(np.float64), pts32[:, 1].astype(np.float64))
    assert np.array_equal(np_32, np_p64, equal_nan=True)
    nb_32 = rnb.rhumb_leg_lengths_numba(
        pts32[:, 0], pts32[:, 1], parallel=True, parallel_threshold=64
    )
    nb_p64 = rnb.rhumb_leg_lengths_numba(
        pts32[:, 0].astype(np.float64),
        pts32[:, 1].astype(np.float64),
        parallel=True,
        parallel_threshold=64,
    )
    assert np.array_equal(nb_32, nb_p64, equal_nan=True)

    # Invalid interior vertex yields NaN ONLY on adjacent legs, and NaN total path length
    la_bad = np.array([10.0, 20.0, 95.0, 30.0, 40.0], dtype=np.float64)
    lo_bad = np.array([0.0, 10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    for fn in (rhumb_leg_lengths_numpy, rnb.rhumb_leg_lengths_numba):
        legs_bad = fn(la_bad, lo_bad)
        assert math.isfinite(float(legs_bad[0]))
        assert math.isfinite(float(legs_bad[3]))
        assert math.isnan(float(legs_bad[1]))
        assert math.isnan(float(legs_bad[2]))
    assert math.isnan(rnb.rhumb_path_length_numba(la_bad, lo_bad))


def test_out_parameter_identity_aliasing_and_validation() -> None:
    """`out=` preserves exact buffer identity, guards input aliasing, and validates strictly."""
    import dromic._rhumb_numba as rnb
    from dromic._rhumb_numpy import rhumb_azimuth_numpy, rhumb_distance_numpy

    rng = np.random.default_rng(20261210)
    n = 64
    la1 = rng.uniform(-75.0, 75.0, n)
    lo1 = rng.uniform(-180.0, 180.0, n)
    la2 = rng.uniform(-75.0, 75.0, n)
    lo2 = rng.uniform(-180.0, 180.0, n)
    az = rng.uniform(0.0, 360.0, n)
    s12 = rng.uniform(1e3, 2e5, n)

    ref_inv = rhumb_inverse_numpy(la1, lo1, la2, lo2)
    ref_dir = rhumb_direct_numpy(la1, lo1, az, s12)

    # 1. Exact object identity across 1-D, 1->K, K->1, 2-D ij/xy, 3-D, invalid start, and empty
    for inv_fn, dir_fn, dist_fn, azi_fn in (
        (rhumb_inverse_numpy, rhumb_direct_numpy, rhumb_distance_numpy, rhumb_azimuth_numpy),
        (
            rnb.rhumb_inverse_numba,
            rnb.rhumb_direct_numba,
            rnb.rhumb_distance_numba,
            rnb.rhumb_azimuth_numba,
        ),
    ):
        o0, o1 = np.empty(n, dtype=np.float64), np.empty(n, dtype=np.float64)
        r_inv = inv_fn(la1, lo1, la2, lo2, out=(o0, o1))
        assert r_inv[0] is o0
        assert r_inv[1] is o1
        _assert_inv_parity(o0, o1, ref_inv[0], ref_inv[1])

        d0, d1 = np.empty(n, dtype=np.float64), np.empty(n, dtype=np.float64)
        r_dir = dir_fn(la1, lo1, az, s12, out=(d0, d1))
        assert r_dir[0] is d0
        assert r_dir[1] is d1
        _assert_dir_parity(d0, d1, ref_dir[0], ref_dir[1])

        sd = np.empty(n, dtype=np.float64)
        r_d = dist_fn(la1, lo1, la2, lo2, out=sd)
        assert r_d is sd
        assert float(np.max(np.abs(sd - ref_inv[1]))) <= 2.5e-8

        sa = np.empty(n, dtype=np.float64)
        r_a = azi_fn(la1, lo1, la2, lo2, out=sa)
        assert r_a is sa
        assert float(np.max(np.abs(ang_diff(sa, ref_inv[0])))) <= 1e-12

        # 1->K (valid and invalid start), 2-D ij, 2-D xy, 3-D, and empty
        for shape_args in (
            (np.asarray(10.0), np.asarray(20.0), la2[:12], lo2[:12], (12,)),
            (np.asarray(95.0), np.asarray(20.0), la2[:12], lo2[:12], (12,)),
            (la1[:12], lo1[:12], np.asarray(10.0), np.asarray(20.0), (12,)),
            (la1[:4, None], lo1[:4, None], la2[None, :5], lo2[None, :5], (4, 5)),
            (la1[None, :5], lo1[None, :5], la2[:4, None], lo2[:4, None], (4, 5)),
            (
                la1[:6].reshape(2, 3, 1),
                lo1[:6].reshape(2, 3, 1),
                la2[:8].reshape(2, 1, 4),
                lo2[:8].reshape(2, 1, 4),
                (2, 3, 4),
            ),
            (np.empty(0), np.empty(0), np.empty(0), np.empty(0), (0,)),
        ):
            a1, b1, a2, b2, shp = shape_args
            ref_s = rhumb_inverse_numpy(a1, b1, a2, b2)
            p0, p1 = np.empty(shp, dtype=np.float64), np.empty(shp, dtype=np.float64)
            got_p = inv_fn(a1, b1, a2, b2, out=(p0, p1))
            assert got_p[0] is p0
            assert got_p[1] is p1
            _assert_inv_parity(p0, p1, ref_s[0], ref_s[1])

        # 2. Input-output aliasing safety: out=(a, b) must never corrupt unread inputs!
        a_in, b_in = la1.copy(), lo1.copy()
        res_al = inv_fn(a_in, b_in, la2, lo2, out=(a_in, b_in))
        assert res_al[0] is a_in
        assert res_al[1] is b_in
        _assert_inv_parity(a_in, b_in, ref_inv[0], ref_inv[1])

        da_in, db_in = la1.copy(), lo1.copy()
        res_dal = dir_fn(da_in, db_in, az, s12, out=(da_in, db_in))
        assert res_dal[0] is da_in
        assert res_dal[1] is db_in
        _assert_dir_parity(da_in, db_in, ref_dir[0], ref_dir[1])

        s_in = la1.copy()
        res_sal = dist_fn(s_in, lo1, la2, lo2, out=s_in)
        assert res_sal is s_in
        assert float(np.max(np.abs(s_in - ref_inv[1]))) <= 2.5e-8

        # 3. Strict validation errors
        with pytest.raises(TypeError):
            inv_fn(la1, lo1, la2, lo2, out=(np.empty(n),))  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            dist_fn(la1, lo1, la2, lo2, out=[0.0] * n)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="dtype float64"):
            dist_fn(la1, lo1, la2, lo2, out=np.empty(n, dtype=np.float32))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="C-contiguous"):
            dist_fn(la1, lo1, la2, lo2, out=np.empty(2 * n, dtype=np.float64)[::2])
        ro = np.empty(n, dtype=np.float64)
        ro.flags.writeable = False
        with pytest.raises(ValueError, match="writeable"):
            dist_fn(la1, lo1, la2, lo2, out=ro)
        with pytest.raises(ValueError, match="does not match expected shape"):
            dist_fn(la1, lo1, la2, lo2, out=np.empty(n + 1, dtype=np.float64))
        shared = np.empty(n + 4, dtype=np.float64)
        with pytest.raises(ValueError, match="must not share memory"):
            inv_fn(la1, lo1, la2, lo2, out=(shared[:n], shared[:n]))
        with pytest.raises(ValueError, match="must not share memory"):
            inv_fn(la1, lo1, la2, lo2, out=(shared[:n], shared[2 : n + 2]))


def test_numba_packed_state_and_alloc_1d_small_batch_parity() -> None:
    """Packed RhumbLine/RhumbPoint kernels, 4-arg 1-D alloc loops, and 1T guard match 0-ULP."""
    import numba

    import dromic._rhumb_numba as rnb
    from dromic import RhumbLine, RhumbPoint, rhumb_backend
    from dromic._rhumb_numpy import (
        rhumb_azimuth_numpy,
        rhumb_direct_numpy,
        rhumb_distance_numpy,
        rhumb_inverse_numpy,
    )

    # 1. Packed RhumbLine & RhumbPoint kernels vs legacy 19/20-arg and pure-Python kernels
    lines = [
        RhumbLine(36.0, -76.0, 42.5),
        RhumbLine(36.0, -76.0, 0.0),
        RhumbLine(36.0, -76.0, 90.0),
        RhumbLine(90.0, 10.0, 180.0),
        RhumbLine(95.0, 0.0, 45.0),
    ]
    dists = np.array([0.0, 50_000.0, -100_000.0, 1e9, math.nan], dtype=np.float64)
    dists_f32 = np.array([0.0, 50_000.0, -100_000.0, 250_000.0], dtype=np.float32)
    for line in lines:
        st = line._get_nb_state()
        assert st.shape == (17,) and st.dtype == np.float64 and not st.flags.writeable
        for d in dists:
            la_p, lo_p = rnb.rhumb_line_pos_packed_numba(float(d), st)
            la_l, lo_l = rnb.rhumb_line_pos_scalar_numba(
                float(d),
                line._valid,
                line._lat1,
                line._lat1_canon,
                line._lon1_wrapped,
                line._s_azi,
                line._c_azi,
                line._tan_azi,
                line._y_mu1,
                line._x_mu1,
                line._inv_x_chi1,
                line._cos2mu1,
                line._xymu1,
                line._dist_n,
                line._dist_s,
                line._r_par,
                line._at_pole_start,
                line._is_meridional,
                line._is_zonal,
            )
            np.testing.assert_array_equal(np.array([la_p, lo_p]), np.array([la_l, lo_l]))

        for use_par in (False, True):
            got_a = rnb.rhumb_line_pos_array_packed_numba(
                dists, st, parallel=use_par, parallel_threshold=2
            )
            ref_a = line.position(dists)
            _assert_dir_parity(got_a[0], got_a[1], ref_a[0], ref_a[1])

            # 1-D float32, strided, and 2-D shapes
            got_32 = rnb.rhumb_line_pos_array_packed_numba(
                dists_f32, st, parallel=use_par, parallel_threshold=8
            )
            ref_32 = line.position(dists_f32.astype(np.float64))
            _assert_dir_parity(got_32[0], got_32[1], ref_32[0], ref_32[1])

            got_2d = rnb.rhumb_line_pos_array_packed_numba(
                dists_f32.reshape(2, 2), st, parallel=use_par, parallel_threshold=2
            )
            assert got_2d[0].shape == (2, 2)
            _assert_dir_parity(
                got_2d[0], got_2d[1], ref_32[0].reshape(2, 2), ref_32[1].reshape(2, 2)
            )

            got_str = rnb.rhumb_line_pos_array_packed_numba(
                dists[::2], st, parallel=use_par, parallel_threshold=8
            )
            ref_str = line.position(dists[::2])
            _assert_dir_parity(got_str[0], got_str[1], ref_str[0], ref_str[1])

    pts = [
        RhumbPoint(36.0, -76.0),
        RhumbPoint(50.0, -76.0),
        RhumbPoint(36.0, -5.0),
        RhumbPoint(90.0, 0.0),
        RhumbPoint(10.0, 1e308),
        RhumbPoint(95.0, 0.0),
    ]
    for p1 in pts:
        s1 = p1._get_nb_state()
        assert s1.shape == (11,) and s1.dtype == np.float64 and not s1.flags.writeable
        for p2 in pts:
            s2 = p2._get_nb_state()
            az_p, d_p = rnb.rhumb_point_inverse_packed_numba(s1, s2)
            dist_p = rnb.rhumb_point_distance_packed_numba(s1, s2)
            with rhumb_backend("numba"):
                az_pub, d_pub = p1.inverse_to(p2)
                dist_pub = p1.distance_to(p2)
            np.testing.assert_array_equal(np.array([az_p, d_p]), np.array([az_pub, d_pub]))
            np.testing.assert_array_equal(np.array([dist_p]), np.array([dist_pub]))

    # 2. 4-arg 1-D alloc loops across threshold boundaries (N=1..1000), float32, read-only, strided
    rng = np.random.default_rng(20261220)
    for n in (1, 2, 10, 100, 511, 512, 1_000):
        la1 = rng.uniform(-85.0, 85.0, n)
        lo1 = rng.uniform(-180.0, 180.0, n)
        la2 = rng.uniform(-85.0, 85.0, n)
        lo2 = rng.uniform(-180.0, 180.0, n)
        az = rng.uniform(0.0, 360.0, n)
        s12 = rng.uniform(100.0, 500_000.0, n)

        ref_inv = rhumb_inverse_numpy(la1, lo1, la2, lo2)
        ref_dir = rhumb_direct_numpy(la1, lo1, az, s12)
        ref_dist = rhumb_distance_numpy(la1, lo1, la2, lo2)
        ref_azi = rhumb_azimuth_numpy(la1, lo1, la2, lo2)

        g_inv = rnb.rhumb_inverse_numba(la1, lo1, la2, lo2)
        g_dir = rnb.rhumb_direct_numba(la1, lo1, az, s12)
        g_dist = rnb.rhumb_distance_numba(la1, lo1, la2, lo2)
        g_azi = rnb.rhumb_azimuth_numba(la1, lo1, la2, lo2)
        _assert_inv_parity(g_inv[0], g_inv[1], ref_inv[0], ref_inv[1])
        _assert_dir_parity(g_dir[0], g_dir[1], ref_dir[0], ref_dir[1])
        _assert_inv_parity(g_azi, g_dist, ref_azi, ref_dist)

        # Read-only C-contiguous & float32 C-contiguous
        la1_ro = la1.copy()
        la1_ro.flags.writeable = False
        g_ro = rnb.rhumb_inverse_numba(la1_ro, lo1, la2, lo2)
        _assert_inv_parity(g_ro[0], g_ro[1], ref_inv[0], ref_inv[1])

        la1_32 = la1.astype(np.float32)
        lo1_32 = lo1.astype(np.float32)
        la2_32 = la2.astype(np.float32)
        lo2_32 = lo2.astype(np.float32)
        ref_32 = rhumb_inverse_numpy(la1_32, lo1_32, la2_32, lo2_32)
        g_32 = rnb.rhumb_inverse_numba(la1_32, lo1_32, la2_32, lo2_32)
        _assert_inv_parity(g_32[0], g_32[1], ref_32[0], ref_32[1])

    # 3. Single-thread Numba guard disables prange dynamically when num_threads == 1
    orig_threads = int(numba.get_num_threads())
    try:
        numba.set_num_threads(1)
        assert rnb._use_parallel(True, 10_000, 512) is False
        a = rng.uniform(-80.0, 80.0, 600)
        b = rng.uniform(-180.0, 180.0, 600)
        g_1t = rnb.rhumb_inverse_numba(a, b, a[::-1].copy(), b[::-1].copy())
        r_1t = rhumb_inverse_numpy(a, b, a[::-1].copy(), b[::-1].copy())
        _assert_inv_parity(g_1t[0], g_1t[1], r_1t[0], r_1t[1])
    finally:
        numba.set_num_threads(orig_threads)


def test_public_dromic_numba_device_submodule_serial_and_prange() -> None:
    """All 15 `dromic.numba` exports compose inside outer `@njit` serial & `prange` loops."""
    import dromic
    import dromic.numba as dnb

    expected_exports = [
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
    assert dnb.__all__ == expected_exports
    for sym in expected_exports:
        fn = getattr(dnb, sym)
        if sym == "pack_ellipsoid":
            assert callable(fn)
        else:
            assert hasattr(fn, "targetoptions")
            assert fn.targetoptions.get("fastmath") is False

    @numba.njit(fastmath=False)
    def _eval_serial(
        la1: np.ndarray,  # type: ignore[type-arg]
        lo1: np.ndarray,  # type: ignore[type-arg]
        la2: np.ndarray,  # type: ignore[type-arg]
        lo2: np.ndarray,  # type: ignore[type-arg]
        s_step: np.ndarray,  # type: ignore[type-arg]
    ) -> tuple[Any, ...]:
        n = la1.shape[0]
        o_az = np.empty(n, dtype=np.float64)
        o_s = np.empty(n, dtype=np.float64)
        o_d = np.empty(n, dtype=np.float64)
        o_a = np.empty(n, dtype=np.float64)
        o_la = np.empty(n, dtype=np.float64)
        o_lo = np.empty(n, dtype=np.float64)
        p_az = np.empty(n, dtype=np.float64)
        p_s = np.empty(n, dtype=np.float64)
        p_a = np.empty(n, dtype=np.float64)
        p_d = np.empty(n, dtype=np.float64)
        p_la = np.empty(n, dtype=np.float64)
        p_lo = np.empty(n, dtype=np.float64)
        for i in range(n):
            az, dist = dnb.rhumb_inverse_scalar(la1[i], lo1[i], la2[i], lo2[i])
            o_az[i] = az
            o_s[i] = dist
            o_d[i] = dnb.rhumb_distance_scalar(la1[i], lo1[i], la2[i], lo2[i])
            o_a[i] = dnb.rhumb_azimuth_scalar(la1[i], lo1[i], la2[i], lo2[i])
            dla, dlo = dnb.rhumb_direct_scalar(la1[i], lo1[i], az, s_step[i])
            o_la[i] = dla
            o_lo[i] = dlo

            st1 = dnb.pack_rhumb_point(la1[i], lo1[i])
            st2 = dnb.pack_rhumb_point(la2[i], lo2[i])
            iaz, idist = dnb.rhumb_point_inverse_packed(st1, st2)
            p_az[i] = iaz
            p_s[i] = idist
            p_a[i] = dnb.rhumb_point_azimuth_packed(st1, st2)
            p_d[i] = dnb.rhumb_point_distance_packed(st1, st2)

            lst = dnb.pack_rhumb_line(la1[i], lo1[i], az)
            lla, llo = dnb.rhumb_line_position_packed(s_step[i], lst)
            p_la[i] = lla
            p_lo[i] = llo
        return o_az, o_s, o_d, o_a, o_la, o_lo, p_az, p_s, p_a, p_d, p_la, p_lo

    @numba.njit(fastmath=False, parallel=True)
    def _eval_parallel(
        la1: np.ndarray,  # type: ignore[type-arg]
        lo1: np.ndarray,  # type: ignore[type-arg]
        la2: np.ndarray,  # type: ignore[type-arg]
        lo2: np.ndarray,  # type: ignore[type-arg]
    ) -> tuple[np.ndarray, np.ndarray]:  # type: ignore[type-arg]
        n = la1.shape[0]
        o_az = np.empty(n, dtype=np.float64)
        o_s = np.empty(n, dtype=np.float64)
        for i in numba.prange(n):
            st1 = dnb.pack_rhumb_point(la1[i], lo1[i])
            st2 = dnb.pack_rhumb_point(la2[i], lo2[i])
            o_az[i] = dnb.rhumb_point_azimuth_packed(st1, st2)
            o_s[i] = dnb.rhumb_point_distance_packed(st1, st2)
        return o_az, o_s

    rng = np.random.default_rng(20261210)
    n = 128
    la1 = np.concatenate([[90.0, -90.0, 36.0, 36.0, 95.0], rng.uniform(-85.0, 85.0, n - 5)])
    lo1 = np.concatenate([[10.0, 1e308, -76.0, -76.0, 0.0], rng.uniform(-180.0, 180.0, n - 5)])
    la2 = np.concatenate([[0.0, 90.0, 50.0, 36.0, 10.0], rng.uniform(-85.0, 85.0, n - 5)])
    lo2 = np.concatenate([[20.0, -50.0, -76.0, -5.0, 20.0], rng.uniform(-180.0, 180.0, n - 5)])
    s_step = np.concatenate([[0.0, 1e5, 2e5, 3e5, 1e4], rng.uniform(100.0, 5e5, n - 5)])

    with dromic.rhumb_backend("numba", parallel=False):
        ref_az, ref_s = dromic.rhumb_inverse(la1, lo1, la2, lo2)
        ref_d = dromic.rhumb_distance(la1, lo1, la2, lo2)
        ref_a = dromic.rhumb_azimuth(la1, lo1, la2, lo2)
        ref_la, ref_lo = dromic.rhumb_direct(la1, lo1, ref_az, s_step)

    o_az, o_s, o_d, o_a, o_la, o_lo, p_az, p_s, p_a, p_d, p_la, p_lo = _eval_serial(
        la1, lo1, la2, lo2, s_step
    )
    pr_az, pr_s = _eval_parallel(la1, lo1, la2, lo2)

    np.testing.assert_array_equal(o_az, ref_az)
    np.testing.assert_array_equal(o_s, ref_s)
    np.testing.assert_array_equal(o_d, ref_d)
    np.testing.assert_array_equal(o_a, ref_a)
    np.testing.assert_array_equal(o_la, ref_la)
    np.testing.assert_array_equal(o_lo, ref_lo)
    np.testing.assert_array_equal(p_az, ref_az)
    np.testing.assert_array_equal(p_s, ref_s)
    np.testing.assert_array_equal(p_a, ref_az)
    np.testing.assert_array_equal(p_d, ref_s)
    np.testing.assert_array_equal(p_la, ref_la)
    np.testing.assert_array_equal(p_lo, ref_lo)
    np.testing.assert_array_equal(pr_az, ref_az)
    np.testing.assert_array_equal(pr_s, ref_s)


def test_rhumb_point_azimuth_to_numba_parity() -> None:
    """`RhumbPoint.azimuth_to` accelerates via packed Numba with exact parity."""
    from dromic import RhumbPoint, rhumb_backend

    pts = [
        RhumbPoint(36.85, -76.29),
        RhumbPoint(50.11, -76.29),  # meridional
        RhumbPoint(36.85, -5.53),  # zonal
        RhumbPoint(90.0, 15.0),  # north pole
        RhumbPoint(-90.0, -170.0),  # south pole
        RhumbPoint(10.0, 1e308),  # extreme lon
        RhumbPoint(95.0, 0.0),  # invalid
    ]
    for p1 in pts:
        for p2 in pts:
            with rhumb_backend("numpy"):
                az_np = p1.azimuth_to(p2)
            with rhumb_backend("numba"):
                az_nb = p1.azimuth_to(p2)
                az_inv, _ = p1.inverse_to(p2)
            assert type(az_nb) is float
            if math.isnan(az_np):
                assert math.isnan(az_nb) and math.isnan(az_inv)
            else:
                assert abs(math.remainder(az_nb - az_np, 360.0)) <= 1e-12
                assert az_nb == az_inv
