"""Tests for RhumbLine, GeodesicLine, RhumbPoint, and optimized geodesic scalar/batch paths."""

from __future__ import annotations

import math
import pickle
import warnings
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
from pygeodesy.rhumb.aux_ import RhumbAux  # type: ignore[import-untyped]
from tests._exact_wgs84_oracle import surface_error_m

from dromic import (
    get_geodesic_backend,
    get_numba_parallel,
    get_rhumb_backend,
    rhumb_direct,
    rhumb_inverse,
    set_geodesic_backend,
    set_rhumb_backend,
)
from dromic._constants import WGS84_RQ
from dromic._geodesic import (
    geodesic_direct,
    geodesic_direct_scalar,
    geodesic_inverse,
    geodesic_inverse_scalar,
)
from dromic._lines import (
    _EMPTY_LINES_BUNDLE,
    GeodesicLine,
    RhumbLine,
    RhumbPoint,
    _LinesBundle,
    _set_lines_bundle,
    _set_lines_context_getter,
)
from dromic._math import ang_diff
from dromic._rhumb_scalar import rhumb_inverse_scalar_math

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


def _assert_ulp_close(got: object, ref: object, max_ulp: int, label: str = "") -> None:
    g_arr = np.asarray(got, dtype=np.float64)
    r_arr = np.asarray(ref, dtype=np.float64)
    assert g_arr.shape == r_arr.shape, f"{label}: shape mismatch {g_arr.shape} vs {r_arr.shape}"
    assert np.array_equal(np.isnan(g_arr), np.isnan(r_arr)), f"{label}: NaN mask mismatch"
    fin = ~np.isnan(r_arr)
    if not np.any(fin):
        return
    gf = g_arr[fin]
    rf = r_arr[fin]
    zeros = rf == 0.0
    if np.any(zeros):
        assert np.all(~np.signbit(gf[zeros])), f"{label}: non-canonical -0.0"
    if max_ulp == 0:
        np.testing.assert_array_equal(gf, rf)
        return
    gu = gf.view(np.uint64)
    ru = rf.view(np.uint64)
    sign_bit = np.uint64(1 << 63)
    go = np.where((gu & sign_bit) != 0, ~gu, gu ^ sign_bit)
    ro = np.where((ru & sign_bit) != 0, ~ru, ru ^ sign_bit)
    ulps = np.where(go >= ro, go - ro, ro - go)
    worst = int(np.max(ulps))
    assert worst <= max_ulp, f"{label}: worst ULP {worst} > {max_ulp}"


def _assert_surface_close(
    got_lat: object, got_lon: object, ref_lat: object, ref_lon: object, tol_m: float, label: str
) -> None:
    gla = np.asarray(got_lat, dtype=np.float64).ravel()
    glo = np.asarray(got_lon, dtype=np.float64).ravel()
    rla = np.asarray(ref_lat, dtype=np.float64).ravel()
    rlo = np.asarray(ref_lon, dtype=np.float64).ravel()
    fin = np.isfinite(gla) & np.isfinite(glo) & np.isfinite(rla) & np.isfinite(rlo)
    if not np.any(fin):
        return
    errs = surface_error_m(gla[fin], glo[fin], rla[fin], rlo[fin])
    worst_m = float(np.max(errs))
    assert worst_m <= tol_m, f"{label}: worst surface diff {worst_m:.3e} m > {tol_m:.3e} m"


def _assert_rhumb_direct_close(
    got_lat: object, got_lon: object, ref_lat: object, ref_lon: object, label: str
) -> None:
    gla = np.asarray(got_lat, dtype=np.float64)
    glo = np.asarray(got_lon, dtype=np.float64)
    rla = np.asarray(ref_lat, dtype=np.float64)
    rlo = np.asarray(ref_lon, dtype=np.float64)
    assert gla.shape == rla.shape and glo.shape == rlo.shape, f"{label}: shape mismatch"
    assert np.array_equal(np.isnan(gla), np.isnan(rla)), f"{label}: lat NaN mask mismatch"
    assert np.array_equal(np.isnan(glo), np.isnan(rlo)), f"{label}: lon NaN mask mismatch"
    fin_la = np.isfinite(rla)
    if np.any(fin_la):
        z_la = rla[fin_la] == 0.0
        if np.any(z_la):
            assert np.all(~np.signbit(gla[fin_la][z_la])), f"{label}: non-canonical -0.0 lat"
        assert float(np.max(np.abs(gla[fin_la] - rla[fin_la]))) <= 1e-12, f"{label}: lat diff"
    fin_lo = np.isfinite(rlo)
    if np.any(fin_lo):
        z_lo = rlo[fin_lo] == 0.0
        if np.any(z_lo):
            assert np.all(~np.signbit(glo[fin_lo][z_lo])), f"{label}: non-canonical -0.0 lon"
    _assert_surface_close(gla, glo, rla, rlo, 2.5e-8, label)


def _assert_rhumb_inv_close(
    got_az: object, got_s: object, ref_az: object, ref_s: object, label: str
) -> None:
    ga = np.asarray(got_az, dtype=np.float64)
    gs = np.asarray(got_s, dtype=np.float64)
    ra = np.asarray(ref_az, dtype=np.float64)
    rs = np.asarray(ref_s, dtype=np.float64)
    assert ga.shape == ra.shape and gs.shape == rs.shape, f"{label}: shape mismatch"
    assert np.array_equal(np.isnan(ga), np.isnan(ra)), f"{label}: azi NaN mask mismatch"
    assert np.array_equal(np.isnan(gs), np.isnan(rs)), f"{label}: s12 NaN mask mismatch"
    fin_a = np.isfinite(ra)
    if np.any(fin_a):
        z_a = ra[fin_a] == 0.0
        if np.any(z_a):
            assert np.all(~np.signbit(ga[fin_a][z_a])), f"{label}: non-canonical -0.0 azi"
        assert float(np.max(np.abs(ang_diff(ga[fin_a], ra[fin_a])))) <= 1e-12, f"{label}: azi diff"
    fin_s = np.isfinite(rs)
    if np.any(fin_s):
        z_s = rs[fin_s] == 0.0
        if np.any(z_s):
            assert np.all(~np.signbit(gs[fin_s][z_s])), f"{label}: non-canonical -0.0 s12"
        assert float(np.max(np.abs(gs[fin_s] - rs[fin_s]))) <= 2.5e-8, f"{label}: s12 diff"


# ---------------------------------------------------------------------------
# Geodesic scalar fast paths, native float returns & read-only batch buffers
# ---------------------------------------------------------------------------


def test_geodesic_scalar_native_float_returns_and_types() -> None:
    """Scalar geodesic entrypoints return native Python float across all scalar input types."""
    inv_inputs: list[tuple[Any, Any, Any, Any]] = [
        (37.5, -122.4, 51.5, -0.1),
        (10, 20, 30, 40),
        (np.float64(37.5), np.float32(-122.4), np.int64(51), np.int32(0)),
        (np.array(37.5), np.array(-122.4), np.array(51.5), np.array(-0.1)),
        (37.5, np.array(-122.4), np.float64(51.5), 0),
    ]
    for a, b, c, d in inv_inputs:
        az1, az2, s12 = geodesic_inverse(a, b, c, d)
        assert type(az1) is float and type(az2) is float and type(s12) is float
        ref = geodesic_inverse_scalar(float(a), float(b), float(c), float(d))
        assert type(ref[0]) is float and type(ref[1]) is float and type(ref[2]) is float
        assert (az1, az2, s12) == ref

    dir_inputs: list[tuple[Any, Any, Any, Any]] = [
        (37.5, -122.4, 42.5, 500_000.0),
        (10, 20, 45, 10000),
        (np.float64(37.5), np.float32(-122.4), np.int64(42), np.float64(500_000.0)),
        (np.array(37.5), np.array(-122.4), np.array(42.5), np.array(500_000.0)),
    ]
    for a, b, c, d in dir_inputs:
        la2, lo2, az2 = geodesic_direct(a, b, c, d)
        assert type(la2) is float and type(lo2) is float and type(az2) is float
        ref = geodesic_direct_scalar(float(a), float(b), float(c), float(d))
        assert type(ref[0]) is float and type(ref[1]) is float and type(ref[2]) is float
        assert (la2, lo2, az2) == ref


def test_geodesic_scalar_edge_cases_and_invalid_domain() -> None:
    """Scalar geodesic helpers handle poles, antimeridian, ±1e308, -0.0, and invalid domains."""
    for c in [
        (95.0, 0.0, 10.0, 10.0),
        (-90.1, 0.0, 10.0, 10.0),
        (math.nan, 0.0, 10.0, 10.0),
        (10.0, math.inf, 20.0, 10.0),
        (10.0, 0.0, 20.0, -math.inf),
    ]:
        r_i = geodesic_inverse_scalar(*c)
        assert all(type(x) is float and math.isnan(x) for x in r_i)
        r_d = geodesic_direct_scalar(*c)
        assert all(type(x) is float and math.isnan(x) for x in r_d)

    # Canonical +0.0 and boundary wrap
    az1, az2, dist = geodesic_inverse_scalar(0.0, 0.0, 0.0, -180.0)
    assert az1 == 0.0 and math.copysign(1.0, az1) == 1.0
    assert az2 == 180.0 and dist > 2.0e7

    la2, lo2, daz2 = geodesic_direct_scalar(37.5, 180.0, -1e-17, 0.0)
    assert la2 == 37.5 and lo2 == -180.0
    assert daz2 == 0.0 and math.copysign(1.0, daz2) == 1.0

    # Extreme finite ±1e308 longitudes must stay finite without overflow
    az1_e, az2_e, s_e = geodesic_inverse_scalar(10.0, 1e308, 20.0, -1e308)
    assert math.isfinite(az1_e) and math.isfinite(az2_e) and math.isfinite(s_e)


def test_geodesic_batch_readonly_noncontiguous_and_non_mutation() -> None:
    """Batch geodesic handles read-only C-contiguous, Fortran/strided views without mutating."""
    rng = np.random.default_rng(20260407)
    n = 128
    la1 = rng.uniform(-85.0, 85.0, n)
    lo1 = rng.uniform(-180.0, 180.0, n)
    la2 = rng.uniform(-85.0, 85.0, n)
    lo2 = rng.uniform(-180.0, 180.0, n)
    az = rng.uniform(0.0, 360.0, n)
    s12 = rng.uniform(100.0, 2_000_000.0, n)

    # Mark ALL arrays read-only (catches pyproj PyBuffWriteManager BufferError on 4th arg)
    ro_la1 = la1.copy()
    ro_lo1 = lo1.copy()
    ro_la2 = la2.copy()
    ro_lo2 = lo2.copy()
    ro_az = az.copy()
    ro_s12 = s12.copy()
    for arr in (ro_la1, ro_lo1, ro_la2, ro_lo2, ro_az, ro_s12):
        arr.setflags(write=False)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got_inv = geodesic_inverse(ro_la1, ro_lo1, ro_la2, ro_lo2)
        got_dir = geodesic_direct(ro_la1, ro_lo1, ro_az, ro_s12)

    # Verify exact match with mutable inputs and non-mutation of mutable inputs
    la1_snap, lo1_snap, la2_snap, lo2_snap = la1.copy(), lo1.copy(), la2.copy(), lo2.copy()
    az_snap, s12_snap = az.copy(), s12.copy()
    mut_inv = geodesic_inverse(la1, lo1, la2, lo2)
    mut_dir = geodesic_direct(la1, lo1, az, s12)
    for k in range(3):
        _assert_ulp_close(got_inv[k], mut_inv[k], 0, f"ro_inv[{k}]")
        _assert_ulp_close(got_dir[k], mut_dir[k], 0, f"ro_dir[{k}]")
    for snap, cur in [
        (la1_snap, la1),
        (lo1_snap, lo1),
        (la2_snap, la2),
        (lo2_snap, lo2),
        (az_snap, az),
        (s12_snap, s12),
    ]:
        np.testing.assert_array_equal(snap, cur)

    # Non-contiguous slice, 1-element (1,), (1, 1), Fortran-order 2-D, and mixed ±1e308/NaN
    s_inv = geodesic_inverse(la1[::2], lo1[::2], la2[::2], lo2[::2])
    for k in range(3):
        _assert_ulp_close(s_inv[k], mut_inv[k][::2], 0, f"strided_inv[{k}]")

    for sh in [(1,), (1, 1)]:
        a1, a2, d = geodesic_inverse(
            np.full(sh, 37.5), np.full(sh, -122.4), np.full(sh, 51.5), np.full(sh, -0.1)
        )
        assert a1.shape == sh and a2.shape == sh and d.shape == sh
        ref_sc = geodesic_inverse_scalar(37.5, -122.4, 51.5, -0.1)
        assert abs(float(a1.flat[0]) - ref_sc[0]) <= 1e-13
        assert abs(float(a2.flat[0]) - ref_sc[1]) <= 1e-13
        assert abs(float(d.flat[0]) - ref_sc[2]) <= 1e-8

    f_la1 = np.asfortranarray(la1.reshape(16, 8))
    f_lo1 = np.asfortranarray(lo1.reshape(16, 8))
    f_la2 = np.asfortranarray(la2.reshape(16, 8))
    f_lo2 = np.asfortranarray(lo2.reshape(16, 8))
    f_res = geodesic_inverse(f_la1, f_lo1, f_la2, f_lo2)
    for k in range(3):
        assert f_res[k].shape == (16, 8)
        _assert_ulp_close(f_res[k], mut_inv[k].reshape(16, 8), 0, f"fortran[{k}]")

    mix_la1 = np.array([10.0, 91.0, np.nan, 10.0], dtype=np.float64)
    mix_lo1 = np.array([1e308, 0.0, 0.0, -1e308], dtype=np.float64)
    mix_la2 = np.array([20.0, 20.0, 20.0, 20.0], dtype=np.float64)
    mix_lo2 = np.array([1e308, 0.0, 0.0, 1e308], dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ma1, ma2, ms = geodesic_inverse(mix_la1, mix_lo1, mix_la2, mix_lo2)
    assert np.isfinite(ma1[0]) and np.isfinite(ms[0])
    assert np.isnan(ma1[1]) and np.isnan(ma2[1]) and np.isnan(ms[1])
    assert np.isnan(ma1[2]) and np.isnan(ma2[2]) and np.isnan(ms[2])
    assert np.isfinite(ma1[3]) and np.isfinite(ms[3])


# ---------------------------------------------------------------------------
# RhumbLine
# ---------------------------------------------------------------------------


def test_rhumb_line_properties_scalar_array_and_edges() -> None:
    """RhumbLine matches rhumb_direct across scalar, small/large/tiled arrays, and edge cases."""
    quarter_meridian = 0.5 * math.pi * WGS84_RQ
    rl = RhumbLine(37.5, -122.4, 42.5)
    assert rl.lat1 == 37.5 and rl.lon1 == -122.4 and rl.azi == 42.5

    # Native float scalar return
    la_s, lo_s = rl.position(500_000.0)
    assert type(la_s) is float and type(lo_s) is float
    la_ps, lo_ps = rl.position_scalar(500_000.0)
    assert type(la_ps) is float and type(lo_ps) is float
    assert (la_s, lo_s) == (la_ps, lo_ps)

    # 0-D ndarray & int scalar inputs return native float
    res_0d: tuple[Any, Any] = rl.position(np.array(500_000.0))
    assert type(res_0d[0]) is float and type(res_0d[1]) is float
    assert res_0d == (la_s, lo_s)

    # Empty array preserves shape and dtype
    empty = np.empty((0, 2), dtype=np.float64)
    ela, elo = rl.position(empty)
    assert ela.shape == (0, 2) and elo.shape == (0, 2) and ela.dtype == np.float64

    # Comprehensive edge cases across scalar, small array (<=48), and large array (>48)
    line_cases = [
        (37.5, -122.4, 42.5),
        (0.0, 175.0, 90.0),
        (45.0, 10.0, 270.0),
        (10.0, -75.0, 0.0),
        (0.0, -120.0, 180.0),
        (0.0, 0.0, 60.0),
        (90.0, 25.0, 180.0),
        (90.0, 25.0, 135.0),
        (90.0, 25.0, 90.0),
        (90.0, 25.0, 0.0),
        (-90.0, -10.0, 0.0),
        (89.9999999989, -46.23, 188.84248021878156),
        (37.5, 180.0, 123.456),
        (-0.0, -0.0, 90.0),
        (95.0, 0.0, 45.0),
        (10.0, math.nan, 45.0),
        (10.0, 0.0, math.inf),
    ]
    dists = np.array(
        [
            0.0,
            -0.0,
            1e-6,
            100.0,
            500_000.0,
            -450_000.0,
            quarter_meridian,
            quarter_meridian / math.cos(math.radians(60.0)),
            2.5e7,
            -2.5e7,
            math.nan,
            math.inf,
        ],
        dtype=np.float64,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for la, lo, az in line_cases:
            line = RhumbLine(la, lo, az)
            # Small-array path (12 <= 48)
            got_la, got_lo = line.position(dists)
            ref_la, ref_lo = rhumb_direct(la, lo, az, dists)
            _assert_rhumb_direct_close(
                got_la, got_lo, ref_la, ref_lo, f"RhumbLine small ({la},{lo},{az})"
            )

            # Vectorized path (120 > 48)
            big_d = np.tile(dists, 10)
            b_la, b_lo = line.position(big_d)
            rb_la, rb_lo = rhumb_direct(la, lo, az, big_d)
            _assert_rhumb_direct_close(b_la, b_lo, rb_la, rb_lo, f"RhumbLine vec ({la},{lo},{az})")

            # Scalar path
            for d in dists:
                sla, slo = line.position(float(d))
                pla, plo = line.position_scalar(float(d))
                assert type(sla) is float and type(slo) is float
                if math.isnan(pla):
                    assert math.isnan(sla)
                else:
                    assert sla == pla
                if math.isnan(plo):
                    assert math.isnan(slo)
                else:
                    assert slo == plo
                rla, rlo = rhumb_direct(la, lo, az, float(d))
                _assert_rhumb_direct_close(
                    sla, slo, rla, rlo, f"RhumbLine scalar ({la},{lo},{az},{d})"
                )

    # Multi-chunk tiled path (> 2,048 elements) and 2-D shape preservation
    d_tiled = np.linspace(-1_000_000.0, 2_000_000.0, 5_000).reshape(50, 100)
    t_la, t_lo = rl.position(d_tiled)
    rt_la, rt_lo = rhumb_direct(37.5, -122.4, 42.5, d_tiled)
    assert t_la.shape == (50, 100) and t_lo.shape == (50, 100)
    _assert_rhumb_direct_close(t_la, t_lo, rt_la, rt_lo, "RhumbLine tiled 2D")


# ---------------------------------------------------------------------------
# GeodesicLine
# ---------------------------------------------------------------------------


def test_geodesic_line_position_and_sample_uniform() -> None:
    """GeodesicLine.position and sample_uniform match geodesic_direct across all modes."""
    gl = GeodesicLine(37.5, -122.4, 42.5)
    assert gl.lat1 == 37.5 and gl.lon1 == -122.4 and gl.azi1 == 42.5

    # Scalar native float parity
    la_s, lo_s, az_s = gl.position(500_000.0)
    assert type(la_s) is float and type(lo_s) is float and type(az_s) is float
    assert (la_s, lo_s, az_s) == gl.position_scalar(500_000.0)
    assert (la_s, lo_s, az_s) == geodesic_direct_scalar(37.5, -122.4, 42.5, 500_000.0)

    res_gl_0d: tuple[Any, Any, Any] = gl.position(np.array(500_000.0))
    assert (
        type(res_gl_0d[0]) is float and type(res_gl_0d[1]) is float and type(res_gl_0d[2]) is float
    )
    assert res_gl_0d == (la_s, lo_s, az_s)

    # Array position
    ds_arr = np.array([0.0, 10_000.0, -50_000.0, 1_500_000.0, np.nan], dtype=np.float64)
    p_la, p_lo, p_az = gl.position(ds_arr)
    r_la, r_lo, r_az = geodesic_direct(37.5, -122.4, 42.5, ds_arr)
    # Under Rust v0.8.0 (n >= 2), GeodesicLine.position uses libm scalar while
    # geodesic_direct uses 0.58-ULP Remez SIMD (observed <= 3 ULP).
    ulp_pos = 8 if get_geodesic_backend() == "rust" else 0
    _assert_ulp_close(p_la, r_la, ulp_pos, "GeodesicLine.position arr lat")
    _assert_ulp_close(p_lo, r_lo, ulp_pos, "GeodesicLine.position arr lon")
    _assert_ulp_close(p_az, r_az, ulp_pos, "GeodesicLine.position arr az")

    # sample_uniform: include_start=False and True, small (<=32) and large (>32), neg del_s
    for include_start in (False, True):
        for n_points in (1, 10, 64):
            for del_s in (50_000.0, -25_000.0):
                u_la, u_lo = gl.sample_uniform(n_points, del_s, include_start=include_start)
                assert u_la.shape == (n_points,) and u_lo.shape == (n_points,)
                assert u_la.dtype == np.float64 and u_lo.dtype == np.float64
                idx = np.arange(
                    0 if include_start else 1,
                    n_points if include_start else n_points + 1,
                    dtype=np.float64,
                )
                exp_la, exp_lo, _ = geodesic_direct(37.5, -122.4, 42.5, idx * del_s)
                # Under Rust with n_points >= 2, GeodesicLine uses libm scalar while
                # geodesic_direct uses 0.58-ULP Remez SIMD (observed <= 3 ULP).
                ulp_lim = 1 if (get_geodesic_backend() == "pyproj" or n_points == 1) else 8
                _assert_ulp_close(
                    u_la, exp_la, ulp_lim, f"sample_uniform lat inc={include_start} n={n_points}"
                )
                _assert_ulp_close(
                    u_lo, exp_lo, ulp_lim, f"sample_uniform lon inc={include_start} n={n_points}"
                )

    # n_points == 0 -> empty (0,) float64 arrays
    e_la, e_lo = gl.sample_uniform(0, 1000.0)
    assert e_la.shape == (0,) and e_lo.shape == (0,) and e_la.dtype == np.float64

    # n_points < 0 -> ValueError
    with pytest.raises(ValueError, match="n_points"):
        gl.sample_uniform(-1, 1000.0)

    # del_s == 0.0 -> exact start point repeated, normalized to [-180, 180) and +0.0
    gl_wrap = GeodesicLine(-0.0, 180.0, 45.0)
    z_la, z_lo = gl_wrap.sample_uniform(4, 0.0, include_start=True)
    np.testing.assert_array_equal(z_la, np.zeros(4))
    assert np.all(~np.signbit(z_la))
    np.testing.assert_array_equal(z_lo, np.full(4, -180.0))

    # Invalid del_s -> (NaN, NaN) of shape (n_points,)
    for bad_ds in (math.nan, math.inf, -math.inf):
        b_la, b_lo = gl.sample_uniform(5, bad_ds)
        assert b_la.shape == (5,) and np.all(np.isnan(b_la)) and np.all(np.isnan(b_lo))

    # Invalid start / azi1 -> NaN on position and sample_uniform
    for bad_gl in [
        GeodesicLine(95.0, 0.0, 45.0),
        GeodesicLine(10.0, math.nan, 45.0),
        GeodesicLine(10.0, 0.0, math.inf),
    ]:
        s_res = bad_gl.position(1000.0)
        assert all(type(x) is float and math.isnan(x) for x in s_res)
        a_res = bad_gl.position(np.array([100.0, 200.0]))
        assert all(arr.shape == (2,) and np.all(np.isnan(arr)) for arr in a_res)
        u_la, u_lo = bad_gl.sample_uniform(3, 1000.0)
        assert u_la.shape == (3,) and np.all(np.isnan(u_la)) and np.all(np.isnan(u_lo))


# ---------------------------------------------------------------------------
# RhumbPoint
# ---------------------------------------------------------------------------


def test_rhumb_point_inverse_distance_azimuth_and_edges() -> None:
    """RhumbPoint matches rhumb_inverse across poles, zonal, antimeridian, ±1e308, and NaN."""
    p = RhumbPoint(37.5, -122.4)
    q = RhumbPoint(51.5, -0.1)
    assert p.lat == 37.5 and p.lon == -122.4

    azi, s12 = p.inverse_to(q)
    dist = p.distance_to(q)
    az_only = p.azimuth_to(q)
    assert type(azi) is float and type(s12) is float
    assert type(dist) is float and type(az_only) is float
    assert dist == s12 and az_only == azi

    edge_coords = [
        (0.0, 0.0),
        (-0.0, -0.0),
        (0.0, 180.0),
        (0.0, -180.0),
        (10.0, 179.9),
        (10.0, -179.9),
        (42.3, -70.5),
        (42.3 + 1e-15, -65.2),
        (42.3, -65.2),
        (90.0, 10.0),
        (90.0, 90.0),
        (-90.0, -50.0),
        (89.9999999989, -46.23),
        (89.82028998, 144.908688),
        (10.0, 540.0),
        (20.0, -540.0),
        (95.0, 0.0),
        (-90.1, 0.0),
        (math.nan, 0.0),
        (10.0, math.inf),
        (10.0, -math.inf),
    ]
    pts = [RhumbPoint(la, lo) for la, lo in edge_coords]
    for p1 in pts:
        for p2 in pts:
            ga, gs = p1.inverse_to(p2)
            gd = p1.distance_to(p2)
            gaz = p1.azimuth_to(p2)
            assert type(ga) is float and type(gs) is float
            assert type(gd) is float and type(gaz) is float
            ra, rs = rhumb_inverse(p1.lat, p1.lon, p2.lat, p2.lon)
            _assert_rhumb_inv_close(
                ga, gs, ra, rs, f"RhumbPoint.inverse_to {p1.lat, p1.lon}->{p2.lat, p2.lon}"
            )
            _assert_rhumb_inv_close(
                gaz, gd, ra, rs, f"RhumbPoint.dist/azi {p1.lat, p1.lon}->{p2.lat, p2.lon}"
            )

    # Extreme finite ±1e308 longitudes match GeographicLib / PyGeodesy RhumbAux(exact=True)
    oracle = RhumbAux(exact=True)
    for la1, lo1, la2, lo2 in [
        (0.0, 0.0, 10.0, 1e308),
        (10.0, 1e308, 20.0, -1e308),
        (10.0, -1e308, 20.0, 1e308),
        (10.0, 1e308, 10.0, 1e308),
    ]:
        pa, pb = RhumbPoint(la1, lo1), RhumbPoint(la2, lo2)
        ga, gs = pa.inverse_to(pb)
        gd = pa.distance_to(pb)
        gaz = pa.azimuth_to(pb)
        assert math.isfinite(ga) and math.isfinite(gs) and gd == gs and gaz == ga
        ref = oracle.Inverse(la1, lo1, la2, lo2)
        ref_az = float(ref.azi12) % 360.0
        if ref_az >= 360.0:
            ref_az = 0.0
        assert abs(gs - float(ref.s12)) <= 1e-8
        if gs > 0.0:
            assert abs(((ga - ref_az + 180.0) % 360.0) - 180.0) <= 1e-9

    # Stratified 2,000 random edge checks vs rhumb_inverse
    rng = np.random.default_rng(20260408)
    n_nodes = 500
    n_edges = 2_000
    lats = rng.uniform(-89.99, 89.99, n_nodes)
    lons = rng.uniform(-180.0, 180.0, n_nodes)
    nodes = [RhumbPoint(float(la), float(lo)) for la, lo in zip(lats, lons, strict=True)]
    us = rng.integers(0, n_nodes, size=n_edges)
    vs = rng.integers(0, n_nodes, size=n_edges)
    ref_az_arr, ref_s_arr = rhumb_inverse(lats[us], lons[us], lats[vs], lons[vs])
    got_az = np.empty(n_edges, dtype=np.float64)
    got_s = np.empty(n_edges, dtype=np.float64)
    got_d = np.empty(n_edges, dtype=np.float64)
    got_a = np.empty(n_edges, dtype=np.float64)
    for i in range(n_edges):
        u_pt = nodes[int(us[i])]
        v_pt = nodes[int(vs[i])]
        got_az[i], got_s[i] = u_pt.inverse_to(v_pt)
        got_d[i] = u_pt.distance_to(v_pt)
        got_a[i] = u_pt.azimuth_to(v_pt)
    _assert_rhumb_inv_close(got_az, got_s, ref_az_arr, ref_s_arr, "RhumbPoint 2k inverse_to")
    _assert_rhumb_inv_close(got_a, got_d, ref_az_arr, ref_s_arr, "RhumbPoint 2k dist/azi")
    _assert_rhumb_inv_close(got_a, got_d, got_az, got_s, "RhumbPoint 2k self-consistency")


def test_rhumb_line_and_point_slot_counts() -> None:
    """RhumbPoint keeps 13 live slots and RhumbLine keeps 21 live slots (incl. lazy `_nb_state`)."""
    assert len(RhumbPoint.__slots__) == 13
    assert "_nb_state" in RhumbPoint.__slots__
    for dead in ("_y_mu", "_x_mu", "_x_chi", "_rem_neg_lon"):
        assert dead not in RhumbPoint.__slots__

    assert len(RhumbLine.__slots__) == 21
    assert "_nb_state" in RhumbLine.__slots__
    for dead in ("_x_chi1", "_x_phi1", "_y_phi1"):
        assert dead not in RhumbLine.__slots__


def test_lines_numba_hook_dispatch_contract() -> None:
    """_set_lines_bundle dispatches exact positional/keyword args and guards invalid pts."""
    calls: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}

    def rec_line_sc(*args: Any) -> tuple[float, float]:
        calls["line_sc"] = (args, {})
        return 12.0, -34.0

    def rec_line_arr(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
        calls["line_arr"] = (args, kwargs)
        n = args[0].shape
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)

    def rec_pt_inv(*args: Any) -> tuple[float, float]:
        calls["pt_inv"] = (args, {})
        return 45.0, 1000.0

    def rec_pt_dist(*args: Any) -> float:
        calls["pt_dist"] = (args, {})
        return 1000.0

    def rec_pt_azi(*args: Any) -> float:
        calls["pt_azi"] = (args, {})
        return 45.0

    rl = RhumbLine(37.5, -122.4, 42.5)
    p1 = RhumbPoint(37.5, -122.4)
    p2 = RhumbPoint(51.5, -0.1)
    p_bad = RhumbPoint(95.0, 0.0)
    f32 = np.array([100.0, 200.0], dtype=np.float32)

    try:
        _set_lines_bundle(
            _LinesBundle(
                rec_line_sc,
                rec_line_arr,
                rec_pt_inv,
                rec_pt_dist,
                rec_pt_azi,
                None,
                None,
                None,
                None,
                None,
                None,
                False,
                1_024,
            )
        )
        assert rl.position_scalar(500.0) == (12.0, -34.0)
        assert len(calls["line_sc"][0]) == 2
        assert calls["line_sc"][0][0] == 500.0
        st_line = calls["line_sc"][0][1]
        assert isinstance(st_line, np.ndarray) and st_line.shape == (17,)
        assert st_line.dtype == np.float64 and not st_line.flags.writeable

        rl.position(f32)
        assert len(calls["line_arr"][0]) == 2
        assert calls["line_arr"][0][0] is f32  # float32 passed directly without upfront copy
        assert calls["line_arr"][0][1] is st_line
        assert calls["line_arr"][1] == {"parallel": False, "parallel_threshold": 1_024}

        assert p1.inverse_to(p2) == (45.0, 1000.0)
        assert p1.distance_to(p2) == 1000.0
        assert p1.azimuth_to(p2) == 45.0
        assert len(calls["pt_inv"][0]) == 2 and len(calls["pt_dist"][0]) == 2
        assert len(calls["pt_azi"][0]) == 2
        st_p1, st_p2 = calls["pt_inv"][0]
        assert isinstance(st_p1, np.ndarray) and st_p1.shape == (11,) and not st_p1.flags.writeable
        assert isinstance(st_p2, np.ndarray) and st_p2.shape == (11,) and not st_p2.flags.writeable

        # Pickle round-trip after _nb_state is populated excludes cached state & rebuilds cleanly
        rl_unp = pickle.loads(pickle.dumps(rl))
        assert rl_unp._nb_state is None
        assert rl_unp == rl and rl_unp.position_scalar(500.0) == (12.0, -34.0)
        assert rl_unp._nb_state is not None

        p1_unp = pickle.loads(pickle.dumps(p1))
        assert p1_unp._nb_state is None
        assert p1_unp == p1 and p1_unp.distance_to(p2) == 1000.0
        assert p1_unp._nb_state is not None

        # Invalid point short-circuits to NaN before invoking Numba hook
        calls.clear()
        az_b, s_b = p1.inverse_to(p_bad)
        assert math.isnan(az_b) and math.isnan(s_b) and "pt_inv" not in calls
        assert math.isnan(p1.distance_to(p_bad)) and "pt_dist" not in calls
        assert math.isnan(p1.azimuth_to(p_bad)) and "pt_azi" not in calls
    finally:
        _set_lines_bundle(_EMPTY_LINES_BUNDLE)


def test_rhumb_point_meridional_zonal_polar_grid_parity() -> None:
    """Meridional, zonal, coincident, polar, and 8-neighbor grid edges match 0-ULP."""
    center = RhumbPoint(40.0, -74.0)
    grid8 = [
        RhumbPoint(40.1, -74.0),  # N meridional
        RhumbPoint(39.9, -74.0),  # S meridional
        RhumbPoint(40.0, -73.9),  # E zonal
        RhumbPoint(40.0, -74.1),  # W zonal
        RhumbPoint(40.1, -73.9),  # NE
        RhumbPoint(40.1, -74.1),  # NW
        RhumbPoint(39.9, -73.9),  # SE
        RhumbPoint(39.9, -74.1),  # SW
        RhumbPoint(40.0, -74.0),  # coincident
    ]
    for nb in grid8:
        az_i, s_i = center.inverse_to(nb)
        d_only = center.distance_to(nb)
        az_only = center.azimuth_to(nb)
        ref_az, ref_s = rhumb_inverse_scalar_math(center.lat, center.lon, nb.lat, nb.lon)
        assert az_i == az_only == ref_az
        assert s_i == d_only == ref_s

    special_pairs = [
        (10.0, 0.0, 45.0, -0.0),
        (10.0, -0.0, -45.0, 0.0),
        (10.0, 180.0, 20.0, 180.0),
        (10.0, -180.0, 20.0, -180.0),
        (10.0, 180.0, 20.0, -180.0),
        (10.0, -180.0, 20.0, 180.0),
        (10.0, 540.0, -20.0, 540.0),
        (10.0, 1e308, -20.0, 1e308),
        (90.0, 0.0, 90.0, 90.0),
        (90.0, 0.0, 90.0, -90.0),
        (90.0, 10.0, -90.0, 75.0),
        (30.0, 10.0, 90.0, -40.0),
        (30.0, 10.0, -90.0, -40.0),
    ]
    for la1, lo1, la2, lo2 in special_pairs:
        p1, p2 = RhumbPoint(la1, lo1), RhumbPoint(la2, lo2)
        az_i, s_i = p1.inverse_to(p2)
        d_only = p1.distance_to(p2)
        az_only = p1.azimuth_to(p2)
        ref_az, ref_s = rhumb_inverse_scalar_math(la1, lo1, la2, lo2)
        assert az_i == az_only == ref_az
        assert s_i == d_only == ref_s
        if az_i == 0.0:
            assert math.copysign(1.0, az_i) == 1.0
        if s_i == 0.0:
            assert math.copysign(1.0, s_i) == 1.0


def test_rhumb_line_and_point_numba_backend_parity() -> None:
    """RhumbLine and RhumbPoint match NumPy parity when backend='numba' is active."""
    if not _HAS_NUMBA:
        pytest.skip("numba not installed")

    quarter_meridian = 0.5 * math.pi * WGS84_RQ
    dists = np.array(
        [0.0, -0.0, 100.0, 500_000.0, -450_000.0, quarter_meridian, 2.5e7, math.nan, math.inf],
        dtype=np.float64,
    )
    d_large = np.linspace(-500_000.0, 1_500_000.0, 4_096, dtype=np.float64).reshape(64, 64)
    d_f32 = np.array([0.0, 1_000.0, 250_000.0, -100_000.0], dtype=np.float32)

    lines = [
        RhumbLine(37.5, -122.4, 42.5),
        RhumbLine(0.0, 175.0, 90.0),
        RhumbLine(10.0, -75.0, 0.0),
        RhumbLine(90.0, 25.0, 180.0),
        RhumbLine(10.0, 1e308, 45.0),
        RhumbLine(95.0, 0.0, 45.0),
    ]
    pts = [
        RhumbPoint(37.5, -122.4),
        RhumbPoint(51.5, -0.1),
        RhumbPoint(51.5, -122.4),
        RhumbPoint(37.5, 179.9),
        RhumbPoint(37.5, -179.9),
        RhumbPoint(90.0, 10.0),
        RhumbPoint(-90.0, -50.0),
        RhumbPoint(10.0, 1e308),
        RhumbPoint(95.0, 0.0),
    ]

    set_rhumb_backend("numpy")
    ref_line_sc = [[ln.position_scalar(float(d)) for d in dists] for ln in lines]
    ref_line_arr = [ln.position(dists) for ln in lines]
    ref_line_big = lines[0].position(d_large)
    ref_line_f32 = lines[0].position(d_f32.astype(np.float64))
    ref_pt_inv = [[p1.inverse_to(p2) for p2 in pts] for p1 in pts]
    ref_pt_dist = [[p1.distance_to(p2) for p2 in pts] for p1 in pts]

    try:
        set_rhumb_backend("numba", parallel=True, parallel_threshold=1_024)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for idx, ln in enumerate(lines):
                for j, d in enumerate(dists):
                    gla, glo = ln.position_scalar(float(d))
                    rla, rlo = ref_line_sc[idx][j]
                    assert type(gla) is float and type(glo) is float
                    _assert_rhumb_direct_close(gla, glo, rla, rlo, f"nb line_sc[{idx},{j}]")

                ala, alo = ln.position(dists)
                _assert_rhumb_direct_close(
                    ala, alo, ref_line_arr[idx][0], ref_line_arr[idx][1], f"nb line_arr[{idx}]"
                )

            bla, blo = lines[0].position(d_large)
            assert bla.shape == (64, 64) and blo.shape == (64, 64)
            _assert_rhumb_direct_close(
                bla, blo, ref_line_big[0], ref_line_big[1], "nb line parallel 2D"
            )

            fla, flo = lines[0].position(d_f32)
            assert fla.dtype == np.float64 and flo.dtype == np.float64
            _assert_rhumb_direct_close(
                fla, flo, ref_line_f32[0], ref_line_f32[1], "nb line float32"
            )

            for i, p1 in enumerate(pts):
                for j, p2 in enumerate(pts):
                    gaz, gs = p1.inverse_to(p2)
                    gd = p1.distance_to(p2)
                    assert type(gaz) is float and type(gs) is float and type(gd) is float
                    raz, rs = ref_pt_inv[i][j]
                    _assert_rhumb_inv_close(gaz, gs, raz, rs, f"nb pt_inv[{i},{j}]")
                    _assert_rhumb_inv_close(gaz, gd, raz, ref_pt_dist[i][j], f"nb pt_dist[{i},{j}]")
    finally:
        set_rhumb_backend("numpy")


# ---------------------------------------------------------------------------
# Tier 2: value semantics, pickling, sample_uniform, from_inverse, context getter
# ---------------------------------------------------------------------------


def test_value_semantics_repr_eq_hash_and_signed_zero() -> None:
    """All 3 classes: canonical +0.0 storage, value __eq__/__hash__, NaN != NaN, __repr__."""
    p_neg = RhumbPoint(-0.0, -0.0)
    p_pos = RhumbPoint(0.0, 0.0)
    assert math.copysign(1.0, p_neg.lat) == 1.0 and math.copysign(1.0, p_neg.lon) == 1.0
    assert p_neg == p_pos and hash(p_neg) == hash(p_pos)
    assert RhumbPoint(37.5, -122.4) == RhumbPoint(37.5, -122.4)
    assert RhumbPoint(37.5, -122.4) != RhumbPoint(37.5, -122.5)
    assert len({RhumbPoint(1.0, 2.0), RhumbPoint(1, 2), RhumbPoint(np.float64(1.0), 2.0)}) == 1
    assert {RhumbPoint(1.0, 2.0): "a"}[RhumbPoint(1, 2)] == "a"

    rl_neg = RhumbLine(-0.0, -0.0, -0.0)
    rl_pos = RhumbLine(0.0, 0.0, 0.0)
    for v in (rl_neg.lat1, rl_neg.lon1, rl_neg.azi):
        assert math.copysign(1.0, v) == 1.0
    assert rl_neg == rl_pos and hash(rl_neg) == hash(rl_pos)
    assert RhumbLine(10.0, 20.0, 45.0) != RhumbLine(10.0, 20.0, 46.0)

    gl_neg = GeodesicLine(-0.0, -0.0, -0.0)
    gl_pos = GeodesicLine(0.0, 0.0, 0.0)
    for v in (gl_neg.lat1, gl_neg.lon1, gl_neg.azi1):
        assert math.copysign(1.0, v) == 1.0
    assert gl_neg == gl_pos and hash(gl_neg) == hash(gl_pos)
    assert GeodesicLine(10.0, 20.0, 45.0) != GeodesicLine(10.0, 21.0, 45.0)

    # NaN != NaN (even for the same object), but set membership is identity-safe
    for obj in (RhumbPoint(math.nan, 0.0), RhumbLine(10.0, 0.0, math.nan)):
        assert obj != obj
        assert obj in {obj}
    assert RhumbPoint(math.nan, 0.0) != RhumbPoint(math.nan, 0.0)
    assert GeodesicLine(math.nan, 0.0, 0.0) != GeodesicLine(math.nan, 0.0, 0.0)

    # Foreign types return NotImplemented; cross-class comparisons are never equal
    assert RhumbPoint(1.0, 2.0).__eq__((1.0, 2.0)) is NotImplemented
    assert RhumbLine(1.0, 2.0, 3.0).__eq__(GeodesicLine(1.0, 2.0, 3.0)) is NotImplemented
    assert GeodesicLine(1.0, 2.0, 3.0).__eq__("x") is NotImplemented
    assert RhumbPoint(1.0, 2.0) != (1.0, 2.0)
    assert RhumbLine(1.0, 2.0, 3.0) != GeodesicLine(1.0, 2.0, 3.0)

    # __repr__ is informative and eval-round-trips for finite values
    ns: dict[str, Any] = {
        "RhumbPoint": RhumbPoint,
        "RhumbLine": RhumbLine,
        "GeodesicLine": GeodesicLine,
    }
    for obj_r in (
        RhumbPoint(37.5, -122.4),
        RhumbLine(37.5, -122.4, 42.5),
        GeodesicLine(37.5, -122.4, 42.5),
    ):
        text = repr(obj_r)
        assert text.startswith(type(obj_r).__name__ + "(") and "37.5" in text
        assert eval(text, ns) == obj_r
    assert repr(RhumbPoint(-0.0, 1e308)) == "RhumbPoint(lat=0.0, lon=1e+308)"


def test_pickle_round_trip_and_compact_payload() -> None:
    """Compact __reduce__ pickles round-trip across protocols 2..5 at < 45 B/object."""
    objs: list[Any] = [
        RhumbPoint(37.5, -122.4),
        RhumbPoint(90.0, 10.0),
        RhumbPoint(95.0, 0.0),
        RhumbLine(37.5, -122.4, 42.5),
        RhumbLine(90.0, 25.0, 135.0),
        RhumbLine(10.0, 0.0, math.inf),
        GeodesicLine(37.5, -122.4, 42.5),
        GeodesicLine(10.0, math.nan, 45.0),
    ]
    q = RhumbPoint(51.5, -0.1)
    for proto in range(2, pickle.HIGHEST_PROTOCOL + 1):
        for obj in objs:
            clone = pickle.loads(pickle.dumps(obj, protocol=proto))
            assert type(clone) is type(obj)
            assert repr(clone) == repr(obj)
            if isinstance(obj, RhumbPoint):
                if obj._valid:
                    assert clone == obj and hash(clone) == hash(obj)
                assert repr(clone.inverse_to(q)) == repr(obj.inverse_to(q))
            elif isinstance(obj, RhumbLine):
                assert repr(clone.position_scalar(500_000.0)) == repr(
                    obj.position_scalar(500_000.0)
                )
            else:
                assert repr(clone.position_scalar(500_000.0)) == repr(
                    obj.position_scalar(500_000.0)
                )

    rng = np.random.default_rng(20260422)
    n = 1_000
    la = rng.uniform(-89.0, 89.0, n).tolist()
    lo = rng.uniform(-180.0, 180.0, n).tolist()
    az = rng.uniform(0.0, 360.0, n).tolist()
    batches: dict[str, list[Any]] = {
        "RhumbPoint": [RhumbPoint(a, b) for a, b in zip(la, lo, strict=True)],
        "RhumbLine": [RhumbLine(a, b, c) for a, b, c in zip(la, lo, az, strict=True)],
        "GeodesicLine": [GeodesicLine(a, b, c) for a, b, c in zip(la, lo, az, strict=True)],
    }
    for name, batch in batches.items():
        for proto in range(2, pickle.HIGHEST_PROTOCOL + 1):
            payload = pickle.dumps(batch, protocol=proto)
            per_obj = len(payload) / n
            assert per_obj < 45.0, f"{name} protocol {proto}: {per_obj:.1f} B/obj >= 45"
            restored = pickle.loads(payload)
            assert restored == batch


def test_rhumb_line_sample_uniform_exactness_edges_and_validation() -> None:
    """sample_uniform equals position_scalar(k*del_s) bit-for-bit across all regimes."""
    lines = [
        RhumbLine(37.5, -122.4, 42.5),  # oblique
        RhumbLine(45.0, 10.0, 90.0),  # zonal
        RhumbLine(-30.0, 170.0, 270.0),  # zonal westward across antimeridian
        RhumbLine(10.0, -75.0, 0.0),  # meridional north (overshoots pole)
        RhumbLine(80.0, 0.0, 30.0),  # oblique overshooting North Pole
        RhumbLine(90.0, 25.0, 180.0),  # from pole, meridional
        RhumbLine(90.0, 25.0, 135.0),  # from pole, oblique (lon NaN)
        RhumbLine(10.0, 1e308, 45.0),  # extreme start longitude
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for line in lines:
            for del_s in (250_000.0, -125_000.0, 1e-3):
                for include_start in (False, True):
                    k0 = 0 if include_start else 1
                    for n_pts in (1, 10, 64, 65, 500):
                        got_la, got_lo = line.sample_uniform(
                            n_pts, del_s, include_start=include_start
                        )
                        assert got_la.shape == (n_pts,) and got_lo.shape == (n_pts,)
                        assert got_la.dtype == np.float64 and got_lo.dtype == np.float64
                        ref = [line.position_scalar(k * del_s) for k in range(k0, k0 + n_pts)]
                        ref_la = np.array([r[0] for r in ref], dtype=np.float64)
                        ref_lo = np.array([r[1] for r in ref], dtype=np.float64)
                        rh_be = get_rhumb_backend()
                        if (rh_be == "numpy" and n_pts <= 64) or (rh_be == "rust" and n_pts < 8):
                            # Scalar path: bit-identical to position_scalar(k * del_s)
                            np.testing.assert_array_equal(got_la, ref_la)
                            np.testing.assert_array_equal(got_lo, ref_lo)
                        else:
                            # Vectorized path: libm vs SIMD may differ by a few ULP
                            _assert_rhumb_direct_close(
                                got_la, got_lo, ref_la, ref_lo, f"sample_uniform vec {line!r}"
                            )
                        dist = np.arange(k0, k0 + n_pts, dtype=np.float64) * del_s
                        r_la, r_lo = rhumb_direct(line.lat1, line.lon1, line.azi, dist)
                        _assert_rhumb_direct_close(
                            got_la, got_lo, r_la, r_lo, f"sample_uniform {line!r} n={n_pts}"
                        )

        # Pole overshoot -> (nan, nan) without raising; earlier samples stay finite
        o_la, o_lo = RhumbLine(80.0, 0.0, 30.0).sample_uniform(10, 500_000.0)
        assert np.all(np.isfinite(o_la[:2])) and np.all(np.isnan(o_la[4:]))
        assert np.all(np.isnan(o_lo[4:]))

        # n_points == 0 -> empty; del_s == 0 -> constant canonical start; invalid -> NaN
        rl = RhumbLine(-0.0, 180.0, 45.0)
        e_la, e_lo = rl.sample_uniform(0, 1000.0)
        assert e_la.shape == (0,) and e_lo.shape == (0,) and e_la.dtype == np.float64
        z_la, z_lo = rl.sample_uniform(4, 0.0, include_start=True)
        np.testing.assert_array_equal(z_la, np.zeros(4))
        assert not np.any(np.signbit(z_la))
        np.testing.assert_array_equal(z_lo, np.full(4, -180.0))
        for bad_ds in (math.nan, math.inf, -math.inf):
            b_la, b_lo = rl.sample_uniform(5, bad_ds)
            assert b_la.shape == (5,) and np.all(np.isnan(b_la)) and np.all(np.isnan(b_lo))
        for bad_line in (RhumbLine(95.0, 0.0, 45.0), RhumbLine(10.0, 0.0, math.nan)):
            i_la, i_lo = bad_line.sample_uniform(3, 1000.0)
            assert np.all(np.isnan(i_la)) and np.all(np.isnan(i_lo))

        # numpy integer n_points accepted
        np_la, _ = rl.sample_uniform(np.int64(3), 1000.0)
        assert np_la.shape == (3,)

    for bad_line_obj in (RhumbLine(10.0, 20.0, 30.0), GeodesicLine(10.0, 20.0, 30.0)):
        for bad_n in (-1, True, False):
            with pytest.raises(ValueError, match="n_points"):
                bad_line_obj.sample_uniform(bad_n, 1000.0)
        with pytest.raises(TypeError):
            bad_line_obj.sample_uniform(2.5, 1000.0)  # type: ignore[arg-type]


def test_rhumb_line_sample_uniform_numba_parity() -> None:
    """sample_uniform under backend='numba' matches the NumPy backend within tolerance."""
    if not _HAS_NUMBA:
        pytest.skip("numba not installed")
    lines = [RhumbLine(37.5, -122.4, 42.5), RhumbLine(80.0, 0.0, 30.0), RhumbLine(45.0, 10.0, 90.0)]
    set_rhumb_backend("numpy")
    refs = [ln.sample_uniform(n, 75_000.0) for ln in lines for n in (10, 64, 500)]
    try:
        set_rhumb_backend("numba", parallel=True, parallel_threshold=256)
        got = [ln.sample_uniform(n, 75_000.0) for ln in lines for n in (10, 64, 500)]
        for (g_la, g_lo), (r_la, r_lo) in zip(got, refs, strict=True):
            _assert_rhumb_direct_close(g_la, g_lo, r_la, r_lo, "sample_uniform numba")
    finally:
        set_rhumb_backend("numpy")


def test_rhumb_and_geodesic_line_from_inverse() -> None:
    """from_inverse builds a line whose s12 endpoint lands on (lat2, lon2) within nanometers."""
    rhumb_cases = [
        (37.5, -122.4, 51.5, -0.1),
        (10.0, 25.0, 50.0, 25.0),
        (45.0, -10.0, 45.0, 20.0),
        (10.0, 179.9, 12.0, -179.9),
        (-33.9, 151.2, 35.7, 139.7),
        (0.0, 0.0, 0.0, 0.0),
    ]
    for la1, lo1, la2, lo2 in rhumb_cases:
        line, s12 = RhumbLine.from_inverse(la1, lo1, la2, lo2)
        ref_az, ref_s = rhumb_inverse_scalar_math(la1, lo1, la2, lo2)
        assert isinstance(line, RhumbLine) and type(s12) is float
        assert line.azi == ref_az and s12 == ref_s
        assert line.lat1 == la1 + 0.0 and line.lon1 == lo1 + 0.0
        e_la, e_lo = line.position_scalar(s12)
        _assert_surface_close(e_la, e_lo, la2, lo2, 2.5e-8, f"RhumbLine.from_inverse {la1, lo1}")

    geo_cases = [(37.5, -122.4, 51.5, -0.1), (-33.9, 151.2, 35.7, 139.7), (10.0, 0.0, 10.0, 90.0)]
    for la1, lo1, la2, lo2 in geo_cases:
        gline, gs12 = GeodesicLine.from_inverse(la1, lo1, la2, lo2)
        ref_az1, _, ref_gs = geodesic_inverse_scalar(la1, lo1, la2, lo2)
        assert isinstance(gline, GeodesicLine) and type(gs12) is float
        assert gline.azi1 == ref_az1 and gs12 == ref_gs
        g_la, g_lo, _ = gline.position_scalar(gs12)
        _assert_surface_close(g_la, g_lo, la2, lo2, 1e-6, f"GeodesicLine.from_inverse {la1, lo1}")

    # Invalid endpoints -> invalid line (NaN positions) and s12 = nan
    for cls_fi in (RhumbLine, GeodesicLine):
        for bad in ((10.0, 0.0, 95.0, 0.0), (10.0, 0.0, 20.0, math.inf), (math.nan, 0.0, 1.0, 1.0)):
            bad_line, bad_s = cls_fi.from_inverse(*bad)
            assert math.isnan(bad_s)
            assert all(math.isnan(v) for v in bad_line.position_scalar(1000.0))


def test_lines_context_getter_dispatch_and_restore() -> None:
    """_set_lines_context_getter overrides module globals and None restores direct dispatch."""
    calls: list[str] = []

    def rec_line_sc(*args: Any) -> tuple[float, float]:
        calls.append("line_sc")
        return 1.0, 2.0

    def rec_line_arr(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
        calls.append(f"line_arr:{kwargs['parallel']}:{kwargs['parallel_threshold']}")
        shape = args[0].shape
        return np.full(shape, 3.0), np.full(shape, 4.0)

    def rec_pt_inv(*args: Any) -> tuple[float, float]:
        calls.append("pt_inv")
        return 5.0, 6.0

    def rec_pt_dist(*args: Any) -> float:
        calls.append("pt_dist")
        return 7.0

    rl = RhumbLine(37.5, -122.4, 42.5)
    p1, p2 = RhumbPoint(37.5, -122.4), RhumbPoint(51.5, -0.1)
    base_sc = rl.position_scalar(1000.0)
    base_arr = rl.position(np.array([1000.0, 2000.0]))
    base_inv = p1.inverse_to(p2)
    base_dist = p1.distance_to(p2)
    base_samp = rl.sample_uniform(5, 1000.0)

    def getter_nb() -> _LinesBundle:
        return _LinesBundle(
            rec_line_sc,
            rec_line_arr,
            rec_pt_inv,
            rec_pt_dist,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            False,
            512,
        )

    def getter_np() -> _LinesBundle:
        return _EMPTY_LINES_BUNDLE

    ulp_lim = 0 if get_rhumb_backend() == "numpy" else 2
    try:
        _set_lines_context_getter(getter_nb)
        assert rl.position_scalar(1000.0) == (1.0, 2.0)
        a_la, a_lo = rl.position(np.array([1000.0, 2000.0]))
        np.testing.assert_array_equal(a_la, [3.0, 3.0])
        np.testing.assert_array_equal(a_lo, [4.0, 4.0])
        assert p1.inverse_to(p2) == (5.0, 6.0)
        assert p1.distance_to(p2) == 7.0
        s_la, _ = rl.sample_uniform(5, 1000.0)  # routes through the active line_array kernel
        np.testing.assert_array_equal(s_la, np.full(5, 3.0))
        assert calls == [
            "line_sc",
            "line_arr:False:512",
            "pt_inv",
            "pt_dist",
            "line_arr:False:512",
        ]

        # A context that resolves to the NumPy backend uses pure-Python paths even if
        # module-level Numba/Rust hooks are registered
        _set_lines_bundle(getter_nb())
        _set_lines_context_getter(getter_np)
        calls.clear()
        _assert_ulp_close(rl.position_scalar(1000.0), base_sc, ulp_lim, "ctx_np line_sc")
        _assert_ulp_close(
            rl.position(np.array([1000.0, 2000.0]))[0], base_arr[0], ulp_lim, "ctx_np line_arr"
        )
        _assert_ulp_close(p1.inverse_to(p2), base_inv, ulp_lim, "ctx_np pt_inv")
        _assert_ulp_close(p1.distance_to(p2), base_dist, ulp_lim, "ctx_np pt_dist")
        _assert_ulp_close(
            rl.sample_uniform(5, 1000.0)[1], base_samp[1], ulp_lim, "ctx_np sample_uniform"
        )
        assert calls == []
    finally:
        _set_lines_context_getter(None)
        _set_lines_bundle(_EMPTY_LINES_BUNDLE)

    _assert_ulp_close(rl.position_scalar(1000.0), base_sc, ulp_lim, "restore line_sc")
    _assert_ulp_close(p1.inverse_to(p2), base_inv, ulp_lim, "restore pt_inv")
