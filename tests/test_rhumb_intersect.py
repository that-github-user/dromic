"""Comprehensive tests for ellipsoidal rhumb-rhumb (loxodrome-loxodrome) intersections."""

from __future__ import annotations

import math

import numpy as np
import pytest

import dromic
from dromic import (
    FAI_SPHERE,
    GRS80,
    MARS,
    MOON,
    WGS84,
    Ellipsoid,
    rhumb_backend,
    rhumb_direct_scalar,
    rhumb_distance_scalar,
    rhumb_intersect,
    rhumb_intersect_scalar,
    rhumb_inverse_scalar,
    rhumb_segment_intersect,
    rhumb_segment_intersect_scalar,
    rhumb_segment_intersections,
)


def _has_rust_rhumb_intersect() -> bool:
    try:
        import dromic_rs  # type: ignore[import-not-found]
    except ImportError:
        return False
    return hasattr(dromic_rs, "rhumb_intersect_scalar")


_HAS_RUST = _has_rust_rhumb_intersect()
_PROLATE = Ellipsoid(6_378_137.0, -0.01, name="PROLATE_TEST")
_EXTREME_OBLATE = Ellipsoid(6_378_137.0, 0.01, name="OBLATE_TEST")


def _direct_for_ell(
    lat: float, lon: float, azi: float, s12: float, ell: Ellipsoid | None
) -> tuple[float, float]:
    if ell is None:
        return rhumb_direct_scalar(lat, lon, azi, s12)
    return ell.rhumb_direct_scalar(lat, lon, azi, s12)


def _dist_for_ell(
    lat1: float, lon1: float, lat2: float, lon2: float, ell: Ellipsoid | None
) -> float:
    if ell is None:
        return rhumb_distance_scalar(lat1, lon1, lat2, lon2)
    return ell.rhumb_distance_scalar(lat1, lon1, lat2, lon2)


def _inv_for_ell(
    lat1: float, lon1: float, lat2: float, lon2: float, ell: Ellipsoid | None
) -> tuple[float, float]:
    if ell is None:
        return rhumb_inverse_scalar(lat1, lon1, lat2, lon2)
    return ell.rhumb_inverse_scalar(lat1, lon1, lat2, lon2)


def _verify_backsub(
    lat1: float,
    lon1: float,
    azi1: float,
    lat2: float,
    lon2: float,
    azi2: float,
    lat: float,
    lon: float,
    s1: float,
    s2: float,
    ell: Ellipsoid | None,
    tol_m: float,
) -> float:
    p1_lat, p1_lon = _direct_for_ell(lat1, lon1, azi1, s1, ell)
    p2_lat, p2_lon = _direct_for_ell(lat2, lon2, azi2, s2, ell)
    if abs(lat) == 90.0:
        assert p1_lat == lat
        assert p2_lat == lat
        return 0.0
    d12 = _dist_for_ell(p1_lat, p1_lon, p2_lat, p2_lon, ell)
    d1 = _dist_for_ell(p1_lat, p1_lon, lat, lon, ell)
    d2 = _dist_for_ell(p2_lat, p2_lon, lat, lon, ell)
    err = max(d12, d1, d2)
    assert err <= tol_m, (
        f"residual {err:.3e} m > {tol_m:.3e} m (d12={d12:.3e}, d1={d1:.3e}, d2={d2:.3e})"
    )
    return err


def _sphere_closed_form(
    lat1: float,
    lon1: float,
    azi1: float,
    lat2: float,
    lon2: float,
    azi2: float,
    radius: float,
) -> tuple[float, float, float, float]:
    """Independent pure-math spherical Mercator closed-form oracle."""
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    l1 = math.radians(lon1)
    l2 = math.radians(lon2)
    a1 = math.radians(azi1)
    a2 = math.radians(azi2)
    s1, c1 = math.sin(a1), math.cos(a1)
    s2, c2 = math.sin(a2), math.cos(a2)
    det = math.sin(a2 - a1)
    assert abs(det) > 1e-10
    psi1 = math.asinh(math.tan(p1))
    psi2 = math.asinh(math.tan(p2))
    dpsi = psi2 - psi1
    dlam0 = math.remainder(l2 - l1, math.tau)
    best: tuple[float, float, float, float, float] | None = None
    k_cands = set(range(-8, 9))
    for k_est in (
        ((s2 / c2) * dpsi - dlam0) / math.tau if abs(c2) > 1e-12 else 0.0,
        ((s1 / c1) * dpsi - dlam0) / math.tau if abs(c1) > 1e-12 else 0.0,
    ):
        if abs(k_est) < 1e9:
            ki = round(k_est)
            for dk in range(-3, 4):
                k_cands.add(ki + dk)
    for k in k_cands:
        dlam_k = dlam0 + math.tau * k
        t1 = (s2 * dpsi - c2 * dlam_k) / det
        psi_k = psi1 + c1 * t1
        if abs(psi_k) > 40.0:
            continue
        phi_k = math.atan(math.sinh(psi_k))
        lam_k = math.remainder(l1 + s1 * t1, math.tau)
        if lam_k >= math.pi:
            lam_k -= math.tau
        s1_m = radius * (phi_k - p1) / c1
        s2_m = radius * (phi_k - p2) / c2
        cost = abs(s1_m) + abs(s2_m)
        if best is None or cost < best[0]:
            best = (cost, math.degrees(phi_k), math.degrees(lam_k), s1_m, s2_m)
    assert best is not None
    return best[1], best[2], best[3], best[4]


# ---------------------------------------------------------------------------
# Basic & Sphere Closed-Form Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["numpy", "rust"] if _HAS_RUST else ["numpy"])
def test_symmetric_equatorial_cross(backend: str) -> None:
    with rhumb_backend(backend):
        lat, lon, s1, s2 = rhumb_intersect_scalar(0.0, 0.0, 45.0, 0.0, 2.0, 315.0)
        assert abs(lon - 1.0) < 1e-13
        assert abs(s1 - s2) < 1e-8
        assert lat > 0.0 and s1 > 0.0
        _verify_backsub(0.0, 0.0, 45.0, 0.0, 2.0, 315.0, lat, lon, s1, s2, None, 10e-9)

        lat_v, lon_v, s1_v, s2_v = rhumb_intersect(0.0, 0.0, 45.0, 0.0, 2.0, 315.0)
        assert (lat_v, lon_v, s1_v, s2_v) == (lat, lon, s1, s2)


@pytest.mark.parametrize("ell", [FAI_SPHERE, MOON])
@pytest.mark.parametrize("backend", ["numpy", "rust"] if _HAS_RUST else ["numpy"])
def test_sphere_closed_form_oracle(ell: Ellipsoid, backend: str) -> None:
    rng = np.random.default_rng(20260901)
    with rhumb_backend(backend):
        for _ in range(100):
            lat1 = float(rng.uniform(-65.0, 65.0))
            lon1 = float(rng.uniform(-180.0, 180.0))
            azi1 = float(rng.uniform(10.0, 80.0) + 90.0 * int(rng.integers(0, 4)))
            lat2 = float(rng.uniform(-65.0, 65.0))
            lon2 = float(rng.uniform(-180.0, 180.0))
            azi2 = float(rng.uniform(10.0, 80.0) + 90.0 * int(rng.integers(0, 4)))
            if abs(math.sin(math.radians(azi2 - azi1))) < 0.05:
                continue
            if abs(abs(math.cos(math.radians(azi1))) - abs(math.cos(math.radians(azi2)))) < 1e-3:
                continue
            lat, lon, s1, s2 = ell.rhumb_intersect_scalar(lat1, lon1, azi1, lat2, lon2, azi2)
            if abs(lat) >= 89.5:
                continue
            ref_lat, ref_lon, ref_s1, ref_s2 = _sphere_closed_form(
                lat1, lon1, azi1, lat2, lon2, azi2, ell.a
            )
            d_err = ell.rhumb_distance_scalar(lat, lon, ref_lat, ref_lon)
            assert d_err <= 20e-9, f"sphere mismatch {d_err:.3e} m"
            assert abs(s1 - ref_s1) <= 50e-9 + 1e-12 * abs(ref_s1)
            assert abs(s2 - ref_s2) <= 50e-9 + 1e-12 * abs(ref_s2)


# ---------------------------------------------------------------------------
# Random Differential Back-Substitution Across Ellipsoids
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ell",
    [None, WGS84, GRS80, MARS, FAI_SPHERE, _PROLATE, _EXTREME_OBLATE],
)
@pytest.mark.parametrize("backend", ["numpy", "rust"] if _HAS_RUST else ["numpy"])
def test_random_differential_backsubstitution(ell: Ellipsoid | None, backend: str) -> None:
    rng = np.random.default_rng(424242)
    n = 150
    lat1 = rng.uniform(-75.0, 75.0, n)
    lon1 = rng.uniform(-180.0, 180.0, n)
    azi1 = rng.uniform(0.0, 360.0, n)
    lat2 = rng.uniform(-75.0, 75.0, n)
    lon2 = rng.uniform(-180.0, 180.0, n)
    azi2 = rng.uniform(0.0, 360.0, n)

    with rhumb_backend(backend):
        lats, lons, s1s, s2s = rhumb_intersect(lat1, lon1, azi1, lat2, lon2, azi2, ellipsoid=ell)
        max_res = 0.0
        for i in range(n):
            la, lo, s1, s2 = float(lats[i]), float(lons[i]), float(s1s[i]), float(s2s[i])
            if not math.isfinite(la):
                continue
            assert -90.0 <= la <= 90.0
            assert -180.0 <= lo < 180.0
            if abs(s1) <= 2e7 and abs(s2) <= 2e7:
                tol = 50e-9
                err = _verify_backsub(
                    float(lat1[i]),
                    float(lon1[i]),
                    float(azi1[i]),
                    float(lat2[i]),
                    float(lon2[i]),
                    float(azi2[i]),
                    la,
                    lo,
                    s1,
                    s2,
                    ell,
                    tol,
                )
                max_res = max(max_res, err)
        assert max_res <= 50e-9


# ---------------------------------------------------------------------------
# Rust == NumPy Parity & 1T == MT Bitwise Determinism
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_RUST, reason="dromic_rs rhumb_intersect not built")
@pytest.mark.parametrize("ell", [None, MARS, FAI_SPHERE, _PROLATE, _EXTREME_OBLATE])
def test_rust_numpy_parity_unbounded_and_segment(ell: Ellipsoid | None) -> None:
    rng = np.random.default_rng(98765)
    n = 120
    lat1 = rng.uniform(-75.0, 75.0, n)
    lon1 = rng.uniform(-180.0, 180.0, n)
    azi1 = rng.uniform(0.0, 360.0, n)
    lat2 = rng.uniform(-75.0, 75.0, n)
    lon2 = rng.uniform(-180.0, 180.0, n)
    azi2 = rng.uniform(0.0, 360.0, n)

    with rhumb_backend("rust"):
        r_lat, r_lon, r_s1, r_s2 = rhumb_intersect(
            lat1, lon1, azi1, lat2, lon2, azi2, ellipsoid=ell
        )
    with rhumb_backend("numpy"):
        p_lat, p_lon, p_s1, p_s2 = rhumb_intersect(
            lat1, lon1, azi1, lat2, lon2, azi2, ellipsoid=ell
        )

    assert np.array_equal(np.isnan(r_lat), np.isnan(p_lat))
    mask = np.isfinite(r_lat)
    for i in np.nonzero(mask)[0]:
        if abs(float(r_lat[i])) == 90.0:
            assert r_lat[i] == p_lat[i]
        else:
            d = _dist_for_ell(
                float(r_lat[i]), float(r_lon[i]), float(p_lat[i]), float(p_lon[i]), ell
            )
            scale = abs(float(r_s1[i])) + abs(float(r_s2[i]))
            assert d <= max(20e-9, 1e-12 * scale)
        assert abs(float(r_s1[i]) - float(p_s1[i])) <= max(50e-9, 1e-12 * abs(float(r_s1[i])))
        assert abs(float(r_s2[i]) - float(p_s2[i])) <= max(50e-9, 1e-12 * abs(float(r_s2[i])))

    # Segment parity
    a1 = rng.uniform(-50.0, 50.0, n)
    o1 = rng.uniform(-180.0, 180.0, n)
    a2 = np.clip(a1 + rng.uniform(-25.0, 25.0, n), -80.0, 80.0)
    o2 = o1 + rng.uniform(-30.0, 30.0, n)
    a3 = np.clip(a1 + rng.uniform(-15.0, 15.0, n), -80.0, 80.0)
    o3 = o1 + rng.uniform(-15.0, 15.0, n)
    a4 = np.clip(a3 + rng.uniform(-25.0, 25.0, n), -80.0, 80.0)
    o4 = o3 + rng.uniform(-30.0, 30.0, n)

    with rhumb_backend("rust"):
        rs_lat, rs_lon, rs_s1, rs_s2 = rhumb_segment_intersect(
            a1, o1, a2, o2, a3, o3, a4, o4, ellipsoid=ell
        )
    with rhumb_backend("numpy"):
        ps_lat, ps_lon, ps_s1, ps_s2 = rhumb_segment_intersect(
            a1, o1, a2, o2, a3, o3, a4, o4, ellipsoid=ell
        )

    assert np.array_equal(np.isnan(rs_lat), np.isnan(ps_lat))
    smask = np.isfinite(rs_lat)
    for i in np.nonzero(smask)[0]:
        d = _dist_for_ell(
            float(rs_lat[i]), float(rs_lon[i]), float(ps_lat[i]), float(ps_lon[i]), ell
        )
        assert d <= 20e-9
        assert abs(float(rs_s1[i]) - float(ps_s1[i])) <= 50e-9
        assert abs(float(rs_s2[i]) - float(ps_s2[i])) <= 50e-9


@pytest.mark.skipif(not _HAS_RUST, reason="dromic_rs rhumb_intersect not built")
def test_rust_1t_equals_mt_and_scalar_bitwise() -> None:
    rng = np.random.default_rng(13579)
    n = 4096
    lat1 = rng.uniform(-80.0, 80.0, n)
    lon1 = rng.uniform(-180.0, 180.0, n)
    azi1 = rng.uniform(0.0, 360.0, n)
    lat2 = rng.uniform(-80.0, 80.0, n)
    lon2 = rng.uniform(-180.0, 180.0, n)
    azi2 = rng.uniform(0.0, 360.0, n)

    with rhumb_backend("rust", parallel=True, parallel_threshold=64):
        out_1t = rhumb_intersect(lat1, lon1, azi1, lat2, lon2, azi2, threads=1)
        out_mt = rhumb_intersect(lat1, lon1, azi1, lat2, lon2, azi2, threads=None)
        for a, b in zip(out_1t, out_mt, strict=True):
            assert np.array_equal(a.view(np.uint64), b.view(np.uint64))

        # Scalar == batch bitwise on first 16 elements
        for i in range(16):
            sc = rhumb_intersect_scalar(
                float(lat1[i]),
                float(lon1[i]),
                float(azi1[i]),
                float(lat2[i]),
                float(lon2[i]),
                float(azi2[i]),
            )
            for val, arr in zip(sc, out_1t, strict=True):
                assert np.float64(val).view(np.uint64) == arr[i].view(np.uint64)

        # Direct dromic.rust scalars match top-level bitwise
        import dromic.rust as drs

        for i in range(16):
            sc_top = rhumb_intersect_scalar(
                float(lat1[i]),
                float(lon1[i]),
                float(azi1[i]),
                float(lat2[i]),
                float(lon2[i]),
                float(azi2[i]),
            )
            sc_drs = drs.rhumb_intersect_scalar(
                float(lat1[i]),
                float(lon1[i]),
                float(azi1[i]),
                float(lat2[i]),
                float(lon2[i]),
                float(azi2[i]),
            )
            for a_v, b_v in zip(sc_top, sc_drs, strict=True):
                assert np.float64(a_v).view(np.uint64) == np.float64(b_v).view(np.uint64)


# ---------------------------------------------------------------------------
# Edge Cases: Meridians, Parallels, Parallel/Coincident, Poles, Spirals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["numpy", "rust"] if _HAS_RUST else ["numpy"])
def test_parallel_and_coincident_return_nan(backend: str) -> None:
    cases = [
        (10.0, 0.0, 45.0, 20.0, 10.0, 45.0),  # same azimuth oblique
        (10.0, 0.0, 45.0, 20.0, 10.0, 225.0),  # antiparallel oblique
        (10.0, 0.0, 45.0, 10.0, 0.0, 45.0),  # coincident oblique
        (10.0, 0.0, 45.0, 10.0, 0.0, 45.0 + 1e-13),  # near-collinear oblique
        (10.0, 0.0, 90.0, 20.0, 0.0, 90.0),  # distinct parallels
        (10.0, 0.0, 90.0, 10.0, 50.0, 270.0),  # coincident parallels
        (10.0, 25.0, 0.0, -30.0, 25.0, 180.0),  # same meridian
        (10.0, 0.0, 0.0, 20.0, 180.0, 0.0),  # opposite meridians
        (10.0, -180.0, 0.0, 20.0, 180.0, 0.0),  # same antimeridian
    ]
    with rhumb_backend(backend):
        for args in cases:
            res = rhumb_intersect_scalar(*args)
            assert all(math.isnan(x) for x in res), f"expected NaN for {args}, got {res}"


@pytest.mark.parametrize("backend", ["numpy", "rust"] if _HAS_RUST else ["numpy"])
def test_meridians_parallels_and_poles(backend: str) -> None:
    with rhumb_backend(backend):
        # Distinct non-opposite meridians -> North Pole when closer
        lat, _lon, s1, s2 = rhumb_intersect_scalar(10.0, 0.0, 0.0, 20.0, 90.0, 0.0)
        assert lat == 90.0 and s1 > 0.0 and s2 > 0.0
        _verify_backsub(10.0, 0.0, 0.0, 20.0, 90.0, 0.0, lat, 0.0, s1, s2, None, 1e-9)

        # Distinct non-opposite meridians -> South Pole when closer
        lat, _lon, s1, s2 = rhumb_intersect_scalar(-15.0, 0.0, 180.0, -25.0, 90.0, 180.0)
        assert lat == -90.0 and s1 > 0.0 and s2 > 0.0
        _verify_backsub(-15.0, 0.0, 180.0, -25.0, 90.0, 180.0, lat, 0.0, s1, s2, None, 1e-9)

        # Equator tie-break -> North Pole
        lat, _lon, s1, s2 = rhumb_intersect_scalar(0.0, 0.0, 0.0, 0.0, 90.0, 0.0)
        assert lat == 90.0 and abs(s1 - s2) < 1e-9

        # Parallel vs meridian (and swapped)
        lat, lon, s1, s2 = rhumb_intersect_scalar(35.0, -170.0, 270.0, -20.0, 175.0, 0.0)
        assert abs(lat - 35.0) < 1e-13 and abs(lon - 175.0) < 1e-13
        assert s1 > 0.0 and s2 > 0.0  # going west across antimeridian from -170 to +175 = 15 deg
        _verify_backsub(35.0, -170.0, 270.0, -20.0, 175.0, 0.0, lat, lon, s1, s2, None, 10e-9)

        lat2, lon2, s1b, s2b = rhumb_intersect_scalar(-20.0, 175.0, 0.0, 35.0, -170.0, 270.0)
        assert abs(lat2 - lat) < 1e-13 and abs(lon2 - lon) < 1e-13
        assert abs(s1b - s2) < 1e-9 and abs(s2b - s1) < 1e-9

        # Parallel vs oblique
        lat, lon, s1, s2 = rhumb_intersect_scalar(40.0, 0.0, 90.0, 10.0, 5.0, 30.0)
        assert abs(lat - 40.0) < 1e-13
        _verify_backsub(40.0, 0.0, 90.0, 10.0, 5.0, 30.0, lat, lon, s1, s2, None, 10e-9)

        # Meridian vs oblique
        lat, lon, s1, s2 = rhumb_intersect_scalar(10.0, 0.0, 0.0, 0.0, -10.0, 45.0)
        assert abs(lon) < 1e-13
        _verify_backsub(10.0, 0.0, 0.0, 0.0, -10.0, 45.0, lat, lon, s1, s2, None, 10e-9)

        # Pole-anchored oblique vs meridian -> pole
        lat, lon, s1, s2 = rhumb_intersect_scalar(90.0, 12.0, 45.0, 10.0, 35.0, 0.0)
        assert lat == 90.0 and lon == 35.0 and s1 == 0.0 and s2 > 0.0

        # Pole-anchored oblique vs oblique -> NaN
        assert all(math.isnan(x) for x in rhumb_intersect_scalar(90.0, 0.0, 45.0, 10.0, 20.0, 30.0))

        # Pole limit: near-meridian oblique vs meridian crossing with |psi| > 40
        lat, lon, s1, s2 = rhumb_intersect_scalar(10.0, 0.0, 0.0, 0.0, 10.0, 0.001)
        assert lat == 90.0 and lon == 0.0 and s1 > 0.0 and s2 > 0.0
        _verify_backsub(10.0, 0.0, 0.0, 0.0, 10.0, 0.001, lat, lon, s1, s2, None, 1e-9)

        # Coincident origin with distinct azimuths -> (lat1, lon1, 0, 0)
        lat, lon, s1, s2 = rhumb_intersect_scalar(25.0, -40.0, 30.0, 25.0, -40.0, 120.0)
        assert (lat, lon, s1, s2) == (25.0, -40.0, 0.0, 0.0)


@pytest.mark.parametrize("backend", ["numpy", "rust"] if _HAS_RUST else ["numpy"])
def test_tightly_wound_spiral_and_equal_weight_symmetry(backend: str) -> None:
    with rhumb_backend(backend):
        # Tightly wound spiral (89.99 deg) crossing a steep rhumb (10 deg)
        lat, _lon, _s1, _s2 = rhumb_intersect_scalar(10.0, 0.0, 89.99, 10.5, 0.0, 10.0)
        assert math.isfinite(lat) and 9.5 < lat < 11.0
        # Because |cos(89.99)| << |cos(10)|, optimal sheet minimizes |lat - 10.0|
        assert abs(lat - 10.0) < 0.05

        # Equal-weight tie (|cos(45)| == |cos(315)|, swap symmetry)
        la_a, lo_a, s1_a, s2_a = rhumb_intersect_scalar(0.0, 0.0, 45.0, 10.0, 0.0, 315.0)
        la_b, lo_b, s1_b, s2_b = rhumb_intersect_scalar(10.0, 0.0, 315.0, 0.0, 0.0, 45.0)
        assert abs(la_a - la_b) < 1e-12
        assert abs(lo_a - lo_b) < 1e-12
        assert abs(s1_a - s2_b) < 1e-8 and abs(s2_a - s1_b) < 1e-8


# ---------------------------------------------------------------------------
# Finite Segment Intersection & Multi-Hit Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["numpy", "rust"] if _HAS_RUST else ["numpy"])
def test_segment_intersect_single_disjoint_and_multi_hit(backend: str) -> None:
    with rhumb_backend(backend):
        # Standard X crossing
        lat, lon, s1, s2 = rhumb_segment_intersect_scalar(0.0, 0.0, 2.0, 2.0, 2.0, 0.0, 0.0, 2.0)
        assert abs(lat - 1.0) < 1e-3 and abs(lon - 1.0) < 1e-12
        assert s1 > 0.0 and s2 > 0.0
        lats, lons, s1s, s2s = rhumb_segment_intersections(0.0, 0.0, 2.0, 2.0, 2.0, 0.0, 0.0, 2.0)
        assert len(lats) == 1
        assert (float(lats[0]), float(lons[0]), float(s1s[0]), float(s2s[0])) == (
            lat,
            lon,
            s1,
            s2,
        )

        # Disjoint segments whose infinite extensions cross
        res_disj = rhumb_segment_intersect_scalar(0.0, 0.0, 1.0, 1.0, 2.0, 5.0, 3.0, 4.0)
        assert all(math.isnan(x) for x in res_disj)
        lats0, lons0, s1s0, s2s0 = rhumb_segment_intersections(
            0.0, 0.0, 1.0, 1.0, 2.0, 5.0, 3.0, 4.0
        )
        assert len(lats0) == len(lons0) == len(s1s0) == len(s2s0) == 0

        # Zero-length degenerate segment -> NaN / empty
        assert all(
            math.isnan(x)
            for x in rhumb_segment_intersect_scalar(1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 2.0, 2.0)
        )

        # Two opposing 180-deg eastward legs -> 2 hits sorted by ascending s1
        lats2, lons2, s1s2, s2s2 = rhumb_segment_intersections(
            0.0, 0.0, 20.0, 180.0, 20.0, -180.0, 0.0, 0.0
        )
        assert len(lats2) == 2
        assert s1s2[0] < s1s2[1]
        assert abs(float(lats2[0]) - 0.0) < 1e-11 and abs(float(lons2[0])) < 1e-11
        assert abs(float(lats2[1]) - 20.0) < 1e-11
        first = rhumb_segment_intersect_scalar(0.0, 0.0, 20.0, 180.0, 20.0, -180.0, 0.0, 0.0)
        assert first == (float(lats2[0]), float(lons2[0]), float(s1s2[0]), float(s2s2[0]))

        # Two pole-to-pole meridians -> 2 hits (-90 and +90)
        mlats, _mlons, ms1, ms2 = rhumb_segment_intersections(
            -90.0, 0.0, 90.0, 0.0, -90.0, 90.0, 90.0, 90.0
        )
        assert len(mlats) == 2
        assert float(mlats[0]) == -90.0 and float(mlats[1]) == 90.0
        assert float(ms1[0]) == 0.0 and float(ms2[0]) == 0.0

        # Segment leaving a pole uses non-polar endpoint's meridian longitude (73 deg, not 0)
        plat, plon, ps1, ps2 = rhumb_segment_intersect_scalar(
            90.0, 0.0, 30.0, 73.0, 45.0, 60.0, 45.0, 90.0
        )
        assert abs(plat - 45.0) < 1e-12 and abs(plon - 73.0) < 1e-12
        assert ps1 > 0.0 and ps2 > 0.0


@pytest.mark.parametrize("ell", [None, MARS, FAI_SPHERE, _PROLATE])
@pytest.mark.parametrize("backend", ["numpy", "rust"] if _HAS_RUST else ["numpy"])
def test_segment_random_differential(ell: Ellipsoid | None, backend: str) -> None:
    rng = np.random.default_rng(77777)
    with rhumb_backend(backend):
        hits_verified = 0
        for _ in range(100):
            # Construct two crossing segments around a random center
            clat = float(rng.uniform(-60.0, 60.0))
            clon = float(rng.uniform(-180.0, 180.0))
            azi1 = float(rng.uniform(0.0, 180.0))
            azi2 = (azi1 + float(rng.uniform(15.0, 165.0))) % 360.0
            d1a, d1b = float(rng.uniform(5e4, 8e5)), float(rng.uniform(5e4, 8e5))
            d2a, d2b = float(rng.uniform(5e4, 8e5)), float(rng.uniform(5e4, 8e5))
            la1, lo1 = _direct_for_ell(clat, clon, (azi1 + 180.0) % 360.0, d1a, ell)
            la2, lo2 = _direct_for_ell(clat, clon, azi1, d1b, ell)
            la3, lo3 = _direct_for_ell(clat, clon, (azi2 + 180.0) % 360.0, d2a, ell)
            la4, lo4 = _direct_for_ell(clat, clon, azi2, d2b, ell)

            lats, lons, s1s, s2s = rhumb_segment_intersections(
                la1, lo1, la2, lo2, la3, lo3, la4, lo4, ellipsoid=ell
            )
            assert len(lats) >= 1
            a1_seg, len1 = _inv_for_ell(la1, lo1, la2, lo2, ell)
            a2_seg, len2 = _inv_for_ell(la3, lo3, la4, lo4, ell)
            for k in range(len(lats)):
                s1, s2 = float(s1s[k]), float(s2s[k])
                assert 0.0 <= s1 <= len1 + 1e-6
                assert 0.0 <= s2 <= len2 + 1e-6
                _verify_backsub(
                    la1,
                    lo1,
                    a1_seg,
                    la3,
                    lo3,
                    a2_seg,
                    float(lats[k]),
                    float(lons[k]),
                    s1,
                    s2,
                    ell,
                    50e-9,
                )
            d_center = _dist_for_ell(float(lats[0]), float(lons[0]), clat, clon, ell)
            assert d_center <= 50e-9
            hits_verified += 1
        assert hits_verified == 100


# ---------------------------------------------------------------------------
# Broadcasting, Layouts, Domain Validation, and Ellipsoid Methods
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["numpy", "rust"] if _HAS_RUST else ["numpy"])
def test_broadcasting_shapes_empty_and_validation(backend: str) -> None:
    with rhumb_backend(backend):
        # 2-D broadcasting (3, 1) x (1, 4)
        lat1 = np.array([[0.0], [10.0], [-10.0]])
        lon2 = np.array([[2.0, 4.0, 6.0, 8.0]])
        la, lo, s1, s2 = rhumb_intersect(lat1, 0.0, 45.0, 0.0, lon2, 315.0)
        assert la.shape == lo.shape == s1.shape == s2.shape == (3, 4)
        assert np.all(np.isfinite(la))

        # 0-D arrays return scalar tuple
        res0 = rhumb_intersect(
            np.asarray(0.0),
            np.asarray(0.0),
            np.asarray(45.0),
            np.asarray(0.0),
            np.asarray(2.0),
            np.asarray(315.0),
        )
        assert isinstance(res0[0], float)

        # Empty array
        e = np.empty(0, dtype=np.float64)
        ela, elo, es1, es2 = rhumb_intersect(e, e, e, e, e, e)
        assert ela.shape == elo.shape == es1.shape == es2.shape == (0,)
        sela, selo, ses1, ses2 = rhumb_segment_intersect(e, e, e, e, e, e, e, e)
        assert sela.shape == selo.shape == ses1.shape == ses2.shape == (0,)

        # Invalid domain inputs -> NaN
        for bad in (91.0, -91.0, math.nan, math.inf, -math.inf):
            assert all(
                math.isnan(x) for x in rhumb_intersect_scalar(bad, 0.0, 45.0, 0.0, 2.0, 315.0)
            )
            assert all(
                math.isnan(x)
                for x in rhumb_segment_intersect_scalar(bad, 0.0, 2.0, 2.0, 2.0, 0.0, 0.0, 2.0)
            )

        # Invalid ellipsoid / threads type errors
        with pytest.raises(TypeError):
            rhumb_intersect(0.0, 0.0, 45.0, 0.0, 2.0, 315.0, ellipsoid="WGS84")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            rhumb_intersect(0.0, 0.0, 45.0, 0.0, 2.0, 315.0, threads=0)

        # Ellipsoid methods dispatch
        la_m, lo_m, s1_m, _s2_m = MARS.rhumb_intersect(0.0, 0.0, 45.0, 0.0, 2.0, 315.0)
        la_w, _, s1_w, _ = WGS84.rhumb_intersect(0.0, 0.0, 45.0, 0.0, 2.0, 315.0)
        assert abs(s1_m / s1_w - MARS.a / WGS84.a) < 1e-2
        assert abs(lo_m - 1.0) < 1e-12
        assert abs(la_m - la_w) < 0.02

        slats, slons, ss1, ss2 = MARS.rhumb_segment_intersections(
            0.0, 0.0, 2.0, 2.0, 2.0, 0.0, 0.0, 2.0
        )
        assert len(slats) == 1
        s_first = MARS.rhumb_segment_intersect(0.0, 0.0, 2.0, 2.0, 2.0, 0.0, 0.0, 2.0)
        assert s_first == (float(slats[0]), float(slons[0]), float(ss1[0]), float(ss2[0]))

        # Check all 5 exports exist on dromic top-level
        for name in (
            "rhumb_intersect",
            "rhumb_intersect_scalar",
            "rhumb_segment_intersect",
            "rhumb_segment_intersect_scalar",
            "rhumb_segment_intersections",
        ):
            assert name in dromic.__all__
            assert hasattr(dromic, name)
