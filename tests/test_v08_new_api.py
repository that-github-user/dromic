"""v0.8.0 new-API tests with cross-backend parity and independent references.

Covers:

* ``geodesic_inverse_full[_scalar]`` / ``Ellipsoid.geodesic_inverse_full[_scalar]`` (Karney
  differential quantities ``a12, m12, M12, M21, S12``) vs GeographicLib (``pygeodesy``'s
  ``GeodesicExact`` and, where installed, ``geographiclib``).
* ``polyline=True`` on the four polygon functions vs path lengths and ``pyproj.Geod``.
* Custom-``Ellipsoid`` loxodrome-orthodrome solvers (all 5 modes): Rust vs pure Python.
* ``Ellipsoid.geodesic_{cdist,pdist,leg_lengths,path_length,intermediate}``,
  ``GeodesicLine(..., ellipsoid=)``, ``GeodesicLine.from_inverse(..., ellipsoid=)``,
  ``out=`` / ``threads=`` on ``Ellipsoid.geodesic_*``, ``threads=`` on polyline helpers.
* ``rhumb_cross_track`` / ``rhumb_nearest_on_path`` dispatch off the *rhumb* backend.
* SIMD tail: Rust batch results for N = 1..17, 31..33 are bitwise equal to scalar calls.
* ``GeoArrowPointArray`` public export and a ``mypy --strict`` stub smoke test.
"""

from __future__ import annotations

import contextlib
import importlib.util
import math
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import dromic

ROOT = Path(__file__).resolve().parents[1]


def _usable(ctx: Callable[[str], contextlib.AbstractContextManager[None]], be: str) -> bool:
    try:
        with ctx(be):
            return True
    except (ImportError, RuntimeError, ValueError):
        return False


RHUMB_BACKENDS = [b for b in ("numpy", "numba", "rust") if _usable(dromic.rhumb_backend, b)]
GEOD_BACKENDS = [b for b in ("numpy", "pyproj", "rust") if _usable(dromic.geodesic_backend, b)]
HAS_RUST = "rust" in GEOD_BACKENDS
HAS_PYPROJ = "pyproj" in GEOD_BACKENDS
requires_rust = pytest.mark.skipif(not HAS_RUST, reason="dromic_rs not installed")
requires_pyproj = pytest.mark.skipif(not HAS_PYPROJ, reason="pyproj not installed")

PROLATE = dromic.Ellipsoid(6_378_137.0, -0.01, name="Prolate100")
CUSTOM_ELLIPSOIDS = [dromic.MARS, dromic.GRS80, PROLATE]
ALL_ELLIPSOIDS = [dromic.WGS84, *CUSTOM_ELLIPSOIDS, dromic.FAI_SPHERE]
ELL_IDS = [e.name for e in ALL_ELLIPSOIDS]
CUSTOM_IDS = [e.name for e in CUSTOM_ELLIPSOIDS]


def _angdiff(a: Any, b: Any) -> Any:
    return np.abs(np.remainder(np.asarray(a, dtype=np.float64) - b + 180.0, 360.0) - 180.0)


def _pairs(seed: int, n: int) -> tuple[np.ndarray[Any, Any], ...]:
    rng = np.random.default_rng(seed)
    la1 = rng.uniform(-85.0, 85.0, n)
    lo1 = rng.uniform(-180.0, 180.0, n)
    la2 = rng.uniform(-85.0, 85.0, n)
    lo2 = rng.uniform(-180.0, 180.0, n)
    # Edge cases: coincident, equatorial, meridional, nearly antipodal, polar
    edge = np.array(
        [
            [10.0, 20.0, 10.0, 20.0],
            [0.0, 0.0, 0.0, 90.0],
            [-30.0, 45.0, 60.0, 45.0],
            [0.0, 0.0, 0.5, 179.5],
            [89.9, 10.0, -89.0, -169.5],
            [30.0, 0.0, -29.5, 179.0],
        ]
    )
    return (
        np.concatenate([edge[:, 0], la1]),
        np.concatenate([edge[:, 1], lo1]),
        np.concatenate([edge[:, 2], la2]),
        np.concatenate([edge[:, 3], lo2]),
    )


# ---------------------------------------------------------------------------
# 1. geodesic_inverse_full
# ---------------------------------------------------------------------------

FULL_NAMES = ("azi1", "azi2", "s12", "a12", "m12", "M12", "M21", "S12")


def _full_ref_pygeodesy(ell: dromic.Ellipsoid) -> Callable[..., tuple[float, ...]] | None:
    try:
        from pygeodesy.geodesicx import GeodesicExact
    except ImportError:
        return None
    g = GeodesicExact(ell.a, ell.f)
    outmask = g.ALL if hasattr(g, "ALL") else 0x7F80 | 0x7FFF

    def _ref(la1: float, lo1: float, la2: float, lo2: float) -> tuple[float, ...]:
        r = g.Inverse(la1, lo1, la2, lo2, outmask)
        return (r.azi1, r.azi2, r.s12, r.a12, r.m12, r.M12, r.M21, r.S12)

    return _ref


def _full_ref_geographiclib(ell: dromic.Ellipsoid) -> Callable[..., tuple[float, ...]] | None:
    try:
        from geographiclib.geodesic import Geodesic
    except ImportError:
        return None
    g = Geodesic(ell.a, ell.f)

    def _ref(la1: float, lo1: float, la2: float, lo2: float) -> tuple[float, ...]:
        r = g.Inverse(la1, lo1, la2, lo2, Geodesic.ALL)
        return (r["azi1"], r["azi2"], r["s12"], r["a12"], r["m12"], r["M12"], r["M21"], r["S12"])

    return _ref


def _assert_full_close(
    got: tuple[float, ...], ref: tuple[float, ...], ell: dromic.Ellipsoid, label: str
) -> None:
    g_az1, g_az2, g_s, g_a, g_m, g_M12, g_M21, g_S = (float(x) for x in got)
    r_az1, r_az2, r_s, r_a, r_m, r_M12, r_M21, r_S = (float(x) for x in ref)
    if not math.isfinite(r_s):
        assert all(math.isnan(float(x)) for x in got), label
        return
    scale = ell.a / 6_378_137.0
    assert float(_angdiff(g_az1, r_az1)) <= 1e-9, f"{label} azi1 {g_az1} vs {r_az1}"
    assert float(_angdiff(g_az2, r_az2)) <= 1e-9, f"{label} azi2 {g_az2} vs {r_az2}"
    assert abs(g_s - r_s) <= 2e-8 * max(1.0, scale), f"{label} s12 {g_s} vs {r_s}"
    assert abs(g_a - r_a) <= 1e-12 * 180.0, f"{label} a12 {g_a} vs {r_a}"
    assert abs(g_m - r_m) <= 2e-8 * max(1.0, scale), f"{label} m12 {g_m} vs {r_m}"
    assert abs(g_M12 - r_M12) <= 1e-12, f"{label} M12 {g_M12} vs {r_M12}"
    assert abs(g_M21 - r_M21) <= 1e-12, f"{label} M21 {g_M21} vs {r_M21}"
    s_tol = max(0.1 * scale**2, 1e-9 * abs(r_S))
    assert abs(g_S - r_S) <= s_tol, f"{label} S12 {g_S} vs {r_S}"


@pytest.mark.parametrize("be", GEOD_BACKENDS)
def test_geodesic_inverse_full_scalar_vs_geographiclib(be: str) -> None:
    refs = [r for r in (_full_ref_pygeodesy(dromic.WGS84), _full_ref_geographiclib(dromic.WGS84))]
    refs = [r for r in refs if r is not None]
    if not refs:
        pytest.skip("neither pygeodesy nor geographiclib is installed")
    la1, lo1, la2, lo2 = _pairs(20261216, 60)
    with dromic.geodesic_backend(be):  # type: ignore[arg-type]
        for i in range(la1.size):
            args = (float(la1[i]), float(lo1[i]), float(la2[i]), float(lo2[i]))
            got = dromic.geodesic_inverse_full_scalar(*args)
            assert isinstance(got, tuple) and len(got) == 8
            assert all(type(x) is float for x in got)
            # Consistent with the existing 3-output inverse
            az1, az2, s12 = dromic.geodesic_inverse_scalar(*args)
            # (the pyproj backend has no differential solver: full uses the NumPy Karney port)
            assert abs(got[2] - s12) <= 1.5e-8
            assert float(_angdiff(got[0], az1)) <= 1e-10
            assert float(_angdiff(got[1], az2)) <= 1e-10
            # azimuths follow dromic's [0, 360) convention
            assert 0.0 <= got[0] < 360.0 and 0.0 <= got[1] < 360.0
            for ref in refs:
                _assert_full_close(got, ref(*args), dromic.WGS84, f"{be} {args}")


@pytest.mark.parametrize("be", GEOD_BACKENDS)
def test_geodesic_inverse_full_batch_matches_scalar_and_shapes(be: str) -> None:
    la1, lo1, la2, lo2 = _pairs(20261217, 300)
    la1[7] = 95.0  # invalid latitude -> NaN lane
    lo2[9] = np.nan
    with dromic.geodesic_backend(be):  # type: ignore[arg-type]
        res = dromic.geodesic_inverse_full(la1, lo1, la2, lo2)
        assert isinstance(res, tuple) and len(res) == 8
        for arr in res:
            assert isinstance(arr, np.ndarray) and arr.shape == la1.shape
            assert arr.dtype == np.float64
        for i in range(la1.size):
            sc = dromic.geodesic_inverse_full_scalar(
                float(la1[i]), float(lo1[i]), float(la2[i]), float(lo2[i])
            )
            for k, name in enumerate(FULL_NAMES):
                g, r = float(res[k][i]), sc[k]
                if math.isnan(r):
                    assert math.isnan(g), f"{be} {name}[{i}]"
                else:
                    tol = 1e-9 * max(1.0, abs(r)) if name in ("S12", "s12", "m12") else 1e-12
                    assert abs(g - r) <= tol, f"{be} {name}[{i}]: {g} vs {r}"
        assert all(math.isnan(float(a[7])) for a in res)
        assert all(math.isnan(float(a[9])) for a in res)
        # Broadcasting (M,1) x (1,K) and empty
        bm = dromic.geodesic_inverse_full(la1[:5, None], lo1[:5, None], la2[None, :4], 0.0)
        assert all(a.shape == (5, 4) for a in bm)
        e = np.empty(0)
        assert all(a.shape == (0,) for a in dromic.geodesic_inverse_full(e, e, e, e))
        # 0-D / Python floats -> scalars
        z = dromic.geodesic_inverse_full(10.0, 20.0, 30.0, 40.0)
        assert len(z) == 8 and all(np.ndim(x) == 0 for x in z)


@requires_rust
def test_geodesic_inverse_full_numpy_vs_rust_parity() -> None:
    la1, lo1, la2, lo2 = _pairs(20261218, 2000)
    with dromic.geodesic_backend("numpy"):
        ref = dromic.geodesic_inverse_full(la1, lo1, la2, lo2)
    with dromic.geodesic_backend("rust"):
        got = dromic.geodesic_inverse_full(la1, lo1, la2, lo2)
        got_t = dromic.geodesic_inverse_full(la1, lo1, la2, lo2, threads=4)
    for k, name in enumerate(FULL_NAMES):
        np.testing.assert_array_equal(got_t[k], got[k], err_msg=f"threads {name}")
        if name in ("azi1", "azi2"):
            assert float(np.max(_angdiff(got[k], ref[k]))) <= 1e-9, name
        elif name in ("M12", "M21"):
            np.testing.assert_allclose(got[k], ref[k], rtol=0.0, atol=1e-12, err_msg=name)
        elif name == "a12":
            np.testing.assert_allclose(got[k], ref[k], rtol=0.0, atol=1e-10, err_msg=name)
        elif name == "S12":
            np.testing.assert_allclose(got[k], ref[k], rtol=1e-9, atol=0.1, err_msg=name)
        else:
            np.testing.assert_allclose(got[k], ref[k], rtol=0.0, atol=2e-8, err_msg=name)


@pytest.mark.parametrize("ell", ALL_ELLIPSOIDS, ids=ELL_IDS)
@pytest.mark.parametrize("be", GEOD_BACKENDS)
def test_ellipsoid_geodesic_inverse_full_vs_geographiclib(be: str, ell: dromic.Ellipsoid) -> None:
    refs = [r for r in (_full_ref_pygeodesy(ell), _full_ref_geographiclib(ell)) if r is not None]
    la1, lo1, la2, lo2 = _pairs(20261219, 40)
    with dromic.geodesic_backend(be):  # type: ignore[arg-type]
        batch = ell.geodesic_inverse_full(la1, lo1, la2, lo2)
        assert len(batch) == 8
        b3 = ell.geodesic_inverse(la1, lo1, la2, lo2)
        np.testing.assert_allclose(batch[2], b3[2], rtol=0.0, atol=1.5e-8 * ell.a / 6.3e6)
        for i in range(la1.size):
            args = (float(la1[i]), float(lo1[i]), float(la2[i]), float(lo2[i]))
            sc = ell.geodesic_inverse_full_scalar(*args)
            assert len(sc) == 8 and all(type(x) is float for x in sc)
            for k in range(8):
                r = sc[k]
                g = float(batch[k][i])
                assert (math.isnan(g) and math.isnan(r)) or abs(g - r) <= 1e-9 * max(1.0, abs(r))
            for ref in refs:
                _assert_full_close(sc, ref(*args), ell, f"{be} {ell.name} {args}")
    if ell == dromic.WGS84:
        with dromic.geodesic_backend(be):  # type: ignore[arg-type]
            top = dromic.geodesic_inverse_full(la1, lo1, la2, lo2)
        for k in range(8):
            np.testing.assert_array_equal(batch[k], top[k])


@pytest.mark.parametrize("be", GEOD_BACKENDS)
def test_geodesic_inverse_full_sphere_closed_forms(be: str) -> None:
    """On a sphere: m12 = R sin(sigma), M12 = M21 = cos(sigma), a12 = sigma (deg)."""
    sph = dromic.FAI_SPHERE
    r = sph.a
    la1, lo1, la2, lo2 = _pairs(20261220, 50)
    with dromic.geodesic_backend(be):  # type: ignore[arg-type]
        _, _, s12, a12, m12, mm12, mm21, _ = sph.geodesic_inverse_full(la1, lo1, la2, lo2)
    sigma = s12 / r
    np.testing.assert_allclose(a12, np.degrees(sigma), rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(m12, r * np.sin(sigma), rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(mm12, np.cos(sigma), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(mm21, np.cos(sigma), rtol=0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 2. polyline=True on the four polygon functions
# ---------------------------------------------------------------------------

POLYLINES = [
    ([0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 0.0]),
    ([36.85, 50.11, 35.68], [-76.29, -5.53, 139.65]),
    ([10.0, 10.0, 20.0, 20.0], [175.0, -175.0, -175.0, 175.0]),
    ([80.0, 80.0, 80.0, 80.0], [0.0, 90.0, 180.0, -90.0]),
    ([-60.0, 60.0], [10.0, -170.0]),
]


def _check_polyline_result(res: tuple[float, float], ref_perim: float, label: str) -> float:
    area, perim = res
    assert type(area) is float and type(perim) is float, label
    assert area == 0.0 or math.isnan(area), f"{label}: polyline area {area}"
    assert abs(perim - ref_perim) <= 1e-6 * max(1.0, ref_perim / 1e6), (
        f"{label}: {perim} vs {ref_perim}"
    )
    return area


@pytest.mark.parametrize("be", GEOD_BACKENDS)
def test_geodesic_polygon_polyline_perimeter(be: str) -> None:
    areas = set()
    with dromic.geodesic_backend(be):  # type: ignore[arg-type]
        for lats, lons in POLYLINES:
            ref = float(dromic.geodesic_path_length(lats, lons))
            res = dromic.geodesic_polygon_area_perimeter(lats, lons, polyline=True)
            a = _check_polyline_result(res, ref, f"geodesic[{be}] {lats}")
            areas.add("nan" if math.isnan(a) else a)
            closed = dromic.geodesic_polygon_area_perimeter(lats, lons)
            if len(lats) >= 3:
                closing = dromic.geodesic_distance_scalar(lats[-1], lons[-1], lats[0], lons[0])
                assert abs(closed[1] - (res[1] + closing)) <= 1e-6 * max(1.0, closed[1] / 1e6)
            # polyline=False is the default
            assert closed == dromic.geodesic_polygon_area_perimeter(lats, lons, polyline=False)
            ell_res = dromic.WGS84.geodesic_polygon_area_perimeter(lats, lons, polyline=True)
            assert ell_res[1] == res[1] or abs(ell_res[1] - res[1]) <= 1e-9
        # Degenerate inputs
        assert dromic.geodesic_polygon_area_perimeter([], [], polyline=True)[1] == 0.0
        assert dromic.geodesic_polygon_area_perimeter([1.0], [2.0], polyline=True)[1] == 0.0
        bad = dromic.geodesic_polygon_area_perimeter([0.0, 95.0], [0.0, 1.0], polyline=True)
        assert math.isnan(bad[1])
    assert len(areas) == 1, f"polyline area convention not uniform: {areas}"


@requires_pyproj
def test_geodesic_polyline_vs_pyproj_line_length() -> None:
    import pyproj

    geod = pyproj.Geod(ellps="WGS84")
    for be in GEOD_BACKENDS:
        with dromic.geodesic_backend(be):  # type: ignore[arg-type]
            for lats, lons in POLYLINES:
                ref = float(geod.line_length(lons, lats))
                _, perim = dromic.geodesic_polygon_area_perimeter(lats, lons, polyline=True)
                assert abs(perim - ref) <= 1e-6, (be, lats, perim, ref)
    for ell in CUSTOM_ELLIPSOIDS:
        g = pyproj.Geod(a=ell.a, f=ell.f)
        for be in GEOD_BACKENDS:
            with dromic.geodesic_backend(be):  # type: ignore[arg-type]
                for lats, lons in POLYLINES:
                    ref = float(g.line_length(lons, lats))
                    _, perim = ell.geodesic_polygon_area_perimeter(lats, lons, polyline=True)
                    assert abs(perim - ref) <= 1e-6 * max(1.0, ell.a / 6.4e6), (be, ell.name)


def test_geodesic_polyline_vs_pygeodesy_polygonarea() -> None:
    gx = pytest.importorskip("pygeodesy.geodesicx")
    for ell in ALL_ELLIPSOIDS:
        g = gx.GeodesicExact(ell.a, ell.f)
        for lats, lons in POLYLINES:
            p = g.Polygon(True)
            for la, lo in zip(lats, lons, strict=True):
                p.AddPoint(la, lo)
            _, ref_perim, _ = p.Compute()
            for be in GEOD_BACKENDS:
                with dromic.geodesic_backend(be):  # type: ignore[arg-type]
                    _, perim = ell.geodesic_polygon_area_perimeter(lats, lons, polyline=True)
                assert abs(perim - ref_perim) <= 1e-6 * max(1.0, ell.a / 6.4e6), (
                    be,
                    ell.name,
                    lats,
                    perim,
                    ref_perim,
                )


@pytest.mark.parametrize("be", RHUMB_BACKENDS)
def test_rhumb_polygon_polyline_perimeter(be: str) -> None:
    areas = set()
    with dromic.rhumb_backend(be):  # type: ignore[arg-type]
        for lats, lons in POLYLINES:
            ref = float(dromic.rhumb_path_length(lats, lons))
            res = dromic.rhumb_polygon_area_perimeter(lats, lons, polyline=True)
            a = _check_polyline_result(res, ref, f"rhumb[{be}] {lats}")
            areas.add("nan" if math.isnan(a) else a)
            closed = dromic.rhumb_polygon_area_perimeter(lats, lons)
            assert closed == dromic.rhumb_polygon_area_perimeter(lats, lons, polyline=False)
            if len(lats) >= 3:
                closing = dromic.rhumb_distance_scalar(lats[-1], lons[-1], lats[0], lons[0])
                assert abs(closed[1] - (res[1] + closing)) <= 1e-6 * max(1.0, closed[1] / 1e6)
        for ell in ALL_ELLIPSOIDS:
            for lats, lons in POLYLINES:
                ref = float(np.sum(ell.rhumb_distance(lats[:-1], lons[:-1], lats[1:], lons[1:])))
                res = ell.rhumb_polygon_area_perimeter(lats, lons, polyline=True)
                a = _check_polyline_result(res, ref, f"rhumb-ell[{be}] {ell.name} {lats}")
                areas.add("nan" if math.isnan(a) else a)
        assert dromic.rhumb_polygon_area_perimeter([], [], polyline=True)[1] == 0.0
        bad = dromic.rhumb_polygon_area_perimeter([0.0, 95.0], [0.0, 1.0], polyline=True)
        assert math.isnan(bad[1])
    assert len(areas) == 1, f"polyline area convention not uniform: {areas}"


def test_polyline_area_convention_identical_across_backends_and_families() -> None:
    lats, lons = POLYLINES[1]
    conv = set()
    for be in GEOD_BACKENDS:
        with dromic.geodesic_backend(be):  # type: ignore[arg-type]
            a, _ = dromic.geodesic_polygon_area_perimeter(lats, lons, polyline=True)
            conv.add("nan" if math.isnan(a) else a)
            a, _ = dromic.MARS.geodesic_polygon_area_perimeter(lats, lons, polyline=True)
            conv.add("nan" if math.isnan(a) else a)
    for be in RHUMB_BACKENDS:
        with dromic.rhumb_backend(be):  # type: ignore[arg-type]
            a, _ = dromic.rhumb_polygon_area_perimeter(lats, lons, polyline=True)
            conv.add("nan" if math.isnan(a) else a)
            a, _ = dromic.MARS.rhumb_polygon_area_perimeter(lats, lons, polyline=True)
            conv.add("nan" if math.isnan(a) else a)
    assert len(conv) == 1, conv


# ---------------------------------------------------------------------------
# 3. Custom-Ellipsoid loxodrome-orthodrome solvers (5 modes): Rust vs Python
# ---------------------------------------------------------------------------


def _rgi_cases(seed: int, n: int) -> tuple[np.ndarray[Any, Any], ...]:
    rng = np.random.default_rng(seed)
    lat_g = rng.uniform(-60.0, 60.0, n)
    lon_g = rng.uniform(-180.0, 180.0, n)
    azi_g = rng.uniform(0.0, 360.0, n)
    lat_r = lat_g + rng.uniform(-10.0, 10.0, n)
    lon_r = lon_g + rng.uniform(-10.0, 10.0, n)
    azi_r = rng.uniform(0.0, 360.0, n)
    return lat_g, lon_g, azi_g, lat_r, lon_r, azi_r


def _assert_hit_residual(
    ell: dromic.Ellipsoid,
    g0: tuple[float, float, float],
    r0: tuple[float, float, float],
    hit: tuple[float, float, float, float],
    label: str,
    tol_m: float = 1e-3,
) -> None:
    lat, lon, sg, sr = hit
    gla, glo, _ = ell.geodesic_direct_scalar(g0[0], g0[1], g0[2], sg)
    rla, rlo = ell.rhumb_direct_scalar(r0[0], r0[1], r0[2], sr)
    dg = ell.geodesic_distance_scalar(gla, glo, lat, lon)
    dr = ell.geodesic_distance_scalar(rla, rlo, lat, lon)
    assert dg <= tol_m and dr <= tol_m, f"{label}: residual geod={dg} m rhumb={dr} m"


def _assert_hits_parity(a: tuple[Any, ...], b: tuple[Any, ...], label: str) -> None:
    la, loa, sga, sra = (np.asarray(x, dtype=np.float64) for x in a)
    lb, lob, sgb, srb = (np.asarray(x, dtype=np.float64) for x in b)
    assert la.shape == lb.shape, f"{label}: {la.shape} vs {lb.shape}"
    np.testing.assert_array_equal(np.isnan(la), np.isnan(lb), err_msg=label)
    m = ~np.isnan(la)
    np.testing.assert_allclose(la[m], lb[m], rtol=0.0, atol=1e-9, err_msg=f"{label} lat")
    assert float(np.max(_angdiff(loa[m], lob[m]), initial=0.0)) <= 1e-9, f"{label} lon"
    np.testing.assert_allclose(sga[m], sgb[m], rtol=1e-12, atol=1e-6, err_msg=f"{label} s_geod")
    np.testing.assert_allclose(sra[m], srb[m], rtol=1e-12, atol=1e-6, err_msg=f"{label} s_rhumb")


def _per_backend(fn: Callable[[], Any]) -> dict[str, Any]:
    out = {}
    for be in ["numpy", "rust"] if HAS_RUST else ["numpy"]:
        with dromic.geodesic_backend(be):  # type: ignore[arg-type]
            out[be] = fn()
    return out


@pytest.mark.parametrize("ell", CUSTOM_ELLIPSOIDS, ids=CUSTOM_IDS)
def test_ellipsoid_geodesic_rhumb_intersect_parity_and_residuals(ell: dromic.Ellipsoid) -> None:
    cs = _rgi_cases(20261221, 64)
    res = _per_backend(lambda: ell.geodesic_rhumb_intersect(*cs))
    py = res["numpy"]
    if "rust" in res:
        _assert_hits_parity(res["rust"], py, f"{ell.name} intersect")
    lat = np.asarray(py[0])
    assert np.count_nonzero(np.isfinite(lat)) >= 16
    for i in np.flatnonzero(np.isfinite(lat))[:16]:
        g0 = (float(cs[0][i]), float(cs[1][i]), float(cs[2][i]))
        r0 = (float(cs[3][i]), float(cs[4][i]), float(cs[5][i]))
        hit = tuple(float(np.asarray(x)[i]) for x in py)
        _assert_hit_residual(ell, g0, r0, hit, f"{ell.name} intersect[{i}]")  # type: ignore[arg-type]
        for be in res:
            with dromic.geodesic_backend(be):  # type: ignore[arg-type]
                sc = ell.geodesic_rhumb_intersect_scalar(*g0, *r0)
                top = dromic.geodesic_rhumb_intersect_scalar(*g0, *r0, ellipsoid=ell)
            assert sc == top
            np.testing.assert_allclose(sc, [float(np.asarray(x)[i]) for x in res[be]], atol=1e-9)
    # Top-level ellipsoid= matches the method bitwise; WGS84 ellipsoid= matches the default
    for be in res:
        with dromic.geodesic_backend(be):  # type: ignore[arg-type]
            top = dromic.geodesic_rhumb_intersect(*cs, ellipsoid=ell)
            w_def = dromic.geodesic_rhumb_intersect(*cs)
            w_ell = dromic.geodesic_rhumb_intersect(*cs, ellipsoid=dromic.WGS84)
            w_meth = dromic.WGS84.geodesic_rhumb_intersect(*cs)
        for a, b in zip(top, res[be], strict=True):
            np.testing.assert_array_equal(a, b)
        for a, b, c in zip(w_def, w_ell, w_meth, strict=True):
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(a, c)


@pytest.mark.parametrize("ell", CUSTOM_ELLIPSOIDS, ids=CUSTOM_IDS)
def test_ellipsoid_geodesic_rhumb_intersect_next_parity(ell: dromic.Ellipsoid) -> None:
    cs = _rgi_cases(20261222, 48)
    s_min = np.full(cs[0].shape, 2.0e6 * ell.a / 6.4e6)
    res = _per_backend(lambda: ell.geodesic_rhumb_intersect_next(*cs, s_min))
    if "rust" in res:
        _assert_hits_parity(res["rust"], res["numpy"], f"{ell.name} next")
    py = res["numpy"]
    sg = np.asarray(py[2])
    finite = np.isfinite(sg)
    assert np.count_nonzero(finite) >= 8
    assert np.all(sg[finite] >= s_min[finite] - 1e-6)
    for i in np.flatnonzero(finite)[:10]:
        g0 = (float(cs[0][i]), float(cs[1][i]), float(cs[2][i]))
        r0 = (float(cs[3][i]), float(cs[4][i]), float(cs[5][i]))
        hit = tuple(float(np.asarray(x)[i]) for x in py)
        _assert_hit_residual(ell, g0, r0, hit, f"{ell.name} next[{i}]")  # type: ignore[arg-type]
        for be in res:
            with dromic.geodesic_backend(be):  # type: ignore[arg-type]
                sc = ell.geodesic_rhumb_intersect_next_scalar(*g0, *r0, float(s_min[i]))
            np.testing.assert_allclose(sc, [float(np.asarray(x)[i]) for x in res[be]], atol=1e-9)


@pytest.mark.parametrize("ell", CUSTOM_ELLIPSOIDS, ids=CUSTOM_IDS)
def test_ellipsoid_geodesic_rhumb_intersections_within_parity(ell: dromic.Ellipsoid) -> None:
    scale = ell.a / 6_378_137.0
    cases = [
        (0.0, 0.0, 30.0, 10.0, -20.0, 80.0, 3.0e7 * scale, None),
        (40.0, -30.0, 60.0, 45.0, -10.0, 270.0, 2.0e7 * scale, 5.0e6 * scale),
        (-20.0, 100.0, 135.0, -25.0, 95.0, 89.0, 4.0e7 * scale, None),
    ]
    for lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, smax, srmax in cases:

        def _run(
            a: tuple[float, ...] = (lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, smax),
            srm: float | None = srmax,
        ) -> Any:
            return ell.geodesic_rhumb_intersections_within(*a, s_rhumb_max=srm, max_hits=64)

        res = _per_backend(_run)
        py = res["numpy"]
        assert np.asarray(py[0]).size >= 1, (ell.name, lat_g, lon_g)
        if "rust" in res:
            _assert_hits_parity(res["rust"], py, f"{ell.name} within")
        sg = np.asarray(py[2])
        assert np.all(np.diff(sg) >= 0.0) and np.all((sg >= 0.0) & (sg <= smax))
        for i in range(np.asarray(py[0]).size):
            hit = tuple(float(np.asarray(x)[i]) for x in py)
            _assert_hit_residual(  # type: ignore[arg-type]
                ell, (lat_g, lon_g, azi_g), (lat_r, lon_r, azi_r), hit, f"{ell.name} within[{i}]"
            )
        with dromic.geodesic_backend("numpy"):
            top = dromic.geodesic_rhumb_intersections_within(
                lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, smax,
                s_rhumb_max=srmax, max_hits=64, ellipsoid=ell,
            )  # fmt: skip
        for a, b in zip(top, py, strict=True):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("ell", CUSTOM_ELLIPSOIDS, ids=CUSTOM_IDS)
def test_ellipsoid_geodesic_rhumb_segment_intersect_parity(ell: dromic.Ellipsoid) -> None:
    rng = np.random.default_rng(20261223)
    n = 64
    g1a, g1o = rng.uniform(-50, 50, n), rng.uniform(-60, 60, n)
    g2a, g2o = g1a + rng.uniform(-20, 20, n), g1o + rng.uniform(-30, 30, n)
    r1a, r1o = rng.uniform(-50, 50, n), rng.uniform(-60, 60, n)
    # Rhumb segments aimed through the geodesic segment's midpoint so most pairs cross
    r2a = 2.0 * (0.5 * (g1a + g2a)) - r1a
    r2o = 2.0 * (0.5 * (g1o + g2o)) - r1o
    np.clip(r2a, -80.0, 80.0, out=r2a)
    args = (g1a, g1o, g2a, g2o, r1a, r1o, r2a, r2o)
    res = _per_backend(lambda: ell.geodesic_rhumb_segment_intersect(*args))
    if "rust" in res:
        _assert_hits_parity(res["rust"], res["numpy"], f"{ell.name} segment")
    py = res["numpy"]
    lat = np.asarray(py[0])
    finite = np.flatnonzero(np.isfinite(lat))
    assert finite.size >= 16
    for i in finite[:12]:
        a = tuple(float(x[i]) for x in args)
        az_g, _, sg_len = ell.geodesic_inverse_scalar(a[0], a[1], a[2], a[3])
        az_r, sr_len = ell.rhumb_inverse_scalar(a[4], a[5], a[6], a[7])
        hit = tuple(float(np.asarray(x)[i]) for x in py)
        assert -1e-6 <= hit[2] <= sg_len + 1e-6 and -1e-6 <= hit[3] <= sr_len + 1e-6
        _assert_hit_residual(  # type: ignore[arg-type]
            ell, (a[0], a[1], az_g), (a[4], a[5], az_r), hit, f"{ell.name} seg[{i}]"
        )
        for be in res:
            with dromic.geodesic_backend(be):  # type: ignore[arg-type]
                sc = ell.geodesic_rhumb_segment_intersect_scalar(*a)
                allh = ell.geodesic_rhumb_segment_intersections(*a)
            np.testing.assert_allclose(sc, [float(np.asarray(x)[i]) for x in res[be]], atol=1e-9)
            # First of all intersections is the segment_intersect answer
            assert np.asarray(allh[0]).size >= 1
            np.testing.assert_allclose(
                [float(np.asarray(x)[0]) for x in allh], sc, rtol=1e-12, atol=1e-9
            )
    # segment_intersections parity on a two-crossing configuration (great-circle vs parallel)
    two = (10.0, -40.0, 10.0, 40.0, 12.0, -50.0, 12.0, 50.0)
    res2 = _per_backend(lambda: ell.geodesic_rhumb_segment_intersections(*two))
    assert np.asarray(res2["numpy"][0]).size == 2
    if "rust" in res2:
        _assert_hits_parity(res2["rust"], res2["numpy"], f"{ell.name} segment_intersections")


# ---------------------------------------------------------------------------
# 4. Ellipsoid.geodesic_{cdist,pdist,leg_lengths,path_length,intermediate} + GeodesicLine
# ---------------------------------------------------------------------------


def _pts(seed: int, n: int) -> np.ndarray[Any, Any]:
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.uniform(-80, 80, n), rng.uniform(-180, 180, n)])


@pytest.mark.parametrize("ell", ALL_ELLIPSOIDS, ids=ELL_IDS)
@pytest.mark.parametrize("be", GEOD_BACKENDS)
def test_ellipsoid_geodesic_matrices_and_polylines(be: str, ell: dromic.Ellipsoid) -> None:
    p1 = _pts(1, 7)
    p2 = _pts(2, 5)
    with dromic.geodesic_backend(be):  # type: ignore[arg-type]
        ref_c = np.array(
            [[ell.geodesic_distance_scalar(a[0], a[1], b[0], b[1]) for b in p2] for a in p1]
        )
        cd = ell.geodesic_cdist(p1, p2)
        assert cd.shape == (7, 5)
        np.testing.assert_allclose(cd, ref_c, rtol=0.0, atol=1e-8 * max(1.0, ell.a / 6.4e6))
        cd_ll = ell.geodesic_cdist(p1[:, ::-1], p2[:, ::-1], order="lonlat")
        np.testing.assert_array_equal(cd_ll, cd)
        out = np.empty((7, 5))
        assert ell.geodesic_cdist(p1, p2, out=out) is out
        np.testing.assert_array_equal(out, cd)
        np.testing.assert_array_equal(ell.geodesic_cdist(p1, p2, threads=3), cd)

        sq = ell.geodesic_pdist(p1)
        assert sq.shape == (7, 7)
        np.testing.assert_array_equal(np.diag(sq), np.zeros(7))
        np.testing.assert_array_equal(sq, sq.T)
        ref_sq = np.array(
            [[ell.geodesic_distance_scalar(a[0], a[1], b[0], b[1]) for b in p1] for a in p1]
        )
        np.testing.assert_allclose(sq, ref_sq, rtol=0.0, atol=1e-8 * max(1.0, ell.a / 6.4e6))
        cond = ell.geodesic_pdist(p1, condensed=True)
        iu = np.triu_indices(7, k=1)
        np.testing.assert_array_equal(cond, sq[iu])
        np.testing.assert_array_equal(ell.geodesic_pdist(p1, threads=4), sq)

        lats, lons = p1[:, 0], p1[:, 1]
        legs = ell.geodesic_leg_lengths(lats, lons)
        ref_legs = ell.geodesic_distance(lats[:-1], lons[:-1], lats[1:], lons[1:])
        np.testing.assert_allclose(legs, ref_legs, rtol=0.0, atol=1e-8 * max(1.0, ell.a / 6.4e6))
        np.testing.assert_array_equal(ell.geodesic_leg_lengths(lats, lons, threads=2), legs)
        path = ell.geodesic_path_length(lats, lons)
        assert isinstance(path, float)
        assert abs(path - float(np.sum(legs))) <= 1e-6
        assert ell.geodesic_path_length(lats, lons, threads=2) == path
        assert ell.geodesic_leg_lengths([], []).shape == (0,)
        assert ell.geodesic_path_length([1.0], [2.0]) == 0.0

        ila, ilo = ell.geodesic_intermediate(36.85, -76.29, 50.11, -5.53, n_points=9)
        assert ila.shape == (9,) and ilo.shape == (9,)
        az1, _, s12 = ell.geodesic_inverse_scalar(36.85, -76.29, 50.11, -5.53)
        ref_la, ref_lo, _ = ell.geodesic_direct(36.85, -76.29, az1, np.linspace(0.0, s12, 9))
        np.testing.assert_allclose(ila, ref_la, rtol=0.0, atol=1e-9)
        assert float(np.max(_angdiff(ilo, ref_lo))) <= 1e-9
        mla, _ = ell.geodesic_intermediate(
            36.85, -76.29, 50.11, -5.53, max_del_s=250_000.0, include_start=False
        )
        assert mla.size >= int(s12 // 250_000.0)

        if ell == dromic.WGS84:
            np.testing.assert_array_equal(cd, dromic.geodesic_cdist(p1, p2))
            np.testing.assert_array_equal(sq, dromic.geodesic_pdist(p1))
            np.testing.assert_array_equal(legs, dromic.geodesic_leg_lengths(lats, lons))
            tla, tlo = dromic.geodesic_intermediate(36.85, -76.29, 50.11, -5.53, n_points=9)
            np.testing.assert_array_equal(ila, tla)
            np.testing.assert_array_equal(ilo, tlo)


@requires_rust
@pytest.mark.parametrize("ell", CUSTOM_ELLIPSOIDS, ids=CUSTOM_IDS)
def test_ellipsoid_geodesic_matrices_numpy_vs_rust(ell: dromic.Ellipsoid) -> None:
    p = _pts(3, 40)
    tol = 2e-8 * max(1.0, ell.a / 6.4e6)
    r = {}
    for be in ("numpy", "rust"):
        with dromic.geodesic_backend(be):  # type: ignore[arg-type]
            r[be] = (
                ell.geodesic_cdist(p[:20], p[20:]),
                ell.geodesic_pdist(p, condensed=True),
                ell.geodesic_leg_lengths(p[:, 0], p[:, 1]),
                np.asarray(ell.geodesic_path_length(p[:, 0], p[:, 1])),
                *ell.geodesic_intermediate(10.0, 20.0, -30.0, 150.0, n_points=17),
            )
    for k, (a, b) in enumerate(zip(r["numpy"], r["rust"], strict=True)):
        np.testing.assert_allclose(b, a, rtol=1e-14, atol=tol if k < 4 else 1e-9, err_msg=str(k))


@pytest.mark.parametrize("ell", ALL_ELLIPSOIDS, ids=ELL_IDS)
@pytest.mark.parametrize("be", GEOD_BACKENDS)
def test_geodesic_line_with_ellipsoid(be: str, ell: dromic.Ellipsoid) -> None:
    s = np.linspace(-3.0e6, 9.0e6, 25) * ell.a / 6_378_137.0
    with dromic.geodesic_backend(be):  # type: ignore[arg-type]
        gl = dromic.GeodesicLine(36.85, -76.29, 47.0, ellipsoid=ell)
        la, lo, az = gl.position(s)
        rla, rlo, raz = ell.geodesic_direct(36.85, -76.29, 47.0, s)
        np.testing.assert_allclose(la, rla, rtol=0.0, atol=1e-9)
        assert float(np.max(_angdiff(lo, rlo))) <= 1e-9
        assert float(np.max(_angdiff(az, raz))) <= 1e-9
        ps = gl.position_scalar(float(s[3]))
        assert abs(ps[0] - la[3]) <= 1e-9 and float(_angdiff(ps[1], lo[3])) <= 1e-9

        line, s12 = dromic.GeodesicLine.from_inverse(10.0, 20.0, -35.0, 120.0, ellipsoid=ell)
        az1, _, ref_s12 = ell.geodesic_inverse_scalar(10.0, 20.0, -35.0, 120.0)
        assert abs(s12 - ref_s12) <= 1e-8 * max(1.0, ell.a / 6.4e6)
        assert float(_angdiff(line.azi1, az1)) <= 1e-12
        end = line.position_scalar(s12)
        assert abs(end[0] - -35.0) <= 1e-9 and float(_angdiff(end[1], 120.0)) <= 1e-9

        if ell == dromic.WGS84:
            d_la, d_lo, d_az = dromic.GeodesicLine(36.85, -76.29, 47.0).position(s)
            np.testing.assert_array_equal(la, d_la)
            np.testing.assert_array_equal(lo, d_lo)
            np.testing.assert_array_equal(az, d_az)


@requires_rust
@pytest.mark.parametrize("ell", CUSTOM_ELLIPSOIDS, ids=CUSTOM_IDS)
def test_geodesic_line_ellipsoid_numpy_vs_rust(ell: dromic.Ellipsoid) -> None:
    s = np.linspace(0.0, 2.0e7, 41) * ell.a / 6_378_137.0
    r = {}
    for be in ("numpy", "rust"):
        with dromic.geodesic_backend(be):  # type: ignore[arg-type]
            _line, s12 = dromic.GeodesicLine.from_inverse(-5.0, 10.0, 40.0, -150.0, ellipsoid=ell)
            r[be] = (*dromic.GeodesicLine(1.0, 2.0, 33.0, ellipsoid=ell).position(s), s12)
    np.testing.assert_allclose(r["rust"][0], r["numpy"][0], rtol=0.0, atol=1e-9)
    assert float(np.max(_angdiff(r["rust"][1], r["numpy"][1]))) <= 1e-9
    assert float(np.max(_angdiff(r["rust"][2], r["numpy"][2]))) <= 1e-9
    assert abs(r["rust"][3] - r["numpy"][3]) <= 1e-8 * max(1.0, ell.a / 6.4e6)


@pytest.mark.parametrize("ell", ALL_ELLIPSOIDS, ids=ELL_IDS)
@pytest.mark.parametrize("be", GEOD_BACKENDS)
def test_ellipsoid_geodesic_out_and_threads(be: str, ell: dromic.Ellipsoid) -> None:
    la1, lo1, la2, lo2 = _pairs(20261224, 3000)
    with dromic.geodesic_backend(be):  # type: ignore[arg-type]
        ref_inv = ell.geodesic_inverse(la1, lo1, la2, lo2)
        outs = (np.empty_like(la1), np.empty_like(la1), np.empty_like(la1))
        res = ell.geodesic_inverse(la1, lo1, la2, lo2, out=outs, threads=4)
        assert all(r is o for r, o in zip(res, outs, strict=True))
        for g, r in zip(outs, ref_inv, strict=True):
            np.testing.assert_array_equal(g, r)
        t1 = ell.geodesic_inverse(la1, lo1, la2, lo2, threads=1)
        for g, r in zip(t1, ref_inv, strict=True):
            np.testing.assert_array_equal(g, r)

        ref_dir = ell.geodesic_direct(la1, lo1, ref_inv[0], ref_inv[2])
        douts = (np.empty_like(la1), np.empty_like(la1), np.empty_like(la1))
        dres = ell.geodesic_direct(la1, lo1, ref_inv[0], ref_inv[2], out=douts, threads=3)
        assert all(r is o for r, o in zip(dres, douts, strict=True))
        for g, r in zip(douts, ref_dir, strict=True):
            np.testing.assert_array_equal(g, r)

        for meth, idx in (("geodesic_distance", 2), ("geodesic_azimuth", 0)):
            fn = getattr(ell, meth)
            buf = np.empty_like(la1)
            assert fn(la1, lo1, la2, lo2, out=buf, threads=2) is buf
            np.testing.assert_array_equal(buf, ref_inv[idx])
            np.testing.assert_array_equal(fn(la1, lo1, la2, lo2, threads=1), ref_inv[idx])

        with pytest.raises(ValueError, match="threads"):
            ell.geodesic_distance(la1, lo1, la2, lo2, threads=0)
        with pytest.raises(ValueError, match="C-contiguous"):
            ell.geodesic_distance(la1, lo1, la2, lo2, out=np.empty(2 * la1.size)[::2])
        with pytest.raises(TypeError):
            ell.geodesic_distance(la1, lo1, la2, lo2, out=np.empty(la1.size, np.float32))
        ro = np.empty_like(la1)
        ro.setflags(write=False)
        with pytest.raises(ValueError, match="writeable"):
            ell.geodesic_distance(la1, lo1, la2, lo2, out=ro)


def test_threads_kwarg_on_polyline_helpers() -> None:
    p = _pts(5, 4000)
    lats, lons = p[:, 0], p[:, 1]
    q_la = np.array([10.0, -20.0, 45.0])
    q_lo = np.array([30.0, 100.0, -60.0])
    for be in RHUMB_BACKENDS:
        with dromic.rhumb_backend(be):  # type: ignore[arg-type]
            l1 = dromic.rhumb_leg_lengths(lats, lons, threads=1)
            np.testing.assert_array_equal(dromic.rhumb_leg_lengths(lats, lons, threads=4), l1)
            np.testing.assert_array_equal(dromic.rhumb_leg_lengths(lats, lons), l1)
            p1 = dromic.rhumb_path_length(lats, lons, threads=1)
            assert dromic.rhumb_path_length(lats, lons, threads=4) == p1
            n1 = dromic.rhumb_nearest_on_path(lats[:200], lons[:200], q_la, q_lo, threads=1)
            n4 = dromic.rhumb_nearest_on_path(lats[:200], lons[:200], q_la, q_lo, threads=4)
            for a, b in zip(n1, n4, strict=True):
                np.testing.assert_array_equal(a, b)
            with pytest.raises(ValueError, match="threads"):
                dromic.rhumb_leg_lengths(lats, lons, threads=0)
    for be in GEOD_BACKENDS:
        with dromic.geodesic_backend(be):  # type: ignore[arg-type]
            g1 = dromic.geodesic_leg_lengths(lats, lons, threads=1)
            np.testing.assert_array_equal(dromic.geodesic_leg_lengths(lats, lons, threads=4), g1)
            gp1 = dromic.geodesic_path_length(lats, lons, threads=1)
            assert dromic.geodesic_path_length(lats, lons, threads=4) == gp1
            n1 = dromic.geodesic_nearest_on_path(lats[:200], lons[:200], q_la, q_lo, threads=1)
            n4 = dromic.geodesic_nearest_on_path(lats[:200], lons[:200], q_la, q_lo, threads=4)
            for a, b in zip(n1, n4, strict=True):
                np.testing.assert_array_equal(a, b)
            with pytest.raises(ValueError, match="threads"):
                dromic.geodesic_path_length(lats, lons, threads=0)


# ---------------------------------------------------------------------------
# 5. rhumb_cross_track / rhumb_nearest_on_path dispatch off the *rhumb* backend
# ---------------------------------------------------------------------------


@requires_rust
def test_rhumb_cross_track_and_nearest_follow_rhumb_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import dromic._lines as lines_mod

    rng = np.random.default_rng(20261225)
    n = 500
    a = [rng.uniform(-60, 60, n), rng.uniform(-180, 180, n)]
    b = [a[0] + rng.uniform(-10, 10, n), a[1] + rng.uniform(-10, 10, n)]
    c = [0.5 * (a[0] + b[0]) + rng.uniform(-5, 5, n), 0.5 * (a[1] + b[1]) + rng.uniform(-5, 5, n)]
    path_la = np.linspace(-40.0, 40.0, 30)
    path_lo = np.linspace(-100.0, 100.0, 30) + 5.0 * np.sin(np.arange(30))

    def _run() -> tuple[Any, ...]:
        x, at = dromic.rhumb_cross_track(a[0], a[1], b[0], b[1], c[0], c[1])
        xc, atc = dromic.rhumb_cross_track(a[0], a[1], b[0], b[1], c[0], c[1], clamp=True)
        xs = dromic.rhumb_cross_track_scalar(10.0, 20.0, 30.0, 40.0, 25.0, 25.0)
        nn = dromic.rhumb_nearest_on_path(path_la, path_lo, c[0][:50], c[1][:50])
        return (x, at, xc, atc, np.asarray(xs), *nn)

    # 1. Dispatch bundle follows rhumb_backend, NOT geodesic_backend
    with dromic.rhumb_backend("numpy"), dromic.geodesic_backend("rust"):
        lb = lines_mod._active_lines_bundle()
        assert lb.rhumb_xtd_scalar is None
        assert lb.rhumb_xtd_batch is None
        assert lb.rhumb_nearest_on_path_full_scalar is None
        assert lb.rhumb_nearest_on_path_full is None
        # Confirm pure-Python implementations actually execute even with geodesic_backend="rust"
        hits = {"xtd": 0, "nearest": 0}
        real_xtd = lines_mod._rhumb_cross_track_from_line
        real_near = lines_mod._nearest_on_path_rhumb_batch

        def _spy_xtd(*args: Any, **kwargs: Any) -> Any:
            hits["xtd"] += 1
            return real_xtd(*args, **kwargs)

        def _spy_near(*args: Any, **kwargs: Any) -> Any:
            hits["nearest"] += 1
            return real_near(*args, **kwargs)

        monkeypatch.setattr(lines_mod, "_rhumb_cross_track_from_line", _spy_xtd)
        monkeypatch.setattr(lines_mod, "_nearest_on_path_rhumb_batch", _spy_near)
        dromic.rhumb_cross_track_scalar(10.0, 20.0, 30.0, 40.0, 25.0, 25.0)
        assert hits["xtd"] == 1
        dromic.rhumb_nearest_on_path(path_la, path_lo, c[0][:10], c[1][:10])
        assert hits["nearest"] == 1
        monkeypatch.undo()

    with dromic.rhumb_backend("rust"), dromic.geodesic_backend("numpy"):
        lb_rs = lines_mod._active_lines_bundle()
        assert lb_rs.rhumb_xtd_scalar is not None
        assert lb_rs.rhumb_xtd_batch is not None
        assert lb_rs.rhumb_nearest_on_path_full_scalar is not None
        assert lb_rs.rhumb_nearest_on_path_full is not None

    # 2. Cross-backend numerical parity & Rust invariance across geodesic_backend
    results = {}
    for rb in ("numpy", "rust"):
        for gb in GEOD_BACKENDS:
            with dromic.rhumb_backend(rb), dromic.geodesic_backend(gb):  # type: ignore[arg-type]
                results[(rb, gb)] = _run()

    for gb in GEOD_BACKENDS:
        for k, (g, r) in enumerate(
            zip(results[("rust", gb)], results[("rust", "rust")], strict=True)
        ):
            np.testing.assert_array_equal(g, r, err_msg=f"rhumb=rust geod={gb} [{k}]")
        for k in range(5):
            np.testing.assert_allclose(
                results[("numpy", gb)][k],
                results[("rust", "rust")][k],
                rtol=1e-9,
                atol=1e-5,
                err_msg=f"rhumb=numpy geod={gb} vs rust [{k}]",
            )


# ---------------------------------------------------------------------------
# 6. SIMD tail 0-ULP contract: N=1 exact scalar; N=2..17, 31..33, 63..65
#    zero tail cliff (prefix-invariant 0-ULP) + cross-ISA 0-ULP + 1T==MT 0-ULP
# ---------------------------------------------------------------------------

TAIL_SIZES = [*range(2, 18), 31, 32, 33, 63, 64, 65]


def _same_bits(got: tuple[Any, ...], ref: tuple[Any, ...], label: str) -> None:
    for g, r in zip(got, ref, strict=True):
        gf, rf = float(g), float(r)
        same = (gf == rf and math.copysign(1.0, gf) == math.copysign(1.0, rf)) or (
            gf != gf and rf != rf
        )
        assert same, f"{label}: {gf!r} != {rf!r} ({gf.hex()} vs {rf.hex()})"


def _tail_fixture(n: int) -> tuple[np.ndarray[Any, Any], ...]:
    rng = np.random.default_rng(20260800)
    la1 = rng.uniform(-89.0, 89.0, n)
    lo1 = rng.uniform(-180.0, 180.0, n)
    la2 = rng.uniform(-89.0, 89.0, n)
    lo2 = rng.uniform(-180.0, 180.0, n)
    az = rng.uniform(0.0, 360.0, n)
    s = rng.uniform(-1.5e7, 1.5e7, n)
    if n >= 3:
        la2[1], lo2[1] = la1[1], lo1[1]  # coincident lane
        la1[2] = 90.0  # pole lane
    return la1, lo1, la2, lo2, az, s


def _run_rust_8(
    la1: np.ndarray[Any, Any],
    lo1: np.ndarray[Any, Any],
    la2: np.ndarray[Any, Any],
    lo2: np.ndarray[Any, Any],
    az: np.ndarray[Any, Any],
    s: np.ndarray[Any, Any],
    *,
    threads: int | None = None,
) -> dict[str, tuple[np.ndarray[Any, Any], ...]]:
    kw: dict[str, Any] = {} if threads is None else {"threads": threads}
    return {
        "rhumb_inverse": dromic.rhumb_inverse(la1, lo1, la2, lo2, **kw),
        "rhumb_distance": (dromic.rhumb_distance(la1, lo1, la2, lo2, **kw),),
        "rhumb_azimuth": (dromic.rhumb_azimuth(la1, lo1, la2, lo2, **kw),),
        "rhumb_direct": dromic.rhumb_direct(la1, lo1, az, s, **kw),
        "geodesic_inverse": dromic.geodesic_inverse(la1, lo1, la2, lo2, **kw),
        "geodesic_distance": (dromic.geodesic_distance(la1, lo1, la2, lo2, **kw),),
        "geodesic_azimuth": (dromic.geodesic_azimuth(la1, lo1, la2, lo2, **kw),),
        "geodesic_direct": dromic.geodesic_direct(la1, lo1, az, s, **kw),
    }


@requires_rust
def test_rust_simd_n1_batch_bitwise_equals_scalar() -> None:
    """N == 1 batch dispatches to the exact libm scalar kernel (0-ULP == *_scalar)."""
    import dromic.rust as drs

    la1, lo1, la2, lo2, az, s = _tail_fixture(16)
    with dromic.rhumb_backend("rust", parallel=False), dromic.geodesic_backend("rust"):
        for i in range(16):
            sl = slice(i, i + 1)
            out = _run_rust_8(la1[sl], lo1[sl], la2[sl], lo2[sl], az[sl], s[sl])
            p = (float(la1[i]), float(lo1[i]), float(la2[i]), float(lo2[i]))
            q = (float(la1[i]), float(lo1[i]), float(az[i]), float(s[i]))
            _same_bits(
                tuple(a[0] for a in out["rhumb_inverse"]),
                dromic.rhumb_inverse_scalar(*p),
                f"r_inv[{i}]",
            )
            _same_bits(
                tuple(a[0] for a in out["rhumb_distance"]),
                (drs.rhumb_distance_scalar(*p),),
                f"r_dist[{i}]",
            )
            _same_bits(
                tuple(a[0] for a in out["rhumb_azimuth"]),
                (drs.rhumb_azimuth_scalar(*p),),
                f"r_azi[{i}]",
            )
            _same_bits(
                tuple(a[0] for a in out["rhumb_direct"]),
                dromic.rhumb_direct_scalar(*q),
                f"r_dir[{i}]",
            )
            _same_bits(
                tuple(a[0] for a in out["geodesic_inverse"]),
                dromic.geodesic_inverse_scalar(*p),
                f"g_inv[{i}]",
            )
            _same_bits(
                tuple(a[0] for a in out["geodesic_distance"]),
                (drs.geodesic_distance_scalar(*p),),
                f"g_dist[{i}]",
            )
            _same_bits(
                tuple(a[0] for a in out["geodesic_azimuth"]),
                (drs.geodesic_azimuth_scalar(*p),),
                f"g_azi[{i}]",
            )
            _same_bits(
                tuple(a[0] for a in out["geodesic_direct"]),
                dromic.geodesic_direct_scalar(*q),
                f"g_dir[{i}]",
            )


@requires_rust
@pytest.mark.parametrize("n", TAIL_SIZES)
def test_rust_simd_tail_zero_cliff_prefix_invariance_and_accuracy(n: int) -> None:
    """Every N >= 2 uses the uniform stack-padded SIMD tail: 0-ULP prefix-invariant vs N=65."""
    la1, lo1, la2, lo2, az, s = _tail_fixture(65)
    with dromic.rhumb_backend("rust", parallel=False), dromic.geodesic_backend("rust"):
        ref65 = _run_rust_8(la1, lo1, la2, lo2, az, s)
        got = _run_rust_8(la1[:n], lo1[:n], la2[:n], lo2[:n], az[:n], s[:n])
        got_t = _run_rust_8(la1[:n], lo1[:n], la2[:n], lo2[:n], az[:n], s[:n], threads=4)
        for op, tup in got.items():
            for k, (g, r65, gt) in enumerate(zip(tup, ref65[op], got_t[op], strict=True)):
                assert g.shape == (n,)
                np.testing.assert_array_equal(g, r65[:n], err_msg=f"{op}[{k}] n={n} vs n=65")
                np.testing.assert_array_equal(g, gt, err_msg=f"{op}[{k}] n={n} 1T vs 4T")
                # Check sign bit on zeros too
                _same_bits(tuple(g), tuple(r65[:n]), f"{op}[{k}] n={n} bits")

        # Accuracy vs libm scalar (<= 1.5e-8 m / <= 1e-10 deg; NaN lanes match)
        def _close_or_nan(g: float, r: float, tol: float, *, angle: bool = False) -> None:
            if math.isnan(r):
                assert math.isnan(g)
            elif angle:
                assert float(_angdiff(g, r)) <= tol
            else:
                assert abs(g - r) <= tol

        for i in range(n):
            p = (float(la1[i]), float(lo1[i]), float(la2[i]), float(lo2[i]))
            q = (float(la1[i]), float(lo1[i]), float(az[i]), float(s[i]))
            r_az, r_s = dromic.rhumb_inverse_scalar(*p)
            _close_or_nan(float(got["rhumb_inverse"][0][i]), r_az, 1e-10, angle=True)
            _close_or_nan(float(got["rhumb_inverse"][1][i]), r_s, 1.5e-8)
            r_la, r_lo = dromic.rhumb_direct_scalar(*q)
            _close_or_nan(float(got["rhumb_direct"][0][i]), r_la, 1e-10)
            _close_or_nan(float(got["rhumb_direct"][1][i]), r_lo, 1e-10, angle=True)
            g_a1, g_a2, g_s = dromic.geodesic_inverse_scalar(*p)
            _close_or_nan(float(got["geodesic_inverse"][0][i]), g_a1, 1e-10, angle=True)
            _close_or_nan(float(got["geodesic_inverse"][1][i]), g_a2, 1e-10, angle=True)
            _close_or_nan(float(got["geodesic_inverse"][2][i]), g_s, 1.5e-8)
            g_la, g_lo, g_az2 = dromic.geodesic_direct_scalar(*q)
            _close_or_nan(float(got["geodesic_direct"][0][i]), g_la, 1e-10)
            _close_or_nan(float(got["geodesic_direct"][1][i]), g_lo, 1e-10, angle=True)
            _close_or_nan(float(got["geodesic_direct"][2][i]), g_az2, 1e-10, angle=True)


@requires_rust
def test_rust_simd_tail_cross_isa_scalar_vs_native_zero_ulp(tmp_path: Path) -> None:
    """``DROMIC_SIMD=scalar`` matches the host SIMD ISA bit-for-bit across N = 1..17, 31..33."""
    import os

    script = """\
import sys, numpy as np, dromic
out_path = sys.argv[1]
rng = np.random.default_rng(20260800)
la1 = rng.uniform(-89.0, 89.0, 33)
lo1 = rng.uniform(-180.0, 180.0, 33)
la2 = rng.uniform(-89.0, 89.0, 33)
lo2 = rng.uniform(-180.0, 180.0, 33)
az = rng.uniform(0.0, 360.0, 33)
s = rng.uniform(-1.5e7, 1.5e7, 33)
la2[1], lo2[1] = la1[1], lo1[1]
la1[2] = 90.0
data = {}
with dromic.rhumb_backend("rust", parallel=False), dromic.geodesic_backend("rust"):
    for n in (*range(1, 18), 31, 32, 33):
        a, b = dromic.rhumb_inverse(la1[:n], lo1[:n], la2[:n], lo2[:n])
        c, d = dromic.rhumb_direct(la1[:n], lo1[:n], az[:n], s[:n])
        e, f, g = dromic.geodesic_inverse(la1[:n], lo1[:n], la2[:n], lo2[:n])
        h, j, k = dromic.geodesic_direct(la1[:n], lo1[:n], az[:n], s[:n])
        for key, arr in (
            ("ri_az", a), ("ri_s", b), ("rd_la", c), ("rd_lo", d),
            ("gi_a1", e), ("gi_a2", f), ("gi_s", g), ("gd_la", h), ("gd_lo", j), ("gd_az", k),
        ):
            data[f"{key}_{n}"] = arr.view(np.uint64)
np.savez(out_path, **data)
"""
    p_scalar = tmp_path / "scalar.npz"
    p_native = tmp_path / "native.npz"
    env_scalar = {**os.environ, "DROMIC_SIMD": "scalar"}
    env_native = {k: v for k, v in os.environ.items() if k != "DROMIC_SIMD"}
    for env, out_p in ((env_scalar, p_scalar), (env_native, p_native)):
        proc = subprocess.run(
            [sys.executable, "-c", script, str(out_p)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
    with np.load(p_scalar) as ds, np.load(p_native) as dn:
        assert set(ds.files) == set(dn.files)
        for key in ds.files:
            np.testing.assert_array_equal(dn[key], ds[key], err_msg=f"cross-ISA mismatch on {key}")


# ---------------------------------------------------------------------------
# 7. Exports
# ---------------------------------------------------------------------------


def test_geoarrow_point_array_public_export() -> None:
    from dromic import _interop

    assert "GeoArrowPointArray" in dromic.__all__
    assert dromic.GeoArrowPointArray is _interop.GeoArrowPointArray
    assert _interop._GeoArrowPointArray is _interop.GeoArrowPointArray  # back-compat alias
    arr = dromic.to_geoarrow([[10.0, 20.0], [30.0, 40.0]])
    assert isinstance(arr, dromic.GeoArrowPointArray)
    assert len(arr) == 2
    assert "GeoArrowPointArray" in repr(arr)
    for name in (
        "geodesic_inverse_full",
        "geodesic_inverse_full_scalar",
    ):
        assert name in dromic.__all__ and callable(getattr(dromic, name))
    for meth in (
        "geodesic_inverse_full",
        "geodesic_inverse_full_scalar",
        "geodesic_rhumb_intersect",
        "geodesic_rhumb_intersect_scalar",
        "geodesic_rhumb_intersect_next",
        "geodesic_rhumb_intersect_next_scalar",
        "geodesic_rhumb_intersections_within",
        "geodesic_rhumb_segment_intersect",
        "geodesic_rhumb_segment_intersect_scalar",
        "geodesic_rhumb_segment_intersections",
        "geodesic_cdist",
        "geodesic_pdist",
        "geodesic_leg_lengths",
        "geodesic_path_length",
        "geodesic_intermediate",
    ):
        assert callable(getattr(dromic.Ellipsoid, meth, None)), f"Ellipsoid.{meth} missing"


@requires_rust
def test_dromic_rs_abi_v4_and_new_bindings() -> None:
    import dromic_rs

    assert dromic_rs.__abi_version__ == 4
    assert dromic_rs.__version__ == dromic.__version__ == "0.8.0"
    for name in (
        "geodesic_inverse_full_scalar",
        "geodesic_inverse_full_ellipsoid_scalar",
        "geodesic_inverse_full_batch",
        "geodesic_inverse_full_ellipsoid_batch",
        "geodesic_cdist_ellipsoid",
        "geodesic_pdist_ellipsoid",
        "geodesic_leg_lengths_ellipsoid",
        "geodesic_path_length_ellipsoid",
        "pack_geodesic_line_ellipsoid",
        "pack_geodesic_line_from_inverse",
        "pack_geodesic_line_from_inverse_ellipsoid",
        "geodesic_intermediate_ellipsoid",
        "geodesic_rhumb_intersect_ellipsoid_scalar",
        "geodesic_rhumb_intersect_ellipsoid_batch",
        "geodesic_rhumb_intersect_next_ellipsoid_scalar",
        "geodesic_rhumb_intersect_next_ellipsoid_batch",
        "geodesic_rhumb_intersections_within_ellipsoid_scalar",
        "geodesic_rhumb_segment_intersect_ellipsoid_scalar",
        "geodesic_rhumb_segment_intersect_ellipsoid_batch",
        "geodesic_rhumb_segment_intersections_ellipsoid_scalar",
    ):
        assert callable(getattr(dromic_rs, name, None)), f"dromic_rs.{name} missing"
    import dromic.rust as drs

    for name in (
        "geodesic_nearest_on_path_scalar",
        "rhumb_nearest_on_path_full_scalar",
        "geodesic_inverse_full_scalar",
        "geodesic_inverse_full_ellipsoid_scalar",
    ):
        assert name in drs.__all__, name
    full = drs.geodesic_inverse_full_scalar(10.0, 20.0, 30.0, 40.0)
    assert full == dromic.geodesic_inverse_full_scalar(10.0, 20.0, 30.0, 40.0) or all(
        abs(a - b) <= 1e-9 * max(1.0, abs(b))
        for a, b in zip(
            full, dromic.geodesic_inverse_full_scalar(10.0, 20.0, 30.0, 40.0), strict=True
        )
    )


# ---------------------------------------------------------------------------
# 8. mypy --strict resolves the shipped stubs
# ---------------------------------------------------------------------------

_MYPY_SNIPPET = """\
import numpy as np
import dromic
import dromic_rs
import dromic.rust as drs

x: float = dromic_rs.rhumb_distance_scalar(0.0, 0.0, 1.0, 1.0)
full = dromic_rs.geodesic_inverse_full_scalar(0.0, 0.0, 1.0, 1.0)
s12: float = full[2]
abi: int = dromic_rs.__abi_version__
y: float = drs.geodesic_inverse_full_scalar(0.0, 0.0, 1.0, 1.0)[4]
d: float = dromic.WGS84.geodesic_distance(0.0, 0.0, 1.0, 1.0)
arr = dromic.WGS84.geodesic_distance(np.zeros(3), 0.0, 1.0, 1.0)
reveal_type(arr)
"""

_MYPY_BAD = """\
import dromic_rs

z: str = dromic_rs.rhumb_distance_scalar(0.0, 0.0, 1.0, 1.0)
"""


@pytest.mark.skipif(
    importlib.util.find_spec("mypy") is None or importlib.util.find_spec("dromic_rs") is None,
    reason="mypy and dromic_rs required",
)
def test_mypy_strict_resolves_dromic_rs_stubs(tmp_path: Path) -> None:
    good = tmp_path / "good.py"
    bad = tmp_path / "bad.py"
    good.write_text(_MYPY_SNIPPET, encoding="utf-8")
    bad.write_text(_MYPY_BAD, encoding="utf-8")
    cache = tmp_path / ".mypy_cache"
    base = [sys.executable, "-m", "mypy", "--strict", "--cache-dir", str(cache)]
    proc = subprocess.run(
        [*base, str(good)], capture_output=True, text=True, check=False, cwd=str(tmp_path)
    )
    out = proc.stdout + proc.stderr
    assert "import-untyped" not in out and "import-not-found" not in out, out
    assert "ndarray" in out, out  # reveal_type shows a concrete array type, not Any
    assert proc.returncode == 0 and out.count("error:") == 0, out
    proc_bad = subprocess.run(
        [*base, str(bad)], capture_output=True, text=True, check=False, cwd=str(tmp_path)
    )
    out_bad = proc_bad.stdout + proc_bad.stderr
    assert proc_bad.returncode != 0 and "Incompatible types in assignment" in out_bad, out_bad
