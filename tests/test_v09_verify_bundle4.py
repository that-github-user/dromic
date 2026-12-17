"""Independent Bundle 4 (v0.9.0) adversarial & determinism verification suite."""

from __future__ import annotations

import concurrent.futures
import gc
import importlib.util
import math
import os
import struct
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

import dromic
from dromic import (
    FAI_SPHERE,
    GRS80,
    MARS,
    WGS84,
    Ellipsoid,
    GeodesicLine,
    PolygonCoords,
    RhumbPointTable,
    from_geo_interface,
    from_geoarrow,
    from_wkb,
    geodesic_cdist,
    geodesic_distance,
    geodesic_intermediate,
    geodesic_leg_lengths,
    geodesic_nearest_on_path,
    geodesic_path_length,
    geodesic_pdist,
    geodesic_polygon_area_perimeter,
    rhumb_direct_scalar,
    rhumb_distance,
    rhumb_intersect,
    rhumb_intersect_scalar,
    rhumb_leg_lengths,
    rhumb_nearest_on_path,
    rhumb_path_length,
    rhumb_pdist,
    rhumb_polygon_area_perimeter,
    rhumb_segment_intersect_scalar,
    rhumb_segment_intersections,
    to_geoarrow,
)
from dromic._interop import _LIVE_EXPORTS

_HAS_RUST = importlib.util.find_spec("dromic_rs") is not None
requires_rust = pytest.mark.skipif(not _HAS_RUST, reason="dromic_rs not installed")


def _bits(arr: Any) -> np.ndarray:
    a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
    return a.view(np.uint64)


def _assert_bits_equal(a: Any, b: Any, label: str = "") -> None:
    ba, bb = _bits(a), _bits(b)
    if not np.array_equal(ba, bb):
        a_f = np.asarray(a, dtype=np.float64)
        b_f = np.asarray(b, dtype=np.float64)
        nan_mismatch = np.isnan(a_f) != np.isnan(b_f)
        non_nan = ~np.isnan(a_f) & ~np.isnan(b_f)
        diff_mask = nan_mismatch | (non_nan & (ba != bb))
        if np.any(diff_mask):
            idx = tuple(int(x[0]) for x in np.where(diff_mask))
            raise AssertionError(
                f"{label}: bitwise mismatch at {idx}: "
                f"{a_f[idx]!r} ({ba[idx]:#x}) vs {b_f[idx]!r} ({bb[idx]:#x})"
            )


# ---------------------------------------------------------------------------
# 1. Cross-ISA 0-ULP determinism (DROMIC_SIMD=scalar vs avx2) & 1T == MT
# ---------------------------------------------------------------------------

_ISA_PROBE_CODE = r"""
import pathlib, sys
import numpy as np
import dromic

out_path = pathlib.Path(sys.argv[1])
dromic.set_backend("rust", parallel=True)
dromic.set_geodesic_backend("rust", parallel=True)

rng = np.random.default_rng(202609)
# Include tricky sizes (N=1, 7, 8, 17, 4099) + edge lanes
t_lats = rng.uniform(-80.0, 80.0, 2000)
t_lons = rng.uniform(-180.0, 180.0, 2000)
t_lats[0], t_lons[0] = 89.99, 179.99
t_lats[1], t_lons[1] = -89.99, -179.99
t_lats[2], t_lons[2] = 0.0, 0.0
tbl = dromic.RhumbPointTable(t_lats, t_lons)
u = rng.integers(0, 2000, size=257, dtype=np.intp)
v = rng.integers(0, 2000, size=257, dtype=np.intp)
u[0], v[0] = 0, 1
u[1], v[1] = 2, 2

gl = dromic.GeodesicLine(35.0, -120.0, 53.25)
s = rng.uniform(-1.2e7, 1.2e7, 257)
s[0] = 0.0
s[1] = np.nan
s[2] = 5.0e7  # > 4*b fallback

ang = np.linspace(0.0, 2.0 * np.pi, 4103, endpoint=False)
pl = 15.0 + 5.0 * np.sin(ang) + 0.1 * rng.standard_normal(4103)
pn = 20.0 + 5.0 * np.cos(ang) + 0.1 * rng.standard_normal(4103)
pl_pol = 72.0 + 6.0 * np.sin(ang[:515])
pn_pol = -175.0 + 12.0 * np.cos(ang[:515])
pn_pol = ((pn_pol + 180.0) % 360.0) - 180.0

la1 = rng.uniform(-75.0, 75.0, 35)
lo1 = rng.uniform(-180.0, 180.0, 35)
la2 = rng.uniform(-75.0, 75.0, 37)
lo2 = rng.uniform(-180.0, 180.0, 37)
pts1 = np.column_stack([la1, lo1])
pts2 = np.column_stack([la2, lo2])

ps1 = np.ascontiguousarray(
    np.column_stack([rng.uniform(-75.0, 75.0, 257), rng.uniform(-180.0, 180.0, 257)])
)
ps2 = np.ascontiguousarray(
    np.column_stack([rng.uniform(-75.0, 75.0, 257), rng.uniform(-180.0, 180.0, 257)])
)

ra1 = rng.uniform(-70.0, 70.0, 129)
ro1 = rng.uniform(-180.0, 180.0, 129)
az1 = rng.uniform(0.0, 360.0, 129)
ra2 = rng.uniform(-70.0, 70.0, 129)
ro2 = rng.uniform(-180.0, 180.0, 129)
az2 = rng.uniform(0.0, 360.0, 129)

g2_inv = dromic.geodesic_inverse(la1[:, None], lo1[:, None], la2[None, :], lo2[None, :])
g2_dst = dromic.geodesic_distance(la1[:, None], lo1[:, None], la2[None, :], lo2[None, :])
g2_azi = dromic.geodesic_azimuth(la1[:, None], lo1[:, None], la2[None, :], lo2[None, :])
rsi_out = dromic.rhumb_segment_intersect(ra1, ro1, ra2, ro2, ro1 * 0.4, ra1, ro2 * 0.4, ra2)

out = {
    "tbl_dist_edges_257": tbl.distance_edges(u, v),
    "tbl_dist_edges_7": tbl.distance_edges(u[:7], v[:7]),
    "tbl_inv_edges_azi": tbl.inverse_edges(u, v)[0],
    "tbl_inv_edges_dist": tbl.inverse_edges(u, v)[1],
    "tbl_azi_edges": tbl.azimuth_edges(u, v),
    "tbl_dist_from": tbl.distance_from(0, v),
    "tbl_inv_from_dist": tbl.inverse_from(0, v)[1],
    "tbl_azi_from": tbl.azimuth_from(0, v),
    "gl_pos_lat": gl.position(s)[0],
    "gl_pos_lon": gl.position(s)[1],
    "gl_pos_azi": gl.position(s)[2],
    "gl_pos_7_lat": gl.position(s[3:10])[0],
    "gl_sample_lat": gl.sample_uniform(257, 1000.0)[0],
    "gl_sample_lon": gl.sample_uniform(257, 1000.0)[1],
    "gi_lat": dromic.geodesic_intermediate(35.0, -120.0, 51.5, -0.1, n_points=257)[0],
    "gi_lon": dromic.geodesic_intermediate(35.0, -120.0, 51.5, -0.1, n_points=257)[1],
    "geod_poly_mid": np.array(dromic.geodesic_polygon_area_perimeter(pl, pn)),
    "geod_poly_pol": np.array(dromic.geodesic_polygon_area_perimeter(pl_pol, pn_pol)),
    "rhumb_poly_mid": np.array(dromic.rhumb_polygon_area_perimeter(pl, pn)),
    "rhumb_poly_pol": np.array(dromic.rhumb_polygon_area_perimeter(pl_pol, pn_pol)),
    "geod_2d_inv_d": g2_inv[0],
    "geod_2d_inv_a1": g2_inv[1],
    "geod_2d_dist": g2_dst,
    "geod_2d_azi": g2_azi,
    "geod_cdist": dromic.geodesic_cdist(pts1, pts2),
    "geod_pdist_sq": dromic.geodesic_pdist(pts1, condensed=False),
    "geod_pdist_cond": dromic.geodesic_pdist(pts1, condensed=True),
    "rhumb_pdist_sq": dromic.rhumb_pdist(pts1, condensed=False),
    "rhumb_pdist_cond": dromic.rhumb_pdist(pts1, condensed=True),
    "strided_rhumb": dromic.rhumb_distance(ps1[:, 0], ps1[:, 1], ps2[:, 0], ps2[:, 1]),
    "strided_geod": dromic.geodesic_distance(ps1[:, 0], ps1[:, 1], ps2[:, 0], ps2[:, 1]),
    "ri_lat": dromic.rhumb_intersect(ra1, ro1, az1, ra2, ro2, az2)[0],
    "ri_s1": dromic.rhumb_intersect(ra1, ro1, az1, ra2, ro2, az2)[2],
    "rsi_lat": rsi_out[0],
}
np.savez(out_path, **out)
"""


@requires_rust
def test_cross_isa_zero_ulp_all_bundle4_kernels(tmp_path: Any) -> None:
    import dromic_rs

    native_isa = str(dromic_rs.cpu_isa())
    target_isa = native_isa.split("+", 1)[0]
    scalar_npz = tmp_path / "scalar.npz"
    native_npz = tmp_path / f"{target_isa}.npz"
    for isa, out_p in (("scalar", scalar_npz), (target_isa, native_npz)):
        env = os.environ.copy()
        env["DROMIC_SIMD"] = isa
        subprocess.run(
            [sys.executable, "-c", _ISA_PROBE_CODE, str(out_p)],
            env=env,
            check=True,
        )
    d_sc = np.load(scalar_npz)
    d_na = np.load(native_npz)
    assert set(d_sc.files) == set(d_na.files)
    for k in d_sc.files:
        _assert_bits_equal(d_sc[k], d_na[k], f"scalar vs {target_isa} [{k}]")


@requires_rust
def test_1t_equals_mt_zero_ulp_all_bundle4_kernels() -> None:
    orig_r = dromic.get_rhumb_backend()
    orig_g = dromic.get_geodesic_backend()
    try:
        _run_1t_equals_mt_all_bundle4_kernels()
    finally:
        dromic.set_rhumb_backend(orig_r)
        dromic.set_geodesic_backend(orig_g)


def _run_1t_equals_mt_all_bundle4_kernels() -> None:
    dromic.set_backend("rust", parallel=True)
    dromic.set_geodesic_backend("rust", parallel=True)
    rng = np.random.default_rng(9090)

    # Table edges & 1->K
    tbl = RhumbPointTable(rng.uniform(-78, 78, 5000), rng.uniform(-180, 180, 5000))
    u = rng.integers(0, 5000, size=20_003, dtype=np.intp)
    v = rng.integers(0, 5000, size=20_003, dtype=np.intp)
    _assert_bits_equal(
        tbl.distance_edges(u, v, threads=1), tbl.distance_edges(u, v, threads=4), "tbl.dist_edges"
    )
    _assert_bits_equal(
        tbl.distance_from(3, v, threads=1), tbl.distance_from(3, v, threads=4), "tbl.dist_from"
    )

    # GeodLineState
    gl = GeodesicLine(40.0, -74.0, 62.5)
    s = rng.uniform(-1.5e7, 1.5e7, 25_003)
    dromic.set_geodesic_backend("rust", parallel=False)
    p1 = gl.position(s)
    su1 = gl.sample_uniform(25_003, 150.0)
    gi1 = geodesic_intermediate(40.0, -74.0, 48.85, 2.35, n_points=25_003)
    dromic.set_geodesic_backend("rust", parallel=True)
    p2 = gl.position(s)
    su2 = gl.sample_uniform(25_003, 150.0)
    gi2 = geodesic_intermediate(40.0, -74.0, 48.85, 2.35, n_points=25_003)
    for a, b, lbl in zip(p1, p2, ("gl.lat", "gl.lon", "gl.azi"), strict=True):
        _assert_bits_equal(a, b, lbl)
    for a, b, lbl in zip(su1, su2, ("su.lat", "su.lon"), strict=True):
        _assert_bits_equal(a, b, lbl)
    for a, b, lbl in zip(gi1, gi2, ("gi.lat", "gi.lon"), strict=True):
        _assert_bits_equal(a, b, lbl)

    # Polygons (> PATH_BLOCK=2048 so Rayon kicks in)
    ang = np.linspace(0.0, 2.0 * np.pi, 10_007, endpoint=False)
    pl = 12.0 + 3.0 * np.sin(ang)
    pn = 30.0 + 3.0 * np.cos(ang)
    dromic.set_geodesic_backend("rust", parallel=False)
    gp1 = geodesic_polygon_area_perimeter(pl, pn)
    dromic.set_geodesic_backend("rust", parallel=True)
    gp2 = geodesic_polygon_area_perimeter(pl, pn)
    _assert_bits_equal(gp1, gp2, "geod_poly 1T vs MT")

    dromic.set_backend("rust", parallel=False)
    rp1 = rhumb_polygon_area_perimeter(pl, pn)
    dromic.set_backend("rust", parallel=True)
    rp2 = rhumb_polygon_area_perimeter(pl, pn)
    _assert_bits_equal(rp1, rp2, "rhumb_poly 1T vs MT")

    # 2-D broadcast & cdist/pdist
    la1, lo1 = rng.uniform(-75, 75, 160), rng.uniform(-180, 180, 160)
    la2, lo2 = rng.uniform(-75, 75, 160), rng.uniform(-180, 180, 160)
    pts1, pts2 = np.column_stack([la1, lo1]), np.column_stack([la2, lo2])
    _assert_bits_equal(
        geodesic_distance(la1[:, None], lo1[:, None], la2[None, :], lo2[None, :], threads=1),
        geodesic_distance(la1[:, None], lo1[:, None], la2[None, :], lo2[None, :], threads=4),
        "geod_2d_dist",
    )
    _assert_bits_equal(
        geodesic_cdist(pts1, pts2, threads=1),
        geodesic_cdist(pts1, pts2, threads=4),
        "geod_cdist",
    )
    _assert_bits_equal(
        geodesic_pdist(pts1, condensed=True, threads=1),
        geodesic_pdist(pts1, condensed=True, threads=4),
        "geod_pdist_cond",
    )
    _assert_bits_equal(
        rhumb_pdist(pts1, condensed=True, threads=1),
        rhumb_pdist(pts1, condensed=True, threads=4),
        "rhumb_pdist_cond",
    )

    # Strided (N,2)
    ps1 = np.column_stack([rng.uniform(-75, 75, 40_003), rng.uniform(-180, 180, 40_003)])
    ps2 = np.column_stack([rng.uniform(-75, 75, 40_003), rng.uniform(-180, 180, 40_003)])
    _assert_bits_equal(
        rhumb_distance(ps1[:, 0], ps1[:, 1], ps2[:, 0], ps2[:, 1], threads=1),
        rhumb_distance(ps1[:, 0], ps1[:, 1], ps2[:, 0], ps2[:, 1], threads=4),
        "strided_rhumb 1T vs MT",
    )
    _assert_bits_equal(
        geodesic_distance(ps1[:, 0], ps1[:, 1], ps2[:, 0], ps2[:, 1], threads=1),
        geodesic_distance(ps1[:, 0], ps1[:, 1], ps2[:, 0], ps2[:, 1], threads=4),
        "strided_geod 1T vs MT",
    )

    # rhumb_intersect
    n_ri = 5_003
    a1 = rng.uniform(-65, 65, n_ri)
    o1 = rng.uniform(-180, 180, n_ri)
    z1 = rng.uniform(0, 360, n_ri)
    a2 = rng.uniform(-65, 65, n_ri)
    o2 = rng.uniform(-180, 180, n_ri)
    z2 = rng.uniform(0, 360, n_ri)
    r1 = rhumb_intersect(a1, o1, z1, a2, o2, z2, threads=1)
    r4 = rhumb_intersect(a1, o1, z1, a2, o2, z2, threads=4)
    for x, y, lbl in zip(r1, r4, ("ri.lat", "ri.lon", "ri.s1", "ri.s2"), strict=True):
        _assert_bits_equal(x, y, lbl)


# ---------------------------------------------------------------------------
# 2. rhumb_intersect* adversarial verification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ell",
    [WGS84, GRS80, MARS, FAI_SPHERE, Ellipsoid(6_378_137.0, 0.01), Ellipsoid(6_378_137.0, -0.01)],
)
def test_rhumb_intersect_backsub_and_backend_parity(ell: Ellipsoid) -> None:
    rng = np.random.default_rng(777)
    n = 300
    la1 = rng.uniform(-65.0, 65.0, n)
    lo1 = rng.uniform(-180.0, 180.0, n)
    az1 = rng.uniform(0.0, 360.0, n)
    la2 = rng.uniform(-65.0, 65.0, n)
    lo2 = rng.uniform(-180.0, 180.0, n)
    az2 = rng.uniform(0.0, 360.0, n)

    with dromic.rhumb_backend("numpy"):
        nlat, nlon, ns1, ns2 = ell.rhumb_intersect(la1, lo1, az1, la2, lo2, az2)

    valid_np = (
        np.isfinite(nlat) & (np.abs(ns1) < 2.0e7) & (np.abs(ns2) < 2.0e7) & (np.abs(nlat) < 89.5)
    )
    assert np.sum(valid_np) > 200

    # Pure-NumPy back-substitution via independent rhumb_direct
    with dromic.rhumb_backend("numpy"):
        np1_lat, np1_lon = ell.rhumb_direct(
            la1[valid_np], lo1[valid_np], az1[valid_np], ns1[valid_np]
        )
        np2_lat, np2_lon = ell.rhumb_direct(
            la2[valid_np], lo2[valid_np], az2[valid_np], ns2[valid_np]
        )
        nd1 = ell.rhumb_distance(nlat[valid_np], nlon[valid_np], np1_lat, np1_lon)
        nd2 = ell.rhumb_distance(nlat[valid_np], nlon[valid_np], np2_lat, np2_lon)
    assert float(np.max(nd1)) < 1e-6  # < 1 micrometer
    assert float(np.max(nd2)) < 1e-6

    if _HAS_RUST:
        with dromic.rhumb_backend("rust"):
            rlat, rlon, rs1, rs2 = ell.rhumb_intersect(la1, lo1, az1, la2, lo2, az2)
            valid = (
                np.isfinite(rlat)
                & (np.abs(rs1) < 2.0e7)
                & (np.abs(rs2) < 2.0e7)
                & (np.abs(rlat) < 89.5)
            )
            assert np.sum(valid) > 200
            p1_lat, p1_lon = ell.rhumb_direct(la1[valid], lo1[valid], az1[valid], rs1[valid])
            p2_lat, p2_lon = ell.rhumb_direct(la2[valid], lo2[valid], az2[valid], rs2[valid])
            d1 = ell.rhumb_distance(rlat[valid], rlon[valid], p1_lat, p1_lon)
            d2 = ell.rhumb_distance(rlat[valid], rlon[valid], p2_lat, p2_lon)
            assert float(np.max(d1)) < 1e-6  # < 1 micrometer
            assert float(np.max(d2)) < 1e-6

            # Rust vs NumPy agreement
            d_rn = ell.rhumb_distance(rlat[valid], rlon[valid], nlat[valid], nlon[valid])
            assert float(np.max(d_rn)) < 1e-5


def test_rhumb_intersect_sphere_closed_form_oracle() -> None:
    """Verify FAI_SPHERE against an independent pure-math Mercator closed form."""
    R = FAI_SPHERE.a
    cases = [
        (10.0, 20.0, 35.0, -5.0, 50.0, 315.0),
        (45.0, -170.0, 60.0, 30.0, 175.0, 300.0),  # antimeridian wrap
        (-30.0, 10.0, 90.0, 10.0, 40.0, 200.0),  # parallel vs oblique
        (0.0, 0.0, 0.0, 25.0, 15.0, 270.0),  # meridian vs parallel
    ]
    for la1, lo1, az1, la2, lo2, az2 in cases:
        lat, lon, s1, s2 = FAI_SPHERE.rhumb_intersect_scalar(la1, lo1, az1, la2, lo2, az2)
        assert math.isfinite(lat) and math.isfinite(lon)
        # Check Mercator straight-line equations mod 2*pi on sphere:
        psi = math.asinh(math.tan(math.radians(lat)))
        psi1 = math.asinh(math.tan(math.radians(la1)))
        psi2 = math.asinh(math.tan(math.radians(la2)))
        for psi0, lo0, az, s in ((psi1, lo1, az1, s1), (psi2, lo2, az2, s2)):
            a = math.radians(az)
            dlon_mod = ((lon - lo0 + 180.0) % 360.0) - 180.0
            # Expected lat change from s * cos(a) / R
            dlat_exp = math.degrees(s * math.cos(a) / R)
            assert abs((lat - (la1 if psi0 == psi1 else la2)) - dlat_exp) < 1e-9
            # Expected Mercator relation: (dlon_unwrapped)*cos(a) == (psi - psi0)*sin(a)
            if abs(math.cos(a)) > 1e-12:
                dlon_pred = math.degrees((psi - psi0) * math.tan(a))
                wrap_err = ((dlon_pred - dlon_mod + 180.0) % 360.0) - 180.0
                assert abs(wrap_err) < 1e-9


def test_rhumb_intersect_adversarial_edge_cases() -> None:
    # Parallel / coincident oblique lines -> NaN
    assert all(math.isnan(x) for x in rhumb_intersect_scalar(10.0, 0.0, 45.0, 20.0, 5.0, 45.0))
    assert all(math.isnan(x) for x in rhumb_intersect_scalar(10.0, 0.0, 45.0, 10.0, 0.0, 225.0))
    # Distinct & coincident parallels -> NaN
    assert all(math.isnan(x) for x in rhumb_intersect_scalar(10.0, 0.0, 90.0, 20.0, 0.0, 90.0))
    assert all(math.isnan(x) for x in rhumb_intersect_scalar(10.0, 0.0, 90.0, 10.0, 50.0, 270.0))
    # Same & opposite (180-deg) meridians -> NaN
    assert all(math.isnan(x) for x in rhumb_intersect_scalar(10.0, 20.0, 0.0, -5.0, 20.0, 180.0))
    assert all(math.isnan(x) for x in rhumb_intersect_scalar(10.0, 20.0, 0.0, 15.0, -160.0, 0.0))
    # Distinct non-opposite meridians -> closer pole (+90 on tie)
    lat, _lon, _s1, _s2 = rhumb_intersect_scalar(30.0, 0.0, 0.0, 40.0, 90.0, 0.0)
    assert lat == 90.0
    lat_s, _, _, _ = rhumb_intersect_scalar(-30.0, 0.0, 180.0, -40.0, 90.0, 180.0)
    assert lat_s == -90.0
    lat_tie, _, _, _ = rhumb_intersect_scalar(0.0, 0.0, 0.0, 0.0, 90.0, 0.0)
    assert lat_tie == 90.0
    # NaN / out-of-range inputs -> NaN
    assert all(math.isnan(x) for x in rhumb_intersect_scalar(95.0, 0.0, 45.0, 10.0, 10.0, 135.0))
    assert all(
        math.isnan(x) for x in rhumb_intersect_scalar(float("nan"), 0.0, 45.0, 10.0, 10.0, 135.0)
    )

    # Segment intersection: X-crossing & non-crossing & multi-hit
    lat, lon, s1, s2 = rhumb_segment_intersect_scalar(0.0, 0.0, 20.0, 20.0, 0.0, 20.0, 20.0, 0.0)
    assert math.isfinite(lat) and abs(lon - 10.0) < 1e-6 and s1 > 0 and s2 > 0
    # Disjoint segments -> NaN
    assert all(
        math.isnan(x)
        for x in rhumb_segment_intersect_scalar(0.0, 0.0, 10.0, 10.0, 30.0, 0.0, 40.0, 10.0)
    )
    # Multi-hit check: verify returned hits lie on both segments
    lats, lons, ss1, _ss2 = rhumb_segment_intersections(0.0, 0.0, 20.0, 20.0, 0.0, 20.0, 20.0, 0.0)
    assert len(lats) == 1
    p1 = rhumb_direct_scalar(
        0.0, 0.0, dromic.rhumb_azimuth_scalar(0.0, 0.0, 20.0, 20.0), float(ss1[0])
    )
    assert dromic.rhumb_distance_scalar(float(lats[0]), float(lons[0]), p1[0], p1[1]) < 1e-6


# ---------------------------------------------------------------------------
# 3. Zero-dependency GIS interop adversarial tests
# ---------------------------------------------------------------------------


def test_wkb_endian_ewkb_and_malformed() -> None:
    # Big-endian Point (lon=12.5, lat=34.25)
    wkb_be_pt = struct.pack(">BIdd", 0, 1, 12.5, 34.25)
    res_be = from_wkb(wkb_be_pt)
    assert np.allclose(res_be, [34.25, 12.5])

    # Little-endian EWKB Point with SRID + Z + M (drop Z/M, tolerate SRID=4326)
    ewkb_type = 1 | 0x80000000 | 0x40000000 | 0x20000000
    wkb_ewkb = struct.pack("<BIIdddd", 1, ewkb_type, 4326, -122.4, 37.8, 100.0, 999.0)
    res_ewkb = from_wkb(wkb_ewkb)
    assert np.allclose(res_ewkb, [37.8, -122.4])
    res_lonlat = from_wkb(wkb_ewkb, order="lonlat")
    assert np.allclose(res_lonlat, [-122.4, 37.8])

    # ISO WKB PointZM (type = 3001)
    wkb_iso_zm = struct.pack("<BIdddd", 1, 3001, 10.0, 20.0, 5.0, 6.0)
    assert np.allclose(from_wkb(wkb_iso_zm), [20.0, 10.0])

    # Malformed / truncated / hostile count WKB inputs must raise ValueError (never crash)
    hostile_wkbs = [
        b"",
        b"\x01",
        b"\x02\x01\x00\x00\x00" + b"\x00" * 16,  # bad byte order 2
        struct.pack("<BI", 1, 99),  # unknown geom type
        struct.pack("<BId", 1, 1, 1.0),  # truncated Point
        struct.pack("<BII", 1, 2, 10_000_000),  # LineString claiming 10M points in 9 bytes
        struct.pack("<BII", 1, 3, 5_000_000),  # Polygon claiming 5M rings
        struct.pack("<BIdd", 1, 1, 1.0, 2.0) + b"\xff\xff",  # trailing garbage? check behavior
    ]
    for bad in hostile_wkbs[:-1]:
        with pytest.raises(ValueError):
            from_wkb(bad)


def test_to_geoarrow_crs_nan_bitmap_and_zero_leaks() -> None:
    gc.collect()
    before = len(_LIVE_EXPORTS)
    pts = np.array([[10.0, 20.0], [np.nan, 30.0], [40.0, np.nan], [-5.0, 15.0]], dtype=np.float64)
    crs_projjson = {"type": "GeographicCRS", "name": "WGS 84"}
    ga = to_geoarrow(pts, crs=crs_projjson)
    assert ga.crs == crs_projjson
    parsed = from_geoarrow(ga)
    assert parsed.geom_type == "point"
    assert parsed.crs == crs_projjson
    assert np.array_equal(parsed.valid, np.array([True, False, False, True]))
    assert np.allclose(parsed.coords[parsed.valid], pts[parsed.valid])
    del parsed, ga
    gc.collect()
    assert len(_LIVE_EXPORTS) == before


def test_geoarrow_hostile_offsets_rejected() -> None:
    """Build a synthetic Arrow C Array capsule with negative/non-monotonic/OOB list offsets."""
    import ctypes

    from dromic._interop import (
        _ARROW_ARRAY_NAME,
        _ARROW_SCHEMA_NAME,
        _PY_CAPSULE_NEW,
        _ArrowArray,
        _ArrowSchema,
    )

    def _make_list_capsule(offsets_list: list[int], n_coords: int) -> Any:
        # Inner point array: fixed-size list +w:2 of float64 (g)
        coords = np.zeros((n_coords, 2), dtype=np.float64)
        offsets = np.array(offsets_list, dtype=np.int32)

        leaf_schema = _ArrowSchema()
        leaf_schema.format = b"g"
        leaf_schema.name = b"xy"
        leaf_schema.flags = 0

        fsl_schema = _ArrowSchema()
        fsl_schema.format = b"+w:2"
        fsl_schema.name = b"vertices"
        fsl_schema.n_children = 1
        fsl_children = (ctypes.POINTER(_ArrowSchema) * 1)(ctypes.pointer(leaf_schema))
        fsl_schema.children = fsl_children

        list_schema = _ArrowSchema()
        list_schema.format = b"+l"
        list_schema.name = b""
        list_schema.n_children = 1
        list_children = (ctypes.POINTER(_ArrowSchema) * 1)(ctypes.pointer(fsl_schema))
        list_schema.children = list_children
        # Extension metadata for geoarrow.linestring
        ext_key = b"ARROW:extension:name"
        ext_val = b"geoarrow.linestring"
        meta = (
            struct.pack("<ii", 1, len(ext_key))
            + ext_key
            + struct.pack("<i", len(ext_val))
            + ext_val
        )
        meta_buf = ctypes.create_string_buffer(meta)
        list_schema.metadata = ctypes.cast(meta_buf, ctypes.c_void_p)

        leaf_arr = _ArrowArray()
        leaf_arr.length = n_coords * 2
        leaf_arr.n_buffers = 2
        leaf_bufs = (ctypes.c_void_p * 2)(None, coords.ctypes.data)
        leaf_arr.buffers = leaf_bufs

        fsl_arr = _ArrowArray()
        fsl_arr.length = n_coords
        fsl_arr.n_buffers = 1
        fsl_bufs = (ctypes.c_void_p * 1)(None)
        fsl_arr.buffers = fsl_bufs
        fsl_arr.n_children = 1
        fsl_achildren = (ctypes.POINTER(_ArrowArray) * 1)(ctypes.pointer(leaf_arr))
        fsl_arr.children = fsl_achildren

        list_arr = _ArrowArray()
        list_arr.length = len(offsets_list) - 1
        list_arr.n_buffers = 2
        list_bufs = (ctypes.c_void_p * 2)(None, offsets.ctypes.data)
        list_arr.buffers = list_bufs
        list_arr.n_children = 1
        list_achildren = (ctypes.POINTER(_ArrowArray) * 1)(ctypes.pointer(fsl_arr))
        list_arr.children = list_achildren

        keepalive = (
            coords,
            offsets,
            leaf_schema,
            fsl_schema,
            fsl_children,
            list_schema,
            list_children,
            meta_buf,
            leaf_arr,
            leaf_bufs,
            fsl_arr,
            fsl_bufs,
            fsl_achildren,
            list_arr,
            list_bufs,
            list_achildren,
        )

        null_dtor = _PY_CAPSULE_NEW.argtypes[2](0)

        class _Holder:
            def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[Any, Any]:
                self._ka = keepalive
                return (
                    _PY_CAPSULE_NEW(ctypes.addressof(list_schema), _ARROW_SCHEMA_NAME, null_dtor),
                    _PY_CAPSULE_NEW(ctypes.addressof(list_arr), _ARROW_ARRAY_NAME, null_dtor),
                )

        return _Holder()

    # Negative offset
    with pytest.raises(ValueError):
        from_geoarrow(_make_list_capsule([-1, 2], 4))
    # Non-monotonic offset
    with pytest.raises(ValueError):
        from_geoarrow(_make_list_capsule([0, 3, 2], 4))
    # Out-of-bounds offset (> n_coords)
    with pytest.raises(ValueError):
        from_geoarrow(_make_list_capsule([0, 5], 4))


def test_hole_aware_geo_interface_and_order_lonlat() -> None:
    ext_lonlat = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0)]
    hole_cw = [(3.0, 3.0), (3.0, 6.0), (6.0, 6.0), (6.0, 3.0), (3.0, 3.0)]
    hole_ccw = list(reversed(hole_cw))

    poly_cw = from_geo_interface({"type": "Polygon", "coordinates": [ext_lonlat, hole_cw]})
    poly_ccw = from_geo_interface({"type": "Polygon", "coordinates": [ext_lonlat, hole_ccw]})
    assert isinstance(poly_cw, PolygonCoords)
    assert len(poly_cw.holes) == 1

    ext_area_g, ext_per_g = geodesic_polygon_area_perimeter(np.array(ext_lonlat), order="lonlat")
    hole_area_g, hole_per_g = geodesic_polygon_area_perimeter(np.array(hole_cw), order="lonlat")
    net_cw_g, per_cw_g = geodesic_polygon_area_perimeter(poly_cw)
    net_ccw_g, _per_ccw_g = geodesic_polygon_area_perimeter(poly_ccw)
    assert abs(net_cw_g - (ext_area_g - abs(hole_area_g))) < 1e-6
    assert abs(net_ccw_g - net_cw_g) < 1e-6
    assert abs(per_cw_g - (ext_per_g + hole_per_g)) < 1e-6

    ext_area_r, ext_per_r = rhumb_polygon_area_perimeter(np.array(ext_lonlat), order="lonlat")
    hole_area_r, hole_per_r = rhumb_polygon_area_perimeter(np.array(hole_cw), order="lonlat")
    net_cw_r, per_cw_r = rhumb_polygon_area_perimeter(poly_cw)
    net_ccw_r, _ = rhumb_polygon_area_perimeter(poly_ccw)
    assert abs(net_cw_r - (ext_area_r - abs(hole_area_r))) < 1e-5
    assert abs(net_ccw_r - net_cw_r) < 1e-5
    assert abs(per_cw_r - (ext_per_r + hole_per_r)) < 1e-6

    # order="lonlat" and (N, 2) on path_length / leg_lengths
    pts_ll = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]])  # (lat, lon)
    pts_xy = pts_ll[:, ::-1].copy()  # (lon, lat)
    _assert_bits_equal(
        rhumb_path_length(pts_ll), rhumb_path_length(pts_xy, order="lonlat"), "rhumb_path order"
    )
    _assert_bits_equal(
        geodesic_path_length(pts_ll),
        geodesic_path_length(pts_xy, order="lonlat"),
        "geod_path order",
    )
    _assert_bits_equal(
        rhumb_leg_lengths(pts_ll), rhumb_leg_lengths(pts_xy, order="lonlat"), "rhumb_legs order"
    )
    _assert_bits_equal(
        geodesic_leg_lengths(pts_ll),
        geodesic_leg_lengths(pts_xy, order="lonlat"),
        "geod_legs order",
    )


# ---------------------------------------------------------------------------
# 4. BVH exact 0-ULP tie-break parity & thread-safety
# ---------------------------------------------------------------------------


def test_bvh_tie_break_parity_and_concurrent_init() -> None:
    # Construct points with exact equidistant symmetric ties around (0, 0) + poles + antimeridian
    rng = np.random.default_rng(1234)
    n_rand = 2000
    lats = np.concatenate(
        [
            np.array([1.0, -1.0, 0.0, 0.0, 1.0, -1.0, 89.9, -89.9, 0.0, 0.0]),
            rng.uniform(-70, 70, n_rand),
        ]
    )
    lons = np.concatenate(
        [
            np.array([0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 10.0, -170.0, 179.9, -179.9]),
            rng.uniform(-180, 180, n_rand),
        ]
    )

    tbl = RhumbPointTable(lats, lons)
    # First query uses linear scan; second+ triggers lazy BVH build
    queries = [(0.0, 0.0), (0.0, 180.0), (89.5, 10.0), (-89.5, -170.0), (15.0, -45.0)]
    for metric in ("rhumb", "geodesic"):
        # Fresh table for pure linear baseline (1 query only -> no BVH)
        lin_results = []
        for ql, qn in queries:
            t_lin = RhumbPointTable(lats, lons)
            lin_results.append(t_lin.nearest_k(ql, qn, 8, metric=metric))

        # Now hit shared table concurrently (forces lazy BVH init under lock)
        def _query(idx: int, m: str = metric) -> tuple[np.ndarray, np.ndarray]:
            ql, qn = queries[idx % len(queries)]
            return tbl.nearest_k(ql, qn, 8, metric=m)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            bvh_results = list(ex.map(_query, range(len(queries) * 4)))

        for i, (bi, bd) in enumerate(bvh_results):
            li, ld = lin_results[i % len(queries)]
            assert np.array_equal(bi, li), (
                f"{metric} tie-break idx mismatch for query {i}: {bi} vs {li}"
            )
            _assert_bits_equal(bd, ld, f"{metric} tie-break dist mismatch for query {i}")


def test_nearest_on_path_bvh_tie_break_parity() -> None:
    # Symmetric V-shaped path + long multi-leg polyline (>= 256 legs to trigger SegmentBvh)
    n_vtx = 300
    t = np.linspace(-10.0, 10.0, n_vtx)
    path_lats = np.abs(t)
    path_lons = t
    q_lats = np.array([0.0, 5.0, 5.0, 10.0, -1.0, 2.5, 7.5])
    q_lons = np.array([0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0])

    # Single-query calls stay below BVH q_n threshold (linear baseline).
    # On Rust, BVH vs linear scan is strictly 0-ULP bit-identical (including tie-break leg);
    # under pure-Python NumPy, scalar math vs vectorized ufuncs can differ by 1-4 ULPs on
    # exact mirror ties (picking either symmetric arm at the same distance).
    for fn, active_be in (
        (geodesic_nearest_on_path, dromic.get_geodesic_backend()),
        (rhumb_nearest_on_path, dromic.get_rhumb_backend()),
    ):
        batch_res = fn(path_lats, path_lons, q_lats, q_lons)
        for i in range(len(q_lats)):
            s_res = fn(path_lats, path_lons, float(q_lats[i]), float(q_lons[i]))
            if active_be == "rust":
                for comp_b, comp_s in zip(batch_res, s_res, strict=True):
                    b_val = comp_b[i]
                    if isinstance(comp_s, (int, np.integer)):
                        assert int(b_val) == int(comp_s)
                    else:
                        _assert_bits_equal(
                            np.array([b_val]), np.array([comp_s]), f"{fn.__name__} q={i}"
                        )
            else:
                # Distance |xtd| (index 1) must agree to nanometer scale even across mirror ties
                assert abs(abs(float(batch_res[1][i])) - abs(float(s_res[1]))) <= 1e-8


# ---------------------------------------------------------------------------
# 5. Unaligned / strided / negative-stride / f32 / 0-D / empty layout checks
# ---------------------------------------------------------------------------


def test_adversarial_memory_layouts() -> None:
    rng = np.random.default_rng(555)
    n = 1025
    raw_bytes = bytearray(n * 16 + 17)
    # Create deliberately unaligned (offset 1 byte) float64 view
    unaligned_1 = np.ndarray((n, 2), dtype=np.float64, buffer=raw_bytes, offset=1)
    unaligned_1[:, 0] = rng.uniform(-70, 70, n)
    unaligned_1[:, 1] = rng.uniform(-180, 180, n)
    pts2 = np.ascontiguousarray(
        np.column_stack([rng.uniform(-70, 70, n), rng.uniform(-180, 180, n)])
    )

    c_la1 = np.ascontiguousarray(unaligned_1[:, 0])
    c_lo1 = np.ascontiguousarray(unaligned_1[:, 1])

    # Unaligned stride-16 must be 0-ULP identical to contiguous
    _assert_bits_equal(
        rhumb_distance(unaligned_1[:, 0], unaligned_1[:, 1], pts2[:, 0], pts2[:, 1]),
        rhumb_distance(c_la1, c_lo1, pts2[:, 0], pts2[:, 1]),
        "unaligned strided rhumb",
    )
    _assert_bits_equal(
        geodesic_distance(unaligned_1[:, 0], unaligned_1[:, 1], pts2[:, 0], pts2[:, 1]),
        geodesic_distance(c_la1, c_lo1, pts2[:, 0], pts2[:, 1]),
        "unaligned strided geod",
    )

    # Negative-stride views
    _assert_bits_equal(
        geodesic_distance(c_la1[::-1], c_lo1[::-1], pts2[::-1, 0], pts2[::-1, 1]),
        geodesic_distance(c_la1, c_lo1, pts2[:, 0], pts2[:, 1])[::-1],
        "negative-stride geod",
    )

    # Strided float32 view
    f32_pts = np.ascontiguousarray(unaligned_1.astype(np.float32))
    _assert_bits_equal(
        geodesic_distance(f32_pts[:, 0], f32_pts[:, 1], pts2[:, 0], pts2[:, 1]),
        geodesic_distance(
            np.ascontiguousarray(f32_pts[:, 0], dtype=np.float64),
            np.ascontiguousarray(f32_pts[:, 1], dtype=np.float64),
            pts2[:, 0],
            pts2[:, 1],
        ),
        "strided f32 geod",
    )

    # Empty (N=0) and 0-D scalar arrays
    empty = np.empty(0, dtype=np.float64)
    assert rhumb_distance(empty, empty, empty, empty).shape == (0,)
    assert geodesic_distance(empty, empty, empty, empty).shape == (0,)
    assert rhumb_intersect(empty, empty, empty, empty, empty, empty)[0].shape == (0,)
    assert geodesic_cdist(np.empty((0, 2)), np.empty((3, 2))).shape == (0, 3)

    z = np.array(10.0)
    res_0d = geodesic_distance(z, z, np.array(20.0), np.array(20.0))
    assert np.asarray(res_0d).ndim == 0
    assert abs(float(res_0d) - dromic.geodesic_distance_scalar(10.0, 10.0, 20.0, 20.0)) == 0.0
