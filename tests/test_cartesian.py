"""Comprehensive tests for 3-D Earth geodetic Cartesian transforms (LLA <-> ECEF <-> ENU/NED/AER),
line-of-sight, ray-ellipsoid intersection, and geometric horizon across NumPy, Rust SIMD,
PyTorch autodiff, and JAX (jit/grad/vmap).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import dromic

try:
    import pyproj
except ImportError:
    pyproj = None

try:
    import torch
except ImportError:
    torch = None

try:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
except ImportError:
    jax = None
    jnp = None


@pytest.mark.parametrize("backend", ["numpy", "rust"])
def test_ecef_roundtrip_wgs84_and_extremes(backend: str) -> None:
    if backend == "rust" and dromic.get_backend() != "rust":
        pytest.skip("dromic[rust] not active")
    cases = [
        (0.0, 0.0, 0.0),
        (0.0, 180.0, 0.0),
        (45.0, -75.0, 1234.5),
        (90.0, 0.0, 0.0),
        (-90.0, 42.0, 10_000.0),
        (89.9999999, 12.0, 0.0),
        (36.85, -76.29, -5000.0),
        (12.345, -179.999, 35_786_000.0),
        (-12.3, 140.0, 384_400_000.0),
        (45.0, 10.0, -6_330_000.0),
        (89.999, 0.0, -6_356_000.0),
    ]
    with dromic.backend(backend):
        for lat, lon, h in cases:
            x, y, z = dromic.geodetic_to_ecef(lat, lon, h)
            assert isinstance(x, float)
            la, lo, hh = dromic.ecef_to_geodetic(x, y, z)
            assert abs(la - lat) < 1e-11
            if abs(lat) < 90.0:
                exp_lon = -180.0 if lon == 180.0 else lon
                assert abs(lo - exp_lon) < 1e-11
            assert abs(hh - h) < 1e-7

        lats = np.array([c[0] for c in cases])
        lons = np.array([c[1] for c in cases])
        hs = np.array([c[2] for c in cases])
        xs, ys, zs = dromic.geodetic_to_ecef(lats, lons, hs)
        las, _los, hhs = dromic.ecef_to_geodetic(xs, ys, zs)
        np.testing.assert_allclose(las, lats, atol=1e-11)
        np.testing.assert_allclose(hhs, hs, atol=1e-7)


@pytest.mark.skipif(pyproj is None, reason="pyproj not installed")
def test_ecef_matches_pyproj_global_stratified() -> None:
    rng = np.random.default_rng(20270101)
    lats = rng.uniform(-90.0, 90.0, 500)
    lons = rng.uniform(-180.0, 180.0, 500)
    hs = rng.uniform(-10_000.0, 500_000.0, 500)

    t_fwd = pyproj.Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
    t_inv = pyproj.Transformer.from_crs("EPSG:4978", "EPSG:4979", always_xy=True)
    px, py_, pz = t_fwd.transform(lons, lats, hs)

    for bk in ("numpy", "rust"):
        if bk == "rust" and dromic.get_backend() != "rust":
            continue
        with dromic.backend(bk):
            x, y, z = dromic.geodetic_to_ecef(lats, lons, hs)
            np.testing.assert_allclose(x, px, atol=1e-7)
            np.testing.assert_allclose(y, py_, atol=1e-7)
            np.testing.assert_allclose(z, pz, atol=1e-7)
            la, _lo, h = dromic.ecef_to_geodetic(x, y, z)
            _plo, pla, ph = t_inv.transform(x, y, z)
            np.testing.assert_allclose(la, pla, atol=1e-11)
            np.testing.assert_allclose(h, ph, atol=1e-6)
            # Round-trip accuracy against exact inputs is even tighter (< 5 nm!)
            np.testing.assert_allclose(la, lats, atol=1e-12)
            np.testing.assert_allclose(h, hs, atol=5e-9)


def test_ecef_singular_disk_origin_and_custom_ellipsoids() -> None:
    la0, lo0, h0 = dromic.ecef_to_geodetic(0.0, 0.0, 0.0)
    assert la0 == 90.0 and lo0 == 0.0
    assert abs(h0 + dromic.WGS84.b) < 1e-9

    for ell in (dromic.GRS80, dromic.FAI_SPHERE, dromic.MARS, dromic.Ellipsoid(6378137.0, -0.01)):
        for lat, lon, h in [(0.0, 0.0, 0.0), (35.0, -120.0, 2500.0), (-67.5, 145.0, -1200.0)]:
            x, y, z = ell.geodetic_to_ecef(lat, lon, h)
            la, lo, hh = ell.ecef_to_geodetic(x, y, z)
            assert abs(la - lat) < 1e-11
            assert abs(lo - lon) < 1e-11
            assert abs(hh - h) < 1e-7


@pytest.mark.parametrize("backend", ["numpy", "rust"])
def test_enu_ned_aer_roundtrip_and_out_buffers(backend: str) -> None:
    if backend == "rust" and dromic.get_backend() != "rust":
        pytest.skip("dromic[rust] not active")
    lat0, lon0, h0 = 36.85, -76.29, 50.0
    lats = np.array([37.12, 36.85, 36.50, 36.85])
    lons = np.array([-75.81, -76.29, -76.29, -75.00])
    hs = np.array([10_500.0, 50.0, 0.0, 500.0])

    with dromic.backend(backend):
        e, n, u = dromic.geodetic_to_enu(lats, lons, hs, lat0, lon0, h0)
        la2, lo2, h2 = dromic.enu_to_geodetic(e, n, u, lat0, lon0, h0)
        np.testing.assert_allclose(la2, lats, atol=1e-12)
        np.testing.assert_allclose(lo2, lons, atol=1e-12)
        np.testing.assert_allclose(h2, hs, atol=1e-8)

        # NED parity
        nn, ee, dd = dromic.geodetic_to_ned(lats, lons, hs, lat0, lon0, h0)
        np.testing.assert_array_equal(nn, n)
        np.testing.assert_array_equal(ee, e)
        np.testing.assert_array_equal(dd, -u + 0.0)
        la3, _lo3, h3 = dromic.ned_to_geodetic(nn, ee, dd, lat0, lon0, h0)
        np.testing.assert_allclose(la3, lats, atol=1e-12)
        np.testing.assert_allclose(h3, hs, atol=1e-8)

        # AER round-trip + out= buffers
        o_az, o_el, o_sr = np.empty_like(lats), np.empty_like(lats), np.empty_like(lats)
        az, el, sr = dromic.geodetic_to_aer(lats, lons, hs, lat0, lon0, h0, out=(o_az, o_el, o_sr))
        assert az is o_az and el is o_el and sr is o_sr
        la4, lo4, h4 = dromic.aer_to_geodetic(az, el, sr, lat0, lon0, h0)
        np.testing.assert_allclose(la4, lats, atol=1e-11)
        np.testing.assert_allclose(lo4, lons, atol=1e-11)
        np.testing.assert_allclose(h4, hs, atol=1e-7)

        # Coincident observer & target -> (0, 0, 0)
        assert az[1] == 0.0 and el[1] == 0.0 and sr[1] == 0.0


@pytest.mark.parametrize("backend", ["numpy", "rust"])
def test_horizon_ray_and_line_of_sight(backend: str) -> None:
    if backend == "rust" and dromic.get_backend() != "rust":
        pytest.skip("dromic[rust] not active")
    with dromic.backend(backend):
        # Horizon at 45N, 10 km altitude: East horizon > North horizon due to WGS84 curvature
        sl_n, gr_n, dip_n = dromic.geodetic_horizon(45.0, 0.0, 10_000.0, 0.0)
        sl_e, gr_e, dip_e = dromic.geodetic_horizon(45.0, 0.0, 10_000.0, 90.0)
        assert sl_e > sl_n + 500.0
        assert gr_e > gr_n + 500.0
        assert dip_n < -3.2 and dip_e < -3.2

        # Ray slightly below horizon hits; slightly above misses
        hl, hlo, hs = dromic.ray_ellipsoid_intersect(45.0, 0.0, 10_000.0, 90.0, dip_e - 0.1)
        assert math.isfinite(hl) and math.isfinite(hlo) and 0.0 < hs < sl_e
        ml, mlo, ms = dromic.ray_ellipsoid_intersect(45.0, 0.0, 10_000.0, 90.0, dip_e + 0.05)
        assert math.isnan(ml) and math.isnan(mlo) and math.isnan(ms)

        # Zero altitude horizon is exactly (0, 0, 0); negative altitude is NaN
        assert dromic.geodetic_horizon(0.0, 0.0, 0.0, 45.0) == (0.0, 0.0, 0.0)
        assert all(math.isnan(v) for v in dromic.geodetic_horizon(0.0, 0.0, -10.0, 45.0))

        # Line of sight: 10 km aircraft 6 deg apart (visible) vs 14 deg apart (occluded)
        vis1, clr1, sr1 = dromic.geodetic_line_of_sight(45.0, 0.0, 10_000.0, 45.0, 6.0, 10_000.0)
        assert vis1 is True and 4_000.0 < clr1 < 10_000.0 and sr1 > 470_000.0

        vis2, clr2, _ = dromic.geodetic_line_of_sight(45.0, 0.0, 10_000.0, 45.0, 14.0, 10_000.0)
        assert vis2 is False and clr2 < 0.0

        # Vectorized batch LOS + ray + horizon
        v_arr, c_arr, _s_arr = dromic.geodetic_line_of_sight(
            np.array([45.0, 45.0, 95.0]),
            np.array([0.0, 0.0, 0.0]),
            np.array([10_000.0, 10_000.0, 0.0]),
            np.array([45.0, 45.0, 0.0]),
            np.array([6.0, 14.0, 0.0]),
            np.array([10_000.0, 10_000.0, 0.0]),
        )
        assert v_arr.dtype == np.bool_
        assert list(v_arr) == [True, False, False]
        assert c_arr[0] > 0.0 and c_arr[1] < 0.0 and math.isnan(c_arr[2])


def test_rust_batch_1t_mt_determinism_and_f32_widening() -> None:
    if dromic.get_backend() != "rust":
        pytest.skip("dromic[rust] not active")
    rng = np.random.default_rng(42)
    n = 5000
    lats = rng.uniform(-89.9, 89.9, n)
    lons = rng.uniform(-180.0, 180.0, n)
    hs = rng.uniform(-5000.0, 100_000.0, n)

    x1, y1, z1 = dromic.geodetic_to_ecef(lats, lons, hs, threads=1)
    xm, ym, zm = dromic.geodetic_to_ecef(lats, lons, hs, threads=4)
    np.testing.assert_array_equal(x1, xm)
    np.testing.assert_array_equal(y1, ym)
    np.testing.assert_array_equal(z1, zm)

    la1, lo1, h1 = dromic.ecef_to_geodetic(x1, y1, z1, threads=1)
    lam, lom, hm = dromic.ecef_to_geodetic(x1, y1, z1, threads=4)
    np.testing.assert_array_equal(la1, lam)
    np.testing.assert_array_equal(lo1, lom)
    np.testing.assert_array_equal(h1, hm)

    # f32 widening path matches f64 promotion identically
    xf, yf, zf = dromic.geodetic_to_ecef(
        lats.astype(np.float32), lons.astype(np.float32), hs.astype(np.float32)
    )
    xd, yd, zd = dromic.geodetic_to_ecef(
        lats.astype(np.float32).astype(np.float64),
        lons.astype(np.float32).astype(np.float64),
        hs.astype(np.float32).astype(np.float64),
    )
    np.testing.assert_array_equal(xf, xd)
    np.testing.assert_array_equal(yf, yd)
    np.testing.assert_array_equal(zf, zd)


@pytest.mark.skipif(torch is None, reason="PyTorch not installed")
def test_torch_cartesian_autodiff_including_equator() -> None:
    # Mid-latitude AND exact equator (z = 0) — must have zero NaN gradients!
    for lat_v, lon_v, h_v in [(36.85, -76.29, 1200.0), (0.0, 25.0, 500.0)]:
        lat = torch.tensor(lat_v, dtype=torch.float64, requires_grad=True)
        lon = torch.tensor(lon_v, dtype=torch.float64, requires_grad=True)
        h = torch.tensor(h_v, dtype=torch.float64, requires_grad=True)
        x, y, z = dromic.geodetic_to_ecef(lat, lon, h)
        la, lo, hh = dromic.ecef_to_geodetic(x, y, z)
        # Round-trip Jacobian is the exact identity matrix!
        for out_t, expected in [
            (la, (1.0, 0.0, 0.0)),
            (lo, (0.0, 1.0, 0.0)),
            (hh, (0.0, 0.0, 1.0)),
        ]:
            grads = torch.autograd.grad(out_t, (lat, lon, h), retain_graph=True)
            for g, exp in zip(grads, expected, strict=True):
                assert torch.isfinite(g).item(), f"Non-finite grad at ({lat_v}, {lon_v}, {h_v})"
                assert abs(g.item() - exp) < 1e-8

    # Horizon & ray-ellipsoid & LOS gradients via finite-difference check
    lat = torch.tensor(45.0, dtype=torch.float64, requires_grad=True)
    lon = torch.tensor(-75.0, dtype=torch.float64, requires_grad=True)
    h = torch.tensor(10_000.0, dtype=torch.float64, requires_grad=True)
    azi = torch.tensor(37.0, dtype=torch.float64, requires_grad=True)
    sl, gr, dip = dromic.geodetic_horizon(lat, lon, h, azi)
    g_h = torch.autograd.grad(sl + gr + dip, h)[0].item()
    eps = 1e-3
    sl_p, gr_p, dip_p = dromic.geodetic_horizon(45.0, -75.0, 10_000.0 + eps, 37.0)
    sl_m, gr_m, dip_m = dromic.geodetic_horizon(45.0, -75.0, 10_000.0 - eps, 37.0)
    fd = ((sl_p + gr_p + dip_p) - (sl_m + gr_m + dip_m)) / (2.0 * eps)
    assert abs(g_h - fd) / max(1.0, abs(fd)) < 1e-7

    # LOS clearance gradient
    h1 = torch.tensor(10_000.0, dtype=torch.float64, requires_grad=True)
    h2 = torch.tensor(12_000.0, dtype=torch.float64, requires_grad=True)
    vis, clr, _sr = dromic.geodetic_line_of_sight(45.0, 0.0, h1, 45.0, 6.0, h2)
    assert bool(vis.item()) is True
    g1, g2 = torch.autograd.grad(clr, (h1, h2))
    eps = 1e-2
    _, c1p, _ = dromic.geodetic_line_of_sight(45.0, 0.0, 10_000.0 + eps, 45.0, 6.0, 12_000.0)
    _, c1m, _ = dromic.geodetic_line_of_sight(45.0, 0.0, 10_000.0 - eps, 45.0, 6.0, 12_000.0)
    assert abs(g1.item() - (c1p - c1m) / (2.0 * eps)) < 1e-5
    assert torch.isfinite(g2).item()


@pytest.mark.skipif(jax is None, reason="JAX not installed")
def test_jax_cartesian_jit_vmap_and_grad() -> None:
    @jax.jit
    def roundtrip_sum(lat, lon, h):
        x, y, z = dromic.geodetic_to_ecef(lat, lon, h)
        la, lo, hh = dromic.ecef_to_geodetic(x, y, z)
        return la + lo + hh

    # Test both mid-latitude and exact equator (z = 0) under jit + grad!
    for lat_v in (36.85, 0.0):
        g_lat, g_lon, g_h = jax.grad(roundtrip_sum, argnums=(0, 1, 2))(
            jnp.array(lat_v), jnp.array(-76.29), jnp.array(1200.0)
        )
        assert abs(float(g_lat) - 1.0) < 1e-8
        assert abs(float(g_lon) - 1.0) < 1e-8
        assert abs(float(g_h) - 1.0) < 1e-8

    # vmap over AER + horizon
    lats = jnp.array([10.0, 45.0, -30.0])
    lons = jnp.array([0.0, -75.0, 120.0])
    hs = jnp.array([1000.0, 10_000.0, 50_000.0])
    azis = jnp.array([0.0, 90.0, 215.0])
    sl, gr, dip = jax.jit(jax.vmap(dromic.geodetic_horizon))(lats, lons, hs, azis)
    for i in range(3):
        sl_ref, gr_ref, dip_ref = dromic.geodetic_horizon(
            float(lats[i]), float(lons[i]), float(hs[i]), float(azis[i])
        )
        assert abs(float(sl[i]) - sl_ref) < 1e-6
        assert abs(float(gr[i]) - gr_ref) < 1e-4
        assert abs(float(dip[i]) - dip_ref) < 1e-10
