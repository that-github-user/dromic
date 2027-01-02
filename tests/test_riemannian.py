"""Tests for WGS84 Riemannian statistics (geodesic_mean, geodesic_median,
geodesic_enclosing_circle) and Closest Point of Approach (geodesic_cpa, rhumb_cpa)
across both pure-Python/NumPy and native Rust backends.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import dromic


@pytest.mark.parametrize("backend", ["numpy", "rust"])
def test_geodesic_mean_symmetry_and_zero_riemannian_gradient(backend: str) -> None:
    if backend == "rust" and dromic.get_backend() != "rust":
        pytest.skip("dromic[rust] not active")
    with dromic.backend(backend):
        # Symmetric square around (0, 0)
        lat, lon, rms = dromic.geodesic_mean([-10.0, -10.0, 10.0, 10.0], [-10.0, 10.0, -10.0, 10.0])
        assert abs(lat) < 1e-11 and abs(lon) < 1e-11 and rms > 1_500_000.0

        # Weighted asymmetric cluster crossing antimeridian: verify sum w_i * s_i * u_i == 0!
        lats = np.array([35.68, -33.86, 21.31, 37.77, -17.71])
        lons = np.array([139.69, 151.21, -157.86, -122.42, 178.06])
        w = np.array([1.2, 2.5, 0.8, 1.7, 3.1])
        mlat, mlon, mrms = dromic.geodesic_mean(lats, lons, weights=w)
        assert math.isfinite(mlat) and math.isfinite(mlon) and mrms > 0.0

        gn = ge = 0.0
        for i in range(len(lats)):
            az, _, s = dromic.geodesic_inverse(mlat, mlon, float(lats[i]), float(lons[i]))
            gn += float(w[i]) * s * math.cos(math.radians(az))
            ge += float(w[i]) * s * math.sin(math.radians(az))
        assert math.hypot(gn, ge) < 1e-5

        # Single point and invalid inputs
        assert dromic.geodesic_mean([45.0], [-75.0]) == (45.0, -75.0, 0.0)
        assert all(math.isnan(v) for v in dromic.geodesic_mean([], []))
        assert all(math.isnan(v) for v in dromic.geodesic_mean([95.0], [0.0]))
        assert all(
            math.isnan(v) for v in dromic.geodesic_mean([0.0, 1.0], [0.0, 1.0], weights=[-1.0, 2.0])
        )


@pytest.mark.parametrize("backend", ["numpy", "rust"])
def test_geodesic_median_interior_kkt_and_vertex_dominance(backend: str) -> None:
    if backend == "rust" and dromic.get_backend() != "rust":
        pytest.skip("dromic[rust] not active")
    with dromic.backend(backend):
        lats = np.array([36.85, 50.80, 40.71, 48.85, 25.76])
        lons = np.array([-76.29, -1.09, -74.01, 2.35, -80.19])

        # Heavy weight at index 0 dominates sum of remaining weights -> exact median is P0!
        la_v, lo_v, md_v = dromic.geodesic_median(lats, lons, weights=[10.0, 1.0, 1.0, 1.0, 1.0])
        assert abs(la_v - 36.85) < 1e-11 and abs(lo_v - (-76.29)) < 1e-11 and md_v > 0.0

        # Smooth interior unweighted median: verify exact KKT zero unit-vector sum sum u_i == 0!
        la, lo, mean_d = dromic.geodesic_median(lats, lons)
        rn = re = 0.0
        for i in range(len(lats)):
            az, _, s = dromic.geodesic_inverse(la, lo, float(lats[i]), float(lons[i]))
            assert s > 0.0
            rn += math.cos(math.radians(az))
            re += math.sin(math.radians(az))
        assert math.hypot(rn, re) < 1e-7

        # Verify median achieves strictly lower L1 distance sum than the Fréchet mean
        la_m, lo_m, _ = dromic.geodesic_mean(lats, lons)
        mean_l1 = float(np.mean(dromic.geodesic_distance(la_m, lo_m, lats, lons)))
        assert mean_d <= mean_l1 + 1e-6


@pytest.mark.parametrize("backend", ["numpy", "rust"])
def test_geodesic_enclosing_circle_minimality_and_coverage(backend: str) -> None:
    if backend == "rust" and dromic.get_backend() != "rust":
        pytest.skip("dromic[rust] not active")
    with dromic.backend(backend):
        # US + Canada cities (3-point acute circumcircle support)
        lats = np.array([34.05, 40.71, 41.88, 29.76, 47.61, 25.76, 39.74, 43.65, 32.72])
        lons = np.array(
            [-118.24, -74.01, -87.63, -95.37, -122.33, -80.19, -104.99, -79.38, -117.16]
        )
        clat, clon, rad = dromic.geodesic_enclosing_circle(lats, lons)
        dists = dromic.geodesic_distance(clat, clon, lats, lons)
        assert float(np.max(dists)) <= rad + 1e-5
        assert int(np.sum(np.abs(rad - dists) < 1e-2)) >= 2

        # Any 100 m shift of the center must increase the enclosing radius!
        for azi in (0.0, 90.0, 180.0, 270.0):
            pla, plo, _ = dromic.geodesic_direct(clat, clon, azi, 100.0)
            assert float(np.max(dromic.geodesic_distance(pla, plo, lats, lons))) > rad

        # 2-point circle -> exact midpoint & half-distance
        c2a, c2o, r2 = dromic.geodesic_enclosing_circle([0.0, 10.0], [0.0, 20.0])
        az, _, s12 = dromic.geodesic_inverse(0.0, 0.0, 10.0, 20.0)
        mid_a, mid_o, _ = dromic.geodesic_direct(0.0, 0.0, az, 0.5 * s12)
        assert abs(c2a - mid_a) < 1e-11 and abs(c2o - mid_o) < 1e-11 and abs(r2 - 0.5 * s12) < 1e-7


@pytest.mark.parametrize("backend", ["numpy", "rust"])
def test_geodesic_and_rhumb_cpa_collision_miss_and_batch(backend: str) -> None:
    if backend == "rust" and dromic.get_backend() != "rust":
        pytest.skip("dromic[rust] not active")
    with dromic.backend(backend):
        # 1. Exact symmetric geodesic collision (dist == 0)
        t, d, la1, lo1, la2, lo2 = dromic.geodesic_cpa(
            0.0, -1.0, 45.0, 100.0, 0.0, 1.0, 315.0, 100.0, t_min=0.0, t_max=5000.0
        )
        assert 1500.0 < t < 1650.0 and d < 1e-6
        assert abs(la1 - la2) < 1e-10 and abs(lo1 - lo2) < 1e-10

        # 2. Geodesic miss: verify local optimality D(t_cpa) <= D(t_cpa +- 0.5 s)
        tm, dm, p1a, p1o, p2a, p2o = dromic.geodesic_cpa(
            36.85, -76.29, 65.0, 250.0, 40.71, -74.01, 195.0, 220.0, t_min=0.0, t_max=5000.0
        )
        assert 0.0 < tm < 5000.0 and dm > 0.0
        assert abs(dromic.geodesic_distance(p1a, p1o, p2a, p2o) - dm) < 1e-6
        for dt in (-0.5, 0.5):
            a1, o1, _ = dromic.geodesic_direct(36.85, -76.29, 65.0, 250.0 * (tm + dt))
            a2, o2, _ = dromic.geodesic_direct(40.71, -74.01, 195.0, 220.0 * (tm + dt))
            assert dromic.geodesic_distance(a1, o1, a2, o2) >= dm - 1e-7

        # 3. Rhumb CPA miss + verify optimality
        tr, dr, r1a, r1o, r2a, r2o = dromic.rhumb_cpa(
            35.0, -75.0, 70.0, 20.0, 36.0, -74.0, 200.0, 15.0, t_min=0.0, t_max=10_000.0
        )
        assert 0.0 < tr < 10_000.0 and dr > 0.0
        assert abs(dromic.geodesic_distance(r1a, r1o, r2a, r2o) - dr) < 1e-6
        for dt in (-1.0, 1.0):
            a1, o1 = dromic.rhumb_direct(35.0, -75.0, 70.0, 20.0 * (tr + dt))
            a2, o2 = dromic.rhumb_direct(36.0, -74.0, 200.0, 15.0 * (tr + dt))
            assert dromic.geodesic_distance(a1, o1, a2, o2) >= dr - 1e-7

        # 4. Vectorized batch CPA across 2 encounters (plus invalid lane NaN safety)
        ts, ds, *_ = dromic.geodesic_cpa(
            np.array([0.0, 36.85, 95.0]),
            np.array([-1.0, -76.29, 0.0]),
            np.array([45.0, 65.0, 0.0]),
            np.array([100.0, 250.0, 10.0]),
            np.array([0.0, 40.71, 0.0]),
            np.array([1.0, -74.01, 0.0]),
            np.array([315.0, 195.0, 0.0]),
            np.array([100.0, 220.0, 10.0]),
            t_min=0.0,
            t_max=5000.0,
        )
        assert abs(ts[0] - t) < 1e-9 and abs(ts[1] - tm) < 1e-9
        assert math.isnan(ts[2]) and math.isnan(ds[2])


def test_riemannian_numpy_vs_rust_parity() -> None:
    if dromic.get_backend() != "rust":
        pytest.skip("dromic[rust] not active")
    lats = np.array([36.85, 50.80, 40.71, 48.85, 25.76])
    lons = np.array([-76.29, -1.09, -74.01, 2.35, -80.19])
    with dromic.backend("numpy"):
        m_np = dromic.geodesic_mean(lats, lons)
        med_np = dromic.geodesic_median(lats, lons)
        c_np = dromic.geodesic_enclosing_circle(lats, lons)
        cpa_np = dromic.geodesic_cpa(
            36.85, -76.29, 65.0, 250.0, 40.71, -74.01, 195.0, 220.0, t_max=5000.0
        )
    with dromic.backend("rust"):
        m_rs = dromic.geodesic_mean(lats, lons)
        med_rs = dromic.geodesic_median(lats, lons)
        c_rs = dromic.geodesic_enclosing_circle(lats, lons)
        cpa_rs = dromic.geodesic_cpa(
            36.85, -76.29, 65.0, 250.0, 40.71, -74.01, 195.0, 220.0, t_max=5000.0
        )
    for got, want in [(m_rs, m_np), (med_rs, med_np), (c_rs, c_np), (cpa_rs, cpa_np)]:
        np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-8)
