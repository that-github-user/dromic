"""Adversarial verification for ellipsoidal loxodrome-orthodrome (rhumb-geodesic) intersection.

Exhaustively verifies `geodesic_rhumb_intersect[_scalar]`,
`geodesic_rhumb_segment_intersect[_scalar]`, `geodesic_rhumb_segment_intersections`, and
`dromic.rust.geodesic_rhumb_*` across `"rust"`, `"numpy"`, and `"pyproj"` backends:
- 0-, 1-, 2-, and 3-root finite segments (incl. arched geodesic vs parallel, trans-equatorial
  S-curve 3-root, and antimeridian 3-root crossings), sorted by ascending `s_geod`.
- Exact surface residual `<= 15 nanometers` (comparing both `geodesic_direct(s_g)` and
  `rhumb_direct(s_r)` against the reported `(lat, lon)`).
- Clairaut tangencies (parallel vertex grazing & oblique tangency), tightly-wound `89.9999 deg`
  spirals, meridians, equator, poles, collinear/degenerate/invalid inputs, broadcasting,
  `MaskedArray`, `0-ULP` `1T == MT`, and Rust vs Python parity.
"""

from __future__ import annotations

import importlib.util
import math
import time
import warnings
from typing import Any

import numpy as np
import pytest
from tests._exact_wgs84_oracle import surface_error_m

import dromic
from dromic import _rhumb_geodesic_intersect as rgi


def _available_backends() -> list[str]:
    bes = ["numpy"]
    if importlib.util.find_spec("pyproj") is not None:
        bes.append("pyproj")
    if importlib.util.find_spec("dromic_rs") is not None:
        bes.append("rust")
    return bes


def _surface_err_scalar(la1: float, lo1: float, la2: float, lo2: float) -> float:
    return float(
        surface_error_m(
            np.array([la1], dtype=np.float64),
            np.array([lo1], dtype=np.float64),
            np.array([la2], dtype=np.float64),
            np.array([lo2], dtype=np.float64),
        )[0]
    )


def _verify_line_hit(
    lat_g: float,
    lon_g: float,
    azi_g: float,
    lat_r: float,
    lon_r: float,
    azi_r: float,
    hit: tuple[float, float, float, float],
    *,
    max_res_m: float = 1.5e-8,
    label: str = "",
) -> None:
    la, lo, sg, sr = hit
    assert all(math.isfinite(v) for v in hit), f"{label}: non-finite hit {hit}"
    assert -90.0 <= la <= 90.0 and -180.0 <= lo < 180.0, f"{label}: out-of-range ({la}, {lo})"
    g_la, g_lo, _ = dromic.geodesic_direct_scalar(lat_g, lon_g, azi_g, sg)
    r_la, r_lo = dromic.rhumb_direct_scalar(lat_r, lon_r, azi_r, sr)
    err_g = _surface_err_scalar(la, lo, g_la, g_lo)
    err_r = _surface_err_scalar(la, lo, r_la, r_lo)
    err_gr = _surface_err_scalar(g_la, g_lo, r_la, r_lo)
    worst = max(err_g, err_r, err_gr)
    assert worst <= max_res_m, (
        f"{label}: residual {worst:.3e} m > {max_res_m:.3e} m "
        f"(g={err_g:.3e}, r={err_r:.3e}, gr={err_gr:.3e})"
    )


def _verify_segment_hit(
    g1: tuple[float, float],
    g2: tuple[float, float],
    r1: tuple[float, float],
    r2: tuple[float, float],
    hit: tuple[float, float, float, float],
    *,
    max_res_m: float = 1.5e-8,
    label: str = "",
) -> None:
    _la, _lo, sg, sr = hit
    az_g, _, len_g = dromic.geodesic_inverse_scalar(g1[0], g1[1], g2[0], g2[1])
    az_r, len_r = dromic.rhumb_inverse_scalar(r1[0], r1[1], r2[0], r2[1])
    assert -1e-6 <= sg <= len_g + 1e-6, f"{label}: sg={sg} outside [0, {len_g}]"
    assert -1e-6 <= sr <= len_r + 1e-6, f"{label}: sr={sr} outside [0, {len_r}]"
    _verify_line_hit(g1[0], g1[1], az_g, r1[0], r1[1], az_r, hit, max_res_m=max_res_m, label=label)


# ---------------------------------------------------------------------------
# 1. Finite-Segment 0-, 1-, 2-, and 3-Root Crossings (incl. Antimeridian)
# ---------------------------------------------------------------------------


def test_geodesic_rhumb_segment_0_1_2_3_roots_and_antimeridian() -> None:
    """Finite geodesic & rhumb segments produce exact 0, 1, 2, & 3 crossings sorted by `s_geod`."""
    # Construct canonical 0, 1, 2, 3-root segment pairs:
    # - 0-root: disjoint hemispheres
    case_0 = ((10.0, 0.0), (20.0, 10.0), (-30.0, 100.0), (-20.0, 110.0))
    # - 1-root: simple transverse X crossing across equator
    case_1 = ((-10.0, 0.0), (10.0, 20.0), (10.0, 0.0), (-10.0, 20.0))
    # - 2-root: arched northern geodesic (40, -60) -> (40, 60) arches to ~56.8 deg N,
    #           crossed twice by zonal parallel rhumb at lat = 50 deg N!
    case_2 = ((40.0, -60.0), (40.0, 60.0), (50.0, -60.0), (50.0, 60.0))
    # - 3-root: trans-equatorial S-curve geodesic (-30, -60) -> (30, 60) vs rhumb connecting
    #           the same endpoints (shares both endpoints AND crosses symmetrically at (0, 0)!)
    #           Extend slightly on both ends so all 3 crossings are strictly interior!
    g_az3, _, g_len3 = dromic.geodesic_inverse_scalar(-30.0, -60.0, 30.0, 60.0)
    # Shorten geodesic slightly or nudge rhumb slightly so 3 strictly interior crossings exist:
    # Geodesic (-30,-60)->(30,60) is south of rhumb for lon<0 and north of rhumb for lon>0;
    # at (-30,-60) and (30,60) they meet! Extending both segments by 100 km beyond each endpoint
    # guarantees 3 clean strictly-interior crossings: near (-30,-60), at (0,0), near (30,60).
    g3_start = dromic.geodesic_direct_scalar(-30.0, -60.0, g_az3, -100_000.0)[:2]
    g3_end = dromic.geodesic_direct_scalar(-30.0, -60.0, g_az3, g_len3 + 100_000.0)[:2]
    r_az3, r_len3 = dromic.rhumb_inverse_scalar(-30.0, -60.0, 30.0, 60.0)
    r3_start = dromic.rhumb_direct_scalar(-30.0, -60.0, r_az3, -100_000.0)
    r3_end = dromic.rhumb_direct_scalar(-30.0, -60.0, r_az3, r_len3 + 100_000.0)
    case_3 = (g3_start, g3_end, r3_start, r3_end)

    # - 3-root antimeridian: shift the exact same 3-root S-curve by +180 deg across +-180!
    def _shift180(pt: tuple[float, float]) -> tuple[float, float]:
        lon = ((pt[1] + 180.0 + 180.0) % 360.0) - 180.0
        return (pt[0], lon)

    case_3_anti = (
        _shift180(g3_start),
        _shift180(g3_end),
        _shift180(r3_start),
        _shift180(r3_end),
    )

    cases = [
        ("0_root", case_0, 0),
        ("1_root", case_1, 1),
        ("2_root_arch", case_2, 2),
        ("3_root_scurve", case_3, 3),
        ("3_root_antimeridian", case_3_anti, 3),
    ]

    backends = _available_backends()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for name, (g1, g2, r1, r2), expected_n in cases:
            per_be: list[tuple[np.ndarray[Any, Any], ...]] = []
            for be in backends:
                with dromic.geodesic_backend(be):  # type: ignore[arg-type]
                    lats, lons, sgs, srs = dromic.geodesic_rhumb_segment_intersections(
                        g1[0], g1[1], g2[0], g2[1], r1[0], r1[1], r2[0], r2[1]
                    )
                    assert lats.dtype == np.float64 and lats.shape == (expected_n,)
                    assert lons.shape == (expected_n,) and sgs.shape == (expected_n,)
                    assert srs.shape == (expected_n,)

                    first = dromic.geodesic_rhumb_segment_intersect_scalar(
                        g1[0], g1[1], g2[0], g2[1], r1[0], r1[1], r2[0], r2[1]
                    )
                    if expected_n == 0:
                        assert all(math.isnan(v) for v in first)
                    else:
                        # Strictly ascending s_geod
                        if expected_n > 1:
                            assert bool(np.all(np.diff(sgs) > 1.0)), f"{name}/{be}: not sorted"
                        for k in range(expected_n):
                            _verify_segment_hit(
                                g1,
                                g2,
                                r1,
                                r2,
                                (float(lats[k]), float(lons[k]), float(sgs[k]), float(srs[k])),
                                label=f"{name}/{be}[{k}]",
                            )
                        # First-hit API must match hit[0]
                        assert abs(first[0] - float(lats[0])) <= 1e-12
                        assert abs(math.remainder(first[1] - float(lons[0]), 360.0)) <= 1e-12
                        assert abs(first[2] - float(sgs[0])) <= 1e-7
                        assert abs(first[3] - float(srs[0])) <= 1e-7
                    per_be.append((lats, lons, sgs, srs))

            # Cross-backend parity across numpy, pyproj, rust
            ref_la, ref_lo, ref_sg, ref_sr = per_be[0]
            for la_b, lo_b, sg_b, sr_b in per_be[1:]:
                if expected_n > 0:
                    np.testing.assert_allclose(sg_b, ref_sg, rtol=0.0, atol=1.5e-7)
                    np.testing.assert_allclose(sr_b, ref_sr, rtol=0.0, atol=1.5e-7)
                    err = float(np.max(surface_error_m(la_b, lo_b, ref_la, ref_lo)))
                    assert err <= 1.5e-7, f"{name}: cross-backend surface diff {err:.3e} m"


# ---------------------------------------------------------------------------
# 2. Unbounded Intersections, Clairaut Tangencies, Spirals, Corner Cases
# ---------------------------------------------------------------------------


def test_geodesic_rhumb_unbounded_randomized_tangencies_spirals_and_corners() -> None:
    """Randomized pairs (`<= 15 nanometers`), tangencies, `89.9999 deg` spirals & corner cases."""
    rng = np.random.default_rng(20260705)
    backends = _available_backends()

    # 1. 80 randomized crossings guaranteed to cross near a known anchor point (lat0, lon0)
    n_rand = 80
    la0 = rng.uniform(-72.0, 72.0, n_rand)
    lo0 = rng.uniform(-180.0, 180.0, n_rand)
    az_g = rng.uniform(0.0, 360.0, n_rand)
    # Ensure non-collinear rhumb bearing at anchor (delta >= 12 deg)
    az_r = (az_g + rng.choice([-1.0, 1.0], n_rand) * rng.uniform(12.0, 168.0, n_rand)) % 360.0
    off_g = rng.uniform(-400_000.0, 400_000.0, n_rand)
    off_r = rng.uniform(-400_000.0, 400_000.0, n_rand)

    g_la, g_lo, g_az_start = dromic.geodesic_direct(la0, lo0, az_g, off_g)
    r_la, r_lo = dromic.rhumb_direct(la0, lo0, az_r, off_r)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        per_be_batch: list[tuple[np.ndarray[Any, Any], ...]] = []
        for be in backends:
            with dromic.geodesic_backend(be):  # type: ignore[arg-type]
                b1 = dromic.geodesic_rhumb_intersect(
                    g_la, g_lo, g_az_start, r_la, r_lo, az_r, threads=1
                )
                b4 = dromic.geodesic_rhumb_intersect(
                    g_la, g_lo, g_az_start, r_la, r_lo, az_r, threads=4
                )
                # 0-ULP 1T == 4T determinism
                for a1, a4 in zip(b1, b4, strict=True):
                    np.testing.assert_array_equal(a1, a4)
                for i in range(n_rand):
                    _verify_line_hit(
                        float(g_la[i]),
                        float(g_lo[i]),
                        float(g_az_start[i]),
                        float(r_la[i]),
                        float(r_lo[i]),
                        float(az_r[i]),
                        (float(b1[0][i]), float(b1[1][i]), float(b1[2][i]), float(b1[3][i])),
                        label=f"rand/{be}[{i}]",
                    )
                per_be_batch.append(b1)

        # Cross-backend batch parity
        ref_b = per_be_batch[0]
        for other_b in per_be_batch[1:]:
            err = float(np.max(surface_error_m(other_b[0], other_b[1], ref_b[0], ref_b[1])))
            assert err <= 1.5e-7, f"batch cross-backend diff {err:.3e} m"

        # 2. Clairaut tangencies (parallel vertex grazing & oblique tangency)
        for be in backends:
            with dromic.geodesic_backend(be):  # type: ignore[arg-type]
                # Geodesic starting at vertex (45, 0) heading east (90 deg) grazes parallel 45 deg N
                hit_tan = dromic.geodesic_rhumb_intersect_scalar(45.0, 0.0, 90.0, 45.0, 5.0, 90.0)
                _verify_line_hit(
                    45.0, 0.0, 90.0, 45.0, 5.0, 90.0, hit_tan, max_res_m=1e-6, label=f"tan_par/{be}"
                )
                assert abs(hit_tan[0] - 45.0) <= 1e-6

                # Oblique Clairaut tangency: geodesic & rhumb share point (30, 10) & azimuth 55 deg
                hit_ob = dromic.geodesic_rhumb_intersect_scalar(30.0, 10.0, 55.0, 30.0, 10.0, 55.0)
                _verify_line_hit(
                    30.0,
                    10.0,
                    55.0,
                    30.0,
                    10.0,
                    55.0,
                    hit_ob,
                    max_res_m=1e-6,
                    label=f"tan_ob/{be}",
                )

                # 3. Tightly wound near-parallel rhumb spirals (must stay O(1) fast & accurate!)
                t0 = time.perf_counter()
                for spi_az in (89.9999, 270.0001):
                    h_sp = dromic.geodesic_rhumb_intersect_scalar(
                        20.0, 0.0, 35.0, 20.0, 10.0, spi_az
                    )
                    _verify_line_hit(
                        20.0, 0.0, 35.0, 20.0, 10.0, spi_az, h_sp, label=f"spiral_{spi_az}/{be}"
                    )
                assert time.perf_counter() - t0 < 1.0, f"Tightly-wound spiral too slow on {be}"

                # 4. Meridional, equatorial, polar & collinear / disjoint / invalid corner cases
                # Meridian geodesic vs oblique rhumb
                h_mer = dromic.geodesic_rhumb_intersect_scalar(10.0, 20.0, 0.0, 15.0, 10.0, 60.0)
                _verify_line_hit(10.0, 20.0, 0.0, 15.0, 10.0, 60.0, h_mer, label=f"mer/{be}")
                # Equatorial geodesic vs oblique rhumb
                h_eq = dromic.geodesic_rhumb_intersect_scalar(0.0, 0.0, 90.0, 10.0, 5.0, 210.0)
                _verify_line_hit(0.0, 0.0, 90.0, 10.0, 5.0, 210.0, h_eq, label=f"eq/{be}")
                # Polar start geodesic
                h_pol = dromic.geodesic_rhumb_intersect_scalar(90.0, 0.0, 180.0, 45.0, -5.0, 90.0)
                _verify_line_hit(90.0, 0.0, 180.0, 45.0, -5.0, 90.0, h_pol, label=f"pole/{be}")

                # Collinear equator, collinear meridian, disjoint parallel, invalid -> all NaN
                nan_cases = [
                    (0.0, 0.0, 90.0, 0.0, 10.0, 90.0),  # collinear equator
                    (10.0, 20.0, 0.0, 30.0, 20.0, 0.0),  # collinear meridian
                    (0.0, 0.0, 90.0, 10.0, 0.0, 90.0),  # equator vs parallel at 10 N (disjoint!)
                    (95.0, 0.0, 45.0, 0.0, 10.0, 315.0),  # invalid lat_g
                    (0.0, 0.0, 45.0, -95.0, 10.0, 315.0),  # invalid lat_r
                    (0.0, math.nan, 45.0, 0.0, 10.0, 315.0),  # NaN lon
                    (0.0, 0.0, math.inf, 0.0, 10.0, 315.0),  # Inf azi
                ]
                for nc in nan_cases:
                    res_n = dromic.geodesic_rhumb_intersect_scalar(*nc)
                    assert all(math.isnan(v) for v in res_n), f"Expected NaN for {nc}/{be}: {res_n}"

                # Degenerate & invalid segment inputs -> empty / NaN
                for bad_seg in (
                    (10.0, 10.0, 10.0, 10.0, 0.0, 0.0, 20.0, 20.0),  # zero-length geodesic
                    (0.0, 0.0, 20.0, 20.0, 10.0, 10.0, 10.0, 10.0),  # zero-length rhumb
                    (95.0, 0.0, 10.0, 10.0, 0.0, 0.0, 10.0, 10.0),  # invalid lat
                ):
                    seg_first = dromic.geodesic_rhumb_segment_intersect_scalar(*bad_seg)
                    seg_all = dromic.geodesic_rhumb_segment_intersections(*bad_seg)
                    assert all(math.isnan(v) for v in seg_first)
                    assert all(arr.size == 0 for arr in seg_all)


# ---------------------------------------------------------------------------
# 3. Broadcasting, MaskedArray, Segment Batch 1T == MT & `dromic.rust` Direct
# ---------------------------------------------------------------------------


def test_geodesic_rhumb_broadcast_masked_batch_and_direct_rust_callables() -> None:
    """Broadcasting, MaskedArray, batch segment 0-ULP 1T == MT, & `dromic.rust` direct scalars."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # Broadcasting scalar + 1-D array + MaskedArray
        r_lons = np.array([5.0, 10.0, 15.0, 20.0], dtype=np.float64)
        ma_lons: Any = np.ma.masked_array(r_lons, mask=[False, True, False, False])
        for be in _available_backends():
            with dromic.geodesic_backend(be):  # type: ignore[arg-type]
                la, lo, sg, sr = dromic.geodesic_rhumb_intersect(
                    0.0, 0.0, 45.0, 0.0, ma_lons, 315.0
                )
                assert la.shape == (4,) and type(la) is np.ndarray
                assert np.isfinite(la[0]) and np.isnan(la[1]) and np.isfinite(la[2])
                assert np.isnan(lo[1]) and np.isnan(sg[1]) and np.isnan(sr[1])

                # Batch segment intersect 1T == 4T determinism
                n = 64
                rng = np.random.default_rng(20260706)
                g1_la = rng.uniform(-20.0, -5.0, n)
                g1_lo = rng.uniform(-10.0, 0.0, n)
                g2_la = rng.uniform(5.0, 20.0, n)
                g2_lo = rng.uniform(10.0, 20.0, n)
                r1_la = rng.uniform(5.0, 20.0, n)
                r1_lo = rng.uniform(-10.0, 0.0, n)
                r2_la = rng.uniform(-20.0, -5.0, n)
                r2_lo = rng.uniform(10.0, 20.0, n)
                g1_la[0] = 95.0  # invalid lane
                s1 = dromic.geodesic_rhumb_segment_intersect(
                    g1_la, g1_lo, g2_la, g2_lo, r1_la, r1_lo, r2_la, r2_lo, threads=1
                )
                s4 = dromic.geodesic_rhumb_segment_intersect(
                    g1_la, g1_lo, g2_la, g2_lo, r1_la, r1_lo, r2_la, r2_lo, threads=4
                )
                for a1, a4 in zip(s1, s4, strict=True):
                    np.testing.assert_array_equal(a1, a4)
                assert math.isnan(float(s1[0][0])) and bool(np.all(np.isfinite(s1[0][1:])))

                # Empty n == 0 batch
                emp = np.empty(0, dtype=np.float64)
                e_res = dromic.geodesic_rhumb_intersect(emp, emp, emp, emp, emp, emp)
                assert all(arr.shape == (0,) and arr.dtype == np.float64 for arr in e_res)

        # Direct `dromic.rust.geodesic_rhumb_*` callables (when dromic_rs installed)
        if importlib.util.find_spec("dromic_rs") is not None:
            import dromic.rust as drs

            h1 = drs.geodesic_rhumb_intersect_scalar(0.0, 0.0, 45.0, 0.0, 10.0, 315.0)
            _verify_line_hit(0.0, 0.0, 45.0, 0.0, 10.0, 315.0, h1, label="rust_direct_line")
            h2 = drs.geodesic_rhumb_segment_intersect_scalar(
                40.0, -60.0, 40.0, 60.0, 50.0, -60.0, 50.0, 60.0
            )
            _verify_segment_hit(
                (40.0, -60.0),
                (40.0, 60.0),
                (50.0, -60.0),
                (50.0, 60.0),
                h2,
                label="rust_direct_seg",
            )
            hall = drs.geodesic_rhumb_segment_intersections_scalar(
                40.0, -60.0, 40.0, 60.0, 50.0, -60.0, 50.0, 60.0
            )
            assert all(arr.shape == (2,) and arr.dtype == np.float64 for arr in hall)
            assert float(hall[0][0]) == h2[0] and float(hall[2][0]) == h2[2]
            hn = drs.geodesic_rhumb_intersect_next_scalar(0.0, 0.0, 45.0, 20.0, 0.0, 90.0, 0.0)
            assert math.isfinite(hn[0]) and hn[2] > 0.0
            hw = drs.geodesic_rhumb_intersections_within_scalar(
                0.0, 0.0, 45.0, 20.0, 0.0, 90.0, 20_000_000.0, 0.0, None, 16
            )
            # The next crossing comes from one evaluation, so both lengths differ by rounding errors
            assert len(hw[0]) == 2 and abs(float(hw[2][0]) - hn[2]) < 1e-8


def test_global_optimality_beyond_one_revolution_and_triple_root() -> None:
    """Closest crossing beyond one revolution + near-q=1 triple-root recovery."""
    # Three WGS84 cases whose global J = |s_g| + |s_r| optimum lies outside [-pi-0.15, pi+0.15]
    window_cases = [
        (0.0, 0.0, 20.0, -9.422313, 183.233453, 160.2164, 21_200_000.0),
        (30.0, 0.0, 80.0, -31.236559, 190.983025, 93.1289, 21_200_000.0),
        (40.0, 0.0, 60.0, -47.319939, 205.412682, 99.9836, 25_000_000.0),
    ]
    for backend in _available_backends():
        with dromic.geodesic_backend(backend):  # type: ignore[arg-type]
            for idx, (lg, log, ag, lr, lor, ar, max_j) in enumerate(window_cases):
                hit = dromic.geodesic_rhumb_intersect_scalar(lg, log, ag, lr, lor, ar)
                _verify_line_hit(lg, log, ag, lr, lor, ar, hit, label=f"{backend}_win_{idx}")
                j = abs(hit[2]) + abs(hit[3])
                assert j <= max_j, f"{backend} window case {idx}: J={j:.1f} > {max_j:.1f}"

            # Triple-root equatorial inflection (gap=5e-11 rad -> 3 roots ~155 m apart)
            gap_deg = math.degrees(5e-11)
            la1, lo1, _ = dromic.geodesic_direct_scalar(0.0, 0.0, 225.0, 500.0)
            la2, lo2, _ = dromic.geodesic_direct_scalar(0.0, 0.0, 45.0, 500.0)
            rla1, rlo1 = dromic.rhumb_direct_scalar(0.0, 0.0, 225.0 + gap_deg, 500.0)
            rla2, rlo2 = dromic.rhumb_direct_scalar(0.0, 0.0, 45.0 + gap_deg, 500.0)
            lats, _, sgs, _ = dromic.geodesic_rhumb_segment_intersections(
                la1, lo1, la2, lo2, rla1, rlo1, rla2, rlo2
            )
            assert len(lats) == 3, f"{backend} triple root expected 3, got {len(lats)}"
            assert float(sgs[0]) < float(sgs[1]) < float(sgs[2])


def test_next_and_within_modes_rust_numpy_parity() -> None:
    """Verify geodesic_rhumb_intersect_next and geodesic_rhumb_intersections_within."""
    results_within: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for backend in _available_backends():
        with dromic.geodesic_backend(backend):  # type: ignore[arg-type]
            lats, lons, sgs, srs = dromic.geodesic_rhumb_intersections_within(
                0.0, 0.0, 45.0, 20.0, 0.0, 90.0, 45_000_000.0
            )
            assert len(lats) >= 2
            assert bool(np.all(np.diff(sgs) > 0.0))
            results_within[backend] = (lats, lons, sgs, srs)

            # Step forward with `next` and verify 1-to-1 match against `within`
            s_min = 0.0
            for idx in range(len(lats)):
                hn = dromic.geodesic_rhumb_intersect_next_scalar(
                    0.0, 0.0, 45.0, 20.0, 0.0, 90.0, s_min
                )
                _verify_line_hit(0.0, 0.0, 45.0, 20.0, 0.0, 90.0, hn, label=f"{backend}_next_{idx}")
                assert abs(hn[2] - float(sgs[idx])) <= 1e-6
                s_min = hn[2] + 1.0

            # Broadcasted batch `next` with 1T == 4T determinism
            n = 32
            rng = np.random.default_rng(20261213)
            lg = rng.uniform(-60.0, 60.0, n)
            log = rng.uniform(-180.0, 180.0, n)
            ag = rng.uniform(10.0, 80.0, n)
            lr = rng.uniform(-60.0, 60.0, n)
            lor = rng.uniform(-180.0, 180.0, n)
            ar = rng.uniform(10.0, 80.0, n)
            b1 = dromic.geodesic_rhumb_intersect_next(lg, log, ag, lr, lor, ar, 0.0, threads=1)
            b4 = dromic.geodesic_rhumb_intersect_next(lg, log, ag, lr, lor, ar, 0.0, threads=4)
            for a1, a4 in zip(b1, b4, strict=True):
                np.testing.assert_array_equal(a1, a4)
            assert bool(np.all(b1[2] >= 0.0))

            # s_rhumb_max filter + disjoint parallel
            fl, _, _, fsr = dromic.geodesic_rhumb_intersections_within(
                0.0,
                0.0,
                45.0,
                0.0,
                2.0,
                315.0,
                1_000_000.0,
                s_geod_min=-1_000_000.0,
                s_rhumb_max=500_000.0,
            )
            assert len(fl) == 1 and abs(float(fsr[0])) <= 500_000.0
            disj = dromic.geodesic_rhumb_intersect_next_scalar(0.0, 0.0, 70.0, 40.0, 0.0, 90.0)
            assert all(math.isnan(v) for v in disj)

            # Invalid max_hits raises ValueError
            with pytest.raises(ValueError, match="max_hits"):
                dromic.geodesic_rhumb_intersections_within(
                    0.0, 0.0, 45.0, 20.0, 0.0, 90.0, 20_000_000.0, max_hits=-1
                )

    if "rust" in results_within and "numpy" in results_within:
        for a_r, a_n in zip(results_within["rust"], results_within["numpy"], strict=True):
            np.testing.assert_allclose(a_r, a_n, atol=1e-7, rtol=0.0)


@pytest.mark.parametrize("backend", _available_backends())
def test_next_from_right_behind_a_crossing_next_to_a_pole(backend: str) -> None:
    """A query that starts right behind a crossing returns the following one.

    Next to a pole the samples of a crossing lie close together, and the solver must not compute the
    crossing behind the start a second time from the other side of the vertex.
    """
    n = 3_000 if backend == "rust" else 300
    rng = np.random.default_rng(20261226)
    # Geodesics that pass a pole at 1e-9 to 1 degree
    lines = np.stack(
        [
            rng.uniform(-60.0, 60.0, n),
            rng.uniform(-180.0, 180.0, n),
            rng.choice([0.0, 180.0], n) + rng.choice([-1, 1], n) * 10.0 ** rng.uniform(-9, 0, n),
            np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n))),
            rng.uniform(-180.0, 180.0, n),
            rng.uniform(0.0, 360.0, n),
        ]
    )
    starts = rng.uniform(-4e7, 4e7, n)
    with dromic.geodesic_backend(backend):  # type: ignore[arg-type]
        for _ in range(3):
            here = np.asarray(dromic.geodesic_rhumb_intersect_next(*lines, starts)[2])
            for behind in (1e-7, 1e-6, 1e-5):
                after = np.asarray(dromic.geodesic_rhumb_intersect_next(*lines, here + behind)[2])
                # Two crossings can lie this close together only at a contact
                close = np.flatnonzero(after < here + 1e-3)
                for i in close.tolist():
                    found = dromic.geodesic_rhumb_intersections_within(
                        *lines[:, i].tolist(),
                        float(here[i]) + 1e-3,
                        s_geod_min=float(here[i]) - 1e-3,
                    )[2]
                    assert len(found) >= 2, (behind, lines[:, i].tolist(), here[i], after[i])
            starts = here + 1.0


@pytest.mark.parametrize("backend", _available_backends())
def test_parallel_at_the_vertex_of_a_nearly_equatorial_geodesic(backend: str) -> None:
    """The gap to the parallel keeps its digits where the geodesic stays close to the equator.

    The curves overlap by 471 nm and by 1 um. The expected lengths come from 45-digit arithmetic.
    """
    # fmt: off
    cases = (
        ((-0.5277746890752554, -148.83969357826675, 263.9579325533071, -6.085085705571413,
          118.94073825450016, 90.0), (9432299.590674333, 9432314.612281235), 0.02),
        ((0.01, 10.0, 89.97, 0.03171853615779671, 0.0, 90.0),
         (7946118.743117038, 7946422.33993439), 0.002),
    )
    # fmt: on
    with dromic.geodesic_backend(backend):  # type: ignore[arg-type]
        for line, expected, tolerance in cases:
            s_geod = dromic.geodesic_rhumb_intersections_within(*line, 1.2e7)[2]
            assert len(s_geod) == 2
            np.testing.assert_allclose(s_geod, expected, rtol=0.0, atol=tolerance)


@pytest.mark.parametrize("backend", _available_backends())
def test_crossings_that_version_1_0_0_lost(backend: str) -> None:
    """A closest crossing near the equator, and a crossing of segments that end near a pole.

    Version 1.0.0 with the Rust backend returned a crossing whose lengths have a sum that is 9.6 km
    larger, and no crossing for the segments.
    """
    # fmt: off
    lines = (-0.04097119121168751, 102.37018427789661, -90.07352332441432,
             -0.007068508928168632, 102.93679805877156, -90.05219355870149)
    segments = (-77.88523012018477, -61.60668078328111, -77.50692774935936, -61.544681487299016,
                -88.9096125590292, -32.67343719835367, 89.98969123501305, 160.4908926313368)
    # fmt: on
    with dromic.geodesic_backend(backend):  # type: ignore[arg-type]
        for copies in (1, 9):
            columns = np.repeat(np.array(lines)[:, None], copies, axis=1)
            s_geod, s_rhumb = dromic.geodesic_rhumb_intersect(*columns)[2:]
            np.testing.assert_allclose(s_geod, -8858362.418997442, rtol=0.0, atol=1e-6)
            np.testing.assert_allclose(s_rhumb, -8795282.936120126, rtol=0.0, atol=1e-6)
            columns = np.repeat(np.array(segments)[:, None], copies, axis=1)
            s_geod, s_rhumb = dromic.geodesic_rhumb_segment_intersect(*columns)[2:]
            np.testing.assert_allclose(s_geod, 10515.711561080, rtol=0.0, atol=1e-6)
            np.testing.assert_allclose(s_rhumb, 1268396.9588051950, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("backend", _available_backends())
def test_a_common_start_is_the_next_crossing(backend: str) -> None:
    """Rounding errors cannot place the common start of both curves before the given position."""
    rng = np.random.default_rng(23)
    n = 40
    lat, lon, azi = (rng.uniform(-x, x, n) for x in (89.0, 180.0, 180.0))
    with dromic.geodesic_backend(backend):  # type: ignore[arg-type]
        for angle in (90.0, 1.0, 0.1, 1e-3, 1e-6, 1e-9):
            bearing = azi + angle * rng.choice([-1.0, 1.0], n)
            lines = (lat, lon, azi, lat, lon, bearing)
            found = dromic.geodesic_rhumb_intersect_next(*lines)
            np.testing.assert_array_equal(found, (lat, lon, np.zeros(n), np.zeros(n)))
            first = [float(column[0]) for column in lines]
            assert dromic.geodesic_rhumb_intersect_next_scalar(*first) == (*first[:2], 0.0, 0.0)
        # Coinciding curves have no crossing
        nothing = dromic.geodesic_rhumb_intersect_next_scalar(10.0, 20.0, 0.0, 10.0, 20.0, 180.0)
        assert all(math.isnan(x) for x in nothing)


@pytest.mark.parametrize("backend", _available_backends())
def test_a_common_start_belongs_to_every_enumeration(backend: str) -> None:
    """An enumeration contains the common start of both curves once, also at an end of its range."""
    rng = np.random.default_rng(24)
    with dromic.geodesic_backend(backend):  # type: ignore[arg-type]
        for angle in (80.0, 1.0, 0.1, 1e-3, 1e-6, 1e-9):
            for _ in range(10):
                lat, lon, azi = (float(rng.uniform(-x, x)) for x in (89.0, 180.0, 180.0))
                bearing = azi + angle * float(rng.choice([-1.0, 1.0]))
                for azi_g, azi_r in ((azi, bearing), (90.0 + bearing - azi, 90.0)):
                    lines = (lat, lon, azi_g, lat, lon, azi_r)
                    before, after, both = (
                        np.array(
                            dromic.geodesic_rhumb_intersections_within(*lines, b, s_geod_min=a)
                        )
                        for a, b in ((-3e7, 0.0), (0.0, 3e7), (-3e7, 3e7))
                    )
                    start = (lat, lon, 0.0, 0.0)
                    np.testing.assert_array_equal(before[:, -1], start)
                    np.testing.assert_array_equal(after[:, 0], start)
                    np.testing.assert_array_equal(both, np.hstack((before[:, :-1], after)))
                    few = dromic.geodesic_rhumb_intersections_within(
                        *lines, 3e7, s_geod_min=-3e7, max_hits=2
                    )
                    np.testing.assert_array_equal(few, both[:, :2])


@pytest.mark.parametrize("backend", _available_backends())
@pytest.mark.parametrize("azi_g", [0.0, 180.0, 90.0, 35.0])
def test_short_enumerations_contain_the_first_crossings(backend: str, azi_g: float) -> None:
    """``max_hits`` keeps the crossings that the geodesic reaches first, also along a meridian."""
    with dromic.geodesic_backend(backend):  # type: ignore[arg-type]
        for azi_r in (90.0, 0.0, 60.0):
            if azi_g == azi_r == 90.0:
                continue  # the equator meets no other parallel
            for start in (-1e8, 3e7):
                full, *short = (
                    np.array(
                        dromic.geodesic_rhumb_intersections_within(
                            5.0, 0.0, azi_g, 10.0, 20.0, azi_r, 1.5e8, s_geod_min=start, max_hits=n
                        )
                    )
                    for n in (1024, 1, 2, 3)
                )
                assert full.shape[1] >= 3
                assert np.all(np.diff(full[2]) > 0.0)
                for n, few in enumerate(short, 1):
                    np.testing.assert_array_equal(few, full[:, :n])


@pytest.mark.parametrize("backend", _available_backends())
def test_next_crossing_right_before_the_given_position(backend: str) -> None:
    """A crossing up to 30 nanometers before the given position counts as lying at it."""
    lines = (12.0, 5.0, 40.0, 20.0, 12.0, 110.0)
    with dromic.geodesic_backend(backend):  # type: ignore[arg-type]
        crossing = dromic.geodesic_rhumb_intersect_next_scalar(*lines)
        for behind in (0.0, 5e-9, 2e-8):
            bound = crossing[2] + behind
            again = dromic.geodesic_rhumb_intersect_next_scalar(*lines, bound)
            np.testing.assert_allclose(again, crossing, rtol=0.0, atol=3e-8)
            assert again[2] >= bound
        after = dromic.geodesic_rhumb_intersect_next_scalar(*lines, crossing[2] + 1e-6)
        assert after[2] > crossing[2] + 1e6


@pytest.mark.parametrize("backend", _available_backends())
def test_closest_crossing_beyond_half_a_revolution(backend: str) -> None:
    """The two exceptions of Theorem 22 in ``docs/derivation.md``.

    On the first three pairs the loxodrome runs past the geodesic one revolution before the closest
    crossing without meeting it. On the others the crossing lies next to the place opposite to the
    start of the geodesic. An enumeration of all crossings within one and a half revolutions gives
    the expected lengths.
    """
    # fmt: off
    lines = (
        (31.26, 0.0, -59.97, 65.306, -144.348, -70.214),
        (-35.307, 0.0, -120.808, -49.847, -45.132, -112.249),
        (7.621, 0.0, -135.103, 53.557, 95.753, 126.819),
        (57.531, 0.0, 62.733, -74.034, -95.72, -63.564),
        (16.792, 0.0, -47.55, -50.649, -178.403, 178.167),
        (22.538, 0.0, -108.754, 68.738, 38.871, -49.904),
    )
    # fmt: on
    half = 20_037_508.4
    with dromic.geodesic_backend(backend):  # type: ignore[arg-type]
        for line in lines:
            found = dromic.geodesic_rhumb_intersections_within(*line, 6.05e7, s_geod_min=-6.05e7)
            total = np.abs(found[2]) + np.abs(found[3])
            closest = int(np.argmin(total))
            assert abs(found[2][closest]) > 0.998 * half
            for copies in (1, 9):
                columns = np.repeat(np.array(line)[:, None], copies, axis=1)
                s_geod, s_rhumb = dromic.geodesic_rhumb_intersect(*columns)[2:]
                np.testing.assert_allclose(s_geod, found[2][closest], rtol=0.0, atol=1e-6)
                np.testing.assert_allclose(s_rhumb, found[3][closest], rtol=0.0, atol=1e-6)


def test_peer_review_regressions_polar_prolate_meridian() -> None:
    """Regressions for near-polar within/next, prolate calp2 clamp, and meridian polar optimum."""
    # A. Near-polar transversal crossing 572 m from South Pole with |s_r| ~= 39,451 km
    g_a = (-35.665062270584386, 52.347872310859486, 0.004217259558174646)
    r_a = (53.40881723135854, -82.65767663963135, 66.19797172870148)
    s_max_a = 35_499_451.96288874
    s_root_a = 33_953_850.377442

    for backend in _available_backends():
        with dromic.geodesic_backend(backend):  # type: ignore[arg-type]
            lats, _, sgs, _ = dromic.geodesic_rhumb_intersections_within(*g_a, *r_a, s_max_a)
            assert len(lats) == 15, f"{backend}: expected 15 hits, got {len(lats)}"
            assert float(np.min(np.abs(sgs - s_root_a))) < 1e-3
            nx = dromic.geodesic_rhumb_intersect_next_scalar(*g_a, *r_a, s_root_a - 1000.0)
            assert abs(nx[2] - s_root_a) < 1e-3
            _verify_line_hit(*g_a, *r_a, nx, label=f"{backend}_polar_next")

    # B. Prolate f = -0.01 tight spiral (previously raised ValueError in _lambda12_scalar)
    case_b = (
        32.763725333424304,
        171.7170663669334,
        80.32482137881789,
        12.946649231318844,
        -128.90821994727997,
        89.9999997812671,
    )
    hit_b = rgi.geodesic_rhumb_intersect_scalar(*case_b, a=6_378_137.0, f=-0.01)
    assert all(math.isfinite(v) for v in hit_b)
    ell_prolate = dromic.Ellipsoid(a=6_378_137.0, f=-0.01)
    pts_b = (33.99239335428936, -170.7637247846912, 33.99239335428937, -170.76372779792695)
    for backend in _available_backends():
        with dromic.geodesic_backend(backend):  # type: ignore[arg-type]
            az1, az2, dist = ell_prolate.geodesic_inverse(*pts_b)
            assert math.isfinite(az1) and math.isfinite(az2) and 0.2 < dist < 0.35
            b_az1, b_az2, b_dist = ell_prolate.geodesic_inverse(
                [pts_b[0], 0.0], [pts_b[1], 0.0], [pts_b[2], 1.0], [pts_b[3], 1.0]
            )
            assert np.all(np.isfinite(b_az1)) and np.all(np.isfinite(b_az2))
            assert 0.2 < float(b_dist[0]) < 0.35 and float(b_dist[1]) > 150_000.0
    if "pyproj" in _available_backends():
        # Deterministically simulate upstream PROJ x86_64 Lambda12 NaN on prolate f < 0
        class _NanProlateGeod:
            def inv(self, lo1: Any, la1: Any, lo2: Any, la2: Any, *_args: Any) -> Any:
                if np.ndim(lo1) == 0:
                    return float("nan"), float("nan"), float("nan")
                nan_arr = np.full(np.shape(lo1), np.nan, dtype=np.float64)
                return nan_arr, nan_arr.copy(), nan_arr.copy()

        ell_mock = dromic.Ellipsoid(a=6_378_137.0, f=-0.01)
        object.__setattr__(ell_mock, "_geod", _NanProlateGeod())
        with dromic.geodesic_backend("pyproj"):
            m_az1, m_az2, m_dist = ell_mock.geodesic_inverse(*pts_b)
            assert math.isfinite(m_az1) and math.isfinite(m_az2) and 0.2 < m_dist < 0.35
            mb_az1, mb_az2, mb_dist = ell_mock.geodesic_inverse(
                [pts_b[0], np.nan], [pts_b[1], 0.0], [pts_b[2], 1.0], [pts_b[3], 1.0]
            )
            assert math.isfinite(float(mb_az1[0])) and math.isfinite(float(mb_az2[0]))
            assert 0.2 < float(mb_dist[0]) < 0.35
            assert math.isnan(float(mb_dist[1]))

    # C. Exact meridian geodesic with global optimum 0.14 nm from the North Pole
    case_c = (
        42.723609748836736,
        30.501727827084977,
        180.0,
        4.476577518706449,
        -99.60575336190435,
        3.3325422232872484,
    )
    for backend in _available_backends():
        with dromic.geodesic_backend(backend):  # type: ignore[arg-type]
            hit_c = dromic.geodesic_rhumb_intersect_scalar(*case_c)
            assert hit_c[0] == 90.0
            j_c = abs(hit_c[2]) + abs(hit_c[3])
            assert abs(j_c - 14_793_015.235) < 1.0, f"{backend}: suboptimal J={j_c:.3f}"

    # E. Nearly parallel rhumb near South Pole (L2 branch condition R_bar >= 2*R_par*sin^2(azi_r))
    g_e = (22.990546722922463, -93.84801405014701, -179.99498091805947)
    r_e = (-87.90730283928447, 119.27354831217377, 89.78888754017025)
    s_lo_e, s_hi_e = 12_543_454.23619297, 12_547_458.610618474
    e_counts: dict[str, int] = {}
    for backend in _available_backends():
        with dromic.geodesic_backend(backend):  # type: ignore[arg-type]
            lats_e, _, sgs_e, _ = dromic.geodesic_rhumb_intersections_within(
                *g_e, *r_e, s_hi_e, s_geod_min=s_lo_e
            )
            e_counts[backend] = len(lats_e)
            assert len(lats_e) == 120, f"{backend}: expected 120 hits, got {len(lats_e)}"
            assert bool(np.all(np.diff(sgs_e) > 0.0))

    # F. Exact meridian geodesic whose `within` window passes both poles (chronological sub-arcs)
    g_f = (-59.369529358296646, -69.06224295315475, 0.0)
    r_f = (-36.17878676485874, 110.02768970425632, -93.71805629726383)
    s_max_f = 37_719_812.411021955
    for backend in _available_backends():
        with dromic.geodesic_backend(backend):  # type: ignore[arg-type]
            lats_f, _, sgs_f, _ = dromic.geodesic_rhumb_intersections_within(*g_f, *r_f, s_max_f)
            mid_band = [float(la) for la in lats_f if abs(float(la)) <= 80.0]
            assert len(mid_band) == 22, (
                f"{backend}: expected 22 hits in [-80,80], got {len(mid_band)}"
            )
            assert any(55.0 <= la <= 80.0 for la in mid_band), f"{backend}: missing 55N..80N hits"
            assert bool(np.all(np.diff(sgs_f) > 0.0))

    # G & H. Extreme near-parallel rhumb azimuths (-90 - 10^-x deg, x up to 13):
    # `next` must not skip crossings inside the start margin, and `within(..., max_hits=1)`
    # must anchor sheet stepping at sig(s_geod_min) for O(1) runtime.
    g_gh = (-19.124257622960087, 73.15560724012218, 29.860449191054556)
    r_gh = (25.882929273960553, -2.477167926174758)
    s_min_gh = 1_594_840.882976666
    expected_gh = [
        (9.0, 6.303000e-4),
        (10.0, 6.638281e-5),
        (10.5, 1.384621e-5),
        (11.0, 3.703637e-6),
        (11.75, 2.258457e-8),
        (12.5, 2.176967e-7),
        (13.0, 6.752089e-8),
    ]
    for backend in _available_backends():
        with dromic.geodesic_backend(backend):  # type: ignore[arg-type]
            for x_exp, ds_ref in expected_gh:
                azr_gh = -90.0 - 10.0 ** (-x_exp)
                nx = dromic.geodesic_rhumb_intersect_next_scalar(
                    *g_gh, *r_gh, azr_gh, s_geod_min=s_min_gh
                )
                assert abs((nx[2] - s_min_gh) - ds_ref) < 1e-6, (
                    f"{backend} x={x_exp}: next ds={nx[2] - s_min_gh:.3e}, ref={ds_ref:.3e}"
                )
                if x_exp <= 11.75:
                    _, _, sgs_w, _ = dromic.geodesic_rhumb_intersections_within(
                        *g_gh,
                        *r_gh,
                        azr_gh,
                        s_min_gh + 1e5,
                        s_geod_min=s_min_gh,
                        max_hits=1,
                    )
                    assert len(sgs_w) == 1
                    assert abs((float(sgs_w[0]) - s_min_gh) - ds_ref) < 1e-6, (
                        f"{backend} x={x_exp}: within ds={float(sgs_w[0]) - s_min_gh:.3e}"
                    )
