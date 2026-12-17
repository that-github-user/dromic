"""Throughput and latency benchmarks for dromic across N = 1 to 1e7 pairs.

Supports both:
- pytest-benchmark: `pytest benchmarks/bench_dromic.py --benchmark-only`
- Standalone table: `python benchmarks/bench_dromic.py`
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import platform
import time
from collections.abc import Callable
from typing import Any, TypeVar, cast

import numpy as np
import pyproj

from dromic import (
    FAI_SPHERE,
    GRS80,
    MARS,
    GeodesicLine,
    RhumbLine,
    RhumbPoint,
    RhumbPointTable,
    geodesic_azimuth,
    geodesic_cdist,
    geodesic_cross_track,
    geodesic_cross_track_scalar,
    geodesic_direct,
    geodesic_distance,
    geodesic_distance_scalar,
    geodesic_intermediate,
    geodesic_intersect,
    geodesic_inverse,
    geodesic_nearest_on_path,
    geodesic_path_length,
    geodesic_pdist,
    geodesic_polygon_area_perimeter,
    geodesic_segment_intersect,
    get_numba_parallel,
    rhumb_cross_track,
    rhumb_cross_track_scalar,
    rhumb_direct,
    rhumb_direct_scalar,
    rhumb_distance,
    rhumb_distance_scalar,
    rhumb_intermediate,
    rhumb_inverse,
    rhumb_inverse_scalar,
    rhumb_nearest_on_path,
    rhumb_path_length,
    rhumb_pdist,
    rhumb_polygon_area_perimeter,
    set_geodesic_backend,
    set_numba_parallel,
    set_rhumb_backend,
)

_pytest: Any = None
try:
    import pytest as _pytest_mod

    _pytest = _pytest_mod
except ImportError:
    pass

_F = TypeVar("_F", bound=Callable[..., Any])


def _parametrize(argnames: str, argvalues: list[int]) -> Callable[[_F], _F]:
    if _pytest is not None:
        return cast(Callable[[_F], _F], _pytest.mark.parametrize(argnames, argvalues))

    def _identity(fn: _F) -> _F:
        return fn

    return _identity


_SCALAR_INV_ARGS: tuple[float, float, float, float] = (36.85, -76.29, 50.11, -5.53)
_SCALAR_DIR_ARGS: tuple[float, float, float, float] = (36.85, -76.29, 62.5, 500_000.0)
_SCALAR_XTD_ARGS: tuple[float, float, float, float, float, float] = (
    36.85,
    -76.29,
    50.11,
    -5.53,
    45.20,
    -42.10,
)


def _make_dataset(
    n: int, seed: int = 20260406
) -> tuple[
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
]:
    rng = np.random.default_rng(seed)
    lat1 = rng.uniform(-75.0, 75.0, n)
    lon1 = rng.uniform(-180.0, 180.0, n)
    lat2 = rng.uniform(-75.0, 75.0, n)
    lon2 = rng.uniform(-180.0, 180.0, n)
    azi = rng.uniform(0.0, 360.0, n)
    s12 = rng.uniform(100.0, 1_500_000.0, n)
    return lat1, lon1, lat2, lon2, azi, s12


@_parametrize("n", [1, 1_000, 100_000, 10_000_000])
def test_bench_rhumb_inverse(benchmark: Any, n: int) -> None:
    if n == 1:
        benchmark(rhumb_inverse, *_SCALAR_INV_ARGS)
        return
    lat1, lon1, lat2, lon2, _, _ = _make_dataset(n)
    rounds = 3 if n >= 10_000_000 else 10
    benchmark.pedantic(rhumb_inverse, args=(lat1, lon1, lat2, lon2), rounds=rounds, warmup_rounds=1)


@_parametrize("n", [1, 1_000, 100_000, 10_000_000])
def test_bench_rhumb_direct(benchmark: Any, n: int) -> None:
    if n == 1:
        benchmark(rhumb_direct, *_SCALAR_DIR_ARGS)
        return
    lat1, lon1, _, _, azi, s12 = _make_dataset(n)
    rounds = 3 if n >= 10_000_000 else 10
    benchmark.pedantic(rhumb_direct, args=(lat1, lon1, azi, s12), rounds=rounds, warmup_rounds=1)


@_parametrize("n", [1, 1_000, 100_000, 10_000_000])
def test_bench_geodesic_inverse(benchmark: Any, n: int) -> None:
    if n == 1:
        benchmark(geodesic_inverse, *_SCALAR_INV_ARGS)
        return
    lat1, lon1, lat2, lon2, _, _ = _make_dataset(n)
    rounds = 3 if n >= 10_000_000 else 10
    benchmark.pedantic(
        geodesic_inverse, args=(lat1, lon1, lat2, lon2), rounds=rounds, warmup_rounds=1
    )


@_parametrize("n", [1, 1_000, 100_000, 10_000_000])
def test_bench_geodesic_direct(benchmark: Any, n: int) -> None:
    if n == 1:
        benchmark(geodesic_direct, *_SCALAR_DIR_ARGS)
        return
    lat1, lon1, _, _, azi, s12 = _make_dataset(n)
    rounds = 3 if n >= 10_000_000 else 10
    benchmark.pedantic(geodesic_direct, args=(lat1, lon1, azi, s12), rounds=rounds, warmup_rounds=1)


def _make_polygon(
    v: int,
) -> tuple[np.ndarray[Any, np.dtype[np.float64]], np.ndarray[Any, np.dtype[np.float64]]]:
    th = np.linspace(0.0, 2.0 * np.pi, v, endpoint=False)
    la = 25.0 + 18.0 * np.sin(th) + 2.0 * np.sin(17.0 * th)
    lo = 15.0 + 25.0 * np.cos(th) + 2.0 * np.cos(13.0 * th)
    return la, lo


@_parametrize("n", [1_000, 10_000, 100_000])
def test_bench_geodesic_polygon(benchmark: Any, n: int) -> None:
    la, lo = _make_polygon(n)
    benchmark.pedantic(geodesic_polygon_area_perimeter, args=(la, lo), rounds=7, warmup_rounds=1)


@_parametrize("n", [1_000, 10_000, 100_000])
def test_bench_rhumb_polygon(benchmark: Any, n: int) -> None:
    la, lo = _make_polygon(n)
    benchmark.pedantic(rhumb_polygon_area_perimeter, args=(la, lo), rounds=7, warmup_rounds=1)


@_parametrize("n", [7, 8, 1_000, 100_000])
def test_bench_strided_slices(benchmark: Any, n: int) -> None:
    rng = np.random.default_rng(20260407)
    pts1 = rng.uniform(-75.0, 75.0, (n, 2))
    pts2 = rng.uniform(-75.0, 75.0, (n, 2))
    benchmark.pedantic(
        geodesic_distance,
        args=(pts1[:, 0], pts1[:, 1], pts2[:, 0], pts2[:, 1]),
        rounds=7,
        warmup_rounds=1,
    )


@_parametrize("n", [100_000])
def test_bench_geodesic_line_batch(benchmark: Any, n: int) -> None:
    line = GeodesicLine(36.85, -76.29, 62.5)
    dists = np.linspace(0.0, 5_000_000.0, n)
    benchmark.pedantic(line.position, args=(dists,), rounds=7, warmup_rounds=1)


def _median_ns_per_pair(
    fn: Any,
    args: tuple[Any, ...],
    n: int,
    repeats: int,
    inner_iters: int = 1,
    kwargs: dict[str, Any] | None = None,
) -> float:
    kw = kwargs or {}
    # Warmup call (triggers caches / JIT if enabled)
    fn(*args, **kw)
    times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(inner_iters):
            fn(*args, **kw)
        t1 = time.perf_counter()
        times.append((t1 - t0) / inner_iters)
    med_s = float(np.median(times))
    return (med_s / n) * 1e9


def _haversine_numpy(
    lat1: np.ndarray[Any, np.dtype[np.float64]],
    lon1: np.ndarray[Any, np.dtype[np.float64]],
    lat2: np.ndarray[Any, np.dtype[np.float64]],
    lon2: np.ndarray[Any, np.dtype[np.float64]],
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Textbook vectorized spherical Haversine distance (m, R=6,371,008.8 m)."""
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(0.5 * dp) ** 2 + np.cos(p1) * np.cos(p2) * (np.sin(0.5 * dl) ** 2)
    return np.asarray(12_742_017.6 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))), dtype=np.float64)


def _run_routing_highlights(modes: tuple[str, ...], geod: pyproj.Geod) -> None:
    """Print compact single-calc, distance-only, and multi-threaded routing highlights."""
    has_numba = any(m.startswith("numba") for m in modes)
    has_rust = any(m.startswith("rust") for m in modes)
    p_norfolk = RhumbPoint(36.85, -76.29)
    p_lizard = RhumbPoint(50.11, -5.53)
    p_north = RhumbPoint(50.11, -76.29)
    rline = RhumbLine(*_SCALAR_DIR_ARGS[:3])
    gline = GeodesicLine(*_SCALAR_DIR_ARGS[:3])

    print("### Single-Calc & Stateful Routing Highlights (N = 1)")
    print("| Operation | Engine | Latency (ns) | Rate |")
    print("| :--- | :--- | ---: | ---: |")

    def _fmt_rate(ns: float) -> str:
        rate = 1e9 / ns
        if rate >= 1e6:
            return f"{rate / 1e6:.2f} M/s"
        return f"{rate / 1e3:.1f} k/s"

    set_rhumb_backend("numpy")
    set_geodesic_backend("pyproj")
    rng_xtd = np.random.default_rng(20260406)
    xtd_lat3 = rng_xtd.uniform(35.0, 52.0, 100)
    xtd_lon3 = rng_xtd.uniform(-75.0, -5.0, 100)
    scalar_rows: list[tuple[str, str, float]] = [
        (
            "rhumb_inverse_scalar",
            "dromic math (1T)",
            _median_ns_per_pair(rhumb_inverse_scalar, _SCALAR_INV_ARGS, 1, 7, 3_000),
        ),
        (
            "rhumb_direct_scalar",
            "dromic math (1T)",
            _median_ns_per_pair(rhumb_direct_scalar, _SCALAR_DIR_ARGS, 1, 7, 3_000),
        ),
        (
            "rhumb_distance_scalar",
            "dromic math (1T)",
            _median_ns_per_pair(rhumb_distance_scalar, _SCALAR_INV_ARGS, 1, 7, 3_000),
        ),
        (
            "RhumbLine.position_scalar",
            "dromic math (1T)",
            _median_ns_per_pair(rline.position_scalar, (500_000.0,), 1, 7, 3_000),
        ),
        (
            "RhumbPoint.distance_to (oblique)",
            "dromic math (1T)",
            _median_ns_per_pair(p_norfolk.distance_to, (p_lizard,), 1, 7, 3_000),
        ),
        (
            "RhumbPoint.distance_to (meridional)",
            "dromic math (1T)",
            _median_ns_per_pair(p_norfolk.distance_to, (p_north,), 1, 7, 3_000),
        ),
        (
            "geodesic_distance_scalar",
            "dromic geod (1T C)",
            _median_ns_per_pair(geodesic_distance_scalar, _SCALAR_INV_ARGS, 1, 7, 3_000),
        ),
        (
            "geodesic_cross_track_scalar",
            "dromic geod (1T C)",
            _median_ns_per_pair(geodesic_cross_track_scalar, _SCALAR_XTD_ARGS, 1, 7, 1_000),
        ),
        (
            "geodesic_cross_track (100 pts)",
            "dromic geod (1T C)",
            _median_ns_per_pair(
                geodesic_cross_track,
                (36.85, -76.29, 50.11, -5.53, xtd_lat3, xtd_lon3),
                1,
                7,
                50,
            ),
        ),
        (
            "GeodesicLine.sample_uniform (100 pts)",
            "dromic geod (1T C)",
            _median_ns_per_pair(gline.sample_uniform, (100, 10_000.0), 1, 7, 300),
        ),
        (
            "geodesic_intermediate (100 pts)",
            "dromic geod (1T C)",
            _median_ns_per_pair(
                geodesic_intermediate, _SCALAR_INV_ARGS, 1, 7, 300, {"n_points": 100}
            ),
        ),
        (
            "rhumb_intermediate (100 pts)",
            "dromic NumPy (1T)",
            _median_ns_per_pair(rhumb_intermediate, _SCALAR_INV_ARGS, 1, 7, 300, {"n_points": 100}),
        ),
        (
            "rhumb_cross_track_scalar",
            "dromic math+geod (1T)",
            _median_ns_per_pair(rhumb_cross_track_scalar, _SCALAR_XTD_ARGS, 1, 7, 300),
        ),
        (
            "geodesic_intersect",
            "dromic geod (1T C)",
            _median_ns_per_pair(
                geodesic_intersect, (36.85, -76.29, 60.0, 50.11, -5.53, 210.0), 1, 7, 500
            ),
        ),
        (
            "geodesic_segment_intersect",
            "dromic geod (1T C)",
            _median_ns_per_pair(
                geodesic_segment_intersect,
                (0.0, -10.0, 0.0, 10.0, -10.0, 0.0, 10.0, 0.0),
                1,
                7,
                500,
            ),
        ),
        (
            "GRS80.rhumb_distance_scalar",
            "dromic math (1T)",
            _median_ns_per_pair(GRS80.rhumb_distance_scalar, _SCALAR_INV_ARGS, 1, 7, 3_000),
        ),
        (
            "FAI_SPHERE.rhumb_inverse",
            "dromic sphere (1T)",
            _median_ns_per_pair(FAI_SPHERE.rhumb_inverse, _SCALAR_INV_ARGS, 1, 7, 3_000),
        ),
    ]

    if has_numba:
        import dromic.numba as dnb

        set_rhumb_backend("numba", parallel=False)
        scalar_rows.extend(
            [
                (
                    "rhumb_inverse_scalar",
                    "dromic numba (1T)",
                    _median_ns_per_pair(rhumb_inverse_scalar, _SCALAR_INV_ARGS, 1, 7, 10_000),
                ),
                (
                    "dromic.numba.rhumb_inverse_scalar",
                    "dromic.numba direct",
                    _median_ns_per_pair(dnb.rhumb_inverse_scalar, _SCALAR_INV_ARGS, 1, 7, 10_000),
                ),
                (
                    "rhumb_direct_scalar",
                    "dromic numba (1T)",
                    _median_ns_per_pair(rhumb_direct_scalar, _SCALAR_DIR_ARGS, 1, 7, 10_000),
                ),
                (
                    "rhumb_distance_scalar",
                    "dromic numba (1T)",
                    _median_ns_per_pair(rhumb_distance_scalar, _SCALAR_INV_ARGS, 1, 7, 10_000),
                ),
                (
                    "dromic.numba.rhumb_distance_scalar",
                    "dromic.numba direct",
                    _median_ns_per_pair(dnb.rhumb_distance_scalar, _SCALAR_INV_ARGS, 1, 7, 10_000),
                ),
                (
                    "GRS80.rhumb_distance_scalar",
                    "dromic numba (1T)",
                    _median_ns_per_pair(GRS80.rhumb_distance_scalar, _SCALAR_INV_ARGS, 1, 7, 8_000),
                ),
                (
                    "RhumbLine.position_scalar",
                    "dromic numba (1T)",
                    _median_ns_per_pair(rline.position_scalar, (500_000.0,), 1, 7, 10_000),
                ),
                (
                    "RhumbPoint.distance_to (oblique)",
                    "dromic numba (1T)",
                    _median_ns_per_pair(p_norfolk.distance_to, (p_lizard,), 1, 7, 10_000),
                ),
                (
                    "RhumbPoint.distance_to (meridional)",
                    "dromic numba (1T)",
                    _median_ns_per_pair(p_norfolk.distance_to, (p_north,), 1, 7, 10_000),
                ),
            ]
        )

    if has_rust:
        drust: Any = importlib.import_module("dromic.rust")
        set_rhumb_backend("rust", parallel=False)
        set_geodesic_backend("rust", parallel=False)
        scalar_rows.extend(
            [
                (
                    "rhumb_inverse_scalar",
                    "dromic rust (1T)",
                    _median_ns_per_pair(rhumb_inverse_scalar, _SCALAR_INV_ARGS, 1, 7, 10_000),
                ),
                (
                    "dromic.rust.rhumb_inverse_scalar",
                    "dromic.rust direct",
                    _median_ns_per_pair(drust.rhumb_inverse_scalar, _SCALAR_INV_ARGS, 1, 7, 10_000),
                ),
                (
                    "rhumb_direct_scalar",
                    "dromic rust (1T)",
                    _median_ns_per_pair(rhumb_direct_scalar, _SCALAR_DIR_ARGS, 1, 7, 10_000),
                ),
                (
                    "dromic.rust.rhumb_direct_scalar",
                    "dromic.rust direct",
                    _median_ns_per_pair(drust.rhumb_direct_scalar, _SCALAR_DIR_ARGS, 1, 7, 10_000),
                ),
                (
                    "rhumb_distance_scalar",
                    "dromic rust (1T)",
                    _median_ns_per_pair(rhumb_distance_scalar, _SCALAR_INV_ARGS, 1, 7, 10_000),
                ),
                (
                    "dromic.rust.rhumb_distance_scalar",
                    "dromic.rust direct",
                    _median_ns_per_pair(
                        drust.rhumb_distance_scalar, _SCALAR_INV_ARGS, 1, 7, 10_000
                    ),
                ),
                (
                    "geodesic_distance_scalar",
                    "dromic geod rust (1T)",
                    _median_ns_per_pair(geodesic_distance_scalar, _SCALAR_INV_ARGS, 1, 7, 5_000),
                ),
                (
                    "dromic.rust.geodesic_distance_scalar",
                    "dromic.rust direct",
                    _median_ns_per_pair(
                        drust.geodesic_distance_scalar, _SCALAR_INV_ARGS, 1, 7, 5_000
                    ),
                ),
                (
                    "dromic.rust.geodesic_inverse_scalar",
                    "dromic.rust direct",
                    _median_ns_per_pair(
                        drust.geodesic_inverse_scalar, _SCALAR_INV_ARGS, 1, 7, 5_000
                    ),
                ),
                (
                    "dromic.rust.geodesic_direct_scalar",
                    "dromic.rust direct",
                    _median_ns_per_pair(
                        drust.geodesic_direct_scalar, _SCALAR_DIR_ARGS, 1, 7, 5_000
                    ),
                ),
                (
                    "geodesic_cross_track_scalar",
                    "dromic geod rust (1T)",
                    _median_ns_per_pair(geodesic_cross_track_scalar, _SCALAR_XTD_ARGS, 1, 7, 2_000),
                ),
                (
                    "geodesic_cross_track (100 pts)",
                    "dromic geod rust (1T)",
                    _median_ns_per_pair(
                        geodesic_cross_track,
                        (36.85, -76.29, 50.11, -5.53, xtd_lat3, xtd_lon3),
                        1,
                        7,
                        200,
                    ),
                ),
                (
                    "GeodesicLine.sample_uniform (100 pts)",
                    "dromic geod rust (1T)",
                    _median_ns_per_pair(gline.sample_uniform, (100, 10_000.0), 1, 7, 1_000),
                ),
                (
                    "geodesic_intermediate (100 pts)",
                    "dromic geod rust (1T)",
                    _median_ns_per_pair(
                        geodesic_intermediate, _SCALAR_INV_ARGS, 1, 7, 1_000, {"n_points": 100}
                    ),
                ),
                (
                    "rhumb_cross_track_scalar",
                    "dromic rust (1T)",
                    _median_ns_per_pair(rhumb_cross_track_scalar, _SCALAR_XTD_ARGS, 1, 7, 2_000),
                ),
                (
                    "geodesic_intersect",
                    "dromic geod rust (1T)",
                    _median_ns_per_pair(
                        geodesic_intersect, (36.85, -76.29, 60.0, 50.11, -5.53, 210.0), 1, 7, 2_000
                    ),
                ),
                (
                    "geodesic_segment_intersect",
                    "dromic geod rust (1T)",
                    _median_ns_per_pair(
                        geodesic_segment_intersect,
                        (0.0, -10.0, 0.0, 10.0, -10.0, 0.0, 10.0, 0.0),
                        1,
                        7,
                        2_000,
                    ),
                ),
                (
                    "GRS80.rhumb_distance_scalar",
                    "dromic rust (1T)",
                    _median_ns_per_pair(GRS80.rhumb_distance_scalar, _SCALAR_INV_ARGS, 1, 7, 8_000),
                ),
                (
                    "FAI_SPHERE.rhumb_inverse",
                    "dromic rust (1T)",
                    _median_ns_per_pair(FAI_SPHERE.rhumb_inverse, _SCALAR_INV_ARGS, 1, 7, 8_000),
                ),
                (
                    "RhumbLine.position_scalar",
                    "dromic rust (1T)",
                    _median_ns_per_pair(rline.position_scalar, (500_000.0,), 1, 7, 10_000),
                ),
                (
                    "RhumbPoint.distance_to (oblique)",
                    "dromic rust (1T)",
                    _median_ns_per_pair(p_norfolk.distance_to, (p_lizard,), 1, 7, 10_000),
                ),
                (
                    "RhumbPoint.distance_to (meridional)",
                    "dromic rust (1T)",
                    _median_ns_per_pair(p_norfolk.distance_to, (p_north,), 1, 7, 10_000),
                ),
            ]
        )
        set_geodesic_backend("pyproj")

    for op, backend, ns in scalar_rows:
        print(f"| {op} | {backend} | {ns:10.1f} | {_fmt_rate(ns)} |")
    print()

    n_hi = 1_000_000
    lat1, lon1, lat2, lon2, azi, s12 = _make_dataset(n_hi)
    inv_args = (lat1, lon1, lat2, lon2)
    dir_args = (lat1, lon1, azi, s12)
    raw_inv = _median_ns_per_pair(geod.inv, (lon1, lat1, lon2, lat2, False, False, False), n_hi, 5)
    raw_dir = _median_ns_per_pair(geod.fwd, (lon1, lat1, azi, s12, False, False, False), n_hi, 5)

    g_inv_t8 = _median_ns_per_pair(geodesic_inverse, inv_args, n_hi, 5, kwargs={"threads": 8})
    g_dir_t8 = _median_ns_per_pair(geodesic_direct, dir_args, n_hi, 5, kwargs={"threads": 8})
    g_dist_1t = _median_ns_per_pair(geodesic_distance, inv_args, n_hi, 5)
    g_dist_t8 = _median_ns_per_pair(geodesic_distance, inv_args, n_hi, 5, kwargs={"threads": 8})

    print(f"### Distance-Only & Multi-Threaded Batch Highlights (N = {n_hi:,} pairs)")
    print("| Operation | Engine | ns/pair | Mpairs/s | Speedup vs Baseline pyproj C |")
    print("| :--- | :--- | ---: | ---: | ---: |")
    print(
        f"| geodesic_inverse(threads=8) | dromic geod (8T C) | {g_inv_t8:8.1f} "
        f"| {1e3 / g_inv_t8:7.2f} | {raw_inv / g_inv_t8:5.2f}x |"
    )
    print(
        f"| geodesic_direct(threads=8) | dromic geod (8T C) | {g_dir_t8:8.1f} "
        f"| {1e3 / g_dir_t8:7.2f} | {raw_dir / g_dir_t8:5.2f}x |"
    )
    print(
        f"| geodesic_distance | dromic geod (1T C) | {g_dist_1t:8.1f} | {1e3 / g_dist_1t:7.2f} "
        f"| {raw_inv / g_dist_1t:5.2f}x |"
    )
    print(
        f"| geodesic_distance(threads=8) | dromic geod (8T C) | {g_dist_t8:8.1f} "
        f"| {1e3 / g_dist_t8:7.2f} | {raw_inv / g_dist_t8:5.2f}x |"
    )

    if has_rust:
        for par_flag, g_disp in (
            (False, "dromic geod rust (1T)"),
            (True, "dromic geod rust (Rayon)"),
        ):
            set_geodesic_backend("rust", parallel=par_flag, parallel_threshold=512)
            gr_inv = _median_ns_per_pair(geodesic_inverse, inv_args, n_hi, 5)
            gr_dir = _median_ns_per_pair(geodesic_direct, dir_args, n_hi, 5)
            gr_dist = _median_ns_per_pair(geodesic_distance, inv_args, n_hi, 5)
            print(
                f"| geodesic_inverse | {g_disp:24s} | {gr_inv:8.1f} "
                f"| {1e3 / gr_inv:7.2f} | {raw_inv / gr_inv:5.2f}x |"
            )
            print(
                f"| geodesic_direct | {g_disp:24s} | {gr_dir:8.1f} "
                f"| {1e3 / gr_dir:7.2f} | {raw_dir / gr_dir:5.2f}x |"
            )
            print(
                f"| geodesic_distance | {g_disp:24s} | {gr_dist:8.1f} "
                f"| {1e3 / gr_dist:7.2f} | {raw_inv / gr_dist:5.2f}x |"
            )
        set_geodesic_backend("pyproj")

    for mode in modes:
        if mode == "numpy":
            set_rhumb_backend("numpy")
            disp = "dromic NumPy (1T)"
        elif mode == "numba-serial":
            set_rhumb_backend("numba", parallel=False)
            disp = "dromic numba (1T)"
        elif mode == "numba-parallel":
            set_rhumb_backend("numba", parallel=True, parallel_threshold=512)
            disp = "dromic numba (prange)"
        elif mode == "rust-serial":
            set_rhumb_backend("rust", parallel=False)
            disp = "dromic rust (1T)"
        elif mode == "rust-parallel":
            set_rhumb_backend("rust", parallel=True, parallel_threshold=512)
            disp = "dromic rust (Rayon)"
        else:
            continue
        r_dist = _median_ns_per_pair(rhumb_distance, inv_args, n_hi, 5)
        print(
            f"| rhumb_distance | {disp:21s} | {r_dist:8.1f} | {1e3 / r_dist:7.2f} "
            f"| {raw_inv / r_dist:5.2f}x |"
        )

    set_rhumb_backend("numpy")
    hav_ns = _median_ns_per_pair(_haversine_numpy, inv_args, n_hi, 5)
    r_inv_t8 = _median_ns_per_pair(rhumb_inverse, inv_args, n_hi, 5, kwargs={"threads": 8})
    r_dist_t8 = _median_ns_per_pair(rhumb_distance, inv_args, n_hi, 5, kwargs={"threads": 8})
    print(
        f"| Haversine (spherical approx.) | Baseline: NumPy (1T) | {hav_ns:8.1f} "
        f"| {1e3 / hav_ns:7.2f} | {raw_inv / hav_ns:5.2f}x |"
    )
    print(
        f"| rhumb_inverse(threads=8) | dromic NumPy (8T) | {r_inv_t8:8.1f} "
        f"| {1e3 / r_inv_t8:7.2f} | {raw_inv / r_inv_t8:5.2f}x |"
    )
    print(
        f"| rhumb_distance(threads=8) | dromic NumPy (8T) | {r_dist_t8:8.1f} "
        f"| {1e3 / r_dist_t8:7.2f} | {raw_inv / r_dist_t8:5.2f}x |"
    )
    print()

    # Pairwise, custom ellipsoid, geometry, polyline & spatial highlights
    rng_g = np.random.default_rng(20261208)
    m_pts = 1_000
    pts_m = np.column_stack(
        [rng_g.uniform(-75.0, 75.0, m_pts), rng_g.uniform(-180.0, 180.0, m_pts)]
    )
    pts_m2 = np.column_stack(
        [rng_g.uniform(-75.0, 75.0, m_pts), rng_g.uniform(-180.0, 180.0, m_pts)]
    )
    eff_cells = m_pts * m_pts
    n_edges = 200_000
    u_e = rng_g.integers(0, m_pts, n_edges)
    v_e = rng_g.integers(0, m_pts, n_edges)

    print(
        f"### Pairwise, Ellipsoid, Geometry & Spatial Highlights (M = {m_pts:,}, E = {n_edges:,})"
    )
    print("| Operation | Engine | ns/item or ms/call | Effective Rate |")
    print("| :--- | :--- | ---: | ---: |")
    g_pd_t8 = _median_ns_per_pair(
        geodesic_pdist, (pts_m,), eff_cells, 5, kwargs={"condensed": True, "threads": 8}
    )
    g_cd_t8 = _median_ns_per_pair(
        geodesic_cdist, (pts_m, pts_m2), eff_cells, 5, kwargs={"threads": 8}
    )
    print(
        f"| geodesic_pdist(condensed, 8T) | dromic geod (8T C) | {g_pd_t8:8.2f} ns/cell "
        f"| {1e3 / g_pd_t8:7.2f} M/s |"
    )
    print(
        f"| geodesic_cdist(1k x 1k, 8T) | dromic geod (8T C) | {g_cd_t8:8.2f} ns/cell "
        f"| {1e3 / g_cd_t8:7.2f} M/s |"
    )
    set_rhumb_backend("numpy")
    r_pd_np = _median_ns_per_pair(
        rhumb_pdist, (pts_m,), eff_cells, 5, kwargs={"condensed": True, "threads": 8}
    )
    print(
        f"| rhumb_pdist(condensed, 8T) | dromic NumPy (8T) | {r_pd_np:8.2f} ns/cell "
        f"| {1e3 / r_pd_np:7.2f} M/s |"
    )
    tbl_np = RhumbPointTable(pts_m[:, 0], pts_m[:, 1])
    t_ed_np = _median_ns_per_pair(
        tbl_np.distance_edges, (u_e, v_e), n_edges, 5, kwargs={"threads": 8}
    )
    print(
        f"| RhumbPointTable.distance_edges (8T) | dromic NumPy (8T) | {t_ed_np:8.2f} ns/edge "
        f"| {1e3 / t_ed_np:7.2f} M/s |"
    )
    mars_np8 = _median_ns_per_pair(MARS.rhumb_inverse, inv_args, n_hi, 3, kwargs={"threads": 8})
    sph_np8 = _median_ns_per_pair(
        FAI_SPHERE.rhumb_inverse, inv_args, n_hi, 3, kwargs={"threads": 8}
    )
    print(
        f"| MARS.rhumb_inverse (1M, 8T) | dromic NumPy (8T) | {mars_np8:8.2f} ns/pair "
        f"| {1e3 / mars_np8:7.2f} M/s |"
    )
    print(
        f"| FAI_SPHERE.rhumb_inverse (1M, 8T) | dromic sphere (8T) | {sph_np8:8.2f} ns/pair "
        f"| {1e3 / sph_np8:7.2f} M/s |"
    )

    n_geom = 10_000
    g_la1 = rng_g.uniform(-60.0, 60.0, n_geom)
    g_lo1 = rng_g.uniform(-170.0, 170.0, n_geom)
    g_az1 = rng_g.uniform(0.0, 360.0, n_geom)
    g_la2 = g_la1 + rng_g.uniform(-10.0, 10.0, n_geom)
    g_lo2 = g_lo1 + rng_g.uniform(-10.0, 10.0, n_geom)
    g_az2 = (g_az1 + rng_g.uniform(30.0, 150.0, n_geom)) % 360.0
    gi_batch_ns = _median_ns_per_pair(
        geodesic_intersect,
        (g_la1, g_lo1, g_az1, g_la2, g_lo2, g_az2),
        n_geom,
        3,
        kwargs={"threads": 8},
    )
    gs_la1 = rng_g.uniform(-50.0, 50.0, n_geom)
    gs_lo1 = rng_g.uniform(-160.0, 160.0, n_geom)
    gs_la2 = gs_la1 + rng_g.uniform(-5.0, 5.0, n_geom)
    gs_lo2 = gs_lo1 + rng_g.uniform(1.0, 6.0, n_geom)
    gs_la3 = gs_la1 + rng_g.uniform(1.0, 5.0, n_geom)
    gs_lo3 = gs_lo1 + rng_g.uniform(0.5, 4.0, n_geom)
    gs_la4 = gs_la1 - rng_g.uniform(1.0, 5.0, n_geom)
    gs_lo4 = gs_lo3 + rng_g.uniform(-1.0, 3.0, n_geom)
    gsi_batch_ns = _median_ns_per_pair(
        geodesic_segment_intersect,
        (gs_la1, gs_lo1, gs_la2, gs_lo2, gs_la3, gs_lo3, gs_la4, gs_lo4),
        n_geom,
        3,
        kwargs={"threads": 8},
    )
    gx_lat3 = rng_g.uniform(35.0, 52.0, n_geom)
    gx_lon3 = rng_g.uniform(-75.0, -5.0, n_geom)
    gx_batch_ns = _median_ns_per_pair(
        geodesic_cross_track,
        (36.85, -76.29, 50.11, -5.53, gx_lat3, gx_lon3),
        n_geom,
        3,
        kwargs={"threads": 8},
    )
    rx_batch_ns = _median_ns_per_pair(
        rhumb_cross_track,
        (36.85, -76.29, 50.11, -5.53, gx_lat3, gx_lon3),
        n_geom,
        3,
        kwargs={"threads": 8},
    )
    ang_poly = np.linspace(0.0, 2.0 * np.pi, 10_000, endpoint=False)
    pg_lats = 20.0 + 10.0 * np.sin(ang_poly)
    pg_lons = -40.0 + 15.0 * np.cos(ang_poly)
    pg_c_ms = _median_ns_per_pair(geodesic_polygon_area_perimeter, (pg_lats, pg_lons), 1, 5) / 1e6
    print(
        f"| geodesic_intersect (10k, 8T) | dromic geod (8T C) | {gi_batch_ns / 1e3:8.2f} us/pair "
        f"| {1e6 / gi_batch_ns:7.2f} k/s |"
    )
    print(
        f"| geodesic_segment_intersect (10k, 8T) | dromic geod (8T C) "
        f"| {gsi_batch_ns / 1e3:8.2f} us/pair | {1e6 / gsi_batch_ns:7.2f} k/s |"
    )
    print(
        f"| geodesic_cross_track (10k, 8T) | dromic geod (8T C) | {gx_batch_ns / 1e3:8.2f} us/pt   "
        f"| {1e6 / gx_batch_ns:7.2f} k/s |"
    )
    print(
        f"| rhumb_cross_track (10k, 8T) | dromic NumPy (8T) | {rx_batch_ns / 1e3:8.2f} us/pt   "
        f"| {1e6 / rx_batch_ns:7.2f} k/s |"
    )
    print(
        f"| geodesic_polygon_area (10k vtx) | dromic geod (1T C) | {pg_c_ms:8.3f} ms/call "
        f"| {10.0 / pg_c_ms:7.2f} Mvtx/s |"
    )

    t_poly = np.linspace(0.0, 1.0, 1_000)
    poly_la = 25.0 + 30.0 * t_poly + 2.0 * np.sin(20.0 * t_poly)
    poly_lo = -125.0 + 60.0 * t_poly + 2.0 * np.cos(15.0 * t_poly)
    q_la = rng_g.uniform(25.0, 55.0, 1_000)
    q_lo = rng_g.uniform(-125.0, -65.0, 1_000)
    gn_ms = (
        _median_ns_per_pair(geodesic_nearest_on_path, (poly_la, poly_lo, q_la, q_lo), 1, 3) / 1e6
    )
    rn_ms = _median_ns_per_pair(rhumb_nearest_on_path, (poly_la, poly_lo, q_la, q_lo), 1, 3) / 1e6
    print(
        f"| geodesic_nearest_on_path (M=1k, Q=1k) | dromic chord+geod | {gn_ms:8.2f} ms/batch "
        f"| {1e3 / gn_ms:7.1f} kq/s |"
    )
    print(
        f"| rhumb_nearest_on_path (M=1k, Q=1k) | dromic chord+rhumb | {rn_ms:8.2f} ms/batch "
        f"| {1e3 / rn_ms:7.1f} kq/s |"
    )

    if has_numba:
        set_rhumb_backend("numba", parallel=True, parallel_threshold=512)
        r_pd_nb = _median_ns_per_pair(
            rhumb_pdist, (pts_m,), eff_cells, 5, kwargs={"condensed": True}
        )
        print(
            f"| rhumb_pdist(condensed) | dromic numba (prange) | {r_pd_nb:8.2f} ns/cell "
            f"| {1e3 / r_pd_nb:7.2f} M/s |"
        )
        tbl_nb = RhumbPointTable(pts_m[:, 0], pts_m[:, 1])
        t_ed_nb = _median_ns_per_pair(tbl_nb.distance_edges, (u_e, v_e), n_edges, 5)
        print(
            f"| RhumbPointTable.distance_edges | dromic numba (prange) | {t_ed_nb:8.2f} ns/edge "
            f"| {1e3 / t_ed_nb:7.2f} M/s |"
        )
        mars_nbp = _median_ns_per_pair(MARS.rhumb_inverse, inv_args, n_hi, 5)
        sph_nbp = _median_ns_per_pair(FAI_SPHERE.rhumb_inverse, inv_args, n_hi, 5)
        print(
            f"| MARS.rhumb_inverse (1M) | dromic numba (prange) | {mars_nbp:8.2f} ns/pair "
            f"| {1e3 / mars_nbp:7.2f} M/s |"
        )
        print(
            f"| FAI_SPHERE.rhumb_inverse (1M) | dromic numba (prange) | {sph_nbp:8.2f} ns/pair "
            f"| {1e3 / sph_nbp:7.2f} M/s |"
        )
        tbl_sp = RhumbPointTable(lat1[:100_000], lon1[:100_000])
        tbl_sp.within_radius(40.0, -74.0, 100_000.0)
        wr_ms = _median_ns_per_pair(tbl_sp.within_radius, (40.0, -74.0, 100_000.0), 1, 7) / 1e6
        nk_ms = _median_ns_per_pair(tbl_sp.nearest_k, (40.0, -74.0, 16), 1, 7) / 1e6
        print(
            f"| Table(100k).within_radius(100km) | dromic numba (prange) | {wr_ms:8.3f} ms/query "
            f"| {1e3 / wr_ms:7.1f} q/s |"
        )
        print(
            f"| Table(100k).nearest_k(16) | dromic numba (prange) | {nk_ms:8.3f} ms/query "
            f"| {1e3 / nk_ms:7.1f} q/s |"
        )

    if has_rust:
        set_rhumb_backend("rust", parallel=True, parallel_threshold=512)
        set_geodesic_backend("rust", parallel=True, parallel_threshold=512)
        g_pd_rs = _median_ns_per_pair(
            geodesic_pdist, (pts_m,), eff_cells, 5, kwargs={"condensed": True}
        )
        g_cd_rs = _median_ns_per_pair(geodesic_cdist, (pts_m, pts_m2), eff_cells, 5)
        print(
            f"| geodesic_pdist(condensed) | dromic geod rust (Rayon) | {g_pd_rs:8.2f} ns/cell "
            f"| {1e3 / g_pd_rs:7.2f} M/s |"
        )
        print(
            f"| geodesic_cdist(1k x 1k) | dromic geod rust (Rayon) | {g_cd_rs:8.2f} ns/cell "
            f"| {1e3 / g_cd_rs:7.2f} M/s |"
        )
        r_pd_rs = _median_ns_per_pair(
            rhumb_pdist, (pts_m,), eff_cells, 5, kwargs={"condensed": True}
        )
        print(
            f"| rhumb_pdist(condensed) | dromic rust (Rayon) | {r_pd_rs:8.2f} ns/cell "
            f"| {1e3 / r_pd_rs:7.2f} M/s |"
        )
        tbl_rs = RhumbPointTable(pts_m[:, 0], pts_m[:, 1])
        t_ed_rs = _median_ns_per_pair(tbl_rs.distance_edges, (u_e, v_e), n_edges, 5)
        print(
            f"| RhumbPointTable.distance_edges | dromic rust (Rayon) | {t_ed_rs:8.2f} ns/edge "
            f"| {1e3 / t_ed_rs:7.2f} M/s |"
        )
        grs_rs = _median_ns_per_pair(GRS80.rhumb_inverse, inv_args, n_hi, 5)
        mars_rs = _median_ns_per_pair(MARS.rhumb_inverse, inv_args, n_hi, 5)
        sph_rs = _median_ns_per_pair(FAI_SPHERE.rhumb_inverse, inv_args, n_hi, 5)
        mars_g_rs = _median_ns_per_pair(MARS.geodesic_inverse, inv_args, n_hi, 5)
        sph_g_rs = _median_ns_per_pair(FAI_SPHERE.geodesic_inverse, inv_args, n_hi, 5)
        print(
            f"| GRS80.rhumb_inverse (1M) | dromic rust (Rayon) | {grs_rs:8.2f} ns/pair "
            f"| {1e3 / grs_rs:7.2f} M/s |"
        )
        print(
            f"| MARS.rhumb_inverse (1M) | dromic rust (Rayon) | {mars_rs:8.2f} ns/pair "
            f"| {1e3 / mars_rs:7.2f} M/s |"
        )
        print(
            f"| FAI_SPHERE.rhumb_inverse (1M) | dromic rust (Rayon) | {sph_rs:8.2f} ns/pair "
            f"| {1e3 / sph_rs:7.2f} M/s |"
        )
        print(
            f"| MARS.geodesic_inverse (1M) | dromic geod rust (Rayon) | {mars_g_rs:8.2f} ns/pair "
            f"| {1e3 / mars_g_rs:7.2f} M/s |"
        )
        print(
            f"| FAI_SPHERE.geodesic_inverse (1M) | dromic geod rust (Rayon) "
            f"| {sph_g_rs:8.2f} ns/pair | {1e3 / sph_g_rs:7.2f} M/s |"
        )
        gi_rs_ns = _median_ns_per_pair(
            geodesic_intersect, (g_la1, g_lo1, g_az1, g_la2, g_lo2, g_az2), n_geom, 5
        )
        gsi_rs_ns = _median_ns_per_pair(
            geodesic_segment_intersect,
            (gs_la1, gs_lo1, gs_la2, gs_lo2, gs_la3, gs_lo3, gs_la4, gs_lo4),
            n_geom,
            5,
        )
        gx_rs_ns = _median_ns_per_pair(
            geodesic_cross_track, (36.85, -76.29, 50.11, -5.53, gx_lat3, gx_lon3), n_geom, 5
        )
        rx_rs_ns = _median_ns_per_pair(
            rhumb_cross_track, (36.85, -76.29, 50.11, -5.53, gx_lat3, gx_lon3), n_geom, 5
        )
        pg_rs_ms = (
            _median_ns_per_pair(geodesic_polygon_area_perimeter, (pg_lats, pg_lons), 1, 7) / 1e6
        )
        print(
            "| geodesic_intersect (10k) | dromic geod rust (Rayon) "
            f"| {gi_rs_ns / 1e3:8.2f} us/pair | {1e6 / gi_rs_ns:7.2f} k/s |"
        )
        print(
            f"| geodesic_segment_intersect (10k) | dromic geod rust (Rayon) "
            f"| {gsi_rs_ns / 1e3:8.2f} us/pair | {1e6 / gsi_rs_ns:7.2f} k/s |"
        )
        print(
            f"| geodesic_cross_track (10k) | dromic geod rust (Rayon) "
            f"| {gx_rs_ns / 1e3:8.2f} us/pt   | {1e6 / gx_rs_ns:7.2f} k/s |"
        )
        print(
            f"| rhumb_cross_track (10k) | dromic rust (Rayon) | {rx_rs_ns / 1e3:8.2f} us/pt   "
            f"| {1e6 / rx_rs_ns:7.2f} k/s |"
        )
        print(
            f"| geodesic_polygon_area (10k vtx) | dromic geod rust (1T) | {pg_rs_ms:8.3f} ms/call "
            f"| {10.0 / pg_rs_ms:7.2f} Mvtx/s |"
        )
        tbl_sp_rs = RhumbPointTable(lat1[:100_000], lon1[:100_000])
        tbl_sp_rs.within_radius(40.0, -74.0, 100_000.0)
        wr_rs_ms = (
            _median_ns_per_pair(tbl_sp_rs.within_radius, (40.0, -74.0, 100_000.0), 1, 7) / 1e6
        )
        nk_rs_ms = _median_ns_per_pair(tbl_sp_rs.nearest_k, (40.0, -74.0, 16), 1, 7) / 1e6
        wr_g_rs_ms = (
            _median_ns_per_pair(
                tbl_sp_rs.within_radius,
                (40.0, -74.0, 100_000.0),
                1,
                7,
                kwargs={"metric": "geodesic"},
            )
            / 1e6
        )
        nk_g_rs_ms = (
            _median_ns_per_pair(
                tbl_sp_rs.nearest_k, (40.0, -74.0, 16), 1, 7, kwargs={"metric": "geodesic"}
            )
            / 1e6
        )
        print(
            f"| Table(100k).within_radius(100km) | dromic rust (Rayon) | {wr_rs_ms:8.3f} ms/query "
            f"| {1e3 / wr_rs_ms:7.1f} q/s |"
        )
        print(
            f"| Table(100k).nearest_k(16) | dromic rust (Rayon) | {nk_rs_ms:8.3f} ms/query "
            f"| {1e3 / nk_rs_ms:7.1f} q/s |"
        )
        print(
            f"| Table(100k).within_radius(geod) | dromic geod rust (Rayon) "
            f"| {wr_g_rs_ms:8.3f} ms/query | {1e3 / wr_g_rs_ms:7.1f} q/s |"
        )
        print(
            f"| Table(100k).nearest_k(16, geod) | dromic geod rust (Rayon) "
            f"| {nk_g_rs_ms:8.3f} ms/query | {1e3 / nk_g_rs_ms:7.1f} q/s |"
        )
        gn_rs_ms = (
            _median_ns_per_pair(geodesic_nearest_on_path, (poly_la, poly_lo, q_la, q_lo), 1, 5)
            / 1e6
        )
        rn_rs_ms = (
            _median_ns_per_pair(rhumb_nearest_on_path, (poly_la, poly_lo, q_la, q_lo), 1, 5) / 1e6
        )
        print(
            "| geodesic_nearest_on_path (M=1k, Q=1k) | dromic geod rust (Rayon) "
            f"| {gn_rs_ms:8.2f} ms/batch | {1e3 / gn_rs_ms:7.1f} kq/s |"
        )
        print(
            "| rhumb_nearest_on_path (M=1k, Q=1k) | dromic rust (Rayon) "
            f"| {rn_rs_ms:8.2f} ms/batch | {1e3 / rn_rs_ms:7.1f} kq/s |"
        )
        set_geodesic_backend("pyproj")
    print()


def run_cli_report(
    modes: tuple[str, ...] = ("numpy",),
) -> None:
    """Run standalone N = 1 / 1e3 / 1e5 / 1e7 benchmark report and print Markdown tables."""
    geod = pyproj.Geod(ellps="WGS84")
    print(
        f"Architecture: {platform.machine()} | OS: {platform.system()} {platform.release()} "
        f"| CPUs: {os.cpu_count()}"
    )
    rust_info = ""
    if any(m.startswith("rust") for m in modes):
        drust_mod: Any = importlib.import_module("dromic.rust")
        dromic_rs_mod: Any = importlib.import_module("dromic_rs")
        rs_ver = getattr(dromic_rs_mod, "__version__", "unknown")
        rust_info = f" | dromic-rs: {rs_ver} ({drust_mod.cpu_isa()})"
    print(
        f"Python: {platform.python_version()} | NumPy: {np.__version__} "
        f"| pyproj: {pyproj.__version__}{rust_info}\n"
    )

    orig_par, orig_thr = get_numba_parallel()
    schedule = [
        (1, 7, 3_000),
        (10, 9, 1_000),
        (100, 9, 500),
        (1_000, 15, 10),
        (10_000, 9, 1),
        (100_000, 7, 1),
        (10_000_000, 3, 1),
    ]
    try:
        for n, repeats, inner_iters in schedule:
            if n == 1:
                inv_args: tuple[Any, ...] = _SCALAR_INV_ARGS
                dir_args: tuple[Any, ...] = _SCALAR_DIR_ARGS
                raw_inv_args: tuple[Any, ...] = (
                    _SCALAR_INV_ARGS[1],
                    _SCALAR_INV_ARGS[0],
                    _SCALAR_INV_ARGS[3],
                    _SCALAR_INV_ARGS[2],
                    False,
                    False,
                    False,
                )
                raw_dir_args: tuple[Any, ...] = (
                    _SCALAR_DIR_ARGS[1],
                    _SCALAR_DIR_ARGS[0],
                    _SCALAR_DIR_ARGS[2],
                    _SCALAR_DIR_ARGS[3],
                    False,
                    False,
                    False,
                )
            else:
                lat1, lon1, lat2, lon2, azi, s12 = _make_dataset(n)
                inv_args = (lat1, lon1, lat2, lon2)
                dir_args = (lat1, lon1, azi, s12)
                raw_inv_args = (lon1, lat1, lon2, lat2, False, False, False)
                raw_dir_args = (lon1, lat1, azi, s12, False, False, False)

            set_geodesic_backend("pyproj")
            raw_g_inv = _median_ns_per_pair(geod.inv, raw_inv_args, n, repeats, inner_iters)
            raw_g_dir = _median_ns_per_pair(geod.fwd, raw_dir_args, n, repeats, inner_iters)
            d_g_inv = _median_ns_per_pair(geodesic_inverse, inv_args, n, repeats, inner_iters)
            d_g_dir = _median_ns_per_pair(geodesic_direct, dir_args, n, repeats, inner_iters)

            label = "N = 1 (scalar float)" if n == 1 else f"N = {n:,} pairs"
            print(f"### {label}")
            print("| Operation | Engine | ns/pair | Mpairs/s | Speedup vs Baseline pyproj C |")
            print("| :--- | :--- | ---: | ---: | ---: |")
            print(
                f"| pyproj.Geod.inv | Baseline: pyproj C (1T) | {raw_g_inv:8.1f} "
                f"| {1e3 / raw_g_inv:7.2f} | 1.00x |"
            )
            print(
                f"| geodesic_inverse | dromic geod (1T C) | {d_g_inv:8.1f} | {1e3 / d_g_inv:7.2f} "
                f"| {raw_g_inv / d_g_inv:5.2f}x |"
            )
            print(
                f"| pyproj.Geod.fwd | Baseline: pyproj C (1T) | {raw_g_dir:8.1f} "
                f"| {1e3 / raw_g_dir:7.2f} | 1.00x |"
            )
            print(
                f"| geodesic_direct | dromic geod (1T C) | {d_g_dir:8.1f} | {1e3 / d_g_dir:7.2f} "
                f"| {raw_g_dir / d_g_dir:5.2f}x |"
            )

            for mode in modes:
                if mode == "rust-serial":
                    set_geodesic_backend("rust", parallel=False)
                    g_disp = "dromic geod rust (1T)"
                elif mode == "rust-parallel":
                    set_geodesic_backend("rust", parallel=True, parallel_threshold=512)
                    g_disp = "dromic geod rust (Rayon)"
                else:
                    continue
                rg_inv = _median_ns_per_pair(geodesic_inverse, inv_args, n, repeats, inner_iters)
                rg_dir = _median_ns_per_pair(geodesic_direct, dir_args, n, repeats, inner_iters)
                print(
                    f"| geodesic_inverse | {g_disp:24s} | {rg_inv:8.1f} | {1e3 / rg_inv:7.2f} "
                    f"| {raw_g_inv / rg_inv:5.2f}x |"
                )
                print(
                    f"| geodesic_direct | {g_disp:24s} | {rg_dir:8.1f} | {1e3 / rg_dir:7.2f} "
                    f"| {raw_g_dir / rg_dir:5.2f}x |"
                )
            set_geodesic_backend("pyproj")

            for mode in modes:
                if mode == "numpy":
                    set_rhumb_backend("numpy")
                    disp = "dromic NumPy (1T)"
                elif mode == "numba-serial":
                    set_rhumb_backend("numba", parallel=False)
                    disp = "dromic numba (1T)"
                elif mode == "numba-parallel":
                    set_rhumb_backend("numba", parallel=True, parallel_threshold=512)
                    disp = "dromic numba (prange)"
                elif mode == "rust-serial":
                    set_rhumb_backend("rust", parallel=False)
                    disp = "dromic rust (1T)"
                elif mode == "rust-parallel":
                    set_rhumb_backend("rust", parallel=True, parallel_threshold=512)
                    disp = "dromic rust (Rayon)"
                else:
                    raise ValueError(f"Unknown benchmark mode: {mode!r}")

                r_inv = _median_ns_per_pair(rhumb_inverse, inv_args, n, repeats, inner_iters)
                r_dir = _median_ns_per_pair(rhumb_direct, dir_args, n, repeats, inner_iters)
                print(
                    f"| rhumb_inverse | {disp:21s} | {r_inv:8.1f} | {1e3 / r_inv:7.2f} "
                    f"| {raw_g_inv / r_inv:5.2f}x |"
                )
                print(
                    f"| rhumb_direct | {disp:21s} | {r_dir:8.1f} | {1e3 / r_dir:7.2f} "
                    f"| {raw_g_dir / r_dir:5.2f}x |"
                )
            print()

        _run_routing_highlights(modes, geod)
    finally:
        set_numba_parallel(orig_par, threshold=orig_thr)
        set_rhumb_backend("numpy")
        set_geodesic_backend("pyproj")


def _median_ms(fn: Any, args: tuple[Any, ...], repeats: int = 7, inner_iters: int = 1) -> float:
    """Return median total latency in milliseconds per call."""
    fn(*args)
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        for _ in range(inner_iters):
            fn(*args)
        samples.append((time.perf_counter_ns() - t0) / (inner_iters * 1e6))
    samples.sort()
    return samples[len(samples) // 2]


def run_bundle4_report(modes: tuple[str, ...], *, quick: bool = False) -> None:
    """Run v0.9.0 Bundle 4 diagnostic benchmarks: polygons, lines, N=7 tail, Rayon sweep,
    strided (N, 2) slices, 2-D broadcasting / matrices, and custom-ellipsoid intersections."""
    has_rust = any(m.startswith("rust") for m in modes)
    reps = 3 if quick else 7

    print("## Bundle 4 Benchmarks (v0.9.0)")
    print(
        f"Architecture: {platform.machine()} | OS: {platform.system()} {platform.release()} "
        f"| CPUs: {os.cpu_count()} | Python: {platform.python_version()} "
        f"| NumPy: {np.__version__}\n"
    )

    try:
        # 1. Polygons vs path_length
        print("### 1. Polygons (`*_polygon_area_perimeter` vs `*_path_length`)")
        print(
            "| Vertices | Engine | geod_poly (ms) | geod_path (ms) | Ratio "
            "| rhumb_poly (ms) | rhumb_path (ms) | Ratio |"
        )
        print("| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        poly_sizes = (1_000, 10_000) if quick else (1_000, 10_000, 100_000)
        for v in poly_sizes:
            la, lo = _make_polygon(v)
            inner = 5 if v == 1_000 else 1
            if has_rust:
                for par, label in ((False, "rust 1T"), (True, "rust Rayon")):
                    set_geodesic_backend("rust", parallel=par)
                    set_rhumb_backend("rust", parallel=par)
                    gp = _median_ms(geodesic_polygon_area_perimeter, (la, lo), reps, inner)
                    gl = _median_ms(geodesic_path_length, (la, lo), reps, inner)
                    rp = _median_ms(rhumb_polygon_area_perimeter, (la, lo), reps, inner)
                    rl = _median_ms(rhumb_path_length, (la, lo), reps, inner)
                    print(
                        f"| {v:,} | {label} | {gp:8.3f} | {gl:8.3f} | {gp / gl:5.2f}x "
                        f"| {rp:8.3f} | {rl:8.3f} | {rp / rl:5.2f}x |"
                    )
            set_rhumb_backend("numpy")
            rp_np = _median_ms(rhumb_polygon_area_perimeter, (la, lo), reps, 1)
            rl_np = _median_ms(rhumb_path_length, (la, lo), reps, 1)
            print(
                f"| {v:,} | numpy 1T | — | — | — | {rp_np:8.3f} | {rl_np:8.3f} "
                f"| {rp_np / rl_np:5.2f}x |"
            )
        print()

        # 2. Lines & intermediate sampling
        n_line = 10_000 if quick else 100_000
        dists = np.linspace(0.0, 5_000_000.0, n_line)
        print(f"### 2. Lines & Intermediate Sampling (N = {n_line:,})")
        print("| Operation | Engine | ms | ns/pt |")
        print("| :--- | :--- | ---: | ---: |")
        if has_rust:
            for par, label in ((False, "rust 1T"), (True, "rust Rayon")):
                set_geodesic_backend("rust", parallel=par)
                set_rhumb_backend("rust", parallel=par)
                gline = GeodesicLine(36.85, -76.29, 62.5)
                rline = RhumbLine(36.85, -76.29, 62.5)
                t_gl = _median_ms(gline.position, (dists,), reps)
                t_gi = _median_ms(
                    lambda: geodesic_intermediate(36.85, -76.29, 50.11, -5.53, n_points=n_line),
                    (),
                    reps,
                )
                t_rl = _median_ms(rline.position, (dists,), reps)
                t_ri = _median_ms(
                    lambda: rhumb_intermediate(36.85, -76.29, 50.11, -5.53, n_points=n_line),
                    (),
                    reps,
                )
                print(
                    f"| GeodesicLine.position | {label} | {t_gl:8.3f} "
                    f"| {t_gl * 1e6 / n_line:7.2f} |"
                )
                print(
                    f"| geodesic_intermediate | {label} | {t_gi:8.3f} "
                    f"| {t_gi * 1e6 / n_line:7.2f} |"
                )
                print(
                    f"| RhumbLine.position | {label} | {t_rl:8.3f} | {t_rl * 1e6 / n_line:7.2f} |"
                )
                print(
                    f"| rhumb_intermediate | {label} | {t_ri:8.3f} | {t_ri * 1e6 / n_line:7.2f} |"
                )
        print()

        # 3. Small-N SIMD tail cliff (N = 1..16, esp. N=7 vs N=8)
        if has_rust:
            set_geodesic_backend("rust", parallel=False)
            set_rhumb_backend("rust", parallel=False)
            print("### 3. SIMD Tail Check (N = 1..16, Rust 1T)")
            print("| N | rhumb_inverse (ns/call) | geodesic_inverse (ns/call) |")
            print("| ---: | ---: | ---: |")
            for n_t in (1, 2, 4, 7, 8, 9, 16):
                la1, lo1, la2, lo2, _, _ = _make_dataset(n_t)
                r_ns = _median_ns_per_pair(rhumb_inverse, (la1, lo1, la2, lo2), 1, reps, 200)
                g_ns = _median_ns_per_pair(geodesic_inverse, (la1, lo1, la2, lo2), 1, reps, 200)
                print(f"| {n_t} | {r_ns:8.1f} | {g_ns:8.1f} |")
            print()

            # 4. Rayon threshold sweep (N = 256..8192)
            print("### 4. Rayon Threshold Sweep (N = 256..8192)")
            print(
                "| N | rhumb_dist 1T (us) | rhumb_dist MT (us) | geod_dist 1T (us) "
                "| geod_dist MT (us) | geod_dir 1T (us) | geod_dir MT (us) |"
            )
            print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for n_sw in (256, 512, 1024, 2048, 4096, 8192):
                la1, lo1, la2, lo2, azi, s12 = _make_dataset(n_sw)
                it = 10 if n_sw <= 1024 else 3
                set_rhumb_backend("rust", parallel=False)
                set_geodesic_backend("rust", parallel=False)
                rd1 = _median_ms(rhumb_distance, (la1, lo1, la2, lo2), reps, it) * 1e3
                gd1 = _median_ms(geodesic_distance, (la1, lo1, la2, lo2), reps, it) * 1e3
                gf1 = _median_ms(geodesic_direct, (la1, lo1, azi, s12), reps, it) * 1e3
                set_rhumb_backend("rust", parallel=True)
                set_geodesic_backend("rust", parallel=True)
                rdm = _median_ms(rhumb_distance, (la1, lo1, la2, lo2), reps, it) * 1e3
                gdm = _median_ms(geodesic_distance, (la1, lo1, la2, lo2), reps, it) * 1e3
                gfm = _median_ms(geodesic_direct, (la1, lo1, azi, s12), reps, it) * 1e3
                print(
                    f"| {n_sw} | {rd1:8.1f} | {rdm:8.1f} | {gd1:8.1f} | {gdm:8.1f} "
                    f"| {gf1:8.1f} | {gfm:8.1f} |"
                )
            print()

        # 5. Strided (N, 2) slices vs contiguous
        n_str = 20_000 if quick else 100_000
        rng = np.random.default_rng(20260408)
        pts1 = rng.uniform(-75.0, 75.0, (n_str, 2))
        pts2 = rng.uniform(-75.0, 75.0, (n_str, 2))
        c_la1 = np.ascontiguousarray(pts1[:, 0])
        c_lo1 = np.ascontiguousarray(pts1[:, 1])
        c_la2 = np.ascontiguousarray(pts2[:, 0])
        c_lo2 = np.ascontiguousarray(pts2[:, 1])
        print(f"### 5. Strided `(N, 2)` Slices vs Contiguous (N = {n_str:,})")
        print(
            "| Engine | rhumb_dist contig (ms) | rhumb_dist strided (ms) | Ratio "
            "| geod_dist contig (ms) | geod_dist strided (ms) | Ratio |"
        )
        print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        if has_rust:
            for par, label in ((False, "rust 1T"), (True, "rust Rayon")):
                set_rhumb_backend("rust", parallel=par)
                set_geodesic_backend("rust", parallel=par)
                rc = _median_ms(rhumb_distance, (c_la1, c_lo1, c_la2, c_lo2), reps)
                rs = _median_ms(
                    rhumb_distance, (pts1[:, 0], pts1[:, 1], pts2[:, 0], pts2[:, 1]), reps
                )
                gc = _median_ms(geodesic_distance, (c_la1, c_lo1, c_la2, c_lo2), reps)
                gs = _median_ms(
                    geodesic_distance, (pts1[:, 0], pts1[:, 1], pts2[:, 0], pts2[:, 1]), reps
                )
                print(
                    f"| {label} | {rc:8.3f} | {rs:8.3f} | {rs / rc:5.2f}x "
                    f"| {gc:8.3f} | {gs:8.3f} | {gs / gc:5.2f}x |"
                )
        print()

        # 6. 2-D (M,1)x(1,K) broadcasting & cdist/pdist
        m_dim = 128 if quick else 316
        k_dim = m_dim
        p_dim = 180 if quick else 448
        la_m = rng.uniform(-75.0, 75.0, m_dim)
        lo_m = rng.uniform(-180.0, 180.0, m_dim)
        la_k = rng.uniform(-75.0, 75.0, k_dim)
        lo_k = rng.uniform(-180.0, 180.0, k_dim)
        pts_m = np.column_stack([la_m, lo_m])
        pts_k = np.column_stack([la_k, lo_k])
        fla1, flo1, fla2, flo2, _, _ = _make_dataset(m_dim * k_dim)
        pts_p = np.column_stack(
            [rng.uniform(-75.0, 75.0, p_dim), rng.uniform(-180.0, 180.0, p_dim)]
        )
        print(f"### 6. 2-D `({m_dim},1)x(1,{k_dim})` Broadcasting & Matrices (`pdist` M = {p_dim})")
        print(
            "| Engine | dist 1D (ms) | dist 2D (ms) | inv 1D (ms) | inv 2D (ms) | azi 2D (ms) "
            "| cdist (ms) | geod_pdist sq/cond (ms) | rhumb_pdist sq/cond (ms) |"
        )
        print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        if has_rust:
            for par, label in ((False, "rust 1T"), (True, "rust Rayon")):
                set_geodesic_backend("rust", parallel=par)
                set_rhumb_backend("rust", parallel=par)
                d1 = _median_ms(geodesic_distance, (fla1, flo1, fla2, flo2), reps)
                d2 = _median_ms(
                    geodesic_distance,
                    (la_m[:, None], lo_m[:, None], la_k[None, :], lo_k[None, :]),
                    reps,
                )
                i1 = _median_ms(geodesic_inverse, (fla1, flo1, fla2, flo2), reps)
                i2 = _median_ms(
                    geodesic_inverse,
                    (la_m[:, None], lo_m[:, None], la_k[None, :], lo_k[None, :]),
                    reps,
                )
                a2 = _median_ms(
                    geodesic_azimuth,
                    (la_m[:, None], lo_m[:, None], la_k[None, :], lo_k[None, :]),
                    reps,
                )
                cd = _median_ms(geodesic_cdist, (pts_m, pts_k), reps)
                ps = _median_ms(lambda: geodesic_pdist(pts_p, condensed=False), (), reps)
                pc = _median_ms(lambda: geodesic_pdist(pts_p, condensed=True), (), reps)
                rps = _median_ms(lambda: rhumb_pdist(pts_p, condensed=False), (), reps)
                rpc = _median_ms(lambda: rhumb_pdist(pts_p, condensed=True), (), reps)
                print(
                    f"| {label} | {d1:7.3f} | {d2:7.3f} | {i1:7.3f} | {i2:7.3f} | {a2:7.3f} "
                    f"| {cd:7.3f} | {ps:6.3f} / {pc:6.3f} | {rps:6.3f} / {rpc:6.3f} |"
                )
        print()

        # 7. Custom-ellipsoid intersections
        n_int = 1_000 if quick else 10_000
        la1, lo1, la2, lo2, az1, _ = _make_dataset(n_int)
        az2 = rng.uniform(0.0, 360.0, n_int)
        print(f"### 7. Custom-Ellipsoid Intersections (N = {n_int:,})")
        print("| Operation | Engine | ms | ns/pair |")
        print("| :--- | :--- | ---: | ---: |")
        if has_rust:
            set_geodesic_backend("rust", parallel=True)
            set_rhumb_backend("rust", parallel=True)
            for ell_name, ell_obj in (("MARS", MARS), ("GRS80", GRS80)):
                if hasattr(ell_obj, "geodesic_rhumb_intersect"):
                    t_gr = _median_ms(
                        ell_obj.geodesic_rhumb_intersect, (la1, lo1, az1, la2, lo2, az2), reps
                    )
                    print(
                        f"| {ell_name}.geodesic_rhumb_intersect | rust Rayon | {t_gr:8.3f} "
                        f"| {t_gr * 1e6 / n_int:8.1f} |"
                    )
                if hasattr(ell_obj, "rhumb_intersect"):
                    t_rr = _median_ms(ell_obj.rhumb_intersect, (la1, lo1, az1, la2, lo2, az2), reps)
                    print(
                        f"| {ell_name}.rhumb_intersect | rust Rayon | {t_rr:8.3f} "
                        f"| {t_rr * 1e6 / n_int:8.1f} |"
                    )
        print()
    finally:
        set_rhumb_backend("numpy")
        set_geodesic_backend("pyproj")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="dromic benchmark suite")
    parser.add_argument(
        "--bundle4",
        action="store_true",
        help=(
            "Run v0.9.0 Bundle 4 diagnostic benchmarks "
            "(polygons, lines, tail, Rayon sweep, strided, 2-D, intersections)"
        ),
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use smaller sizes/repeats with --bundle4 for fast smoke checks",
    )
    cli_args = parser.parse_args()

    active_modes: list[str] = ["numpy"]
    if importlib.util.find_spec("numba") is not None:
        active_modes.extend(["numba-serial", "numba-parallel"])
    if importlib.util.find_spec("dromic_rs") is not None:
        active_modes.extend(["rust-serial", "rust-parallel"])
    if cli_args.bundle4:
        run_bundle4_report(modes=tuple(active_modes), quick=cli_args.quick)
    else:
        run_cli_report(modes=tuple(active_modes))
