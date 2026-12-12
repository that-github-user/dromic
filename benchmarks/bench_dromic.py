"""Throughput and latency benchmarks for dromic across N = 1, 1e3, 1e5, and 1e7 pairs.

Supports both:
- pytest-benchmark: `pytest benchmarks/bench_dromic.py --benchmark-only`
- Standalone table: `python benchmarks/bench_dromic.py`
"""

from __future__ import annotations

import os
import platform
import time
from collections.abc import Callable
from typing import Any, TypeVar, cast

import numpy as np
import pyproj

from dromic import (
    FAI_SPHERE,
    GeodesicLine,
    RhumbLine,
    RhumbPoint,
    RhumbPointTable,
    geodesic_cross_track,
    geodesic_cross_track_scalar,
    geodesic_direct,
    geodesic_distance,
    geodesic_distance_scalar,
    geodesic_intermediate,
    geodesic_intersect,
    geodesic_inverse,
    geodesic_pdist,
    get_numba_parallel,
    rhumb_cross_track_scalar,
    rhumb_direct,
    rhumb_direct_scalar,
    rhumb_distance,
    rhumb_distance_scalar,
    rhumb_intermediate,
    rhumb_inverse,
    rhumb_inverse_scalar,
    rhumb_pdist,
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
                geodesic_intersect, (36.85, -76.29, 60.0, 50.11, -5.53, 210.0), 1, 7, 100
            ),
        ),
        (
            "FAI_SPHERE.rhumb_inverse",
            "dromic sphere (1T)",
            _median_ns_per_pair(FAI_SPHERE.rhumb_inverse, _SCALAR_INV_ARGS, 1, 7, 3_000),
        ),
    ]

    if has_numba:
        set_rhumb_backend("numba", parallel=False)
        scalar_rows.extend(
            [
                (
                    "rhumb_inverse_scalar",
                    "dromic numba (1T)",
                    _median_ns_per_pair(rhumb_inverse_scalar, _SCALAR_INV_ARGS, 1, 7, 10_000),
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

    # v0.3.0 pairwise pdist & RhumbPointTable graph highlights
    rng_g = np.random.default_rng(20261208)
    m_pts = 500
    pts_m = np.column_stack(
        [rng_g.uniform(-75.0, 75.0, m_pts), rng_g.uniform(-180.0, 180.0, m_pts)]
    )
    eff_cells = m_pts * m_pts
    n_edges = 200_000
    u_e = rng_g.integers(0, m_pts, n_edges)
    v_e = rng_g.integers(0, m_pts, n_edges)

    print(f"### v0.3.0 Pairwise `pdist` (M = {m_pts}) & Graph `RhumbPointTable` (E = {n_edges:,})")
    print("| Operation | Engine | ns/cell or edge | Effective Rate |")
    print("| :--- | :--- | ---: | ---: |")
    g_pd_t8 = _median_ns_per_pair(
        geodesic_pdist, (pts_m,), eff_cells, 5, kwargs={"condensed": True, "threads": 8}
    )
    print(
        f"| geodesic_pdist(condensed, 8T) | dromic geod (8T C) | {g_pd_t8:8.2f} "
        f"| {1e3 / g_pd_t8:7.2f} M/s |"
    )
    set_rhumb_backend("numpy")
    r_pd_np = _median_ns_per_pair(
        rhumb_pdist, (pts_m,), eff_cells, 5, kwargs={"condensed": True, "threads": 8}
    )
    print(
        f"| rhumb_pdist(condensed, 8T) | dromic NumPy (8T) | {r_pd_np:8.2f} "
        f"| {1e3 / r_pd_np:7.2f} M/s |"
    )
    tbl_np = RhumbPointTable(pts_m[:, 0], pts_m[:, 1])
    t_ed_np = _median_ns_per_pair(tbl_np.distance_edges, (u_e, v_e), n_edges, 5)
    print(
        f"| RhumbPointTable.distance_edges | dromic NumPy (1T) | {t_ed_np:8.2f} "
        f"| {1e3 / t_ed_np:7.2f} M/s |"
    )
    if has_numba:
        set_rhumb_backend("numba", parallel=True, parallel_threshold=512)
        r_pd_nb = _median_ns_per_pair(
            rhumb_pdist, (pts_m,), eff_cells, 5, kwargs={"condensed": True}
        )
        print(
            f"| rhumb_pdist(condensed) | dromic numba (prange) | {r_pd_nb:8.2f} "
            f"| {1e3 / r_pd_nb:7.2f} M/s |"
        )
        tbl_nb = RhumbPointTable(pts_m[:, 0], pts_m[:, 1])
        t_ed_nb = _median_ns_per_pair(tbl_nb.distance_edges, (u_e, v_e), n_edges, 5)
        print(
            f"| RhumbPointTable.distance_edges | dromic numba (prange) | {t_ed_nb:8.2f} "
            f"| {1e3 / t_ed_nb:7.2f} M/s |"
        )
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
    print(
        f"Python: {platform.python_version()} | NumPy: {np.__version__} "
        f"| pyproj: {pyproj.__version__}\n"
    )

    orig_par, orig_thr = get_numba_parallel()
    schedule = [
        (1, 7, 3_000),
        (1_000, 15, 10),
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
                if mode == "numpy":
                    set_rhumb_backend("numpy")
                    disp = "dromic NumPy (1T)"
                elif mode == "numba-serial":
                    set_rhumb_backend("numba", parallel=False)
                    disp = "dromic numba (1T)"
                elif mode == "numba-parallel":
                    set_rhumb_backend("numba", parallel=True, parallel_threshold=512)
                    disp = "dromic numba (prange)"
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


if __name__ == "__main__":
    import importlib.util

    active_modes: tuple[str, ...] = (
        ("numpy", "numba-serial", "numba-parallel")
        if importlib.util.find_spec("numba") is not None
        else ("numpy",)
    )
    run_cli_report(modes=active_modes)
