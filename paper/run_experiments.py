"""Comprehensive 5-experiment empirical validation harness for the loxodrome-orthodrome paper.

Compares ``dromic`` (native Rust ``dromic-core`` and pure-Python/NumPy) against:
- An independent 84-digit Decimal Gauss-Legendre ODE oracle (``paper/high_precision_oracle.py``)
  using an independent expanding-horizon search (no fixed window),
- An independent ``pyproj.Geod`` (PROJ's C port of GeographicLib) + Brent differential enumerator
  **partition-free** dense arc-length root counter (``paper/differential_test.py``),
- Fair unpartitioned baselines (asymmetric 5-start damped Newton and 64-bin uniform-grid Brent,
  both matched to the 20-nanometer residual acceptance tolerance with proper deduplication),
- Complete compiled enumerations of all crossings in the certified search window of tightly wound
  spirals, which check the global optimum and show how the number of candidates grows.

Experiments:
  - Exp 1: 100,000-pair differential testing (WGS84) + 30,000 non-WGS84 pairs + 5,800+
           targeted window-edge trials + adversarial families + 98 held-out 84-digit ODE
           evaluations across 6 ellipsoids with partition-free count verification.
  - Exp 2: Multiplicity-2 tangency (parallel & oblique Clairaut) + snap-boundary transition
           (-111..+111 nanometers) + multiplicity-3 triple-root (q -> 1) vs fair baselines.
  - Exp 3: Earth-scale near-polar sweep (geodesic starting at 30 deg N, rhumb starting at
           45 deg N, s_g ~ 6,670 km, s_r ~ 5,000-15,000 km, vertex clearance delta = 1 deg
           down to 1e-9 deg = 111 um) + exact over-the-pole meridian segments.
  - Exp 4: Tightly wound spirals across 4 geometries (WGS84 out-of-band up to 1e-7 deg /
           8.5M wraps, antimeridian in-band, Oblate +0.01, Prolate -0.01): time per pair of the
           First-Integer Rule vs complete enumeration of the certified search window.
  - Exp 5: Verified batch throughput scaling across N = 1 .. 100,000 (unbounded, global
           segments, and ~50%-hit intersecting segments; Rust 1T/MT vs Python scalar loop
           and independent pyproj.Geod + Brent reference).

Outputs machine-readable ``paper/results.json``. With ``--rounds N`` the timing experiments 4 and 5
run ``N`` times, spread over the whole run, and the shortest time of every kind counts. This makes
the times independent of other work on the machine, which can slow single rounds down.
"""

from __future__ import annotations

import argparse
import decimal
import json
import math
import os
import pathlib
import platform
import sys
import time
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any, Literal

import numpy as np
import pyproj

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from paper import differential_test as dt  # noqa: E402
from paper import high_precision_oracle as hpo  # noqa: E402
from paper import this_machine  # noqa: E402
from paper.point_pairs import point_pairs  # noqa: E402

import dromic  # noqa: E402
from dromic import _geodesic_numpy as geod_np  # noqa: E402
from dromic import _rhumb_geodesic_intersect as rgi  # noqa: E402

D = decimal.Decimal

_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)

_ELLIPSOIDS: list[tuple[str, float, float, bool]] = [
    ("WGS84", _WGS84_A, _WGS84_F, True),
    ("GRS80", 6378137.0, 1.0 / 298.257222101, False),
    ("Mars", 3396190.0, 1.0 / 169.8944472236118, False),
    ("Sphere", 6371008.8, 0.0, False),
    ("Oblate+0.01", 6378137.0, 0.01, False),
    ("Prolate-0.01", 6378137.0, -0.01, False),
]


# ---------------------------------------------------------------------------
# Helpers: hit comparison against 84-digit ODE oracle
# ---------------------------------------------------------------------------


def _eval_hit_error_nm(
    ell: hpo.DecimalEllipsoid,
    hit_lat: float,
    hit_lon: float,
    hit_sg: float,
    hit_sr: float,
    oracle: hpo.OracleHit,
) -> dict[str, float]:
    if not (
        math.isfinite(hit_lat)
        and math.isfinite(hit_lon)
        and math.isfinite(hit_sg)
        and math.isfinite(hit_sr)
    ):
        return {
            "pos_err_nanometers": math.inf,
            "s_geod_err_nanometers": math.inf,
            "s_rhumb_err_nanometers": math.inf,
        }
    pos_m = hpo.surface_chord_distance_m(
        ell,
        D.from_float(hit_lat),
        D.from_float(hit_lon),
        oracle.lat_deg,
        oracle.lon_deg,
    )
    sg_m = abs(D.from_float(hit_sg) - oracle.s_geod)
    sr_m = abs(D.from_float(hit_sr) - oracle.s_rhumb)
    return {
        "pos_err_nanometers": float(pos_m) * 1e9,
        "s_geod_err_nanometers": float(sg_m) * 1e9,
        "s_rhumb_err_nanometers": float(sr_m) * 1e9,
    }


def _eval_orthogonal_curve_residual_nm(
    ell: hpo.DecimalEllipsoid,
    line: hpo.DecimalGeodesicLine,
    lat_r: float,
    lon_r: float,
    azi_r: float,
    hit_lat: float,
    hit_lon: float,
    hit_sg: float,
    hit_sr: float,
) -> dict[str, float]:
    if not (
        math.isfinite(hit_lat)
        and math.isfinite(hit_lon)
        and math.isfinite(hit_sg)
        and math.isfinite(hit_sr)
    ):
        return {
            "geod_gap_nanometers": math.inf,
            "rhumb_gap_nanometers": math.inf,
            "curve_cross_gap_nanometers": math.inf,
        }
    sig_h = line.sigma_for_arc_length(D.from_float(hit_sg))
    g_lat = line.lat_deg_at(sig_h)
    g_lon = hpo.d_wrap_lon180(line.unwrapped_lon_rad_at(sig_h) * hpo._RAD2DEG)
    r_lat, r_lon = hpo._rhumb_point_at_s(
        ell,
        D.from_float(lat_r),
        D.from_float(lon_r),
        D.from_float(azi_r),
        D.from_float(hit_sr),
    )
    d_lat = D.from_float(hit_lat)
    d_lon = D.from_float(hit_lon)
    g_gap = hpo.surface_chord_distance_m(ell, d_lat, d_lon, g_lat, g_lon)
    r_gap = hpo.surface_chord_distance_m(ell, d_lat, d_lon, r_lat, r_lon)
    cross_gap = hpo.surface_chord_distance_m(ell, g_lat, g_lon, r_lat, r_lon)
    return {
        "geod_gap_nanometers": float(g_gap) * 1e9,
        "rhumb_gap_nanometers": float(r_gap) * 1e9,
        "curve_cross_gap_nanometers": float(cross_gap) * 1e9,
    }


def _dromic_seg_hits(
    backend: str,
    lat_g1: float,
    lon_g1: float,
    lat_g2: float,
    lon_g2: float,
    lat_r1: float,
    lon_r1: float,
    lat_r2: float,
    lon_r2: float,
    *,
    a: float = _WGS84_A,
    f: float = _WGS84_F,
) -> list[tuple[float, float, float, float]]:
    if backend == "rust":
        with dromic.geodesic_backend("rust"):
            lats, lons, sgs, srs = dromic.geodesic_rhumb_segment_intersections(
                lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2
            )
        return [
            (float(lats[i]), float(lons[i]), float(sgs[i]), float(srs[i])) for i in range(len(lats))
        ]
    hits = rgi.geodesic_rhumb_segment_intersections_scalar(
        lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2, a=a, f=f
    )
    return [(h.lat, h.lon, h.s_geod, h.s_rhumb) for h in hits]


def _dromic_unbounded(
    backend: str,
    lat_g: float,
    lon_g: float,
    azi_g: float,
    lat_r: float,
    lon_r: float,
    azi_r: float,
    *,
    a: float = _WGS84_A,
    f: float = _WGS84_F,
) -> tuple[float, float, float, float]:
    if backend == "rust":
        with dromic.geodesic_backend("rust"):
            return dromic.geodesic_rhumb_intersect_scalar(lat_g, lon_g, azi_g, lat_r, lon_r, azi_r)
    return rgi.geodesic_rhumb_intersect_scalar(lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, a=a, f=f)


def _dromic_next(
    backend: str,
    lat_g: float,
    lon_g: float,
    azi_g: float,
    lat_r: float,
    lon_r: float,
    azi_r: float,
    s_geod_min: float,
    *,
    a: float = _WGS84_A,
    f: float = _WGS84_F,
) -> tuple[float, float, float, float]:
    if backend == "rust":
        with dromic.geodesic_backend("rust"):
            return dromic.geodesic_rhumb_intersect_next_scalar(
                lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_min
            )
    return rgi.geodesic_rhumb_intersect_next_scalar(
        lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_min, a=a, f=f
    )


def _match_hits_to_oracle(
    ell: hpo.DecimalEllipsoid,
    solver_hits: list[tuple[float, float, float, float]],
    oracle_hits: list[hpo.OracleHit],
) -> dict[str, Any]:
    n_sol = len(solver_hits)
    n_ref = len(oracle_hits)
    count_match = n_sol == n_ref
    if n_sol == 0 and n_ref == 0:
        return {
            "n_solver": 0,
            "n_oracle": 0,
            "count_match": True,
            "max_pos_err_nanometers": 0.0,
            "max_s_geod_err_nanometers": 0.0,
            "max_s_rhumb_err_nanometers": 0.0,
        }
    if not count_match:
        pos_errs: list[float] = []
        for la, lo, sg, sr in solver_hits:
            if oracle_hits:
                best = min(
                    _eval_hit_error_nm(ell, la, lo, sg, sr, oh)["pos_err_nanometers"]
                    for oh in oracle_hits
                )
                pos_errs.append(best)
        return {
            "n_solver": n_sol,
            "n_oracle": n_ref,
            "count_match": False,
            "max_pos_err_nanometers": max(pos_errs) if pos_errs else math.inf,
            "max_s_geod_err_nanometers": math.inf,
            "max_s_rhumb_err_nanometers": math.inf,
        }
    max_pos = 0.0
    max_sg = 0.0
    max_sr = 0.0
    for (la, lo, sg, sr), oh in zip(solver_hits, oracle_hits, strict=True):
        err = _eval_hit_error_nm(ell, la, lo, sg, sr, oh)
        max_pos = max(max_pos, err["pos_err_nanometers"])
        max_sg = max(max_sg, err["s_geod_err_nanometers"])
        max_sr = max(max_sr, err["s_rhumb_err_nanometers"])
    return {
        "n_solver": n_sol,
        "n_oracle": n_ref,
        "count_match": True,
        "max_pos_err_nanometers": max_pos,
        "max_s_geod_err_nanometers": max_sg,
        "max_s_rhumb_err_nanometers": max_sr,
    }


# ---------------------------------------------------------------------------
# Fair Unpartitioned Baselines (Matched 20 nm Tolerance, Asymmetric Seeds)
# ---------------------------------------------------------------------------


def _psi_wgs84_f64(lat_deg: float) -> float:
    e = math.sqrt(_WGS84_E2)
    phi = math.radians(lat_deg)
    return math.asinh(math.tan(phi)) - e * math.atanh(e * math.sin(phi))


def fair_unpartitioned_newton(
    lat_g1: float,
    lon_g1: float,
    lat_g2: float,
    lon_g2: float,
    lat_r1: float,
    lon_r1: float,
    lat_r2: float,
    lon_r2: float,
    *,
    seeds_frac: tuple[float, ...] = (0.11, 0.31, 0.53, 0.71, 0.89),
    max_iter: int = 80,
    accept_gap_m: float = 20e-9,
    dedup_tol_m: float = 1e-4,
) -> list[tuple[float, float, float, float]]:
    """Fair unpartitioned multi-start damped Newton baseline.

    Avoids exact symmetric midpoint traps, enforces the SAME 20-nanometer surface-gap
    acceptance criterion as dromic, and deduplicates converged roots cleanly.
    """
    with dromic.geodesic_backend("numpy"):
        line, s_g12 = dromic.GeodesicLine.from_inverse(lat_g1, lon_g1, lat_g2, lon_g2)
    azi_r_deg, s_r12 = dromic.rhumb_inverse_scalar(lat_r1, lon_r1, lat_r2, lon_r2)
    ar = math.radians(azi_r_deg)
    sin_ar, cos_ar = math.sin(ar), math.cos(ar)
    psi_r1 = _psi_wgs84_f64(lat_r1)

    def eval_f_df(s_g: float) -> tuple[float, float, float, float, float]:
        la, lo, az_g = line.position_scalar(s_g)
        psi_g = _psi_wgs84_f64(la)
        dlam = math.radians(math.remainder(lo - lon_r1, 360.0))
        f_val = cos_ar * dlam - sin_ar * (psi_g - psi_r1)
        phi = math.radians(la)
        r_par = _WGS84_A * math.cos(phi) / math.sqrt(1.0 - _WGS84_E2 * math.sin(phi) ** 2)
        df_ds = math.sin(math.radians(az_g) - ar) / r_par
        return f_val, df_ds, la, lo, r_par

    found: list[tuple[float, float, float, float]] = []
    for frac in seeds_frac:
        s = frac * s_g12
        for _ in range(max_iter):
            f_val, df_ds, la, lo, r_par = eval_f_df(s)
            if abs(f_val) * r_par <= 1e-11:
                break
            if abs(df_ds) < 1e-24:
                break
            step = f_val / df_ds
            max_step = 0.25 * s_g12
            if abs(step) > max_step:
                step = math.copysign(max_step, step)
            s_next = min(max(s - step, 0.0), s_g12)
            if abs(s_next - s) <= 1e-12 * (1.0 + abs(s)):
                s = s_next
                break
            s = s_next

        f_val, _, la, lo, r_par = eval_f_df(s)
        if abs(f_val) * r_par > accept_gap_m:
            continue
        if -1e-6 <= s <= s_g12 + 1e-6:
            s_c = min(max(s, 0.0), s_g12)
            la, lo, _ = line.position_scalar(s_c)
            az_chk, d_r = dromic.rhumb_inverse_scalar(lat_r1, lon_r1, la, lo)
            if d_r <= 1e-6:
                s_r = 0.0
            else:
                da = abs(math.remainder(az_chk - azi_r_deg, 360.0))
                if da < 1.0:
                    s_r = d_r
                elif abs(da - 180.0) < 1.0:
                    s_r = -d_r
                else:
                    continue
            if -1e-6 <= s_r <= s_r12 + 1e-6:
                rl, rlo = dromic.rhumb_direct_scalar(lat_r1, lon_r1, azi_r_deg, s_r)
                gap = dromic.geodesic_distance_scalar(la, lo, rl, rlo)
                if gap <= accept_gap_m:
                    if not any(abs(s_c - ex[2]) < dedup_tol_m for ex in found):
                        found.append((la, lo, s_c, s_r))
    found.sort(key=lambda t: t[2])
    return found


def fair_uniform_grid_brent(
    lat_g1: float,
    lon_g1: float,
    lat_g2: float,
    lon_g2: float,
    lat_r1: float,
    lon_r1: float,
    lat_r2: float,
    lon_r2: float,
    *,
    n_bins: int = 64,
    accept_gap_m: float = 20e-9,
) -> list[tuple[float, float, float, float]]:
    """Fair unpartitioned uniform-grid Brent baseline (n_bins=64, matched 20 nm tolerance)."""
    return dt.partition_free_segment_intersections(
        _WGS84_A,
        _WGS84_F,
        lat_g1,
        lon_g1,
        lat_g2,
        lon_g2,
        lat_r1,
        lon_r1,
        lat_r2,
        lon_r2,
        n_samples=n_bins,
        tangent_tol_m=accept_gap_m,
    )


# ---------------------------------------------------------------------------
# Experiment 1: Differential (130k pairs) + Adversarial + 6-Ellipsoid 84-Digit Held-Out
# ---------------------------------------------------------------------------


def run_exp1_completeness() -> dict[str, Any]:
    print("\n=== Exp 1: Differential (130k pairs), Adversarial & 6-Ellipsoid 84-Digit Suite ===")
    diff_suite = dt.run_large_scale_differential()
    adv_suite = dt.run_adversarial_suites()

    print(
        f"  1A Differential: WGS84 100k unb fail={diff_suite['wgs84_100k_unbounded']['failures']}, "
        f"100k seg fail={diff_suite['wgs84_100k_segment']['failures']} "
        f"(hit_frac={diff_suite['wgs84_100k_segment']['hit_fraction']:.4f}), "
        f"deep_seg mismatch={diff_suite['wgs84_deep_segment_enumerator']['count_mismatches']}/"
        f"{diff_suite['wgs84_deep_segment_enumerator']['n_pairs']}, "
        f"deep_unb subopt={diff_suite['wgs84_deep_unbounded_enumerator']['suboptimal_j_mismatches']}"  # noqa: E501
        f"/{diff_suite['wgs84_deep_unbounded_enumerator']['n_checked']}"
    )
    print(
        "  1B Adversarial window-edge: "
        + ", ".join(
            f"{k}: {v['missed_optimum']}/{v['tried']} missed"
            for k, v in adv_suite["window_edge_unbounded"].items()
        )
    )
    pol_adv = adv_suite["near_polar_within_and_next"]
    print(
        f"  1B Near-polar within/next ({pol_adv['n_cases']} cases, "
        f"{pol_adv['polar_hits_found']} polar hits, "
        f"min dist {pol_adv['min_polar_dist_cm']:.2f} cm): "
        f"dropped within={pol_adv['dropped_within_rust']}/{pol_adv['dropped_within_numpy']}, "
        f"next={pol_adv['dropped_next_rust']}/{pol_adv['dropped_next_numpy']}"
    )
    mer_adv = adv_suite["exact_meridian_unbounded"]
    pro_adv = adv_suite["prolate_tight_spirals"]
    sh_adv = adv_suite["near_polar_shallow_rhumbs"]
    mw_adv = adv_suite["exact_meridian_within_over_pole"]
    sp_adv = adv_suite["tight_spiral_next_within"]
    print(
        f"  1B Exact meridian ({mer_adv['n_cases']}): "
        f"fail={mer_adv['fail_rust']}/{mer_adv['fail_numpy']}; "
        f"Prolate spirals ({pro_adv['n_cases']}): exc={pro_adv['exceptions']}, "
        f"nan={pro_adv['nan_returns']}, fail={pro_adv['residual_failures']}"
    )
    print(
        f"  1B Near-polar shallow rhumbs ({sh_adv['n_cases']} cases, "
        f"{sh_adv['n_independent_checked_lines']} checked lines, "
        f"{sh_adv['independent_roots_checked']} indep roots): "
        f"dropped={sh_adv['dropped_rust']}/{sh_adv['dropped_numpy']}, "
        f"parity={sh_adv['rust_numpy_parity_mismatches']}"
    )
    print(
        f"  1B Meridian within over pole ({mw_adv['n_cases']} cases, "
        f"{mw_adv['crossings_checked_down_to_cutoff']} hits >{mw_adv['pole_cutoff_um']:.0f}um): "
        f"missing={mw_adv['missing_rust']}/{mw_adv['missing_numpy']}, "
        f"spurious={mw_adv['spurious_rust']}, order={mw_adv['order_violations']}, "
        f"trunc={mw_adv['max_hits_truncation_errors']}, "
        f"parity={mw_adv['rust_numpy_parity_mismatches']}"
    )
    print(
        f"  1B Tight-spiral next/within (ladder 1e-1..1e-13 + {sp_adv['random_n_cases']} rand, "
        f"{sp_adv['random_brentq_checked']} brentq checked): "
        f"ladder_skip={sp_adv['ladder_skips']}, ladder_w1={sp_adv['ladder_within_failures']}, "
        f"rand_next={sp_adv['random_next_failures']}, rand_w1={sp_adv['random_within_failures']}, "
        f"parity={sp_adv['ladder_parity_mismatches']}/{sp_adv['random_parity_mismatches']}"
    )

    # 1C: Held-out stratified 84-digit ODE + partition-free verification across 6 ellipsoids
    seg_cases: list[
        tuple[str, int, tuple[float, float, float, float, float, float, float, float]]
    ] = [
        ("zero_disjoint", 0, (12.0, 5.0, 42.0, 65.0, -22.0, 5.0, -8.0, 65.0)),
        ("zero_above_arch", 0, (28.0, -10.0, 28.0, 70.0, 52.0, -10.0, 52.0, 70.0)),
        ("one_oblique", 1, (8.0, -5.0, 48.0, 68.0, 46.0, -5.0, 12.0, 68.0)),
        ("one_antimeridian", 1, (22.0, 162.0, 36.0, -158.0, 40.0, 168.0, 18.0, -162.0)),
        ("two_parallel_arch", 2, (32.0, -5.0, 32.0, 85.0, 38.0, -5.0, 38.0, 85.0)),
        ("two_oblique_arch", 2, (18.0, 10.0, 18.0, 110.0, 24.0, 10.0, 28.0, 110.0)),
        ("three_trans_eq_interior", 3, (-45.0, -63.0, 45.0, 97.0, -47.0, -53.0, 49.0, 87.0)),
        ("three_antimeridian_interior", 3, (-45.0, 102.0, 45.0, -98.0, -47.0, 112.0, 49.0, -108.0)),
    ]
    unb_cases: list[tuple[str, tuple[float, float, float, float, float, float]]] = [
        ("unb_midlat_oblique", (14.0, -12.0, 46.0, 38.0, 8.0, 134.0)),
        ("unb_trans_equatorial", (-28.0, -35.0, 38.0, 18.0, 12.0, 215.0)),
        ("unb_westward_geod", (35.0, 20.0, 245.0, 20.0, -10.0, 35.0)),
        ("unb_antimeridian", (20.0, 172.0, 55.0, 35.0, -175.0, 155.0)),
        ("unb_window_edge_ex1", (0.0, 0.0, 20.0, -9.422313, 183.233453, 160.2164)),
        ("unb_window_edge_ex2", (30.0, 0.0, 80.0, -31.236559, 190.983025, 93.1289)),
    ]

    records: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []
    pf_mismatches = 0

    for ename, a, f, has_rust in _ELLIPSOIDS:
        ell_d = hpo.DecimalEllipsoid.from_af(a, f)
        backends = ["rust", "numpy"] if has_rust else ["numpy"]

        for cname, expected_n, coords in seg_cases:
            lg1, lo1, lg2, lo2, lr1, lor1, lr2, lor2 = coords
            az_g, _, s_g = geod_np.geodesic_inverse_ellipsoid_scalar_math(lg1, lo1, lg2, lo2, a, f)
            line_exact, _, _ = hpo.decimal_geodesic_inverse_from_guess(
                ell_d, lg1, lo1, lg2, lo2, az_g, s_g
            )
            az_r_exact, _ = hpo.decimal_rhumb_inverse(ell_d, lr1, lor1, lr2, lor2)
            oracle_hits = hpo.oracle_geodesic_rhumb_segment_intersections(
                ell_d,
                lg1,
                lo1,
                lg2,
                lo2,
                lr1,
                lor1,
                lr2,
                lor2,
                geod_azi1_guess=az_g,
                geod_s12_guess=s_g,
            )
            # Independent partition-free root count verification!
            pf_hits = dt.partition_free_segment_intersections(
                a, f, lg1, lo1, lg2, lo2, lr1, lor1, lr2, lor2, n_samples=512
            )
            if len(pf_hits) != len(oracle_hits):
                pf_mismatches += 1
            min_cross_deg = min(
                (
                    abs(
                        math.remainder(
                            float(line_exact.azi_rad_at(h.sigma)) * 180.0 / math.pi
                            - float(az_r_exact),
                            180.0,
                        )
                    )
                    for h in oracle_hits
                ),
                default=90.0,
            )
            for be in backends:
                shits = _dromic_seg_hits(be, lg1, lo1, lg2, lo2, lr1, lor1, lr2, lor2, a=a, f=f)
                comp = _match_hits_to_oracle(ell_d, shits, oracle_hits)
                max_cgap = 0.0
                for hla, hlo, hsg, hsr in shits:
                    gap = _eval_orthogonal_curve_residual_nm(
                        ell_d, line_exact, lr1, lor1, float(az_r_exact), hla, hlo, hsg, hsr
                    )
                    max_cgap = max(max_cgap, gap["curve_cross_gap_nanometers"])
                rec = {
                    "kind": "segment",
                    "ellipsoid": ename,
                    "backend": be,
                    "case": cname,
                    "expected_roots": expected_n,
                    "partition_free_n": len(pf_hits),
                    "min_crossing_angle_deg": min_cross_deg,
                    "max_curve_cross_gap_nanometers": max_cgap,
                    **comp,
                }
                records.append(rec)
                if not comp["count_match"] or comp["n_oracle"] != expected_n or max_cgap > 15.0:
                    anomalies.append(rec)

        for cname, ucoords in unb_cases:
            lg, log, azg, lr, lor, azr = ucoords
            oracle_h = hpo.oracle_geodesic_rhumb_unbounded_near(ell_d, lg, log, azg, lr, lor, azr)
            line_exact = hpo.DecimalGeodesicLine.from_start(ell_d, lg, log, azg)
            for be in backends:
                la, lo, sg, sr = _dromic_unbounded(be, lg, log, azg, lr, lor, azr, a=a, f=f)
                if oracle_h is None:
                    err = {
                        "pos_err_nanometers": 0.0 if math.isnan(la) else math.inf,
                        "s_geod_err_nanometers": 0.0 if math.isnan(sg) else math.inf,
                        "s_rhumb_err_nanometers": 0.0 if math.isnan(sr) else math.inf,
                    }
                    cgap_nm = 0.0
                else:
                    err = _eval_hit_error_nm(ell_d, la, lo, sg, sr, oracle_h)
                    cgap_nm = _eval_orthogonal_curve_residual_nm(
                        ell_d, line_exact, lr, lor, azr, la, lo, sg, sr
                    )["curve_cross_gap_nanometers"]
                rec = {
                    "kind": "unbounded",
                    "ellipsoid": ename,
                    "backend": be,
                    "case": cname,
                    "count_match": (oracle_h is None) == math.isnan(la),
                    "max_curve_cross_gap_nanometers": cgap_nm,
                    "max_pos_err_nanometers": err["pos_err_nanometers"],
                    "max_s_geod_err_nanometers": err["s_geod_err_nanometers"],
                    "max_s_rhumb_err_nanometers": err["s_rhumb_err_nanometers"],
                }
                records.append(rec)
                if not rec["count_match"] or cgap_nm > 15.0:
                    anomalies.append(rec)

    max_cgap = max(r["max_curve_cross_gap_nanometers"] for r in records)
    print(
        f"  1C Held-out 84-digit ODE ({len(records)} evals): max curve gap={max_cgap:.3f} nm, "
        f"partition-free mismatches={pf_mismatches}, anomalies={len(anomalies)}"
    )
    return {
        "differential_suite": diff_suite,
        "adversarial_suite": adv_suite,
        "held_out_records": records,
        "partition_free_mismatches": pf_mismatches,
        "max_curve_gap_nanometers": max_cgap,
        "anomalies": anomalies,
    }


# ---------------------------------------------------------------------------
# Experiment 2: Tangency Bifurcation + Snap-Band Transition vs Fair Baselines
# ---------------------------------------------------------------------------


def run_exp2_tangency() -> dict[str, Any]:
    print("\n=== Exp 2: Tangency Bifurcation & Snap-Band Transition vs Fair Baselines ===")
    ell_d = hpo.WGS84_DECIMAL
    offsets_deg: list[float] = [
        1.0,
        1e-1,
        1e-2,
        1e-3,
        1e-4,
        1e-5,
        1e-6,
        1e-7,
        1e-8,
        1e-9,
        1e-10,
        1e-11,
        1e-12,
        0.0,
        -1e-12,
        -1e-8,
        -1e-4,
    ]
    # Fine sweep across the 20 nm backward-error snap boundary (in nanometers of latitude offset)
    snap_band_nm: list[float] = [
        111.0,
        50.0,
        30.0,
        25.0,
        15.0,
        5.0,
        0.0,
        -5.0,
        -15.0,
        -25.0,
        -30.0,
        -50.0,
        -111.0,
    ]

    # 2A: Parallel tangency at geodesic vertex (55 deg N, 30 deg E, azi=90 deg)
    line_par = hpo.DecimalGeodesicLine.from_start(ell_d, D(55), D(30), D(90))
    sig_p1 = line_par.sigma_for_arc_length(D(-1500000))
    sig_p2 = line_par.sigma_for_arc_length(D(1500000))
    gp_la1 = float(line_par.lat_deg_at(sig_p1))
    gp_lo1 = float(hpo.d_wrap_lon180(line_par.unwrapped_lon_rad_at(sig_p1) * hpo._RAD2DEG))
    gp_la2 = float(line_par.lat_deg_at(sig_p2))
    gp_lo2 = float(hpo.d_wrap_lon180(line_par.unwrapped_lon_rad_at(sig_p2) * hpo._RAD2DEG))
    az_gp, _, s_gp = geod_np.geodesic_inverse_scalar_math(gp_la1, gp_lo1, gp_la2, gp_lo2)
    line_par_exact, _, _ = hpo.decimal_geodesic_inverse_from_guess(
        ell_d, gp_la1, gp_lo1, gp_la2, gp_lo2, az_gp, s_gp
    )
    lat_vertex_exact = line_par_exact.lat_deg_at(hpo._HALF_PI)

    # 2B: Oblique Clairaut tangency: geodesic (10 deg N, 0 deg E, azi=30 deg), rhumb azi=45 deg
    line_obl_seed = hpo.DecimalGeodesicLine.from_start(ell_d, D(10), D(0), D(30))
    sin_45, cos_45 = hpo.d_sincosd(D(45))
    cos_sig_crit = (line_obl_seed.salp0 / line_obl_seed.calp0) * (cos_45 / sin_45)
    sig_crit_seed = hpo.d_acos(cos_sig_crit)
    s_crit_seed = line_obl_seed.arc_length_at(sig_crit_seed)
    sig_o1 = line_obl_seed.sigma_for_arc_length(s_crit_seed - D(1500000))
    sig_o2 = line_obl_seed.sigma_for_arc_length(s_crit_seed + D(1500000))
    go_la1 = float(line_obl_seed.lat_deg_at(sig_o1))
    go_lo1 = float(hpo.d_wrap_lon180(line_obl_seed.unwrapped_lon_rad_at(sig_o1) * hpo._RAD2DEG))
    go_la2 = float(line_obl_seed.lat_deg_at(sig_o2))
    go_lo2 = float(hpo.d_wrap_lon180(line_obl_seed.unwrapped_lon_rad_at(sig_o2) * hpo._RAD2DEG))
    az_go, _, s_go = geod_np.geodesic_inverse_scalar_math(go_la1, go_lo1, go_la2, go_lo2)
    line_obl_exact, _, _ = hpo.decimal_geodesic_inverse_from_guess(
        ell_d, go_la1, go_lo1, go_la2, go_lo2, az_go, s_go
    )
    sig_crit_exact = hpo.d_acos((line_obl_exact.salp0 / line_obl_exact.calp0) * (cos_45 / sin_45))
    lat_crit_exact = line_obl_exact.lat_deg_at(sig_crit_exact)
    lon_crit_exact = hpo.d_wrap_lon180(
        line_obl_exact.unwrapped_lon_rad_at(sig_crit_exact) * hpo._RAD2DEG
    )

    parallel_rows: list[dict[str, Any]] = []
    oblique_rows: list[dict[str, Any]] = []
    snap_band_rows: list[dict[str, Any]] = []

    def _run_sweep(
        mode: str,
        g_coords: tuple[float, float, float, float],
        az_g_guess: float,
        s_g_guess: float,
        line_exact: hpo.DecimalGeodesicLine,
        rows_out: list[dict[str, Any]],
    ) -> None:
        lg1, lo1, lg2, lo2 = g_coords
        for dphi in offsets_deg:
            if mode == "parallel":
                lat_r = float(lat_vertex_exact - D.from_float(dphi))
                lr1, lor1, lr2, lor2 = lat_r, 0.0, lat_r, 60.0
            else:
                lat_t = lat_crit_exact - D.from_float(dphi)
                r1_la, r1_lo = hpo._rhumb_point_at_s(
                    ell_d, lat_t, lon_crit_exact, D(45), D(-1500000)
                )
                r2_la, r2_lo = hpo._rhumb_point_at_s(
                    ell_d, lat_t, lon_crit_exact, D(45), D(1500000)
                )
                lr1, lor1, lr2, lor2 = float(r1_la), float(r1_lo), float(r2_la), float(r2_lo)

            oracle_hits = hpo.oracle_geodesic_rhumb_segment_intersections(
                ell_d,
                lg1,
                lo1,
                lg2,
                lo2,
                lr1,
                lor1,
                lr2,
                lor2,
                geod_azi1_guess=az_g_guess,
                geod_s12_guess=s_g_guess,
            )
            root_sep_m = (
                float(oracle_hits[-1].s_geod - oracle_hits[0].s_geod)
                if len(oracle_hits) >= 2
                else 0.0
            )
            row: dict[str, Any] = {
                "mode": mode,
                "dphi_deg": dphi,
                "n_oracle": len(oracle_hits),
                "oracle_root_separation_m": root_sep_m,
            }
            azi_r_d, _ = hpo.decimal_rhumb_inverse(ell_d, lr1, lor1, lr2, lor2)
            solvers_e2: list[tuple[str, list[tuple[float, float, float, float]]]] = [
                ("dromic_rust", _dromic_seg_hits("rust", lg1, lo1, lg2, lo2, lr1, lor1, lr2, lor2)),
                (
                    "dromic_numpy",
                    _dromic_seg_hits("numpy", lg1, lo1, lg2, lo2, lr1, lor1, lr2, lor2),
                ),
                (
                    "fair_newton_5start",
                    fair_unpartitioned_newton(lg1, lo1, lg2, lo2, lr1, lor1, lr2, lor2),
                ),
                (
                    "fair_grid_brent_64",
                    fair_uniform_grid_brent(lg1, lo1, lg2, lo2, lr1, lor1, lr2, lor2),
                ),
            ]
            for label, shits in solvers_e2:
                comp = _match_hits_to_oracle(ell_d, shits, oracle_hits)
                max_cgap = 0.0
                for hla, hlo, hsg, hsr in shits:
                    res = _eval_orthogonal_curve_residual_nm(
                        ell_d, line_exact, lr1, lor1, float(azi_r_d), hla, hlo, hsg, hsr
                    )
                    max_cgap = max(max_cgap, res["curve_cross_gap_nanometers"])
                comp["max_curve_cross_gap_nanometers"] = max_cgap
                row[label] = comp
            rows_out.append(row)

    _run_sweep(
        "parallel", (gp_la1, gp_lo1, gp_la2, gp_lo2), az_gp, s_gp, line_par_exact, parallel_rows
    )
    _run_sweep(
        "oblique_clairaut",
        (go_la1, go_lo1, go_la2, go_lo2),
        az_go,
        s_go,
        line_obl_exact,
        oblique_rows,
    )

    # Fine snap-band transition sweep on parallel vertex (1 nm ~ 8.983e-15 deg latitude)
    deg_per_nm = D("1e-9") / D("111320.0")
    for d_nm in snap_band_nm:
        lat_r = float(lat_vertex_exact - D.from_float(d_nm) * deg_per_nm)
        lr1, lor1, lr2, lor2 = lat_r, 0.0, lat_r, 60.0
        ohits = hpo.oracle_geodesic_rhumb_segment_intersections(
            ell_d,
            gp_la1,
            gp_lo1,
            gp_la2,
            gp_lo2,
            lr1,
            lor1,
            lr2,
            lor2,
            geod_azi1_guess=az_gp,
            geod_s12_guess=s_gp,
        )
        r_hits = _dromic_seg_hits("rust", gp_la1, gp_lo1, gp_la2, gp_lo2, lr1, lor1, lr2, lor2)
        n_hits = _dromic_seg_hits("numpy", gp_la1, gp_lo1, gp_la2, gp_lo2, lr1, lor1, lr2, lor2)
        max_gap_r = max(
            (
                _eval_orthogonal_curve_residual_nm(
                    ell_d, line_par_exact, lr1, lor1, 90.0, hla, hlo, hsg, hsr
                )["curve_cross_gap_nanometers"]
                for hla, hlo, hsg, hsr in r_hits
            ),
            default=0.0,
        )
        snap_band_rows.append(
            {
                "offset_nm": d_nm,
                "n_oracle": len(ohits),
                "n_rust": len(r_hits),
                "n_numpy": len(n_hits),
                "rust_max_curve_gap_nm": max_gap_r,
            }
        )

    for tag, rows in [("parallel", parallel_rows), ("oblique_clairaut", oblique_rows)]:
        r_ok = sum(1 for r in rows if r["dromic_rust"]["count_match"])
        fn_ok = sum(1 for r in rows if r["fair_newton_5start"]["count_match"])
        gb_ok = sum(1 for r in rows if r["fair_grid_brent_64"]["count_match"])
        print(
            f"  Exp 2 ({tag}): exact root-count match out of {len(rows)}: "
            f"dromic_rust={r_ok}, fair_newton_5st={fn_ok}, fair_grid_brent_64={gb_ok}"
        )
    return {
        "parallel": parallel_rows,
        "oblique_clairaut": oblique_rows,
        "snap_band_transition": snap_band_rows,
    }


# ---------------------------------------------------------------------------
# Experiment 3: Earth-Scale Near-Polar Sweep (Mid-Latitude Origins -> 111 um from Pole)
# ---------------------------------------------------------------------------


def run_exp3_near_polar() -> dict[str, Any]:
    print("\n=== Exp 3: Earth-Scale Near-Polar Sweep (30N / 45N origins -> 111 um from Pole) ===")
    deltas = [1e0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9]
    ell_subset = [
        ("WGS84", _WGS84_A, _WGS84_F, True),
        ("Oblate+0.01", 6378137.0, 0.01, False),
        ("Prolate-0.01", 6378137.0, -0.01, False),
    ]

    records: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []

    for ename, a, f, has_rust in ell_subset:
        ell_d = hpo.DecimalEllipsoid.from_af(a, f)
        backends = ["rust", "numpy"] if has_rust else ["numpy"]

        for delta in deltas:
            # Construct Earth-scale geodesic starting at 30 deg N whose exact vertex grazes
            # phi_max = 90 - delta (s_g to vertex ~= 6,670 km!).
            phi_max_d = D(90) - D.from_float(delta)
            _sb_v, cb_v = hpo.reduced_sincos_from_geodetic_deg(ell_d, phi_max_d)
            # Clairaut: sin(alpha0)=cos(beta_v); at 30N, sin(azi_g)=sin(alpha0)/cos(beta_g)
            _, cb_g = hpo.reduced_sincos_from_geodetic_deg(ell_d, D(30))
            sin_ag = cb_v / cb_g
            az_g_deg = float(hpo.d_asin(sin_ag) * hpo._RAD2DEG)
            lat_g0, lon_g0 = 30.0, 0.0

            # Locate an exact geodesic target at the polar spike (sig_t = pi/2 - 0.5*delta_rad,
            # polar distance ~= 1.12 * delta * 111.3 km, down to 124 um) in 84-digit arithmetic so
            # Earth-scale oblique rhumbs from 45 deg N (s_r ~= 6,100-14,600 km) cross right at the
            # polar spike (queried via `next` from just before s_t to avoid mid-latitude shortcuts).
            line_g_d = hpo.DecimalGeodesicLine.from_start(ell_d, lat_g0, lon_g0, az_g_deg)
            delta_rad_d = D.from_float(delta) * hpo._DEG2RAD
            sig_t = hpo._HALF_PI - D("0.5") * delta_rad_d
            _lat_t_d, lon_t_rad_d, s_t_d, psi_t_d = line_g_d.eval_at(sig_t)
            lon_t_deg = float(hpo.d_wrap_lon180(lon_t_rad_d * hpo._RAD2DEG))
            lon_v_deg = float(
                hpo.d_wrap_lon180(line_g_d.unwrapped_lon_rad_at(hpo._HALF_PI) * hpo._RAD2DEG)
            )
            psi_45_d = hpo.psi_from_lat_deg(ell_d, D(45))
            dpsi_t = float(psi_t_d - psi_45_d)
            polar_clear_m = delta * 111319.5
            s_min_polar = float(s_t_d) - max(0.25 * polar_clear_m, 1e-6)

            # 4 Earth-scale rhumb configurations ALL genuinely crossing at the polar spike:
            lon_r_35 = math.remainder(
                lon_t_deg - math.degrees(dpsi_t * math.tan(math.radians(35.0))), 360.0
            )
            lon_r_70 = math.remainder(
                lon_t_deg - math.degrees(dpsi_t * math.tan(math.radians(70.0))), 360.0
            )
            rhumb_configs: list[tuple[str, float, float, float, float | None]] = [
                ("oblique_35_from_45N", 45.0, lon_r_35, 35.0, s_min_polar),
                ("oblique_70_from_45N", 45.0, lon_r_70, 70.0, s_min_polar),
                (
                    "parallel_at_cap_90E_away",
                    90.0 - 1.2 * delta,
                    math.remainder(lon_v_deg - 90.0, 360.0),
                    90.0,
                    None,
                ),
                ("meridian_from_45N", 45.0, lon_v_deg, 0.0, None),
            ]
            for rname, lr, lor, azr, s_min_opt in rhumb_configs:
                if s_min_opt is not None:
                    oracle_h = hpo.oracle_geodesic_rhumb_next(
                        ell_d, lat_g0, lon_g0, az_g_deg, lr, lor, azr, s_min_opt
                    )
                else:
                    oracle_h = hpo.oracle_geodesic_rhumb_unbounded_near(
                        ell_d, lat_g0, lon_g0, az_g_deg, lr, lor, azr
                    )
                for be in backends:
                    if s_min_opt is not None:
                        la, lo, sg, sr = _dromic_next(
                            be, lat_g0, lon_g0, az_g_deg, lr, lor, azr, s_min_opt, a=a, f=f
                        )
                    else:
                        la, lo, sg, sr = _dromic_unbounded(
                            be, lat_g0, lon_g0, az_g_deg, lr, lor, azr, a=a, f=f
                        )
                    if oracle_h is None:
                        err = {
                            "pos_err_nanometers": 0.0 if math.isnan(la) else math.inf,
                            "s_geod_err_nanometers": 0.0 if math.isnan(sg) else math.inf,
                            "s_rhumb_err_nanometers": 0.0 if math.isnan(sr) else math.inf,
                        }
                        cgap_nm = 0.0
                        hit_polar_dist_m = math.nan
                        ok = math.isnan(la)
                    else:
                        err = _eval_hit_error_nm(ell_d, la, lo, sg, sr, oracle_h)
                        cgap_nm = _eval_orthogonal_curve_residual_nm(
                            ell_d, line_g_d, lr, lor, azr, la, lo, sg, sr
                        )["curve_cross_gap_nanometers"]
                        hit_polar_dist_m = float(
                            hpo.meridian_arc_from_deg(ell_d, oracle_h.lat_deg, D(90))
                        )
                        ok = not math.isnan(la) and hit_polar_dist_m <= max(
                            5.0 * polar_clear_m, 1.0
                        )
                    rec = {
                        "kind": "near_polar_earth_scale",
                        "query_mode": "next" if s_min_opt is not None else "unbounded",
                        "ellipsoid": ename,
                        "backend": be,
                        "delta_deg": delta,
                        "polar_clearance_m": polar_clear_m,
                        "hit_polar_dist_m": hit_polar_dist_m,
                        "rhumb_case": rname,
                        "s_geod_km": abs(sg) / 1e3 if math.isfinite(sg) else math.nan,
                        "s_rhumb_km": abs(sr) / 1e3 if math.isfinite(sr) else math.nan,
                        "curve_cross_gap_nanometers": cgap_nm,
                        "count_match": ok,
                        **err,
                    }
                    records.append(rec)
                    if not ok or cgap_nm > 15.0:
                        anomalies.append(rec)

        # Exact meridian geodesic segments (including over-the-pole)
        merid_seg_cases = [
            ("exact_meridian_north", 30.0, 15.0, 89.999999, 15.0, 45.0, 0.0, 88.0, 40.0),
            ("exact_meridian_over_pole", 60.0, 15.0, 60.0, -165.0, 72.0, 0.0, 87.0, 35.0),
        ]
        for mname, lg1, lo1, lg2, lo2, lr1, lor1, lr2, lor2 in merid_seg_cases:
            az_g, _, s_g = geod_np.geodesic_inverse_ellipsoid_scalar_math(lg1, lo1, lg2, lo2, a, f)
            ohits = hpo.oracle_geodesic_rhumb_segment_intersections(
                ell_d,
                lg1,
                lo1,
                lg2,
                lo2,
                lr1,
                lor1,
                lr2,
                lor2,
                geod_azi1_guess=az_g,
                geod_s12_guess=s_g,
            )
            for be in backends:
                shits = _dromic_seg_hits(be, lg1, lo1, lg2, lo2, lr1, lor1, lr2, lor2, a=a, f=f)
                comp = _match_hits_to_oracle(ell_d, shits, ohits)
                rec = {
                    "kind": "exact_meridian_segment",
                    "ellipsoid": ename,
                    "backend": be,
                    "delta_deg": 0.0,
                    "rhumb_case": mname,
                    "curve_cross_gap_nanometers": comp["max_pos_err_nanometers"],
                    "pos_err_nanometers": comp["max_pos_err_nanometers"],
                    "s_geod_err_nanometers": comp["max_s_geod_err_nanometers"],
                    "s_rhumb_err_nanometers": comp["max_s_rhumb_err_nanometers"],
                    **comp,
                }
                records.append(rec)
                if not comp["count_match"] or comp["max_pos_err_nanometers"] > 15.0:
                    anomalies.append(rec)

    finite_gaps = [
        r["curve_cross_gap_nanometers"]
        for r in records
        if math.isfinite(r["curve_cross_gap_nanometers"])
    ]
    finite_pos = [
        r["pos_err_nanometers"] for r in records if math.isfinite(r["pos_err_nanometers"])
    ]
    print(
        f"  Exp 3 ({len(records)} evals): max curve gap={max(finite_gaps):.3f} nm, "
        f"max pos err={max(finite_pos):.3f} nm, anomalies={len(anomalies)}"
    )
    return {
        "records": records,
        "max_curve_gap_nanometers": max(finite_gaps),
        "max_pos_err_nanometers": max(finite_pos),
        "anomalies": anomalies,
    }


# ---------------------------------------------------------------------------
# Time Measurement
# ---------------------------------------------------------------------------


def _bench_best_s(fn: Callable[[], Any], reps: int, *, warmup: bool = True) -> float:
    """Shortest time of repeated calls, which other processes disturb the least."""
    if warmup:
        fn()
    times: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


def _bench_in_turns_s(fns: Sequence[Callable[[], Any]], reps: int) -> list[float]:
    """Shortest times of functions that take turns, after one call of each.

    A change of the processor speed during the measurement then affects all of them alike.
    """
    for fn in fns:
        fn()
    best = [math.inf] * len(fns)
    for _ in range(reps):
        for i, fn in enumerate(fns):
            t0 = time.perf_counter()
            fn()
            best[i] = min(best[i], time.perf_counter() - t0)
    return best


def _shortest(runs: Sequence[Any], key: str = "") -> Any:
    """Merges the results of several rounds: the shortest times, and the rest from the first one."""
    first = runs[0]
    if isinstance(first, dict):
        return {
            k: min(r[k] for r in runs)
            if first[k] is not None
            and (key == "ns_per_pair" or k.endswith(("_ms", "_us", "us_per_pair")))
            else _shortest([r[k] for r in runs], k)
            for k in first
        }
    if isinstance(first, list):
        return [_shortest(rows, key) for rows in zip(*runs, strict=True)]
    return first


def _add_rates(exp5: dict[str, Any]) -> None:
    """Derives rates and quotients from the times of Experiment 5."""
    for workload in ("unbounded", "segment_global_random", "segment_high_hit_50pct"):
        for row in exp5[workload]:
            row["rust_1t_m_per_s"] = (row["n"] / (row["rust_1t_ms"] * 1e-3)) / 1e6
            row["rust_mt_m_per_s"] = (row["n"] / (row["rust_mt_ms"] * 1e-3)) / 1e6
            row["mt_scaling"] = row["rust_1t_ms"] / row["rust_mt_ms"]
            row["rust_1t_vs_python_1t"] = row["python_scalar_1t_ms"] / row["rust_1t_ms"]
    exp5["pyproj_brent64_vs_rust_1t"] = (
        exp5["pyproj_brent64_us_per_pair"] / exp5["compiled_beside_brent64_us_per_pair"]
    )


# ---------------------------------------------------------------------------
# Experiment 4: Tightly Wound Spirals (First-Integer Rule vs Complete Enumeration)
# ---------------------------------------------------------------------------

_SPIRAL_BATCH = 2_000


def _spiral_times_us(
    be: Literal["rust", "numpy"], spirals: Sequence[tuple[float, ...]]
) -> list[float]:
    """Time per pair of single-threaded batches of each spiral at random longitudes."""
    n, rounds = (_SPIRAL_BATCH, 101) if be == "rust" else (100, 9)
    shift = np.random.default_rng(20261223).uniform(-180.0, 180.0, n)
    ones = np.ones(n)
    batches = [
        partial(
            dromic.geodesic_rhumb_intersect,
            lat_g * ones,
            lon_g + shift,
            azi_g * ones,
            lat_r * ones,
            lon_r + shift,
            azi_r * ones,
            threads=1,
        )
        for lat_g, lon_g, azi_g, lat_r, lon_r, azi_r in spirals
    ]
    with dromic.geodesic_backend(be):
        return [t * 1e6 / n for t in _bench_in_turns_s(batches, rounds)]


def _enumerate_search_window(
    lat_g: float,
    lon_g: float,
    azi_g: float,
    lat_r: float,
    lon_r: float,
    azi_r: float,
    j_best: float,
    s_r_min: float,
) -> dict[str, Any]:
    """Compiled enumeration of all crossings with ``|s_g| <= J_best - s_r_min``.

    Theorem 5(b) restricts the search for a better crossing to this window. The smallest cost of
    all its crossings has to agree with the First-Integer Rule.
    """
    reach = j_best - s_r_min

    def enumerate_all(cap: int) -> tuple[Any, ...]:
        return dromic.geodesic_rhumb_intersections_within(
            lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, reach, s_geod_min=-reach, max_hits=cap
        )

    cap = 8_000_000
    with dromic.geodesic_backend("rust"):
        _la, _lo, s_g, s_r = enumerate_all(cap)
        n = len(s_g)
        if not 0 < n < cap:
            raise RuntimeError(f"incomplete enumeration: {n} crossings")
        # Timed with room for one more crossing, so that unused memory does not count
        dt_us = _bench_best_s(partial(enumerate_all, n + 1), 25 if n < 50_000 else 5) * 1e6
    return {
        "n_crossings_window": n,
        "enumeration_us": dt_us,
        "enumeration_best_j_m": float(np.min(np.abs(s_g) + np.abs(s_r))),
    }


def run_exp4_spirals() -> dict[str, Any]:
    print("\n=== Exp 4: Tightly Wound Spirals (4 geometries) ===")
    ell_wgs = hpo.WGS84_DECIMAL
    eps_main = [1e0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5]
    eps_tight = [1e-6, 1e-7]
    records: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []

    # 1. Primary WGS84 out-of-band sweep (1e0..1e-5) with complete enumeration as a check
    lg, log, azg, lr, lor = 0.0, 0.0, 70.0, 25.0, 10.0
    # Meridian distance from the start of the loxodrome to the latitude band of the geodesic
    lat_vertex = math.degrees(math.atan(1.0 / ((1.0 - _WGS84_F) * math.tan(math.radians(azg)))))
    band_gap_m = pyproj.Geod(a=_WGS84_A, f=_WGS84_F).inv(0.0, lat_vertex, 0.0, lr)[2]
    spirals = [(lg, log, azg, lr, lor, 90.0 + eps) for eps in (*eps_main, *eps_tight)]
    us_per_pair = {
        "rust": dict(zip((*eps_main, *eps_tight), _spiral_times_us("rust", spirals), strict=True)),
        "numpy": dict(
            zip(eps_main, _spiral_times_us("numpy", spirals[: len(eps_main)]), strict=True)
        ),
    }
    for eps in eps_main:
        azr = 90.0 + eps
        oracle_h = hpo.oracle_geodesic_rhumb_unbounded_near(
            ell_wgs, lg, log, azg, lr, lor, azr, sheet_window=3
        )
        if oracle_h is None:
            raise RuntimeError(f"Oracle returned None on spiral eps={eps}")

        results_be: dict[str, dict[str, Any]] = {}
        line_d = hpo.DecimalGeodesicLine.from_start(ell_wgs, lg, log, azg)
        for be in ("rust", "numpy"):
            la, lo, sg, sr = _dromic_unbounded(be, lg, log, azg, lr, lor, azr)
            err = _eval_hit_error_nm(ell_wgs, la, lo, sg, sr, oracle_h)
            oracle_cost = float(abs(oracle_h.s_geod) + abs(oracle_h.s_rhumb))
            solver_cost = abs(sg) + abs(sr)
            cost_diff_m = solver_cost - oracle_cost
            sr_ulp = math.ulp(float(abs(oracle_h.s_rhumb)))
            sr_err_ulps = (err["s_rhumb_err_nanometers"] * 1e-9) / sr_ulp
            sig_hit = line_d.sigma_for_arc_length(D.from_float(sg))
            lon_hit_u = line_d.unwrapped_lon_rad_at(sig_hit)
            perp_nm = (
                float(
                    hpo.oracle_perp_rhumb_error_m(
                        ell_wgs, lr, lor, azr, oracle_h.sheet_k, la, lon_hit_u
                    )
                )
                * 1e9
            )
            results_be[be] = {
                "us_per_pair": us_per_pair[be][eps],
                "s_geod_m": sg,
                "s_rhumb_m": sr,
                "cost_diff_m": cost_diff_m,
                "s_rhumb_err_ulps": sr_err_ulps,
                "perp_rhumb_err_nanometers": perp_nm,
                "optimal": abs(cost_diff_m) <= max(1e-3, 4.0 * math.ulp(oracle_cost)),
                **err,
            }
            if not results_be[be]["optimal"] or perp_nm > 15.0:
                anomalies.append(
                    {"regime": "out_of_band_wgs84", "eps": eps, "be": be, **results_be[be]}
                )

        # All crossings in the search window of Theorem 5(b), as a check and as a comparison
        j_rust = abs(results_be["rust"]["s_geod_m"]) + abs(results_be["rust"]["s_rhumb_m"])
        s_r_min = band_gap_m / math.sin(math.radians(azr - 90.0))
        window = _enumerate_search_window(lg, log, azg, lr, lor, azr, j_rust, s_r_min)
        j_tol = max(1e-6, 4.0 * math.ulp(j_rust))
        window["agrees_with_rule"] = abs(window["enumeration_best_j_m"] - j_rust) <= j_tol
        if not window["agrees_with_rule"]:
            anomalies.append({"regime": "out_of_band_wgs84", "eps": eps, **window})
        rec = {
            "regime": "out_of_band_wgs84",
            "ellipsoid": "WGS84",
            "eps_deg": eps,
            "azi_r_deg": azr,
            "oracle_sheet_k": oracle_h.sheet_k,
            "oracle_s_rhumb_km": float(oracle_h.s_rhumb) / 1e3,
            **window,
            "rust": results_be["rust"],
            "numpy": results_be["numpy"],
        }
        records.append(rec)
        ratio = window["enumeration_us"] / results_be["rust"]["us_per_pair"]
        print(
            f"  WGS84 out-of-band eps={eps:<7g} k*={oracle_h.sheet_k:<8d} "
            f"rust={results_be['rust']['us_per_pair']:5.2f}us "
            f"numpy={results_be['numpy']['us_per_pair']:6.1f}us "
            f"perp={results_be['rust']['perp_rhumb_err_nanometers']:4.2f}nm "
            f"enumeration of {window['n_crossings_window']:7d} crossings: "
            f"{window['enumeration_us']:9.1f}us ({ratio:7.1f}x), "
            f"agrees={window['agrees_with_rule']}"
        )

    # 2. Ultra-tight 1e-6 & 1e-7 deg spirals (k* up to -8.5M) testing 106-bit sheet_shift_hilo
    for eps in eps_tight:
        azr = 90.0 + eps
        oracle_h = hpo.oracle_geodesic_rhumb_unbounded_near(
            ell_wgs, lg, log, azg, lr, lor, azr, sheet_window=3
        )
        assert oracle_h is not None
        line_d = hpo.DecimalGeodesicLine.from_start(ell_wgs, lg, log, azg)
        la, lo, sg, sr = _dromic_unbounded("rust", lg, log, azg, lr, lor, azr)
        err = _eval_hit_error_nm(ell_wgs, la, lo, sg, sr, oracle_h)
        sig_hit = line_d.sigma_for_arc_length(D.from_float(sg))
        perp_nm = (
            float(
                hpo.oracle_perp_rhumb_error_m(
                    ell_wgs,
                    lr,
                    lor,
                    azr,
                    oracle_h.sheet_k,
                    la,
                    line_d.unwrapped_lon_rad_at(sig_hit),
                )
            )
            * 1e9
        )
        # Compute plain non-compensated 2*pi*k error for honest Remark 2 reference!
        plain_dlam_err = abs(hpo._TWO_PI - D.from_float(math.tau)) * abs(D(oracle_h.sheet_k))
        plain_lon_err_m = float(plain_dlam_err) * _WGS84_A * math.cos(math.radians(la))
        plain_perp_err_nm = plain_lon_err_m * abs(math.cos(math.radians(azr))) * 1e9
        oc_ut = float(abs(oracle_h.s_geod) + abs(oracle_h.s_rhumb))
        cost_diff_ut = (abs(sg) + abs(sr)) - oc_ut
        opt_ut = abs(cost_diff_ut) <= max(1e-3, 4.0 * math.ulp(oc_ut))
        ut_rec = {
            "regime": "ultra_tight_106bit_check",
            "ellipsoid": "WGS84",
            "eps_deg": eps,
            "azi_r_deg": azr,
            "oracle_sheet_k": oracle_h.sheet_k,
            "oracle_s_rhumb_km": float(oracle_h.s_rhumb) / 1e3,
            "rust_us_per_pair": us_per_pair["rust"][eps],
            "rust_perp_rhumb_err_nanometers": perp_nm,
            "plain_f64_lon_err_mm": plain_lon_err_m * 1e3,
            "plain_f64_perp_err_nanometers": plain_perp_err_nm,
            "cost_diff_m": cost_diff_ut,
            "optimal": opt_ut,
            "s_rhumb_err_ulps": (err["s_rhumb_err_nanometers"] * 1e-9)
            / math.ulp(float(abs(oracle_h.s_rhumb))),
        }
        records.append(ut_rec)
        if not opt_ut or perp_nm > 15.0:
            anomalies.append(ut_rec)
        print(
            f"  WGS84 ultra-tight eps={eps:<7g} k*={oracle_h.sheet_k:<10d} "
            f"rust={ut_rec['rust_us_per_pair']:5.2f}us "
            f"106-bit perp={perp_nm:.2f}nm (plain f64 would be {plain_perp_err_nm:.2f}nm perp / "
            f"{plain_lon_err_m * 1e3:.2f}mm lon)"
        )

    # 3. Additional diverse geometries: in-band antimeridian (k* != 0!), Oblate +0.01, Prolate -0.01
    extra_geoms: list[
        tuple[str, str, float, float, bool, float, float, float, float, float, float]
    ] = [
        (
            "in_band_antimeridian",
            "WGS84",
            _WGS84_A,
            _WGS84_F,
            True,
            0.0,
            175.0,
            45.0,
            30.0,
            -170.0,
            89.999,
        ),
        (
            "in_band_antimeridian",
            "WGS84",
            _WGS84_A,
            _WGS84_F,
            True,
            0.0,
            175.0,
            45.0,
            30.0,
            -170.0,
            89.99999,
        ),
        (
            "out_of_band_oblate",
            "Oblate+0.01",
            6378137.0,
            0.01,
            False,
            0.0,
            0.0,
            70.0,
            25.0,
            10.0,
            90.001,
        ),
        (
            "out_of_band_oblate",
            "Oblate+0.01",
            6378137.0,
            0.01,
            False,
            0.0,
            0.0,
            70.0,
            25.0,
            10.0,
            90.0001,
        ),
        (
            "out_of_band_prolate",
            "Prolate-0.01",
            6378137.0,
            -0.01,
            False,
            0.0,
            0.0,
            70.0,
            25.0,
            10.0,
            90.001,
        ),
        (
            "out_of_band_prolate",
            "Prolate-0.01",
            6378137.0,
            -0.01,
            False,
            0.0,
            0.0,
            70.0,
            25.0,
            10.0,
            90.0001,
        ),
    ]
    for rname, ename, a_e, f_e, has_rs, xlg, xlog, xazg, xlr, xlor, xazr in extra_geoms:
        ell_e = hpo.DecimalEllipsoid.from_af(a_e, f_e)
        oh = hpo.oracle_geodesic_rhumb_unbounded_near(
            ell_e, xlg, xlog, xazg, xlr, xlor, xazr, sheet_window=3
        )
        assert oh is not None
        be = "rust" if has_rs else "numpy"
        la, lo, sg, sr = _dromic_unbounded(be, xlg, xlog, xazg, xlr, xlor, xazr, a=a_e, f=f_e)
        line_e = hpo.DecimalGeodesicLine.from_start(ell_e, xlg, xlog, xazg)
        sig_h = line_e.sigma_for_arc_length(D.from_float(sg))
        perp_nm = (
            float(
                hpo.oracle_perp_rhumb_error_m(
                    ell_e, xlr, xlor, xazr, oh.sheet_k, la, line_e.unwrapped_lon_rad_at(sig_h)
                )
            )
            * 1e9
        )
        oc = float(abs(oh.s_geod) + abs(oh.s_rhumb))
        opt = abs((abs(sg) + abs(sr)) - oc) <= max(1e-3, 4.0 * math.ulp(oc))
        records.append(
            {
                "regime": rname,
                "ellipsoid": ename,
                "azi_r_deg": xazr,
                "oracle_sheet_k": oh.sheet_k,
                "oracle_s_rhumb_km": float(oh.s_rhumb) / 1e3,
                "backend": be,
                "perp_rhumb_err_nanometers": perp_nm,
                "optimal": opt,
            }
        )
        if not opt or perp_nm > 15.0:
            anomalies.append(records[-1])

    print(f"  Exp 4 total spiral cases: {len(records)}, anomalies: {len(anomalies)}")
    return {"records": records, "anomalies": anomalies}


# ---------------------------------------------------------------------------
# Experiment 5: Verified Throughput Scaling (Unbounded, Global Seg, ~50%-Hit Seg)
# ---------------------------------------------------------------------------


def run_exp5_throughput() -> dict[str, Any]:
    print("\n=== Exp 5: Verified Batch Throughput Scaling (N = 1 .. 100,000) ===")
    rng = np.random.default_rng(20261213)
    n_max = 100_000
    lat_g = rng.uniform(-75.0, 75.0, n_max)
    lon_g = rng.uniform(-180.0, 180.0, n_max)
    azi_g = rng.uniform(0.0, 360.0, n_max)
    lat_r = rng.uniform(-75.0, 75.0, n_max)
    lon_r = rng.uniform(-180.0, 180.0, n_max)
    azi_r = rng.uniform(0.0, 360.0, n_max)

    # Global random segments (~0.55% hit rate, matches Exp 1A verified array!)
    lg2 = np.clip(lat_g + rng.uniform(-25.0, 25.0, n_max), -85.0, 85.0)
    lo2 = ((lon_g + rng.uniform(-35.0, 35.0, n_max) + 180.0) % 360.0) - 180.0
    lr2 = np.clip(lat_r + rng.uniform(-25.0, 25.0, n_max), -85.0, 85.0)
    lor2 = ((lon_r + rng.uniform(-35.0, 35.0, n_max) + 180.0) % 360.0) - 180.0

    # High-hit-rate overlapping regional segments (~50% intersecting!)
    rng_h = np.random.default_rng(20261215)
    c_lat = rng_h.uniform(-60.0, 60.0, n_max)
    c_lon = rng_h.uniform(-170.0, 170.0, n_max)
    h_lg1 = c_lat - rng_h.uniform(5.0, 20.0, n_max)
    h_lo1 = c_lon - rng_h.uniform(5.0, 25.0, n_max)
    h_lg2 = c_lat + rng_h.uniform(5.0, 20.0, n_max)
    h_lo2 = c_lon + rng_h.uniform(5.0, 25.0, n_max)
    # Half cross (X-shape), half shifted disjoint
    is_cross = rng_h.random(n_max) < 0.5
    shift_lat = np.where(is_cross, 0.0, 35.0)
    h_lr1 = np.clip(c_lat + rng_h.uniform(5.0, 20.0, n_max) + shift_lat, -85.0, 85.0)
    h_lor1 = c_lon - rng_h.uniform(5.0, 25.0, n_max)
    h_lr2 = np.clip(c_lat - rng_h.uniform(5.0, 20.0, n_max) + shift_lat, -85.0, 85.0)
    h_lor2 = c_lon + rng_h.uniform(5.0, 25.0, n_max)

    # Verify hit fraction + zero residual failures on high-hit-rate 100k workload too!
    with dromic.geodesic_backend("rust"):
        hl, _hlo, _hsg, _hsr = dromic.geodesic_rhumb_segment_intersect(
            h_lg1, h_lo1, h_lg2, h_lo2, h_lr1, h_lor1, h_lr2, h_lor2
        )
    high_hit_frac = float(np.mean(np.isfinite(hl)))

    sizes = [1, 10, 100, 1_000, 10_000, 100_000]
    unb_rows: list[dict[str, Any]] = []
    seg_global_rows: list[dict[str, Any]] = []
    seg_highhit_rows: list[dict[str, Any]] = []

    for n in sizes:
        reps_rust = 101 if n <= 10 else (25 if n <= 10_000 else 9)
        reps_py = 25 if n <= 10 else (9 if n <= 100 else (3 if n <= 10_000 else 1))

        # 1. Unbounded (100% hit rate)
        row_u: dict[str, Any] = {"n": n, "hit_fraction": 1.0}
        if n == 1:
            args_u = (
                float(lat_g[0]),
                float(lon_g[0]),
                float(azi_g[0]),
                float(lat_r[0]),
                float(lon_r[0]),
                float(azi_r[0]),
            )
            fn_u1 = partial(dromic.geodesic_rhumb_intersect_scalar, *args_u)
            with dromic.geodesic_backend("rust"):
                t_r1 = _bench_best_s(fn_u1, reps_rust)
            with dromic.geodesic_backend("numpy"):
                t_p1 = _bench_best_s(fn_u1, reps_py)
            row_u.update(
                {
                    "rust_1t_ms": t_r1 * 1e3,
                    "rust_mt_ms": t_r1 * 1e3,
                    "python_scalar_1t_ms": t_p1 * 1e3,
                }
            )
        else:
            la_g, ln_g, az_g = lat_g[:n], lon_g[:n], azi_g[:n]
            la_r, ln_r, az_r = lat_r[:n], lon_r[:n], azi_r[:n]
            fn_u_1t = partial(
                dromic.geodesic_rhumb_intersect, la_g, ln_g, az_g, la_r, ln_r, az_r, threads=1
            )
            fn_u_mt = partial(dromic.geodesic_rhumb_intersect, la_g, ln_g, az_g, la_r, ln_r, az_r)
            with dromic.geodesic_backend("rust"):
                t_r1, t_rmt = _bench_in_turns_s((fn_u_1t, fn_u_mt), reps_rust)
            with dromic.geodesic_backend("numpy"):
                t_p1 = _bench_best_s(fn_u_1t, reps_py, warmup=(n <= 10_000))
            row_u.update(
                {
                    "rust_1t_ms": t_r1 * 1e3,
                    "rust_mt_ms": t_rmt * 1e3,
                    "python_scalar_1t_ms": t_p1 * 1e3,
                }
            )
        unb_rows.append(row_u)

        # 2. Global segments (~0.55% hit rate) & High-hit segments (~50% hit rate)
        for rows_out, arrays, hfrac in [
            (seg_global_rows, (lat_g, lon_g, lg2, lo2, lat_r, lon_r, lr2, lor2), 0.00545),
            (
                seg_highhit_rows,
                (h_lg1, h_lo1, h_lg2, h_lo2, h_lr1, h_lor1, h_lr2, h_lor2),
                high_hit_frac,
            ),
        ]:
            row_s: dict[str, Any] = {"n": n, "hit_fraction": hfrac}
            if n == 1:
                args_s = tuple(float(a[0]) for a in arrays)
                fn_s1 = partial(dromic.geodesic_rhumb_segment_intersect_scalar, *args_s)
                with dromic.geodesic_backend("rust"):
                    t_r1 = _bench_best_s(fn_s1, reps_rust)
                with dromic.geodesic_backend("numpy"):
                    t_p1 = _bench_best_s(fn_s1, reps_py)
                row_s.update(
                    {
                        "rust_1t_ms": t_r1 * 1e3,
                        "rust_mt_ms": t_r1 * 1e3,
                        "python_scalar_1t_ms": t_p1 * 1e3,
                    }
                )
            else:
                s_args = tuple(a[:n] for a in arrays)
                fn_s_1t = partial(dromic.geodesic_rhumb_segment_intersect, *s_args, threads=1)
                fn_s_mt = partial(dromic.geodesic_rhumb_segment_intersect, *s_args)
                with dromic.geodesic_backend("rust"):
                    t_r1, t_rmt = _bench_in_turns_s((fn_s_1t, fn_s_mt), reps_rust)
                with dromic.geodesic_backend("numpy"):
                    t_p1 = _bench_best_s(fn_s_1t, reps_py, warmup=(n <= 10_000))
                row_s.update(
                    {
                        "rust_1t_ms": t_r1 * 1e3,
                        "rust_mt_ms": t_rmt * 1e3,
                        "python_scalar_1t_ms": t_p1 * 1e3,
                    }
                )
            rows_out.append(row_s)

        print(
            f"  N={n:7d} | unb: 1T={row_u['rust_1t_ms']:6.2f}ms MT={row_u['rust_mt_ms']:5.2f}ms | "
            f"seg(50%): 1T={seg_highhit_rows[-1]['rust_1t_ms']:6.2f}ms "
            f"MT={seg_highhit_rows[-1]['rust_mt_ms']:5.2f}ms | "
            f"seg(0.5%): MT={seg_global_rows[-1]['rust_mt_ms']:5.2f}ms | "
            f"Python: {row_u['python_scalar_1t_ms']:.1f}, "
            f"{seg_highhit_rows[-1]['python_scalar_1t_ms']:.1f}, "
            f"{seg_global_rows[-1]['python_scalar_1t_ms']:.1f}ms",
            flush=True,
        )

    # Overlapping segments of all lengths (the same pattern, made smaller around its center), and
    # geodesics that end within 1.5 degrees of the antipode of their start
    centers = (c_lat, c_lon) * 4
    overlapping = (h_lg1, h_lo1, h_lg2, h_lo2, h_lr1, h_lor1, h_lr2, h_lor2)
    workloads: list[tuple[str, tuple[Any, ...]]] = [
        (
            "overlapping",
            tuple(c + scale * (end - c) for c, end in zip(centers, overlapping, strict=True)),
        )
        for scale in (1.0, 1e-2, 1e-4, 1e-6)
    ]
    end = rng_h.uniform(-1.5, 1.5, (4, n_max))
    workloads.append(
        (
            "nearly antipodal",
            (
                c_lat,
                c_lon,
                -c_lat + end[0],
                c_lon + 180.0 + end[1],
                c_lat + 2.0 * end[2],
                c_lon + rng_h.uniform(-20.0, -2.0, n_max),
                c_lat + 2.0 * end[3],
                c_lon + rng_h.uniform(30.0, 100.0, n_max),
            ),
        )
    )
    # Beyond the flattening 1/290 the solver computes the geodesic between two points by Karney's
    # method, which compares both methods for the same queries
    flattenings = {"samples": 1.0 / 291.0, "karney": 1.0 / 289.0}
    length_rows: list[dict[str, Any]] = []
    for kind, ends in workloads:
        solvers = [
            partial(dromic.geodesic_rhumb_segment_intersect, *ends, threads=1),
            *(
                partial(
                    dromic.Ellipsoid(_WGS84_A, f).geodesic_rhumb_segment_intersect,
                    *ends,
                    threads=1,
                )
                for f in flattenings.values()
            ),
        ]
        with dromic.geodesic_backend("rust"):
            found = solvers[0]()[0]
            times = _bench_in_turns_s(solvers, 9)
            lengths = dromic.geodesic_distance(*ends[:4])
        length_rows.append(
            {
                "kind": kind,
                "median_length_m": float(np.median(lengths)),
                "hit_fraction": float(np.mean(np.isfinite(found))),
                "rust_1t_us_per_pair": times[0] / n_max * 1e6,
                **{
                    f"{name}_us_per_pair": t / n_max * 1e6
                    for name, t in zip(flattenings, times[1:], strict=True)
                },
            }
        )
        row = length_rows[-1]
        print(
            f"  Segments, {kind:16s} (geodesic {row['median_length_m']:12.3f} m, "
            f"{100 * row['hit_fraction']:.0f} % hits): {row['rust_1t_us_per_pair']:.3f} us per pair"
            f" | f = 1/291, by samples: {row['samples_us_per_pair']:.3f}"
            f" | f = 1/289, by Karney's method: {row['karney_us_per_pair']:.3f}"
        )

    # Also time independent pyproj.Geod + Brent reference on N=200 high-hit segments
    n_ref = 200
    pairs = [tuple(float(a[i]) for a in overlapping) for i in range(n_ref)]

    def reference() -> None:
        for pair in pairs:
            dt.partition_free_segment_intersections(_WGS84_A, _WGS84_F, *pair, n_samples=64)

    compiled = partial(dromic.geodesic_rhumb_segment_intersect, *overlapping, threads=1)
    with dromic.geodesic_backend("rust"):
        t_ref, t_compiled = _bench_in_turns_s((reference, compiled), 9)
    pyproj_brent_us_per_pair = t_ref * 1e6 / n_ref
    print(
        f"  Independent pyproj.Geod + 64-bin Brent baseline: {pyproj_brent_us_per_pair:.1f} us/pair"
    )

    exp5 = {
        "unbounded": unb_rows,
        "segment_global_random": seg_global_rows,
        "segment_high_hit_50pct": seg_highhit_rows,
        "segment_by_length": length_rows,
        "inverse_times": _times_of_inverse(n_max),
        "pyproj_brent64_us_per_pair": pyproj_brent_us_per_pair,
        "compiled_beside_brent64_us_per_pair": t_compiled * 1e6 / n_max,
    }
    _add_rates(exp5)
    return exp5


def _times_of_inverse(n: int) -> list[dict[str, Any]]:
    """Times in nanoseconds for the geodesic between two points, with one thread.

    ``dromic`` uses one or two geodesics on WGS84. Beyond the flattening 1/290 it uses Karney's
    method, also in vectorized form. This form passes geodesics of less than about 640 m, and most
    of those next to the antipode, to scalar code, so its times belong to vector code only for the
    other kinds. GeographicLib is the reference implementation of the method.
    """
    beyond = dromic.Ellipsoid(_WGS84_A, 1.0 / 289.0)
    reference = pyproj.Geod(ellps="WGS84")
    lengths_m = (1e2, 1e3, 1e4, 1e5, 1e6, 1e7)
    rows: list[dict[str, Any]] = []
    for kind in ("anywhere", *lengths_m, "nearly antipodal"):
        rng = np.random.default_rng(20261223)
        if isinstance(kind, str):
            pair = point_pairs(rng, n, kind)
        else:
            start = np.degrees(np.arcsin(rng.uniform(-0.98, 0.98, n))), rng.uniform(-180, 180, n)
            pair = (*start, *dromic.geodesic_direct(*start, rng.uniform(0, 360, n), kind)[:2])
        lat1, lon1, lat2, lon2 = pair
        solvers = {
            "distance_samples": partial(dromic.geodesic_distance, *pair, threads=1),
            "distance_karney": partial(beyond.geodesic_distance, *pair, threads=1),
            "inverse_samples": partial(dromic.geodesic_inverse, *pair, threads=1),
            "inverse_karney": partial(beyond.geodesic_inverse, *pair, threads=1),
            "inverse_geographiclib": partial(reference.inv, lon1, lat1, lon2, lat2),
        }
        with dromic.geodesic_backend("rust"):
            times = _bench_in_turns_s(tuple(solvers.values()), 9)
        row = {name: t / n * 1e9 for name, t in zip(solvers, times, strict=True)}
        length = {} if isinstance(kind, str) else {"length_m": kind}
        points = kind if isinstance(kind, str) else "at one distance"
        in_vectors = kind not in (1e2, "nearly antipodal")
        rows.append(
            {"points": points, **length, "pairs": n, "karney_in_vector_code": in_vectors}
            | {"ns_per_pair": row}
        )
        print(
            f"  Geodesic between two points, {kind!s:16s}: "
            + " | ".join(f"{name.replace('_', ' ')} {t:.1f} ns" for name, t in row.items())
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=1, help="rounds of the timing experiments")
    args = parser.parse_args()
    t_start = time.perf_counter()
    oracle_check = hpo.verify_oracle_self_consistency()
    print("Oracle self-consistency:", oracle_check)

    def timed(rounds: int) -> list[tuple[Any, ...]]:
        return [
            (run_exp4_spirals(), run_exp5_throughput(), dt.ladder_times()) for _ in range(rounds)
        ]

    # Rounds of the timing experiments before, between, and after the other experiments
    runs = timed(1)
    exp1 = run_exp1_completeness()
    runs += timed((args.rounds - 1) // 2)
    exp2 = run_exp2_tangency()
    exp3 = run_exp3_near_polar()
    runs += timed(args.rounds // 2)
    exp4, exp5, ladder = (_shortest(each) for each in zip(*runs, strict=True))
    _add_rates(exp5)
    rungs = exp1["adversarial_suite"]["tight_spiral_next_within"]["ladder_rows"]
    for row, spent in zip(rungs, ladder, strict=True):
        row.update(spent)

    elapsed_s = time.perf_counter() - t_start
    machine = this_machine.description()
    results: dict[str, Any] = {
        "metadata": {
            "dromic_version": dromic.__version__,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "processor": machine["processor"],
            "vector_unit": machine["vector_unit"],
            "rust": machine["rust"],
            "cpu_count": os.cpu_count(),
            "physical_cores": machine["physical_cores"],
            "decimal_precision_digits": hpo._PREC,
            "timing_rounds": args.rounds,
            "total_elapsed_s": elapsed_s,
        },
        "oracle_self_consistency": oracle_check,
        "exp1_completeness": exp1,
        "exp2_tangency": exp2,
        "exp3_near_polar": exp3,
        "exp4_spirals": exp4,
        "exp5_throughput": exp5,
    }

    out_path = _REPO_ROOT / "paper" / "results.json"
    out_path.write_text(json.dumps(results, indent=2, allow_nan=True), encoding="utf-8")
    print(f"\nWrote {out_path} in {elapsed_s:.1f}s")
    total_anom = len(exp1["anomalies"]) + len(exp3["anomalies"]) + len(exp4["anomalies"])
    print(
        f"ANOMALY SUMMARY: exp1={len(exp1['anomalies'])}, exp3={len(exp3['anomalies'])}, "
        f"exp4={len(exp4['anomalies'])} (total={total_anom})"
    )


if __name__ == "__main__":
    main()
