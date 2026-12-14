"""Comprehensive 5-experiment empirical validation harness for the loxodrome-orthodrome paper.

Compares ``dromic`` (Rust ``dromic-core`` and pure-Python/NumPy) against the independent
80-digit Decimal Gauss-Legendre ODE oracle (``paper/high_precision_oracle.py``) and a
fair analytical-derivative Naive Newton baseline across:
  - Exp 1: Global & multi-root completeness (0, 1, 2, 3 roots) across 6 ellipsoids.
  - Exp 2: Tangency bifurcation (merging double roots) vs. Naive Newton baseline
           (both parallel tangency and oblique Clairaut tangency).
  - Exp 3: Near-polar sweep (``phi_max -> 90 - 1e-9 deg``, down to 111 micrometers from
           the North Pole) + exact meridian geodesics across oblate/prolate/WGS84.
  - Exp 4: Tightly-wound spirals (``89 deg`` to ``89.99999 deg``) — O(1) sheet selection
           vs. brute-force sheet scan, optimality of ``|s_g| + |s_r|``, and 80-digit accuracy.
  - Exp 5: Throughput scaling across ``N = 1 .. 100,000`` (Rust 1T/MT vs. NumPy 1T/8T).

Outputs structured JSON to ``paper/results.json`` and prints a full anomaly report flagging
EVERY case exceeding 15 nanometers, missing a root, or losing precision.
"""

from __future__ import annotations

import decimal
import json
import math
import os
import pathlib
import platform
import sys
import time
from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from paper import high_precision_oracle as hpo  # noqa: E402

import dromic  # noqa: E402
from dromic import _geodesic_numpy as geod_np  # noqa: E402
from dromic import _rhumb_geodesic_intersect as rgi  # noqa: E402

D = decimal.Decimal

_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563

_ELLIPSOIDS: list[tuple[str, float, float, bool]] = [
    ("WGS84", _WGS84_A, _WGS84_F, True),
    ("GRS80", 6378137.0, 1.0 / 298.257222101, False),
    ("Mars", 3396190.0, 1.0 / 169.8944472236118, False),
    ("Sphere", 6371008.8, 0.0, False),
    ("Oblate+0.01", 6378137.0, 0.01, False),
    ("Prolate-0.01", 6378137.0, -0.01, False),
]


# ---------------------------------------------------------------------------
# Helpers: hit comparison against 80-digit ODE oracle
# ---------------------------------------------------------------------------


def _eval_hit_error_nm(
    ell: hpo.DecimalEllipsoid,
    hit_lat: float,
    hit_lon: float,
    hit_sg: float,
    hit_sr: float,
    oracle: hpo.OracleHit,
) -> dict[str, float]:
    """Compute exact 80-digit surface error (nanometers) and arc-length errors."""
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
    """Exact 80-digit distance from `(hit_lat, hit_lon)` to geodesic(hit_sg) & rhumb(hit_sr)."""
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


def _match_hits_to_oracle(
    ell: hpo.DecimalEllipsoid,
    solver_hits: list[tuple[float, float, float, float]],
    oracle_hits: list[hpo.OracleHit],
) -> dict[str, Any]:
    """Match sorted solver hits against sorted 80-digit oracle hits and compute max errors."""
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
        # Still compute nearest-oracle errors for any hits found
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
# Fair Naive Newton Baseline (Analytical Derivative, NO Clairaut Partitioning)
# ---------------------------------------------------------------------------


def _psi_wgs84_f64(lat_deg: float) -> float:
    """Float64 WGS84 isometric latitude for the Naive Newton baseline."""
    e = math.sqrt(_WGS84_F * (2.0 - _WGS84_F))
    phi = math.radians(lat_deg)
    s = math.sin(phi)
    return math.asinh(math.tan(phi)) - e * math.atanh(e * s)


def naive_newton_segment_intersections(
    lat_g1: float,
    lon_g1: float,
    lat_g2: float,
    lon_g2: float,
    lat_r1: float,
    lon_r1: float,
    lat_r2: float,
    lon_r2: float,
    *,
    seeds_frac: tuple[float, ...] = (0.5,),
    max_iter: int = 50,
    tol_f: float = 1e-12,
) -> list[tuple[float, float, float, float]]:
    """Fair Naive Newton baseline: analytical dF/ds = sin(a_g - a_r)/(a*cos(beta)), no split."""
    with dromic.geodesic_backend("numpy"):
        line, s_g12 = dromic.GeodesicLine.from_inverse(lat_g1, lon_g1, lat_g2, lon_g2)
    azi_r_deg, s_r12 = dromic.rhumb_inverse_scalar(lat_r1, lon_r1, lat_r2, lon_r2)
    ar = math.radians(azi_r_deg)
    sin_ar = math.sin(ar)
    cos_ar = math.cos(ar)
    psi_r1 = _psi_wgs84_f64(lat_r1)

    def eval_f_df(s_g: float) -> tuple[float, float, float, float]:
        la, lo, az_g = line.position_scalar(s_g)
        psi_g = _psi_wgs84_f64(la)
        # Shortest wrapped longitude diff to rhumb origin
        dlon_deg = math.remainder(lo - lon_r1, 360.0)
        dlam = math.radians(dlon_deg)
        f_val = cos_ar * dlam - sin_ar * (psi_g - psi_r1)
        phi = math.radians(la)
        tan_b = (1.0 - _WGS84_F) * math.tan(phi)
        cos_b = 1.0 / math.hypot(1.0, tan_b)
        df_ds = math.sin(math.radians(az_g) - ar) / (_WGS84_A * cos_b)
        return f_val, df_ds, la, lo

    found: list[tuple[float, float, float, float]] = []
    for frac in seeds_frac:
        s = frac * s_g12
        converged = False
        for _ in range(max_iter):
            f_val, df_ds, la, lo = eval_f_df(s)
            if abs(f_val) < tol_f:
                converged = True
                break
            if abs(df_ds) < 1e-24:
                break
            step = f_val / df_ds
            # Standard damped safeguard keeping step within segment scale
            max_step = 0.5 * s_g12
            if abs(step) > max_step:
                step = math.copysign(max_step, step)
            s_next = s - step
            if s_next < -1e-3 or s_next > s_g12 + 1e-3:
                s_next = max(0.0, min(s_g12, s_next))
            s = s_next
        if not converged:
            f_val, _, la, lo = eval_f_df(s)
            if abs(f_val) >= 1e-10:
                continue
        if -1e-5 <= s <= s_g12 + 1e-5:
            s_c = max(0.0, min(s_g12, s))
            la, lo, _ = line.position_scalar(s_c)
            # Compute signed s_r via rhumb inverse
            az_chk, d_r = dromic.rhumb_inverse_scalar(lat_r1, lon_r1, la, lo)
            # Check forward direction along rhumb segment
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
            if -1e-5 <= s_r <= s_r12 + 1e-5:
                # Verify curve match within 1 mm
                rl, rlo = dromic.rhumb_direct_scalar(lat_r1, lon_r1, azi_r_deg, s_r)
                gap = dromic.geodesic_distance_scalar(la, lo, rl, rlo)
                if gap <= 1e-3:
                    if not any(abs(s_c - ex[2]) < 1e-4 for ex in found):
                        found.append((la, lo, s_c, s_r))
    found.sort(key=lambda t: t[2])
    return found


# ---------------------------------------------------------------------------
# Experiment 1: Global & Multi-Root Completeness (0/1/2/3 roots + 6 ellipsoids)
# ---------------------------------------------------------------------------


def run_exp1_completeness() -> dict[str, Any]:
    print("\n=== Exp 1: Global & Multi-Root Completeness (6 ellipsoids) ===")
    seg_cases: list[
        tuple[str, int, tuple[float, float, float, float, float, float, float, float]]
    ] = [
        ("zero_disjoint", 0, (10.0, 0.0, 40.0, 60.0, -20.0, 0.0, -10.0, 60.0)),
        ("zero_above_arch", 0, (30.0, 0.0, 30.0, 80.0, 55.0, 0.0, 55.0, 80.0)),
        ("one_oblique", 1, (10.0, 0.0, 45.0, 70.0, 45.0, 0.0, 10.0, 70.0)),
        ("one_antimeridian", 1, (25.0, 165.0, 35.0, -160.0, 38.0, 170.0, 20.0, -165.0)),
        ("two_parallel_arch", 2, (30.0, 0.0, 30.0, 90.0, 36.0, 0.0, 36.0, 90.0)),
        ("two_oblique_arch", 2, (20.0, 0.0, 20.0, 100.0, 26.0, 0.0, 30.0, 100.0)),
        ("three_trans_eq_interior", 3, (-45.0, -63.0, 45.0, 97.0, -47.0, -53.0, 49.0, 87.0)),
        ("three_antimeridian_interior", 3, (-45.0, 102.0, 45.0, -98.0, -47.0, 112.0, 49.0, -108.0)),
    ]
    unb_cases: list[tuple[str, tuple[float, float, float, float, float, float]]] = [
        ("unb_midlat_oblique", (10.0, 0.0, 42.0, 35.0, 5.0, 130.0)),
        ("unb_trans_equatorial", (-25.0, -30.0, 35.0, 15.0, 10.0, 210.0)),
        ("unb_southern_hemi", (-55.0, 140.0, 65.0, -40.0, 160.0, 240.0)),
        ("unb_antimeridian", (20.0, 172.0, 55.0, 35.0, -175.0, 155.0)),
        ("unb_parallel_rhumb", (30.0, 0.0, 65.0, 35.0, 10.0, 90.0)),
        ("unb_meridian_rhumb", (15.0, -10.0, 50.0, 40.0, 25.0, 180.0)),
    ]

    records: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []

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
            max_oracle_gap_m = max((float(h.surface_gap_m) for h in oracle_hits), default=0.0)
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
                    "min_crossing_angle_deg": min_cross_deg,
                    "max_curve_cross_gap_nanometers": max_cgap,
                    "oracle_internal_gap_m": max_oracle_gap_m,
                    **comp,
                }
                records.append(rec)
                if (
                    not comp["count_match"]
                    or comp["n_oracle"] != expected_n
                    or comp["max_pos_err_nanometers"] > 15.0
                ):
                    anomalies.append(rec)

        for cname, ucoords in unb_cases:
            lg, log, azg, lr, lor, azr = ucoords
            oracle_h = hpo.oracle_geodesic_rhumb_unbounded_near(ell_d, lg, log, azg, lr, lor, azr)
            for be in backends:
                la, lo, sg, sr = _dromic_unbounded(be, lg, log, azg, lr, lor, azr, a=a, f=f)
                if oracle_h is None:
                    err = {
                        "pos_err_nanometers": 0.0 if math.isnan(la) else math.inf,
                        "s_geod_err_nanometers": 0.0 if math.isnan(sg) else math.inf,
                        "s_rhumb_err_nanometers": 0.0 if math.isnan(sr) else math.inf,
                    }
                else:
                    err = _eval_hit_error_nm(ell_d, la, lo, sg, sr, oracle_h)
                rec = {
                    "kind": "unbounded",
                    "ellipsoid": ename,
                    "backend": be,
                    "case": cname,
                    "oracle_internal_gap_m": float(oracle_h.surface_gap_m) if oracle_h else 0.0,
                    "count_match": (oracle_h is None) == math.isnan(la),
                    "max_pos_err_nanometers": err["pos_err_nanometers"],
                    "max_s_geod_err_nanometers": err["s_geod_err_nanometers"],
                    "max_s_rhumb_err_nanometers": err["s_rhumb_err_nanometers"],
                }
                records.append(rec)
                if not rec["count_match"] or rec["max_pos_err_nanometers"] > 15.0:
                    anomalies.append(rec)

    max_err = max(r["max_pos_err_nanometers"] for r in records)
    print(
        f"  Exp 1 total evaluations: {len(records)}, "
        f"max pos err: {max_err:.3f} nanometers, anomalies: {len(anomalies)}"
    )
    return {"records": records, "max_pos_err_nanometers": max_err, "anomalies": anomalies}


# ---------------------------------------------------------------------------
# Experiment 2: Tangency Bifurcation (Merging Double Roots vs Naive Newton)
# ---------------------------------------------------------------------------


def run_exp2_tangency() -> dict[str, Any]:
    print("\n=== Exp 2: Tangency Bifurcation vs Naive Newton Baseline ===")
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

    # 2A: Parallel tangency at geodesic vertex (55 deg N, 30 deg E, azi=90 deg)
    line_par = hpo.DecimalGeodesicLine.from_start(ell_d, D(55), D(30), D(90))
    sig_p1 = line_par.sigma_for_arc_length(D(-1500000))
    sig_p2 = line_par.sigma_for_arc_length(D(1500000))
    gp_la1 = float(line_par.lat_deg_at(sig_p1))
    gp_lo1 = float(hpo.d_wrap_lon180(line_par.unwrapped_lon_rad_at(sig_p1) * hpo._RAD2DEG))
    gp_la2 = float(line_par.lat_deg_at(sig_p2))
    gp_lo2 = float(hpo.d_wrap_lon180(line_par.unwrapped_lon_rad_at(sig_p2) * hpo._RAD2DEG))
    az_gp, _, s_gp = geod_np.geodesic_inverse_scalar_math(gp_la1, gp_lo1, gp_la2, gp_lo2)
    # Re-evaluate the exact 80-digit vertex latitude of the float64-endpoint geodesic segment!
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
    # Exact 80-digit Clairaut critical point of this exact float64-endpoint geodesic segment!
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
    anomalies: list[dict[str, Any]] = []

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

            solvers_e2: list[tuple[str, list[tuple[float, float, float, float]]]] = [
                (
                    "dromic_rust",
                    _dromic_seg_hits("rust", lg1, lo1, lg2, lo2, lr1, lor1, lr2, lor2),
                ),
                (
                    "dromic_numpy",
                    _dromic_seg_hits("numpy", lg1, lo1, lg2, lo2, lr1, lor1, lr2, lor2),
                ),
                (
                    "naive_newton_1start",
                    naive_newton_segment_intersections(
                        lg1, lo1, lg2, lo2, lr1, lor1, lr2, lor2, seeds_frac=(0.5,)
                    ),
                ),
                (
                    "naive_newton_5start",
                    naive_newton_segment_intersections(
                        lg1,
                        lo1,
                        lg2,
                        lo2,
                        lr1,
                        lor1,
                        lr2,
                        lor2,
                        seeds_frac=(0.1, 0.3, 0.5, 0.7, 0.9),
                    ),
                ),
            ]
            for label, shits in solvers_e2:
                comp = _match_hits_to_oracle(ell_d, shits, oracle_hits)
                # Also compute orthogonal curve residual for dromic hits
                max_curve_gap_nm = 0.0
                if shits and label.startswith("dromic_"):
                    azi_r_d, _ = hpo.decimal_rhumb_inverse(ell_d, lr1, lor1, lr2, lor2)
                    for hla, hlo, hsg, hsr in shits:
                        res = _eval_orthogonal_curve_residual_nm(
                            ell_d, line_exact, lr1, lor1, float(azi_r_d), hla, hlo, hsg, hsr
                        )
                        max_curve_gap_nm = max(max_curve_gap_nm, res["curve_cross_gap_nanometers"])
                comp["max_curve_cross_gap_nanometers"] = max_curve_gap_nm
                row[label] = comp
                if label.startswith("dromic_") and (
                    not comp["count_match"] or comp["max_pos_err_nanometers"] > 15.0
                ):
                    anomalies.append(
                        {
                            "exp": "exp2",
                            "mode": mode,
                            "dphi_deg": dphi,
                            "solver": label,
                            "oracle_root_separation_m": root_sep_m,
                            **comp,
                        }
                    )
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

    for tag, rows in [("parallel", parallel_rows), ("oblique_clairaut", oblique_rows)]:
        r_ok = sum(1 for r in rows if r["dromic_rust"]["count_match"])
        n1_ok = sum(1 for r in rows if r["naive_newton_1start"]["count_match"])
        n5_ok = sum(1 for r in rows if r["naive_newton_5start"]["count_match"])
        print(
            f"  Exp 2 ({tag}): exact root-count match out of {len(rows)}: "
            f"dromic_rust={r_ok}, naive_1start={n1_ok}, naive_5start={n5_ok}"
        )
    print(f"  Exp 2 dromic anomalies (>15 nanometers or count mismatch): {len(anomalies)}")
    return {
        "parallel": parallel_rows,
        "oblique_clairaut": oblique_rows,
        "anomalies": anomalies,
    }


# ---------------------------------------------------------------------------
# Experiment 3: Near-Polar Sweep (phi_max -> 90 - 1e-9 deg) + Meridian Geodesics
# ---------------------------------------------------------------------------


def run_exp3_near_polar() -> dict[str, Any]:
    print("\n=== Exp 3: Near-Polar Sweep (delta = 1 deg down to 1e-9 deg = 111 um) ===")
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
            phi_max = 90.0 - delta
            # Geodesic with exact vertex at (phi_max, 20.0 deg E, azi=90 deg)
            # Test 4 rhumb geometries crossing right in the polar cap:
            rhumb_configs = [
                ("oblique_35", 90.0 - 2.0 * delta, 5.0, 35.0),
                ("oblique_70", 90.0 - 1.5 * delta, 10.0, 70.0),
                ("parallel_near_vertex", 90.0 - 1.1 * delta, 15.0, 90.0),
                ("meridian_rhumb", 90.0 - 3.0 * delta, 45.0, 0.0),
            ]
            for rname, lr, lor, azr in rhumb_configs:
                oracle_h = hpo.oracle_geodesic_rhumb_unbounded_near(
                    ell_d, phi_max, 20.0, 90.0, lr, lor, azr
                )
                for be in backends:
                    la, lo, sg, sr = _dromic_unbounded(
                        be, phi_max, 20.0, 90.0, lr, lor, azr, a=a, f=f
                    )
                    if oracle_h is None:
                        err = {
                            "pos_err_nanometers": 0.0 if math.isnan(la) else math.inf,
                            "s_geod_err_nanometers": 0.0 if math.isnan(sg) else math.inf,
                            "s_rhumb_err_nanometers": 0.0 if math.isnan(sr) else math.inf,
                        }
                        ok = math.isnan(la)
                    else:
                        err = _eval_hit_error_nm(ell_d, la, lo, sg, sr, oracle_h)
                        ok = not math.isnan(la)
                    rec = {
                        "kind": "near_polar_unbounded",
                        "ellipsoid": ename,
                        "backend": be,
                        "delta_deg": delta,
                        "polar_clearance_m": delta * 111319.5,
                        "rhumb_case": rname,
                        "count_match": ok,
                        **err,
                    }
                    records.append(rec)
                    if (
                        not ok
                        or err["pos_err_nanometers"] > 15.0
                        or err["s_geod_err_nanometers"] > 15.0
                        or err["s_rhumb_err_nanometers"] > 15.0
                    ):
                        anomalies.append(rec)

        # Also test exact meridian geodesic (sin(alpha0) == 0) vs oblique rhumb segment!
        merid_seg_cases = [
            ("exact_meridian_north", 60.0, 15.0, 89.999999, 15.0, 75.0, 0.0, 88.0, 40.0),
            ("exact_meridian_over_pole", 80.0, 15.0, 80.0, -165.0, 82.0, 0.0, 87.0, 35.0),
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
                    "pos_err_nanometers": comp["max_pos_err_nanometers"],
                    "s_geod_err_nanometers": comp["max_s_geod_err_nanometers"],
                    "s_rhumb_err_nanometers": comp["max_s_rhumb_err_nanometers"],
                    **comp,
                }
                records.append(rec)
                if not comp["count_match"] or comp["max_pos_err_nanometers"] > 15.0:
                    anomalies.append(rec)

    finite_errs = [
        r["pos_err_nanometers"] for r in records if math.isfinite(r["pos_err_nanometers"])
    ]
    max_err = max(finite_errs) if finite_errs else math.inf
    print(
        f"  Exp 3 total evaluations: {len(records)}, max finite pos err: {max_err:.3f} nanometers, "
        f"anomalies: {len(anomalies)}"
    )
    return {"records": records, "max_pos_err_nanometers": max_err, "anomalies": anomalies}


# ---------------------------------------------------------------------------
# Experiment 4: Tightly-Wound Spirals (O(1) Sheet Selection vs Brute-Force Scan)
# ---------------------------------------------------------------------------


def _brute_force_sheet_scan_time_us(
    k_target: int,
    lat_g: float,
    lon_g: float,
    azi_g: float,
    lat_r: float,
    lon_r: float,
    azi_r: float,
) -> tuple[float, bool]:
    """Measure (or accurately scale from 200-sheet sample) brute-force scan from k=0..k_target."""
    # Single-sheet cost using GeodesicLine + Mercator residual evaluation (no O(1) jump).
    with dromic.geodesic_backend("numpy"):
        line = dromic.GeodesicLine(lat_g, lon_g, azi_g)
    ar = math.radians(azi_r)
    sin_ar, cos_ar = math.sin(ar), math.cos(ar)
    psi_r = _psi_wgs84_f64(lat_r)
    lon_r_rad = math.radians(lon_r)
    # Sample 4 checkpoints on geodesic (minimal work per sheet to test sign change)
    pts = [line.position(s) for s in (-1.0e7, -5.0e6, 0.0, 5.0e6, 1.0e7)]
    psi_pts = [_psi_wgs84_f64(p[0]) for p in pts]
    lon_pts = [math.radians(p[1]) for p in pts]

    n_sheets = abs(k_target) + 1
    direct = n_sheets <= 2000
    n_eval = n_sheets if direct else 1000
    t0 = time.perf_counter()
    hits_dummy = 0
    for k in range(n_eval):
        shift = lon_r_rad + math.tau * k
        f_prev = cos_ar * (lon_pts[0] - shift) - sin_ar * (psi_pts[0] - psi_r)
        for j in range(1, 5):
            f_cur = cos_ar * (lon_pts[j] - shift) - sin_ar * (psi_pts[j] - psi_r)
            if (f_prev <= 0.0 <= f_cur) or (f_cur <= 0.0 <= f_prev):
                hits_dummy += 1
            f_prev = f_cur
    dt_us = (time.perf_counter() - t0) * 1e6
    _ = hits_dummy
    if direct:
        return dt_us, True
    return dt_us * (n_sheets / n_eval), False


def run_exp4_spirals() -> dict[str, Any]:
    print("\n=== Exp 4: Tightly-Wound Spirals (89 deg .. 89.99999 deg) ===")
    ell_d = hpo.WGS84_DECIMAL
    eps_list = [1e0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5]
    records: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []

    regimes: list[tuple[str, float, float, float, float, float, float]] = [
        # Out-of-band: geodesic confined to [-20, 20], rhumb starts at 25 deg N heading 90 + eps
        ("out_of_band_spiral", 0.0, 0.0, 70.0, 25.0, 10.0, 1.0),
        # In-band: geodesic spans [-45, 45], rhumb starts inside at 20 deg N heading 90 - eps
        ("in_band_spiral", 0.0, 0.0, 45.0, 20.0, 10.0, -1.0),
    ]

    for rname, lg, log, azg, lr, lor, eps_sign in regimes:
        for eps in eps_list:
            azr = 90.0 + eps_sign * eps
            oracle_h = hpo.oracle_geodesic_rhumb_unbounded_near(
                ell_d, lg, log, azg, lr, lor, azr, sheet_window=3
            )
            if oracle_h is None:
                raise RuntimeError(f"Oracle returned None on spiral {rname} eps={eps}")

            # Time Rust and NumPy (median of 50 calls)
            timings: dict[str, float] = {}
            results_be: dict[str, dict[str, Any]] = {}
            for be in ("rust", "numpy"):
                # Warmup
                la, lo, sg, sr = _dromic_unbounded(be, lg, log, azg, lr, lor, azr)
                reps = 200 if be == "rust" else 20
                t0 = time.perf_counter()
                for _ in range(reps):
                    la, lo, sg, sr = _dromic_unbounded(be, lg, log, azg, lr, lor, azr)
                timings[be] = (time.perf_counter() - t0) * 1e6 / reps

                err = _eval_hit_error_nm(ell_d, la, lo, sg, sr, oracle_h)
                oracle_cost = float(abs(oracle_h.s_geod) + abs(oracle_h.s_rhumb))
                solver_cost = (
                    abs(sg) + abs(sr) if (math.isfinite(sg) and math.isfinite(sr)) else math.inf
                )
                cost_diff_m = solver_cost - oracle_cost
                sr_ulp = math.ulp(float(abs(oracle_h.s_rhumb))) if oracle_h.s_rhumb != 0 else 1e-16
                sr_err_ulps = (err["s_rhumb_err_nanometers"] * 1e-9) / sr_ulp
                cost_tol = max(1e-4, 4.0 * math.ulp(oracle_cost))
                line_d = hpo.DecimalGeodesicLine.from_start(ell_d, lg, log, azg)
                cross_deg = math.remainder(
                    float(line_d.azi_rad_at(oracle_h.sigma)) * 180.0 / math.pi - azr, 180.0
                )
                sig_hit = line_d.sigma_for_arc_length(D.from_float(sg))
                lon_hit_u = line_d.unwrapped_lon_rad_at(sig_hit)
                perp_rhumb_nm = (
                    float(
                        hpo.oracle_perp_rhumb_error_m(
                            ell_d, lr, lor, azr, oracle_h.sheet_k, la, lon_hit_u
                        )
                    )
                    * 1e9
                )
                cgap = _eval_orthogonal_curve_residual_nm(
                    ell_d, line_d, lr, lor, azr, la, lo, sg, sr
                )
                results_be[be] = {
                    "latency_us": timings[be],
                    "s_geod_m": sg,
                    "s_rhumb_m": sr,
                    "cost_diff_m": cost_diff_m,
                    "s_rhumb_err_ulps": sr_err_ulps,
                    "crossing_angle_deg": cross_deg,
                    "perp_rhumb_err_nanometers": perp_rhumb_nm,
                    "optimal": abs(cost_diff_m) <= cost_tol,
                    **err,
                    **cgap,
                }
                if (
                    not results_be[be]["optimal"]
                    or err["pos_err_nanometers"] > 15.0
                    or perp_rhumb_nm > 15.0
                ):
                    anomalies.append(
                        {
                            "exp": "exp4",
                            "regime": rname,
                            "eps_deg": eps,
                            "azi_r_deg": azr,
                            "oracle_sheet_k": oracle_h.sheet_k,
                            "backend": be,
                            **results_be[be],
                        }
                    )

            bf_us, bf_direct = _brute_force_sheet_scan_time_us(
                oracle_h.sheet_k, lg, log, azg, lr, lor, azr
            )
            rec = {
                "regime": rname,
                "eps_deg": eps,
                "azi_r_deg": azr,
                "oracle_sheet_k": oracle_h.sheet_k,
                "oracle_s_rhumb_km": float(oracle_h.s_rhumb) / 1000.0,
                "brute_force_scan_us": bf_us,
                "brute_force_direct_timed": bf_direct,
                "rust": results_be["rust"],
                "numpy": results_be["numpy"],
            }
            records.append(rec)
            print(
                f"  {rname:18s} eps={eps:<7g} k*={oracle_h.sheet_k:<7d} "
                f"rust={timings['rust']:5.2f}us "
                f"(pos={results_be['rust']['pos_err_nanometers']:6.2f} "
                f"perp={results_be['rust']['perp_rhumb_err_nanometers']:5.2f} nanometers) "
                f"bf={bf_us:9.1f}us opt={results_be['rust']['optimal']}"
            )

    print(f"  Exp 4 anomalies: {len(anomalies)}")
    return {"records": records, "anomalies": anomalies}


# ---------------------------------------------------------------------------
# Experiment 5: Throughput Scaling (N = 1 .. 100,000)
# ---------------------------------------------------------------------------


def _bench_median_s(fn: Callable[[], Any], reps: int, *, warmup: bool = True) -> float:
    if warmup:
        fn()
    times: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    times.sort()
    return times[len(times) // 2]


def run_exp5_throughput() -> dict[str, Any]:
    print("\n=== Exp 5: Throughput Scaling (N = 1 .. 100,000) ===")
    rng = np.random.default_rng(20261213)
    n_max = 100_000
    lat_g = rng.uniform(-75.0, 75.0, n_max)
    lon_g = rng.uniform(-180.0, 180.0, n_max)
    azi_g = rng.uniform(0.0, 360.0, n_max)
    lat_r = rng.uniform(-75.0, 75.0, n_max)
    lon_r = rng.uniform(-180.0, 180.0, n_max)
    azi_r = rng.uniform(0.0, 360.0, n_max)

    # Segment endpoints (realistic 500-5000 km arcs with mix of hits & misses)
    lg2 = np.clip(lat_g + rng.uniform(-25.0, 25.0, n_max), -85.0, 85.0)
    lo2 = ((lon_g + rng.uniform(-35.0, 35.0, n_max) + 180.0) % 360.0) - 180.0
    lr2 = np.clip(lat_r + rng.uniform(-25.0, 25.0, n_max), -85.0, 85.0)
    lor2 = ((lon_r + rng.uniform(-35.0, 35.0, n_max) + 180.0) % 360.0) - 180.0

    sizes = [1, 10, 100, 1_000, 10_000, 100_000]
    unb_rows: list[dict[str, Any]] = []
    seg_rows: list[dict[str, Any]] = []

    for n in sizes:
        reps_rust = 101 if n <= 10 else (25 if n <= 1000 else (7 if n <= 10_000 else 5))
        reps_py = 25 if n <= 10 else (9 if n <= 100 else (3 if n <= 10_000 else 1))

        # Unbounded
        row_u: dict[str, Any] = {"n": n}
        if n == 1:
            g0, lo0, ag0, r0, lor0, ar0 = (
                float(lat_g[0]),
                float(lon_g[0]),
                float(azi_g[0]),
                float(lat_r[0]),
                float(lon_r[0]),
                float(azi_r[0]),
            )
            fn_u1 = partial(dromic.geodesic_rhumb_intersect_scalar, g0, lo0, ag0, r0, lor0, ar0)
            with dromic.geodesic_backend("rust"):
                t_r1 = _bench_median_s(fn_u1, reps_rust)
            with dromic.geodesic_backend("numpy"):
                t_p1 = _bench_median_s(fn_u1, reps_py)
            row_u.update(
                {
                    "rust_1t_ms": t_r1 * 1e3,
                    "rust_mt_ms": t_r1 * 1e3,
                    "numpy_1t_ms": t_p1 * 1e3,
                    "numpy_8t_ms": t_p1 * 1e3,
                }
            )
        else:
            la_g, ln_g, az_g = lat_g[:n], lon_g[:n], azi_g[:n]
            la_r, ln_r, az_r = lat_r[:n], lon_r[:n], azi_r[:n]
            fn_u_1t = partial(
                dromic.geodesic_rhumb_intersect, la_g, ln_g, az_g, la_r, ln_r, az_r, threads=1
            )
            fn_u_mt = partial(dromic.geodesic_rhumb_intersect, la_g, ln_g, az_g, la_r, ln_r, az_r)
            fn_u_8t = partial(
                dromic.geodesic_rhumb_intersect, la_g, ln_g, az_g, la_r, ln_r, az_r, threads=8
            )
            with dromic.geodesic_backend("rust"):
                t_r1 = _bench_median_s(fn_u_1t, reps_rust)
                t_rmt = _bench_median_s(fn_u_mt, reps_rust)
            with dromic.geodesic_backend("numpy"):
                py_warm = n <= 10_000
                t_p1 = _bench_median_s(fn_u_1t, reps_py, warmup=py_warm)
                t_p8 = _bench_median_s(fn_u_8t, reps_py, warmup=py_warm)
            row_u.update(
                {
                    "rust_1t_ms": t_r1 * 1e3,
                    "rust_mt_ms": t_rmt * 1e3,
                    "numpy_1t_ms": t_p1 * 1e3,
                    "numpy_8t_ms": t_p8 * 1e3,
                }
            )
        row_u["rust_mt_m_per_s"] = (n / (row_u["rust_mt_ms"] * 1e-3)) / 1e6
        row_u["speedup_rust_mt_vs_numpy_1t"] = row_u["numpy_1t_ms"] / row_u["rust_mt_ms"]
        row_u["speedup_rust_mt_vs_numpy_8t"] = row_u["numpy_8t_ms"] / row_u["rust_mt_ms"]
        unb_rows.append(row_u)

        # Segment
        row_s: dict[str, Any] = {"n": n}
        if n == 1:
            args_s = (
                float(lat_g[0]),
                float(lon_g[0]),
                float(lg2[0]),
                float(lo2[0]),
                float(lat_r[0]),
                float(lon_r[0]),
                float(lr2[0]),
                float(lor2[0]),
            )
            fn_s1 = partial(dromic.geodesic_rhumb_segment_intersect_scalar, *args_s)
            with dromic.geodesic_backend("rust"):
                t_r1 = _bench_median_s(fn_s1, reps_rust)
            with dromic.geodesic_backend("numpy"):
                t_p1 = _bench_median_s(fn_s1, reps_py)
            row_s.update(
                {
                    "rust_1t_ms": t_r1 * 1e3,
                    "rust_mt_ms": t_r1 * 1e3,
                    "numpy_1t_ms": t_p1 * 1e3,
                    "numpy_8t_ms": t_p1 * 1e3,
                }
            )
        else:
            s_args = (
                lat_g[:n],
                lon_g[:n],
                lg2[:n],
                lo2[:n],
                lat_r[:n],
                lon_r[:n],
                lr2[:n],
                lor2[:n],
            )
            fn_s_1t = partial(dromic.geodesic_rhumb_segment_intersect, *s_args, threads=1)
            fn_s_mt = partial(dromic.geodesic_rhumb_segment_intersect, *s_args)
            fn_s_8t = partial(dromic.geodesic_rhumb_segment_intersect, *s_args, threads=8)
            with dromic.geodesic_backend("rust"):
                t_r1 = _bench_median_s(fn_s_1t, reps_rust)
                t_rmt = _bench_median_s(fn_s_mt, reps_rust)
            with dromic.geodesic_backend("numpy"):
                py_warm = n <= 10_000
                t_p1 = _bench_median_s(fn_s_1t, reps_py, warmup=py_warm)
                t_p8 = _bench_median_s(fn_s_8t, reps_py, warmup=py_warm)
            row_s.update(
                {
                    "rust_1t_ms": t_r1 * 1e3,
                    "rust_mt_ms": t_rmt * 1e3,
                    "numpy_1t_ms": t_p1 * 1e3,
                    "numpy_8t_ms": t_p8 * 1e3,
                }
            )
        row_s["rust_mt_m_per_s"] = (n / (row_s["rust_mt_ms"] * 1e-3)) / 1e6
        row_s["speedup_rust_mt_vs_numpy_1t"] = row_s["numpy_1t_ms"] / row_s["rust_mt_ms"]
        row_s["speedup_rust_mt_vs_numpy_8t"] = row_s["numpy_8t_ms"] / row_s["rust_mt_ms"]
        seg_rows.append(row_s)

        print(
            f"  N={n:7d} | unb: rust_1T={row_u['rust_1t_ms']:7.3f}ms "
            f"rust_MT={row_u['rust_mt_ms']:7.3f}ms ({row_u['rust_mt_m_per_s']:5.2f} M/s) "
            f"py_1T={row_u['numpy_1t_ms']:8.2f}ms | "
            f"seg: rust_MT={row_s['rust_mt_ms']:7.3f}ms ({row_s['rust_mt_m_per_s']:5.2f} M/s)"
        )

    return {"unbounded": unb_rows, "segment": seg_rows}


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def main() -> None:
    t_start = time.perf_counter()
    oracle_check = hpo.verify_oracle_self_consistency()
    print("Oracle self-consistency:", oracle_check)

    exp1 = run_exp1_completeness()
    exp2 = run_exp2_tangency()
    exp3 = run_exp3_near_polar()
    exp4 = run_exp4_spirals()
    exp5 = run_exp5_throughput()

    elapsed_s = time.perf_counter() - t_start
    results: dict[str, Any] = {
        "metadata": {
            "dromic_version": dromic.__version__,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "decimal_precision_digits": hpo._PREC,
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

    total_anom = (
        len(exp1["anomalies"])
        + len(exp2["anomalies"])
        + len(exp3["anomalies"])
        + len(exp4["anomalies"])
    )
    print(
        f"ANOMALY SUMMARY: exp1={len(exp1['anomalies'])}, exp2={len(exp2['anomalies'])}, "
        f"exp3={len(exp3['anomalies'])}, exp4={len(exp4['anomalies'])} (total={total_anom})"
    )


if __name__ == "__main__":
    main()
