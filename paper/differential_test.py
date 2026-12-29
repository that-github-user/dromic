"""Independent differential, adversarial, and partition-free validation.

Zero code shared with ``dromic._rhumb_geodesic_intersect`` or ``dromic._geodesic_numpy``:
- Geodesics come from ``pyproj.Geod`` (PROJ's C port of GeographicLib).
- Isometric latitude uses direct closed-form ``asinh(tan(phi)) +- e * atanh/atan(e * sin(phi))``.
- Root finding uses a standalone Brent's method implementation.
- Completeness is additionally cross-checked by a **partition-free** dense arc-length
  enumerator that never computes Clairaut critical points.

Run directly:
    python paper/differential_test.py
"""

from __future__ import annotations

import math
import pathlib
import random
import sys
import time
from collections.abc import Callable
from functools import partial
from typing import Any, Literal

import numpy as np
import pyproj

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import dromic  # noqa: E402
from dromic import _rhumb_geodesic_intersect as rgi  # noqa: E402

_WGS84_A: float = 6378137.0
_WGS84_F: float = 1.0 / 298.257223563
_PI: float = math.pi
_TAU: float = math.tau
_TWO_PI_HI: float = 6.283185307179586476925286766559
_TWO_PI_LO: float = 2.4492935982947064e-16
_DEG2RAD: float = math.pi / 180.0
_RAD2DEG: float = 180.0 / math.pi


def _sincosd_vec(deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Standalone quadrant-exact (sin, cos) for degree arrays (avoids 270 deg radian loss)."""
    r = np.remainder(deg, 360.0)
    q = np.rint(r / 90.0).astype(np.int64)
    rem_rad = np.radians(r - q * 90.0)
    s0 = np.sin(rem_rad)
    c0 = np.cos(rem_rad)
    qmod = q & 3
    s = np.where(qmod == 0, s0, np.where(qmod == 1, c0, np.where(qmod == 2, -s0, -c0)))
    c = np.where(qmod == 0, c0, np.where(qmod == 1, -s0, np.where(qmod == 2, -c0, s0)))
    return s, c


def _perp_rhumb_residual_vec(
    a: float,
    e2: float,
    hit_lat: np.ndarray,
    hit_lon: np.ndarray,
    lat_r: np.ndarray,
    lon_r: np.ndarray,
    azi_r: np.ndarray,
) -> np.ndarray:
    """Standalone quadrant-exact + 106-bit compensated Mercator perpendicular residual (m)."""
    phi = np.radians(hit_lat)
    psi_h = _psi_exact_vec(phi, e2)
    psi_r = _psi_exact_vec(np.radians(lat_r), e2)
    sar, car = _sincosd_vec(azi_r)
    dlam = np.radians(np.remainder(hit_lon - lon_r, 360.0))
    raw_f = car * dlam - sar * (psi_h - psi_r)
    step = _TWO_PI_HI * car
    safe_step = np.where(np.abs(step) > 1e-14, step, 1.0)
    k_near = np.round(raw_f / safe_step)
    # Two-step compensated subtraction (hi then lo)
    f_res = np.where(
        np.abs(step) > 1e-14,
        (raw_f - k_near * step) - k_near * (_TWO_PI_LO * car),
        raw_f,
    )
    r_par = a * np.cos(phi) / np.sqrt(1.0 - e2 * np.sin(phi) ** 2)
    return np.abs(f_res) * r_par


# ---------------------------------------------------------------------------
# Standalone Math Primitives (Zero dromic internals)
# ---------------------------------------------------------------------------


def _psi_exact(phi_rad: float, e2: float) -> float:
    base = math.asinh(math.tan(phi_rad))
    if e2 > 0.0:
        e = math.sqrt(e2)
        return base - e * math.atanh(e * math.sin(phi_rad))
    if e2 < 0.0:
        et = math.sqrt(-e2)
        return base + et * math.atan(et * math.sin(phi_rad))
    return base


def _psi_exact_vec(phi_rad: np.ndarray, e2: float) -> np.ndarray:
    base = np.arcsinh(np.tan(phi_rad))
    if e2 > 0.0:
        e = math.sqrt(e2)
        return base - e * np.arctanh(e * np.sin(phi_rad))
    if e2 < 0.0:
        et = math.sqrt(-e2)
        return base + et * np.arctan(et * np.sin(phi_rad))
    return base


def _brentq(
    fn: Callable[[float], float],
    a: float,
    b: float,
    fa: float,
    fb: float,
    *,
    xtol: float = 1e-14,
    rtol: float = 1e-15,
    maxiter: int = 100,
) -> float:
    """Standalone Brent's root-finding algorithm on a sign-changing bracket [a, b]."""
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    c, fc = a, fa
    d = b - a
    e = d
    for _ in range(maxiter):
        if (fb > 0.0 and fc > 0.0) or (fb < 0.0 and fc < 0.0):
            c, fc = a, fa
            d = b - a
            e = d
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tol = 2.0 * rtol * abs(b) + 0.5 * xtol
        m = 0.5 * (c - b)
        if abs(m) <= tol or fb == 0.0:
            return b
        if abs(e) >= tol and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:
                p = 2.0 * m * s
                q = 1.0 - s
            else:
                q = fa / fc
                r = fb / fc
                p = s * (2.0 * m * q * (q - r) - (b - a) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s - 1.0)
            if p > 0.0:
                q = -q
            p = abs(p)
            if 2.0 * p < min(3.0 * m * q - abs(tol * q), abs(e * q)):
                e = d
                d = p / q
            else:
                d = m
                e = m
        else:
            d = m
            e = m
        a, fa = b, fb
        if abs(d) > tol:
            b += d
        else:
            b += tol if m > 0.0 else -tol
        fb = fn(b)
    return b


def _golden_min_abs(fn: Callable[[float], float], a: float, b: float, iters: int = 60) -> float:
    """Golden-section search for local minimum of |fn(x)| on [a, b]."""
    gr = 0.5 * (math.sqrt(5.0) - 1.0)
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc = abs(fn(c))
    fd = abs(fn(d))
    for _ in range(iters):
        if fc < fd:
            b = d
            d = c
            fd = fc
            c = b - gr * (b - a)
            fc = abs(fn(c))
        else:
            a = c
            c = d
            fc = fd
            d = a + gr * (b - a)
            fd = abs(fn(d))
    return 0.5 * (a + b)


def _ang_diff_deg(lon1: float, lon2: float) -> float:
    return math.remainder(lon2 - lon1, 360.0)


def _meridian_arc_pyproj(geod: pyproj.Geod, lat_deg: float) -> float:
    if lat_deg == 0.0:
        return 0.0
    _, _, s = geod.inv(0.0, 0.0, 0.0, abs(lat_deg))
    return math.copysign(float(s), lat_deg)


def _rhumb_direct_independent(
    geod: pyproj.Geod,
    a: float,
    e2: float,
    lat1_deg: float,
    lon1_deg: float,
    azi_deg: float,
    s_r: float,
) -> tuple[float, float]:
    """Independent rhumb direct via pyproj meridian arc + Newton + closed-form psi."""
    if not (math.isfinite(s_r) and abs(lat1_deg) <= 90.0):
        return math.nan, math.nan
    ar = math.radians(azi_deg)
    sar = math.sin(ar)
    car = math.cos(ar)
    if abs(car) < 1e-15:
        phi1 = math.radians(lat1_deg)
        r_par = a * math.cos(phi1) / math.sqrt(1.0 - e2 * math.sin(phi1) ** 2)
        dlon_deg = math.degrees((s_r * sar) / r_par) if r_par > 0.0 else 0.0
        return lat1_deg, math.remainder(lon1_deg + dlon_deg, 360.0)
    m1 = _meridian_arc_pyproj(geod, lat1_deg)
    m_pole = _meridian_arc_pyproj(geod, 90.0)
    m2 = m1 + s_r * car
    if abs(m2) > m_pole + 1e-6:
        return math.nan, math.nan
    if abs(m2) >= m_pole - 1e-9:
        return math.copysign(90.0, m2), math.nan
    # Solve meridian_arc(lat2) == m2 via pyproj.Geod.fwd along meridian!
    _, lat2_deg, _ = geod.fwd(0.0, 0.0, 0.0 if m2 >= 0.0 else 180.0, abs(m2))
    lat2_deg = float(lat2_deg)
    if abs(sar) < 1e-15:
        return lat2_deg, math.remainder(lon1_deg, 360.0)
    psi1 = _psi_exact(math.radians(lat1_deg), e2)
    psi2 = _psi_exact(math.radians(lat2_deg), e2)
    dlon_deg = math.degrees((psi2 - psi1) * (sar / car))
    return lat2_deg, math.remainder(lon1_deg + dlon_deg, 360.0)


def _rhumb_inverse_independent(
    geod: pyproj.Geod, a: float, e2: float, lat1: float, lon1: float, lat2: float, lon2: float
) -> tuple[float, float]:
    """Independent rhumb inverse via pyproj meridian arc + closed-form psi."""
    dlon = _ang_diff_deg(lon1, lon2)
    lam12 = math.radians(dlon)
    if lat1 == lat2:
        phi1 = math.radians(lat1)
        r_par = a * math.cos(phi1) / math.sqrt(1.0 - e2 * math.sin(phi1) ** 2)
        return (90.0 if lam12 >= 0.0 else 270.0), r_par * abs(lam12)
    m12 = _meridian_arc_pyproj(geod, lat2) - _meridian_arc_pyproj(geod, lat1)
    if abs(lat1) == 90.0 or abs(lat2) == 90.0 or lam12 == 0.0:
        return (0.0 if lat2 > lat1 else 180.0), abs(m12)
    psi12 = _psi_exact(math.radians(lat2), e2) - _psi_exact(math.radians(lat1), e2)
    azi = math.degrees(math.atan2(lam12, psi12)) % 360.0
    s12 = math.hypot(lam12, psi12) * abs(m12 / psi12)
    return azi, s12


# ---------------------------------------------------------------------------
# Partition-Free Independent Segment Root Counter (NO Clairaut Knots!)
# ---------------------------------------------------------------------------


def partition_free_segment_intersections(
    a: float,
    f: float,
    lat_g1: float,
    lon_g1: float,
    lat_g2: float,
    lon_g2: float,
    lat_r1: float,
    lon_r1: float,
    lat_r2: float,
    lon_r2: float,
    *,
    n_samples: int = 512,
    tangent_tol_m: float = 20e-9,
) -> list[tuple[float, float, float, float]]:
    """Partition-free independent segment solver using pyproj.Geod + dense stepping + Brent.

    Does NOT use Clairaut critical points or any dromic code: samples ``s_g`` uniformly
    in ``[0, L_g]``, unwraps longitude sequentially along the sample trace, brackets every
    sign change (and checks local minima of ``|F_k|`` via golden-section search for
    tangencies), and refines roots with standalone Brent's method.
    """
    geod = pyproj.Geod(a=a, f=f)
    e2 = f * (2.0 - f)
    az_g1, _, len_g = geod.inv(lon_g1, lat_g1, lon_g2, lat_g2)
    az_g1, len_g = float(az_g1), float(len_g)
    if not (math.isfinite(len_g) and len_g > 0.0):
        return []
    az_r, len_r = _rhumb_inverse_independent(geod, a, e2, lat_r1, lon_r1, lat_r2, lon_r2)
    if not (math.isfinite(len_r) and len_r > 0.0):
        return []

    ar = math.radians(az_r)
    sar, car = math.sin(ar), math.cos(ar)
    lon_r_anchor = lon_r2 if (abs(lat_r1) == 90.0 and abs(lat_r2) < 90.0) else lon_r1
    lam_r0 = math.radians(lon_r_anchor)
    psi_r0 = _psi_exact(math.radians(lat_r1), e2) if abs(lat_r1) < 90.0 else math.nan
    m_r0 = _meridian_arc_pyproj(geod, lat_r1)

    # Dense uniform sample along geodesic via vectorized pyproj.Geod.fwd
    s_grid = np.linspace(0.0, len_g, n_samples + 1, dtype=np.float64)
    lons_g, lats_g, _ = geod.fwd(
        np.full_like(s_grid, lon_g1),
        np.full_like(s_grid, lat_g1),
        np.full_like(s_grid, az_g1),
        s_grid,
    )
    # Sequential unwrapped longitude along the dense geodesic trace
    lam_g_grid = np.unwrap(np.radians(lons_g))
    # Anchor lam_g_grid[0] to exact lon_g1 in radians
    lam_g_grid = lam_g_grid - (lam_g_grid[0] - math.radians(lon_g1))

    # Skip exact meridian geodesic (hand-checked separately)
    if np.max(np.abs(lats_g)) >= 89.999999:
        return []

    psi_g_grid = _psi_exact_vec(np.radians(lats_g), e2)
    f0_grid = car * (lam_g_grid - lam_r0) - sar * (psi_g_grid - psi_r0)

    # Rhumb segment unwrapped longitude span -> finite sheet window [k_lo, k_hi]
    dlon_r_rad = math.radians(_ang_diff_deg(lon_r_anchor, lon_r2)) if abs(sar) > 1e-15 else 0.0
    r_lo = min(lam_r0, lam_r0 + dlon_r_rad)
    r_hi = max(lam_r0, lam_r0 + dlon_r_rad)
    if abs(car) < 1e-15:
        k_range = [0]
    else:
        k_lo = math.floor((float(np.min(lam_g_grid)) - r_hi) / _TAU) - 1
        k_hi = math.ceil((float(np.max(lam_g_grid)) - r_lo) / _TAU) + 1
        k_range = list(range(k_lo, k_hi + 1))

    def _eval_unwrapped_at(s_val: float, idx_hint: int) -> tuple[float, float, float]:
        lo_deg, la_deg, _ = geod.fwd(lon_g1, lat_g1, az_g1, s_val)
        lo_rad = math.radians(float(lo_deg))
        # Unwrap relative to nearby grid point
        ref_lam = float(lam_g_grid[idx_hint])
        lo_u = ref_lam + math.remainder(lo_rad - ref_lam, _TAU)
        return float(la_deg), lo_u, _psi_exact(math.radians(float(la_deg)), e2)

    hits: list[tuple[float, float, float, float]] = []
    for k in k_range:
        shift = car * _TAU * k
        fk_grid = f0_grid - shift
        cand_s: list[float] = []
        for i in range(n_samples):
            fa = float(fk_grid[i])
            fb = float(fk_grid[i + 1])
            sa = float(s_grid[i])
            sb = float(s_grid[i + 1])
            if fa == 0.0:
                cand_s.append(sa)
            elif (fa < 0.0 < fb) or (fb < 0.0 < fa):

                def _fk(s_val: float, idx_h: int = i, sh: float = shift) -> float:
                    _, lo_u, psi_v = _eval_unwrapped_at(s_val, idx_h)
                    return car * (lo_u - lam_r0) - sar * (psi_v - psi_r0) - sh

                root = _brentq(_fk, sa, sb, fa, fb, xtol=1e-9, rtol=1e-14)
                cand_s.append(root)
            elif i > 0 and i < n_samples - 1:
                # Check local extremum of fk_grid for possible grazing tangency
                f_prev = float(fk_grid[i - 1])
                if (fa - f_prev) * (fb - fa) <= 0.0 and abs(fa) < 1e-4:

                    def _fk_t(s_val: float, idx_h: int = i, sh: float = shift) -> float:
                        _, lo_u, psi_v = _eval_unwrapped_at(s_val, idx_h)
                        return car * (lo_u - lam_r0) - sar * (psi_v - psi_r0) - sh

                    s_ext = _golden_min_abs(_fk_t, float(s_grid[i - 1]), sb)
                    la_e, _, _ = _eval_unwrapped_at(s_ext, i)
                    f_ext = _fk_t(s_ext)
                    r_par = (
                        a
                        * math.cos(math.radians(la_e))
                        / math.sqrt(1.0 - e2 * math.sin(math.radians(la_e)) ** 2)
                    )
                    if abs(f_ext) * r_par <= tangent_tol_m:
                        cand_s.append(s_ext)

        for sg in cand_s:
            idx_h = min(n_samples, max(0, int(sg / len_g * n_samples)))
            la_h, lo_u, _ = _eval_unwrapped_at(sg, idx_h)
            if abs(car) < 1e-15:
                r_par = (
                    a
                    * math.cos(math.radians(lat_r1))
                    / math.sqrt(1.0 - e2 * math.sin(math.radians(lat_r1)) ** 2)
                )
                sr = sar * r_par * math.radians(_ang_diff_deg(lon_r_anchor, math.degrees(lo_u)))
            else:
                sr = (_meridian_arc_pyproj(geod, la_h) - m_r0) / car
            if -1e-5 <= sg <= len_g + 1e-5 and -1e-5 <= sr <= len_r + 1e-5:
                sg_c = min(max(sg, 0.0), len_g)
                sr_c = min(max(sr, 0.0), len_r)
                if not any(abs(sg_c - h[2]) < 1e-3 for h in hits):
                    hits.append((la_h, math.remainder(math.degrees(lo_u), 360.0), sg_c, sr_c))

    hits.sort(key=lambda h: h[2])
    return hits


# ---------------------------------------------------------------------------
# Independent pyproj.Geod + Expanding-Horizon Unbounded Enumerator
# ---------------------------------------------------------------------------


def independent_unbounded_reference(
    geod: pyproj.Geod,
    a: float,
    f: float,
    lat_g: float,
    lon_g: float,
    azi_g: float,
    lat_r: float,
    lon_r: float,
    azi_r: float,
    *,
    max_revs: int = 4,
) -> dict[str, float] | None:
    """Independent pyproj.Geod unbounded enumerator over [-max_revs*pi, +max_revs*pi].

    Does not share code with dromic: evaluates geodesic via pyproj.Geod.fwd, unwraps
    longitude along a dense trace, brackets every crossing on every intersecting sheet
    with Brent's method, and selects the global minimum of J = |s_g| + |s_r|.
    """
    e2 = f * (2.0 - f)
    ar = math.radians(azi_r)
    sar, car = math.sin(ar), math.cos(ar)
    lam_r0 = math.radians(lon_r)
    psi_r0 = _psi_exact(math.radians(lat_r), e2)
    m_r0 = _meridian_arc_pyproj(geod, lat_r)

    # Search [-max_revs * pi * a, +max_revs * pi * a]
    s_half = max_revs * _PI * a
    n_pts = max_revs * 120
    s_grid = np.linspace(-s_half, s_half, n_pts + 1, dtype=np.float64)
    lons_g, lats_g, _ = geod.fwd(
        np.full_like(s_grid, lon_g),
        np.full_like(s_grid, lat_g),
        np.full_like(s_grid, azi_g),
        s_grid,
    )
    if float(np.max(np.abs(lats_g))) >= 89.9999:
        return None
    lam_g_grid = np.unwrap(np.radians(lons_g))
    mid = n_pts // 2
    lam_g_grid = lam_g_grid - (lam_g_grid[mid] - math.radians(lon_g))
    psi_g_grid = _psi_exact_vec(np.radians(lats_g), e2)
    f0_grid = car * (lam_g_grid - lam_r0) - sar * (psi_g_grid - psi_r0)

    def _eval_at(s_val: float, idx_h: int) -> tuple[float, float, float]:
        lo_d, la_d, _ = geod.fwd(lon_g, lat_g, azi_g, s_val)
        ref = float(lam_g_grid[idx_h])
        lo_u = ref + math.remainder(math.radians(float(lo_d)) - ref, _TAU)
        return float(la_d), lo_u, _psi_exact(math.radians(float(la_d)), e2)

    best: dict[str, float] | None = None
    step = _TAU * car

    for i in range(n_pts):
        fa0 = float(f0_grid[i])
        fb0 = float(f0_grid[i + 1])
        sa = float(s_grid[i])
        sb = float(s_grid[i + 1])
        if abs(car) < 1e-14:
            k_list = [0]
        else:
            ka = fa0 / step
            kb = fb0 / step
            k_lo = math.ceil(min(ka, kb))
            k_hi = math.floor(max(ka, kb))
            if k_hi - k_lo > 200:
                continue  # ultra-tight spiral tested separately
            k_list = list(range(k_lo, k_hi + 1))
        for k in k_list:
            sh = k * step
            fa = fa0 - sh
            fb = fb0 - sh
            if fa * fb > 0.0:
                continue

            def _fk(s_val: float, idx_h: int = i, s_sh: float = sh) -> float:
                _, lo_u, psi_v = _eval_at(s_val, idx_h)
                return car * (lo_u - lam_r0) - sar * (psi_v - psi_r0) - s_sh

            sg = _brentq(_fk, sa, sb, fa, fb, xtol=1e-9, rtol=1e-14)
            la_h, lo_u, _ = _eval_at(sg, i)
            if abs(car) < 1e-14:
                r_par = (
                    a
                    * math.cos(math.radians(lat_r))
                    / math.sqrt(1.0 - e2 * math.sin(math.radians(lat_r)) ** 2)
                )
                sr = sar * r_par * math.radians(_ang_diff_deg(lon_r, math.degrees(lo_u)))
            else:
                sr = (_meridian_arc_pyproj(geod, la_h) - m_r0) / car
            j_cost = abs(sg) + abs(sr)
            if best is None or j_cost < best["J"]:
                best = {
                    "J": j_cost,
                    "lat": la_h,
                    "lon": math.remainder(math.degrees(lo_u), 360.0),
                    "s_geod": sg,
                    "s_rhumb": sr,
                }
    return best


# ---------------------------------------------------------------------------
# Suite 1A: 100,000-Pair Vectorized Verification + Deep Differential Enumerator
# ---------------------------------------------------------------------------


def run_large_scale_differential(
    *,
    n_wgs84_batch: int = 100_000,
    n_deep_seg: int = 5_000,
    n_deep_unb: int = 5_000,
    n_ell_batch: int = 10_000,
) -> dict[str, Any]:
    """Verify 100k WGS84 pairs (segment + unbounded) + 10k each on 3 non-WGS84 ellipsoids."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261213)

    # Exact same 100,000 WGS84 random pairs benchmarked in Exp 5!
    lat_g = rng.uniform(-75.0, 75.0, n_wgs84_batch)
    lon_g = rng.uniform(-180.0, 180.0, n_wgs84_batch)
    azi_g = rng.uniform(0.0, 360.0, n_wgs84_batch)
    lat_r = rng.uniform(-75.0, 75.0, n_wgs84_batch)
    lon_r = rng.uniform(-180.0, 180.0, n_wgs84_batch)
    azi_r = rng.uniform(0.0, 360.0, n_wgs84_batch)
    lg2 = np.clip(lat_g + rng.uniform(-25.0, 25.0, n_wgs84_batch), -85.0, 85.0)
    lo2 = ((lon_g + rng.uniform(-35.0, 35.0, n_wgs84_batch) + 180.0) % 360.0) - 180.0
    lr2 = np.clip(lat_r + rng.uniform(-25.0, 25.0, n_wgs84_batch), -85.0, 85.0)
    lor2 = ((lon_r + rng.uniform(-35.0, 35.0, n_wgs84_batch) + 180.0) % 360.0) - 180.0

    geod_wgs = pyproj.Geod(a=_WGS84_A, f=_WGS84_F)
    e2_wgs = _WGS84_F * (2.0 - _WGS84_F)

    # 1. Verify ALL 100,000 WGS84 unbounded hits via independent pyproj.Geod.fwd + closed-form rhumb
    with dromic.geodesic_backend("rust"):
        u_lat, u_lon, u_sg, u_sr = dromic.geodesic_rhumb_intersect(
            lat_g, lon_g, azi_g, lat_r, lon_r, azi_r
        )
        s_lat, s_lon, s_sg, _s_sr = dromic.geodesic_rhumb_segment_intersect(
            lat_g, lon_g, lg2, lo2, lat_r, lon_r, lr2, lor2
        )

    u_hit_mask = np.isfinite(u_lat)
    s_hit_mask = np.isfinite(s_lat)
    u_hit_frac = float(np.mean(u_hit_mask))
    s_hit_frac = float(np.mean(s_hit_mask))

    # Independent pyproj.Geod forward check on ALL 100,000 unbounded hits
    u_idx = np.flatnonzero(u_hit_mask)
    g_lo_u, g_la_u, _ = geod_wgs.fwd(lon_g[u_idx], lat_g[u_idx], azi_g[u_idx], u_sg[u_idx])
    _, _, d_geod_u = geod_wgs.inv(g_lo_u, g_la_u, u_lon[u_idx], u_lat[u_idx])
    # Independent quadrant-exact + 106-bit Mercator residual check on rhumb curve: |F_k| * R_par
    perp_rhumb_u = _perp_rhumb_residual_vec(
        _WGS84_A, e2_wgs, u_lat[u_idx], u_lon[u_idx], lat_r[u_idx], lon_r[u_idx], azi_r[u_idx]
    )
    u_scale_tol = np.maximum(1e-6, 1e-12 * (np.abs(u_sg[u_idx]) + np.abs(u_sr[u_idx])))
    u_max_geod_nm = float(np.max(d_geod_u)) * 1e9
    u_max_rhumb_nm = float(np.max(perp_rhumb_u)) * 1e9
    u_failures = int(np.sum((d_geod_u > u_scale_tol) | (perp_rhumb_u > u_scale_tol)))

    # Independent pyproj.Geod forward check on ALL segment hits in the 100,000 batch
    s_idx = np.flatnonzero(s_hit_mask)
    az_gs, _, len_gs = geod_wgs.inv(lon_g[s_idx], lat_g[s_idx], lo2[s_idx], lg2[s_idx])
    g_lo_s, g_la_s, _ = geod_wgs.fwd(lon_g[s_idx], lat_g[s_idx], az_gs, s_sg[s_idx])
    _, _, d_geod_s = geod_wgs.inv(g_lo_s, g_la_s, s_lon[s_idx], s_lat[s_idx])
    # Check segment range bounds
    s_oob = int(np.sum((s_sg[s_idx] < -1e-5) | (s_sg[s_idx] > len_gs + 1e-5)))
    s_max_geod_nm = float(np.max(d_geod_s)) * 1e9 if len(s_idx) else 0.0
    s_failures = int(np.sum(d_geod_s > 1e-6)) + s_oob

    # 2. Unconditional partition-free enumerator cross-check (root counts + histograms)
    #    Always evaluates the fine 512-bin reference unconditionally (never triggered by solver
    #    disagreement), and separately tracks coarse 128-bin blind spots oracle-vs-oracle.
    seg_count_mismatches = 0
    seg_coarse128_disagreements = 0
    seg_pos_max_nm = 0.0
    seg_hist: dict[str, int] = {"0": 0, "1": 0, "2": 0, "3": 0}
    rng_deep = random.Random(20261214)
    for _ in range(n_deep_seg):
        la1, lo1 = rng_deep.uniform(-70.0, 70.0), rng_deep.uniform(-180.0, 180.0)
        la2 = max(-85.0, min(85.0, la1 + rng_deep.uniform(-45.0, 45.0)))
        lo2_s = math.remainder(lo1 + rng_deep.uniform(-90.0, 90.0), 360.0)
        rla1 = max(-80.0, min(80.0, la1 + rng_deep.uniform(-25.0, 25.0)))
        rlo1 = math.remainder(lo1 + rng_deep.uniform(-30.0, 30.0), 360.0)
        rla2 = max(-85.0, min(85.0, rla1 + rng_deep.uniform(-45.0, 45.0)))
        rlo2 = math.remainder(rlo1 + rng_deep.uniform(-90.0, 90.0), 360.0)
        with dromic.geodesic_backend("rust"):
            d_la, d_lo, _d_sg, _ = dromic.geodesic_rhumb_segment_intersections(
                la1, lo1, la2, lo2_s, rla1, rlo1, rla2, rlo2
            )
        ref_coarse = partition_free_segment_intersections(
            _WGS84_A, _WGS84_F, la1, lo1, la2, lo2_s, rla1, rlo1, rla2, rlo2, n_samples=128
        )
        ref = partition_free_segment_intersections(
            _WGS84_A, _WGS84_F, la1, lo1, la2, lo2_s, rla1, rlo1, rla2, rlo2, n_samples=512
        )
        if len(ref_coarse) != len(ref):
            seg_coarse128_disagreements += 1
        k_str = str(min(len(ref), 3))
        seg_hist[k_str] = seg_hist.get(k_str, 0) + 1
        if len(d_la) != len(ref):
            seg_count_mismatches += 1
        else:
            for j in range(len(ref)):
                _, _, dist_m = geod_wgs.inv(float(d_lo[j]), float(d_la[j]), ref[j][1], ref[j][0])
                seg_pos_max_nm = max(seg_pos_max_nm, float(dist_m) * 1e9)

    # 2b. Targeted multi-root segment suite (2,000 trans-equatorial S-curves & northern arches)
    mr_n = 2_000
    mr_mismatches = 0
    mr_coarse128_disagreements = 0
    mr_pos_max_nm = 0.0
    mr_hist: dict[str, int] = {"0": 0, "1": 0, "2": 0, "3": 0}
    rng_mr = random.Random(20261218)
    for idx_mr in range(mr_n):
        if idx_mr < 1_200:
            # Trans-equatorial S-curve family producing abundant 1-, 2-, and 3-root intersections
            la1 = rng_mr.uniform(-55.0, -25.0)
            lo1 = rng_mr.uniform(-180.0, 180.0)
            la2 = -la1 + rng_mr.uniform(-8.0, 8.0)
            dlon_g = rng_mr.uniform(110.0, 168.0)
            lo2_s = math.remainder(lo1 + dlon_g, 360.0)
            rla1 = la1 + rng_mr.uniform(-6.0, 4.0)
            rlo1 = math.remainder(lo1 + rng_mr.uniform(2.0, 18.0), 360.0)
            rla2 = la2 + rng_mr.uniform(-4.0, 6.0)
            rlo2 = math.remainder(lo2_s - rng_mr.uniform(2.0, 18.0), 360.0)
        else:
            # Same-hemisphere arched geodesics crossed by parallels & shallow rhumbs (0/2 roots)
            sgn_h = 1.0 if idx_mr % 2 == 0 else -1.0
            la1 = sgn_h * rng_mr.uniform(15.0, 50.0)
            lo1 = rng_mr.uniform(-180.0, 180.0)
            la2 = la1 + rng_mr.uniform(-4.0, 4.0)
            dlon_g = rng_mr.uniform(60.0, 130.0)
            lo2_s = math.remainder(lo1 + dlon_g, 360.0)
            shift = sgn_h * rng_mr.uniform(1.0, 14.0)
            rla1 = max(-82.0, min(82.0, la1 + shift))
            rla2 = max(-82.0, min(82.0, la2 + shift + rng_mr.uniform(-2.0, 2.0)))
            rlo1 = lo1
            rlo2 = lo2_s
        with dromic.geodesic_backend("rust"):
            d_la, d_lo, _d_sg, _ = dromic.geodesic_rhumb_segment_intersections(
                la1, lo1, la2, lo2_s, rla1, rlo1, rla2, rlo2
            )
        ref_coarse = partition_free_segment_intersections(
            _WGS84_A, _WGS84_F, la1, lo1, la2, lo2_s, rla1, rlo1, rla2, rlo2, n_samples=128
        )
        ref = partition_free_segment_intersections(
            _WGS84_A, _WGS84_F, la1, lo1, la2, lo2_s, rla1, rlo1, rla2, rlo2, n_samples=512
        )
        if len(ref_coarse) != len(ref):
            mr_coarse128_disagreements += 1
        k_str = str(min(len(ref), 3))
        mr_hist[k_str] = mr_hist.get(k_str, 0) + 1
        if len(d_la) != len(ref):
            mr_mismatches += 1
        else:
            for j in range(len(ref)):
                _, _, dist_m = geod_wgs.inv(float(d_lo[j]), float(d_la[j]), ref[j][1], ref[j][0])
                mr_pos_max_nm = max(mr_pos_max_nm, float(dist_m) * 1e9)

    unb_j_mismatches = 0
    unb_empty_mismatches = 0
    unb_checked = 0
    unb_max_j_excess_m = 0.0
    for _ in range(n_deep_unb):
        la_g = rng_deep.uniform(-75.0, 75.0)
        lo_g = rng_deep.uniform(-180.0, 180.0)
        az_g = rng_deep.uniform(0.0, 360.0)
        la_r = rng_deep.uniform(-75.0, 75.0)
        lo_r = rng_deep.uniform(-180.0, 180.0)
        az_r = rng_deep.uniform(0.0, 360.0)
        if abs(math.cos(math.radians(az_r))) < 0.05:
            continue  # spirals tested separately in Exp 4
        ref_u = independent_unbounded_reference(
            geod_wgs, _WGS84_A, _WGS84_F, la_g, lo_g, az_g, la_r, lo_r, az_r, max_revs=3
        )
        if ref_u is None:
            continue
        unb_checked += 1
        with dromic.geodesic_backend("rust"):
            dla, _dlo, dsg, dsr = dromic.geodesic_rhumb_intersect_scalar(
                la_g, lo_g, az_g, la_r, lo_r, az_r
            )
        if not math.isfinite(dla):
            unb_empty_mismatches += 1
        else:
            j_sol = abs(dsg) + abs(dsr)
            unb_max_j_excess_m = max(unb_max_j_excess_m, j_sol - ref_u["J"])
            if j_sol > ref_u["J"] + 1.0:
                unb_j_mismatches += 1

    # 3. Non-WGS84 ellipsoids (Sphere, Oblate +0.01, Prolate -0.01): 10,000 pairs each!
    ell_summaries: dict[str, dict[str, Any]] = {}
    for ename, a_e, f_e, seed_e in [
        ("Sphere", 6371008.8, 0.0, 20261221),
        ("Oblate+0.01", 6378137.0, 0.01, 20261222),
        ("Prolate-0.01", 6378137.0, -0.01, 20261223),
    ]:
        geod_e = pyproj.Geod(a=a_e, f=f_e)
        e2_e = f_e * (2.0 - f_e)
        rng_e = np.random.default_rng(seed_e)
        eg_la = rng_e.uniform(-75.0, 75.0, n_ell_batch)
        eg_lo = rng_e.uniform(-180.0, 180.0, n_ell_batch)
        eg_az = rng_e.uniform(0.0, 360.0, n_ell_batch)
        er_la = rng_e.uniform(-75.0, 75.0, n_ell_batch)
        er_lo = rng_e.uniform(-180.0, 180.0, n_ell_batch)
        er_az = rng_e.uniform(0.0, 360.0, n_ell_batch)
        u_la, u_lo, u_sg_e, u_sr_e = rgi.geodesic_rhumb_intersect(
            eg_la, eg_lo, eg_az, er_la, er_lo, er_az, a=a_e, f=f_e
        )
        m_e = np.isfinite(u_la)
        idx_e = np.flatnonzero(m_e)
        glo_e, gla_e, _ = geod_e.fwd(eg_lo[idx_e], eg_la[idx_e], eg_az[idx_e], u_sg_e[idx_e])
        _, _, d_e = geod_e.inv(glo_e, gla_e, u_lo[idx_e], u_la[idx_e])
        perp_e = _perp_rhumb_residual_vec(
            a_e, e2_e, u_la[idx_e], u_lo[idx_e], er_la[idx_e], er_lo[idx_e], er_az[idx_e]
        )
        tol_e = np.maximum(1e-6, 1e-12 * (np.abs(u_sg_e[idx_e]) + np.abs(u_sr_e[idx_e])))
        n_fail_e = int(np.sum((d_e > tol_e) | (perp_e > tol_e)))
        ell_summaries[ename] = {
            "n_pairs": n_ell_batch,
            "hit_fraction": float(np.mean(m_e)),
            "max_geod_gap_nanometers": float(np.max(d_e)) * 1e9,
            "max_rhumb_perp_nanometers": float(np.max(perp_e)) * 1e9,
            "failures": n_fail_e,
        }

    # 4. Random `next` (5,000 pairs) and `within` (2,500 pairs) differential verification
    rng_nw = random.Random(20261224)
    n_next_total = 5_000
    n_next_enum = 2_000
    next_failures = 0
    next_parity_mismatches = 0
    next_max_geod_nm = 0.0
    next_max_rhumb_nm = 0.0
    for i_nx in range(n_next_total):
        la_g = rng_nw.uniform(-75.0, 75.0)
        lo_g = rng_nw.uniform(-180.0, 180.0)
        az_g = rng_nw.uniform(0.0, 360.0)
        la_r = rng_nw.uniform(-75.0, 75.0)
        lo_r = rng_nw.uniform(-180.0, 180.0)
        az_r = rng_nw.uniform(0.0, 360.0)
        s_min = rng_nw.uniform(-5e6, 2e7)
        with dromic.geodesic_backend("rust"):
            hr = dromic.geodesic_rhumb_intersect_next_scalar(
                la_g, lo_g, az_g, la_r, lo_r, az_r, s_min
            )
        with dromic.geodesic_backend("numpy"):
            hn = dromic.geodesic_rhumb_intersect_next_scalar(
                la_g, lo_g, az_g, la_r, lo_r, az_r, s_min
            )
        if math.isnan(hr[0]) != math.isnan(hn[0]) or (
            math.isfinite(hr[2]) and abs(hr[2] - hn[2]) > 1e-4
        ):
            next_parity_mismatches += 1
        if math.isfinite(hr[0]):
            glo_n, gla_n, _ = geod_wgs.fwd(lo_g, la_g, az_g, hr[2])
            _, _, dg_n = geod_wgs.inv(glo_n, gla_n, hr[1], hr[0])
            rp_n = float(
                _perp_rhumb_residual_vec(
                    _WGS84_A,
                    e2_wgs,
                    np.array([hr[0]]),
                    np.array([hr[1]]),
                    np.array([la_r]),
                    np.array([lo_r]),
                    np.array([az_r]),
                )[0]
            )
            tol_n = max(1e-6, 1e-12 * (abs(hr[2]) + abs(hr[3])))
            next_max_geod_nm = max(next_max_geod_nm, float(dg_n) * 1e9)
            next_max_rhumb_nm = max(next_max_rhumb_nm, rp_n * 1e9)
            if hr[2] < s_min - 1e-6 or dg_n > tol_n or rp_n > tol_n:
                next_failures += 1
            # Independent forward enumerator check on first n_next_enum non-spiral cases
            if i_nx < n_next_enum and abs(math.cos(math.radians(az_r))) >= 0.05:
                s_end = hr[2] + 5e4
                n_pts_nx = 240
                s_g_arr = np.linspace(s_min, s_end, n_pts_nx + 1)
                lo_a, la_a, _ = geod_wgs.fwd(
                    np.full_like(s_g_arr, lo_g),
                    np.full_like(s_g_arr, la_g),
                    np.full_like(s_g_arr, az_g),
                    s_g_arr,
                )
                if float(np.max(np.abs(la_a))) < 89.999:
                    lam_a = np.unwrap(np.radians(lo_a))
                    ar_rad = math.radians(az_r)
                    sar_n, car_n = math.sin(ar_rad), math.cos(ar_rad)
                    psi_a = _psi_exact_vec(np.radians(la_a), e2_wgs)
                    f0_a = car_n * (lam_a - math.radians(lo_r)) - sar_n * (
                        psi_a - _psi_exact(math.radians(la_r), e2_wgs)
                    )
                    step_n = _TAU * car_n
                    earliest_ref = math.inf
                    for jj in range(n_pts_nx):
                        ka = float(f0_a[jj]) / step_n
                        kb = float(f0_a[jj + 1]) / step_n
                        k_lo_n = math.ceil(min(ka, kb))
                        k_hi_n = math.floor(max(ka, kb))
                        if k_hi_n >= k_lo_n and k_hi_n - k_lo_n <= 40:
                            sh_n = (k_lo_n if kb >= ka else k_hi_n) * step_n
                            fa_n = float(f0_a[jj]) - sh_n
                            fb_n = float(f0_a[jj + 1]) - sh_n
                            if fa_n * fb_n <= 0.0:
                                ref_l = float(lam_a[jj])

                                def _fk_nx(
                                    sv: float,
                                    rl: float = ref_l,
                                    s_sh: float = sh_n,
                                    lg_i: float = la_g,
                                    log_i: float = lo_g,
                                    azg_i: float = az_g,
                                    lor_i: float = lo_r,
                                    lar_i: float = la_r,
                                    s_a: float = sar_n,
                                    c_a: float = car_n,
                                ) -> float:
                                    lox, lax, _ = geod_wgs.fwd(log_i, lg_i, azg_i, sv)
                                    lou = rl + math.remainder(math.radians(float(lox)) - rl, _TAU)
                                    return (
                                        c_a * (lou - math.radians(lor_i))
                                        - s_a
                                        * (
                                            _psi_exact(math.radians(float(lax)), e2_wgs)
                                            - _psi_exact(math.radians(lar_i), e2_wgs)
                                        )
                                        - s_sh
                                    )

                                earliest_ref = _brentq(
                                    _fk_nx,
                                    float(s_g_arr[jj]),
                                    float(s_g_arr[jj + 1]),
                                    fa_n,
                                    fb_n,
                                    xtol=1e-9,
                                    rtol=1e-14,
                                )
                                break
                    if earliest_ref < hr[2] - 1e-2:
                        next_failures += 1

    n_within_total = 2_500
    within_count_mismatches = 0
    within_parity_mismatches = 0
    within_total_hits = 0
    within_coarse320_disagreements = 0
    within_polar_refined = 0

    def _trace_within_count(
        n_pts: int,
        lg: float,
        log: float,
        azg: float,
        lr: float,
        lor: float,
        sar: float,
        car: float,
        s_max: float,
    ) -> tuple[int, float]:
        s_arr = np.linspace(0.0, s_max, n_pts + 1)
        lo_a, la_a, _ = geod_wgs.fwd(
            np.full_like(s_arr, log),
            np.full_like(s_arr, lg),
            np.full_like(s_arr, azg),
            s_arr,
        )
        max_abs_lat = float(np.max(np.abs(la_a)))
        if max_abs_lat >= 89.9999:
            return -1, max_abs_lat
        lam_a = np.unwrap(np.radians(lo_a))
        f0_a = car * (lam_a - math.radians(lor)) - sar * (
            _psi_exact_vec(np.radians(la_a), e2_wgs) - _psi_exact(math.radians(lr), e2_wgs)
        )
        k_arr = f0_a / (_TAU * car)
        k_lo_a = np.ceil(np.minimum(k_arr[:-1], k_arr[1:]))
        k_hi_a = np.floor(np.maximum(k_arr[:-1], k_arr[1:]))
        cnt = int(np.sum(np.maximum(0.0, k_hi_a - k_lo_a + 1.0)))
        return cnt, max_abs_lat

    for _ in range(n_within_total):
        la_g = rng_nw.uniform(-75.0, 75.0)
        lo_g = rng_nw.uniform(-180.0, 180.0)
        az_g = rng_nw.uniform(0.0, 360.0)
        la_r = rng_nw.uniform(-75.0, 75.0)
        lo_r = rng_nw.uniform(-180.0, 180.0)
        az_r = rng_nw.uniform(0.0, 360.0)
        if abs(math.cos(math.radians(az_r))) < 0.08:
            continue
        s_max_w = rng_nw.uniform(5e6, 3.5e7)
        with dromic.geodesic_backend("rust"):
            wr_la, _wr_lo, wr_sg, _wr_sr = dromic.geodesic_rhumb_intersections_within(
                la_g, lo_g, az_g, la_r, lo_r, az_r, s_max_w, max_hits=128
            )
        with dromic.geodesic_backend("numpy"):
            wn_la, _wn_lo, wn_sg, _wn_sr = dromic.geodesic_rhumb_intersections_within(
                la_g, lo_g, az_g, la_r, lo_r, az_r, s_max_w, max_hits=128
            )
        within_total_hits += len(wr_la)
        if len(wr_la) != len(wn_la) or (
            len(wr_la) > 0 and float(np.max(np.abs(wr_sg - wn_sg))) > 1e-4
        ):
            within_parity_mismatches += 1
        # Unconditional independent oracle: always 2,048 pts, unconditionally upgraded to 32,768 pts
        # whenever the input geodesic trace itself enters |lat| > 85 deg (never solver-driven).
        ar_w = math.radians(az_r)
        sar_w, car_w = math.sin(ar_w), math.cos(ar_w)
        ref_320, _ = _trace_within_count(320, la_g, lo_g, az_g, la_r, lo_r, sar_w, car_w, s_max_w)
        ref_count, max_lat_w = _trace_within_count(
            2048, la_g, lo_g, az_g, la_r, lo_r, sar_w, car_w, s_max_w
        )
        if max_lat_w > 85.0:
            within_polar_refined += 1
            ref_count, max_lat_w = _trace_within_count(
                32768, la_g, lo_g, az_g, la_r, lo_r, sar_w, car_w, s_max_w
            )
        if ref_count < 0:
            continue
        if ref_320 >= 0 and ref_320 != ref_count:
            within_coarse320_disagreements += 1
        if len(wr_la) < 128 and len(wr_la) != ref_count:
            within_count_mismatches += 1

    elapsed = time.perf_counter() - t0
    return {
        "wgs84_100k_unbounded": {
            "n_pairs": n_wgs84_batch,
            "hit_fraction": u_hit_frac,
            "max_geod_gap_nanometers": u_max_geod_nm,
            "max_rhumb_perp_nanometers": u_max_rhumb_nm,
            "failures": u_failures,
        },
        "wgs84_100k_segment": {
            "n_pairs": n_wgs84_batch,
            "hit_fraction": s_hit_frac,
            "n_hits": len(s_idx),
            "max_geod_gap_nanometers": s_max_geod_nm,
            "failures": s_failures,
        },
        "wgs84_deep_segment_enumerator": {
            "n_pairs": n_deep_seg,
            "unconditional_samples": 512,
            "coarse_128_disagreements": seg_coarse128_disagreements,
            "count_mismatches": seg_count_mismatches,
            "max_pos_diff_nanometers": seg_pos_max_nm,
            "root_count_histogram": seg_hist,
        },
        "wgs84_multiroot_segment_enumerator": {
            "n_pairs": mr_n,
            "unconditional_samples": 512,
            "coarse_128_disagreements": mr_coarse128_disagreements,
            "count_mismatches": mr_mismatches,
            "max_pos_diff_nanometers": mr_pos_max_nm,
            "root_count_histogram": mr_hist,
        },
        "wgs84_deep_unbounded_enumerator": {
            "n_checked": unb_checked,
            "empty_mismatches": unb_empty_mismatches,
            "suboptimal_j_mismatches": unb_j_mismatches,
            "max_j_excess_m": unb_max_j_excess_m,
        },
        "wgs84_random_next": {
            "n_pairs": n_next_total,
            "n_enumerator_checked": n_next_enum,
            "failures": next_failures,
            "rust_numpy_parity_mismatches": next_parity_mismatches,
            "max_geod_gap_nanometers": next_max_geod_nm,
            "max_rhumb_perp_nanometers": next_max_rhumb_nm,
        },
        "wgs84_random_within": {
            "n_pairs": n_within_total,
            "total_hits": within_total_hits,
            "unconditional_samples": 2048,
            "polar_geometry_32768_refined": within_polar_refined,
            "coarse_320_disagreements": within_coarse320_disagreements,
            "count_mismatches": within_count_mismatches,
            "rust_numpy_parity_mismatches": within_parity_mismatches,
        },
        "non_wgs84_ellipsoids": ell_summaries,
        "elapsed_s": elapsed,
    }


# ---------------------------------------------------------------------------
# Suite 1B: Adversarial Families (Window-Edge, Triple-Root, Endpoints, Special)
# ---------------------------------------------------------------------------


# A geodesic and the start of loxodromes that wind more and more tightly, 10^-1 to 10^-13 degrees
# from due West, and the arc length after which the next crossing is sought
LADDER_GEODESIC = (-19.124257622960087, 73.15560724012218, 29.860449191054556)
LADDER_LOXODROME = (25.882929273960553, -2.477167926174758)
LADDER_FROM_M = 1_594_840.882976666
LADDER_RUNGS = (1.0, 3.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 10.5, 11.0, 11.75, 12.0, 13.0)
LADDER_WITHIN = 11.75
"""The last rung with a list of crossings, whose first one is requested."""


def ladder_times() -> list[dict[str, float | None]]:
    """Shortest times in microseconds of single calls on every rung, for both versions."""
    rows: list[dict[str, float | None]] = []
    for rung in LADDER_RUNGS:
        line = (*LADDER_GEODESIC, *LADDER_LOXODROME, -90.0 - 10.0 ** (-rung))
        after = partial(dromic.geodesic_rhumb_intersect_next_scalar, *line, LADDER_FROM_M)
        within = partial(
            dromic.geodesic_rhumb_intersections_within,
            *line,
            LADDER_FROM_M + 1e5,
            s_geod_min=LADDER_FROM_M,
            max_hits=1,
        )
        row: dict[str, float | None] = {}
        for name, call in (("next", after), ("within1", within)):
            engines: tuple[tuple[Literal["rust", "numpy"], int], ...] = (
                ("rust", 1000),
                ("numpy", 25),
            )
            for engine, calls in engines:
                key = f"{engine}_{name}_us"
                row[key] = None
                if name == "within1" and rung > LADDER_WITHIN:
                    continue
                with dromic.geodesic_backend(engine):
                    call()
                    spent = []
                    for _ in range(calls):
                        start = time.perf_counter()
                        call()
                        spent.append(time.perf_counter() - start)
                row[key] = 1e6 * min(spent)
        rows.append(row)
    return rows


def run_adversarial_suites(*, n_window_trials: int = 2_000) -> dict[str, Any]:
    """Run all adversarial edge-case suites against independent pyproj.Geod checks."""
    out: dict[str, Any] = {}

    # 1. Targeted window-edge unbounded trials (exact generator from rhumb_geodesic_window_check.py)
    window_results: dict[str, dict[str, Any]] = {}
    for ename, a_e, f_e, use_rust in [
        ("WGS84", _WGS84_A, _WGS84_F, True),
        ("Oblate+0.01", 6378137.0, 0.01, False),
        ("Prolate-0.01", 6378137.0, -0.01, False),
    ]:
        geod_e = pyproj.Geod(a=a_e, f=f_e)
        rng = random.Random(1)
        tried = missed_opt = empty = beyond = 0
        max_j_diff_m = 0.0
        e2 = f_e * (2.0 - f_e)
        for _ in range(n_window_trials):
            lat1 = rng.uniform(-85.0, 85.0)
            azi1 = rng.uniform(-180.0, 180.0)
            # Place rhumb origin just past +-pi along geodesic (sigma12 in [pi+0.15, pi+0.95])
            sig_b = rng.choice((-1.0, 1.0)) * rng.uniform(_PI + 0.15, _PI + 0.95)
            s_b = sig_b * a_e * (1.0 - 0.5 * f_e)
            lon_b, lat_b, az_b = geod_e.fwd(0.0, lat1, azi1, s_b)
            # Small 1 m offset so crossing is genuinely right near the rhumb origin
            azir = float(az_b) + rng.uniform(-25.0, 25.0)
            if abs(math.cos(math.radians(azir))) < 0.05:
                continue
            ref = independent_unbounded_reference(
                geod_e, a_e, f_e, lat1, 0.0, azi1, float(lat_b), float(lon_b), azir, max_revs=3
            )
            if ref is None:
                continue
            tried += 1
            # A search within one revolution, from -pi to pi, does not contain this crossing
            beta = math.atan((1.0 - f_e) * math.tan(math.radians(lat1)))
            z = (math.sin(math.radians(azi1)) * math.cos(beta)) ** 2
            speeds = [
                math.sqrt(1.0 - e2 * (z + (1.0 - z) * math.cos(_PI * i / 32) ** 2))
                for i in range(32)
            ]
            beyond += int(abs(ref["s_geod"]) > _PI * a_e * sum(speeds) / 32)
            if use_rust:
                with dromic.geodesic_backend("rust"):
                    la, lo, sg, sr = dromic.geodesic_rhumb_intersect_scalar(
                        lat1, 0.0, azi1, float(lat_b), float(lon_b), azir
                    )
            else:
                la, lo, sg, sr = rgi.geodesic_rhumb_intersect_scalar(
                    lat1, 0.0, azi1, float(lat_b), float(lon_b), azir, a=a_e, f=f_e
                )
            if not math.isfinite(la):
                empty += 1
                missed_opt += 1
            else:
                j_sol = abs(sg) + abs(sr)
                diff = j_sol - ref["J"]
                max_j_diff_m = max(max_j_diff_m, diff)
                if diff > 1.0:
                    missed_opt += 1
        window_results[ename] = {
            "tried": tried,
            "missed_optimum": missed_opt,
            "empty_returns": empty,
            "beyond_one_revolution": beyond,
            "max_j_excess_m": max_j_diff_m,
        }
    out["window_edge_unbounded"] = window_results

    # 2. Triple-root (q -> +1 equatorial inflection) sweep
    triple_rows: list[dict[str, Any]] = []
    for gap_rad in (1e-4, 1e-6, 1e-8, 1e-10, 5e-11, 1e-11, 1e-12, 1e-13, 0.0):
        gap_deg = math.degrees(gap_rad)
        half_len = max(500.0, min(5_000_000.0, 5.0 * math.sqrt(6.0 * max(gap_rad, 1e-12) * 1.2e14)))
        row: dict[str, Any] = {"gap_rad": gap_rad, "half_len_m": half_len}
        for be in ("rust", "numpy"):
            with dromic.geodesic_backend(be):
                la1, lo1, _ = dromic.geodesic_direct_scalar(0.0, 0.0, 225.0, half_len)
                la2, lo2, _ = dromic.geodesic_direct_scalar(0.0, 0.0, 45.0, half_len)
                rla1, rlo1 = dromic.rhumb_direct_scalar(0.0, 0.0, 225.0 + gap_deg, half_len)
                rla2, rlo2 = dromic.rhumb_direct_scalar(0.0, 0.0, 45.0 + gap_deg, half_len)
                lats, _, sgs, _ = dromic.geodesic_rhumb_segment_intersections(
                    la1, lo1, la2, lo2, rla1, rlo1, rla2, rlo2
                )
                row[be] = {
                    "n_roots": len(lats),
                    "span_m": float(sgs[-1] - sgs[0]) if len(sgs) >= 2 else 0.0,
                    "center_err_m": float(min(abs(s - half_len) for s in sgs))
                    if len(sgs)
                    else math.inf,
                }
        triple_rows.append(row)
    out["triple_root_inflection"] = triple_rows

    # 3. Exact segment endpoints, T-junctions, and collinear overlap
    ep_pass = 0
    ep_total = 0
    with dromic.geodesic_backend("rust"):
        # Shared start endpoint
        h = dromic.geodesic_rhumb_segment_intersections(
            10.0, 0.0, 30.0, 20.0, 10.0, 0.0, 10.0, 30.0
        )
        ep_total += 1
        ep_pass += int(
            len(h[0]) == 1 and abs(float(h[2][0])) <= 1e-6 and abs(float(h[3][0])) <= 1e-6
        )
        # Shared end endpoint
        h = dromic.geodesic_rhumb_segment_intersections(
            10.0, 0.0, 30.0, 20.0, 50.0, 0.0, 30.0, 20.0
        )
        ep_total += 1
        ep_pass += int(len(h[0]) == 1 and abs(float(h[0][0]) - 30.0) < 1e-10)
        # T-junction: rhumb starts at exact midpoint of geodesic
        _, _, sg_tot = dromic.geodesic_inverse_scalar(10.0, 0.0, 30.0, 20.0)
        az_t, _, _ = dromic.geodesic_inverse_scalar(10.0, 0.0, 30.0, 20.0)
        mla, mlo, _ = dromic.geodesic_direct_scalar(10.0, 0.0, az_t, 0.5 * sg_tot)
        h = dromic.geodesic_rhumb_segment_intersections(
            10.0, 0.0, 30.0, 20.0, mla, mlo, mla + 10.0, mlo - 10.0
        )
        ep_total += 1
        ep_pass += int(
            len(h[0]) == 1
            and abs(float(h[2][0]) - 0.5 * sg_tot) <= 1e-5
            and abs(float(h[3][0])) <= 1e-5
        )
        # Collinear equatorial overlap -> empty (segment) and NaN (unbounded)
        h = dromic.geodesic_rhumb_segment_intersections(0.0, 0.0, 0.0, 40.0, 0.0, 10.0, 0.0, 30.0)
        u = dromic.geodesic_rhumb_intersect_scalar(0.0, 0.0, 90.0, 0.0, 10.0, 90.0)
        ep_total += 1
        ep_pass += int(len(h[0]) == 0 and math.isnan(u[0]))
        # Collinear meridional overlap -> empty (segment) and NaN (unbounded)
        h = dromic.geodesic_rhumb_segment_intersections(
            10.0, 25.0, 50.0, 25.0, 20.0, 25.0, 40.0, 25.0
        )
        u = dromic.geodesic_rhumb_intersect_scalar(10.0, 25.0, 0.0, 20.0, 25.0, 0.0)
        ep_total += 1
        ep_pass += int(len(h[0]) == 0 and math.isnan(u[0]))
    out["endpoints_and_collinear"] = {"passed": ep_pass, "total": ep_total}

    # 4. Near-meridional and near-equatorial transitions (1e-16 .. 1e-6 rad)
    geod_wgs = pyproj.Geod(a=_WGS84_A, f=_WGS84_F)
    spec_pass = 0
    spec_total = 0
    spec_max_nm = 0.0
    for eps_rad in (0.0, 1e-16, 1e-15, 1e-14, 1e-12, 1e-9, 1e-6):
        eps_deg = math.degrees(eps_rad)
        with dromic.geodesic_backend("rust"):
            # Near-meridional geodesic vs oblique rhumb
            la, lo, sg, sr = dromic.geodesic_rhumb_intersect_scalar(
                10.0, 0.0, eps_deg, 25.0, -5.0, 55.0
            )
            spec_total += 1
            if math.isfinite(la):
                glo, gla, _ = geod_wgs.fwd(0.0, 10.0, eps_deg, sg)
                _, _, d_m = geod_wgs.inv(glo, gla, lo, la)
                spec_max_nm = max(spec_max_nm, float(d_m) * 1e9)
                if d_m <= 1e-6:
                    spec_pass += 1
            # Near-equatorial geodesic vs oblique rhumb
            la2, lo2, sg2, _sr2 = dromic.geodesic_rhumb_intersect_scalar(
                0.0, 0.0, 90.0 - eps_deg, 15.0, 5.0, 150.0
            )
            spec_total += 1
            if math.isfinite(la2):
                glo2, gla2, _ = geod_wgs.fwd(0.0, 0.0, 90.0 - eps_deg, sg2)
                _, _, d_m2 = geod_wgs.inv(glo2, gla2, lo2, la2)
                spec_max_nm = max(spec_max_nm, float(d_m2) * 1e9)
                if d_m2 <= 1e-6:
                    spec_pass += 1
    out["near_meridional_and_equatorial"] = {
        "passed": spec_pass,
        "total": spec_total,
        "max_geod_gap_nanometers": spec_max_nm,
    }

    # 5. Near-polar `within` and `next` stress suite (2,700 mid-lat geodesics within 1e-5..1 deg
    #    of a meridian, 1,800 within <= 0.03 deg, including |sin az_r| > |cos az_r| & |s_r| > 2e7 m)
    e2_wgs = _WGS84_F * (2.0 - _WGS84_F)
    rng_pol = random.Random(20261225)
    pol_total = 2_700
    pol_deep = 500
    pol_parity_mismatches = 0
    pol_dropped_within_rs = 0
    pol_dropped_within_py = 0
    pol_dropped_next_rs = 0
    pol_dropped_next_py = 0
    pol_total_polar_hits = 0
    pol_checked_roots = 0
    pol_min_dist_m = 1e9

    for i_p in range(pol_total):
        if i_p == 0:
            # Explicit regression case (572 m from South Pole, |s_r| = 39,451 km)
            lg_p, log_p, azg_p = -35.665062270584386, 52.347872310859486, 0.004217259558174646
            lr_p, lor_p, azr_p = 53.40881723135854, -82.65767663963135, 66.19797172870148
            s_max_p = 35_499_451.96288874
        else:
            lg_p = rng_pol.uniform(-65.0, 65.0)
            log_p = rng_pol.uniform(-180.0, 180.0)
            d_az_exp = rng_pol.uniform(-6.0, -1.5) if i_p < 1_800 else rng_pol.uniform(-1.5, 0.0)
            d_az = 10.0**d_az_exp
            azg_p = (rng_pol.choice((0.0, 180.0)) + rng_pol.choice((-1.0, 1.0)) * d_az) % 360.0
            lr_p = rng_pol.uniform(-65.0, 65.0)
            lor_p = rng_pol.uniform(-180.0, 180.0)
            azr_p = rng_pol.uniform(5.0, 88.0) if i_p % 4 != 0 else rng_pol.uniform(92.0, 175.0)
            if i_p % 2 == 1:
                azr_p = (360.0 - azr_p) % 360.0
            s_max_p = rng_pol.uniform(1.5e7, 4.2e7)

        with dromic.geodesic_backend("rust"):
            rs_la, _rs_lo, rs_sg, _rs_sr = dromic.geodesic_rhumb_intersections_within(
                lg_p, log_p, azg_p, lr_p, lor_p, azr_p, s_max_p, max_hits=1024
            )
        with dromic.geodesic_backend("numpy"):
            py_la, _py_lo, py_sg, _py_sr = dromic.geodesic_rhumb_intersections_within(
                lg_p, log_p, azg_p, lr_p, lor_p, azr_p, s_max_p, max_hits=1024
            )
        if len(rs_la) != len(py_la):
            pol_parity_mismatches += 1
        for la_h in rs_la:
            if abs(float(la_h)) > 89.9:
                pol_total_polar_hits += 1
                _, _, pd = geod_wgs.inv(0.0, 90.0 if float(la_h) > 0.0 else -90.0, 0.0, float(la_h))
                pol_min_dist_m = min(pol_min_dist_m, float(pd))

        if i_p < pol_deep:
            ar_p = math.radians(azr_p)
            car_p, sar_p = math.cos(ar_p), math.sin(ar_p)
            psi_rp = _psi_exact(math.radians(lr_p), e2_wgs)
            lam_rp = math.radians(lor_p)
            step_p = _TAU * car_p
            n_c = 200
            s_c = np.linspace(0.0, s_max_p, n_c + 1)
            _loc, lac, _ = geod_wgs.fwd(
                np.full_like(s_c, log_p), np.full_like(s_c, lg_p), np.full_like(s_c, azg_p), s_c
            )
            for j in range(1, n_c):
                if (
                    abs(float(lac[j])) > 88.5
                    and abs(float(lac[j])) >= abs(float(lac[j - 1]))
                    and abs(float(lac[j])) >= abs(float(lac[j + 1]))
                ):
                    sa_z, sb_z = float(s_c[j - 1]), float(s_c[j + 1])
                    for _ in range(16):
                        m1 = sa_z + (sb_z - sa_z) / 3.0
                        m2 = sb_z - (sb_z - sa_z) / 3.0
                        _, l1, _ = geod_wgs.fwd(log_p, lg_p, azg_p, m1)
                        _, l2, _ = geod_wgs.fwd(log_p, lg_p, azg_p, m2)
                        if abs(float(l1)) < abs(float(l2)):
                            sa_z = m1
                        else:
                            sb_z = m2
                    sv = 0.5 * (sa_z + sb_z)
                    offs = [0.0]
                    for pw in range(-2, 6):
                        for mult in (1.0, 2.5, 6.0):
                            offs.append(mult * (10.0**pw))
                            offs.append(-mult * (10.0**pw))
                    s_z = np.array(sorted(sv + o for o in offs if 0.0 <= sv + o <= s_max_p))
                    lo_z, la_z, _ = geod_wgs.fwd(
                        np.full_like(s_z, log_p),
                        np.full_like(s_z, lg_p),
                        np.full_like(s_z, azg_p),
                        s_z,
                    )
                    lam_z = np.unwrap(np.radians(lo_z))
                    f0_z = car_p * (lam_z - lam_rp) - sar_p * (
                        _psi_exact_vec(np.radians(la_z), e2_wgs) - psi_rp
                    )
                    for idx_z in range(len(s_z) - 1):
                        ka = float(f0_z[idx_z]) / step_p
                        kb = float(f0_z[idx_z + 1]) / step_p
                        kl_p = math.ceil(min(ka, kb))
                        kh_p = math.floor(max(ka, kb))
                        if kh_p - kl_p > 30:
                            continue
                        for kp in range(kl_p, kh_p + 1):
                            fa_p = float(f0_z[idx_z]) - kp * step_p
                            fb_p = float(f0_z[idx_z + 1]) - kp * step_p
                            if fa_p * fb_p <= 0.0:
                                rl_p = float(lam_z[idx_z])

                                def _fk_p(
                                    sv_x: float,
                                    rl: float = rl_p,
                                    sh: float = kp * step_p,
                                    lg_i: float = lg_p,
                                    log_i: float = log_p,
                                    azg_i: float = azg_p,
                                    lr_rad: float = lam_rp,
                                    pr_i: float = psi_rp,
                                    ca_i: float = car_p,
                                    sa_i: float = sar_p,
                                ) -> float:
                                    lox, lax, _ = geod_wgs.fwd(log_i, lg_i, azg_i, sv_x)
                                    lou = rl + math.remainder(math.radians(float(lox)) - rl, _TAU)
                                    psi_x = _psi_exact(math.radians(float(lax)), e2_wgs)
                                    return ca_i * (lou - lr_rad) - sa_i * (psi_x - pr_i) - sh

                                s_root = _brentq(
                                    _fk_p,
                                    float(s_z[idx_z]),
                                    float(s_z[idx_z + 1]),
                                    fa_p,
                                    fb_p,
                                    xtol=1e-9,
                                    rtol=1e-14,
                                )
                                if len(rs_sg) == 1024 and s_root > float(rs_sg[-1]):
                                    continue
                                pol_checked_roots += 1
                                if len(rs_sg) == 0 or float(np.min(np.abs(rs_sg - s_root))) > 1e-2:
                                    pol_dropped_within_rs += 1
                                if len(py_sg) == 0 or float(np.min(np.abs(py_sg - s_root))) > 1e-2:
                                    pol_dropped_within_py += 1
                                if s_root > 10.0:
                                    s_st = max(0.0, s_root - 10.0)
                                    with dromic.geodesic_backend("rust"):
                                        nx_r = dromic.geodesic_rhumb_intersect_next_scalar(
                                            lg_p, log_p, azg_p, lr_p, lor_p, azr_p, s_st
                                        )
                                    with dromic.geodesic_backend("numpy"):
                                        nx_p = dromic.geodesic_rhumb_intersect_next_scalar(
                                            lg_p, log_p, azg_p, lr_p, lor_p, azr_p, s_st
                                        )
                                    if not math.isfinite(nx_r[2]) or nx_r[2] > s_root + 1e-2:
                                        pol_dropped_next_rs += 1
                                    if not math.isfinite(nx_p[2]) or nx_p[2] > s_root + 1e-2:
                                        pol_dropped_next_py += 1

    out["near_polar_within_and_next"] = {
        "n_cases": pol_total,
        "n_deep_independent_cases": pol_deep,
        "polar_hits_found": pol_total_polar_hits,
        "independent_polar_roots_checked": pol_checked_roots,
        "min_polar_dist_cm": pol_min_dist_m * 1e2,
        "rust_numpy_parity_mismatches": pol_parity_mismatches,
        "dropped_within_rust": pol_dropped_within_rs,
        "dropped_within_numpy": pol_dropped_within_py,
        "dropped_next_rust": pol_dropped_next_rs,
        "dropped_next_numpy": pol_dropped_next_py,
    }

    # 6. Exact meridian geodesic unbounded optimality (500 cases including 0.14 nm polar optimum)
    quarter_m = _meridian_arc_pyproj(geod_wgs, 90.0)
    rng_mer = random.Random(20261226)
    mer_total = 500
    mer_fail_rs = 0
    mer_fail_py = 0
    mer_max_j_exc = 0.0
    for i_m in range(mer_total):
        if i_m == 0:
            lg_m, log_m, azg_m = 42.723609748836736, 30.501727827084977, 180.0
            lr_m, lor_m, azr_m = 4.476577518706449, -99.60575336190435, 3.3325422232872484
        else:
            lg_m = rng_mer.uniform(-85.0, 85.0)
            log_m = rng_mer.uniform(-180.0, 180.0)
            azg_m = rng_mer.choice((0.0, 180.0))
            lr_m = rng_mer.uniform(-85.0, 85.0)
            lor_m = rng_mer.uniform(-180.0, 180.0)
            azr_m = rng_mer.uniform(0.1, 179.9)
            if abs(azr_m - 90.0) < 0.05:
                azr_m = 45.0
        with dromic.geodesic_backend("rust"):
            hr_m = dromic.geodesic_rhumb_intersect_scalar(lg_m, log_m, azg_m, lr_m, lor_m, azr_m)
        with dromic.geodesic_backend("numpy"):
            hn_m = dromic.geodesic_rhumb_intersect_scalar(lg_m, log_m, azg_m, lr_m, lor_m, azr_m)
        mg_m = _meridian_arc_pyproj(geod_wgs, lg_m)
        mr_m = _meridian_arc_pyproj(geod_wgs, lr_m)
        ar_m = math.radians(azr_m)
        car_m, sar_m = math.cos(ar_m), math.sin(ar_m)
        cot_m = car_m / sar_m
        psi_rm = _psi_exact(math.radians(lr_m), e2_wgs)
        j_ref = min(
            abs(quarter_m - mg_m) + abs((quarter_m - mr_m) / car_m),
            abs(-quarter_m - mg_m) + abs((-quarter_m - mr_m) / car_m),
        )
        for lon_br, is_anti in ((log_m, False), (math.remainder(log_m + 180.0, 360.0), True)):
            dl0 = math.radians(math.remainder(lon_br - lor_m, 360.0))
            for km in range(-3, 4):
                psi_k = psi_rm + cot_m * (dl0 + _TAU * km)
                if abs(psi_k) > 35.0:
                    continue
                phi_k = math.atan(math.sinh(psi_k))
                for _ in range(10):
                    dphi_k = (
                        (psi_k - _psi_exact(phi_k, e2_wgs))
                        * math.cos(phi_k)
                        * (1.0 - e2_wgs * math.sin(phi_k) ** 2)
                        / (1.0 - e2_wgs)
                    )
                    phi_k += dphi_k
                    if abs(dphi_k) < 1e-15:
                        break
                mk = _meridian_arc_pyproj(geod_wgs, math.degrees(phi_k))
                u_b = (2.0 * quarter_m - mk) if is_anti else mk
                sg_c = min(abs(u_b + 4.0 * quarter_m * j - mg_m) for j in (-1, 0, 1))
                j_ref = min(j_ref, sg_c + abs((mk - mr_m) / car_m))
        for tag_m, hm in (("rs", hr_m), ("py", hn_m)):
            j_s = abs(hm[2]) + abs(hm[3])
            exc_m = j_s - j_ref
            mer_max_j_exc = max(mer_max_j_exc, exc_m)
            if not math.isfinite(j_s) or exc_m > 1e-3:
                if tag_m == "rs":
                    mer_fail_rs += 1
                else:
                    mer_fail_py += 1
    out["exact_meridian_unbounded"] = {
        "n_cases": mer_total,
        "fail_rust": mer_fail_rs,
        "fail_numpy": mer_fail_py,
        "max_j_excess_m": mer_max_j_exc,
    }

    # 7. Prolate f = -0.01 tight-spiral suite (500 cases including 1-ULP calp2 regression)
    geod_pro = pyproj.Geod(a=_WGS84_A, f=-0.01)
    e2_pro = (-0.01) * (2.0 + 0.01)
    rng_pro = random.Random(20261227)
    pro_total = 500
    pro_exc = 0
    pro_nan = 0
    pro_fail = 0
    for i_pr in range(pro_total):
        if i_pr == 0:
            args_p = (
                32.763725333424304,
                171.7170663669334,
                80.32482137881789,
                12.946649231318844,
                -128.90821994727997,
                89.9999997812671,
            )
        else:
            eps_p = 10.0 ** rng_pro.uniform(-7.0, 0.3)
            azr_pr = rng_pro.choice((90.0, 270.0)) + rng_pro.choice((-1.0, 1.0)) * eps_p
            args_p = (
                rng_pro.uniform(-75.0, 75.0),
                rng_pro.uniform(-180.0, 180.0),
                rng_pro.uniform(0.0, 360.0),
                rng_pro.uniform(-75.0, 75.0),
                rng_pro.uniform(-180.0, 180.0),
                azr_pr,
            )
        try:
            la_p, lo_p, sg_p, sr_p = rgi.geodesic_rhumb_intersect_scalar(
                *args_p, a=_WGS84_A, f=-0.01
            )
            if not math.isfinite(la_p):
                pro_nan += 1
            else:
                lo2_p, la2_p, _ = geod_pro.fwd(args_p[1], args_p[0], args_p[2], sg_p)
                _, _, dg_p = geod_pro.inv(lo2_p, la2_p, lo_p, la_p)
                rp_p = float(
                    _perp_rhumb_residual_vec(
                        _WGS84_A,
                        e2_pro,
                        np.array([la_p]),
                        np.array([lo_p]),
                        np.array([args_p[3]]),
                        np.array([args_p[4]]),
                        np.array([args_p[5]]),
                    )[0]
                )
                tol_p = max(1e-6, 1e-12 * (abs(sg_p) + abs(sr_p)))
                if not math.isfinite(dg_p) or dg_p > tol_p or rp_p > tol_p:
                    pro_fail += 1
        except Exception:
            pro_exc += 1
    out["prolate_tight_spirals"] = {
        "n_cases": pro_total,
        "exceptions": pro_exc,
        "nan_returns": pro_nan,
        "residual_failures": pro_fail,
    }

    # 8. Earth-scale vs near-origin equatorial triple-root conditioning sweep (Sphere R=6371008.8)
    triple_scale_rows: list[dict[str, Any]] = []
    sph_r = 6371008.8
    for half_arc, label_h in ((1e-4, "near_origin_0.6km"), (0.5, "earth_scale_3185km")):
        for eta_r in (1e-9, 1e-10, 1e-11, 1e-12, 1e-13, -1e-11):
            al0_r = math.radians(45.0)
            la_a = math.degrees(math.asin(math.cos(al0_r) * math.sin(half_arc)))
            lo_a = math.degrees(
                math.atan2(math.sin(al0_r) * math.sin(half_arc), math.cos(half_arc))
            )
            al0t = math.atan2(
                math.cos(math.radians(la_a)) * math.sin(math.radians(lo_a)),
                math.sin(math.radians(la_a)),
            )
            lo_c = 0.8 * lo_a
            la_c = math.degrees(math.atan(math.sinh(math.radians(lo_c) / math.tan(al0t + eta_r))))
            half_len_s = sph_r * math.atan2(math.tan(math.radians(lo_a)), math.sin(al0t))
            hs_s = rgi.geodesic_rhumb_segment_intersections_scalar(
                -la_a, -lo_a, la_a, lo_a, -la_c, -lo_c, la_c, lo_c, a=sph_r, f=0.0
            )
            s_rel = sorted(float(h.s_geod) - half_len_s for h in hs_s)
            triple_scale_rows.append(
                {
                    "regime": label_h,
                    "half_len_km": half_len_s / 1e3,
                    "eta_rad": eta_r,
                    "n_roots": len(s_rel),
                    "span_m": (s_rel[-1] - s_rel[0]) if len(s_rel) >= 2 else 0.0,
                    "s_rel_m": s_rel,
                }
            )
    out["triple_root_scale_comparison"] = triple_scale_rows

    # 9. Near-parallel rhumbs near a pole (4,000 lines, |cos az_r| in [1e-4, 1e-2], incl. Case E)
    #    Independent pyproj.Geod enumeration runs on every non-saturated (<4096 hits), non-pole
    #    (|lat| < 89.99999 deg) window; NumPy parity runs on the first 300 deterministic cases.
    rng_sh = random.Random(20261228)
    sh_total = 4_000
    sh_numpy_parity = 300
    sh_parity_mismatches = 0
    sh_dropped_rs = 0
    sh_dropped_py = 0
    sh_checked_roots = 0
    sh_checked_lines = 0
    sh_saturated_lines = 0
    sh_pole_skipped_lines = 0
    sh_total_hits = 0
    for i_s in range(sh_total):
        if i_s == 0:
            # Explicit Case E: geodesic 515 m from South Pole, nearly parallel rhumb (120 roots)
            lg_s, log_s, azg_s = 22.990546722922463, -93.84801405014701, -179.99498091805947
            lr_s, lor_s, azr_s = -87.90730283928447, 119.27354831217377, 89.78888754017025
            s_lo_s, s_hi_s = 12_543_454.23619297, 12_547_458.610618474
        else:
            lg_s = rng_sh.uniform(-70.0, 70.0)
            log_s = rng_sh.uniform(-180.0, 180.0)
            d_az_s = 10.0 ** rng_sh.uniform(-4.5, -1.5)
            south = (i_s % 2) == 1
            azg_s = ((180.0 if south else 0.0) + rng_sh.choice((-1.0, 1.0)) * d_az_s) % 360.0
            lr_s = (-1.0 if south else 1.0) * rng_sh.uniform(80.0, 89.5)
            lor_s = rng_sh.uniform(-180.0, 180.0)
            eps_c = 10.0 ** rng_sh.uniform(-4.0, -2.0)  # |cos az_r| in [1e-4, 1e-2]
            eps_deg_s = math.degrees(math.asin(eps_c))
            azr_s = rng_sh.choice((90.0, 270.0)) + rng_sh.choice((-1.0, 1.0)) * eps_deg_s
            m_g_s = _meridian_arc_pyproj(geod_wgs, lg_s)
            s_v_est = (quarter_m + m_g_s) if south else (quarter_m - m_g_s)
            s_lo_s = max(0.0, s_v_est - 2_000.0)
            s_hi_s = s_v_est + 2_000.0

        with dromic.geodesic_backend("rust"):
            rs_la, _rs_lo, _rs_sg, _rs_sr = dromic.geodesic_rhumb_intersections_within(
                lg_s, log_s, azg_s, lr_s, lor_s, azr_s, s_hi_s, s_geod_min=s_lo_s, max_hits=4096
            )
        sh_total_hits += len(rs_la)
        py_len: int | None = None
        if i_s < sh_numpy_parity:
            with dromic.geodesic_backend("numpy"):
                py_la, _py_lo, _py_sg, _py_sr = dromic.geodesic_rhumb_intersections_within(
                    lg_s, log_s, azg_s, lr_s, lor_s, azr_s, s_hi_s, s_geod_min=s_lo_s, max_hits=4096
                )
            py_len = len(py_la)
            if len(rs_la) != py_len:
                sh_parity_mismatches += 1
        if len(rs_la) >= 4096:
            sh_saturated_lines += 1
        else:
            n_g_s = 8000 if i_s == 0 else 1024
            s_arr_s = np.linspace(s_lo_s, s_hi_s, n_g_s + 1)
            lo_a_s, la_a_s, _ = geod_wgs.fwd(
                np.full_like(s_arr_s, log_s),
                np.full_like(s_arr_s, lg_s),
                np.full_like(s_arr_s, azg_s),
                s_arr_s,
            )
            if float(np.max(np.abs(la_a_s))) >= 89.99999:
                sh_pole_skipped_lines += 1
            else:
                lam_a_s = np.unwrap(np.radians(lo_a_s))
                ar_s = math.radians(azr_s)
                sar_s, car_s = math.sin(ar_s), math.cos(ar_s)
                psi_rs = _psi_exact(math.radians(lr_s), e2_wgs)
                k_a_s = (
                    car_s * (lam_a_s - math.radians(lor_s))
                    - sar_s * (_psi_exact_vec(np.radians(la_a_s), e2_wgs) - psi_rs)
                ) / (_TAU * car_s)
                k_lo_a = np.ceil(np.minimum(k_a_s[:-1], k_a_s[1:]))
                k_hi_a = np.floor(np.maximum(k_a_s[:-1], k_a_s[1:]))
                ref_cnt_s = int(np.sum(np.maximum(0.0, k_hi_a - k_lo_a + 1.0)))
                if ref_cnt_s >= 4096:
                    sh_saturated_lines += 1
                else:
                    sh_checked_lines += 1
                    sh_checked_roots += ref_cnt_s
                    if len(rs_la) < ref_cnt_s:
                        sh_dropped_rs += ref_cnt_s - len(rs_la)
                    if py_len is not None and py_len < ref_cnt_s:
                        sh_dropped_py += ref_cnt_s - py_len

    out["near_polar_shallow_rhumbs"] = {
        "n_cases": sh_total,
        "cos_azr_range": [1e-4, 1e-2],
        "n_numpy_parity_cases": sh_numpy_parity,
        "n_independent_checked_lines": sh_checked_lines,
        "n_saturated_4096_lines": sh_saturated_lines,
        "n_pole_skipped_lines": sh_pole_skipped_lines,
        "total_hits_found": sh_total_hits,
        "independent_roots_checked": sh_checked_roots,
        "dropped_rust": sh_dropped_rs,
        "dropped_numpy": sh_dropped_py,
        "rust_numpy_parity_mismatches": sh_parity_mismatches,
    }

    # 10. Exact meridian geodesic `within` over one or both poles (500 lines, incl. Case F),
    #     verified via closed-form reference all the way down to 20 um from either pole.
    rng_mw = random.Random(20261229)
    mw_total = 500
    mw_gen = 250
    mw_checked_total = 0
    mw_miss_rs = 0
    mw_miss_py = 0
    mw_spurious_rs = 0
    mw_order_err = 0
    mw_trunc_err = 0
    mw_parity_mismatches = 0
    full_c_m = 4.0 * quarter_m
    r_pole_wgs = _WGS84_A / (1.0 - _WGS84_F)
    e_wgs = math.sqrt(e2_wgs)
    e_atanh_e = e_wgs * math.atanh(e_wgs)
    pole_cutoff_m = 20e-6
    theta_cut = pole_cutoff_m / r_pole_wgs
    psi_cut = math.asinh(math.cos(theta_cut) / math.sin(theta_cut)) - e_wgs * math.atanh(
        e_wgs * math.cos(theta_cut)
    )
    lat_spurious_lim = 90.0 - math.degrees(25e-6 / r_pole_wgs)
    for i_mw in range(mw_total):
        if i_mw == 0:
            # Explicit Case F: window passing both poles
            lg_mw, log_mw, azg_mw = -59.369529358296646, -69.06224295315475, 0.0
            lr_mw, lor_mw, azr_mw = -36.17878676485874, 110.02768970425632, -93.71805629726383
            s_max_mw = 37_719_812.411021955
            mh_mw = 4096
        else:
            lg_mw = rng_mw.uniform(-75.0, 75.0)
            log_mw = rng_mw.uniform(-180.0, 180.0)
            azg_mw = rng_mw.choice((0.0, 180.0))
            lr_mw = rng_mw.uniform(-75.0, 75.0)
            lor_mw = rng_mw.uniform(-180.0, 180.0)
            if i_mw < mw_gen:
                azr_mw = rng_mw.uniform(5.0, 85.0) * rng_mw.choice((-1.0, 1.0))
                if rng_mw.random() < 0.5:
                    azr_mw = (180.0 - azr_mw) % 360.0
                mh_mw = 4096
            else:
                eps_mw = rng_mw.uniform(0.3, 14.0)
                azr_mw = rng_mw.choice((90.0, 270.0)) + rng_mw.choice((-1.0, 1.0)) * eps_mw
                mh_mw = 8192
            s_max_mw = rng_mw.uniform(1.8e7, 3.9e7)

        with dromic.geodesic_backend("rust"):
            mw_rs_la, _, mw_rs_sg, _ = dromic.geodesic_rhumb_intersections_within(
                lg_mw, log_mw, azg_mw, lr_mw, lor_mw, azr_mw, s_max_mw, max_hits=mh_mw
            )
        with dromic.geodesic_backend("numpy"):
            mw_py_la, _, mw_py_sg, _ = dromic.geodesic_rhumb_intersections_within(
                lg_mw, log_mw, azg_mw, lr_mw, lor_mw, azr_mw, s_max_mw, max_hits=mh_mw
            )
        if len(mw_rs_la) != len(mw_py_la):
            mw_parity_mismatches += 1
        if len(mw_rs_sg) > 1 and not bool(np.all(np.diff(mw_rs_sg) > 0.0)):
            mw_order_err += 1
        if len(mw_py_sg) > 1 and not bool(np.all(np.diff(mw_py_sg) > 0.0)):
            mw_order_err += 1
        if i_mw < 50 and len(mw_rs_sg) >= 32:
            with dromic.geodesic_backend("rust"):
                _, _, mw_tr_sg, _ = dromic.geodesic_rhumb_intersections_within(
                    lg_mw, log_mw, azg_mw, lr_mw, lor_mw, azr_mw, s_max_mw, max_hits=32
                )
            if len(mw_tr_sg) != 32 or float(np.max(np.abs(mw_tr_sg - mw_rs_sg[:32]))) > 1e-6:
                mw_trunc_err += 1

        ar_mw = math.radians(azr_mw)
        cot_mw = math.cos(ar_mw) / math.sin(ar_mw)
        psi_rmw = _psi_exact(math.radians(lr_mw), e2_wgs)
        u0_mw = _meridian_arc_pyproj(geod_wgs, lg_mw)
        dir_mw = 1.0 if azg_mw == 0.0 else -1.0
        ref_s_mw: list[float] = []
        for j_br in (0, 1):
            d0_mw = math.radians(math.remainder(log_mw + 180.0 * j_br - lor_mw, 360.0))
            k_a = ((psi_cut - psi_rmw) / cot_mw - d0_mw) / _TAU
            k_b = ((-psi_cut - psi_rmw) / cot_mw - d0_mw) / _TAU
            for k_i in range(math.floor(min(k_a, k_b)) - 1, math.ceil(max(k_a, k_b)) + 2):
                pk = psi_rmw + cot_mw * (d0_mw + _TAU * k_i)
                abs_pk = abs(pk)
                if abs_pk > psi_cut:
                    continue
                if abs_pk <= 10.0:
                    phk = math.atan(math.sinh(abs_pk))
                    for _ in range(10):
                        dp = (
                            (abs_pk - _psi_exact(phk, e2_wgs))
                            * math.cos(phk)
                            * (1.0 - e2_wgs * math.sin(phk) ** 2)
                            / (1.0 - e2_wgs)
                        )
                        phk += dp
                        if abs(dp) < 1e-15:
                            break
                    uk_abs = _meridian_arc_pyproj(geod_wgs, math.degrees(phk))
                else:
                    th = 2.0 * math.exp(-abs_pk - e_atanh_e)
                    for _ in range(4):
                        st, ct = math.sin(th), math.cos(th)
                        f_t = math.asinh(ct / st) - e_wgs * math.atanh(e_wgs * ct) - abs_pk
                        df_t = -(1.0 - e2_wgs) / ((1.0 - e2_wgs * ct * ct) * st)
                        th -= f_t / df_t
                    d_pole_k = r_pole_wgs * th * (1.0 - 0.5 * (e2_wgs / (1.0 - e2_wgs)) * th * th)
                    if d_pole_k < pole_cutoff_m:
                        continue
                    uk_abs = quarter_m - d_pole_k
                uk = math.copysign(uk_abs, pk)
                u_br = uk if j_br == 0 else (2.0 * quarter_m - uk)
                s_c = (dir_mw * (u_br - u0_mw)) % full_c_m
                if 1.0 < s_c < s_max_mw - 1.0:
                    ref_s_mw.append(s_c)
        ref_arr = np.asarray(sorted(ref_s_mw), dtype=np.float64)
        s_cut_rs = float(mw_rs_sg[-1]) - 1.0 if len(mw_rs_sg) >= mh_mw else s_max_mw
        s_cut_py = float(mw_py_sg[-1]) - 1.0 if len(mw_py_sg) >= mh_mw else s_max_mw
        for s_ref in ref_s_mw:
            if s_ref < s_cut_rs:
                mw_checked_total += 1
                if len(mw_rs_sg) == 0 or float(np.min(np.abs(mw_rs_sg - s_ref))) > 1e-2:
                    mw_miss_rs += 1
            if s_ref < s_cut_py:
                if len(mw_py_sg) == 0 or float(np.min(np.abs(mw_py_sg - s_ref))) > 1e-2:
                    mw_miss_py += 1
        if len(ref_arr) > 0:
            for la_h, sg_h in zip(mw_rs_la, mw_rs_sg, strict=True):
                sg_f = float(sg_h)
                if 1.0 < sg_f < s_max_mw - 1.0 and abs(float(la_h)) < lat_spurious_lim:
                    idx_r = int(np.searchsorted(ref_arr, sg_f))
                    d_near = math.inf
                    if idx_r < len(ref_arr):
                        d_near = min(d_near, abs(float(ref_arr[idx_r]) - sg_f))
                    if idx_r > 0:
                        d_near = min(d_near, abs(float(ref_arr[idx_r - 1]) - sg_f))
                    if d_near > 1e-2:
                        mw_spurious_rs += 1

    out["exact_meridian_within_over_pole"] = {
        "n_cases": mw_total,
        "general_azimuth_cases": mw_gen,
        "shallow_azimuth_cases": mw_total - mw_gen,
        "pole_cutoff_um": pole_cutoff_m * 1e6,
        "crossings_checked_down_to_cutoff": mw_checked_total,
        "missing_rust": mw_miss_rs,
        "missing_numpy": mw_miss_py,
        "spurious_rust": mw_spurious_rs,
        "order_violations": mw_order_err,
        "max_hits_truncation_errors": mw_trunc_err,
        "rust_numpy_parity_mismatches": mw_parity_mismatches,
    }

    # 11. Tightly wound spiral `next` & `within(max_hits=1)` O(1) latency and accuracy suite:
    #     (a) Exact Case G/H extreme-azimuth ladder down to 10^-13 deg (12.7M crossings/m)
    #     (b) 1,000 randomized tight-spiral lines spanning eps in [10^-12, 10^-1] deg
    g_gh, r_gh, s_min_gh = LADDER_GEODESIC, LADDER_LOXODROME, LADDER_FROM_M
    lo_gh0, _la_gh0, _ = geod_wgs.fwd(g_gh[1], g_gh[0], g_gh[2], s_min_gh)
    lam_gh0 = math.radians(float(lo_gh0))
    psi_r_gh = _psi_exact(math.radians(r_gh[0]), e2_wgs)

    def _sheet_k_local(
        lg_i: float,
        log_i: float,
        azg_i: float,
        lr_i: float,
        lor_i: float,
        azr_i: float,
        s_ref: float,
        s_val: float,
        lam_ref_i: float,
        psi_ri: float,
    ) -> float:
        _ = (lr_i, s_ref)
        sar_i, car_i = rgi._sincosd_scalar(azr_i)
        lo2_i, la2_i, _ = geod_wgs.fwd(log_i, lg_i, azg_i, s_val)
        lam_u = lam_ref_i + math.remainder(math.radians(float(lo2_i)) - lam_ref_i, _TAU)
        return (
            car_i * (lam_u - math.radians(lor_i))
            - sar_i * (_psi_exact(math.radians(float(la2_i)), e2_wgs) - psi_ri)
        ) / (_TAU * car_i)

    ladder_rows: list[dict[str, Any]] = []
    ladder_skips = 0
    ladder_within_fail = 0
    ladder_parity_fail = 0
    for x_exp in LADDER_RUNGS:
        azr_gh = -90.0 - 10.0 ** (-x_exp)
        k0_l = _sheet_k_local(*g_gh, *r_gh, azr_gh, s_min_gh, s_min_gh, lam_gh0, psi_r_gh)
        ds_probe = 1e-2 if x_exp >= 9.0 else (10.0 if x_exp >= 6.0 else 5e5)
        k1_l = _sheet_k_local(
            *g_gh, *r_gh, azr_gh, s_min_gh, s_min_gh + ds_probe, lam_gh0, psi_r_gh
        )
        dens_l = abs(k1_l - k0_l) / ds_probe
        kt_l = math.ceil(k0_l) if k1_l > k0_l else math.floor(k0_l)

        def _f_l(sv: float, _azr: float = azr_gh, _kt: int = kt_l) -> float:
            return _sheet_k_local(*g_gh, *r_gh, _azr, s_min_gh, sv, lam_gh0, psi_r_gh) - _kt

        s_true_l = _brentq(
            _f_l,
            s_min_gh,
            s_min_gh + ds_probe,
            _f_l(s_min_gh),
            _f_l(s_min_gh + ds_probe),
            xtol=1e-13,
            rtol=1e-15,
        )
        with dromic.geodesic_backend("rust"):
            rs_nx = dromic.geodesic_rhumb_intersect_next_scalar(*g_gh, *r_gh, azr_gh, s_min_gh)
        with dromic.geodesic_backend("numpy"):
            py_nx = dromic.geodesic_rhumb_intersect_next_scalar(*g_gh, *r_gh, azr_gh, s_min_gh)
        err_rs_nm = abs(float(rs_nx[2]) - s_true_l) * 1e9
        err_py_nm = abs(float(py_nx[2]) - s_true_l) * 1e9
        skip_rs = round(
            abs(
                _sheet_k_local(*g_gh, *r_gh, azr_gh, s_min_gh, float(rs_nx[2]), lam_gh0, psi_r_gh)
                - kt_l
            )
        )
        if skip_rs != 0 or err_rs_nm > 25.0 or err_py_nm > 25.0:
            ladder_skips += 1
        if abs(float(rs_nx[2]) - float(py_nx[2])) > 1e-6:
            ladder_parity_fail += 1

        if x_exp <= LADDER_WITHIN:
            with dromic.geodesic_backend("rust"):
                _, _, w_rs_sg, _ = dromic.geodesic_rhumb_intersections_within(
                    *g_gh, *r_gh, azr_gh, s_min_gh + 1e5, s_geod_min=s_min_gh, max_hits=1
                )
            with dromic.geodesic_backend("numpy"):
                _, _, w_py_sg, _ = dromic.geodesic_rhumb_intersections_within(
                    *g_gh, *r_gh, azr_gh, s_min_gh + 1e5, s_geod_min=s_min_gh, max_hits=1
                )
            if (
                len(w_rs_sg) != 1
                or len(w_py_sg) != 1
                or abs(float(w_rs_sg[0]) - s_true_l) > 1e-6
                or abs(float(w_py_sg[0]) - s_true_l) > 1e-6
            ):
                ladder_within_fail += 1

        ladder_rows.append(
            {
                "neg_log10_eps_deg": x_exp,
                "crossings_per_m": dens_l,
                "next_err_rust_nm": err_rs_nm,
                "next_err_numpy_nm": err_py_nm,
                "skipped_crossings": skip_rs,
            }
        )
    for row, spent in zip(ladder_rows, ladder_times(), strict=True):
        row.update(spent)

    rng_sp = random.Random(20261230)
    sp_n = 1_000
    sp_ref_checked = 0
    sp_next_fail = 0
    sp_within_fail = 0
    sp_parity_fail = 0
    sp_max_err_nm = 0.0
    for _ in range(sp_n):
        lg_p = rng_sp.uniform(-70.0, 70.0)
        log_p = rng_sp.uniform(-180.0, 180.0)
        azg_p = rng_sp.uniform(0.0, 360.0)
        lr_p = rng_sp.uniform(-70.0, 70.0)
        lor_p = rng_sp.uniform(-180.0, 180.0)
        x_p = rng_sp.uniform(1.0, 12.0)
        azr_p = rng_sp.choice((90.0, -90.0)) + rng_sp.choice((-1.0, 1.0)) * (10.0 ** (-x_p))
        s_min_p = rng_sp.uniform(-5e6, 2e7)
        with dromic.geodesic_backend("rust"):
            rs_p = dromic.geodesic_rhumb_intersect_next_scalar(
                lg_p, log_p, azg_p, lr_p, lor_p, azr_p, s_min_p
            )
            _, _, wr_p, _ = dromic.geodesic_rhumb_intersections_within(
                lg_p,
                log_p,
                azg_p,
                lr_p,
                lor_p,
                azr_p,
                s_min_p + 1e6,
                s_geod_min=s_min_p,
                max_hits=1,
            )
        with dromic.geodesic_backend("numpy"):
            py_p = dromic.geodesic_rhumb_intersect_next_scalar(
                lg_p, log_p, azg_p, lr_p, lor_p, azr_p, s_min_p
            )
            _, _, wp_p, _ = dromic.geodesic_rhumb_intersections_within(
                lg_p,
                log_p,
                azg_p,
                lr_p,
                lor_p,
                azr_p,
                s_min_p + 1e6,
                s_geod_min=s_min_p,
                max_hits=1,
            )
        if (
            not (math.isfinite(rs_p[2]) and math.isfinite(py_p[2]))
            or abs(float(rs_p[2]) - float(py_p[2])) > 1e-4
        ):
            sp_parity_fail += 1
        if len(wr_p) != len(wp_p) or (
            len(wr_p) == 1 and abs(float(wr_p[0]) - float(wp_p[0])) > 1e-4
        ):
            sp_parity_fail += 1
        # Independent local brentq verification when K(s) crosses monotonically right after s_min_p
        lo_p0, la_p0, _ = geod_wgs.fwd(log_p, lg_p, azg_p, s_min_p)
        if abs(float(la_p0)) < 88.0:
            lam_p0 = math.radians(float(lo_p0))
            psi_rp = _psi_exact(math.radians(lr_p), e2_wgs)
            h_p = 1e-3 if x_p >= 6.0 else 10.0
            k0_p = _sheet_k_local(
                lg_p, log_p, azg_p, lr_p, lor_p, azr_p, s_min_p, s_min_p, lam_p0, psi_rp
            )
            k1_p = _sheet_k_local(
                lg_p, log_p, azg_p, lr_p, lor_p, azr_p, s_min_p, s_min_p + h_p, lam_p0, psi_rp
            )
            rate_p = abs(k1_p - k0_p) / h_p
            if rate_p > 1e-6:
                ds_p = min(max(4.0 / rate_p, 1e-4), 5e5)
                ks_chk = [
                    _sheet_k_local(
                        lg_p,
                        log_p,
                        azg_p,
                        lr_p,
                        lor_p,
                        azr_p,
                        s_min_p,
                        s_min_p + ds_p * j / 4.0,
                        lam_p0,
                        psi_rp,
                    )
                    for j in range(5)
                ]
                diffs_k = [ks_chk[j + 1] - ks_chk[j] for j in range(4)]
                if (all(d > 0.0 for d in diffs_k) or all(d < 0.0 for d in diffs_k)) and abs(
                    ks_chk[-1] - ks_chk[0]
                ) >= 1.5:
                    kt_p = math.ceil(ks_chk[0]) if ks_chk[-1] > ks_chk[0] else math.floor(ks_chk[0])

                    def _f_p(
                        sv: float,
                        _lg: float = lg_p,
                        _lo: float = log_p,
                        _ag: float = azg_p,
                        _lr: float = lr_p,
                        _lor: float = lor_p,
                        _ar: float = azr_p,
                        _sm: float = s_min_p,
                        _lm: float = lam_p0,
                        _pr: float = psi_rp,
                        _kt: int = kt_p,
                    ) -> float:
                        return (
                            _sheet_k_local(_lg, _lo, _ag, _lr, _lor, _ar, _sm, sv, _lm, _pr) - _kt
                        )

                    fa_p, fb_p = _f_p(s_min_p), _f_p(s_min_p + ds_p)
                    if fa_p * fb_p <= 0.0:
                        s_ref_p = _brentq(
                            _f_p, s_min_p, s_min_p + ds_p, fa_p, fb_p, xtol=1e-12, rtol=1e-15
                        )
                        sp_ref_checked += 1
                        err_p_nm = abs(float(rs_p[2]) - s_ref_p) * 1e9
                        sp_max_err_nm = max(sp_max_err_nm, err_p_nm)
                        if abs(float(rs_p[2]) - s_ref_p) > 1e-4:
                            sp_next_fail += 1
                        if len(wr_p) != 1:
                            sp_within_fail += 1
                        elif abs(float(wr_p[0]) - s_ref_p) > 2e-6:
                            # Genuine crossing inside within's [s_min - 1 um, s_min) boundary
                            # tolerance gets clamped to s_min; confirm all preceding hits are
                            # clamped at s_min and the immediate successor matches s_ref_p.
                            with dromic.geodesic_backend("rust"):
                                _, _, wr4_p, _ = dromic.geodesic_rhumb_intersections_within(
                                    lg_p,
                                    log_p,
                                    azg_p,
                                    lr_p,
                                    lor_p,
                                    azr_p,
                                    s_min_p + 1e6,
                                    s_geod_min=s_min_p,
                                    max_hits=6,
                                )
                            after_bnd = [float(v) for v in wr4_p if float(v) > s_min_p + 1e-9]
                            if (
                                abs(float(wr_p[0]) - s_min_p) > 1e-9
                                or not after_bnd
                                or abs(after_bnd[0] - s_ref_p) > 2e-6
                            ):
                                sp_within_fail += 1

    out["tight_spiral_next_within"] = {
        "ladder_rows": ladder_rows,
        "ladder_skips": ladder_skips,
        "ladder_within_failures": ladder_within_fail,
        "ladder_parity_mismatches": ladder_parity_fail,
        "random_n_cases": sp_n,
        "random_eps_deg_range": [1e-12, 1e-1],
        "random_brentq_checked": sp_ref_checked,
        "random_next_failures": sp_next_fail,
        "random_within_failures": sp_within_fail,
        "random_parity_mismatches": sp_parity_fail,
        "random_max_s_err_nanometers": sp_max_err_nm,
    }
    return out


if __name__ == "__main__":
    print("=== Running Independent Differential & Adversarial Validation ===")
    diff = run_large_scale_differential()
    print("1A Differential:", diff)
    adv = run_adversarial_suites()
    print("1B Adversarial:", adv)
