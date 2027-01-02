"""Exact WGS84 Riemannian statistics and moving-track optimization.

Provides:
- `geodesic_mean`: Exact Fréchet / Karcher mean via Riemannian Newton-Raphson with exact
  curvature Hessian (`m12`, `M21`).
- `geodesic_median`: Exact Riemannian geometric median (Fermat-Weber point) via Vardi-Zhang
  modified Weiszfeld with exact vertex-optimality detection and Newton acceleration.
- `geodesic_enclosing_circle`: Smallest geodesic circle enclosing a hemispheric point set on WGS84.
- `geodesic_cpa` / `rhumb_cpa` (and `_scalar`): Exact Closest Point of Approach between two
  constant-speed geodesic or rhumb tracks over `[t_min, t_max]`.

Runs purely in Python/NumPy when the `"numpy"` backend is active, and dispatches automatically
to native Rust (`dromic_rs`) when the `"rust"` backend is active.
"""

from __future__ import annotations

import math
from typing import Any, cast

import numpy as np

from dromic._cartesian import (
    _active_rust,
    _as_f,
    _atan2d_wrap360_scalar,
    _canon_zero_f,
    _is_scalar,
    _promote,
    _sincosd_scalar,
    ecef_to_geodetic_scalar,
    geodetic_to_ecef_scalar,
)
from dromic._constants import WGS84_A, WGS84_B
from dromic._math import wrap_lon180_scalar
from dromic._types import ArrayLike, FloatArray, ScalarInput


def _extract_1d(arr: Any, name: str) -> FloatArray:
    out = np.ascontiguousarray(_promote(arr), dtype=np.float64)
    if out.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array, got shape {out.shape}.")
    return out


# ---------------------------------------------------------------------------
# Pure-Python Reference Implementations (WGS84)
# ---------------------------------------------------------------------------


def _geodesic_mean_py(
    lats: FloatArray,
    lons: FloatArray,
    weights: FloatArray | None,
    tol: float,
    max_iter: int,
) -> tuple[float, float, float]:
    from dromic._geodesic import (
        geodesic_direct_scalar,
        geodesic_inverse_full_scalar,
        geodesic_inverse_scalar,
    )

    n = lats.size
    if n == 0 or lons.size != n:
        return math.nan, math.nan, math.nan
    if weights is not None and weights.size != n:
        return math.nan, math.nan, math.nan

    w_sum = 0.0
    cx = cy = cz = 0.0
    first_pos: tuple[float, float] | None = None
    for i in range(n):
        la, lo = float(lats[i]), float(lons[i])
        if not (abs(la) <= 90.0 and math.isfinite(lo)):
            return math.nan, math.nan, math.nan
        wi = 1.0 if weights is None else float(weights[i])
        if not (math.isfinite(wi) and wi >= 0.0):
            return math.nan, math.nan, math.nan
        if wi > 0.0:
            if first_pos is None:
                first_pos = (la, wrap_lon180_scalar(lo))
            x, y, z = geodetic_to_ecef_scalar(la, lo, 0.0)
            cx += wi * x
            cy += wi * y
            cz += wi * z
            w_sum += wi
    if not (math.isfinite(w_sum) and w_sum > 0.0):
        return math.nan, math.nan, math.nan
    if n == 1:
        return _canon_zero_f(float(lats[0])), wrap_lon180_scalar(float(lons[0])), 0.0

    c_norm = math.hypot(math.hypot(cx, cy), cz)
    if c_norm > 1e-3 * w_sum:
        lat, lon, _ = ecef_to_geodetic_scalar(cx / w_sum, cy / w_sum, cz / w_sum)
    else:
        lat, lon = first_pos if first_pos is not None else (0.0, 0.0)

    def eval_obj_gnorm(la: float, lo: float) -> tuple[float, float]:
        acc = 0.0
        gn_c = ge_c = 0.0
        for i in range(n):
            wi = 1.0 if weights is None else float(weights[i])
            if wi > 0.0:
                az, _, s = geodesic_inverse_scalar(la, lo, float(lats[i]), float(lons[i]))
                acc += wi * s * s
                if s > 1e-12:
                    sa, ca = _sincosd_scalar(az)
                    gn_c -= wi * s * ca
                    ge_c -= wi * s * sa
        inv_w_c = 1.0 / w_sum
        return 0.5 * acc * inv_w_c, math.hypot(gn_c * inv_w_c, ge_c * inv_w_c)

    tol_m = tol if (math.isfinite(tol) and tol > 0.0) else 1e-9
    obj, _ = eval_obj_gnorm(lat, lon)
    max_step = 0.5 * math.pi * WGS84_B

    for _ in range(max(1, int(max_iter))):
        gn = ge = hnn = hne = hee = 0.0
        for i in range(n):
            wi = 1.0 if weights is None else float(weights[i])
            if wi == 0.0:
                continue
            azi1, _, s, _, m12, _, cap_m21, _ = geodesic_inverse_full_scalar(
                lat, lon, float(lats[i]), float(lons[i])
            )
            if s <= 1e-12:
                hnn += wi
                hee += wi
                continue
            sa, ca = _sincosd_scalar(azi1)
            gn -= wi * s * ca
            ge -= wi * s * sa
            lam_perp = max(-10.0, min(10.0, s * cap_m21 / m12)) if abs(m12) > 1e-12 else 1.0
            hnn += wi * (ca * ca + lam_perp * sa * sa)
            hne += wi * ((1.0 - lam_perp) * ca * sa)
            hee += wi * (sa * sa + lam_perp * ca * ca)
        inv_w = 1.0 / w_sum
        gn *= inv_w
        ge *= inv_w
        hnn *= inv_w
        hne *= inv_w
        hee *= inv_w
        g_norm = math.hypot(gn, ge)
        if g_norm <= tol_m:
            break
        det = hnn * hee - hne * hne
        tr = hnn + hee
        if hnn > 0.0 and hee > 0.0 and det > 1e-10 * tr * tr:
            dn = -(hee * gn - hne * ge) / det
            de = -(-hne * gn + hnn * ge) / det
        else:
            dn, de = -gn, -ge
        step_len = math.hypot(dn, de)
        if step_len > max_step:
            sc = max_step / step_len
            dn *= sc
            de *= sc
            step_len = max_step
        if step_len <= tol_m:
            break
        if dn * gn + de * ge >= 0.0:
            dn, de = -gn, -ge
            step_len = min(g_norm, max_step)
        dir_azi = _atan2d_wrap360_scalar(de, dn)
        alpha = 1.0
        accepted = False
        u_tol = 1e-13 * (1.0 + obj)
        for _ in range(20):
            cand_la, cand_lo, _ = geodesic_direct_scalar(lat, lon, dir_azi, alpha * step_len)
            cand_obj, cand_g_norm = eval_obj_gnorm(cand_la, cand_lo)
            if cand_obj < obj or (cand_obj <= obj + u_tol and cand_g_norm < g_norm):
                lat, lon, obj = cand_la, cand_lo, cand_obj
                accepted = True
                break
            alpha *= 0.5
            if alpha * step_len <= tol_m * 0.1:
                break
        if not accepted or alpha * step_len <= tol_m:
            break

    rms = math.sqrt(max(0.0, 2.0 * obj))
    return _canon_zero_f(lat), wrap_lon180_scalar(lon), _canon_zero_f(rms)


def _geodesic_median_py(
    lats: FloatArray,
    lons: FloatArray,
    weights: FloatArray | None,
    tol: float,
    max_iter: int,
) -> tuple[float, float, float]:
    from dromic._geodesic import (
        geodesic_direct_scalar,
        geodesic_distance_scalar,
        geodesic_inverse_full_scalar,
        geodesic_inverse_scalar,
    )

    n = lats.size
    if n == 0 or lons.size != n:
        return math.nan, math.nan, math.nan
    if weights is not None and weights.size != n:
        return math.nan, math.nan, math.nan

    w_sum = 0.0
    cx = cy = cz = 0.0
    first_pos: tuple[float, float] | None = None
    for i in range(n):
        la, lo = float(lats[i]), float(lons[i])
        if not (abs(la) <= 90.0 and math.isfinite(lo)):
            return math.nan, math.nan, math.nan
        wi = 1.0 if weights is None else float(weights[i])
        if not (math.isfinite(wi) and wi >= 0.0):
            return math.nan, math.nan, math.nan
        if wi > 0.0:
            if first_pos is None:
                first_pos = (la, wrap_lon180_scalar(lo))
            x, y, z = geodetic_to_ecef_scalar(la, lo, 0.0)
            cx += wi * x
            cy += wi * y
            cz += wi * z
            w_sum += wi
    if not (math.isfinite(w_sum) and w_sum > 0.0):
        return math.nan, math.nan, math.nan
    if n == 1:
        return _canon_zero_f(float(lats[0])), wrap_lon180_scalar(float(lons[0])), 0.0

    c_norm = math.hypot(math.hypot(cx, cy), cz)
    if c_norm > 1e-3 * w_sum:
        lat, lon, _ = ecef_to_geodetic_scalar(cx / w_sum, cy / w_sum, cz / w_sum)
    else:
        lat, lon = first_pos if first_pos is not None else (0.0, 0.0)

    def eval_obj(la: float, lo: float) -> float:
        acc = 0.0
        for i in range(n):
            wi = 1.0 if weights is None else float(weights[i])
            if wi > 0.0:
                acc += wi * geodesic_distance_scalar(la, lo, float(lats[i]), float(lons[i]))
        return acc / w_sum

    tol_m = tol if (math.isfinite(tol) and tol > 0.0) else 1e-9
    obj = eval_obj(lat, lon)
    max_step = 0.5 * math.pi * WGS84_B

    for _ in range(max(1, int(max_iter))):
        rn = re = denom = w0 = hnn = hne = hee = 0.0
        # Track nearest vertex so vertex-dominated medians snap cleanly without crawling.
        nearest_idx = -1
        nearest_s = math.inf
        for i in range(n):
            wi = 1.0 if weights is None else float(weights[i])
            if wi == 0.0:
                continue
            azi1, _, s, _, m12, _, cap_m21, _ = geodesic_inverse_full_scalar(
                lat, lon, float(lats[i]), float(lons[i])
            )
            if s <= 1e-11:
                w0 += wi
                continue
            if s < nearest_s:
                nearest_s = s
                nearest_idx = i
            sa, ca = _sincosd_scalar(azi1)
            rn += wi * ca
            re += wi * sa
            denom += wi / s
            curv = max(0.0, cap_m21 / m12) if abs(m12) > 1e-12 else 1.0 / s
            hnn += wi * curv * sa * sa
            hne -= wi * curv * sa * ca
            hee += wi * curv * ca * ca

        r_norm = math.hypot(rn, re)
        if w0 > 0.0 and r_norm <= w0 * (1.0 + 1e-13):
            break
        if r_norm == 0.0 or denom == 0.0:
            break
        gamma = max(0.0, 1.0 - w0 / r_norm) if w0 > 0.0 else 1.0
        dn = gamma * rn / denom
        de = gamma * re / denom
        if w0 == 0.0:
            det = hnn * hee - hne * hne
            tr = hnn + hee
            if hnn > 0.0 and hee > 0.0 and det > 1e-12 * tr * tr:
                ndn = (hee * rn - hne * re) / det
                nde = (-hne * rn + hnn * re) / det
                if ndn * rn + nde * re > 0.0:
                    dn, de = ndn, nde
        step_len = math.hypot(dn, de)
        if step_len > max_step:
            sc = max_step / step_len
            dn *= sc
            de *= sc
            step_len = max_step
        if step_len <= tol_m:
            break
        dir_azi = _atan2d_wrap360_scalar(de, dn)
        alpha = 1.0
        accepted = False
        u_tol = 1e-13 * (1.0 + obj)
        for _ in range(25):
            cand_la, cand_lo, _ = geodesic_direct_scalar(lat, lon, dir_azi, alpha * step_len)
            cand_obj = eval_obj(cand_la, cand_lo)
            ok = cand_obj < obj
            if not ok and w0 == 0.0 and cand_obj <= obj + u_tol:
                crn = cre = 0.0
                hit_v = False
                for i in range(n):
                    wi = 1.0 if weights is None else float(weights[i])
                    if wi == 0.0:
                        continue
                    az, _, s = geodesic_inverse_scalar(
                        cand_la, cand_lo, float(lats[i]), float(lons[i])
                    )
                    if s <= 1e-12:
                        hit_v = True
                        break
                    sa, ca = _sincosd_scalar(az)
                    crn += wi * ca
                    cre += wi * sa
                if not hit_v and math.hypot(crn, cre) < r_norm:
                    ok = True
            if ok:
                lat, lon, obj = cand_la, cand_lo, cand_obj
                accepted = True
                break
            alpha *= 0.5
            if alpha * step_len <= tol_m * 0.1:
                break
        if not accepted and nearest_idx >= 0:
            v_la, v_lo = float(lats[nearest_idx]), float(lons[nearest_idx])
            v_obj = eval_obj(v_la, v_lo)
            if v_obj < obj:
                lat, lon, obj = v_la, v_lo, v_obj
                accepted = True
        if not accepted or alpha * step_len <= tol_m:
            break

    return _canon_zero_f(lat), wrap_lon180_scalar(lon), _canon_zero_f(obj)


def _circle_2pts_py(la1: float, lo1: float, la2: float, lo2: float) -> tuple[float, float, float]:
    from dromic._geodesic import geodesic_direct_scalar, geodesic_inverse_scalar

    azi1, _, s12 = geodesic_inverse_scalar(la1, lo1, la2, lo2)
    if s12 == 0.0:
        return _canon_zero_f(la1), wrap_lon180_scalar(lo1), 0.0
    clat, clon, _ = geodesic_direct_scalar(la1, lo1, azi1, 0.5 * s12)
    return _canon_zero_f(clat), wrap_lon180_scalar(clon), 0.5 * s12


def _circle_3pts_py(
    p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float]
) -> tuple[float, float, float] | None:
    from dromic._geodesic import (
        geodesic_direct_scalar,
        geodesic_distance_scalar,
        geodesic_inverse_scalar,
    )

    x0, y0, z0 = geodetic_to_ecef_scalar(p0[0], p0[1], 0.0)
    x1, y1, z1 = geodetic_to_ecef_scalar(p1[0], p1[1], 0.0)
    x2, y2, z2 = geodetic_to_ecef_scalar(p2[0], p2[1], 0.0)
    ax, ay, az = x1 - x0, y1 - y0, z1 - z0
    bx, by, bz = x2 - x0, y2 - y0, z2 - z0
    nx, ny, nz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
    norm = math.hypot(math.hypot(nx, ny), nz)
    if not (math.isfinite(norm) and norm > 1e-6):
        return None
    if nx * x0 + ny * y0 + nz * z0 < 0.0:
        nx, ny, nz = -nx, -ny, -nz
    scale = WGS84_A / norm
    lat, lon, _ = ecef_to_geodetic_scalar(nx * scale, ny * scale, nz * scale)

    for _ in range(14):
        a0, _, d0 = geodesic_inverse_scalar(lat, lon, p0[0], p0[1])
        a1, _, d1 = geodesic_inverse_scalar(lat, lon, p1[0], p1[1])
        a2, _, d2 = geodesic_inverse_scalar(lat, lon, p2[0], p2[1])
        f1, f2 = d1 - d0, d2 - d0
        if max(abs(f1), abs(f2)) <= 1e-10:
            return _canon_zero_f(lat), wrap_lon180_scalar(lon), (d0 + d1 + d2) / 3.0
        s0, c0 = _sincosd_scalar(a0)
        s1, c1 = _sincosd_scalar(a1)
        s2, c2 = _sincosd_scalar(a2)
        j00, j01 = c0 - c1, s0 - s1
        j10, j11 = c0 - c2, s0 - s2
        det = j00 * j11 - j01 * j10
        if abs(det) < 1e-14:
            return None
        dn = -(j11 * f1 - j01 * f2) / det
        de = -(-j10 * f1 + j00 * f2) / det
        step = math.hypot(dn, de)
        if not math.isfinite(step):
            return None
        capped = min(step, 0.25 * math.pi * WGS84_B)
        lat, lon, _ = geodesic_direct_scalar(lat, lon, _atan2d_wrap360_scalar(de, dn), capped)
        if step <= 1e-10:
            break
    d0 = geodesic_distance_scalar(lat, lon, p0[0], p0[1])
    d1 = geodesic_distance_scalar(lat, lon, p1[0], p1[1])
    d2 = geodesic_distance_scalar(lat, lon, p2[0], p2[1])
    if max(abs(d1 - d0), abs(d2 - d0)) <= 1e-5:
        return _canon_zero_f(lat), wrap_lon180_scalar(lon), max(d0, d1, d2)
    return None


def _geodesic_enclosing_circle_py(lats: FloatArray, lons: FloatArray) -> tuple[float, float, float]:
    from dromic._geodesic import geodesic_distance_scalar

    n = lats.size
    if n == 0 or lons.size != n:
        return math.nan, math.nan, math.nan
    for i in range(n):
        if not (abs(float(lats[i])) <= 90.0 and math.isfinite(float(lons[i]))):
            return math.nan, math.nan, math.nan
    if n == 1:
        return _canon_zero_f(float(lats[0])), wrap_lon180_scalar(float(lons[0])), 0.0
    if n == 2:
        return _circle_2pts_py(float(lats[0]), float(lons[0]), float(lats[1]), float(lons[1]))

    i0 = max(
        range(1, n),
        key=lambda i: geodesic_distance_scalar(
            float(lats[0]), float(lons[0]), float(lats[i]), float(lons[i])
        ),
    )
    i1 = max(
        range(n),
        key=lambda i: geodesic_distance_scalar(
            float(lats[i0]), float(lons[i0]), float(lats[i]), float(lons[i])
        ),
    )
    support = [i0] if i1 == i0 else [i0, i1]
    clat, clon, rad = _circle_2pts_py(
        float(lats[i0]), float(lons[i0]), float(lats[i1]), float(lons[i1])
    )

    for _ in range(64):
        far_idx = 0
        far_d = -1.0
        for i in range(n):
            d = geodesic_distance_scalar(float(lats[i]), float(lons[i]), clat, clon)
            if d > far_d:
                far_d = d
                far_idx = i
        if far_d <= rad + 1e-7 * (1.0 + rad) or far_idx in support:
            return _canon_zero_f(clat), wrap_lon180_scalar(clon), _canon_zero_f(max(rad, far_d))
        support.append(far_idx)
        m = len(support)
        best: tuple[float, float, float, list[int]] | None = None

        def covers(la: float, lo: float, r: float, idxs: list[int]) -> bool:
            tol = 1e-6 * (1.0 + r)
            return all(
                geodesic_distance_scalar(la, lo, float(lats[idx]), float(lons[idx])) <= r + tol
                for idx in idxs
            )

        for a in range(m):
            for b in range(a + 1, m):
                ia, ib = support[a], support[b]
                la, lo, r = _circle_2pts_py(
                    float(lats[ia]), float(lons[ia]), float(lats[ib]), float(lons[ib])
                )
                if covers(la, lo, r, support) and (best is None or r < best[2]):
                    best = (la, lo, r, [ia, ib])
        for a in range(m):
            for b in range(a + 1, m):
                for c in range(b + 1, m):
                    ia, ib, ic = support[a], support[b], support[c]
                    cand = _circle_3pts_py(
                        (float(lats[ia]), float(lons[ia])),
                        (float(lats[ib]), float(lons[ib])),
                        (float(lats[ic]), float(lons[ic])),
                    )
                    if cand is not None:
                        la, lo, r = cand
                        if covers(la, lo, r, support) and (best is None or r < best[2]):
                            best = (la, lo, r, [ia, ib, ic])
        if best is None:
            break
        clat, clon, rad, support = best

    final_r = max(
        geodesic_distance_scalar(float(lats[i]), float(lons[i]), clat, clon) for i in range(n)
    )
    return _canon_zero_f(clat), wrap_lon180_scalar(clon), _canon_zero_f(final_r)


def _cpa_core_py(
    lat1: float,
    lon1: float,
    azi1: float,
    speed1: float,
    lat2: float,
    lon2: float,
    azi2: float,
    speed2: float,
    t_min: float,
    t_max: float | None,
    is_rhumb: bool,
) -> tuple[float, float, float, float, float, float]:
    from dromic import rhumb_direct_scalar
    from dromic._geodesic import geodesic_direct_scalar, geodesic_inverse_scalar

    nan6 = (math.nan, math.nan, math.nan, math.nan, math.nan, math.nan)
    if not (
        abs(lat1) <= 90.0
        and math.isfinite(lon1)
        and math.isfinite(azi1)
        and math.isfinite(speed1)
        and speed1 >= 0.0
        and abs(lat2) <= 90.0
        and math.isfinite(lon2)
        and math.isfinite(azi2)
        and math.isfinite(speed2)
        and speed2 >= 0.0
        and math.isfinite(t_min)
    ):
        return nan6
    vmax = max(speed1, speed2)
    if t_max is None:
        t_hi = t_min if vmax == 0.0 else t_min + (math.pi * WGS84_A) / vmax
    else:
        if not (math.isfinite(t_max) and t_max >= t_min):
            return nan6
        t_hi = t_max

    def eval_at(t: float) -> tuple[float, float, float, float, float, float]:
        if is_rhumb:
            la1, lo1 = rhumb_direct_scalar(lat1, lon1, azi1, speed1 * t)
            th1 = azi1
            la2, lo2 = rhumb_direct_scalar(lat2, lon2, azi2, speed2 * t)
            th2 = azi2
        else:
            la1, lo1, th1 = geodesic_direct_scalar(lat1, lon1, azi1, speed1 * t)
            la2, lo2, th2 = geodesic_direct_scalar(lat2, lon2, azi2, speed2 * t)
        if not (
            math.isfinite(la1) and math.isfinite(lo1) and math.isfinite(la2) and math.isfinite(lo2)
        ):
            return math.nan, math.nan, la1, lo1, la2, lo2
        g1, g2, s = geodesic_inverse_scalar(la1, lo1, la2, lo2)
        _, c1 = _sincosd_scalar(th1 - g1)
        _, c2 = _sincosd_scalar(th2 - g2)
        return s, -speed1 * c1 + speed2 * c2, la1, lo1, la2, lo2

    if t_hi == t_min or vmax == 0.0:
        d, _, la1, lo1, la2, lo2 = eval_at(t_min)
        if not math.isfinite(d):
            return nan6
        return _canon_zero_f(t_min), _canon_zero_f(d), la1, lo1, la2, lo2

    span = t_hi - t_min
    samples = max(32, min(512, int(16.0 * vmax * span / (math.pi * WGS84_A))))
    dt = span / samples
    best_t = t_min
    best_d = math.inf
    best_dp_abs = math.inf
    best_st = (math.nan, math.nan, math.nan, math.nan)

    def upd(t: float, d: float, dp: float, la1: float, lo1: float, la2: float, lo2: float) -> None:
        nonlocal best_t, best_d, best_dp_abs, best_st
        if not math.isfinite(d):
            return
        dp_abs = abs(dp)
        tol = 1e-11 * (1.0 + min(best_d, d))
        if (
            not math.isfinite(best_d)
            or d < best_d - tol
            or (abs(d - best_d) <= tol and dp_abs < best_dp_abs)
        ):
            best_t, best_d, best_dp_abs, best_st = t, d, dp_abs, (la1, lo1, la2, lo2)

    prev_t = t_min
    prev_d, prev_dp, la1_0, lo1_0, la2_0, lo2_0 = eval_at(t_min)
    upd(prev_t, prev_d, prev_dp, la1_0, lo1_0, la2_0, lo2_0)

    for k in range(1, samples + 1):
        cur_t = t_hi if k == samples else t_min + k * dt
        cur_d, cur_dp, la1, lo1, la2, lo2 = eval_at(cur_t)
        upd(cur_t, cur_d, cur_dp, la1, lo1, la2, lo2)
        if math.isfinite(prev_d) and math.isfinite(cur_d) and prev_dp <= 0.0 and cur_dp >= 0.0:
            a, b, fa, fb = prev_t, cur_t, prev_dp, cur_dp
            for _ in range(56):
                width = b - a
                if width <= 1e-13 * (1.0 + max(abs(a), abs(b))):
                    break
                mid = 0.5 * (a + b)
                denom = fb - fa
                t_sec = a - fa * width / denom if denom > 0.0 else mid
                margin = 0.05 * width
                t_try = t_sec if a + margin < t_sec < b - margin else mid
                dm, fm, mla1, mlo1, mla2, mlo2 = eval_at(t_try)
                upd(t_try, dm, fm, mla1, mlo1, mla2, mlo2)
                if not math.isfinite(dm) or dm <= 1e-11 or abs(fm) <= 1e-14 * vmax:
                    break
                if fm <= 0.0:
                    a, fa = t_try, fm
                else:
                    b, fb = t_try, fm
        prev_t, prev_d, prev_dp = cur_t, cur_d, cur_dp

    if not math.isfinite(best_d):
        return nan6
    return _canon_zero_f(best_t), _canon_zero_f(best_d), *best_st


# ---------------------------------------------------------------------------
# Public WGS84 Entrypoints
# ---------------------------------------------------------------------------


def geodesic_mean(
    lats: ArrayLike,
    lons: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    tol: float = 1e-9,
    max_iter: int = 50,
) -> tuple[float, float, float]:
    """Compute the exact weighted WGS84 Fréchet / Karcher mean `(lat, lon, rms_dist_m)`."""
    la = _extract_1d(lats, "lats")
    lo = _extract_1d(lons, "lons")
    w = None if weights is None else _extract_1d(weights, "weights")
    mod, _, _ = _active_rust()
    if mod is not None and hasattr(mod, "geodesic_mean_wgs84"):
        return cast(
            tuple[float, float, float],
            mod.geodesic_mean_wgs84(la, lo, w, float(tol), int(max_iter)),
        )
    return _geodesic_mean_py(la, lo, w, float(tol), int(max_iter))


def geodesic_median(
    lats: ArrayLike,
    lons: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    tol: float = 1e-9,
    max_iter: int = 100,
) -> tuple[float, float, float]:
    """Compute the exact weighted WGS84 Riemannian geometric median `(lat, lon, mean_dist_m)`."""
    la = _extract_1d(lats, "lats")
    lo = _extract_1d(lons, "lons")
    w = None if weights is None else _extract_1d(weights, "weights")
    mod, _, _ = _active_rust()
    if mod is not None and hasattr(mod, "geodesic_median_wgs84"):
        return cast(
            tuple[float, float, float],
            mod.geodesic_median_wgs84(la, lo, w, float(tol), int(max_iter)),
        )
    return _geodesic_median_py(la, lo, w, float(tol), int(max_iter))


def geodesic_enclosing_circle(lats: ArrayLike, lons: ArrayLike) -> tuple[float, float, float]:
    """Compute the smallest WGS84 geodesic circle `(center_lat, center_lon, radius_m)`."""
    la = _extract_1d(lats, "lats")
    lo = _extract_1d(lons, "lons")
    mod, _, _ = _active_rust()
    if mod is not None and hasattr(mod, "geodesic_enclosing_circle_wgs84"):
        return cast(tuple[float, float, float], mod.geodesic_enclosing_circle_wgs84(la, lo))
    return _geodesic_enclosing_circle_py(la, lo)


def geodesic_cpa_scalar(
    lat1: ScalarInput,
    lon1: ScalarInput,
    azi1: ScalarInput,
    speed1: ScalarInput,
    lat2: ScalarInput,
    lon2: ScalarInput,
    azi2: ScalarInput,
    speed2: ScalarInput,
    *,
    t_min: ScalarInput = 0.0,
    t_max: ScalarInput | None = None,
) -> tuple[float, float, float, float, float, float]:
    """Compute scalar exact WGS84 Closest Point of Approach for two constant-speed geodesic tracks.

    Returns `(t_cpa_s, dist_m, lat1_cpa, lon1_cpa, lat2_cpa, lon2_cpa)`.
    """
    tm = None if t_max is None else float(t_max)
    mod, _, _ = _active_rust()
    if mod is not None and hasattr(mod, "geodesic_cpa_scalar"):
        return cast(
            tuple[float, float, float, float, float, float],
            mod.geodesic_cpa_scalar(
                float(lat1),
                float(lon1),
                float(azi1),
                float(speed1),
                float(lat2),
                float(lon2),
                float(azi2),
                float(speed2),
                float(t_min),
                tm,
            ),
        )
    return _cpa_core_py(
        float(lat1),
        float(lon1),
        float(azi1),
        float(speed1),
        float(lat2),
        float(lon2),
        float(azi2),
        float(speed2),
        float(t_min),
        tm,
        False,
    )


def rhumb_cpa_scalar(
    lat1: ScalarInput,
    lon1: ScalarInput,
    azi1: ScalarInput,
    speed1: ScalarInput,
    lat2: ScalarInput,
    lon2: ScalarInput,
    azi2: ScalarInput,
    speed2: ScalarInput,
    *,
    t_min: ScalarInput = 0.0,
    t_max: ScalarInput | None = None,
) -> tuple[float, float, float, float, float, float]:
    """Compute scalar exact WGS84 Closest Point of Approach for two constant-speed rhumb tracks.

    Returns `(t_cpa_s, dist_m, lat1_cpa, lon1_cpa, lat2_cpa, lon2_cpa)`.
    """
    tm = None if t_max is None else float(t_max)
    mod, _, _ = _active_rust()
    if mod is not None and hasattr(mod, "rhumb_cpa_scalar"):
        return cast(
            tuple[float, float, float, float, float, float],
            mod.rhumb_cpa_scalar(
                float(lat1),
                float(lon1),
                float(azi1),
                float(speed1),
                float(lat2),
                float(lon2),
                float(azi2),
                float(speed2),
                float(t_min),
                tm,
            ),
        )
    return _cpa_core_py(
        float(lat1),
        float(lon1),
        float(azi1),
        float(speed1),
        float(lat2),
        float(lon2),
        float(azi2),
        float(speed2),
        float(t_min),
        tm,
        True,
    )


def _cpa_dispatch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi1: ArrayLike,
    speed1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    azi2: ArrayLike,
    speed2: ArrayLike,
    t_min: ArrayLike,
    t_max: ArrayLike | None,
    threads: int | None,
    is_rhumb: bool,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    args_req = (lat1, lon1, azi1, speed1, lat2, lon2, azi2, speed2, t_min)
    all_scalar = all(_is_scalar(v) for v in args_req) and (t_max is None or _is_scalar(t_max))
    if all_scalar:
        fn = rhumb_cpa_scalar if is_rhumb else geodesic_cpa_scalar
        return fn(
            _as_f(lat1),
            _as_f(lon1),
            _as_f(azi1),
            _as_f(speed1),
            _as_f(lat2),
            _as_f(lon2),
            _as_f(azi2),
            _as_f(speed2),
            t_min=_as_f(t_min),
            t_max=None if t_max is None else _as_f(t_max),
        )
    mod, par, _ = _active_rust()
    batch_name = "rhumb_cpa_batch" if is_rhumb else "geodesic_cpa_batch"
    if mod is not None and hasattr(mod, batch_name):
        return cast(
            tuple[Any, Any, Any, Any, Any, Any],
            getattr(mod, batch_name)(
                *[_promote(v) for v in args_req],
                None if t_max is None else _promote(t_max),
                threads,
                par,
                64,
            ),
        )
    promoted = [_promote(v) for v in args_req]
    if t_max is not None:
        promoted.append(_promote(t_max))
    b = np.broadcast_arrays(*promoted)
    shape = b[0].shape
    flat = [np.ascontiguousarray(a_i, dtype=np.float64).ravel() for a_i in b]
    n = flat[0].size
    outs = [np.empty(n, dtype=np.float64) for _ in range(6)]
    for i in range(n):
        tm = None if t_max is None else float(flat[9][i])
        res = _cpa_core_py(
            float(flat[0][i]),
            float(flat[1][i]),
            float(flat[2][i]),
            float(flat[3][i]),
            float(flat[4][i]),
            float(flat[5][i]),
            float(flat[6][i]),
            float(flat[7][i]),
            float(flat[8][i]),
            tm,
            is_rhumb,
        )
        for j in range(6):
            outs[j][i] = res[j]
    return tuple(o.reshape(shape) for o in outs)  # type: ignore[return-value]


def geodesic_cpa(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi1: ArrayLike,
    speed1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    azi2: ArrayLike,
    speed2: ArrayLike,
    *,
    t_min: ArrayLike = 0.0,
    t_max: ArrayLike | None = None,
    threads: int | None = None,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Compute exact WGS84 Closest Point of Approach for constant-speed geodesic track pair(s).

    Returns `(t_cpa_s, dist_m, lat1_cpa, lon1_cpa, lat2_cpa, lon2_cpa)`.
    """
    return _cpa_dispatch(
        lat1, lon1, azi1, speed1, lat2, lon2, azi2, speed2, t_min, t_max, threads, False
    )


def rhumb_cpa(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi1: ArrayLike,
    speed1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    azi2: ArrayLike,
    speed2: ArrayLike,
    *,
    t_min: ArrayLike = 0.0,
    t_max: ArrayLike | None = None,
    threads: int | None = None,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Compute exact WGS84 Closest Point of Approach for constant-speed rhumb track pair(s).

    Returns `(t_cpa_s, dist_m, lat1_cpa, lon1_cpa, lat2_cpa, lon2_cpa)`.
    """
    return _cpa_dispatch(
        lat1, lon1, azi1, speed1, lat2, lon2, azi2, speed2, t_min, t_max, threads, True
    )
