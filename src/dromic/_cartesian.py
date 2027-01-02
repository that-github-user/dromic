"""3-D Earth geodetic Cartesian transforms (LLA <-> ECEF <-> ENU / NED / AER),
ellipsoidal line-of-sight, ray-ellipsoid intersection, and geometric horizon.

Supports:
- Pure-Python scalar (`math`) and vectorized NumPy (`numpy`) kernels with zero compiled deps.
- Optional Rust multi-ISA SIMD + Rayon acceleration (`dromic[rust]`, auto-active on import).
- Python Array API (`PyTorch` CPU/GPU and `JAX` `jit`/`grad`/`vmap`) with exact smooth
  automatic differentiation (including across the equator with zero `sqrt(0)` NaN gradients).
- WGS84 top-level functions and arbitrary `Ellipsoid` (`|f| <= 0.01`) methods.
"""

from __future__ import annotations

import math
import sys
from typing import Any, cast

import numpy as np

from dromic._arrays import is_foreign, latitude_sine_cosine, resolve, sine_cosine
from dromic._constants import WGS84_A, WGS84_E2, WGS84_F
from dromic._interop import _from_arrow_1d_float64
from dromic._math import _as_float64_masked_safe, wrap_lon180_scalar
from dromic._types import ArrayLike, FloatArray, ScalarInput

_DEG2RAD: float = math.pi / 180.0
_RAD2DEG: float = 180.0 / math.pi
_SQRT3: float = math.sqrt(3.0)
_WGS84_ONE_M_E2: float = (1.0 - WGS84_F) * (1.0 - WGS84_F)

_SCALAR_TYPES = (int, float, np.floating, np.integer)


def _is_scalar(x: Any) -> bool:
    if isinstance(x, _SCALAR_TYPES):
        return True
    if isinstance(x, np.ndarray) and not isinstance(x, np.ma.MaskedArray):
        return x.ndim == 0
    return False


def _canon_zero_f(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _sincosd_lat_scalar(lat_deg: float) -> tuple[float, float]:
    abs_lat = abs(lat_deg)
    if abs_lat > 45.0:
        r = (90.0 - abs_lat) * _DEG2RAD
        s = math.cos(r)
        c = math.sin(r)
    else:
        r = abs_lat * _DEG2RAD
        s = math.sin(r)
        c = math.cos(r)
    if lat_deg < 0.0:
        s = -s
    return _canon_zero_f(s), _canon_zero_f(c)


def _sincosd_scalar(deg: float) -> tuple[float, float]:
    r = math.remainder(deg, 360.0)
    q = round(r / 90.0)
    d = (r - 90.0 * q) * _DEG2RAD
    s0 = math.sin(d)
    c0 = math.cos(d)
    qm = q % 4
    if qm == 0:
        sv, cv = s0, c0
    elif qm == 1:
        sv, cv = c0, -s0
    elif qm == 2:
        sv, cv = -s0, -c0
    else:
        sv, cv = -c0, s0
    return _canon_zero_f(sv), _canon_zero_f(cv)


def _atan2d_lat_scalar(y: float, x: float) -> float:
    if math.isnan(y) or math.isnan(x):
        return math.nan
    ay = abs(y)
    if ay > x:
        pos = 90.0 - math.atan2(x, ay) * _RAD2DEG
    else:
        pos = math.atan2(ay, x) * _RAD2DEG
    return _canon_zero_f(-pos if y < 0.0 else pos)


def _atan2d_wrap360_scalar(y: float, x: float) -> float:
    if math.isnan(y) or math.isnan(x):
        return math.nan
    ay = abs(y)
    ax = abs(x)
    if ay > ax:
        ang = math.atan2(ax, ay) * _RAD2DEG
        pos = 90.0 + ang if x < 0.0 else 90.0 - ang
    else:
        ang = math.atan2(ay, ax) * _RAD2DEG
        pos = 180.0 - ang if x < 0.0 else ang
    if y < 0.0:
        out = 360.0 - pos
        return 0.0 if out >= 360.0 else out
    return _canon_zero_f(pos)


def _lon_atan2d_scalar(y: float, x: float) -> float:
    if x == 0.0 and y == 0.0:
        return 0.0
    ay = abs(y)
    ax = abs(x)
    if ay > ax:
        ang = math.atan2(ax, ay) * _RAD2DEG
        pos = 90.0 + ang if x < 0.0 else 90.0 - ang
    else:
        ang = math.atan2(ay, ax) * _RAD2DEG
        pos = 180.0 - ang if x < 0.0 else ang
    lon = -pos if y < 0.0 else pos
    return -180.0 if lon == 180.0 else _canon_zero_f(lon)


def _active_rust() -> tuple[Any | None, bool, int]:
    """Return `(dromic_rs_module, parallel, parallel_threshold)` when Rust backend is active."""
    from dromic._geodesic import _active_geodesic_bundle

    bundle = _active_geodesic_bundle()
    if bundle.name == "rust":
        mod = sys.modules.get("dromic_rs")
        if mod is not None:
            return mod, bundle.parallel, bundle.parallel_threshold
    return None, True, 2048


def _promote(x: Any) -> FloatArray:
    arr = _from_arrow_1d_float64(x)
    if arr is not None:
        return arr
    return _as_float64_masked_safe(x)


def _check_out3(out: Any, shape: tuple[int, ...]) -> tuple[FloatArray, FloatArray, FloatArray]:
    if not isinstance(out, (tuple, list)) or len(out) != 3:
        raise ValueError("out must be a 3-tuple of C-contiguous writeable float64 ndarrays.")
    res: list[FloatArray] = []
    for buf in out:
        if not isinstance(buf, np.ndarray) or isinstance(buf, np.ma.MaskedArray):
            raise TypeError("Each out buffer must be a numpy.ndarray.")
        if buf.dtype != np.float64:
            raise TypeError(f"out buffers must have dtype float64, got {buf.dtype}.")
        if buf.shape != shape:
            raise ValueError(f"out buffer shape {buf.shape} does not match expected {shape}.")
        if not buf.flags.c_contiguous or not buf.flags.writeable:
            raise ValueError("out buffers must be C-contiguous and writeable.")
        res.append(buf)
    if (
        np.shares_memory(res[0], res[1])
        or np.shares_memory(res[0], res[2])
        or np.shares_memory(res[1], res[2])
    ):
        raise ValueError("out buffers must not share memory with each other.")
    return res[0], res[1], res[2]


def _write_out3(
    out: Any, v0: FloatArray, v1: FloatArray, v2: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    if out is None:
        return v0, v1, v2
    o0, o1, o2 = _check_out3(out, v0.shape)
    np.copyto(o0, v0)
    np.copyto(o1, v1)
    np.copyto(o2, v2)
    return o0, o1, o2


# ---------------------------------------------------------------------------
# Pure-Python Scalar Kernels (WGS84 & Arbitrary Ellipsoid)
# ---------------------------------------------------------------------------


def _geodetic_to_ecef_core_scalar(
    lat: float, lon: float, h: float, a: float, e2: float, one_m_e2: float
) -> tuple[float, float, float]:
    if not (abs(lat) <= 90.0 and math.isfinite(lon) and math.isfinite(h)):
        return math.nan, math.nan, math.nan
    sp, cp = _sincosd_lat_scalar(lat)
    sl, cl = _sincosd_scalar(lon)
    n = a / math.sqrt(1.0 - e2 * sp * sp)
    nh_cp = (n + h) * cp
    return (
        _canon_zero_f(nh_cp * cl),
        _canon_zero_f(nh_cp * sl),
        _canon_zero_f((n * one_m_e2 + h) * sp),
    )


def _oblate_rz_to_lat_h_scalar(
    r_xy: float, z: float, a: float, e2: float, one_m_e2: float
) -> tuple[float, float]:
    max_c = max(r_xy, abs(z))
    if max_c > 1e40:
        inv = 1.0 / max_c
        rs, zs = r_xy * inv, z * inv
        return _atan2d_lat_scalar(zs, rs), max_c * math.hypot(rs, zs) - a
    e4 = e2 * e2
    p = (r_xy / a) ** 2
    q = one_m_e2 * (z / a) ** 2
    r = (p + q - e4) / 6.0
    s = 0.25 * e4 * p * q
    r3 = r * r * r
    disc = s * (s + 2.0 * r3)
    if disc >= 0.0:
        if r <= 0.0 and s == 0.0:
            s_lat = math.sqrt(max(0.0, e4 - p))
            c_lat = math.sqrt(p * one_m_e2)
            lat = _atan2d_lat_scalar(s_lat, c_lat)
            h = -a * math.sqrt(one_m_e2 * max(0.0, e2 - p)) / math.sqrt(e2)
            return lat, _canon_zero_f(h)
        t = r3 + s
        root = math.sqrt(disc)
        t = t + root if t >= 0.0 else t - root
        cb = math.cbrt(t)
        u = r + cb + (r * r) / cb if cb != 0.0 else r
    else:
        ang = math.atan2(math.sqrt(-disc), -(r3 + s)) / 3.0
        s_half = math.sin(0.5 * ang)
        u = (-r) * (_SQRT3 * math.sin(ang) - 2.0 * s_half * s_half)
    v = math.sqrt(u * u + e4 * q)
    uv = (u + v) if u >= 0.0 else (e4 * q) / (v - u)
    if q > u and u > 0.0:
        w = e2 * (q * p * v / (u * u)) / (2.0 * (v + (q - u)))
    else:
        w = e2 * (uv - q) / (2.0 * v)
    k = uv / (math.sqrt(uv + w * w) + w)
    d = k * r_xy / (k + e2)
    lat = _atan2d_lat_scalar(z, d)
    h = ((k - one_m_e2) / k) * math.hypot(d, z)
    return lat, _canon_zero_f(h)


def _ecef_to_geodetic_core_scalar(
    x: float, y: float, z: float, a: float, f: float, e2: float, one_m_e2: float
) -> tuple[float, float, float]:
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return math.nan, math.nan, math.nan
    r_xy = math.hypot(x, y)
    lon = _lon_atan2d_scalar(y, x)
    if f == 0.0:
        if r_xy == 0.0 and z == 0.0:
            return 0.0, 0.0, -a
        return _atan2d_lat_scalar(z, r_xy), lon, _canon_zero_f(math.hypot(r_xy, z) - a)
    if f > 0.0:
        lat, h = _oblate_rz_to_lat_h_scalar(r_xy, z, a, e2, one_m_e2)
        return lat, lon, h
    b = a * (1.0 - f)
    f_eff = -f / (1.0 - f)
    e2_eff = f_eff * (2.0 - f_eff)
    one_m_e2_eff = (1.0 - f_eff) ** 2
    lat_eff, h = _oblate_rz_to_lat_h_scalar(abs(z), r_xy, b, e2_eff, one_m_e2_eff)
    lat_abs = max(0.0, 90.0 - lat_eff)
    return _canon_zero_f(-lat_abs if z < 0.0 else lat_abs), lon, h


def _ecef_to_enu_core_scalar(
    x: float,
    y: float,
    z: float,
    lat0: float,
    lon0: float,
    h0: float,
    a: float,
    e2: float,
    one_m_e2: float,
) -> tuple[float, float, float]:
    if not (
        math.isfinite(x)
        and math.isfinite(y)
        and math.isfinite(z)
        and abs(lat0) <= 90.0
        and math.isfinite(lon0)
        and math.isfinite(h0)
    ):
        return math.nan, math.nan, math.nan
    sp, cp = _sincosd_lat_scalar(lat0)
    sl, cl = _sincosd_scalar(lon0)
    n0 = a / math.sqrt(1.0 - e2 * sp * sp)
    dx = x - (n0 + h0) * cp * cl
    dy = y - (n0 + h0) * cp * sl
    dz = z - (n0 * one_m_e2 + h0) * sp
    e = _canon_zero_f(-sl * dx + cl * dy)
    t = cl * dx + sl * dy
    n = _canon_zero_f(-sp * t + cp * dz)
    u = _canon_zero_f(cp * t + sp * dz)
    return e, n, u


def _enu_to_ecef_core_scalar(
    e: float,
    n: float,
    u: float,
    lat0: float,
    lon0: float,
    h0: float,
    a: float,
    e2: float,
    one_m_e2: float,
) -> tuple[float, float, float]:
    if not (
        math.isfinite(e)
        and math.isfinite(n)
        and math.isfinite(u)
        and abs(lat0) <= 90.0
        and math.isfinite(lon0)
        and math.isfinite(h0)
    ):
        return math.nan, math.nan, math.nan
    sp, cp = _sincosd_lat_scalar(lat0)
    sl, cl = _sincosd_scalar(lon0)
    n0 = a / math.sqrt(1.0 - e2 * sp * sp)
    x0 = (n0 + h0) * cp * cl
    y0 = (n0 + h0) * cp * sl
    z0 = (n0 * one_m_e2 + h0) * sp
    t = -sp * n + cp * u
    return (
        _canon_zero_f(x0 - sl * e + cl * t),
        _canon_zero_f(y0 + cl * e + sl * t),
        _canon_zero_f(z0 + cp * n + sp * u),
    )


def _enu_to_aer_scalar_vals(e: float, n: float, u: float) -> tuple[float, float, float]:
    if not (math.isfinite(e) and math.isfinite(n) and math.isfinite(u)):
        return math.nan, math.nan, math.nan
    rh = math.hypot(e, n)
    slant = math.hypot(rh, u)
    azi = 0.0 if rh == 0.0 else _atan2d_wrap360_scalar(e, n)
    elev = 0.0 if slant == 0.0 else _atan2d_lat_scalar(u, rh)
    return azi, elev, _canon_zero_f(slant)


def _exact_c_hat_scalar(sp: float, h: float, a: float, e2: float, one_m_e2: float) -> float:
    n = a / math.sqrt(1.0 - e2 * sp * sp)
    ep2 = e2 / one_m_e2
    return h * (2.0 * n + h * (1.0 + ep2 * sp * sp))


def _line_of_sight_core_scalar(
    lat1: float,
    lon1: float,
    h1: float,
    lat2: float,
    lon2: float,
    h2: float,
    a: float,
    f: float,
    e2: float,
    one_m_e2: float,
) -> tuple[bool, float, float]:
    if not (
        abs(lat1) <= 90.0
        and math.isfinite(lon1)
        and math.isfinite(h1)
        and abs(lat2) <= 90.0
        and math.isfinite(lon2)
        and math.isfinite(h2)
    ):
        return False, math.nan, math.nan
    sp1, cp1 = _sincosd_lat_scalar(lat1)
    sl1, cl1 = _sincosd_scalar(lon1)
    sp2, cp2 = _sincosd_lat_scalar(lat2)
    sl2, cl2 = _sincosd_scalar(lon2)
    n1 = a / math.sqrt(1.0 - e2 * sp1 * sp1)
    n2 = a / math.sqrt(1.0 - e2 * sp2 * sp2)
    x1, y1, z1 = (n1 + h1) * cp1 * cl1, (n1 + h1) * cp1 * sl1, (n1 * one_m_e2 + h1) * sp1
    x2, y2, z2 = (n2 + h2) * cp2 * cl2, (n2 + h2) * cp2 * sl2, (n2 * one_m_e2 + h2) * sp2
    dx, dy, dz = x2 - x1, y2 - y1, z2 - z1
    slant = math.hypot(math.hypot(dx, dy), dz)
    if slant == 0.0:
        h_min = min(h1, h2)
        return h_min >= 0.0, _canon_zero_f(h_min), 0.0
    a_hat = dx * dx + dy * dy + dz * dz / one_m_e2
    c1_hat = _exact_c_hat_scalar(sp1, h1, a, e2, one_m_e2)
    c2_hat = _exact_c_hat_scalar(sp2, h2, a, e2, one_m_e2)
    two_b_hat = c2_hat - c1_hat - a_hat
    u0 = max(0.0, min(1.0, -0.5 * two_b_hat / a_hat)) if a_hat > 0.0 else 0.0
    g_min = c1_hat + u0 * (two_b_hat + a_hat * u0)
    visible = g_min >= 0.0

    d0 = cp1 * (cl1 * dx + sl1 * dy) + sp1 * dz
    d1 = cp2 * (cl2 * dx + sl2 * dy) + sp2 * dz
    if d0 >= 0.0:
        clearance = h1
    elif d1 <= 0.0:
        clearance = h2
    else:
        lo, hi = 0.0, 1.0
        u = u0 if 0.0 < u0 < 1.0 else 0.5
        sl2 = slant * slant
        best_h = math.nan
        for _ in range(10):
            lat_u, lon_u, h_u = _ecef_to_geodetic_core_scalar(
                x1 + u * dx, y1 + u * dy, z1 + u * dz, a, f, e2, one_m_e2
            )
            best_h = h_u
            spu, cpu = _sincosd_lat_scalar(lat_u)
            slu, clu = _sincosd_scalar(lon_u)
            fu = cpu * (clu * dx + slu * dy) + spu * dz
            if abs(fu) <= 1e-13 * slant:
                break
            if fu < 0.0:
                lo = u
            else:
                hi = u
            if hi - lo <= 1e-15:
                break
            r_eff = max(0.1 * a, a + h_u)
            dfu = max(1.0, sl2 - fu * fu) / r_eff
            u_new = u - fu / dfu
            u = u_new if lo < u_new < hi else 0.5 * (lo + hi)
        clearance = 0.0 if (visible and -1e-6 < best_h < 0.0) else best_h
    return visible, _canon_zero_f(clearance), _canon_zero_f(slant)


def _ray_ellipsoid_core_scalar(
    lat0: float,
    lon0: float,
    h0: float,
    azi: float,
    elev: float,
    a: float,
    f: float,
    e2: float,
    one_m_e2: float,
) -> tuple[float, float, float]:
    if not (
        abs(lat0) <= 90.0
        and math.isfinite(lon0)
        and math.isfinite(h0)
        and math.isfinite(azi)
        and abs(elev) <= 90.0
    ):
        return math.nan, math.nan, math.nan
    sp, cp = _sincosd_lat_scalar(lat0)
    sl, cl = _sincosd_scalar(lon0)
    sa, ca = _sincosd_scalar(azi)
    se, ce = _sincosd_lat_scalar(elev)
    e_d, n_d, u_d = ce * sa, ce * ca, se
    t_dir = -sp * n_d + cp * u_d
    dx = -sl * e_d + cl * t_dir
    dy = cl * e_d + sl * t_dir
    dz = cp * n_d + sp * u_d
    ep2 = e2 / one_m_e2
    n0 = a / math.sqrt(1.0 - e2 * sp * sp)
    a_hat = 1.0 + ep2 * dz * dz
    b_hat = n0 * u_d + h0 * (u_d + ep2 * sp * dz)
    c_hat = h0 * (2.0 * n0 + h0 * (1.0 + ep2 * sp * sp))

    if h0 == 0.0:
        return _canon_zero_f(lat0), wrap_lon180_scalar(lon0), 0.0
    if h0 > 0.0:
        if b_hat >= 0.0:
            return math.nan, math.nan, math.nan
        disc = b_hat * b_hat - a_hat * c_hat
        if disc < 0.0:
            return math.nan, math.nan, math.nan
        t = c_hat / (-b_hat + math.sqrt(disc))
    else:
        disc = b_hat * b_hat - a_hat * c_hat
        if disc < 0.0:
            return math.nan, math.nan, math.nan
        root = math.sqrt(disc)
        t = (-b_hat + root) / a_hat if b_hat <= 0.0 else (-c_hat) / (b_hat + root)

    x0 = (n0 + h0) * cp * cl
    y0 = (n0 + h0) * cp * sl
    z0 = (n0 * one_m_e2 + h0) * sp
    lat, lon, _ = _ecef_to_geodetic_core_scalar(
        x0 + t * dx, y0 + t * dy, z0 + t * dz, a, f, e2, one_m_e2
    )
    return lat, lon, _canon_zero_f(t)


def _horizon_core_scalar(
    lat: float,
    lon: float,
    h: float,
    azi: float,
    a: float,
    f: float,
    e2: float,
    one_m_e2: float,
    ellipsoid: Any = None,
) -> tuple[float, float, float]:
    if not (
        abs(lat) <= 90.0
        and math.isfinite(lon)
        and math.isfinite(h)
        and h >= 0.0
        and math.isfinite(azi)
    ):
        return math.nan, math.nan, math.nan
    if h == 0.0:
        return 0.0, 0.0, 0.0
    sp, cp = _sincosd_lat_scalar(lat)
    sl, cl = _sincosd_scalar(lon)
    sa, ca = _sincosd_scalar(azi)
    ep2 = e2 / one_m_e2
    n0 = a / math.sqrt(1.0 - e2 * sp * sp)
    g = 1.0 + ep2 * sp * sp
    ahh = 1.0 + ep2 * ca * ca * cp * cp
    ahu = ep2 * ca * cp * sp
    c_hat = h * (2.0 * n0 + h * g)
    root_c = math.sqrt(c_hat)
    root_ahh = math.sqrt(ahh)
    tau = (h * ahu - root_c * root_ahh) / n0
    dip = _atan2d_lat_scalar(tau, 1.0)
    sec_e = math.hypot(1.0, tau)
    ce = 1.0 / sec_e
    se = tau * ce
    slant = (n0 * root_c * sec_e) / ((n0 + h * g) * root_ahh - ahu * root_c)

    e_d, n_d, u_d = ce * sa, ce * ca, se
    t_dir = -sp * n_d + cp * u_d
    dx = -sl * e_d + cl * t_dir
    dy = cl * e_d + sl * t_dir
    dz = cp * n_d + sp * u_d
    x0 = (n0 + h) * cp * cl
    y0 = (n0 + h) * cp * sl
    z0 = (n0 * one_m_e2 + h) * sp
    lat_h, lon_h, _ = _ecef_to_geodetic_core_scalar(
        x0 + slant * dx, y0 + slant * dy, z0 + slant * dz, a, f, e2, one_m_e2
    )
    if ellipsoid is None:
        from dromic._geodesic import geodesic_distance_scalar

        ground = geodesic_distance_scalar(lat, lon, lat_h, lon_h)
    else:
        ground = ellipsoid.geodesic_distance_scalar(lat, lon, lat_h, lon_h)
    return _canon_zero_f(slant), _canon_zero_f(ground), _canon_zero_f(dip)


# ---------------------------------------------------------------------------
# Pure-NumPy Vectorized Kernels
# ---------------------------------------------------------------------------


def _sincosd_lat_np(lat: FloatArray) -> tuple[FloatArray, FloatArray]:
    abs_lat = np.abs(lat)
    high = abs_lat > 45.0
    ang = np.where(high, 90.0 - abs_lat, abs_lat) * _DEG2RAD
    s0 = np.sin(ang)
    c0 = np.cos(ang)
    s_abs = np.where(high, c0, s0)
    c_val = np.where(high, s0, c0)
    s_val = np.copysign(s_abs, lat) + 0.0
    return s_val, c_val + 0.0


def _sincosd_np(deg: FloatArray) -> tuple[FloatArray, FloatArray]:
    r = np.remainder(deg + 180.0, 360.0) - 180.0
    q = np.rint(r / 90.0)
    d = (r - 90.0 * q) * _DEG2RAD
    s0 = np.sin(d)
    c0 = np.cos(d)
    qm = np.mod(q.astype(np.int64), 4)
    sv = np.where(qm == 0, s0, np.where(qm == 1, c0, np.where(qm == 2, -s0, -c0))) + 0.0
    cv = np.where(qm == 0, c0, np.where(qm == 1, -s0, np.where(qm == 2, -c0, s0))) + 0.0
    return sv, cv


def _geodetic_to_ecef_np(
    lat: FloatArray, lon: FloatArray, h: FloatArray, a: float, e2: float, one_m_e2: float
) -> tuple[FloatArray, FloatArray, FloatArray]:
    lat_b, lon_b, h_b = np.broadcast_arrays(lat, lon, h)
    valid = (np.abs(lat_b) <= 90.0) & np.isfinite(lon_b) & np.isfinite(h_b)
    la = np.where(valid, lat_b, 0.0)
    lo = np.where(valid, lon_b, 0.0)
    hv = np.where(valid, h_b, 0.0)
    sp, cp = _sincosd_lat_np(la)
    sl, cl = _sincosd_np(lo)
    n = a / np.sqrt(1.0 - e2 * sp * sp)
    nh_cp = (n + hv) * cp
    x = np.where(valid, nh_cp * cl + 0.0, np.nan)
    y = np.where(valid, nh_cp * sl + 0.0, np.nan)
    z = np.where(valid, (n * one_m_e2 + hv) * sp + 0.0, np.nan)
    return x, y, z


def _ecef_to_geodetic_np(
    x: FloatArray, y: FloatArray, z: FloatArray, a: float, f: float, e2: float, one_m_e2: float
) -> tuple[FloatArray, FloatArray, FloatArray]:
    xb, yb, zb = np.broadcast_arrays(x, y, z)
    shape = xb.shape
    xf = np.ascontiguousarray(xb, dtype=np.float64).ravel()
    yf = np.ascontiguousarray(yb, dtype=np.float64).ravel()
    zf = np.ascontiguousarray(zb, dtype=np.float64).ravel()
    n = xf.size
    if n == 0:
        e = np.empty(shape, dtype=np.float64)
        return e, e.copy(), e.copy()

    finite = np.isfinite(xf) & np.isfinite(yf) & np.isfinite(zf)
    xs = np.where(finite, xf, a)
    ys = np.where(finite, yf, 0.0)
    zs = np.where(finite, zf, 0.0)
    r_xy = np.hypot(xs, ys)
    lon = np.where(r_xy == 0.0, 0.0, np.degrees(np.arctan2(ys, xs)))
    lon = np.where(lon == 180.0, -180.0, lon) + 0.0

    if f == 0.0:
        lat = np.degrees(np.arctan2(zs, r_xy)) + 0.0
        h = np.hypot(r_xy, zs) - a + 0.0
        origin = (r_xy == 0.0) & (zs == 0.0)
        lat = np.where(origin, 0.0, lat)
        h = np.where(origin, -a, h)
        return (
            np.where(finite, lat, np.nan).reshape(shape),
            np.where(finite, lon, np.nan).reshape(shape),
            np.where(finite, h, np.nan).reshape(shape),
        )

    if f > 0.0:
        lim_ok = finite & (np.abs(xf) <= 1e40) & (np.abs(yf) <= 1e40) & (np.abs(zf) <= 1e40)
        e4 = e2 * e2
        p = (r_xy / a) ** 2
        q = one_m_e2 * (zs / a) ** 2
        r = (p + q - e4) / 6.0
        s = 0.25 * e4 * p * q
        r3 = r * r * r
        disc = s * (s + 2.0 * r3)
        fast = lim_ok & (r > 0.0) & (disc >= 0.0)
        t_pos = np.where(fast, r3 + s + np.sqrt(np.where(fast, disc, 0.0)), 1.0)
        cb = np.cbrt(t_pos)
        u = r + cb + (r * r) / np.where(fast, cb, 1.0)
        v = np.sqrt(u * u + e4 * q)
        uv = u + v
        q_gt_u = (q > u) & (u > 0.0)
        u_safe = np.where(q_gt_u, u, 1.0)
        w_pole = e2 * (q * p * v / (u_safe * u_safe)) / (2.0 * (v + np.where(q_gt_u, q - u, 0.0)))
        w_gen = e2 * (uv - q) / (2.0 * np.where(fast, v, 1.0))
        w = np.where(q_gt_u, w_pole, w_gen)
        k = uv / (np.sqrt(np.maximum(0.0, uv + w * w)) + w)
        d = k * r_xy / (k + e2)
        lat = np.degrees(np.arctan2(zs, d)) + 0.0
        h = ((k - one_m_e2) / np.where(fast, k, 1.0)) * np.hypot(d, zs) + 0.0
        if not fast.all():
            bad_idx = np.flatnonzero(~fast)
            for idx in bad_idx:
                la_i, lo_i, h_i = _ecef_to_geodetic_core_scalar(
                    float(xf[idx]), float(yf[idx]), float(zf[idx]), a, f, e2, one_m_e2
                )
                lat[idx] = la_i
                lon[idx] = lo_i
                h[idx] = h_i
        return lat.reshape(shape), lon.reshape(shape), h.reshape(shape)

    # Prolate (f < 0): delegate per element cleanly to exact swapped-axis Vermeille.
    out_la = np.empty(n, dtype=np.float64)
    out_lo = np.empty(n, dtype=np.float64)
    out_h = np.empty(n, dtype=np.float64)
    for i in range(n):
        out_la[i], out_lo[i], out_h[i] = _ecef_to_geodetic_core_scalar(
            float(xf[i]), float(yf[i]), float(zf[i]), a, f, e2, one_m_e2
        )
    return out_la.reshape(shape), out_lo.reshape(shape), out_h.reshape(shape)


def _ecef_to_enu_np(
    x: FloatArray,
    y: FloatArray,
    z: FloatArray,
    lat0: FloatArray,
    lon0: FloatArray,
    h0: FloatArray,
    a: float,
    e2: float,
    one_m_e2: float,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    xb, yb, zb, la0, lo0, hv0 = np.broadcast_arrays(x, y, z, lat0, lon0, h0)
    valid = (
        np.isfinite(xb)
        & np.isfinite(yb)
        & np.isfinite(zb)
        & (np.abs(la0) <= 90.0)
        & np.isfinite(lo0)
        & np.isfinite(hv0)
    )
    la0s = np.where(valid, la0, 0.0)
    lo0s = np.where(valid, lo0, 0.0)
    hv0s = np.where(valid, hv0, 0.0)
    sp, cp = _sincosd_lat_np(la0s)
    sl, cl = _sincosd_np(lo0s)
    n0 = a / np.sqrt(1.0 - e2 * sp * sp)
    dx = np.where(valid, xb, 0.0) - (n0 + hv0s) * cp * cl
    dy = np.where(valid, yb, 0.0) - (n0 + hv0s) * cp * sl
    dz = np.where(valid, zb, 0.0) - (n0 * one_m_e2 + hv0s) * sp
    e = np.where(valid, -sl * dx + cl * dy + 0.0, np.nan)
    t = cl * dx + sl * dy
    n = np.where(valid, -sp * t + cp * dz + 0.0, np.nan)
    u = np.where(valid, cp * t + sp * dz + 0.0, np.nan)
    return e, n, u


def _enu_to_ecef_np(
    e: FloatArray,
    n: FloatArray,
    u: FloatArray,
    lat0: FloatArray,
    lon0: FloatArray,
    h0: FloatArray,
    a: float,
    e2: float,
    one_m_e2: float,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    eb, nb, ub, la0, lo0, hv0 = np.broadcast_arrays(e, n, u, lat0, lon0, h0)
    valid = (
        np.isfinite(eb)
        & np.isfinite(nb)
        & np.isfinite(ub)
        & (np.abs(la0) <= 90.0)
        & np.isfinite(lo0)
        & np.isfinite(hv0)
    )
    es = np.where(valid, eb, 0.0)
    ns = np.where(valid, nb, 0.0)
    us = np.where(valid, ub, 0.0)
    la0s = np.where(valid, la0, 0.0)
    lo0s = np.where(valid, lo0, 0.0)
    hv0s = np.where(valid, hv0, 0.0)
    sp, cp = _sincosd_lat_np(la0s)
    sl, cl = _sincosd_np(lo0s)
    n0 = a / np.sqrt(1.0 - e2 * sp * sp)
    x0 = (n0 + hv0s) * cp * cl
    y0 = (n0 + hv0s) * cp * sl
    z0 = (n0 * one_m_e2 + hv0s) * sp
    t = -sp * ns + cp * us
    x = np.where(valid, x0 - sl * es + cl * t + 0.0, np.nan)
    y = np.where(valid, y0 + cl * es + sl * t + 0.0, np.nan)
    z = np.where(valid, z0 + cp * ns + sp * us + 0.0, np.nan)
    return x, y, z


# ---------------------------------------------------------------------------
# Differentiable Python Array API Kernels (PyTorch CPU/GPU + JAX jit/grad/vmap)
# ---------------------------------------------------------------------------


def _geodetic_to_ecef_xp(
    xp: Any, lat: Any, lon: Any, h: Any, a: float, e2: float, one_m_e2: float
) -> tuple[Any, Any, Any]:
    lat_b, lon_b, h_b = xp.broadcast_arrays(lat, lon, h)
    zero = xp.zeros_like(lat_b)
    one = xp.ones_like(lat_b)
    nan = xp.full_like(lat_b, xp.nan)
    valid = (xp.abs(lat_b) <= 90.0) & xp.isfinite(lon_b) & xp.isfinite(h_b)
    la = xp.where(valid, lat_b, zero)
    lo = xp.where(valid, lon_b, zero)
    hv = xp.where(valid, h_b, zero)
    sp, cp = latitude_sine_cosine(xp, la)
    sl, cl = sine_cosine(xp, lo, zero)
    n = a / xp.sqrt(one - e2 * sp * sp)
    nh_cp = (n + hv) * cp
    return (
        xp.where(valid, nh_cp * cl, nan),
        xp.where(valid, nh_cp * sl, nan),
        xp.where(valid, (n * one_m_e2 + hv) * sp, nan),
    )


def _ecef_to_geodetic_xp(
    xp: Any, x: Any, y: Any, z: Any, a: float, f: float, e2: float, one_m_e2: float
) -> tuple[Any, Any, Any]:
    xb, yb, zb = xp.broadcast_arrays(x, y, z)
    zero = xp.zeros_like(xb)
    one = xp.ones_like(xb)
    nan = xp.full_like(xb, xp.nan)
    finite = xp.isfinite(xb) & xp.isfinite(yb) & xp.isfinite(zb)
    xs = xp.where(finite, xb, xp.full_like(xb, a))
    ys = xp.where(finite, yb, zero)
    zs = xp.where(finite, zb, zero)
    r2 = xs * xs + ys * ys
    at_axis = r2 == 0.0
    r_xy = xp.where(at_axis, zero, xp.sqrt(xp.where(at_axis, one, r2)))
    lon_raw = xp.atan2(xp.where(at_axis, zero, ys), xp.where(at_axis, one, xs)) * _RAD2DEG
    lon = xp.where(at_axis, zero, xp.where(lon_raw == 180.0, lon_raw - 360.0, lon_raw))

    if f == 0.0:
        r3_2 = r2 + zs * zs
        at_orig = r3_2 == 0.0
        r3 = xp.where(at_orig, zero, xp.sqrt(xp.where(at_orig, one, r3_2)))
        lat = xp.where(at_orig, zero, xp.atan2(zs, xp.where(at_orig, one, r_xy)) * _RAD2DEG)
        h = r3 - a
        return xp.where(finite, lat, nan), xp.where(finite, lon, nan), xp.where(finite, h, nan)

    if f > 0.0:
        # Smooth Vermeille (2011) using signed sigma = (e^2/2)*(r_xy/a)*(sqrt(1-e^2)*z/a):
        # A(sigma) = r^3 + sigma^2 + sigma * sqrt(sigma^2 + 2*r^3) is C^inf across the equator
        # (z = 0) and poles (r_xy = 0) whenever r > 0 — zero sqrt(0) NaN gradients!
        e4 = e2 * e2
        p = r2 / (a * a)
        q = one_m_e2 * (zs * zs) / (a * a)
        r = (p + q - e4) / 6.0
        sigma = (0.5 * e2 * math.sqrt(one_m_e2) / (a * a)) * r_xy * zs
        s = sigma * sigma
        r3 = r * r * r
        radicand = s + 2.0 * r3
        outer = (r > 0.0) & (radicand > 0.0)
        safe_rad = xp.where(outer, radicand, one)
        root_rad = xp.sqrt(safe_rad)
        a_pos = r3 + s + sigma * root_rad
        t_safe = xp.where(outer & (a_pos > 0.0), a_pos, one)
        cb = xp.pow(t_safe, 1.0 / 3.0)
        u_outer = r + cb + (r * r) / cb

        # Inside evolute (r <= 0): smooth fallback branch for completeness
        disc_neg = xp.where(outer, one, xp.maximum(-s * radicand, xp.full_like(xb, 1e-300)))
        ang = xp.atan2(xp.sqrt(disc_neg), xp.where(outer, one, -(r3 + s))) / 3.0
        s_half = xp.sin(0.5 * ang)
        u_inner = (-r) * (_SQRT3 * xp.sin(ang) - 2.0 * s_half * s_half)
        u = xp.where(outer, u_outer, u_inner)

        v2 = u * u + e4 * q
        v_safe = xp.sqrt(xp.where(v2 > 0.0, v2, one))
        v = xp.where(v2 > 0.0, v_safe, zero)
        uv = u + v
        w = e2 * (uv - q) / (2.0 * xp.where(v2 > 0.0, v_safe, one))
        denom_k = xp.sqrt(xp.where(uv + w * w > 0.0, uv + w * w, one)) + w
        k = uv / xp.where(denom_k > 0.0, denom_k, one)
        d = k * r_xy / (k + e2)
        dz2 = d * d + zs * zs
        dz_nz = dz2 > 0.0
        lat = xp.where(
            dz_nz, xp.atan2(zs, xp.where(dz_nz, d, one)) * _RAD2DEG, xp.full_like(xb, 90.0)
        )
        h = ((k - one_m_e2) / xp.where(k > 0.0, k, one)) * xp.where(
            dz_nz, xp.sqrt(xp.where(dz_nz, dz2, one)), zero
        )
        # Handle origin (0, 0, 0) cleanly
        at_orig = (r2 == 0.0) & (zs == 0.0)
        b_val = a * (1.0 - f)
        lat = xp.where(at_orig, xp.full_like(xb, 90.0), lat)
        h = xp.where(at_orig, xp.full_like(xb, -b_val), h)
        return xp.where(finite, lat, nan), xp.where(finite, lon, nan), xp.where(finite, h, nan)

    # Prolate (f < 0): recursive swap to equivalent oblate
    b = a * (1.0 - f)
    f_eff = -f / (1.0 - f)
    e2_eff = f_eff * (2.0 - f_eff)
    one_m_e2_eff = (1.0 - f_eff) ** 2
    lat_eff, _, h = _ecef_to_geodetic_xp(xp, xp.abs(zs), zero, r_xy, b, f_eff, e2_eff, one_m_e2_eff)
    lat_abs = xp.maximum(zero, 90.0 - lat_eff)
    lat = xp.where(zs < 0.0, -lat_abs, lat_abs)
    return xp.where(finite, lat, nan), xp.where(finite, lon, nan), xp.where(finite, h, nan)


def _ecef_to_enu_xp(
    xp: Any,
    x: Any,
    y: Any,
    z: Any,
    lat0: Any,
    lon0: Any,
    h0: Any,
    a: float,
    e2: float,
    one_m_e2: float,
) -> tuple[Any, Any, Any]:
    xb, yb, zb, la0, lo0, hv0 = xp.broadcast_arrays(x, y, z, lat0, lon0, h0)
    zero = xp.zeros_like(xb)
    one = xp.ones_like(xb)
    nan = xp.full_like(xb, xp.nan)
    valid = (
        xp.isfinite(xb)
        & xp.isfinite(yb)
        & xp.isfinite(zb)
        & (xp.abs(la0) <= 90.0)
        & xp.isfinite(lo0)
        & xp.isfinite(hv0)
    )
    la0s = xp.where(valid, la0, zero)
    lo0s = xp.where(valid, lo0, zero)
    hv0s = xp.where(valid, hv0, zero)
    sp, cp = latitude_sine_cosine(xp, la0s)
    sl, cl = sine_cosine(xp, lo0s, zero)
    n0 = a / xp.sqrt(one - e2 * sp * sp)
    dx = xp.where(valid, xb, zero) - (n0 + hv0s) * cp * cl
    dy = xp.where(valid, yb, zero) - (n0 + hv0s) * cp * sl
    dz = xp.where(valid, zb, zero) - (n0 * one_m_e2 + hv0s) * sp
    e = -sl * dx + cl * dy
    t = cl * dx + sl * dy
    n = -sp * t + cp * dz
    u = cp * t + sp * dz
    return xp.where(valid, e, nan), xp.where(valid, n, nan), xp.where(valid, u, nan)


def _enu_to_ecef_xp(
    xp: Any,
    e: Any,
    n: Any,
    u: Any,
    lat0: Any,
    lon0: Any,
    h0: Any,
    a: float,
    e2: float,
    one_m_e2: float,
) -> tuple[Any, Any, Any]:
    eb, nb, ub, la0, lo0, hv0 = xp.broadcast_arrays(e, n, u, lat0, lon0, h0)
    zero = xp.zeros_like(eb)
    one = xp.ones_like(eb)
    nan = xp.full_like(eb, xp.nan)
    valid = (
        xp.isfinite(eb)
        & xp.isfinite(nb)
        & xp.isfinite(ub)
        & (xp.abs(la0) <= 90.0)
        & xp.isfinite(lo0)
        & xp.isfinite(hv0)
    )
    es = xp.where(valid, eb, zero)
    ns = xp.where(valid, nb, zero)
    us = xp.where(valid, ub, zero)
    la0s = xp.where(valid, la0, zero)
    lo0s = xp.where(valid, lo0, zero)
    hv0s = xp.where(valid, hv0, zero)
    sp, cp = latitude_sine_cosine(xp, la0s)
    sl, cl = sine_cosine(xp, lo0s, zero)
    n0 = a / xp.sqrt(one - e2 * sp * sp)
    x0 = (n0 + hv0s) * cp * cl
    y0 = (n0 + hv0s) * cp * sl
    z0 = (n0 * one_m_e2 + hv0s) * sp
    t = -sp * ns + cp * us
    return (
        xp.where(valid, x0 - sl * es + cl * t, nan),
        xp.where(valid, y0 + cl * es + sl * t, nan),
        xp.where(valid, z0 + cp * ns + sp * us, nan),
    )


def _enu_to_aer_xp(xp: Any, e: Any, n: Any, u: Any) -> tuple[Any, Any, Any]:
    zero = xp.zeros_like(e)
    one = xp.ones_like(e)
    nan = xp.full_like(e, xp.nan)
    valid = xp.isfinite(e) & xp.isfinite(n) & xp.isfinite(u)
    es = xp.where(valid, e, zero)
    ns = xp.where(valid, n, zero)
    us = xp.where(valid, u, zero)
    rh2 = es * es + ns * ns
    rh_nz = rh2 > 0.0
    rh = xp.where(rh_nz, xp.sqrt(xp.where(rh_nz, rh2, one)), zero)
    sl2 = rh2 + us * us
    sl_nz = sl2 > 0.0
    slant = xp.where(sl_nz, xp.sqrt(xp.where(sl_nz, sl2, one)), zero)
    azi_raw = xp.atan2(xp.where(rh_nz, es, zero), xp.where(rh_nz, ns, one)) * _RAD2DEG
    azi = xp.where(rh_nz, xp.where(azi_raw < 0.0, azi_raw + 360.0, azi_raw), zero)
    elev = xp.where(sl_nz, xp.atan2(us, xp.where(sl_nz, rh, one)) * _RAD2DEG, zero)
    return xp.where(valid, azi, nan), xp.where(valid, elev, nan), xp.where(valid, slant, nan)


def _ray_ellipsoid_xp(
    xp: Any,
    lat0: Any,
    lon0: Any,
    h0: Any,
    azi: Any,
    elev: Any,
    a: float,
    f: float,
    e2: float,
    one_m_e2: float,
) -> tuple[Any, Any, Any]:
    la0, lo0, hv0, az, el = xp.broadcast_arrays(lat0, lon0, h0, azi, elev)
    zero = xp.zeros_like(la0)
    one = xp.ones_like(la0)
    nan = xp.full_like(la0, xp.nan)
    valid = (
        (xp.abs(la0) <= 90.0)
        & xp.isfinite(lo0)
        & xp.isfinite(hv0)
        & xp.isfinite(az)
        & (xp.abs(el) <= 90.0)
    )
    la0s = xp.where(valid, la0, zero)
    lo0s = xp.where(valid, lo0, zero)
    hv0s = xp.where(valid, hv0, zero)
    azs = xp.where(valid, az, zero)
    els = xp.where(valid, el, zero)
    sp, cp = latitude_sine_cosine(xp, la0s)
    sl, cl = sine_cosine(xp, lo0s, zero)
    sa, ca = sine_cosine(xp, azs, zero)
    se, ce = latitude_sine_cosine(xp, els)
    e_d, n_d, u_d = ce * sa, ce * ca, se
    t_dir = -sp * n_d + cp * u_d
    dx = -sl * e_d + cl * t_dir
    dy = cl * e_d + sl * t_dir
    dz = cp * n_d + sp * u_d
    ep2 = e2 / one_m_e2
    n0 = a / xp.sqrt(one - e2 * sp * sp)
    a_hat = one + ep2 * dz * dz
    b_hat = n0 * u_d + hv0s * (u_d + ep2 * sp * dz)
    c_hat = hv0s * (2.0 * n0 + hv0s * (one + ep2 * sp * sp))
    disc = b_hat * b_hat - a_hat * c_hat

    above = hv0s > 0.0
    on_surf = hv0s == 0.0
    below = hv0s < 0.0
    hit_above = above & (b_hat < 0.0) & (disc >= 0.0)
    hit_below = below & (disc >= 0.0)
    hit = valid & (on_surf | hit_above | hit_below)
    root = xp.sqrt(xp.where(disc > 0.0, disc, one))
    root = xp.where(disc > 0.0, root, zero)
    t_above = c_hat / xp.where(hit_above, -b_hat + root, one)
    t_below = xp.where(
        b_hat <= 0.0,
        (-b_hat + root) / a_hat,
        (-c_hat) / xp.where(hit_below & (b_hat > 0.0), b_hat + root, one),
    )
    t = xp.where(on_surf, zero, xp.where(hit_above, t_above, t_below))
    x0 = (n0 + hv0s) * cp * cl
    y0 = (n0 + hv0s) * cp * sl
    z0 = (n0 * one_m_e2 + hv0s) * sp
    px = xp.where(hit, x0 + t * dx, xp.full_like(la0, a))
    py = xp.where(hit, y0 + t * dy, zero)
    pz = xp.where(hit, z0 + t * dz, zero)
    lat, lon, _ = _ecef_to_geodetic_xp(xp, px, py, pz, a, f, e2, one_m_e2)
    return xp.where(hit, lat, nan), xp.where(hit, lon, nan), xp.where(hit, t, nan)


def _line_of_sight_xp(
    xp: Any,
    lat1: Any,
    lon1: Any,
    h1: Any,
    lat2: Any,
    lon2: Any,
    h2: Any,
    a: float,
    f: float,
    e2: float,
    one_m_e2: float,
) -> tuple[Any, Any, Any]:
    la1, lo1, hv1, la2, lo2, hv2 = xp.broadcast_arrays(lat1, lon1, h1, lat2, lon2, h2)
    zero = xp.zeros_like(la1)
    one = xp.ones_like(la1)
    nan = xp.full_like(la1, xp.nan)
    valid = (
        (xp.abs(la1) <= 90.0)
        & xp.isfinite(lo1)
        & xp.isfinite(hv1)
        & (xp.abs(la2) <= 90.0)
        & xp.isfinite(lo2)
        & xp.isfinite(hv2)
    )
    la1s, lo1s, hv1s = (
        xp.where(valid, la1, zero),
        xp.where(valid, lo1, zero),
        xp.where(valid, hv1, zero),
    )
    la2s, lo2s, hv2s = (
        xp.where(valid, la2, zero),
        xp.where(valid, lo2, zero),
        xp.where(valid, hv2, zero),
    )
    sp1, cp1 = latitude_sine_cosine(xp, la1s)
    sl1, cl1 = sine_cosine(xp, lo1s, zero)
    sp2, cp2 = latitude_sine_cosine(xp, la2s)
    sl2, cl2 = sine_cosine(xp, lo2s, zero)
    n1 = a / xp.sqrt(one - e2 * sp1 * sp1)
    n2 = a / xp.sqrt(one - e2 * sp2 * sp2)
    x1, y1, z1 = (n1 + hv1s) * cp1 * cl1, (n1 + hv1s) * cp1 * sl1, (n1 * one_m_e2 + hv1s) * sp1
    x2, y2, z2 = (n2 + hv2s) * cp2 * cl2, (n2 + hv2s) * cp2 * sl2, (n2 * one_m_e2 + hv2s) * sp2
    dx, dy, dz = x2 - x1, y2 - y1, z2 - z1
    sl2_sq = dx * dx + dy * dy + dz * dz
    coinc = sl2_sq == 0.0
    slant = xp.where(coinc, zero, xp.sqrt(xp.where(coinc, one, sl2_sq)))

    ep2 = e2 / one_m_e2
    a_hat = dx * dx + dy * dy + dz * dz / one_m_e2
    c1_hat = hv1s * (2.0 * n1 + hv1s * (one + ep2 * sp1 * sp1))
    c2_hat = hv2s * (2.0 * n2 + hv2s * (one + ep2 * sp2 * sp2))
    two_b_hat = c2_hat - c1_hat - a_hat
    u0 = xp.minimum(one, xp.maximum(zero, -0.5 * two_b_hat / xp.where(a_hat > 0.0, a_hat, one)))
    g_min = c1_hat + u0 * (two_b_hat + a_hat * u0)
    visible = valid & xp.where(coinc, xp.minimum(hv1s, hv2s) >= 0.0, g_min >= 0.0)

    d0 = cp1 * (cl1 * dx + sl1 * dy) + sp1 * dz
    d1 = cp2 * (cl2 * dx + sl2 * dy) + sp2 * dz
    interior = (~coinc) & (d0 < 0.0) & (d1 > 0.0)
    lo = zero
    hi = one
    u = xp.where(interior & (u0 > 0.0) & (u0 < 1.0), u0, xp.full_like(la1, 0.5))
    h_int = zero
    for _ in range(4):
        lat_u, lon_u, h_u = _ecef_to_geodetic_xp(
            xp, x1 + u * dx, y1 + u * dy, z1 + u * dz, a, f, e2, one_m_e2
        )
        h_int = h_u
        spu, cpu = latitude_sine_cosine(xp, lat_u)
        slu, clu = sine_cosine(xp, lon_u, zero)
        fu = cpu * (clu * dx + slu * dy) + spu * dz
        neg = fu < 0.0
        lo = xp.where(neg, u, lo)
        hi = xp.where(neg, hi, u)
        # Exact Riemannian curvature Newton step: d/du (u_hat . dP) = (||dP||^2 - fu^2) / (R_c + h)
        r_eff = xp.maximum(xp.full_like(la1, a * 0.1), a + h_u)
        dfu = xp.maximum(one, sl2_sq - fu * fu) / r_eff
        u_new = u - fu / dfu
        mid = 0.5 * (lo + hi)
        u = xp.where((u_new > lo) & (u_new < hi), u_new, mid)
    # Final evaluation at converged u* satisfies the Envelope Theorem to ~1e-14!
    _, _, h_int = _ecef_to_geodetic_xp(
        xp, x1 + u * dx, y1 + u * dy, z1 + u * dz, a, f, e2, one_m_e2
    )

    clearance = xp.where(
        coinc,
        xp.minimum(hv1s, hv2s),
        xp.where(d0 >= 0.0, hv1s, xp.where(d1 <= 0.0, hv2s, h_int)),
    )
    return visible, xp.where(valid, clearance, nan), xp.where(valid, slant, nan)


def _horizon_xp(
    xp: Any,
    lat: Any,
    lon: Any,
    h: Any,
    azi: Any,
    a: float,
    f: float,
    e2: float,
    one_m_e2: float,
    ellipsoid: Any = None,
) -> tuple[Any, Any, Any]:
    la, lo, hv, az = xp.broadcast_arrays(lat, lon, h, azi)
    zero = xp.zeros_like(la)
    one = xp.ones_like(la)
    nan = xp.full_like(la, xp.nan)
    valid = (xp.abs(la) <= 90.0) & xp.isfinite(lo) & xp.isfinite(hv) & (hv >= 0.0) & xp.isfinite(az)
    pos = valid & (hv > 0.0)
    las = xp.where(pos, la, zero)
    los = xp.where(pos, lo, zero)
    hvs = xp.where(pos, hv, one)
    azs = xp.where(pos, az, zero)
    sp, cp = latitude_sine_cosine(xp, las)
    sl, cl = sine_cosine(xp, los, zero)
    sa, ca = sine_cosine(xp, azs, zero)
    ep2 = e2 / one_m_e2
    n0 = a / xp.sqrt(one - e2 * sp * sp)
    g = one + ep2 * sp * sp
    ahh = one + ep2 * ca * ca * cp * cp
    ahu = ep2 * ca * cp * sp
    c_hat = hvs * (2.0 * n0 + hvs * g)
    root_c = xp.sqrt(c_hat)
    root_ahh = xp.sqrt(ahh)
    tau = (hvs * ahu - root_c * root_ahh) / n0
    dip = xp.atan2(tau, one) * _RAD2DEG
    sec_e = xp.sqrt(one + tau * tau)
    ce = one / sec_e
    se = tau * ce
    slant = (n0 * root_c * sec_e) / ((n0 + hvs * g) * root_ahh - ahu * root_c)

    e_d, n_d, u_d = ce * sa, ce * ca, se
    t_dir = -sp * n_d + cp * u_d
    dx = -sl * e_d + cl * t_dir
    dy = cl * e_d + sl * t_dir
    dz = cp * n_d + sp * u_d
    x0 = (n0 + hvs) * cp * cl
    y0 = (n0 + hvs) * cp * sl
    z0 = (n0 * one_m_e2 + hvs) * sp
    lat_h, lon_h, _ = _ecef_to_geodetic_xp(
        xp, x0 + slant * dx, y0 + slant * dy, z0 + slant * dz, a, f, e2, one_m_e2
    )
    from dromic._geodesic_array_api import geodesic_distance_array_api

    if ellipsoid is None:
        ground = geodesic_distance_array_api(las, los, lat_h, lon_h)
    else:
        ground = geodesic_distance_array_api(las, los, lat_h, lon_h, a=a, f=f)

    at_zero = valid & (hv == 0.0)
    return (
        xp.where(at_zero, zero, xp.where(pos, slant, nan)),
        xp.where(at_zero, zero, xp.where(pos, ground, nan)),
        xp.where(at_zero, zero, xp.where(pos, dip, nan)),
    )


# ---------------------------------------------------------------------------
# Public WGS84 & Ellipsoid Entrypoints
# ---------------------------------------------------------------------------


def _as_f(x: Any) -> float:
    return float(x)


def geodetic_to_ecef_scalar(
    lat: ScalarInput, lon: ScalarInput, h: ScalarInput = 0.0
) -> tuple[float, float, float]:
    """Convert scalar WGS84 geodetic `(lat_deg, lon_deg, h_m)` to ECEF `(x, y, z)` meters."""
    mod, _, _ = _active_rust()
    if mod is not None:
        return cast(
            tuple[float, float, float],
            mod.geodetic_to_ecef_scalar(float(lat), float(lon), float(h)),
        )
    return _geodetic_to_ecef_core_scalar(
        float(lat), float(lon), float(h), WGS84_A, WGS84_E2, _WGS84_ONE_M_E2
    )


def geodetic_to_ecef(
    lat: ArrayLike,
    lon: ArrayLike,
    h: ArrayLike = 0.0,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[Any, Any, Any]:
    """Convert WGS84 geodetic `(lat_deg, lon_deg, h_m)` to Cartesian ECEF `(x, y, z)` in meters."""
    if is_foreign(lat) or is_foreign(lon) or is_foreign(h):
        if out is not None:
            raise ValueError("out= is not supported for foreign Array API / PyTorch inputs.")
        if threads is not None:
            raise ValueError("threads= is not supported for foreign Array API / PyTorch inputs.")
        xp, _, _, vals = resolve(lat, lon, h)
        return _geodetic_to_ecef_xp(
            xp, vals[0], vals[1], vals[2], WGS84_A, WGS84_E2, _WGS84_ONE_M_E2
        )
    if _is_scalar(lat) and _is_scalar(lon) and _is_scalar(h):
        if out is not None:
            raise ValueError("out= requires array inputs, not scalars.")
        return geodetic_to_ecef_scalar(_as_f(lat), _as_f(lon), _as_f(h))
    mod, par, thresh = _active_rust()
    if mod is not None:
        return cast(
            tuple[Any, Any, Any],
            mod.geodetic_to_ecef_batch(
                _promote(lat), _promote(lon), _promote(h), out, threads, par, thresh
            ),
        )
    x, y, z = _geodetic_to_ecef_np(
        _promote(lat), _promote(lon), _promote(h), WGS84_A, WGS84_E2, _WGS84_ONE_M_E2
    )
    return _write_out3(out, x, y, z)


def ecef_to_geodetic_scalar(
    x: ScalarInput, y: ScalarInput, z: ScalarInput
) -> tuple[float, float, float]:
    """Convert scalar ECEF `(x, y, z)` meters to WGS84 `(lat_deg, lon_deg, h_m)`."""
    mod, _, _ = _active_rust()
    if mod is not None:
        return cast(
            tuple[float, float, float],
            mod.ecef_to_geodetic_scalar(float(x), float(y), float(z)),
        )
    return _ecef_to_geodetic_core_scalar(
        float(x), float(y), float(z), WGS84_A, WGS84_F, WGS84_E2, _WGS84_ONE_M_E2
    )


def ecef_to_geodetic(
    x: ArrayLike,
    y: ArrayLike,
    z: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[Any, Any, Any]:
    """Convert Cartesian ECEF `(x, y, z)` meters to WGS84 `(lat_deg, lon_deg, h_m)`."""
    if is_foreign(x) or is_foreign(y) or is_foreign(z):
        if out is not None:
            raise ValueError("out= is not supported for foreign Array API / PyTorch inputs.")
        if threads is not None:
            raise ValueError("threads= is not supported for foreign Array API / PyTorch inputs.")
        xp, _, _, vals = resolve(x, y, z)
        return _ecef_to_geodetic_xp(
            xp, vals[0], vals[1], vals[2], WGS84_A, WGS84_F, WGS84_E2, _WGS84_ONE_M_E2
        )
    if _is_scalar(x) and _is_scalar(y) and _is_scalar(z):
        if out is not None:
            raise ValueError("out= requires array inputs, not scalars.")
        return ecef_to_geodetic_scalar(_as_f(x), _as_f(y), _as_f(z))
    mod, par, thresh = _active_rust()
    if mod is not None:
        return cast(
            tuple[Any, Any, Any],
            mod.ecef_to_geodetic_batch(
                _promote(x), _promote(y), _promote(z), out, threads, par, thresh
            ),
        )
    la, lo, h = _ecef_to_geodetic_np(
        _promote(x), _promote(y), _promote(z), WGS84_A, WGS84_F, WGS84_E2, _WGS84_ONE_M_E2
    )
    return _write_out3(out, la, lo, h)


def ecef_to_enu_scalar(
    x: ScalarInput,
    y: ScalarInput,
    z: ScalarInput,
    lat0: ScalarInput,
    lon0: ScalarInput,
    h0: ScalarInput = 0.0,
) -> tuple[float, float, float]:
    """Convert scalar WGS84 ECEF `(x, y, z)` to local `(East, North, Up)` meters."""
    mod, _, _ = _active_rust()
    if mod is not None:
        return cast(
            tuple[float, float, float],
            mod.ecef_to_enu_scalar(
                float(x), float(y), float(z), float(lat0), float(lon0), float(h0)
            ),
        )
    return _ecef_to_enu_core_scalar(
        float(x),
        float(y),
        float(z),
        float(lat0),
        float(lon0),
        float(h0),
        WGS84_A,
        WGS84_E2,
        _WGS84_ONE_M_E2,
    )


def ecef_to_enu(
    x: ArrayLike,
    y: ArrayLike,
    z: ArrayLike,
    lat0: ArrayLike,
    lon0: ArrayLike,
    h0: ArrayLike = 0.0,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[Any, Any, Any]:
    """Convert WGS84 ECEF `(x, y, z)` to local `(East, North, Up)` meters at `(lat0, lon0, h0)`."""
    args = (x, y, z, lat0, lon0, h0)
    if any(is_foreign(v) for v in args):
        if out is not None or threads is not None:
            raise ValueError(
                "out= and threads= are not supported for foreign Array API / PyTorch inputs."
            )
        xp, _, _, vals = resolve(*args)
        return _ecef_to_enu_xp(
            xp,
            vals[0],
            vals[1],
            vals[2],
            vals[3],
            vals[4],
            vals[5],
            WGS84_A,
            WGS84_E2,
            _WGS84_ONE_M_E2,
        )
    if all(_is_scalar(v) for v in args):
        if out is not None:
            raise ValueError("out= requires array inputs, not scalars.")
        return ecef_to_enu_scalar(_as_f(x), _as_f(y), _as_f(z), _as_f(lat0), _as_f(lon0), _as_f(h0))
    mod, par, thresh = _active_rust()
    p = [_promote(v) for v in args]
    if mod is not None:
        return cast(
            tuple[Any, Any, Any],
            mod.ecef_to_enu_batch(p[0], p[1], p[2], p[3], p[4], p[5], out, threads, par, thresh),
        )
    e, n, u = _ecef_to_enu_np(
        p[0], p[1], p[2], p[3], p[4], p[5], WGS84_A, WGS84_E2, _WGS84_ONE_M_E2
    )
    return _write_out3(out, e, n, u)


def enu_to_ecef_scalar(
    e: ScalarInput,
    n: ScalarInput,
    u: ScalarInput,
    lat0: ScalarInput,
    lon0: ScalarInput,
    h0: ScalarInput = 0.0,
) -> tuple[float, float, float]:
    """Convert scalar local `(East, North, Up)` meters to WGS84 ECEF `(x, y, z)`."""
    mod, _, _ = _active_rust()
    if mod is not None:
        return cast(
            tuple[float, float, float],
            mod.enu_to_ecef_scalar(
                float(e), float(n), float(u), float(lat0), float(lon0), float(h0)
            ),
        )
    return _enu_to_ecef_core_scalar(
        float(e),
        float(n),
        float(u),
        float(lat0),
        float(lon0),
        float(h0),
        WGS84_A,
        WGS84_E2,
        _WGS84_ONE_M_E2,
    )


def enu_to_ecef(
    e: ArrayLike,
    n: ArrayLike,
    u: ArrayLike,
    lat0: ArrayLike,
    lon0: ArrayLike,
    h0: ArrayLike = 0.0,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[Any, Any, Any]:
    """Convert local `(East, North, Up)` meters at `(lat0, lon0, h0)` to WGS84 ECEF `(x, y, z)`."""
    args = (e, n, u, lat0, lon0, h0)
    if any(is_foreign(v) for v in args):
        if out is not None or threads is not None:
            raise ValueError(
                "out= and threads= are not supported for foreign Array API / PyTorch inputs."
            )
        xp, _, _, vals = resolve(*args)
        return _enu_to_ecef_xp(
            xp,
            vals[0],
            vals[1],
            vals[2],
            vals[3],
            vals[4],
            vals[5],
            WGS84_A,
            WGS84_E2,
            _WGS84_ONE_M_E2,
        )
    if all(_is_scalar(v) for v in args):
        if out is not None:
            raise ValueError("out= requires array inputs, not scalars.")
        return enu_to_ecef_scalar(_as_f(e), _as_f(n), _as_f(u), _as_f(lat0), _as_f(lon0), _as_f(h0))
    mod, par, thresh = _active_rust()
    p = [_promote(v) for v in args]
    if mod is not None:
        return cast(
            tuple[Any, Any, Any],
            mod.enu_to_ecef_batch(p[0], p[1], p[2], p[3], p[4], p[5], out, threads, par, thresh),
        )
    x, y, z = _enu_to_ecef_np(
        p[0], p[1], p[2], p[3], p[4], p[5], WGS84_A, WGS84_E2, _WGS84_ONE_M_E2
    )
    return _write_out3(out, x, y, z)


def geodetic_to_enu_scalar(
    lat: ScalarInput,
    lon: ScalarInput,
    h: ScalarInput,
    lat0: ScalarInput,
    lon0: ScalarInput,
    h0: ScalarInput = 0.0,
) -> tuple[float, float, float]:
    """Convert scalar WGS84 `(lat, lon, h)` to local `(East, North, Up)` meters."""
    mod, _, _ = _active_rust()
    if mod is not None:
        return cast(
            tuple[float, float, float],
            mod.geodetic_to_enu_scalar(
                float(lat), float(lon), float(h), float(lat0), float(lon0), float(h0)
            ),
        )
    x, y, z = _geodetic_to_ecef_core_scalar(
        float(lat), float(lon), float(h), WGS84_A, WGS84_E2, _WGS84_ONE_M_E2
    )
    return _ecef_to_enu_core_scalar(
        x, y, z, float(lat0), float(lon0), float(h0), WGS84_A, WGS84_E2, _WGS84_ONE_M_E2
    )


def geodetic_to_enu(
    lat: ArrayLike,
    lon: ArrayLike,
    h: ArrayLike,
    lat0: ArrayLike,
    lon0: ArrayLike,
    h0: ArrayLike = 0.0,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[Any, Any, Any]:
    """Convert WGS84 `(lat, lon, h)` to local `(East, North, Up)` meters at `(lat0, lon0, h0)`."""
    args = (lat, lon, h, lat0, lon0, h0)
    if any(is_foreign(v) for v in args):
        if out is not None or threads is not None:
            raise ValueError(
                "out= and threads= are not supported for foreign Array API / PyTorch inputs."
            )
        xp, _, _, vals = resolve(*args)
        x, y, z = _geodetic_to_ecef_xp(
            xp, vals[0], vals[1], vals[2], WGS84_A, WGS84_E2, _WGS84_ONE_M_E2
        )
        return _ecef_to_enu_xp(
            xp, x, y, z, vals[3], vals[4], vals[5], WGS84_A, WGS84_E2, _WGS84_ONE_M_E2
        )
    if all(_is_scalar(v) for v in args):
        if out is not None:
            raise ValueError("out= requires array inputs, not scalars.")
        return geodetic_to_enu_scalar(
            _as_f(lat), _as_f(lon), _as_f(h), _as_f(lat0), _as_f(lon0), _as_f(h0)
        )
    mod, par, thresh = _active_rust()
    p = [_promote(v) for v in args]
    if mod is not None:
        return cast(
            tuple[Any, Any, Any],
            mod.geodetic_to_enu_batch(
                p[0], p[1], p[2], p[3], p[4], p[5], out, threads, par, thresh
            ),
        )
    x, y, z = _geodetic_to_ecef_np(p[0], p[1], p[2], WGS84_A, WGS84_E2, _WGS84_ONE_M_E2)
    e, n, u = _ecef_to_enu_np(x, y, z, p[3], p[4], p[5], WGS84_A, WGS84_E2, _WGS84_ONE_M_E2)
    return _write_out3(out, e, n, u)


def enu_to_geodetic_scalar(
    e: ScalarInput,
    n: ScalarInput,
    u: ScalarInput,
    lat0: ScalarInput,
    lon0: ScalarInput,
    h0: ScalarInput = 0.0,
) -> tuple[float, float, float]:
    """Convert scalar local `(East, North, Up)` meters to WGS84 `(lat, lon, h)`."""
    mod, _, _ = _active_rust()
    if mod is not None:
        return cast(
            tuple[float, float, float],
            mod.enu_to_geodetic_scalar(
                float(e), float(n), float(u), float(lat0), float(lon0), float(h0)
            ),
        )
    x, y, z = _enu_to_ecef_core_scalar(
        float(e),
        float(n),
        float(u),
        float(lat0),
        float(lon0),
        float(h0),
        WGS84_A,
        WGS84_E2,
        _WGS84_ONE_M_E2,
    )
    return _ecef_to_geodetic_core_scalar(x, y, z, WGS84_A, WGS84_F, WGS84_E2, _WGS84_ONE_M_E2)


def enu_to_geodetic(
    e: ArrayLike,
    n: ArrayLike,
    u: ArrayLike,
    lat0: ArrayLike,
    lon0: ArrayLike,
    h0: ArrayLike = 0.0,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[Any, Any, Any]:
    """Convert local `(East, North, Up)` meters at `(lat0, lon0, h0)` to WGS84 `(lat, lon, h)`."""
    args = (e, n, u, lat0, lon0, h0)
    if any(is_foreign(v) for v in args):
        if out is not None or threads is not None:
            raise ValueError(
                "out= and threads= are not supported for foreign Array API / PyTorch inputs."
            )
        xp, _, _, vals = resolve(*args)
        x, y, z = _enu_to_ecef_xp(
            xp,
            vals[0],
            vals[1],
            vals[2],
            vals[3],
            vals[4],
            vals[5],
            WGS84_A,
            WGS84_E2,
            _WGS84_ONE_M_E2,
        )
        return _ecef_to_geodetic_xp(xp, x, y, z, WGS84_A, WGS84_F, WGS84_E2, _WGS84_ONE_M_E2)
    if all(_is_scalar(v) for v in args):
        if out is not None:
            raise ValueError("out= requires array inputs, not scalars.")
        return enu_to_geodetic_scalar(
            _as_f(e), _as_f(n), _as_f(u), _as_f(lat0), _as_f(lon0), _as_f(h0)
        )
    mod, par, thresh = _active_rust()
    p = [_promote(v) for v in args]
    if mod is not None:
        return cast(
            tuple[Any, Any, Any],
            mod.enu_to_geodetic_batch(
                p[0], p[1], p[2], p[3], p[4], p[5], out, threads, par, thresh
            ),
        )
    x, y, z = _enu_to_ecef_np(
        p[0], p[1], p[2], p[3], p[4], p[5], WGS84_A, WGS84_E2, _WGS84_ONE_M_E2
    )
    la, lo, h = _ecef_to_geodetic_np(x, y, z, WGS84_A, WGS84_F, WGS84_E2, _WGS84_ONE_M_E2)
    return _write_out3(out, la, lo, h)


def geodetic_to_ned_scalar(
    lat: ScalarInput,
    lon: ScalarInput,
    h: ScalarInput,
    lat0: ScalarInput,
    lon0: ScalarInput,
    h0: ScalarInput = 0.0,
) -> tuple[float, float, float]:
    """Convert scalar WGS84 `(lat, lon, h)` to local `(North, East, Down)` meters."""
    e, n, u = geodetic_to_enu_scalar(lat, lon, h, lat0, lon0, h0)
    return n, e, _canon_zero_f(-u)


def geodetic_to_ned(
    lat: ArrayLike,
    lon: ArrayLike,
    h: ArrayLike,
    lat0: ArrayLike,
    lon0: ArrayLike,
    h0: ArrayLike = 0.0,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[Any, Any, Any]:
    """Convert WGS84 `(lat, lon, h)` to local `(North, East, Down)` meters at `(lat0, lon0, h0)`."""
    args = (lat, lon, h, lat0, lon0, h0)
    if any(is_foreign(v) for v in args):
        if out is not None or threads is not None:
            raise ValueError(
                "out= and threads= are not supported for foreign Array API / PyTorch inputs."
            )
        e, n, u = geodetic_to_enu(lat, lon, h, lat0, lon0, h0)
        return n, e, -u
    if all(_is_scalar(v) for v in args):
        if out is not None:
            raise ValueError("out= requires array inputs, not scalars.")
        return geodetic_to_ned_scalar(
            _as_f(lat), _as_f(lon), _as_f(h), _as_f(lat0), _as_f(lon0), _as_f(h0)
        )
    mod, par, thresh = _active_rust()
    if mod is not None:
        p = [_promote(v) for v in args]
        return cast(
            tuple[Any, Any, Any],
            mod.geodetic_to_ned_batch(
                p[0], p[1], p[2], p[3], p[4], p[5], out, threads, par, thresh
            ),
        )
    e, n, u = geodetic_to_enu(lat, lon, h, lat0, lon0, h0, threads=threads)
    return _write_out3(out, n, e, -u + 0.0)


def ned_to_geodetic_scalar(
    n: ScalarInput,
    e: ScalarInput,
    d: ScalarInput,
    lat0: ScalarInput,
    lon0: ScalarInput,
    h0: ScalarInput = 0.0,
) -> tuple[float, float, float]:
    """Convert scalar local `(North, East, Down)` meters to WGS84 `(lat, lon, h)`."""
    return enu_to_geodetic_scalar(e, n, -float(d), lat0, lon0, h0)


def ned_to_geodetic(
    n: ArrayLike,
    e: ArrayLike,
    d: ArrayLike,
    lat0: ArrayLike,
    lon0: ArrayLike,
    h0: ArrayLike = 0.0,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[Any, Any, Any]:
    """Convert local `(North, East, Down)` meters at `(lat0, lon0, h0)` to WGS84 `(lat, lon, h)`."""
    args = (n, e, d, lat0, lon0, h0)
    if any(is_foreign(v) for v in args):
        if out is not None or threads is not None:
            raise ValueError(
                "out= and threads= are not supported for foreign Array API / PyTorch inputs."
            )
        xp, _, _, vals = resolve(*args)
        x, y, z = _enu_to_ecef_xp(
            xp,
            vals[1],
            vals[0],
            -vals[2],
            vals[3],
            vals[4],
            vals[5],
            WGS84_A,
            WGS84_E2,
            _WGS84_ONE_M_E2,
        )
        return _ecef_to_geodetic_xp(xp, x, y, z, WGS84_A, WGS84_F, WGS84_E2, _WGS84_ONE_M_E2)
    if all(_is_scalar(v) for v in args):
        if out is not None:
            raise ValueError("out= requires array inputs, not scalars.")
        return ned_to_geodetic_scalar(
            _as_f(n), _as_f(e), _as_f(d), _as_f(lat0), _as_f(lon0), _as_f(h0)
        )
    mod, par, thresh = _active_rust()
    if mod is not None:
        p = [_promote(v) for v in args]
        return cast(
            tuple[Any, Any, Any],
            mod.ned_to_geodetic_batch(
                p[0], p[1], p[2], p[3], p[4], p[5], out, threads, par, thresh
            ),
        )
    return enu_to_geodetic(e, n, -_promote(d), lat0, lon0, h0, out=out, threads=threads)


def geodetic_to_aer_scalar(
    lat: ScalarInput,
    lon: ScalarInput,
    h: ScalarInput,
    lat0: ScalarInput,
    lon0: ScalarInput,
    h0: ScalarInput = 0.0,
) -> tuple[float, float, float]:
    """Convert scalar WGS84 target `(lat, lon, h)` to `(azi_deg, elev_deg, slant_range_m)`."""
    mod, _, _ = _active_rust()
    if mod is not None:
        return cast(
            tuple[float, float, float],
            mod.geodetic_to_aer_scalar(
                float(lat), float(lon), float(h), float(lat0), float(lon0), float(h0)
            ),
        )
    e, n, u = geodetic_to_enu_scalar(lat, lon, h, lat0, lon0, h0)
    return _enu_to_aer_scalar_vals(e, n, u)


def geodetic_to_aer(
    lat: ArrayLike,
    lon: ArrayLike,
    h: ArrayLike,
    lat0: ArrayLike,
    lon0: ArrayLike,
    h0: ArrayLike = 0.0,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[Any, Any, Any]:
    """Convert WGS84 target `(lat, lon, h)` to `(azimuth_deg, elevation_deg, slant_range_m)`."""
    args = (lat, lon, h, lat0, lon0, h0)
    if any(is_foreign(v) for v in args):
        if out is not None or threads is not None:
            raise ValueError(
                "out= and threads= are not supported for foreign Array API / PyTorch inputs."
            )
        xp, _, _, vals = resolve(*args)
        x, y, z = _geodetic_to_ecef_xp(
            xp, vals[0], vals[1], vals[2], WGS84_A, WGS84_E2, _WGS84_ONE_M_E2
        )
        e, n, u = _ecef_to_enu_xp(
            xp, x, y, z, vals[3], vals[4], vals[5], WGS84_A, WGS84_E2, _WGS84_ONE_M_E2
        )
        return _enu_to_aer_xp(xp, e, n, u)
    if all(_is_scalar(v) for v in args):
        if out is not None:
            raise ValueError("out= requires array inputs, not scalars.")
        return geodetic_to_aer_scalar(
            _as_f(lat), _as_f(lon), _as_f(h), _as_f(lat0), _as_f(lon0), _as_f(h0)
        )
    mod, par, thresh = _active_rust()
    p = [_promote(v) for v in args]
    if mod is not None:
        return cast(
            tuple[Any, Any, Any],
            mod.geodetic_to_aer_batch(
                p[0], p[1], p[2], p[3], p[4], p[5], out, threads, par, thresh
            ),
        )
    x, y, z = _geodetic_to_ecef_np(p[0], p[1], p[2], WGS84_A, WGS84_E2, _WGS84_ONE_M_E2)
    e, n, u = _ecef_to_enu_np(x, y, z, p[3], p[4], p[5], WGS84_A, WGS84_E2, _WGS84_ONE_M_E2)
    valid = np.isfinite(e) & np.isfinite(n) & np.isfinite(u)
    rh = np.hypot(np.where(valid, e, 0.0), np.where(valid, n, 0.0))
    slant = np.hypot(rh, np.where(valid, u, 0.0)) + 0.0
    azi = np.where(rh == 0.0, 0.0, np.mod(np.degrees(np.arctan2(e, n)), 360.0)) + 0.0
    azi = np.where(azi >= 360.0, 0.0, azi)
    elev = np.where(slant == 0.0, 0.0, np.degrees(np.arctan2(u, rh))) + 0.0
    return _write_out3(
        out,
        np.where(valid, azi, np.nan),
        np.where(valid, elev, np.nan),
        np.where(valid, slant, np.nan),
    )


def aer_to_geodetic_scalar(
    azi: ScalarInput,
    elev: ScalarInput,
    slant_range: ScalarInput,
    lat0: ScalarInput,
    lon0: ScalarInput,
    h0: ScalarInput = 0.0,
) -> tuple[float, float, float]:
    """Convert scalar `(azimuth_deg, elevation_deg, slant_range_m)` to WGS84 `(lat, lon, h)`."""
    mod, _, _ = _active_rust()
    if mod is not None:
        return cast(
            tuple[float, float, float],
            mod.aer_to_geodetic_scalar(
                float(azi), float(elev), float(slant_range), float(lat0), float(lon0), float(h0)
            ),
        )
    az_f, el_f, sr_f = float(azi), float(elev), float(slant_range)
    if not (math.isfinite(az_f) and abs(el_f) <= 90.0 and math.isfinite(sr_f) and sr_f >= 0.0):
        return math.nan, math.nan, math.nan
    se, ce = _sincosd_lat_scalar(el_f)
    sa, ca = _sincosd_scalar(az_f)
    rh = sr_f * ce
    return enu_to_geodetic_scalar(rh * sa, rh * ca, sr_f * se, lat0, lon0, h0)


def aer_to_geodetic(
    azi: ArrayLike,
    elev: ArrayLike,
    slant_range: ArrayLike,
    lat0: ArrayLike,
    lon0: ArrayLike,
    h0: ArrayLike = 0.0,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[Any, Any, Any]:
    """Convert `(azimuth_deg, elevation_deg, slant_range_m)` to WGS84 `(lat, lon, h)`."""
    args = (azi, elev, slant_range, lat0, lon0, h0)
    if any(is_foreign(v) for v in args):
        if out is not None or threads is not None:
            raise ValueError(
                "out= and threads= are not supported for foreign Array API / PyTorch inputs."
            )
        xp, _, _, vals = resolve(*args)
        az, el, sr, la0, lo0, hv0 = xp.broadcast_arrays(*vals)
        zero = xp.zeros_like(az)
        nan = xp.full_like(az, xp.nan)
        valid = xp.isfinite(az) & (xp.abs(el) <= 90.0) & xp.isfinite(sr) & (sr >= 0.0)
        se, ce = latitude_sine_cosine(xp, xp.where(valid, el, zero))
        sa, ca = sine_cosine(xp, xp.where(valid, az, zero), zero)
        srs = xp.where(valid, sr, zero)
        rh = srs * ce
        x, y, z = _enu_to_ecef_xp(
            xp, rh * sa, rh * ca, srs * se, la0, lo0, hv0, WGS84_A, WGS84_E2, _WGS84_ONE_M_E2
        )
        la, lo, h = _ecef_to_geodetic_xp(xp, x, y, z, WGS84_A, WGS84_F, WGS84_E2, _WGS84_ONE_M_E2)
        return xp.where(valid, la, nan), xp.where(valid, lo, nan), xp.where(valid, h, nan)
    if all(_is_scalar(v) for v in args):
        if out is not None:
            raise ValueError("out= requires array inputs, not scalars.")
        return aer_to_geodetic_scalar(
            _as_f(azi), _as_f(elev), _as_f(slant_range), _as_f(lat0), _as_f(lon0), _as_f(h0)
        )
    mod, par, thresh = _active_rust()
    p = [_promote(v) for v in args]
    if mod is not None:
        return cast(
            tuple[Any, Any, Any],
            mod.aer_to_geodetic_batch(
                p[0], p[1], p[2], p[3], p[4], p[5], out, threads, par, thresh
            ),
        )
    az_a, el_a, sr_a, la0_a, lo0_a, hv0_a = np.broadcast_arrays(*p)
    valid = np.isfinite(az_a) & (np.abs(el_a) <= 90.0) & np.isfinite(sr_a) & (sr_a >= 0.0)
    se, ce = _sincosd_lat_np(np.where(valid, el_a, 0.0))
    sa, ca = _sincosd_np(np.where(valid, az_a, 0.0))
    srs = np.where(valid, sr_a, 0.0)
    rh = srs * ce
    x, y, z = _enu_to_ecef_np(
        rh * sa, rh * ca, srs * se, la0_a, lo0_a, hv0_a, WGS84_A, WGS84_E2, _WGS84_ONE_M_E2
    )
    la, lo, h = _ecef_to_geodetic_np(x, y, z, WGS84_A, WGS84_F, WGS84_E2, _WGS84_ONE_M_E2)
    return _write_out3(
        out,
        np.where(valid, la, np.nan),
        np.where(valid, lo, np.nan),
        np.where(valid, h, np.nan),
    )


def geodetic_line_of_sight_scalar(
    lat1: ScalarInput,
    lon1: ScalarInput,
    h1: ScalarInput,
    lat2: ScalarInput,
    lon2: ScalarInput,
    h2: ScalarInput,
) -> tuple[bool, float, float]:
    """Test exact WGS84 line-of-sight returning `(visible, clearance_m, slant_range_m)`."""
    mod, _, _ = _active_rust()
    if mod is not None:
        vis, clr, sl = mod.geodetic_line_of_sight_scalar(
            float(lat1), float(lon1), float(h1), float(lat2), float(lon2), float(h2)
        )
        return bool(vis), float(clr), float(sl)
    return _line_of_sight_core_scalar(
        float(lat1),
        float(lon1),
        float(h1),
        float(lat2),
        float(lon2),
        float(h2),
        WGS84_A,
        WGS84_F,
        WGS84_E2,
        _WGS84_ONE_M_E2,
    )


def geodetic_line_of_sight(
    lat1: ArrayLike,
    lon1: ArrayLike,
    h1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    h2: ArrayLike,
    *,
    threads: int | None = None,
) -> tuple[Any, Any, Any]:
    """Test exact WGS84 line-of-sight returning `(visible, clearance_m, slant_range_m)`."""
    args = (lat1, lon1, h1, lat2, lon2, h2)
    if any(is_foreign(v) for v in args):
        if threads is not None:
            raise ValueError("threads= is not supported for foreign Array API / PyTorch inputs.")
        xp, _, _, vals = resolve(*args)
        return _line_of_sight_xp(
            xp,
            vals[0],
            vals[1],
            vals[2],
            vals[3],
            vals[4],
            vals[5],
            WGS84_A,
            WGS84_F,
            WGS84_E2,
            _WGS84_ONE_M_E2,
        )
    if all(_is_scalar(v) for v in args):
        return geodetic_line_of_sight_scalar(
            _as_f(lat1), _as_f(lon1), _as_f(h1), _as_f(lat2), _as_f(lon2), _as_f(h2)
        )
    mod, par, thresh = _active_rust()
    p = [_promote(v) for v in args]
    if mod is not None:
        return cast(
            tuple[Any, Any, Any],
            mod.geodetic_line_of_sight_batch(
                p[0], p[1], p[2], p[3], p[4], p[5], threads, par, thresh
            ),
        )
    b = np.broadcast_arrays(*p)
    shape = b[0].shape
    flat = [np.ascontiguousarray(a_i, dtype=np.float64).ravel() for a_i in b]
    n = flat[0].size
    vis = np.empty(n, dtype=np.bool_)
    clr = np.empty(n, dtype=np.float64)
    sl = np.empty(n, dtype=np.float64)
    for i in range(n):
        vis[i], clr[i], sl[i] = _line_of_sight_core_scalar(
            float(flat[0][i]),
            float(flat[1][i]),
            float(flat[2][i]),
            float(flat[3][i]),
            float(flat[4][i]),
            float(flat[5][i]),
            WGS84_A,
            WGS84_F,
            WGS84_E2,
            _WGS84_ONE_M_E2,
        )
    return vis.reshape(shape), clr.reshape(shape), sl.reshape(shape)


def ray_ellipsoid_intersect_scalar(
    lat0: ScalarInput,
    lon0: ScalarInput,
    h0: ScalarInput,
    azi: ScalarInput,
    elev: ScalarInput,
) -> tuple[float, float, float]:
    """Compute scalar first pierce point `(lat_deg, lon_deg, slant_range_m)` of a WGS84 ray."""
    mod, _, _ = _active_rust()
    if mod is not None:
        return cast(
            tuple[float, float, float],
            mod.ray_ellipsoid_intersect_scalar(
                float(lat0), float(lon0), float(h0), float(azi), float(elev)
            ),
        )
    return _ray_ellipsoid_core_scalar(
        float(lat0),
        float(lon0),
        float(h0),
        float(azi),
        float(elev),
        WGS84_A,
        WGS84_F,
        WGS84_E2,
        _WGS84_ONE_M_E2,
    )


def ray_ellipsoid_intersect(
    lat0: ArrayLike,
    lon0: ArrayLike,
    h0: ArrayLike,
    azi: ArrayLike,
    elev: ArrayLike,
    *,
    threads: int | None = None,
) -> tuple[Any, Any, Any]:
    """Compute first pierce point `(lat_deg, lon_deg, slant_range_m)` of a 3-D ray on WGS84."""
    args = (lat0, lon0, h0, azi, elev)
    if any(is_foreign(v) for v in args):
        if threads is not None:
            raise ValueError("threads= is not supported for foreign Array API / PyTorch inputs.")
        xp, _, _, vals = resolve(*args)
        return _ray_ellipsoid_xp(
            xp,
            vals[0],
            vals[1],
            vals[2],
            vals[3],
            vals[4],
            WGS84_A,
            WGS84_F,
            WGS84_E2,
            _WGS84_ONE_M_E2,
        )
    if all(_is_scalar(v) for v in args):
        return ray_ellipsoid_intersect_scalar(
            _as_f(lat0), _as_f(lon0), _as_f(h0), _as_f(azi), _as_f(elev)
        )
    mod, par, thresh = _active_rust()
    p = [_promote(v) for v in args]
    if mod is not None:
        return cast(
            tuple[Any, Any, Any],
            mod.ray_ellipsoid_intersect_batch(p[0], p[1], p[2], p[3], p[4], threads, par, thresh),
        )
    b = np.broadcast_arrays(*p)
    shape = b[0].shape
    flat = [np.ascontiguousarray(a_i, dtype=np.float64).ravel() for a_i in b]
    n = flat[0].size
    ola = np.empty(n, dtype=np.float64)
    olo = np.empty(n, dtype=np.float64)
    osl = np.empty(n, dtype=np.float64)
    for i in range(n):
        ola[i], olo[i], osl[i] = _ray_ellipsoid_core_scalar(
            float(flat[0][i]),
            float(flat[1][i]),
            float(flat[2][i]),
            float(flat[3][i]),
            float(flat[4][i]),
            WGS84_A,
            WGS84_F,
            WGS84_E2,
            _WGS84_ONE_M_E2,
        )
    return ola.reshape(shape), olo.reshape(shape), osl.reshape(shape)


def geodetic_horizon_scalar(
    lat: ScalarInput, lon: ScalarInput, h: ScalarInput, azi: ScalarInput = 0.0
) -> tuple[float, float, float]:
    """Compute scalar exact WGS84 geometric horizon `(slant_range_m, ground_dist_m, dip_deg)`."""
    mod, _, _ = _active_rust()
    if mod is not None:
        return cast(
            tuple[float, float, float],
            mod.geodetic_horizon_scalar(float(lat), float(lon), float(h), float(azi)),
        )
    return _horizon_core_scalar(
        float(lat),
        float(lon),
        float(h),
        float(azi),
        WGS84_A,
        WGS84_F,
        WGS84_E2,
        _WGS84_ONE_M_E2,
        None,
    )


def geodetic_horizon(
    lat: ArrayLike,
    lon: ArrayLike,
    h: ArrayLike,
    azi: ArrayLike = 0.0,
    *,
    threads: int | None = None,
) -> tuple[Any, Any, Any]:
    """Compute exact WGS84 geometric horizon `(slant_range_m, ground_dist_m, dip_deg)`."""
    args = (lat, lon, h, azi)
    if any(is_foreign(v) for v in args):
        if threads is not None:
            raise ValueError("threads= is not supported for foreign Array API / PyTorch inputs.")
        xp, _, _, vals = resolve(*args)
        return _horizon_xp(
            xp,
            vals[0],
            vals[1],
            vals[2],
            vals[3],
            WGS84_A,
            WGS84_F,
            WGS84_E2,
            _WGS84_ONE_M_E2,
            None,
        )
    if all(_is_scalar(v) for v in args):
        return geodetic_horizon_scalar(_as_f(lat), _as_f(lon), _as_f(h), _as_f(azi))
    mod, par, thresh = _active_rust()
    p = [_promote(v) for v in args]
    if mod is not None:
        return cast(
            tuple[Any, Any, Any],
            mod.geodetic_horizon_batch(p[0], p[1], p[2], p[3], threads, par, thresh),
        )
    b = np.broadcast_arrays(*p)
    shape = b[0].shape
    flat = [np.ascontiguousarray(a_i, dtype=np.float64).ravel() for a_i in b]
    n = flat[0].size
    osl = np.empty(n, dtype=np.float64)
    ogr = np.empty(n, dtype=np.float64)
    odip = np.empty(n, dtype=np.float64)
    for i in range(n):
        osl[i], ogr[i], odip[i] = _horizon_core_scalar(
            float(flat[0][i]),
            float(flat[1][i]),
            float(flat[2][i]),
            float(flat[3][i]),
            WGS84_A,
            WGS84_F,
            WGS84_E2,
            _WGS84_ONE_M_E2,
            None,
        )
    return osl.reshape(shape), ogr.reshape(shape), odip.reshape(shape)


# ---------------------------------------------------------------------------
# Custom Ellipsoid Helpers (called by Ellipsoid.* methods)
# ---------------------------------------------------------------------------


def ellipsoid_geodetic_to_ecef_scalar(
    ell: Any, lat: ScalarInput, lon: ScalarInput, h: ScalarInput = 0.0
) -> tuple[float, float, float]:
    if ell._is_wgs84:
        return geodetic_to_ecef_scalar(lat, lon, h)
    mod, _, _ = _active_rust()
    if mod is not None:
        return cast(
            tuple[float, float, float],
            mod.geodetic_to_ecef_ellipsoid_scalar(
                float(lat), float(lon), float(h), ell._get_nb_buf(mod.pack_ellipsoid_params)
            ),
        )
    one_m_e2 = (1.0 - ell._f) ** 2
    return _geodetic_to_ecef_core_scalar(
        float(lat), float(lon), float(h), ell._a, ell._e2, one_m_e2
    )


def ellipsoid_geodetic_to_ecef(
    ell: Any,
    lat: ArrayLike,
    lon: ArrayLike,
    h: ArrayLike = 0.0,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[Any, Any, Any]:
    if ell._is_wgs84:
        return geodetic_to_ecef(lat, lon, h, out=out, threads=threads)
    one_m_e2 = (1.0 - ell._f) ** 2
    if is_foreign(lat) or is_foreign(lon) or is_foreign(h):
        if out is not None or threads is not None:
            raise ValueError(
                "out= and threads= are not supported for foreign Array API / PyTorch inputs."
            )
        xp, _, _, vals = resolve(lat, lon, h)
        return _geodetic_to_ecef_xp(xp, vals[0], vals[1], vals[2], ell._a, ell._e2, one_m_e2)
    if _is_scalar(lat) and _is_scalar(lon) and _is_scalar(h):
        if out is not None:
            raise ValueError("out= requires array inputs, not scalars.")
        return ellipsoid_geodetic_to_ecef_scalar(ell, _as_f(lat), _as_f(lon), _as_f(h))
    mod, par, thresh = _active_rust()
    if mod is not None:
        return cast(
            tuple[Any, Any, Any],
            mod.geodetic_to_ecef_ellipsoid_batch(
                _promote(lat),
                _promote(lon),
                _promote(h),
                ell._get_nb_buf(mod.pack_ellipsoid_params),
                out,
                threads,
                par,
                thresh,
            ),
        )
    x, y, z = _geodetic_to_ecef_np(
        _promote(lat), _promote(lon), _promote(h), ell._a, ell._e2, one_m_e2
    )
    return _write_out3(out, x, y, z)


def ellipsoid_ecef_to_geodetic_scalar(
    ell: Any, x: ScalarInput, y: ScalarInput, z: ScalarInput
) -> tuple[float, float, float]:
    if ell._is_wgs84:
        return ecef_to_geodetic_scalar(x, y, z)
    mod, _, _ = _active_rust()
    if mod is not None:
        return cast(
            tuple[float, float, float],
            mod.ecef_to_geodetic_ellipsoid_scalar(
                float(x), float(y), float(z), ell._get_nb_buf(mod.pack_ellipsoid_params)
            ),
        )
    one_m_e2 = (1.0 - ell._f) ** 2
    return _ecef_to_geodetic_core_scalar(
        float(x), float(y), float(z), ell._a, ell._f, ell._e2, one_m_e2
    )


def ellipsoid_ecef_to_geodetic(
    ell: Any,
    x: ArrayLike,
    y: ArrayLike,
    z: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[Any, Any, Any]:
    if ell._is_wgs84:
        return ecef_to_geodetic(x, y, z, out=out, threads=threads)
    one_m_e2 = (1.0 - ell._f) ** 2
    if is_foreign(x) or is_foreign(y) or is_foreign(z):
        if out is not None or threads is not None:
            raise ValueError(
                "out= and threads= are not supported for foreign Array API / PyTorch inputs."
            )
        xp, _, _, vals = resolve(x, y, z)
        return _ecef_to_geodetic_xp(
            xp, vals[0], vals[1], vals[2], ell._a, ell._f, ell._e2, one_m_e2
        )
    if _is_scalar(x) and _is_scalar(y) and _is_scalar(z):
        if out is not None:
            raise ValueError("out= requires array inputs, not scalars.")
        return ellipsoid_ecef_to_geodetic_scalar(ell, _as_f(x), _as_f(y), _as_f(z))
    mod, par, thresh = _active_rust()
    if mod is not None:
        return cast(
            tuple[Any, Any, Any],
            mod.ecef_to_geodetic_ellipsoid_batch(
                _promote(x),
                _promote(y),
                _promote(z),
                ell._get_nb_buf(mod.pack_ellipsoid_params),
                out,
                threads,
                par,
                thresh,
            ),
        )
    la, lo, h = _ecef_to_geodetic_np(
        _promote(x), _promote(y), _promote(z), ell._a, ell._f, ell._e2, one_m_e2
    )
    return _write_out3(out, la, lo, h)


def ellipsoid_geodetic_horizon_scalar(
    ell: Any, lat: ScalarInput, lon: ScalarInput, h: ScalarInput, azi: ScalarInput = 0.0
) -> tuple[float, float, float]:
    if ell._is_wgs84:
        return geodetic_horizon_scalar(lat, lon, h, azi)
    mod, _, _ = _active_rust()
    if mod is not None:
        return cast(
            tuple[float, float, float],
            mod.geodetic_horizon_ellipsoid_scalar(
                float(lat),
                float(lon),
                float(h),
                float(azi),
                ell._get_nb_buf(mod.pack_ellipsoid_params),
            ),
        )
    one_m_e2 = (1.0 - ell._f) ** 2
    return _horizon_core_scalar(
        float(lat), float(lon), float(h), float(azi), ell._a, ell._f, ell._e2, one_m_e2, ell
    )


def ellipsoid_geodetic_line_of_sight_scalar(
    ell: Any,
    lat1: ScalarInput,
    lon1: ScalarInput,
    h1: ScalarInput,
    lat2: ScalarInput,
    lon2: ScalarInput,
    h2: ScalarInput,
) -> tuple[bool, float, float]:
    if ell._is_wgs84:
        return geodetic_line_of_sight_scalar(lat1, lon1, h1, lat2, lon2, h2)
    mod, _, _ = _active_rust()
    if mod is not None:
        vis, clr, sl = mod.geodetic_line_of_sight_ellipsoid_scalar(
            float(lat1),
            float(lon1),
            float(h1),
            float(lat2),
            float(lon2),
            float(h2),
            ell._get_nb_buf(mod.pack_ellipsoid_params),
        )
        return bool(vis), float(clr), float(sl)
    one_m_e2 = (1.0 - ell._f) ** 2
    return _line_of_sight_core_scalar(
        float(lat1),
        float(lon1),
        float(h1),
        float(lat2),
        float(lon2),
        float(h2),
        ell._a,
        ell._f,
        ell._e2,
        one_m_e2,
    )


def ellipsoid_ray_ellipsoid_intersect_scalar(
    ell: Any,
    lat0: ScalarInput,
    lon0: ScalarInput,
    h0: ScalarInput,
    azi: ScalarInput,
    elev: ScalarInput,
) -> tuple[float, float, float]:
    if ell._is_wgs84:
        return ray_ellipsoid_intersect_scalar(lat0, lon0, h0, azi, elev)
    mod, _, _ = _active_rust()
    if mod is not None:
        return cast(
            tuple[float, float, float],
            mod.ray_ellipsoid_intersect_ellipsoid_scalar(
                float(lat0),
                float(lon0),
                float(h0),
                float(azi),
                float(elev),
                ell._get_nb_buf(mod.pack_ellipsoid_params),
            ),
        )
    one_m_e2 = (1.0 - ell._f) ** 2
    return _ray_ellipsoid_core_scalar(
        float(lat0),
        float(lon0),
        float(h0),
        float(azi),
        float(elev),
        ell._a,
        ell._f,
        ell._e2,
        one_m_e2,
    )
