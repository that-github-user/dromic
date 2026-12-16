"""Optional Numba-compiled WGS84 rhumb line backend (strictly `fastmath=False`).

Implements the exact same GeographicLib v2.4 / Karney (2024) auxiliary latitude
and divided-difference equations as `dromic._rhumb_numpy`, fused into a single
scalar pass per leg with zero temporary array allocations, zero-copy `float32` /
strided-array register widening (`np.float64(...)`), broadcast-aware hoisting for
`1 -> K`, `K -> 1`, `(M, 1) x (1, K)`, `(1, K) x (M, 1)`, and batched N-D
`(..., M, 1) x (..., 1, K)` workloads, `RhumbLine`/`RhumbPoint` JIT kernels, and
optional multi-core `numba.prange` execution above `parallel_threshold`.

This module is only imported lazily when the user calls `set_rhumb_backend("numba")`.
`fastmath=False` and `cache=True` are strictly enforced on every JIT kernel to
preserve IEEE 754 TwoSum, NaN/Inf, and polar edge-case semantics.
"""

from __future__ import annotations

import math
from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray

from dromic._constants import (
    C_CHI_MU,
    C_CHI_PHI,
    C_MU_PHI,
    C_PHI_MU,
    WGS84_A,
    WGS84_E2,
    WGS84_RQ,
)
from dromic._types import FloatArray

_DEG2RAD: float = math.pi / 180.0
_RAD2DEG: float = 180.0 / math.pi
_PI: float = math.pi
_POLE_EPS: float = 4.0 * float(np.finfo(np.float64).eps)
_FLOAT64_DTYPE: np.dtype[np.float64] = np.dtype(np.float64)
_FLOAT32_DTYPE: np.dtype[np.float32] = np.dtype(np.float32)
_FLOAT_DTYPES: tuple[np.dtype[Any], np.dtype[Any]] = (_FLOAT64_DTYPE, _FLOAT32_DTYPE)

# Unpack constants into 6-tuples for Numba compile-time specialization
_C_CHI_PHI: tuple[float, float, float, float, float, float] = (
    float(C_CHI_PHI[0]),
    float(C_CHI_PHI[1]),
    float(C_CHI_PHI[2]),
    float(C_CHI_PHI[3]),
    float(C_CHI_PHI[4]),
    float(C_CHI_PHI[5]),
)
_C_MU_PHI: tuple[float, float, float, float, float, float] = (
    float(C_MU_PHI[0]),
    float(C_MU_PHI[1]),
    float(C_MU_PHI[2]),
    float(C_MU_PHI[3]),
    float(C_MU_PHI[4]),
    float(C_MU_PHI[5]),
)
_C_PHI_MU: tuple[float, float, float, float, float, float] = (
    float(C_PHI_MU[0]),
    float(C_PHI_MU[1]),
    float(C_PHI_MU[2]),
    float(C_PHI_MU[3]),
    float(C_PHI_MU[4]),
    float(C_PHI_MU[5]),
)
_C_CHI_MU: tuple[float, float, float, float, float, float] = (
    float(C_CHI_MU[0]),
    float(C_CHI_MU[1]),
    float(C_CHI_MU[2]),
    float(C_CHI_MU[3]),
    float(C_CHI_MU[4]),
    float(C_CHI_MU[5]),
)


# ---------------------------------------------------------------------------
# Scalar device helpers (default LLVM inlining avoids Numba IR-bloat cold JIT)
# ---------------------------------------------------------------------------


@numba.njit(fastmath=False, nogil=True, cache=True)
def _rem360_ieee(deg: float) -> float:
    """Exact IEEE 754 remainder(deg, 360.0) in [-180, 180] up to ±DBL_MAX."""
    if abs(deg) <= 1e12:
        return deg - 360.0 * np.rint(deg / 360.0)
    r = np.fmod(deg, 360.0)
    if r > 180.0:
        return r - 360.0
    if r < -180.0:
        return r + 360.0
    if r == 180.0:
        if np.fmod(deg, 720.0) > 360.0:
            return -180.0
    elif r == -180.0 and np.fmod(deg, 720.0) < -360.0:
        return 180.0
    return r


@numba.njit(fastmath=False, nogil=True, cache=True)
def _wrap_lon180(deg: float) -> float:
    if -180.0 <= deg < 180.0:
        return 0.0 if deg == 0.0 else deg
    if not math.isfinite(deg):
        return math.nan
    r = _rem360_ieee(deg)
    if r >= 180.0:
        return -180.0
    return 0.0 if r == 0.0 else r


@numba.njit(fastmath=False, nogil=True, cache=True)
def _add_lon_wrap180(lo1: float, dlon_deg: float) -> float:
    base = lo1 if (-180.0 <= lo1 < 180.0) else _wrap_lon180(lo1)
    dl = dlon_deg if abs(dlon_deg) < 180.0 else _rem360_ieee(dlon_deg)
    s = base + dl
    if s >= 180.0:
        s -= 360.0
    elif s < -180.0:
        s += 360.0
    return 0.0 if s == 0.0 else s


@numba.njit(fastmath=False, nogil=True, cache=True)
def _sincosd_lat(lat_deg: float) -> tuple[float, float]:
    abs_lat = abs(lat_deg)
    if abs_lat > 45.0:
        ang = (90.0 - abs_lat) * _DEG2RAD
        s_abs = math.cos(ang)
        c_val = math.sin(ang)
    else:
        ang = abs_lat * _DEG2RAD
        s_abs = math.sin(ang)
        c_val = math.cos(ang)
    s_val = math.copysign(s_abs, lat_deg)
    if s_val == 0.0:
        s_val = 0.0
    if c_val == 0.0:
        c_val = 0.0
    return s_val, c_val


@numba.njit(fastmath=False, nogil=True, cache=True)
def _sincosd(deg: float) -> tuple[float, float]:
    ad = abs(deg)
    if ad <= 360.0:
        r = deg
    elif ad <= 1e12:
        r = deg - 360.0 * np.rint(deg / 360.0)
    else:
        r = np.fmod(deg, 360.0)
    q = np.rint(r / 90.0)
    d = (r - 90.0 * q) * _DEG2RAD
    s0 = math.sin(d)
    c0 = math.cos(d)
    qi = int(q) & 3
    if qi == 0:
        sv, cv = s0, c0
    elif qi == 1:
        sv, cv = c0, -s0
    elif qi == 2:
        sv, cv = -s0, -c0
    else:
        sv, cv = -c0, s0
    if sv == 0.0:
        sv = 0.0
    if cv == 0.0:
        cv = 0.0
    return sv, cv


@numba.njit(fastmath=False, nogil=True, cache=True)
def _atan2d_wrap360(y: float, x: float) -> float:
    """Fused wrap360(atan2d(y, x)) without fmod for non-NaN inputs."""
    ay = abs(y)
    ax = abs(x)
    if ay > ax:
        ang = math.atan2(ax, ay) * _RAD2DEG
        pos = (90.0 + ang) if x < 0.0 else (90.0 - ang)
    else:
        ang = math.atan2(ay, ax) * _RAD2DEG
        pos = (180.0 - ang) if x < 0.0 else ang
    if y < 0.0:
        out = 360.0 - pos
        if out >= 360.0:
            out = 0.0
        return out
    return 0.0 if pos == 0.0 else pos


@numba.njit(fastmath=False, nogil=True, cache=True)
def _atan2d_lat(y: float, x: float) -> float:
    ay = abs(y)
    if ay > x:
        ang = math.atan2(x, ay) * _RAD2DEG
        pos = 90.0 - ang
    else:
        pos = math.atan2(ay, x) * _RAD2DEG
    return -pos if y < 0.0 else pos


@numba.njit(fastmath=False, nogil=True, cache=True)
def _two_sum(a: float, b: float) -> tuple[float, float]:
    s = a + b
    v = s - a
    err = (a - (s - v)) + (b - v)
    return s, err


@numba.njit(fastmath=False, nogil=True, cache=True)
def _ang_diff_prereduced(lon1: float, lon2: float, a: float, b: float) -> float:
    d = a + b
    if -180.0 < d < 180.0:
        return 0.0 if d == 0.0 else d
    d, t = _two_sum(a, b)
    if abs(d) > 180.0:
        d, t = _two_sum(_rem360_ieee(d), t)
    if d == 0.0 or abs(d) == 180.0:
        sign_src = -t if t != 0.0 else (lon2 - lon1)
        d = math.copysign(d, sign_src)
    return d + t


@numba.njit(fastmath=False, nogil=True, cache=True)
def _convert_aux_cs(
    c1: float,
    c2: float,
    c3: float,
    c4: float,
    c5: float,
    c6: float,
    y: float,
    x: float,
    c2_ang: float,
    s2_ang: float,
) -> tuple[float, float]:
    u = 2.0 * c2_ang
    b5 = u * c6 + c5
    b4 = u * b5 + (c4 - c6)
    b3 = u * b4 - b5 + c3
    b2 = u * b3 - b4 + c2
    b1 = u * b2 - b3 + c1
    d_eta = (2.0 * s2_ang) * b1
    d2 = d_eta * d_eta
    s_d = d_eta * (1.0 - d2 * (1.0 / 6.0 - d2 * (1.0 / 120.0)))
    c_d = 1.0 - d2 * (0.5 - d2 * (1.0 / 24.0))
    return y * c_d + x * s_d, x * c_d - y * s_d


@numba.njit(fastmath=False, nogil=True, cache=True)
def _convert_aux_cos_cs(
    c1: float,
    c2: float,
    c3: float,
    c4: float,
    c5: float,
    c6: float,
    y: float,
    x: float,
    c2_ang: float,
    s2_ang: float,
) -> float:
    u = 2.0 * c2_ang
    b5 = u * c6 + c5
    b4 = u * b5 + (c4 - c6)
    b3 = u * b4 - b5 + c3
    b2 = u * b3 - b4 + c2
    b1 = u * b2 - b3 + c1
    d_eta = (2.0 * s2_ang) * b1
    d2 = d_eta * d_eta
    s_d = d_eta * (1.0 - d2 * (1.0 / 6.0 - d2 * (1.0 / 120.0)))
    c_d = 1.0 - d2 * (0.5 - d2 * (1.0 / 24.0))
    return x * c_d - y * s_d


@numba.njit(fastmath=False, nogil=True, cache=True)
def _dclenshaw_eval6(
    c1: float,
    c2: float,
    c3: float,
    c4: float,
    c5: float,
    c6: float,
    x_bar: float,
    dx: float,
    d2q_dx: float,
    z_bar: float,
    dz: float,
) -> float:
    b5_bar = c5 + x_bar * c6
    db5 = dx * c6
    b4_bar = (c4 - c6) + x_bar * b5_bar + d2q_dx * db5
    db4 = x_bar * db5 + dx * b5_bar
    b3_bar = c3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
    db3 = x_bar * db4 + dx * b4_bar - db5
    b2_bar = c2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
    db2 = x_bar * db3 + dx * b3_bar - db4
    b1_bar = c1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
    db1 = x_bar * db2 + dx * b2_bar - db3
    return z_bar * db1 + dz * b1_bar


@numba.njit(fastmath=False, nogil=True, cache=True)
def _inv_from_precomp(
    la1: float,
    lo1: float,
    rem_neg_lo1: float,
    y1: float,
    x1: float,
    c2_1: float,
    s2_1: float,
    xc1: float,
    inv_xc1: float,
    la2: float,
    lo2: float,
    rem_lo2: float,
    y2: float,
    x2: float,
    c2_2: float,
    s2_2: float,
    xc2: float,
    inv_xc2: float,
) -> tuple[float, float]:
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    mp1, mp2, mp3, mp4, mp5, mp6 = _C_MU_PHI

    phi12 = (la2 - la1) * _DEG2RAD
    lam12 = 0.0 if lo1 == lo2 else _ang_diff_prereduced(lo1, lo2, rem_neg_lo1, rem_lo2) * _DEG2RAD

    d2 = phi12 * phi12
    if abs(phi12) < 0.05:
        dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0)))
    else:
        dsinc = (y2 * x1 - y1 * x2) / phi12
    sin_sum = y1 * x2 + x1 * y2
    cos_sum = x1 * x2 - y1 * y2
    x_bar = c2_1 + c2_2
    dx = -4.0 * sin_sum * dsinc
    d2q_dx = (0.25 * d2) * dx
    z_bar = s2_1 + s2_2
    dz = 2.0 * cos_sum * dsinc

    d_mu = _dclenshaw_eval6(mp1, mp2, mp3, mp4, mp5, mp6, x_bar, dx, d2q_dx, z_bar, dz)
    mu12 = phi12 * (1.0 + d_mu)

    same_pole = (x1 == 0.0) and (la1 == la2)
    if same_pole:
        psi12 = 0.0
    elif xc1 == 0.0 or xc2 == 0.0:
        psi12 = math.copysign(math.inf, phi12)
    elif lam12 == 0.0:
        if phi12 == 0.0:
            return 0.0, 0.0
        return (0.0 if phi12 > 0.0 else 180.0), (WGS84_RQ * abs(mu12)) + 0.0
    else:
        d_chi = _dclenshaw_eval6(cp1, cp2, cp3, cp4, cp5, cp6, x_bar, dx, d2q_dx, z_bar, dz)
        chi12 = phi12 * (1.0 + d_chi)
        w = (inv_xc1 + inv_xc2) * math.tan(0.5 * chi12)
        psi12 = math.asinh(w)

    if psi12 == 0.0 and lam12 == 0.0 and not same_pole:
        azi = 0.0
    else:
        azi = _atan2d_wrap360(lam12 + 0.0, psi12 + 0.0)

    if abs(phi12) < 1e-100 or psi12 == 0.0 or same_pole:
        r_par = WGS84_A * x1 / math.sqrt(1.0 - WGS84_E2 * y1 * y1)
        s12 = r_par * abs(lam12)
    elif math.isinf(psi12):
        s12 = WGS84_RQ * abs(mu12)
    else:
        s12 = WGS84_RQ * math.sqrt(lam12 * lam12 + psi12 * psi12) * abs(mu12 / psi12)
    return azi, s12 + 0.0


@numba.njit(fastmath=False, nogil=True, cache=True)
def _inv_elem(la1: float, lo1: float, la2: float, lo2: float) -> tuple[float, float]:
    if not (abs(la1) <= 90.0 and abs(la2) <= 90.0 and (lo1 - lo1) == 0.0 and (lo2 - lo2) == 0.0):
        return math.nan, math.nan
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    y1, x1 = _sincosd_lat(la1)
    y2, x2 = _sincosd_lat(la2)
    c2_1 = (x1 - y1) * (x1 + y1)
    s2_1 = x1 * y1
    c2_2 = (x2 - y2) * (x2 + y2)
    s2_2 = x2 * y2
    xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
    xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
    inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
    inv_xc2 = 0.0 if xc2 == 0.0 else 1.0 / xc2
    a = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
    b = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
    return _inv_from_precomp(
        la1,
        lo1,
        a,
        y1,
        x1,
        c2_1,
        s2_1,
        xc1,
        inv_xc1,
        la2,
        lo2,
        b,
        y2,
        x2,
        c2_2,
        s2_2,
        xc2,
        inv_xc2,
    )


@numba.njit(fastmath=False, nogil=True, cache=True)
def _dist_from_precomp(
    la1: float,
    lo1: float,
    rem_neg_lo1: float,
    y1: float,
    x1: float,
    c2_1: float,
    s2_1: float,
    xc1: float,
    inv_xc1: float,
    la2: float,
    lo2: float,
    rem_lo2: float,
    y2: float,
    x2: float,
    c2_2: float,
    s2_2: float,
    xc2: float,
    inv_xc2: float,
) -> float:
    same_pole = (x1 == 0.0) and (la1 == la2)
    if same_pole:
        return 0.0
    phi12 = (la2 - la1) * _DEG2RAD
    lam12 = 0.0 if lo1 == lo2 else _ang_diff_prereduced(lo1, lo2, rem_neg_lo1, rem_lo2) * _DEG2RAD
    if phi12 == 0.0:
        if lam12 == 0.0:
            return 0.0
        r_par = WGS84_A * x1 / math.sqrt(1.0 - WGS84_E2 * y1 * y1)
        return (r_par * abs(lam12)) + 0.0

    mp1, mp2, mp3, mp4, mp5, mp6 = _C_MU_PHI
    d2 = phi12 * phi12
    if abs(phi12) < 0.05:
        dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0)))
    else:
        dsinc = (y2 * x1 - y1 * x2) / phi12
    sin_sum = y1 * x2 + x1 * y2
    cos_sum = x1 * x2 - y1 * y2
    x_bar = c2_1 + c2_2
    dx = -4.0 * sin_sum * dsinc
    d2q_dx = (0.25 * d2) * dx
    z_bar = s2_1 + s2_2
    dz = 2.0 * cos_sum * dsinc

    d_mu = _dclenshaw_eval6(mp1, mp2, mp3, mp4, mp5, mp6, x_bar, dx, d2q_dx, z_bar, dz)
    mu12 = phi12 * (1.0 + d_mu)

    if lam12 == 0.0 or xc1 == 0.0 or xc2 == 0.0:
        return (WGS84_RQ * abs(mu12)) + 0.0

    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    d_chi = _dclenshaw_eval6(cp1, cp2, cp3, cp4, cp5, cp6, x_bar, dx, d2q_dx, z_bar, dz)
    chi12 = phi12 * (1.0 + d_chi)
    psi12 = math.asinh((inv_xc1 + inv_xc2) * math.tan(0.5 * chi12))

    if abs(phi12) < 1e-100 or psi12 == 0.0:
        r_par = WGS84_A * x1 / math.sqrt(1.0 - WGS84_E2 * y1 * y1)
        return (r_par * abs(lam12)) + 0.0
    if math.isinf(psi12):
        return (WGS84_RQ * abs(mu12)) + 0.0
    if abs(psi12) < 1e100:
        return (WGS84_RQ * math.sqrt(lam12 * lam12 + psi12 * psi12) * abs(mu12 / psi12)) + 0.0
    return (WGS84_RQ * math.hypot(lam12, psi12) * abs(mu12 / psi12)) + 0.0


@numba.njit(fastmath=False, nogil=True, cache=True)
def _dist_elem(la1: float, lo1: float, la2: float, lo2: float) -> float:
    if not (abs(la1) <= 90.0 and abs(la2) <= 90.0 and (lo1 - lo1) == 0.0 and (lo2 - lo2) == 0.0):
        return math.nan
    if la1 == la2 and (lo1 == lo2 or abs(la1) == 90.0):
        return 0.0
    phi12 = (la2 - la1) * _DEG2RAD
    if lo1 == lo2:
        lam12 = 0.0
    else:
        a = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
        b = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
        lam12 = _ang_diff_prereduced(lo1, lo2, a, b) * _DEG2RAD

    y1, x1 = _sincosd_lat(la1)
    if phi12 == 0.0:
        r_par = WGS84_A * x1 / math.sqrt(1.0 - WGS84_E2 * y1 * y1)
        return (r_par * abs(lam12)) + 0.0

    y2, x2 = _sincosd_lat(la2)
    c2_1 = (x1 - y1) * (x1 + y1)
    s2_1 = x1 * y1
    c2_2 = (x2 - y2) * (x2 + y2)
    s2_2 = x2 * y2

    mp1, mp2, mp3, mp4, mp5, mp6 = _C_MU_PHI
    d2 = phi12 * phi12
    if abs(phi12) < 0.05:
        dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0)))
    else:
        dsinc = (y2 * x1 - y1 * x2) / phi12
    sin_sum = y1 * x2 + x1 * y2
    cos_sum = x1 * x2 - y1 * y2
    x_bar = c2_1 + c2_2
    dx = -4.0 * sin_sum * dsinc
    d2q_dx = (0.25 * d2) * dx
    z_bar = s2_1 + s2_2
    dz = 2.0 * cos_sum * dsinc

    d_mu = _dclenshaw_eval6(mp1, mp2, mp3, mp4, mp5, mp6, x_bar, dx, d2q_dx, z_bar, dz)
    mu12 = phi12 * (1.0 + d_mu)

    if lam12 == 0.0 or x1 == 0.0 or x2 == 0.0:
        return (WGS84_RQ * abs(mu12)) + 0.0

    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
    xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
    if xc1 == 0.0 or xc2 == 0.0:
        return (WGS84_RQ * abs(mu12)) + 0.0
    d_chi = _dclenshaw_eval6(cp1, cp2, cp3, cp4, cp5, cp6, x_bar, dx, d2q_dx, z_bar, dz)
    chi12 = phi12 * (1.0 + d_chi)
    psi12 = math.asinh((1.0 / xc1 + 1.0 / xc2) * math.tan(0.5 * chi12))

    if abs(phi12) < 1e-100 or psi12 == 0.0:
        r_par = WGS84_A * x1 / math.sqrt(1.0 - WGS84_E2 * y1 * y1)
        return (r_par * abs(lam12)) + 0.0
    if math.isinf(psi12):
        return (WGS84_RQ * abs(mu12)) + 0.0
    if abs(psi12) < 1e100:
        return (WGS84_RQ * math.sqrt(lam12 * lam12 + psi12 * psi12) * abs(mu12 / psi12)) + 0.0
    return (WGS84_RQ * math.hypot(lam12, psi12) * abs(mu12 / psi12)) + 0.0


@numba.njit(fastmath=False, nogil=True, cache=True)
def _azi_from_precomp(
    la1: float,
    lo1: float,
    rem_neg_lo1: float,
    y1: float,
    x1: float,
    c2_1: float,
    s2_1: float,
    xc1: float,
    inv_xc1: float,
    la2: float,
    lo2: float,
    rem_lo2: float,
    y2: float,
    x2: float,
    c2_2: float,
    s2_2: float,
    xc2: float,
    inv_xc2: float,
) -> float:
    phi12 = (la2 - la1) * _DEG2RAD
    lam12 = 0.0 if lo1 == lo2 else _ang_diff_prereduced(lo1, lo2, rem_neg_lo1, rem_lo2) * _DEG2RAD

    if x1 == 0.0 and la1 == la2:
        return _atan2d_wrap360(lam12 + 0.0, 0.0)
    if phi12 == 0.0:
        if lam12 == 0.0:
            return 0.0
        return 90.0 if lam12 > 0.0 else 270.0
    if lam12 == 0.0 or xc1 == 0.0 or xc2 == 0.0:
        return 0.0 if phi12 > 0.0 else 180.0

    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    d2 = phi12 * phi12
    if abs(phi12) < 0.05:
        dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0)))
    else:
        dsinc = (y2 * x1 - y1 * x2) / phi12
    sin_sum = y1 * x2 + x1 * y2
    cos_sum = x1 * x2 - y1 * y2
    x_bar = c2_1 + c2_2
    dx = -4.0 * sin_sum * dsinc
    d2q_dx = (0.25 * d2) * dx
    z_bar = s2_1 + s2_2
    dz = 2.0 * cos_sum * dsinc
    d_chi = _dclenshaw_eval6(cp1, cp2, cp3, cp4, cp5, cp6, x_bar, dx, d2q_dx, z_bar, dz)
    chi12 = phi12 * (1.0 + d_chi)
    psi12 = math.asinh((inv_xc1 + inv_xc2) * math.tan(0.5 * chi12))
    if psi12 == 0.0 and lam12 == 0.0:
        return 0.0
    return _atan2d_wrap360(lam12 + 0.0, psi12 + 0.0)


@numba.njit(fastmath=False, nogil=True, cache=True)
def _azi_elem(la1: float, lo1: float, la2: float, lo2: float) -> float:
    if not (abs(la1) <= 90.0 and abs(la2) <= 90.0 and (lo1 - lo1) == 0.0 and (lo2 - lo2) == 0.0):
        return math.nan
    phi12 = (la2 - la1) * _DEG2RAD
    if lo1 == lo2:
        lam12 = 0.0
    else:
        a = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
        b = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
        lam12 = _ang_diff_prereduced(lo1, lo2, a, b) * _DEG2RAD

    if abs(la1) == 90.0 and la1 == la2:
        return _atan2d_wrap360(lam12 + 0.0, 0.0)
    if phi12 == 0.0:
        if lam12 == 0.0:
            return 0.0
        return 90.0 if lam12 > 0.0 else 270.0
    if lam12 == 0.0 or abs(la1) == 90.0 or abs(la2) == 90.0:
        return 0.0 if phi12 > 0.0 else 180.0

    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    y1, x1 = _sincosd_lat(la1)
    y2, x2 = _sincosd_lat(la2)
    c2_1 = (x1 - y1) * (x1 + y1)
    s2_1 = x1 * y1
    c2_2 = (x2 - y2) * (x2 + y2)
    s2_2 = x2 * y2
    xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
    xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
    if xc1 == 0.0 or xc2 == 0.0:
        return 0.0 if phi12 > 0.0 else 180.0

    d2 = phi12 * phi12
    if abs(phi12) < 0.05:
        dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0)))
    else:
        dsinc = (y2 * x1 - y1 * x2) / phi12
    sin_sum = y1 * x2 + x1 * y2
    cos_sum = x1 * x2 - y1 * y2
    x_bar = c2_1 + c2_2
    dx = -4.0 * sin_sum * dsinc
    d2q_dx = (0.25 * d2) * dx
    z_bar = s2_1 + s2_2
    dz = 2.0 * cos_sum * dsinc
    d_chi = _dclenshaw_eval6(cp1, cp2, cp3, cp4, cp5, cp6, x_bar, dx, d2q_dx, z_bar, dz)
    chi12 = phi12 * (1.0 + d_chi)
    psi12 = math.asinh((1.0 / xc1 + 1.0 / xc2) * math.tan(0.5 * chi12))
    if psi12 == 0.0 and lam12 == 0.0:
        return 0.0
    return _atan2d_wrap360(lam12 + 0.0, psi12 + 0.0)


@numba.njit(fastmath=False, nogil=True, cache=True)
def _dir_from_start(
    la1: float,
    lo1: float,
    y_mu1: float,
    x_mu1: float,
    dist_n: float,
    dist_s: float,
    c2_mu1: float,
    s2_mu1: float,
    inv_xc1: float,
    r_par1: float,
    at_pole_start: bool,
    s_azi: float,
    c_azi: float,
    dist: float,
) -> tuple[float, float]:
    pm1, pm2, pm3, pm4, pm5, pm6 = _C_PHI_MU
    cm1, cm2, cm3, cm4, cm5, cm6 = _C_CHI_MU

    mu12 = (dist * c_azi) / WGS84_RQ
    if mu12 > dist_n + _POLE_EPS or -mu12 > dist_s + _POLE_EPS:
        return math.nan, math.nan

    at_north = (mu12 >= dist_n - _POLE_EPS) and (mu12 != 0.0 or la1 == 90.0)
    at_south = (-mu12 >= dist_s - _POLE_EPS) and (mu12 != 0.0 or la1 == -90.0)
    at_pole_end = at_north or at_south

    if at_north:
        y_mu2, x_mu2 = 1.0, 0.0
        c2_mu2, s2_mu2 = -1.0, 0.0
        lat2 = 90.0
    elif at_south:
        y_mu2, x_mu2 = -1.0, 0.0
        c2_mu2, s2_mu2 = -1.0, 0.0
        lat2 = -90.0
    else:
        s_m = math.sin(mu12)
        c_m = math.cos(mu12)
        y_mu2 = y_mu1 * c_m + x_mu1 * s_m
        x_mu2 = max(x_mu1 * c_m - y_mu1 * s_m, 0.0)
        inv_r = 1.5 - 0.5 * (x_mu2 * x_mu2 + y_mu2 * y_mu2)
        y_mu2 *= inv_r
        x_mu2 *= inv_r
        c2_mu2 = (x_mu2 - y_mu2) * (x_mu2 + y_mu2)
        s2_mu2 = x_mu2 * y_mu2
        if mu12 == 0.0:
            lat2 = la1 + 0.0
        else:
            y_phi2, x_phi2 = _convert_aux_cs(
                pm1, pm2, pm3, pm4, pm5, pm6, y_mu2, x_mu2, c2_mu2, s2_mu2
            )
            lat2 = _atan2d_lat(y_phi2, x_phi2) + 0.0

    if dist == 0.0 or s_azi == 0.0:
        lon2 = _wrap_lon180(lo1)
    elif at_pole_start or at_pole_end:
        lon2 = math.nan
    elif mu12 == 0.0:
        dlon_deg = (dist * s_azi / r_par1) * _RAD2DEG
        lon2 = _add_lon_wrap180(lo1, dlon_deg)
    else:
        xc2 = _convert_aux_cos_cs(cm1, cm2, cm3, cm4, cm5, cm6, y_mu2, x_mu2, c2_mu2, s2_mu2)
        d2 = mu12 * mu12
        if abs(mu12) < 0.05:
            dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (
                1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0))
            )
        else:
            dsinc = (y_mu2 * x_mu1 - y_mu1 * x_mu2) / mu12
        sin_sum = y_mu1 * x_mu2 + x_mu1 * y_mu2
        cos_sum = x_mu1 * x_mu2 - y_mu1 * y_mu2
        x_bar = c2_mu1 + c2_mu2
        dx = -4.0 * sin_sum * dsinc
        d2q_dx = (0.25 * d2) * dx
        z_bar = s2_mu1 + s2_mu2
        dz = 2.0 * cos_sum * dsinc
        d_mc = _dclenshaw_eval6(cm1, cm2, cm3, cm4, cm5, cm6, x_bar, dx, d2q_dx, z_bar, dz)
        chi12 = mu12 * (1.0 + d_mc)
        psi12 = math.asinh((inv_xc1 + 1.0 / xc2) * math.tan(0.5 * chi12))
        dlon_deg = (psi12 * (s_azi / c_azi)) * _RAD2DEG
        lon2 = _add_lon_wrap180(lo1, dlon_deg)
    return lat2, lon2


@numba.njit(fastmath=False, nogil=True, cache=True)
def _dir_elem(la1: float, lo1: float, az: float, dist: float) -> tuple[float, float]:
    if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0 and (az - az) == 0.0 and (dist - dist) == 0.0):
        return math.nan, math.nan
    mp1, mp2, mp3, mp4, mp5, mp6 = _C_MU_PHI
    cm1, cm2, cm3, cm4, cm5, cm6 = _C_CHI_MU
    s_azi, c_azi = _sincosd(az)
    y_phi1, x_phi1 = _sincosd_lat(la1)
    c2_p1 = (x_phi1 - y_phi1) * (x_phi1 + y_phi1)
    s2_p1 = x_phi1 * y_phi1
    y_mu1, x_mu1 = _convert_aux_cs(mp1, mp2, mp3, mp4, mp5, mp6, y_phi1, x_phi1, c2_p1, s2_p1)
    mu12 = (dist * c_azi) / WGS84_RQ
    if abs(mu12) < x_mu1 - 1e-9 and mu12 != 0.0 and dist != 0.0 and s_azi != 0.0:
        pm1, pm2, pm3, pm4, pm5, pm6 = _C_PHI_MU
        s_m = math.sin(mu12)
        c_m = math.cos(mu12)
        y_mu2 = y_mu1 * c_m + x_mu1 * s_m
        x_mu2 = max(x_mu1 * c_m - y_mu1 * s_m, 0.0)
        inv_r = 1.5 - 0.5 * (x_mu2 * x_mu2 + y_mu2 * y_mu2)
        y_mu2 *= inv_r
        x_mu2 *= inv_r
        c2_mu2 = (x_mu2 - y_mu2) * (x_mu2 + y_mu2)
        s2_mu2 = x_mu2 * y_mu2
        y_phi2, x_phi2 = _convert_aux_cs(pm1, pm2, pm3, pm4, pm5, pm6, y_mu2, x_mu2, c2_mu2, s2_mu2)
        lat2 = _atan2d_lat(y_phi2, x_phi2) + 0.0
        c2_mu1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
        s2_mu1 = x_mu1 * y_mu1
        xc1 = _convert_aux_cos_cs(cm1, cm2, cm3, cm4, cm5, cm6, y_mu1, x_mu1, c2_mu1, s2_mu1)
        xc2 = _convert_aux_cos_cs(cm1, cm2, cm3, cm4, cm5, cm6, y_mu2, x_mu2, c2_mu2, s2_mu2)
        d2 = mu12 * mu12
        if abs(mu12) < 0.05:
            dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (
                1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0))
            )
        else:
            dsinc = (y_mu2 * x_mu1 - y_mu1 * x_mu2) / mu12
        sin_sum = y_mu1 * x_mu2 + x_mu1 * y_mu2
        cos_sum = x_mu1 * x_mu2 - y_mu1 * y_mu2
        x_bar = c2_mu1 + c2_mu2
        dx = -4.0 * sin_sum * dsinc
        d2q_dx = (0.25 * d2) * dx
        z_bar = s2_mu1 + s2_mu2
        dz = 2.0 * cos_sum * dsinc
        d_mc = _dclenshaw_eval6(cm1, cm2, cm3, cm4, cm5, cm6, x_bar, dx, d2q_dx, z_bar, dz)
        chi12 = mu12 * (1.0 + d_mc)
        psi12 = math.asinh((1.0 / xc1 + 1.0 / xc2) * math.tan(0.5 * chi12))
        dlon_deg = (psi12 * (s_azi / c_azi)) * _RAD2DEG
        lon2 = _add_lon_wrap180(lo1, dlon_deg)
        return lat2, lon2
    colat_mu = math.atan2(x_mu1, abs(y_mu1))
    if y_mu1 >= 0.0:
        dist_n, dist_s = colat_mu, _PI - colat_mu
    else:
        dist_n, dist_s = _PI - colat_mu, colat_mu
    at_pole_start = x_phi1 == 0.0
    c2_mu1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
    s2_mu1 = x_mu1 * y_mu1
    xc1 = _convert_aux_cos_cs(cm1, cm2, cm3, cm4, cm5, cm6, y_mu1, x_mu1, c2_mu1, s2_mu1)
    inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
    r_par1 = WGS84_A * x_phi1 / math.sqrt(1.0 - WGS84_E2 * y_phi1 * y_phi1) if mu12 == 0.0 else 0.0
    return _dir_from_start(
        la1,
        lo1,
        y_mu1,
        x_mu1,
        dist_n,
        dist_s,
        c2_mu1,
        s2_mu1,
        inv_xc1,
        r_par1,
        at_pole_start,
        s_azi,
        c_azi,
        dist,
    )


# ---------------------------------------------------------------------------
# Exported direct scalar Numba entrypoints (lazy-compiled, native float tuple)
# ---------------------------------------------------------------------------


@numba.njit(fastmath=False, nogil=True, cache=True)
def rhumb_inverse_scalar_numba(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> tuple[float, float]:
    """Direct scalar Numba WGS84 inverse rhumb kernel (`fastmath=False`)."""
    return _inv_elem(np.float64(lat1), np.float64(lon1), np.float64(lat2), np.float64(lon2))


@numba.njit(fastmath=False, nogil=True, cache=True)
def rhumb_direct_scalar_numba(
    lat1: float, lon1: float, azi: float, s12: float
) -> tuple[float, float]:
    """Direct scalar Numba WGS84 direct rhumb kernel (`fastmath=False`)."""
    return _dir_elem(np.float64(lat1), np.float64(lon1), np.float64(azi), np.float64(s12))


@numba.njit(fastmath=False, nogil=True, cache=True)
def rhumb_distance_scalar_numba(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Direct scalar Numba WGS84 rhumb distance kernel (`fastmath=False`)."""
    return _dist_elem(np.float64(lat1), np.float64(lon1), np.float64(lat2), np.float64(lon2))


@numba.njit(fastmath=False, nogil=True, cache=True)
def rhumb_azimuth_scalar_numba(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Direct scalar Numba WGS84 rhumb azimuth kernel (`fastmath=False`)."""
    return _azi_elem(np.float64(lat1), np.float64(lon1), np.float64(lat2), np.float64(lon2))


# ---------------------------------------------------------------------------
# Exported RhumbLine & RhumbPoint Numba kernels (`fastmath=False, cache=True`)
# ---------------------------------------------------------------------------


@numba.njit(fastmath=False, nogil=True, cache=True)
def rhumb_line_pos_scalar_numba(
    s12: float,
    valid: bool,
    lat1: float,
    lat1_canon: float,
    lon1_wrapped: float,
    s_azi: float,
    c_azi: float,
    tan_azi: float,
    y_mu1: float,
    x_mu1: float,
    inv_x_chi1: float,
    cos2mu1: float,
    xymu1: float,
    dist_n: float,
    dist_s: float,
    r_par: float,
    at_pole_start: bool,
    is_meridional: bool,
    is_zonal: bool,
) -> tuple[float, float]:
    """Scalar Numba kernel for `RhumbLine.position_scalar` (`fastmath=False`)."""
    if not valid:
        return math.nan, math.nan
    dist = np.float64(s12)
    if not math.isfinite(dist):
        return math.nan, math.nan
    if dist == 0.0:
        return lat1_canon, lon1_wrapped

    if is_zonal:
        if at_pole_start:
            return lat1_canon, math.nan
        dlon_z = (dist * s_azi / r_par) * _RAD2DEG
        if not math.isfinite(dlon_z):
            return lat1_canon, math.nan
        return lat1_canon, _add_lon_wrap180(lon1_wrapped, dlon_z)

    mu12 = (dist * c_azi) / WGS84_RQ
    if mu12 > dist_n + _POLE_EPS or -mu12 > dist_s + _POLE_EPS:
        return math.nan, math.nan

    if mu12 == 0.0:
        if is_meridional:
            return lat1_canon, lon1_wrapped
        if at_pole_start:
            return lat1_canon, math.nan
        dlon_z = (dist * s_azi / r_par) * _RAD2DEG
        if not math.isfinite(dlon_z):
            return lat1_canon, math.nan
        return lat1_canon, _add_lon_wrap180(lon1_wrapped, dlon_z)

    if mu12 >= dist_n - _POLE_EPS and (mu12 != 0.0 or lat1 == 90.0):
        return 90.0, (lon1_wrapped if is_meridional else math.nan)
    if -mu12 >= dist_s - _POLE_EPS and (mu12 != 0.0 or lat1 == -90.0):
        return -90.0, (lon1_wrapped if is_meridional else math.nan)

    s_m = math.sin(mu12)
    c_m = math.cos(mu12)
    y_mu2 = y_mu1 * c_m + x_mu1 * s_m
    x_mu2 = max(x_mu1 * c_m - y_mu1 * s_m, 0.0)
    inv_r = 1.5 - 0.5 * (x_mu2 * x_mu2 + y_mu2 * y_mu2)
    y_mu2 *= inv_r
    x_mu2 *= inv_r

    c2_mu2 = (x_mu2 - y_mu2) * (x_mu2 + y_mu2)
    s2_mu2 = x_mu2 * y_mu2
    pm1, pm2, pm3, pm4, pm5, pm6 = _C_PHI_MU
    y_phi2, x_phi2 = _convert_aux_cs(pm1, pm2, pm3, pm4, pm5, pm6, y_mu2, x_mu2, c2_mu2, s2_mu2)
    lat2 = _atan2d_lat(y_phi2, x_phi2) + 0.0

    if is_meridional:
        return lat2, lon1_wrapped
    if at_pole_start:
        return lat2, math.nan

    cm1, cm2, cm3, cm4, cm5, cm6 = _C_CHI_MU
    xc2 = _convert_aux_cos_cs(cm1, cm2, cm3, cm4, cm5, cm6, y_mu2, x_mu2, c2_mu2, s2_mu2)
    d2 = mu12 * mu12
    if abs(mu12) < 0.05:
        dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0)))
    else:
        dsinc = (y_mu2 * x_mu1 - y_mu1 * x_mu2) / mu12
    sin_sum = y_mu1 * x_mu2 + x_mu1 * y_mu2
    cos_sum = x_mu1 * x_mu2 - y_mu1 * y_mu2
    x_bar = cos2mu1 + c2_mu2
    dx = -4.0 * sin_sum * dsinc
    d2q_dx = (0.25 * d2) * dx
    z_bar = xymu1 + s2_mu2
    dz = 2.0 * cos_sum * dsinc
    d_mc = _dclenshaw_eval6(cm1, cm2, cm3, cm4, cm5, cm6, x_bar, dx, d2q_dx, z_bar, dz)
    chi12 = mu12 * (1.0 + d_mc)
    psi12 = math.asinh((inv_x_chi1 + 1.0 / xc2) * math.tan(0.5 * chi12))
    dlon_deg = (psi12 * tan_azi) * _RAD2DEG
    if not math.isfinite(dlon_deg):
        return lat2, math.nan
    return lat2, _add_lon_wrap180(lon1_wrapped, dlon_deg)


@numba.njit(fastmath=False, nogil=True, cache=True)
def _rhumb_line_pos_loop_serial(
    s12_arr: NDArray[Any],
    valid: bool,
    lat1: float,
    lat1_canon: float,
    lon1_wrapped: float,
    s_azi: float,
    c_azi: float,
    tan_azi: float,
    y_mu1: float,
    x_mu1: float,
    inv_x_chi1: float,
    cos2mu1: float,
    xymu1: float,
    dist_n: float,
    dist_s: float,
    r_par: float,
    at_pole_start: bool,
    is_meridional: bool,
    is_zonal: bool,
    out_lat2: FloatArray,
    out_lon2: FloatArray,
) -> None:
    n = s12_arr.size
    for i in range(n):
        la2, lo2 = rhumb_line_pos_scalar_numba(
            np.float64(s12_arr[i]),
            valid,
            lat1,
            lat1_canon,
            lon1_wrapped,
            s_azi,
            c_azi,
            tan_azi,
            y_mu1,
            x_mu1,
            inv_x_chi1,
            cos2mu1,
            xymu1,
            dist_n,
            dist_s,
            r_par,
            at_pole_start,
            is_meridional,
            is_zonal,
        )
        out_lat2[i] = la2
        out_lon2[i] = lo2


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _rhumb_line_pos_loop_parallel(
    s12_arr: NDArray[Any],
    valid: bool,
    lat1: float,
    lat1_canon: float,
    lon1_wrapped: float,
    s_azi: float,
    c_azi: float,
    tan_azi: float,
    y_mu1: float,
    x_mu1: float,
    inv_x_chi1: float,
    cos2mu1: float,
    xymu1: float,
    dist_n: float,
    dist_s: float,
    r_par: float,
    at_pole_start: bool,
    is_meridional: bool,
    is_zonal: bool,
    out_lat2: FloatArray,
    out_lon2: FloatArray,
) -> None:
    n = s12_arr.size
    for i in numba.prange(n):
        la2, lo2 = rhumb_line_pos_scalar_numba(
            np.float64(s12_arr[i]),
            valid,
            lat1,
            lat1_canon,
            lon1_wrapped,
            s_azi,
            c_azi,
            tan_azi,
            y_mu1,
            x_mu1,
            inv_x_chi1,
            cos2mu1,
            xymu1,
            dist_n,
            dist_s,
            r_par,
            at_pole_start,
            is_meridional,
            is_zonal,
        )
        out_lat2[i] = la2
        out_lon2[i] = lo2


def rhumb_line_pos_array_numba(
    s12_arr: NDArray[Any],
    valid: bool,
    lat1: float,
    lat1_canon: float,
    lon1_wrapped: float,
    s_azi: float,
    c_azi: float,
    tan_azi: float,
    y_mu1: float,
    x_mu1: float,
    inv_x_chi1: float,
    cos2mu1: float,
    xymu1: float,
    dist_n: float,
    dist_s: float,
    r_par: float,
    at_pole_start: bool,
    is_meridional: bool,
    is_zonal: bool,
    *,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> tuple[FloatArray, FloatArray]:
    """Array Numba kernel for `RhumbLine.position` (arbitrary shape, `float64`/`float32`)."""
    orig_shape = s12_arr.shape
    n = s12_arr.size
    if n == 0:
        empty: FloatArray = np.empty(orig_shape, dtype=np.float64)
        return empty, empty.copy()
    if not valid:
        nans: FloatArray = np.full(orig_shape, math.nan, dtype=np.float64)
        return nans, nans.copy()

    s_1d = _as_1d_nocopy(s12_arr)
    out_lat2: FloatArray = np.empty(n, dtype=np.float64)
    out_lon2: FloatArray = np.empty(n, dtype=np.float64)
    loop = (
        _rhumb_line_pos_loop_parallel
        if _use_parallel(parallel, n, parallel_threshold)
        else _rhumb_line_pos_loop_serial
    )
    loop(
        s_1d,
        valid,
        lat1,
        lat1_canon,
        lon1_wrapped,
        s_azi,
        c_azi,
        tan_azi,
        y_mu1,
        x_mu1,
        inv_x_chi1,
        cos2mu1,
        xymu1,
        dist_n,
        dist_s,
        r_par,
        at_pole_start,
        is_meridional,
        is_zonal,
        out_lat2,
        out_lon2,
    )
    if len(orig_shape) == 1:
        return out_lat2, out_lon2
    return out_lat2.reshape(orig_shape), out_lon2.reshape(orig_shape)


@numba.njit(fastmath=False, nogil=True, cache=True)
def rhumb_point_inverse_numba(
    la1: float,
    lo1: float,
    lon1_in_180: bool,
    rem_lon1: float,
    at_pole1: bool,
    y_phi1: float,
    x_phi1: float,
    inv_x_chi1: float,
    cos2phi1: float,
    xy_phi1: float,
    r_par1: float,
    la2: float,
    lo2: float,
    lon2_in_180: bool,
    rem_lon2: float,
    at_pole2: bool,
    y_phi2: float,
    x_phi2: float,
    inv_x_chi2: float,
    cos2phi2: float,
) -> tuple[float, float]:
    """Scalar Numba kernel for `RhumbPoint.inverse_to` with meridional/polar short-circuits."""
    phi12 = (la2 - la1) * _DEG2RAD

    if lo1 == lo2:
        lam12 = 0.0
    elif lon1_in_180 and lon2_in_180:
        dlon_raw = lo2 - lo1
        if -180.0 < dlon_raw < 180.0:
            lam12 = dlon_raw * _DEG2RAD
        else:
            lam12 = _ang_diff_prereduced(lo1, lo2, -rem_lon1, rem_lon2) * _DEG2RAD
    else:
        lam12 = _ang_diff_prereduced(lo1, lo2, -rem_lon1, rem_lon2) * _DEG2RAD

    if at_pole1 and la1 == la2:
        return _atan2d_wrap360(lam12 + 0.0, 0.0), 0.0

    if phi12 == 0.0:
        if lam12 == 0.0:
            return 0.0, 0.0
        return (90.0 if lam12 > 0.0 else 270.0), (r_par1 * abs(lam12)) + 0.0

    mp1, mp2, mp3, mp4, mp5, mp6 = _C_MU_PHI
    d2 = phi12 * phi12
    if abs(phi12) < 0.05:
        dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0)))
    else:
        dsinc = (y_phi2 * x_phi1 - y_phi1 * x_phi2) / phi12

    sin_sum = y_phi1 * x_phi2 + x_phi1 * y_phi2
    cos_sum = x_phi1 * x_phi2 - y_phi1 * y_phi2
    x_bar = cos2phi1 + cos2phi2
    dx = -4.0 * sin_sum * dsinc
    d2q_dx = (0.25 * d2) * dx
    z_bar = xy_phi1 + x_phi2 * y_phi2
    dz = 2.0 * cos_sum * dsinc

    d_mu = _dclenshaw_eval6(mp1, mp2, mp3, mp4, mp5, mp6, x_bar, dx, d2q_dx, z_bar, dz)
    mu12 = phi12 * (1.0 + d_mu)

    if lam12 == 0.0 or at_pole1 or at_pole2:
        return (0.0 if phi12 > 0.0 else 180.0), (WGS84_RQ * abs(mu12)) + 0.0

    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    d_chi = _dclenshaw_eval6(cp1, cp2, cp3, cp4, cp5, cp6, x_bar, dx, d2q_dx, z_bar, dz)
    chi12 = phi12 * (1.0 + d_chi)
    psi12 = math.asinh((inv_x_chi1 + inv_x_chi2) * math.tan(0.5 * chi12))

    azi = 0.0 if psi12 == 0.0 and lam12 == 0.0 else _atan2d_wrap360(lam12 + 0.0, psi12 + 0.0)

    if abs(phi12) < 1e-100 or psi12 == 0.0:
        s12 = r_par1 * abs(lam12)
    elif math.isinf(psi12):
        s12 = WGS84_RQ * abs(mu12)
    elif abs(psi12) < 1e100:
        s12 = WGS84_RQ * math.sqrt(lam12 * lam12 + psi12 * psi12) * abs(mu12 / psi12)
    else:
        s12 = WGS84_RQ * math.hypot(lam12, psi12) * abs(mu12 / psi12)
    return azi, s12 + 0.0


@numba.njit(fastmath=False, nogil=True, cache=True)
def rhumb_point_distance_numba(
    la1: float,
    lo1: float,
    lon1_in_180: bool,
    rem_lon1: float,
    at_pole1: bool,
    y_phi1: float,
    x_phi1: float,
    inv_x_chi1: float,
    cos2phi1: float,
    xy_phi1: float,
    r_par1: float,
    la2: float,
    lo2: float,
    lon2_in_180: bool,
    rem_lon2: float,
    at_pole2: bool,
    y_phi2: float,
    x_phi2: float,
    inv_x_chi2: float,
    cos2phi2: float,
) -> float:
    """Scalar Numba kernel for `RhumbPoint.distance_to` with meridional/polar short-circuits."""
    phi12 = (la2 - la1) * _DEG2RAD
    if at_pole1 and la1 == la2:
        return 0.0

    if lo1 == lo2:
        lam12 = 0.0
    elif lon1_in_180 and lon2_in_180:
        dlon_raw = lo2 - lo1
        if -180.0 < dlon_raw < 180.0:
            lam12 = dlon_raw * _DEG2RAD
        else:
            lam12 = _ang_diff_prereduced(lo1, lo2, -rem_lon1, rem_lon2) * _DEG2RAD
    else:
        lam12 = _ang_diff_prereduced(lo1, lo2, -rem_lon1, rem_lon2) * _DEG2RAD

    if phi12 == 0.0:
        return (r_par1 * abs(lam12)) + 0.0

    mp1, mp2, mp3, mp4, mp5, mp6 = _C_MU_PHI
    d2 = phi12 * phi12
    if abs(phi12) < 0.05:
        dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0)))
    else:
        dsinc = (y_phi2 * x_phi1 - y_phi1 * x_phi2) / phi12

    sin_sum = y_phi1 * x_phi2 + x_phi1 * y_phi2
    cos_sum = x_phi1 * x_phi2 - y_phi1 * y_phi2
    x_bar = cos2phi1 + cos2phi2
    dx = -4.0 * sin_sum * dsinc
    d2q_dx = (0.25 * d2) * dx
    z_bar = xy_phi1 + x_phi2 * y_phi2
    dz = 2.0 * cos_sum * dsinc

    d_mu = _dclenshaw_eval6(mp1, mp2, mp3, mp4, mp5, mp6, x_bar, dx, d2q_dx, z_bar, dz)
    mu12 = phi12 * (1.0 + d_mu)

    if lam12 == 0.0 or at_pole1 or at_pole2:
        return (WGS84_RQ * abs(mu12)) + 0.0

    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    d_chi = _dclenshaw_eval6(cp1, cp2, cp3, cp4, cp5, cp6, x_bar, dx, d2q_dx, z_bar, dz)
    chi12 = phi12 * (1.0 + d_chi)
    psi12 = math.asinh((inv_x_chi1 + inv_x_chi2) * math.tan(0.5 * chi12))

    if abs(phi12) < 1e-100 or psi12 == 0.0:
        return (r_par1 * abs(lam12)) + 0.0
    if math.isinf(psi12):
        return (WGS84_RQ * abs(mu12)) + 0.0
    if abs(psi12) < 1e100:
        return (WGS84_RQ * math.sqrt(lam12 * lam12 + psi12 * psi12) * abs(mu12 / psi12)) + 0.0
    return (WGS84_RQ * math.hypot(lam12, psi12) * abs(mu12 / psi12)) + 0.0


# ---------------------------------------------------------------------------
# Packed-state RhumbLine (17-float) & RhumbPoint (11-float) Numba kernels
# ---------------------------------------------------------------------------


@numba.njit(fastmath=False, nogil=True, cache=True)
def rhumb_line_pos_packed_numba(s12: float, state: FloatArray) -> tuple[float, float]:
    """Scalar Numba kernel for `RhumbLine.position_scalar` over packed 17-float state."""
    lat1_canon = state[1]
    if not math.isfinite(lat1_canon):
        return math.nan, math.nan
    dist = np.float64(s12)
    if not math.isfinite(dist):
        return math.nan, math.nan
    lon1_wrapped = state[2]
    if dist == 0.0:
        return lat1_canon, lon1_wrapped

    at_pole_start = state[14] != 0.0
    is_meridional = state[15] != 0.0
    is_zonal = state[16] != 0.0
    s_azi = state[3]
    r_par = state[13]

    if is_zonal:
        if at_pole_start:
            return lat1_canon, math.nan
        dlon_z = (dist * s_azi / r_par) * _RAD2DEG
        if not math.isfinite(dlon_z):
            return lat1_canon, math.nan
        return lat1_canon, _add_lon_wrap180(lon1_wrapped, dlon_z)

    c_azi = state[4]
    dist_n = state[11]
    dist_s = state[12]
    mu12 = (dist * c_azi) / WGS84_RQ
    if mu12 > dist_n + _POLE_EPS or -mu12 > dist_s + _POLE_EPS:
        return math.nan, math.nan

    if mu12 == 0.0:
        if is_meridional:
            return lat1_canon, lon1_wrapped
        if at_pole_start:
            return lat1_canon, math.nan
        dlon_z = (dist * s_azi / r_par) * _RAD2DEG
        if not math.isfinite(dlon_z):
            return lat1_canon, math.nan
        return lat1_canon, _add_lon_wrap180(lon1_wrapped, dlon_z)

    lat1 = state[0]
    if mu12 >= dist_n - _POLE_EPS and (mu12 != 0.0 or lat1 == 90.0):
        return 90.0, (lon1_wrapped if is_meridional else math.nan)
    if -mu12 >= dist_s - _POLE_EPS and (mu12 != 0.0 or lat1 == -90.0):
        return -90.0, (lon1_wrapped if is_meridional else math.nan)

    y_mu1 = state[6]
    x_mu1 = state[7]
    s_m = math.sin(mu12)
    c_m = math.cos(mu12)
    y_mu2 = y_mu1 * c_m + x_mu1 * s_m
    x_mu2 = max(x_mu1 * c_m - y_mu1 * s_m, 0.0)
    inv_r = 1.5 - 0.5 * (x_mu2 * x_mu2 + y_mu2 * y_mu2)
    y_mu2 *= inv_r
    x_mu2 *= inv_r

    c2_mu2 = (x_mu2 - y_mu2) * (x_mu2 + y_mu2)
    s2_mu2 = x_mu2 * y_mu2
    pm1, pm2, pm3, pm4, pm5, pm6 = _C_PHI_MU
    y_phi2, x_phi2 = _convert_aux_cs(pm1, pm2, pm3, pm4, pm5, pm6, y_mu2, x_mu2, c2_mu2, s2_mu2)
    lat2 = _atan2d_lat(y_phi2, x_phi2) + 0.0

    if is_meridional:
        return lat2, lon1_wrapped
    if at_pole_start:
        return lat2, math.nan

    cm1, cm2, cm3, cm4, cm5, cm6 = _C_CHI_MU
    xc2 = _convert_aux_cos_cs(cm1, cm2, cm3, cm4, cm5, cm6, y_mu2, x_mu2, c2_mu2, s2_mu2)
    d2 = mu12 * mu12
    if abs(mu12) < 0.05:
        dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0)))
    else:
        dsinc = (y_mu2 * x_mu1 - y_mu1 * x_mu2) / mu12
    sin_sum = y_mu1 * x_mu2 + x_mu1 * y_mu2
    cos_sum = x_mu1 * x_mu2 - y_mu1 * y_mu2
    x_bar = state[9] + c2_mu2
    dx = -4.0 * sin_sum * dsinc
    d2q_dx = (0.25 * d2) * dx
    z_bar = state[10] + s2_mu2
    dz = 2.0 * cos_sum * dsinc
    d_mc = _dclenshaw_eval6(cm1, cm2, cm3, cm4, cm5, cm6, x_bar, dx, d2q_dx, z_bar, dz)
    chi12 = mu12 * (1.0 + d_mc)
    psi12 = math.asinh((state[8] + 1.0 / xc2) * math.tan(0.5 * chi12))
    dlon_deg = (psi12 * state[5]) * _RAD2DEG
    if not math.isfinite(dlon_deg):
        return lat2, math.nan
    return lat2, _add_lon_wrap180(lon1_wrapped, dlon_deg)


@numba.njit(fastmath=False, nogil=True, cache=True)
def _rhumb_line_pos_packed_alloc_serial(
    s12_arr: NDArray[Any], state: FloatArray
) -> tuple[FloatArray, FloatArray]:
    n = s12_arr.size
    out_lat2 = np.empty(n, dtype=np.float64)
    out_lon2 = np.empty(n, dtype=np.float64)
    for i in range(n):
        la2, lo2 = rhumb_line_pos_packed_numba(np.float64(s12_arr[i]), state)
        out_lat2[i] = la2
        out_lon2[i] = lo2
    return out_lat2, out_lon2


@numba.njit(fastmath=False, nogil=True, cache=True)
def _rhumb_line_pos_packed_loop_serial(
    s12_arr: NDArray[Any],
    state: FloatArray,
    out_lat2: FloatArray,
    out_lon2: FloatArray,
) -> None:
    n = s12_arr.size
    for i in range(n):
        la2, lo2 = rhumb_line_pos_packed_numba(np.float64(s12_arr[i]), state)
        out_lat2[i] = la2
        out_lon2[i] = lo2


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _rhumb_line_pos_packed_loop_parallel(
    s12_arr: NDArray[Any],
    state: FloatArray,
    out_lat2: FloatArray,
    out_lon2: FloatArray,
) -> None:
    n = s12_arr.size
    for i in numba.prange(n):
        la2, lo2 = rhumb_line_pos_packed_numba(np.float64(s12_arr[i]), state)
        out_lat2[i] = la2
        out_lon2[i] = lo2


def rhumb_line_pos_array_packed_numba(
    s12_arr: NDArray[Any],
    state: FloatArray,
    *,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> tuple[FloatArray, FloatArray]:
    """Array Numba kernel for `RhumbLine.position` over packed 17-float state."""
    orig_shape = s12_arr.shape
    n = s12_arr.size
    if n == 0:
        empty: FloatArray = np.empty(orig_shape, dtype=np.float64)
        return empty, empty.copy()
    if not math.isfinite(float(state[1])):
        nans: FloatArray = np.full(orig_shape, math.nan, dtype=np.float64)
        return nans, nans.copy()

    use_par = _use_parallel(parallel, n, parallel_threshold)
    if (
        not use_par
        and s12_arr.ndim == 1
        and s12_arr.flags.c_contiguous
        and (s12_arr.dtype == _FLOAT64_DTYPE or s12_arr.dtype == _FLOAT32_DTYPE)
    ):
        res_1d: tuple[FloatArray, FloatArray] = _rhumb_line_pos_packed_alloc_serial(s12_arr, state)
        return res_1d

    s_1d = _as_1d_nocopy(s12_arr)
    out_lat2: FloatArray = np.empty(n, dtype=np.float64)
    out_lon2: FloatArray = np.empty(n, dtype=np.float64)
    loop = _rhumb_line_pos_packed_loop_parallel if use_par else _rhumb_line_pos_packed_loop_serial
    loop(s_1d, state, out_lat2, out_lon2)
    if len(orig_shape) == 1:
        return out_lat2, out_lon2
    return out_lat2.reshape(orig_shape), out_lon2.reshape(orig_shape)


@numba.njit(fastmath=False, nogil=True, cache=True)
def rhumb_point_inverse_packed_numba(s1: FloatArray, s2: FloatArray) -> tuple[float, float]:
    """Scalar Numba kernel for `RhumbPoint.inverse_to` over packed 11-float states."""
    rem_lon1 = s1[3]
    rem_lon2 = s2[3]
    if math.isnan(rem_lon1) or math.isnan(rem_lon2):
        return math.nan, math.nan
    la1 = s1[0]
    lo1 = s1[1]
    la2 = s2[0]
    lo2 = s2[1]
    phi12 = (la2 - la1) * _DEG2RAD

    if lo1 == lo2:
        lam12 = 0.0
    elif s1[2] != 0.0 and s2[2] != 0.0:
        dlon_raw = lo2 - lo1
        if -180.0 < dlon_raw < 180.0:
            lam12 = dlon_raw * _DEG2RAD
        else:
            lam12 = _ang_diff_prereduced(lo1, lo2, -rem_lon1, rem_lon2) * _DEG2RAD
    else:
        lam12 = _ang_diff_prereduced(lo1, lo2, -rem_lon1, rem_lon2) * _DEG2RAD

    at_pole1 = s1[4] != 0.0
    if at_pole1 and la1 == la2:
        return _atan2d_wrap360(lam12 + 0.0, 0.0), 0.0

    r_par1 = s1[10]
    if phi12 == 0.0:
        if lam12 == 0.0:
            return 0.0, 0.0
        return (90.0 if lam12 > 0.0 else 270.0), (r_par1 * abs(lam12)) + 0.0

    y_phi1 = s1[5]
    x_phi1 = s1[6]
    y_phi2 = s2[5]
    x_phi2 = s2[6]
    mp1, mp2, mp3, mp4, mp5, mp6 = _C_MU_PHI
    d2 = phi12 * phi12
    if abs(phi12) < 0.05:
        dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0)))
    else:
        dsinc = (y_phi2 * x_phi1 - y_phi1 * x_phi2) / phi12

    sin_sum = y_phi1 * x_phi2 + x_phi1 * y_phi2
    cos_sum = x_phi1 * x_phi2 - y_phi1 * y_phi2
    x_bar = s1[8] + s2[8]
    dx = -4.0 * sin_sum * dsinc
    d2q_dx = (0.25 * d2) * dx
    z_bar = s1[9] + s2[9]
    dz = 2.0 * cos_sum * dsinc

    d_mu = _dclenshaw_eval6(mp1, mp2, mp3, mp4, mp5, mp6, x_bar, dx, d2q_dx, z_bar, dz)
    mu12 = phi12 * (1.0 + d_mu)

    if lam12 == 0.0 or at_pole1 or s2[4] != 0.0:
        return (0.0 if phi12 > 0.0 else 180.0), (WGS84_RQ * abs(mu12)) + 0.0

    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    d_chi = _dclenshaw_eval6(cp1, cp2, cp3, cp4, cp5, cp6, x_bar, dx, d2q_dx, z_bar, dz)
    chi12 = phi12 * (1.0 + d_chi)
    psi12 = math.asinh((s1[7] + s2[7]) * math.tan(0.5 * chi12))

    azi = 0.0 if psi12 == 0.0 and lam12 == 0.0 else _atan2d_wrap360(lam12 + 0.0, psi12 + 0.0)

    if abs(phi12) < 1e-100 or psi12 == 0.0:
        s12 = r_par1 * abs(lam12)
    elif math.isinf(psi12):
        s12 = WGS84_RQ * abs(mu12)
    elif abs(psi12) < 1e100:
        s12 = WGS84_RQ * math.sqrt(lam12 * lam12 + psi12 * psi12) * abs(mu12 / psi12)
    else:
        s12 = WGS84_RQ * math.hypot(lam12, psi12) * abs(mu12 / psi12)
    return azi, s12 + 0.0


@numba.njit(fastmath=False, nogil=True, cache=True)
def rhumb_point_distance_packed_numba(s1: FloatArray, s2: FloatArray) -> float:
    """Scalar Numba kernel for `RhumbPoint.distance_to` over packed 11-float states."""
    rem_lon1 = s1[3]
    rem_lon2 = s2[3]
    if math.isnan(rem_lon1) or math.isnan(rem_lon2):
        return math.nan
    la1 = s1[0]
    la2 = s2[0]
    at_pole1 = s1[4] != 0.0
    if at_pole1 and la1 == la2:
        return 0.0
    lo1 = s1[1]
    lo2 = s2[1]
    phi12 = (la2 - la1) * _DEG2RAD

    if lo1 == lo2:
        lam12 = 0.0
    elif s1[2] != 0.0 and s2[2] != 0.0:
        dlon_raw = lo2 - lo1
        if -180.0 < dlon_raw < 180.0:
            lam12 = dlon_raw * _DEG2RAD
        else:
            lam12 = _ang_diff_prereduced(lo1, lo2, -rem_lon1, rem_lon2) * _DEG2RAD
    else:
        lam12 = _ang_diff_prereduced(lo1, lo2, -rem_lon1, rem_lon2) * _DEG2RAD

    r_par1 = s1[10]
    if phi12 == 0.0:
        return (r_par1 * abs(lam12)) + 0.0

    y_phi1 = s1[5]
    x_phi1 = s1[6]
    y_phi2 = s2[5]
    x_phi2 = s2[6]
    mp1, mp2, mp3, mp4, mp5, mp6 = _C_MU_PHI
    d2 = phi12 * phi12
    if abs(phi12) < 0.05:
        dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0)))
    else:
        dsinc = (y_phi2 * x_phi1 - y_phi1 * x_phi2) / phi12

    sin_sum = y_phi1 * x_phi2 + x_phi1 * y_phi2
    cos_sum = x_phi1 * x_phi2 - y_phi1 * y_phi2
    x_bar = s1[8] + s2[8]
    dx = -4.0 * sin_sum * dsinc
    d2q_dx = (0.25 * d2) * dx
    z_bar = s1[9] + s2[9]
    dz = 2.0 * cos_sum * dsinc

    d_mu = _dclenshaw_eval6(mp1, mp2, mp3, mp4, mp5, mp6, x_bar, dx, d2q_dx, z_bar, dz)
    mu12 = phi12 * (1.0 + d_mu)

    if lam12 == 0.0 or at_pole1 or s2[4] != 0.0:
        return (WGS84_RQ * abs(mu12)) + 0.0

    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    d_chi = _dclenshaw_eval6(cp1, cp2, cp3, cp4, cp5, cp6, x_bar, dx, d2q_dx, z_bar, dz)
    chi12 = phi12 * (1.0 + d_chi)
    psi12 = math.asinh((s1[7] + s2[7]) * math.tan(0.5 * chi12))

    if abs(phi12) < 1e-100 or psi12 == 0.0:
        return (r_par1 * abs(lam12)) + 0.0
    if math.isinf(psi12):
        return (WGS84_RQ * abs(mu12)) + 0.0
    if abs(psi12) < 1e100:
        return (WGS84_RQ * math.sqrt(lam12 * lam12 + psi12 * psi12) * abs(mu12 / psi12)) + 0.0
    return (WGS84_RQ * math.hypot(lam12, psi12) * abs(mu12 / psi12)) + 0.0


# ---------------------------------------------------------------------------
# AVX2 Micro-Tiled (`TILE=128`) Pure-Math Helpers (`fastmath=False`, `0 ULP`)
# ---------------------------------------------------------------------------
# Using `error_model="numpy"` (IEEE-754 division without Python ZeroDivisionError
# early exits) lets LLVM auto-vectorize the 4x 6th-order Clenshaw evaluations and
# sqrt/div finalizer into 4-wide AVX2 (`vaddpd`/`vmulpd`/`vdivpd`/`vsqrtpd`)
# while keeping `fastmath=False` (0 FMA contraction, 0 ULP bit-exact parity).


@numba.njit(fastmath=False, error_model="numpy", nogil=True, cache=True)
def _tile_clenshaw_avx2(
    y1: FloatArray,
    x1: FloatArray,
    y2: FloatArray,
    x2: FloatArray,
    phi12: FloatArray,
    out_invsum: FloatArray,
    out_mu12: FloatArray,
    out_half_chi12: FloatArray,
    m: int,
) -> None:
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    mp1, mp2, mp3, mp4, mp5, mp6 = _C_MU_PHI
    cp4m6 = cp4 - cp6
    mp4m6 = mp4 - mp6
    for k in range(m):
        yk1 = y1[k]
        xk1 = x1[k]
        yk2 = y2[k]
        xk2 = x2[k]
        p = phi12[k]
        c2_1 = (xk1 - yk1) * (xk1 + yk1)
        s2_1 = xk1 * yk1
        c2_2 = (xk2 - yk2) * (xk2 + yk2)
        s2_2 = xk2 * yk2

        u1 = 2.0 * c2_1
        t5 = u1 * cp6 + cp5
        t4 = u1 * t5 + cp4m6
        t3 = u1 * t4 - t5 + cp3
        t2 = u1 * t3 - t4 + cp2
        t1 = u1 * t2 - t3 + cp1
        de1 = (2.0 * s2_1) * t1
        de1_2 = de1 * de1
        sd1 = de1 * (1.0 - de1_2 * (1.0 / 6.0 - de1_2 * (1.0 / 120.0)))
        cd1 = 1.0 - de1_2 * (0.5 - de1_2 * (1.0 / 24.0))
        xc1 = xk1 * cd1 - yk1 * sd1

        u2 = 2.0 * c2_2
        t5 = u2 * cp6 + cp5
        t4 = u2 * t5 + cp4m6
        t3 = u2 * t4 - t5 + cp3
        t2 = u2 * t3 - t4 + cp2
        t1 = u2 * t2 - t3 + cp1
        de2 = (2.0 * s2_2) * t1
        de2_2 = de2 * de2
        sd2 = de2 * (1.0 - de2_2 * (1.0 / 6.0 - de2_2 * (1.0 / 120.0)))
        cd2 = 1.0 - de2_2 * (0.5 - de2_2 * (1.0 / 24.0))
        xc2 = xk2 * cd2 - yk2 * sd2

        out_invsum[k] = 1.0 / xc1 + 1.0 / xc2

        d2 = p * p
        dsinc_sm = 1.0 - (d2 * (1.0 / 6.0)) * (
            1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0))
        )
        dsinc_lg = (yk2 * xk1 - yk1 * xk2) / p
        dsinc = dsinc_sm if abs(p) < 0.05 else dsinc_lg

        sin_sum = yk1 * xk2 + xk1 * yk2
        cos_sum = xk1 * xk2 - yk1 * yk2
        x_bar = c2_1 + c2_2
        dx = -4.0 * sin_sum * dsinc
        d2q_dx = (0.25 * d2) * dx
        z_bar = s2_1 + s2_2
        dz = 2.0 * cos_sum * dsinc

        b5 = mp5 + x_bar * mp6
        db5 = dx * mp6
        b4 = mp4m6 + x_bar * b5 + d2q_dx * db5
        db4 = x_bar * db5 + dx * b5
        b3 = mp3 + x_bar * b4 + d2q_dx * db4 - b5
        db3 = x_bar * db4 + dx * b4 - db5
        b2 = mp2 + x_bar * b3 + d2q_dx * db3 - b4
        db2 = x_bar * db3 + dx * b3 - db4
        b1 = mp1 + x_bar * b2 + d2q_dx * db2 - b3
        db1 = x_bar * db2 + dx * b2 - db3
        out_mu12[k] = p * (1.0 + (z_bar * db1 + dz * b1))

        b5 = cp5 + x_bar * cp6
        db5 = dx * cp6
        b4 = cp4m6 + x_bar * b5 + d2q_dx * db5
        db4 = x_bar * db5 + dx * b5
        b3 = cp3 + x_bar * b4 + d2q_dx * db4 - b5
        db3 = x_bar * db4 + dx * b4 - db5
        b2 = cp2 + x_bar * b3 + d2q_dx * db3 - b4
        db2 = x_bar * db3 + dx * b3 - db4
        b1 = cp1 + x_bar * b2 + d2q_dx * db2 - b3
        db1 = x_bar * db2 + dx * b2 - db3
        out_half_chi12[k] = 0.5 * (p * (1.0 + (z_bar * db1 + dz * b1)))


@numba.njit(fastmath=False, error_model="numpy", nogil=True, cache=True)
def _tile_dist_fin_avx2(
    tlam: FloatArray,
    tpsi: FloatArray,
    tmu: FloatArray,
    out_tile: FloatArray,
    m: int,
) -> None:
    for k in range(m):
        lam = tlam[k]
        psi = tpsi[k]
        out_tile[k] = (WGS84_RQ * math.sqrt(lam * lam + psi * psi) * abs(tmu[k] / psi)) + 0.0


@numba.njit(fastmath=False, error_model="numpy", nogil=True, cache=True)
def _inv_mt_range(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    out_azi: FloatArray,
    out_s12: FloatArray,
    lo: int,
    hi: int,
) -> None:
    tile = 128
    ty1 = np.empty(tile, dtype=np.float64)
    tx1 = np.empty(tile, dtype=np.float64)
    ty2 = np.empty(tile, dtype=np.float64)
    tx2 = np.empty(tile, dtype=np.float64)
    tphi = np.empty(tile, dtype=np.float64)
    tlam = np.empty(tile, dtype=np.float64)
    tinv = np.empty(tile, dtype=np.float64)
    tmu = np.empty(tile, dtype=np.float64)
    thchi = np.empty(tile, dtype=np.float64)
    tpsi = np.empty(tile, dtype=np.float64)
    ts12 = np.empty(tile, dtype=np.float64)
    tfast = np.empty(tile, dtype=np.uint8)

    for base in range(lo, hi, tile):
        m = min(tile, hi - base)
        n_fast = 0
        for k in range(m):
            idx = base + k
            la1 = np.float64(lat1[idx])
            lo1 = np.float64(lon1[idx])
            la2 = np.float64(lat2[idx])
            lo2 = np.float64(lon2[idx])
            dl = lo2 - lo1
            if (
                -90.0 < la1 < 90.0
                and -90.0 < la2 < 90.0
                and -180.0 <= lo1 <= 180.0
                and -180.0 <= lo2 <= 180.0
                and la1 != la2
                and lo1 != lo2
                and -180.0 < dl < 180.0
            ):
                y1, x1 = _sincosd_lat(la1)
                y2, x2 = _sincosd_lat(la2)
                ty1[k] = y1
                tx1[k] = x1
                ty2[k] = y2
                tx2[k] = x2
                tphi[k] = (la2 - la1) * _DEG2RAD
                tlam[k] = dl * _DEG2RAD
                tfast[k] = 1
                n_fast += 1
            else:
                ty1[k] = 0.0
                tx1[k] = 1.0
                ty2[k] = 0.5
                tx2[k] = 0.8660254037844386
                tphi[k] = 0.5
                tlam[k] = 0.5
                tfast[k] = 0

        if n_fast == 0:
            for k in range(m):
                idx = base + k
                az, s = _inv_elem(
                    np.float64(lat1[idx]),
                    np.float64(lon1[idx]),
                    np.float64(lat2[idx]),
                    np.float64(lon2[idx]),
                )
                out_azi[idx] = az
                out_s12[idx] = s
            continue

        _tile_clenshaw_avx2(ty1, tx1, ty2, tx2, tphi, tinv, tmu, thchi, m)

        has_slow = 1 if n_fast < m else 0
        for k in range(m):
            psi = math.asinh(tinv[k] * math.tan(thchi[k]))
            tpsi[k] = psi
            if tfast[k] == 1 and (
                abs(tphi[k]) < 1e-100 or psi == 0.0 or math.isinf(psi) or abs(psi) >= 1e100
            ):
                tfast[k] = 0
                has_slow = 1

        _tile_dist_fin_avx2(tlam, tpsi, tmu, ts12, m)

        if has_slow == 0:
            for k in range(m):
                idx = base + k
                out_azi[idx] = _atan2d_wrap360(tlam[k] + 0.0, tpsi[k] + 0.0)
                out_s12[idx] = ts12[k]
        else:
            for k in range(m):
                idx = base + k
                if tfast[k] == 1:
                    out_azi[idx] = _atan2d_wrap360(tlam[k] + 0.0, tpsi[k] + 0.0)
                    out_s12[idx] = ts12[k]
                else:
                    az, s = _inv_elem(
                        np.float64(lat1[idx]),
                        np.float64(lon1[idx]),
                        np.float64(lat2[idx]),
                        np.float64(lon2[idx]),
                    )
                    out_azi[idx] = az
                    out_s12[idx] = s


@numba.njit(fastmath=False, error_model="numpy", nogil=True, cache=True)
def _dist_mt_range(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    out_s12: FloatArray,
    lo: int,
    hi: int,
) -> None:
    tile = 128
    ty1 = np.empty(tile, dtype=np.float64)
    tx1 = np.empty(tile, dtype=np.float64)
    ty2 = np.empty(tile, dtype=np.float64)
    tx2 = np.empty(tile, dtype=np.float64)
    tphi = np.empty(tile, dtype=np.float64)
    tlam = np.empty(tile, dtype=np.float64)
    tinv = np.empty(tile, dtype=np.float64)
    tmu = np.empty(tile, dtype=np.float64)
    thchi = np.empty(tile, dtype=np.float64)
    tpsi = np.empty(tile, dtype=np.float64)
    ts12 = np.empty(tile, dtype=np.float64)
    tfast = np.empty(tile, dtype=np.uint8)

    for base in range(lo, hi, tile):
        m = min(tile, hi - base)
        n_fast = 0
        for k in range(m):
            idx = base + k
            la1 = np.float64(lat1[idx])
            lo1 = np.float64(lon1[idx])
            la2 = np.float64(lat2[idx])
            lo2 = np.float64(lon2[idx])
            dl = lo2 - lo1
            if (
                -90.0 < la1 < 90.0
                and -90.0 < la2 < 90.0
                and -180.0 <= lo1 <= 180.0
                and -180.0 <= lo2 <= 180.0
                and la1 != la2
                and lo1 != lo2
                and -180.0 < dl < 180.0
            ):
                y1, x1 = _sincosd_lat(la1)
                y2, x2 = _sincosd_lat(la2)
                ty1[k] = y1
                tx1[k] = x1
                ty2[k] = y2
                tx2[k] = x2
                tphi[k] = (la2 - la1) * _DEG2RAD
                tlam[k] = dl * _DEG2RAD
                tfast[k] = 1
                n_fast += 1
            else:
                ty1[k] = 0.0
                tx1[k] = 1.0
                ty2[k] = 0.5
                tx2[k] = 0.8660254037844386
                tphi[k] = 0.5
                tlam[k] = 0.5
                tfast[k] = 0

        if n_fast == 0:
            for k in range(m):
                idx = base + k
                out_s12[idx] = _dist_elem(
                    np.float64(lat1[idx]),
                    np.float64(lon1[idx]),
                    np.float64(lat2[idx]),
                    np.float64(lon2[idx]),
                )
            continue

        _tile_clenshaw_avx2(ty1, tx1, ty2, tx2, tphi, tinv, tmu, thchi, m)

        has_slow = 1 if n_fast < m else 0
        for k in range(m):
            psi = math.asinh(tinv[k] * math.tan(thchi[k]))
            tpsi[k] = psi
            if tfast[k] == 1 and (
                abs(tphi[k]) < 1e-100 or psi == 0.0 or math.isinf(psi) or abs(psi) >= 1e100
            ):
                tfast[k] = 0
                has_slow = 1

        _tile_dist_fin_avx2(tlam, tpsi, tmu, ts12, m)

        if has_slow == 0:
            for k in range(m):
                out_s12[base + k] = ts12[k]
        else:
            for k in range(m):
                idx = base + k
                if tfast[k] == 1:
                    out_s12[idx] = ts12[k]
                else:
                    out_s12[idx] = _dist_elem(
                        np.float64(lat1[idx]),
                        np.float64(lon1[idx]),
                        np.float64(lat2[idx]),
                        np.float64(lon2[idx]),
                    )


# ---------------------------------------------------------------------------
# General 1-D Numba loops (serial & parallel, zero-copy float32/strided safe)
# ---------------------------------------------------------------------------


@numba.njit(fastmath=False, nogil=True, cache=True)
def _inv_1d_alloc_serial(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
) -> tuple[FloatArray, FloatArray]:
    n = lat1.size
    out_azi = np.empty(n, dtype=np.float64)
    out_s12 = np.empty(n, dtype=np.float64)
    if n < 32:
        for i in range(n):
            az, s = _inv_elem(
                np.float64(lat1[i]), np.float64(lon1[i]), np.float64(lat2[i]), np.float64(lon2[i])
            )
            out_azi[i] = az
            out_s12[i] = s
    else:
        _inv_mt_range(lat1, lon1, lat2, lon2, out_azi, out_s12, 0, n)
    return out_azi, out_s12


@numba.njit(fastmath=False, nogil=True, cache=True)
def _dir_1d_alloc_serial(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    azi: NDArray[Any],
    s12: NDArray[Any],
) -> tuple[FloatArray, FloatArray]:
    n = lat1.size
    out_lat2 = np.empty(n, dtype=np.float64)
    out_lon2 = np.empty(n, dtype=np.float64)
    for i in range(n):
        la2, lo2 = _dir_elem(
            np.float64(lat1[i]), np.float64(lon1[i]), np.float64(azi[i]), np.float64(s12[i])
        )
        out_lat2[i] = la2
        out_lon2[i] = lo2
    return out_lat2, out_lon2


@numba.njit(fastmath=False, nogil=True, cache=True)
def _dist_1d_alloc_serial(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
) -> FloatArray:
    n = lat1.size
    out_s12 = np.empty(n, dtype=np.float64)
    if n < 32:
        for i in range(n):
            out_s12[i] = _dist_elem(
                np.float64(lat1[i]), np.float64(lon1[i]), np.float64(lat2[i]), np.float64(lon2[i])
            )
    else:
        _dist_mt_range(lat1, lon1, lat2, lon2, out_s12, 0, n)
    return out_s12


@numba.njit(fastmath=False, nogil=True, cache=True)
def _azi_1d_alloc_serial(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
) -> FloatArray:
    n = lat1.size
    out_azi = np.empty(n, dtype=np.float64)
    for i in range(n):
        out_azi[i] = _azi_elem(
            np.float64(lat1[i]), np.float64(lon1[i]), np.float64(lat2[i]), np.float64(lon2[i])
        )
    return out_azi


@numba.njit(fastmath=False, nogil=True, cache=True)
def _rhumb_inverse_loop(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    out_azi: FloatArray,
    out_s12: FloatArray,
) -> None:
    n = lat1.size
    if n < 32:
        for i in range(n):
            az, s = _inv_elem(
                np.float64(lat1[i]), np.float64(lon1[i]), np.float64(lat2[i]), np.float64(lon2[i])
            )
            out_azi[i] = az
            out_s12[i] = s
    else:
        _inv_mt_range(lat1, lon1, lat2, lon2, out_azi, out_s12, 0, n)


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _rhumb_inverse_loop_parallel(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    out_azi: FloatArray,
    out_s12: FloatArray,
) -> None:
    n = lat1.size
    if n < 256:
        for i in range(n):
            az, s = _inv_elem(
                np.float64(lat1[i]), np.float64(lon1[i]), np.float64(lat2[i]), np.float64(lon2[i])
            )
            out_azi[i] = az
            out_s12[i] = s
        return
    chunk = ((n // 64) + 127) & ~127
    if chunk < 128:
        chunk = 128
    elif chunk > 2048:
        chunk = 2048
    n_chunks = (n + chunk - 1) // chunk
    for c in numba.prange(n_chunks):
        lo = c * chunk
        hi = lo + chunk
        if hi > n:
            hi = n
        _inv_mt_range(lat1, lon1, lat2, lon2, out_azi, out_s12, lo, hi)


@numba.njit(fastmath=False, nogil=True, cache=True)
def _rhumb_direct_loop(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    azi: NDArray[Any],
    s12: NDArray[Any],
    out_lat2: FloatArray,
    out_lon2: FloatArray,
) -> None:
    n = lat1.size
    for i in range(n):
        la2, lo2 = _dir_elem(
            np.float64(lat1[i]), np.float64(lon1[i]), np.float64(azi[i]), np.float64(s12[i])
        )
        out_lat2[i] = la2
        out_lon2[i] = lo2


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _rhumb_direct_loop_parallel(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    azi: NDArray[Any],
    s12: NDArray[Any],
    out_lat2: FloatArray,
    out_lon2: FloatArray,
) -> None:
    n = lat1.size
    for i in numba.prange(n):
        la2, lo2 = _dir_elem(
            np.float64(lat1[i]), np.float64(lon1[i]), np.float64(azi[i]), np.float64(s12[i])
        )
        out_lat2[i] = la2
        out_lon2[i] = lo2


# ---------------------------------------------------------------------------
# 1 -> K and K -> 1 Hoisted Numba loops (serial & parallel, zero copies)
# ---------------------------------------------------------------------------


@numba.njit(fastmath=False, nogil=True, cache=True)
def _inv_1tok_serial(
    la1: float,
    lo1: float,
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    out_azi: FloatArray,
    out_s12: FloatArray,
) -> None:
    n = lat2.size
    if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
        for i in range(n):
            out_azi[i] = math.nan
            out_s12[i] = math.nan
        return
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    y1, x1 = _sincosd_lat(la1)
    c2_1 = (x1 - y1) * (x1 + y1)
    s2_1 = x1 * y1
    xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
    inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
    rem_neg_lo1 = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
    for i in range(n):
        la2 = np.float64(lat2[i])
        lo2 = np.float64(lon2[i])
        if not (abs(la2) <= 90.0 and (lo2 - lo2) == 0.0):
            out_azi[i] = math.nan
            out_s12[i] = math.nan
            continue
        y2, x2 = _sincosd_lat(la2)
        c2_2 = (x2 - y2) * (x2 + y2)
        s2_2 = x2 * y2
        xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
        inv_xc2 = 0.0 if xc2 == 0.0 else 1.0 / xc2
        rem_lo2 = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
        az, s = _inv_from_precomp(
            la1,
            lo1,
            rem_neg_lo1,
            y1,
            x1,
            c2_1,
            s2_1,
            xc1,
            inv_xc1,
            la2,
            lo2,
            rem_lo2,
            y2,
            x2,
            c2_2,
            s2_2,
            xc2,
            inv_xc2,
        )
        out_azi[i] = az
        out_s12[i] = s


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _inv_1tok_parallel(
    la1: float,
    lo1: float,
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    out_azi: FloatArray,
    out_s12: FloatArray,
) -> None:
    n = lat2.size
    if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
        for i in numba.prange(n):
            out_azi[i] = math.nan
            out_s12[i] = math.nan
        return
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    y1, x1 = _sincosd_lat(la1)
    c2_1 = (x1 - y1) * (x1 + y1)
    s2_1 = x1 * y1
    xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
    inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
    rem_neg_lo1 = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
    for i in numba.prange(n):
        la2 = np.float64(lat2[i])
        lo2 = np.float64(lon2[i])
        if not (abs(la2) <= 90.0 and (lo2 - lo2) == 0.0):
            out_azi[i] = math.nan
            out_s12[i] = math.nan
            continue
        y2, x2 = _sincosd_lat(la2)
        c2_2 = (x2 - y2) * (x2 + y2)
        s2_2 = x2 * y2
        xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
        inv_xc2 = 0.0 if xc2 == 0.0 else 1.0 / xc2
        rem_lo2 = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
        az, s = _inv_from_precomp(
            la1,
            lo1,
            rem_neg_lo1,
            y1,
            x1,
            c2_1,
            s2_1,
            xc1,
            inv_xc1,
            la2,
            lo2,
            rem_lo2,
            y2,
            x2,
            c2_2,
            s2_2,
            xc2,
            inv_xc2,
        )
        out_azi[i] = az
        out_s12[i] = s


@numba.njit(fastmath=False, nogil=True, cache=True)
def _inv_kto1_serial(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    la2: float,
    lo2: float,
    out_azi: FloatArray,
    out_s12: FloatArray,
) -> None:
    n = lat1.size
    if not (abs(la2) <= 90.0 and (lo2 - lo2) == 0.0):
        for i in range(n):
            out_azi[i] = math.nan
            out_s12[i] = math.nan
        return
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    y2, x2 = _sincosd_lat(la2)
    c2_2 = (x2 - y2) * (x2 + y2)
    s2_2 = x2 * y2
    xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
    inv_xc2 = 0.0 if xc2 == 0.0 else 1.0 / xc2
    rem_lo2 = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
    for i in range(n):
        la1 = np.float64(lat1[i])
        lo1 = np.float64(lon1[i])
        if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
            out_azi[i] = math.nan
            out_s12[i] = math.nan
            continue
        y1, x1 = _sincosd_lat(la1)
        c2_1 = (x1 - y1) * (x1 + y1)
        s2_1 = x1 * y1
        xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
        inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
        rem_neg_lo1 = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
        az, s = _inv_from_precomp(
            la1,
            lo1,
            rem_neg_lo1,
            y1,
            x1,
            c2_1,
            s2_1,
            xc1,
            inv_xc1,
            la2,
            lo2,
            rem_lo2,
            y2,
            x2,
            c2_2,
            s2_2,
            xc2,
            inv_xc2,
        )
        out_azi[i] = az
        out_s12[i] = s


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _inv_kto1_parallel(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    la2: float,
    lo2: float,
    out_azi: FloatArray,
    out_s12: FloatArray,
) -> None:
    n = lat1.size
    if not (abs(la2) <= 90.0 and (lo2 - lo2) == 0.0):
        for i in numba.prange(n):
            out_azi[i] = math.nan
            out_s12[i] = math.nan
        return
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    y2, x2 = _sincosd_lat(la2)
    c2_2 = (x2 - y2) * (x2 + y2)
    s2_2 = x2 * y2
    xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
    inv_xc2 = 0.0 if xc2 == 0.0 else 1.0 / xc2
    rem_lo2 = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
    for i in numba.prange(n):
        la1 = np.float64(lat1[i])
        lo1 = np.float64(lon1[i])
        if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
            out_azi[i] = math.nan
            out_s12[i] = math.nan
            continue
        y1, x1 = _sincosd_lat(la1)
        c2_1 = (x1 - y1) * (x1 + y1)
        s2_1 = x1 * y1
        xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
        inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
        rem_neg_lo1 = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
        az, s = _inv_from_precomp(
            la1,
            lo1,
            rem_neg_lo1,
            y1,
            x1,
            c2_1,
            s2_1,
            xc1,
            inv_xc1,
            la2,
            lo2,
            rem_lo2,
            y2,
            x2,
            c2_2,
            s2_2,
            xc2,
            inv_xc2,
        )
        out_azi[i] = az
        out_s12[i] = s


@numba.njit(fastmath=False, nogil=True, cache=True)
def _dir_1tok_serial(
    la1: float,
    lo1: float,
    azi: NDArray[Any],
    s12: NDArray[Any],
    out_lat2: FloatArray,
    out_lon2: FloatArray,
) -> None:
    n = s12.size
    if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
        for i in range(n):
            out_lat2[i] = math.nan
            out_lon2[i] = math.nan
        return
    mp1, mp2, mp3, mp4, mp5, mp6 = _C_MU_PHI
    cm1, cm2, cm3, cm4, cm5, cm6 = _C_CHI_MU
    y_phi1, x_phi1 = _sincosd_lat(la1)
    c2_p1 = (x_phi1 - y_phi1) * (x_phi1 + y_phi1)
    s2_p1 = x_phi1 * y_phi1
    y_mu1, x_mu1 = _convert_aux_cs(mp1, mp2, mp3, mp4, mp5, mp6, y_phi1, x_phi1, c2_p1, s2_p1)
    colat_mu = math.atan2(x_mu1, abs(y_mu1))
    if y_mu1 >= 0.0:
        dist_n, dist_s = colat_mu, _PI - colat_mu
    else:
        dist_n, dist_s = _PI - colat_mu, colat_mu
    at_pole_start = x_phi1 == 0.0
    c2_mu1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
    s2_mu1 = x_mu1 * y_mu1
    xc1 = _convert_aux_cos_cs(cm1, cm2, cm3, cm4, cm5, cm6, y_mu1, x_mu1, c2_mu1, s2_mu1)
    inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
    r_par1 = WGS84_A * x_phi1 / math.sqrt(1.0 - WGS84_E2 * y_phi1 * y_phi1)
    lo1_w = _wrap_lon180(lo1)
    for i in range(n):
        az = np.float64(azi[i])
        dist = np.float64(s12[i])
        if not ((az - az) == 0.0 and (dist - dist) == 0.0):
            out_lat2[i] = math.nan
            out_lon2[i] = math.nan
            continue
        s_azi, c_azi = _sincosd(az)
        la2, lo2 = _dir_from_start(
            la1,
            lo1_w,
            y_mu1,
            x_mu1,
            dist_n,
            dist_s,
            c2_mu1,
            s2_mu1,
            inv_xc1,
            r_par1,
            at_pole_start,
            s_azi,
            c_azi,
            dist,
        )
        out_lat2[i] = la2
        out_lon2[i] = lo2


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _dir_1tok_parallel(
    la1: float,
    lo1: float,
    azi: NDArray[Any],
    s12: NDArray[Any],
    out_lat2: FloatArray,
    out_lon2: FloatArray,
) -> None:
    n = s12.size
    if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
        for i in numba.prange(n):
            out_lat2[i] = math.nan
            out_lon2[i] = math.nan
        return
    mp1, mp2, mp3, mp4, mp5, mp6 = _C_MU_PHI
    cm1, cm2, cm3, cm4, cm5, cm6 = _C_CHI_MU
    y_phi1, x_phi1 = _sincosd_lat(la1)
    c2_p1 = (x_phi1 - y_phi1) * (x_phi1 + y_phi1)
    s2_p1 = x_phi1 * y_phi1
    y_mu1, x_mu1 = _convert_aux_cs(mp1, mp2, mp3, mp4, mp5, mp6, y_phi1, x_phi1, c2_p1, s2_p1)
    colat_mu = math.atan2(x_mu1, abs(y_mu1))
    if y_mu1 >= 0.0:
        dist_n, dist_s = colat_mu, _PI - colat_mu
    else:
        dist_n, dist_s = _PI - colat_mu, colat_mu
    at_pole_start = x_phi1 == 0.0
    c2_mu1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
    s2_mu1 = x_mu1 * y_mu1
    xc1 = _convert_aux_cos_cs(cm1, cm2, cm3, cm4, cm5, cm6, y_mu1, x_mu1, c2_mu1, s2_mu1)
    inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
    r_par1 = WGS84_A * x_phi1 / math.sqrt(1.0 - WGS84_E2 * y_phi1 * y_phi1)
    lo1_w = _wrap_lon180(lo1)
    for i in numba.prange(n):
        az = np.float64(azi[i])
        dist = np.float64(s12[i])
        if not ((az - az) == 0.0 and (dist - dist) == 0.0):
            out_lat2[i] = math.nan
            out_lon2[i] = math.nan
            continue
        s_azi, c_azi = _sincosd(az)
        la2, lo2 = _dir_from_start(
            la1,
            lo1_w,
            y_mu1,
            x_mu1,
            dist_n,
            dist_s,
            c2_mu1,
            s2_mu1,
            inv_xc1,
            r_par1,
            at_pole_start,
            s_azi,
            c_azi,
            dist,
        )
        out_lat2[i] = la2
        out_lon2[i] = lo2


@numba.njit(fastmath=False, nogil=True, cache=True)
def _dir_1tok_const_azi_serial(
    la1: float,
    lo1: float,
    az: float,
    s12: NDArray[Any],
    out_lat2: FloatArray,
    out_lon2: FloatArray,
) -> None:
    n = s12.size
    if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0 and (az - az) == 0.0):
        for i in range(n):
            out_lat2[i] = math.nan
            out_lon2[i] = math.nan
        return
    mp1, mp2, mp3, mp4, mp5, mp6 = _C_MU_PHI
    cm1, cm2, cm3, cm4, cm5, cm6 = _C_CHI_MU
    s_azi, c_azi = _sincosd(az)
    y_phi1, x_phi1 = _sincosd_lat(la1)
    c2_p1 = (x_phi1 - y_phi1) * (x_phi1 + y_phi1)
    s2_p1 = x_phi1 * y_phi1
    y_mu1, x_mu1 = _convert_aux_cs(mp1, mp2, mp3, mp4, mp5, mp6, y_phi1, x_phi1, c2_p1, s2_p1)
    colat_mu = math.atan2(x_mu1, abs(y_mu1))
    if y_mu1 >= 0.0:
        dist_n, dist_s = colat_mu, _PI - colat_mu
    else:
        dist_n, dist_s = _PI - colat_mu, colat_mu
    at_pole_start = x_phi1 == 0.0
    c2_mu1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
    s2_mu1 = x_mu1 * y_mu1
    xc1 = _convert_aux_cos_cs(cm1, cm2, cm3, cm4, cm5, cm6, y_mu1, x_mu1, c2_mu1, s2_mu1)
    inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
    r_par1 = WGS84_A * x_phi1 / math.sqrt(1.0 - WGS84_E2 * y_phi1 * y_phi1)
    lo1_w = _wrap_lon180(lo1)
    for i in range(n):
        dist = np.float64(s12[i])
        if dist - dist != 0.0:
            out_lat2[i] = math.nan
            out_lon2[i] = math.nan
            continue
        la2, lo2 = _dir_from_start(
            la1,
            lo1_w,
            y_mu1,
            x_mu1,
            dist_n,
            dist_s,
            c2_mu1,
            s2_mu1,
            inv_xc1,
            r_par1,
            at_pole_start,
            s_azi,
            c_azi,
            dist,
        )
        out_lat2[i] = la2
        out_lon2[i] = lo2


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _dir_1tok_const_azi_parallel(
    la1: float,
    lo1: float,
    az: float,
    s12: NDArray[Any],
    out_lat2: FloatArray,
    out_lon2: FloatArray,
) -> None:
    n = s12.size
    if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0 and (az - az) == 0.0):
        for i in numba.prange(n):
            out_lat2[i] = math.nan
            out_lon2[i] = math.nan
        return
    mp1, mp2, mp3, mp4, mp5, mp6 = _C_MU_PHI
    cm1, cm2, cm3, cm4, cm5, cm6 = _C_CHI_MU
    s_azi, c_azi = _sincosd(az)
    y_phi1, x_phi1 = _sincosd_lat(la1)
    c2_p1 = (x_phi1 - y_phi1) * (x_phi1 + y_phi1)
    s2_p1 = x_phi1 * y_phi1
    y_mu1, x_mu1 = _convert_aux_cs(mp1, mp2, mp3, mp4, mp5, mp6, y_phi1, x_phi1, c2_p1, s2_p1)
    colat_mu = math.atan2(x_mu1, abs(y_mu1))
    if y_mu1 >= 0.0:
        dist_n, dist_s = colat_mu, _PI - colat_mu
    else:
        dist_n, dist_s = _PI - colat_mu, colat_mu
    at_pole_start = x_phi1 == 0.0
    c2_mu1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
    s2_mu1 = x_mu1 * y_mu1
    xc1 = _convert_aux_cos_cs(cm1, cm2, cm3, cm4, cm5, cm6, y_mu1, x_mu1, c2_mu1, s2_mu1)
    inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
    r_par1 = WGS84_A * x_phi1 / math.sqrt(1.0 - WGS84_E2 * y_phi1 * y_phi1)
    lo1_w = _wrap_lon180(lo1)
    for i in numba.prange(n):
        dist = np.float64(s12[i])
        if dist - dist != 0.0:
            out_lat2[i] = math.nan
            out_lon2[i] = math.nan
            continue
        la2, lo2 = _dir_from_start(
            la1,
            lo1_w,
            y_mu1,
            x_mu1,
            dist_n,
            dist_s,
            c2_mu1,
            s2_mu1,
            inv_xc1,
            r_par1,
            at_pole_start,
            s_azi,
            c_azi,
            dist,
        )
        out_lat2[i] = la2
        out_lon2[i] = lo2


# ---------------------------------------------------------------------------
# 2-D Hoisted Numba kernels: (M, 1) x (1, K) and (1, K) x (M, 1) (`xy`)
# ---------------------------------------------------------------------------


@numba.njit(fastmath=False, nogil=True, cache=True)
def _inv_mxk_serial(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    out_azi: FloatArray,
    out_s12: FloatArray,
) -> None:
    m = lat1.size
    k = lat2.size
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI

    y2_a = np.empty(k, dtype=np.float64)
    x2_a = np.empty(k, dtype=np.float64)
    c2_2a = np.empty(k, dtype=np.float64)
    s2_2a = np.empty(k, dtype=np.float64)
    xc2_a = np.empty(k, dtype=np.float64)
    ixc2_a = np.empty(k, dtype=np.float64)
    rlo2_a = np.empty(k, dtype=np.float64)
    val2_a = np.empty(k, dtype=np.bool_)
    for j in range(k):
        la2 = np.float64(lat2[j])
        lo2 = np.float64(lon2[j])
        v2 = abs(la2) <= 90.0 and (lo2 - lo2) == 0.0
        val2_a[j] = v2
        if v2:
            y2, x2 = _sincosd_lat(la2)
            c2_2 = (x2 - y2) * (x2 + y2)
            s2_2 = x2 * y2
            xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
            y2_a[j] = y2
            x2_a[j] = x2
            c2_2a[j] = c2_2
            s2_2a[j] = s2_2
            xc2_a[j] = xc2
            ixc2_a[j] = 0.0 if xc2 == 0.0 else 1.0 / xc2
            rlo2_a[j] = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)

    for i in range(m):
        la1 = np.float64(lat1[i])
        lo1 = np.float64(lon1[i])
        if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
            for j in range(k):
                out_azi[i, j] = math.nan
                out_s12[i, j] = math.nan
            continue
        y1, x1 = _sincosd_lat(la1)
        c2_1 = (x1 - y1) * (x1 + y1)
        s2_1 = x1 * y1
        xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
        inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
        rnl1 = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
        for j in range(k):
            if not val2_a[j]:
                out_azi[i, j] = math.nan
                out_s12[i, j] = math.nan
                continue
            az, s = _inv_from_precomp(
                la1,
                lo1,
                rnl1,
                y1,
                x1,
                c2_1,
                s2_1,
                xc1,
                inv_xc1,
                np.float64(lat2[j]),
                np.float64(lon2[j]),
                rlo2_a[j],
                y2_a[j],
                x2_a[j],
                c2_2a[j],
                s2_2a[j],
                xc2_a[j],
                ixc2_a[j],
            )
            out_azi[i, j] = az
            out_s12[i, j] = s


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _inv_mxk_parallel(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    out_azi: FloatArray,
    out_s12: FloatArray,
) -> None:
    m = lat1.size
    k = lat2.size
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI

    y2_a = np.empty(k, dtype=np.float64)
    x2_a = np.empty(k, dtype=np.float64)
    c2_2a = np.empty(k, dtype=np.float64)
    s2_2a = np.empty(k, dtype=np.float64)
    xc2_a = np.empty(k, dtype=np.float64)
    ixc2_a = np.empty(k, dtype=np.float64)
    rlo2_a = np.empty(k, dtype=np.float64)
    val2_a = np.empty(k, dtype=np.bool_)
    for j in numba.prange(k):
        la2 = np.float64(lat2[j])
        lo2 = np.float64(lon2[j])
        v2 = abs(la2) <= 90.0 and (lo2 - lo2) == 0.0
        val2_a[j] = v2
        if v2:
            y2, x2 = _sincosd_lat(la2)
            c2_2 = (x2 - y2) * (x2 + y2)
            s2_2 = x2 * y2
            xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
            y2_a[j] = y2
            x2_a[j] = x2
            c2_2a[j] = c2_2
            s2_2a[j] = s2_2
            xc2_a[j] = xc2
            ixc2_a[j] = 0.0 if xc2 == 0.0 else 1.0 / xc2
            rlo2_a[j] = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)

    if m >= 64:
        for i in numba.prange(m):
            la1 = np.float64(lat1[i])
            lo1 = np.float64(lon1[i])
            if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
                for j in range(k):
                    out_azi[i, j] = math.nan
                    out_s12[i, j] = math.nan
                continue
            y1, x1 = _sincosd_lat(la1)
            c2_1 = (x1 - y1) * (x1 + y1)
            s2_1 = x1 * y1
            xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
            inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
            rnl1 = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
            for j in range(k):
                if not val2_a[j]:
                    out_azi[i, j] = math.nan
                    out_s12[i, j] = math.nan
                    continue
                az, s = _inv_from_precomp(
                    la1,
                    lo1,
                    rnl1,
                    y1,
                    x1,
                    c2_1,
                    s2_1,
                    xc1,
                    inv_xc1,
                    np.float64(lat2[j]),
                    np.float64(lon2[j]),
                    rlo2_a[j],
                    y2_a[j],
                    x2_a[j],
                    c2_2a[j],
                    s2_2a[j],
                    xc2_a[j],
                    ixc2_a[j],
                )
                out_azi[i, j] = az
                out_s12[i, j] = s
    else:
        for i in range(m):
            la1 = np.float64(lat1[i])
            lo1 = np.float64(lon1[i])
            if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
                for j in numba.prange(k):
                    out_azi[i, j] = math.nan
                    out_s12[i, j] = math.nan
                continue
            y1, x1 = _sincosd_lat(la1)
            c2_1 = (x1 - y1) * (x1 + y1)
            s2_1 = x1 * y1
            xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
            inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
            rnl1 = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
            for j in numba.prange(k):
                if not val2_a[j]:
                    out_azi[i, j] = math.nan
                    out_s12[i, j] = math.nan
                    continue
                az, s = _inv_from_precomp(
                    la1,
                    lo1,
                    rnl1,
                    y1,
                    x1,
                    c2_1,
                    s2_1,
                    xc1,
                    inv_xc1,
                    np.float64(lat2[j]),
                    np.float64(lon2[j]),
                    rlo2_a[j],
                    y2_a[j],
                    x2_a[j],
                    c2_2a[j],
                    s2_2a[j],
                    xc2_a[j],
                    ixc2_a[j],
                )
                out_azi[i, j] = az
                out_s12[i, j] = s


@numba.njit(fastmath=False, nogil=True, cache=True)
def _inv_mxk_xy_serial(
    lat1_k: NDArray[Any],
    lon1_k: NDArray[Any],
    lat2_m: NDArray[Any],
    lon2_m: NDArray[Any],
    out_azi: FloatArray,
    out_s12: FloatArray,
) -> None:
    """`(1, K) x (M, 1)` (`meshgrid(indexing='xy')`) inverse writing C-contiguous `(M, K)`."""
    m = lat2_m.size
    k = lat1_k.size
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI

    y1_a = np.empty(k, dtype=np.float64)
    x1_a = np.empty(k, dtype=np.float64)
    c2_1a = np.empty(k, dtype=np.float64)
    s2_1a = np.empty(k, dtype=np.float64)
    xc1_a = np.empty(k, dtype=np.float64)
    ixc1_a = np.empty(k, dtype=np.float64)
    rnl1_a = np.empty(k, dtype=np.float64)
    val1_a = np.empty(k, dtype=np.bool_)
    for j in range(k):
        la1 = np.float64(lat1_k[j])
        lo1 = np.float64(lon1_k[j])
        v1 = abs(la1) <= 90.0 and (lo1 - lo1) == 0.0
        val1_a[j] = v1
        if v1:
            y1, x1 = _sincosd_lat(la1)
            c2_1 = (x1 - y1) * (x1 + y1)
            s2_1 = x1 * y1
            xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
            y1_a[j] = y1
            x1_a[j] = x1
            c2_1a[j] = c2_1
            s2_1a[j] = s2_1
            xc1_a[j] = xc1
            ixc1_a[j] = 0.0 if xc1 == 0.0 else 1.0 / xc1
            rnl1_a[j] = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)

    for i in range(m):
        la2 = np.float64(lat2_m[i])
        lo2 = np.float64(lon2_m[i])
        if not (abs(la2) <= 90.0 and (lo2 - lo2) == 0.0):
            for j in range(k):
                out_azi[i, j] = math.nan
                out_s12[i, j] = math.nan
            continue
        y2, x2 = _sincosd_lat(la2)
        c2_2 = (x2 - y2) * (x2 + y2)
        s2_2 = x2 * y2
        xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
        inv_xc2 = 0.0 if xc2 == 0.0 else 1.0 / xc2
        rlo2 = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
        for j in range(k):
            if not val1_a[j]:
                out_azi[i, j] = math.nan
                out_s12[i, j] = math.nan
                continue
            az, s = _inv_from_precomp(
                np.float64(lat1_k[j]),
                np.float64(lon1_k[j]),
                rnl1_a[j],
                y1_a[j],
                x1_a[j],
                c2_1a[j],
                s2_1a[j],
                xc1_a[j],
                ixc1_a[j],
                la2,
                lo2,
                rlo2,
                y2,
                x2,
                c2_2,
                s2_2,
                xc2,
                inv_xc2,
            )
            out_azi[i, j] = az
            out_s12[i, j] = s


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _inv_mxk_xy_parallel(
    lat1_k: NDArray[Any],
    lon1_k: NDArray[Any],
    lat2_m: NDArray[Any],
    lon2_m: NDArray[Any],
    out_azi: FloatArray,
    out_s12: FloatArray,
) -> None:
    """Parallel `(1, K) x (M, 1)` inverse writing C-contiguous `(M, K)`."""
    m = lat2_m.size
    k = lat1_k.size
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI

    y1_a = np.empty(k, dtype=np.float64)
    x1_a = np.empty(k, dtype=np.float64)
    c2_1a = np.empty(k, dtype=np.float64)
    s2_1a = np.empty(k, dtype=np.float64)
    xc1_a = np.empty(k, dtype=np.float64)
    ixc1_a = np.empty(k, dtype=np.float64)
    rnl1_a = np.empty(k, dtype=np.float64)
    val1_a = np.empty(k, dtype=np.bool_)
    for j in numba.prange(k):
        la1 = np.float64(lat1_k[j])
        lo1 = np.float64(lon1_k[j])
        v1 = abs(la1) <= 90.0 and (lo1 - lo1) == 0.0
        val1_a[j] = v1
        if v1:
            y1, x1 = _sincosd_lat(la1)
            c2_1 = (x1 - y1) * (x1 + y1)
            s2_1 = x1 * y1
            xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
            y1_a[j] = y1
            x1_a[j] = x1
            c2_1a[j] = c2_1
            s2_1a[j] = s2_1
            xc1_a[j] = xc1
            ixc1_a[j] = 0.0 if xc1 == 0.0 else 1.0 / xc1
            rnl1_a[j] = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)

    if m >= 64:
        for i in numba.prange(m):
            la2 = np.float64(lat2_m[i])
            lo2 = np.float64(lon2_m[i])
            if not (abs(la2) <= 90.0 and (lo2 - lo2) == 0.0):
                for j in range(k):
                    out_azi[i, j] = math.nan
                    out_s12[i, j] = math.nan
                continue
            y2, x2 = _sincosd_lat(la2)
            c2_2 = (x2 - y2) * (x2 + y2)
            s2_2 = x2 * y2
            xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
            inv_xc2 = 0.0 if xc2 == 0.0 else 1.0 / xc2
            rlo2 = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
            for j in range(k):
                if not val1_a[j]:
                    out_azi[i, j] = math.nan
                    out_s12[i, j] = math.nan
                    continue
                az, s = _inv_from_precomp(
                    np.float64(lat1_k[j]),
                    np.float64(lon1_k[j]),
                    rnl1_a[j],
                    y1_a[j],
                    x1_a[j],
                    c2_1a[j],
                    s2_1a[j],
                    xc1_a[j],
                    ixc1_a[j],
                    la2,
                    lo2,
                    rlo2,
                    y2,
                    x2,
                    c2_2,
                    s2_2,
                    xc2,
                    inv_xc2,
                )
                out_azi[i, j] = az
                out_s12[i, j] = s
    else:
        for i in range(m):
            la2 = np.float64(lat2_m[i])
            lo2 = np.float64(lon2_m[i])
            if not (abs(la2) <= 90.0 and (lo2 - lo2) == 0.0):
                for j in numba.prange(k):
                    out_azi[i, j] = math.nan
                    out_s12[i, j] = math.nan
                continue
            y2, x2 = _sincosd_lat(la2)
            c2_2 = (x2 - y2) * (x2 + y2)
            s2_2 = x2 * y2
            xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
            inv_xc2 = 0.0 if xc2 == 0.0 else 1.0 / xc2
            rlo2 = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
            for j in numba.prange(k):
                if not val1_a[j]:
                    out_azi[i, j] = math.nan
                    out_s12[i, j] = math.nan
                    continue
                az, s = _inv_from_precomp(
                    np.float64(lat1_k[j]),
                    np.float64(lon1_k[j]),
                    rnl1_a[j],
                    y1_a[j],
                    x1_a[j],
                    c2_1a[j],
                    s2_1a[j],
                    xc1_a[j],
                    ixc1_a[j],
                    la2,
                    lo2,
                    rlo2,
                    y2,
                    x2,
                    c2_2,
                    s2_2,
                    xc2,
                    inv_xc2,
                )
                out_azi[i, j] = az
                out_s12[i, j] = s


@numba.njit(fastmath=False, nogil=True, cache=True)
def _dir_mxk_serial(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    azi: NDArray[Any],
    s12: NDArray[Any],
    out_lat2: FloatArray,
    out_lon2: FloatArray,
) -> None:
    m = lat1.size
    k = s12.size
    mp1, mp2, mp3, mp4, mp5, mp6 = _C_MU_PHI
    cm1, cm2, cm3, cm4, cm5, cm6 = _C_CHI_MU

    s_az_a = np.empty(k, dtype=np.float64)
    c_az_a = np.empty(k, dtype=np.float64)
    val_k = np.empty(k, dtype=np.bool_)
    for j in range(k):
        az = np.float64(azi[j])
        d = np.float64(s12[j])
        vk = (az - az) == 0.0 and (d - d) == 0.0
        val_k[j] = vk
        if vk:
            sa, ca = _sincosd(az)
            s_az_a[j] = sa
            c_az_a[j] = ca

    for i in range(m):
        la1 = np.float64(lat1[i])
        lo1 = np.float64(lon1[i])
        if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
            for j in range(k):
                out_lat2[i, j] = math.nan
                out_lon2[i, j] = math.nan
            continue
        y_phi1, x_phi1 = _sincosd_lat(la1)
        c2_p1 = (x_phi1 - y_phi1) * (x_phi1 + y_phi1)
        s2_p1 = x_phi1 * y_phi1
        y_mu1, x_mu1 = _convert_aux_cs(mp1, mp2, mp3, mp4, mp5, mp6, y_phi1, x_phi1, c2_p1, s2_p1)
        colat_mu = math.atan2(x_mu1, abs(y_mu1))
        if y_mu1 >= 0.0:
            dist_n, dist_s = colat_mu, _PI - colat_mu
        else:
            dist_n, dist_s = _PI - colat_mu, colat_mu
        at_pole_start = x_phi1 == 0.0
        c2_mu1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
        s2_mu1 = x_mu1 * y_mu1
        xc1 = _convert_aux_cos_cs(cm1, cm2, cm3, cm4, cm5, cm6, y_mu1, x_mu1, c2_mu1, s2_mu1)
        inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
        r_par1 = WGS84_A * x_phi1 / math.sqrt(1.0 - WGS84_E2 * y_phi1 * y_phi1)
        lo1_w = _wrap_lon180(lo1)
        for j in range(k):
            if not val_k[j]:
                out_lat2[i, j] = math.nan
                out_lon2[i, j] = math.nan
                continue
            la2, lo2 = _dir_from_start(
                la1,
                lo1_w,
                y_mu1,
                x_mu1,
                dist_n,
                dist_s,
                c2_mu1,
                s2_mu1,
                inv_xc1,
                r_par1,
                at_pole_start,
                s_az_a[j],
                c_az_a[j],
                np.float64(s12[j]),
            )
            out_lat2[i, j] = la2
            out_lon2[i, j] = lo2


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _dir_mxk_parallel(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    azi: NDArray[Any],
    s12: NDArray[Any],
    out_lat2: FloatArray,
    out_lon2: FloatArray,
) -> None:
    m = lat1.size
    k = s12.size
    mp1, mp2, mp3, mp4, mp5, mp6 = _C_MU_PHI
    cm1, cm2, cm3, cm4, cm5, cm6 = _C_CHI_MU

    s_az_a = np.empty(k, dtype=np.float64)
    c_az_a = np.empty(k, dtype=np.float64)
    val_k = np.empty(k, dtype=np.bool_)
    for j in numba.prange(k):
        az = np.float64(azi[j])
        d = np.float64(s12[j])
        vk = (az - az) == 0.0 and (d - d) == 0.0
        val_k[j] = vk
        if vk:
            sa, ca = _sincosd(az)
            s_az_a[j] = sa
            c_az_a[j] = ca

    if m >= 64:
        for i in numba.prange(m):
            la1 = np.float64(lat1[i])
            lo1 = np.float64(lon1[i])
            if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
                for j in range(k):
                    out_lat2[i, j] = math.nan
                    out_lon2[i, j] = math.nan
                continue
            y_phi1, x_phi1 = _sincosd_lat(la1)
            c2_p1 = (x_phi1 - y_phi1) * (x_phi1 + y_phi1)
            s2_p1 = x_phi1 * y_phi1
            y_mu1, x_mu1 = _convert_aux_cs(
                mp1, mp2, mp3, mp4, mp5, mp6, y_phi1, x_phi1, c2_p1, s2_p1
            )
            colat_mu = math.atan2(x_mu1, abs(y_mu1))
            if y_mu1 >= 0.0:
                dist_n, dist_s = colat_mu, _PI - colat_mu
            else:
                dist_n, dist_s = _PI - colat_mu, colat_mu
            at_pole_start = x_phi1 == 0.0
            c2_mu1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
            s2_mu1 = x_mu1 * y_mu1
            xc1 = _convert_aux_cos_cs(cm1, cm2, cm3, cm4, cm5, cm6, y_mu1, x_mu1, c2_mu1, s2_mu1)
            inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
            r_par1 = WGS84_A * x_phi1 / math.sqrt(1.0 - WGS84_E2 * y_phi1 * y_phi1)
            lo1_w = _wrap_lon180(lo1)
            for j in range(k):
                if not val_k[j]:
                    out_lat2[i, j] = math.nan
                    out_lon2[i, j] = math.nan
                    continue
                la2, lo2 = _dir_from_start(
                    la1,
                    lo1_w,
                    y_mu1,
                    x_mu1,
                    dist_n,
                    dist_s,
                    c2_mu1,
                    s2_mu1,
                    inv_xc1,
                    r_par1,
                    at_pole_start,
                    s_az_a[j],
                    c_az_a[j],
                    np.float64(s12[j]),
                )
                out_lat2[i, j] = la2
                out_lon2[i, j] = lo2
    else:
        for i in range(m):
            la1 = np.float64(lat1[i])
            lo1 = np.float64(lon1[i])
            if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
                for j in numba.prange(k):
                    out_lat2[i, j] = math.nan
                    out_lon2[i, j] = math.nan
                continue
            y_phi1, x_phi1 = _sincosd_lat(la1)
            c2_p1 = (x_phi1 - y_phi1) * (x_phi1 + y_phi1)
            s2_p1 = x_phi1 * y_phi1
            y_mu1, x_mu1 = _convert_aux_cs(
                mp1, mp2, mp3, mp4, mp5, mp6, y_phi1, x_phi1, c2_p1, s2_p1
            )
            colat_mu = math.atan2(x_mu1, abs(y_mu1))
            if y_mu1 >= 0.0:
                dist_n, dist_s = colat_mu, _PI - colat_mu
            else:
                dist_n, dist_s = _PI - colat_mu, colat_mu
            at_pole_start = x_phi1 == 0.0
            c2_mu1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
            s2_mu1 = x_mu1 * y_mu1
            xc1 = _convert_aux_cos_cs(cm1, cm2, cm3, cm4, cm5, cm6, y_mu1, x_mu1, c2_mu1, s2_mu1)
            inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
            r_par1 = WGS84_A * x_phi1 / math.sqrt(1.0 - WGS84_E2 * y_phi1 * y_phi1)
            lo1_w = _wrap_lon180(lo1)
            for j in numba.prange(k):
                if not val_k[j]:
                    out_lat2[i, j] = math.nan
                    out_lon2[i, j] = math.nan
                    continue
                la2, lo2 = _dir_from_start(
                    la1,
                    lo1_w,
                    y_mu1,
                    x_mu1,
                    dist_n,
                    dist_s,
                    c2_mu1,
                    s2_mu1,
                    inv_xc1,
                    r_par1,
                    at_pole_start,
                    s_az_a[j],
                    c_az_a[j],
                    np.float64(s12[j]),
                )
                out_lat2[i, j] = la2
                out_lon2[i, j] = lo2


@numba.njit(fastmath=False, nogil=True, cache=True)
def _dir_mxk_xy_serial(
    lat1_k: NDArray[Any],
    lon1_k: NDArray[Any],
    azi_m: NDArray[Any],
    s12_m: NDArray[Any],
    out_lat2: FloatArray,
    out_lon2: FloatArray,
) -> None:
    """`(1, K) x (M, 1)` (`meshgrid(indexing='xy')`) direct writing C-contiguous `(M, K)`."""
    m = s12_m.size
    k = lat1_k.size
    mp1, mp2, mp3, mp4, mp5, mp6 = _C_MU_PHI
    cm1, cm2, cm3, cm4, cm5, cm6 = _C_CHI_MU

    y_mu1_a = np.empty(k, dtype=np.float64)
    x_mu1_a = np.empty(k, dtype=np.float64)
    dist_n_a = np.empty(k, dtype=np.float64)
    dist_s_a = np.empty(k, dtype=np.float64)
    c2_mu1_a = np.empty(k, dtype=np.float64)
    s2_mu1_a = np.empty(k, dtype=np.float64)
    ixc1_a = np.empty(k, dtype=np.float64)
    r_par1_a = np.empty(k, dtype=np.float64)
    lo1_w_a = np.empty(k, dtype=np.float64)
    at_pole_a = np.empty(k, dtype=np.bool_)
    val1_a = np.empty(k, dtype=np.bool_)
    for j in range(k):
        la1 = np.float64(lat1_k[j])
        lo1 = np.float64(lon1_k[j])
        v1 = abs(la1) <= 90.0 and (lo1 - lo1) == 0.0
        val1_a[j] = v1
        if v1:
            y_phi1, x_phi1 = _sincosd_lat(la1)
            c2_p1 = (x_phi1 - y_phi1) * (x_phi1 + y_phi1)
            s2_p1 = x_phi1 * y_phi1
            y_mu1, x_mu1 = _convert_aux_cs(
                mp1, mp2, mp3, mp4, mp5, mp6, y_phi1, x_phi1, c2_p1, s2_p1
            )
            colat_mu = math.atan2(x_mu1, abs(y_mu1))
            if y_mu1 >= 0.0:
                dn, ds = colat_mu, _PI - colat_mu
            else:
                dn, ds = _PI - colat_mu, colat_mu
            c2_mu1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
            s2_mu1 = x_mu1 * y_mu1
            xc1 = _convert_aux_cos_cs(cm1, cm2, cm3, cm4, cm5, cm6, y_mu1, x_mu1, c2_mu1, s2_mu1)
            y_mu1_a[j] = y_mu1
            x_mu1_a[j] = x_mu1
            dist_n_a[j] = dn
            dist_s_a[j] = ds
            c2_mu1_a[j] = c2_mu1
            s2_mu1_a[j] = s2_mu1
            ixc1_a[j] = 0.0 if xc1 == 0.0 else 1.0 / xc1
            r_par1_a[j] = WGS84_A * x_phi1 / math.sqrt(1.0 - WGS84_E2 * y_phi1 * y_phi1)
            lo1_w_a[j] = _wrap_lon180(lo1)
            at_pole_a[j] = x_phi1 == 0.0

    for i in range(m):
        az = np.float64(azi_m[i])
        dist = np.float64(s12_m[i])
        if not ((az - az) == 0.0 and (dist - dist) == 0.0):
            for j in range(k):
                out_lat2[i, j] = math.nan
                out_lon2[i, j] = math.nan
            continue
        s_az, c_az = _sincosd(az)
        for j in range(k):
            if not val1_a[j]:
                out_lat2[i, j] = math.nan
                out_lon2[i, j] = math.nan
                continue
            la2, lo2 = _dir_from_start(
                np.float64(lat1_k[j]),
                lo1_w_a[j],
                y_mu1_a[j],
                x_mu1_a[j],
                dist_n_a[j],
                dist_s_a[j],
                c2_mu1_a[j],
                s2_mu1_a[j],
                ixc1_a[j],
                r_par1_a[j],
                at_pole_a[j],
                s_az,
                c_az,
                dist,
            )
            out_lat2[i, j] = la2
            out_lon2[i, j] = lo2


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _dir_mxk_xy_parallel(
    lat1_k: NDArray[Any],
    lon1_k: NDArray[Any],
    azi_m: NDArray[Any],
    s12_m: NDArray[Any],
    out_lat2: FloatArray,
    out_lon2: FloatArray,
) -> None:
    """Parallel `(1, K) x (M, 1)` direct writing C-contiguous `(M, K)`."""
    m = s12_m.size
    k = lat1_k.size
    mp1, mp2, mp3, mp4, mp5, mp6 = _C_MU_PHI
    cm1, cm2, cm3, cm4, cm5, cm6 = _C_CHI_MU

    y_mu1_a = np.empty(k, dtype=np.float64)
    x_mu1_a = np.empty(k, dtype=np.float64)
    dist_n_a = np.empty(k, dtype=np.float64)
    dist_s_a = np.empty(k, dtype=np.float64)
    c2_mu1_a = np.empty(k, dtype=np.float64)
    s2_mu1_a = np.empty(k, dtype=np.float64)
    ixc1_a = np.empty(k, dtype=np.float64)
    r_par1_a = np.empty(k, dtype=np.float64)
    lo1_w_a = np.empty(k, dtype=np.float64)
    at_pole_a = np.empty(k, dtype=np.bool_)
    val1_a = np.empty(k, dtype=np.bool_)
    for j in numba.prange(k):
        la1 = np.float64(lat1_k[j])
        lo1 = np.float64(lon1_k[j])
        v1 = abs(la1) <= 90.0 and (lo1 - lo1) == 0.0
        val1_a[j] = v1
        if v1:
            y_phi1, x_phi1 = _sincosd_lat(la1)
            c2_p1 = (x_phi1 - y_phi1) * (x_phi1 + y_phi1)
            s2_p1 = x_phi1 * y_phi1
            y_mu1, x_mu1 = _convert_aux_cs(
                mp1, mp2, mp3, mp4, mp5, mp6, y_phi1, x_phi1, c2_p1, s2_p1
            )
            colat_mu = math.atan2(x_mu1, abs(y_mu1))
            if y_mu1 >= 0.0:
                dn, ds = colat_mu, _PI - colat_mu
            else:
                dn, ds = _PI - colat_mu, colat_mu
            c2_mu1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
            s2_mu1 = x_mu1 * y_mu1
            xc1 = _convert_aux_cos_cs(cm1, cm2, cm3, cm4, cm5, cm6, y_mu1, x_mu1, c2_mu1, s2_mu1)
            y_mu1_a[j] = y_mu1
            x_mu1_a[j] = x_mu1
            dist_n_a[j] = dn
            dist_s_a[j] = ds
            c2_mu1_a[j] = c2_mu1
            s2_mu1_a[j] = s2_mu1
            ixc1_a[j] = 0.0 if xc1 == 0.0 else 1.0 / xc1
            r_par1_a[j] = WGS84_A * x_phi1 / math.sqrt(1.0 - WGS84_E2 * y_phi1 * y_phi1)
            lo1_w_a[j] = _wrap_lon180(lo1)
            at_pole_a[j] = x_phi1 == 0.0

    if m >= 64:
        for i in numba.prange(m):
            az = np.float64(azi_m[i])
            dist = np.float64(s12_m[i])
            if not ((az - az) == 0.0 and (dist - dist) == 0.0):
                for j in range(k):
                    out_lat2[i, j] = math.nan
                    out_lon2[i, j] = math.nan
                continue
            s_az, c_az = _sincosd(az)
            for j in range(k):
                if not val1_a[j]:
                    out_lat2[i, j] = math.nan
                    out_lon2[i, j] = math.nan
                    continue
                la2, lo2 = _dir_from_start(
                    np.float64(lat1_k[j]),
                    lo1_w_a[j],
                    y_mu1_a[j],
                    x_mu1_a[j],
                    dist_n_a[j],
                    dist_s_a[j],
                    c2_mu1_a[j],
                    s2_mu1_a[j],
                    ixc1_a[j],
                    r_par1_a[j],
                    at_pole_a[j],
                    s_az,
                    c_az,
                    dist,
                )
                out_lat2[i, j] = la2
                out_lon2[i, j] = lo2
    else:
        for i in range(m):
            az = np.float64(azi_m[i])
            dist = np.float64(s12_m[i])
            if not ((az - az) == 0.0 and (dist - dist) == 0.0):
                for j in numba.prange(k):
                    out_lat2[i, j] = math.nan
                    out_lon2[i, j] = math.nan
                continue
            s_az, c_az = _sincosd(az)
            for j in numba.prange(k):
                if not val1_a[j]:
                    out_lat2[i, j] = math.nan
                    out_lon2[i, j] = math.nan
                    continue
                la2, lo2 = _dir_from_start(
                    np.float64(lat1_k[j]),
                    lo1_w_a[j],
                    y_mu1_a[j],
                    x_mu1_a[j],
                    dist_n_a[j],
                    dist_s_a[j],
                    c2_mu1_a[j],
                    s2_mu1_a[j],
                    ixc1_a[j],
                    r_par1_a[j],
                    at_pole_a[j],
                    s_az,
                    c_az,
                    dist,
                )
                out_lat2[i, j] = la2
                out_lon2[i, j] = lo2


# ---------------------------------------------------------------------------
# Batched N-D `(B, M, 1) x (B, 1, K)` Hoisted Numba kernels
# ---------------------------------------------------------------------------


@numba.njit(fastmath=False, nogil=True, cache=True)
def _inv_bmk_serial(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    out_azi: FloatArray,
    out_s12: FloatArray,
) -> None:
    b_len = lat1.shape[0]
    m = lat1.shape[1]
    k = lat2.shape[1]
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI

    y2_a = np.empty(k, dtype=np.float64)
    x2_a = np.empty(k, dtype=np.float64)
    c2_2a = np.empty(k, dtype=np.float64)
    s2_2a = np.empty(k, dtype=np.float64)
    xc2_a = np.empty(k, dtype=np.float64)
    ixc2_a = np.empty(k, dtype=np.float64)
    rlo2_a = np.empty(k, dtype=np.float64)
    val2_a = np.empty(k, dtype=np.bool_)

    for b in range(b_len):
        for j in range(k):
            la2 = np.float64(lat2[b, j])
            lo2 = np.float64(lon2[b, j])
            v2 = abs(la2) <= 90.0 and (lo2 - lo2) == 0.0
            val2_a[j] = v2
            if v2:
                y2, x2 = _sincosd_lat(la2)
                c2_2 = (x2 - y2) * (x2 + y2)
                s2_2 = x2 * y2
                xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
                y2_a[j] = y2
                x2_a[j] = x2
                c2_2a[j] = c2_2
                s2_2a[j] = s2_2
                xc2_a[j] = xc2
                ixc2_a[j] = 0.0 if xc2 == 0.0 else 1.0 / xc2
                rlo2_a[j] = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)

        for i in range(m):
            la1 = np.float64(lat1[b, i])
            lo1 = np.float64(lon1[b, i])
            if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
                for j in range(k):
                    out_azi[b, i, j] = math.nan
                    out_s12[b, i, j] = math.nan
                continue
            y1, x1 = _sincosd_lat(la1)
            c2_1 = (x1 - y1) * (x1 + y1)
            s2_1 = x1 * y1
            xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
            inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
            rnl1 = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
            for j in range(k):
                if not val2_a[j]:
                    out_azi[b, i, j] = math.nan
                    out_s12[b, i, j] = math.nan
                    continue
                az, s = _inv_from_precomp(
                    la1,
                    lo1,
                    rnl1,
                    y1,
                    x1,
                    c2_1,
                    s2_1,
                    xc1,
                    inv_xc1,
                    np.float64(lat2[b, j]),
                    np.float64(lon2[b, j]),
                    rlo2_a[j],
                    y2_a[j],
                    x2_a[j],
                    c2_2a[j],
                    s2_2a[j],
                    xc2_a[j],
                    ixc2_a[j],
                )
                out_azi[b, i, j] = az
                out_s12[b, i, j] = s


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _inv_bmk_parallel(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    out_azi: FloatArray,
    out_s12: FloatArray,
) -> None:
    b_len = lat1.shape[0]
    m = lat1.shape[1]
    k = lat2.shape[1]
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI

    y2_a = np.empty((b_len, k), dtype=np.float64)
    x2_a = np.empty((b_len, k), dtype=np.float64)
    c2_2a = np.empty((b_len, k), dtype=np.float64)
    s2_2a = np.empty((b_len, k), dtype=np.float64)
    xc2_a = np.empty((b_len, k), dtype=np.float64)
    ixc2_a = np.empty((b_len, k), dtype=np.float64)
    rlo2_a = np.empty((b_len, k), dtype=np.float64)
    val2_a = np.empty((b_len, k), dtype=np.bool_)

    bk = b_len * k
    for idx in numba.prange(bk):
        b = idx // k
        j = idx % k
        la2 = np.float64(lat2[b, j])
        lo2 = np.float64(lon2[b, j])
        v2 = abs(la2) <= 90.0 and (lo2 - lo2) == 0.0
        val2_a[b, j] = v2
        if v2:
            y2, x2 = _sincosd_lat(la2)
            c2_2 = (x2 - y2) * (x2 + y2)
            s2_2 = x2 * y2
            xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
            y2_a[b, j] = y2
            x2_a[b, j] = x2
            c2_2a[b, j] = c2_2
            s2_2a[b, j] = s2_2
            xc2_a[b, j] = xc2
            ixc2_a[b, j] = 0.0 if xc2 == 0.0 else 1.0 / xc2
            rlo2_a[b, j] = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)

    bm = b_len * m
    if bm >= 64:
        for idx in numba.prange(bm):
            b = idx // m
            i = idx % m
            la1 = np.float64(lat1[b, i])
            lo1 = np.float64(lon1[b, i])
            if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
                for j in range(k):
                    out_azi[b, i, j] = math.nan
                    out_s12[b, i, j] = math.nan
                continue
            y1, x1 = _sincosd_lat(la1)
            c2_1 = (x1 - y1) * (x1 + y1)
            s2_1 = x1 * y1
            xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
            inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
            rnl1 = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
            for j in range(k):
                if not val2_a[b, j]:
                    out_azi[b, i, j] = math.nan
                    out_s12[b, i, j] = math.nan
                    continue
                az, s = _inv_from_precomp(
                    la1,
                    lo1,
                    rnl1,
                    y1,
                    x1,
                    c2_1,
                    s2_1,
                    xc1,
                    inv_xc1,
                    np.float64(lat2[b, j]),
                    np.float64(lon2[b, j]),
                    rlo2_a[b, j],
                    y2_a[b, j],
                    x2_a[b, j],
                    c2_2a[b, j],
                    s2_2a[b, j],
                    xc2_a[b, j],
                    ixc2_a[b, j],
                )
                out_azi[b, i, j] = az
                out_s12[b, i, j] = s
    else:
        for b in range(b_len):
            for i in range(m):
                la1 = np.float64(lat1[b, i])
                lo1 = np.float64(lon1[b, i])
                if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
                    for j in numba.prange(k):
                        out_azi[b, i, j] = math.nan
                        out_s12[b, i, j] = math.nan
                    continue
                y1, x1 = _sincosd_lat(la1)
                c2_1 = (x1 - y1) * (x1 + y1)
                s2_1 = x1 * y1
                xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
                inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
                rnl1 = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
                for j in numba.prange(k):
                    if not val2_a[b, j]:
                        out_azi[b, i, j] = math.nan
                        out_s12[b, i, j] = math.nan
                        continue
                    az, s = _inv_from_precomp(
                        la1,
                        lo1,
                        rnl1,
                        y1,
                        x1,
                        c2_1,
                        s2_1,
                        xc1,
                        inv_xc1,
                        np.float64(lat2[b, j]),
                        np.float64(lon2[b, j]),
                        rlo2_a[b, j],
                        y2_a[b, j],
                        x2_a[b, j],
                        c2_2a[b, j],
                        s2_2a[b, j],
                        xc2_a[b, j],
                        ixc2_a[b, j],
                    )
                    out_azi[b, i, j] = az
                    out_s12[b, i, j] = s


@numba.njit(fastmath=False, nogil=True, cache=True)
def _dir_bmk_serial(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    azi: NDArray[Any],
    s12: NDArray[Any],
    out_lat2: FloatArray,
    out_lon2: FloatArray,
) -> None:
    b_len = lat1.shape[0]
    m = lat1.shape[1]
    k = s12.shape[1]
    mp1, mp2, mp3, mp4, mp5, mp6 = _C_MU_PHI
    cm1, cm2, cm3, cm4, cm5, cm6 = _C_CHI_MU

    s_az_a = np.empty(k, dtype=np.float64)
    c_az_a = np.empty(k, dtype=np.float64)
    val_k = np.empty(k, dtype=np.bool_)

    for b in range(b_len):
        for j in range(k):
            az = np.float64(azi[b, j])
            d = np.float64(s12[b, j])
            vk = (az - az) == 0.0 and (d - d) == 0.0
            val_k[j] = vk
            if vk:
                sa, ca = _sincosd(az)
                s_az_a[j] = sa
                c_az_a[j] = ca

        for i in range(m):
            la1 = np.float64(lat1[b, i])
            lo1 = np.float64(lon1[b, i])
            if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
                for j in range(k):
                    out_lat2[b, i, j] = math.nan
                    out_lon2[b, i, j] = math.nan
                continue
            y_phi1, x_phi1 = _sincosd_lat(la1)
            c2_p1 = (x_phi1 - y_phi1) * (x_phi1 + y_phi1)
            s2_p1 = x_phi1 * y_phi1
            y_mu1, x_mu1 = _convert_aux_cs(
                mp1, mp2, mp3, mp4, mp5, mp6, y_phi1, x_phi1, c2_p1, s2_p1
            )
            colat_mu = math.atan2(x_mu1, abs(y_mu1))
            if y_mu1 >= 0.0:
                dist_n, dist_s = colat_mu, _PI - colat_mu
            else:
                dist_n, dist_s = _PI - colat_mu, colat_mu
            at_pole_start = x_phi1 == 0.0
            c2_mu1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
            s2_mu1 = x_mu1 * y_mu1
            xc1 = _convert_aux_cos_cs(cm1, cm2, cm3, cm4, cm5, cm6, y_mu1, x_mu1, c2_mu1, s2_mu1)
            inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
            r_par1 = WGS84_A * x_phi1 / math.sqrt(1.0 - WGS84_E2 * y_phi1 * y_phi1)
            lo1_w = _wrap_lon180(lo1)
            for j in range(k):
                if not val_k[j]:
                    out_lat2[b, i, j] = math.nan
                    out_lon2[b, i, j] = math.nan
                    continue
                la2, lo2 = _dir_from_start(
                    la1,
                    lo1_w,
                    y_mu1,
                    x_mu1,
                    dist_n,
                    dist_s,
                    c2_mu1,
                    s2_mu1,
                    inv_xc1,
                    r_par1,
                    at_pole_start,
                    s_az_a[j],
                    c_az_a[j],
                    np.float64(s12[b, j]),
                )
                out_lat2[b, i, j] = la2
                out_lon2[b, i, j] = lo2


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _dir_bmk_parallel(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    azi: NDArray[Any],
    s12: NDArray[Any],
    out_lat2: FloatArray,
    out_lon2: FloatArray,
) -> None:
    b_len = lat1.shape[0]
    m = lat1.shape[1]
    k = s12.shape[1]
    mp1, mp2, mp3, mp4, mp5, mp6 = _C_MU_PHI
    cm1, cm2, cm3, cm4, cm5, cm6 = _C_CHI_MU

    s_az_a = np.empty((b_len, k), dtype=np.float64)
    c_az_a = np.empty((b_len, k), dtype=np.float64)
    val_k = np.empty((b_len, k), dtype=np.bool_)

    bk = b_len * k
    for idx in numba.prange(bk):
        b = idx // k
        j = idx % k
        az = np.float64(azi[b, j])
        d = np.float64(s12[b, j])
        vk = (az - az) == 0.0 and (d - d) == 0.0
        val_k[b, j] = vk
        if vk:
            sa, ca = _sincosd(az)
            s_az_a[b, j] = sa
            c_az_a[b, j] = ca

    bm = b_len * m
    if bm >= 64:
        for idx in numba.prange(bm):
            b = idx // m
            i = idx % m
            la1 = np.float64(lat1[b, i])
            lo1 = np.float64(lon1[b, i])
            if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
                for j in range(k):
                    out_lat2[b, i, j] = math.nan
                    out_lon2[b, i, j] = math.nan
                continue
            y_phi1, x_phi1 = _sincosd_lat(la1)
            c2_p1 = (x_phi1 - y_phi1) * (x_phi1 + y_phi1)
            s2_p1 = x_phi1 * y_phi1
            y_mu1, x_mu1 = _convert_aux_cs(
                mp1, mp2, mp3, mp4, mp5, mp6, y_phi1, x_phi1, c2_p1, s2_p1
            )
            colat_mu = math.atan2(x_mu1, abs(y_mu1))
            if y_mu1 >= 0.0:
                dist_n, dist_s = colat_mu, _PI - colat_mu
            else:
                dist_n, dist_s = _PI - colat_mu, colat_mu
            at_pole_start = x_phi1 == 0.0
            c2_mu1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
            s2_mu1 = x_mu1 * y_mu1
            xc1 = _convert_aux_cos_cs(cm1, cm2, cm3, cm4, cm5, cm6, y_mu1, x_mu1, c2_mu1, s2_mu1)
            inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
            r_par1 = WGS84_A * x_phi1 / math.sqrt(1.0 - WGS84_E2 * y_phi1 * y_phi1)
            lo1_w = _wrap_lon180(lo1)
            for j in range(k):
                if not val_k[b, j]:
                    out_lat2[b, i, j] = math.nan
                    out_lon2[b, i, j] = math.nan
                    continue
                la2, lo2 = _dir_from_start(
                    la1,
                    lo1_w,
                    y_mu1,
                    x_mu1,
                    dist_n,
                    dist_s,
                    c2_mu1,
                    s2_mu1,
                    inv_xc1,
                    r_par1,
                    at_pole_start,
                    s_az_a[b, j],
                    c_az_a[b, j],
                    np.float64(s12[b, j]),
                )
                out_lat2[b, i, j] = la2
                out_lon2[b, i, j] = lo2
    else:
        for b in range(b_len):
            for i in range(m):
                la1 = np.float64(lat1[b, i])
                lo1 = np.float64(lon1[b, i])
                if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
                    for j in numba.prange(k):
                        out_lat2[b, i, j] = math.nan
                        out_lon2[b, i, j] = math.nan
                    continue
                y_phi1, x_phi1 = _sincosd_lat(la1)
                c2_p1 = (x_phi1 - y_phi1) * (x_phi1 + y_phi1)
                s2_p1 = x_phi1 * y_phi1
                y_mu1, x_mu1 = _convert_aux_cs(
                    mp1, mp2, mp3, mp4, mp5, mp6, y_phi1, x_phi1, c2_p1, s2_p1
                )
                colat_mu = math.atan2(x_mu1, abs(y_mu1))
                if y_mu1 >= 0.0:
                    dist_n, dist_s = colat_mu, _PI - colat_mu
                else:
                    dist_n, dist_s = _PI - colat_mu, colat_mu
                at_pole_start = x_phi1 == 0.0
                c2_mu1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
                s2_mu1 = x_mu1 * y_mu1
                xc1 = _convert_aux_cos_cs(
                    cm1, cm2, cm3, cm4, cm5, cm6, y_mu1, x_mu1, c2_mu1, s2_mu1
                )
                inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
                r_par1 = WGS84_A * x_phi1 / math.sqrt(1.0 - WGS84_E2 * y_phi1 * y_phi1)
                lo1_w = _wrap_lon180(lo1)
                for j in numba.prange(k):
                    if not val_k[b, j]:
                        out_lat2[b, i, j] = math.nan
                        out_lon2[b, i, j] = math.nan
                        continue
                    la2, lo2 = _dir_from_start(
                        la1,
                        lo1_w,
                        y_mu1,
                        x_mu1,
                        dist_n,
                        dist_s,
                        c2_mu1,
                        s2_mu1,
                        inv_xc1,
                        r_par1,
                        at_pole_start,
                        s_az_a[b, j],
                        c_az_a[b, j],
                        np.float64(s12[b, j]),
                    )
                    out_lat2[b, i, j] = la2
                    out_lon2[b, i, j] = lo2


# ---------------------------------------------------------------------------
# Zero-copy & broadcast-aware dispatch helpers
# ---------------------------------------------------------------------------


def _use_parallel(parallel: bool, n: int, parallel_threshold: int) -> bool:
    """Return True iff `prange` should be dispatched (guarded by active Numba thread count)."""
    return parallel and n >= parallel_threshold and int(numba.get_num_threads()) > 1


def _as_1d_nocopy(arr: NDArray[Any]) -> NDArray[Any]:
    """Return a read-only 1-D float64/float32 view without copying when possible.

    Preserves 1-D strided views (e.g. AoS `pts[:, 0]`) and `float32` arrays
    zero-copy, strips NumPy's `WARN_ON_WRITE` flag on `meshgrid(copy=False)` /
    `broadcast_arrays` views without mutating caller arrays, and widens inside
    Numba loops via `np.float64(...)`.
    """
    dt = arr.dtype
    if dt in _FLOAT_DTYPES:
        if arr.ndim == 1:
            view: NDArray[Any] = arr.view()
            view.flags.writeable = False
            return view
        if arr.flags.c_contiguous:
            view = arr.reshape(-1)
            if view is arr:
                view = arr.view()
            view.flags.writeable = False
            return view
    out: FloatArray = np.ascontiguousarray(np.ravel(arr), dtype=np.float64)
    out.flags.writeable = False
    return out


def _is_constant_array(arr: NDArray[Any]) -> bool:
    return arr.size == 1 or (arr.size > 0 and all(s == 0 for s in arr.strides))


def _extract_axis0_1d(arr: NDArray[Any], m: int) -> NDArray[Any] | None:
    if arr.ndim == 2 and arr.shape[0] == m and (arr.shape[1] == 1 or arr.strides[1] == 0):
        view: NDArray[Any] = arr[:, 0]
        view.flags.writeable = False
        return view
    return None


def _extract_axis1_1d(arr: NDArray[Any], k: int) -> NDArray[Any] | None:
    if arr.ndim == 1 and arr.shape[0] == k:
        view: NDArray[Any] = arr.view()
        view.flags.writeable = False
        return view
    if arr.ndim == 2 and arr.shape[1] == k and (arr.shape[0] == 1 or arr.strides[0] == 0):
        view = arr[0, :]
        view.flags.writeable = False
        return view
    return None


def _extract_axis1_or_const(arr: NDArray[Any], k: int) -> NDArray[Any] | None:
    res = _extract_axis1_1d(arr, k)
    if res is not None:
        return res
    if _is_constant_array(arr):
        dt = arr.dtype
        if dt in _FLOAT_DTYPES:
            return np.broadcast_to(arr.flat[0], (k,))
        return np.broadcast_to(np.float64(arr.flat[0]), (k,))
    return None


def _extract_axis0_or_const(arr: NDArray[Any], m: int) -> NDArray[Any] | None:
    res = _extract_axis0_1d(arr, m)
    if res is not None:
        return res
    if _is_constant_array(arr):
        dt = arr.dtype
        if dt in _FLOAT_DTYPES:
            return np.broadcast_to(arr.flat[0], (m,))
        return np.broadcast_to(np.float64(arr.flat[0]), (m,))
    return None


def _to_2d_readonly(arr_nd: NDArray[Any], b_len: int, last_dim: int) -> NDArray[Any]:
    """Flatten leading batch axes of `arr_nd` into a read-only `(b_len, last_dim)` view."""
    dt = arr_nd.dtype
    if dt in _FLOAT_DTYPES:
        if arr_nd.ndim == 2:
            view: NDArray[Any] = arr_nd.view()
            view.flags.writeable = False
            return view
        view = arr_nd.reshape((b_len, last_dim))
        if view is arr_nd:
            view = arr_nd.view()
        view.flags.writeable = False
        return view
    out: FloatArray = np.ascontiguousarray(arr_nd, dtype=np.float64).reshape((b_len, last_dim))
    out.flags.writeable = False
    return out


def _extract_batch_axis_m(
    arr: NDArray[Any], b_shape: tuple[int, ...], b_len: int, m_dim: int
) -> NDArray[Any] | None:
    """Return read-only `(b_len, m_dim)` if `arr` is constant along axis `-1`."""
    if arr.ndim == 0:
        dt = arr.dtype
        val = arr.flat[0] if dt in _FLOAT_DTYPES else np.float64(arr)
        return np.broadcast_to(val, (b_len, m_dim))
    if not (arr.shape[-1] == 1 or arr.strides[-1] == 0):
        return None
    sliced = arr[..., 0]
    target = (*b_shape, m_dim)
    if sliced.shape != target:
        sliced = np.broadcast_to(sliced, target)
    return _to_2d_readonly(sliced, b_len, m_dim)


def _extract_batch_axis_k(
    arr: NDArray[Any], b_shape: tuple[int, ...], b_len: int, k_dim: int
) -> NDArray[Any] | None:
    """Return read-only `(b_len, k_dim)` if `arr` is constant along axis `-2`."""
    if arr.ndim == 0:
        dt = arr.dtype
        val = arr.flat[0] if dt in _FLOAT_DTYPES else np.float64(arr)
        return np.broadcast_to(val, (b_len, k_dim))
    if arr.ndim == 1:
        sliced: NDArray[Any] = arr
    else:
        if not (arr.shape[-2] == 1 or arr.strides[-2] == 0):
            return None
        sliced = arr[..., 0, :]
    target = (*b_shape, k_dim)
    if sliced.shape != target:
        sliced = np.broadcast_to(sliced, target)
    return _to_2d_readonly(sliced, b_len, k_dim)


def _validate_out1(out: FloatArray, expected_shape: tuple[int, ...]) -> FloatArray:
    if not isinstance(out, np.ndarray):
        raise TypeError(f"out must be a numpy.ndarray, got {type(out).__name__}.")
    if out.dtype != _FLOAT64_DTYPE:
        raise ValueError(f"out must have dtype float64, got {out.dtype}.")
    if not out.flags.c_contiguous:
        raise ValueError("out must be C-contiguous.")
    if not out.flags.writeable:
        raise ValueError("out must be writeable.")
    if out.shape != expected_shape:
        raise ValueError(f"out shape {out.shape} does not match expected shape {expected_shape}.")
    return out


def _may_alias(a: NDArray[Any], b: NDArray[Any]) -> bool:
    if a is b:
        return True
    if type(a) is np.ndarray and type(b) is np.ndarray and a.base is None and b.base is None:
        return False
    return bool(np.may_share_memory(a, b))


def _validate_out2(
    out: tuple[FloatArray, FloatArray], expected_shape: tuple[int, ...]
) -> tuple[FloatArray, FloatArray]:
    if not isinstance(out, tuple) or len(out) != 2:
        raise TypeError("out must be a 2-tuple of float64 ndarrays.")
    out0 = _validate_out1(out[0], expected_shape)
    out1 = _validate_out1(out[1], expected_shape)
    if _may_alias(out0, out1):
        raise ValueError("out buffers must not share memory with each other.")
    return out0, out1


def _guard_alias4(
    a: NDArray[Any],
    b: NDArray[Any],
    c: NDArray[Any],
    d: NDArray[Any],
    outs: tuple[FloatArray, ...],
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any]]:
    if any(_may_alias(a, o) for o in outs):
        a = a.copy()
    if any(_may_alias(b, o) for o in outs):
        b = b.copy()
    if any(_may_alias(c, o) for o in outs):
        c = c.copy()
    if any(_may_alias(d, o) for o in outs):
        d = d.copy()
    return a, b, c, d


# ---------------------------------------------------------------------------
# Dedicated Distance, Azimuth & Polyline Numba loops (`fastmath=False, cache=True`)
# ---------------------------------------------------------------------------


@numba.njit(fastmath=False, nogil=True, cache=True)
def _rhumb_distance_loop(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    out_s12: FloatArray,
) -> None:
    n = lat1.size
    if n < 32:
        for i in range(n):
            out_s12[i] = _dist_elem(
                np.float64(lat1[i]), np.float64(lon1[i]), np.float64(lat2[i]), np.float64(lon2[i])
            )
    else:
        _dist_mt_range(lat1, lon1, lat2, lon2, out_s12, 0, n)


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _rhumb_distance_loop_parallel(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    out_s12: FloatArray,
) -> None:
    n = lat1.size
    if n < 256:
        for i in range(n):
            out_s12[i] = _dist_elem(
                np.float64(lat1[i]), np.float64(lon1[i]), np.float64(lat2[i]), np.float64(lon2[i])
            )
        return
    chunk = ((n // 64) + 127) & ~127
    if chunk < 128:
        chunk = 128
    elif chunk > 2048:
        chunk = 2048
    n_chunks = (n + chunk - 1) // chunk
    for c in numba.prange(n_chunks):
        lo = c * chunk
        hi = lo + chunk
        if hi > n:
            hi = n
        _dist_mt_range(lat1, lon1, lat2, lon2, out_s12, lo, hi)


@numba.njit(fastmath=False, nogil=True, cache=True)
def _dist_1tok_serial(
    la1: float, lo1: float, lat2: NDArray[Any], lon2: NDArray[Any], out_s12: FloatArray
) -> None:
    n = lat2.size
    if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
        for i in range(n):
            out_s12[i] = math.nan
        return
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    y1, x1 = _sincosd_lat(la1)
    c2_1 = (x1 - y1) * (x1 + y1)
    s2_1 = x1 * y1
    xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
    inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
    rem_neg_lo1 = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
    for i in range(n):
        la2 = np.float64(lat2[i])
        lo2 = np.float64(lon2[i])
        if not (abs(la2) <= 90.0 and (lo2 - lo2) == 0.0):
            out_s12[i] = math.nan
            continue
        y2, x2 = _sincosd_lat(la2)
        c2_2 = (x2 - y2) * (x2 + y2)
        s2_2 = x2 * y2
        xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
        inv_xc2 = 0.0 if xc2 == 0.0 else 1.0 / xc2
        rem_lo2 = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
        out_s12[i] = _dist_from_precomp(
            la1,
            lo1,
            rem_neg_lo1,
            y1,
            x1,
            c2_1,
            s2_1,
            xc1,
            inv_xc1,
            la2,
            lo2,
            rem_lo2,
            y2,
            x2,
            c2_2,
            s2_2,
            xc2,
            inv_xc2,
        )


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _dist_1tok_parallel(
    la1: float, lo1: float, lat2: NDArray[Any], lon2: NDArray[Any], out_s12: FloatArray
) -> None:
    n = lat2.size
    if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
        for i in numba.prange(n):
            out_s12[i] = math.nan
        return
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    y1, x1 = _sincosd_lat(la1)
    c2_1 = (x1 - y1) * (x1 + y1)
    s2_1 = x1 * y1
    xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
    inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
    rem_neg_lo1 = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
    for i in numba.prange(n):
        la2 = np.float64(lat2[i])
        lo2 = np.float64(lon2[i])
        if not (abs(la2) <= 90.0 and (lo2 - lo2) == 0.0):
            out_s12[i] = math.nan
            continue
        y2, x2 = _sincosd_lat(la2)
        c2_2 = (x2 - y2) * (x2 + y2)
        s2_2 = x2 * y2
        xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
        inv_xc2 = 0.0 if xc2 == 0.0 else 1.0 / xc2
        rem_lo2 = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
        out_s12[i] = _dist_from_precomp(
            la1,
            lo1,
            rem_neg_lo1,
            y1,
            x1,
            c2_1,
            s2_1,
            xc1,
            inv_xc1,
            la2,
            lo2,
            rem_lo2,
            y2,
            x2,
            c2_2,
            s2_2,
            xc2,
            inv_xc2,
        )


@numba.njit(fastmath=False, nogil=True, cache=True)
def _dist_kto1_serial(
    lat1: NDArray[Any], lon1: NDArray[Any], la2: float, lo2: float, out_s12: FloatArray
) -> None:
    n = lat1.size
    if not (abs(la2) <= 90.0 and (lo2 - lo2) == 0.0):
        for i in range(n):
            out_s12[i] = math.nan
        return
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    y2, x2 = _sincosd_lat(la2)
    c2_2 = (x2 - y2) * (x2 + y2)
    s2_2 = x2 * y2
    xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
    inv_xc2 = 0.0 if xc2 == 0.0 else 1.0 / xc2
    rem_lo2 = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
    for i in range(n):
        la1 = np.float64(lat1[i])
        lo1 = np.float64(lon1[i])
        if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
            out_s12[i] = math.nan
            continue
        y1, x1 = _sincosd_lat(la1)
        c2_1 = (x1 - y1) * (x1 + y1)
        s2_1 = x1 * y1
        xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
        inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
        rem_neg_lo1 = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
        out_s12[i] = _dist_from_precomp(
            la1,
            lo1,
            rem_neg_lo1,
            y1,
            x1,
            c2_1,
            s2_1,
            xc1,
            inv_xc1,
            la2,
            lo2,
            rem_lo2,
            y2,
            x2,
            c2_2,
            s2_2,
            xc2,
            inv_xc2,
        )


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _dist_kto1_parallel(
    lat1: NDArray[Any], lon1: NDArray[Any], la2: float, lo2: float, out_s12: FloatArray
) -> None:
    n = lat1.size
    if not (abs(la2) <= 90.0 and (lo2 - lo2) == 0.0):
        for i in numba.prange(n):
            out_s12[i] = math.nan
        return
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    y2, x2 = _sincosd_lat(la2)
    c2_2 = (x2 - y2) * (x2 + y2)
    s2_2 = x2 * y2
    xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
    inv_xc2 = 0.0 if xc2 == 0.0 else 1.0 / xc2
    rem_lo2 = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
    for i in numba.prange(n):
        la1 = np.float64(lat1[i])
        lo1 = np.float64(lon1[i])
        if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
            out_s12[i] = math.nan
            continue
        y1, x1 = _sincosd_lat(la1)
        c2_1 = (x1 - y1) * (x1 + y1)
        s2_1 = x1 * y1
        xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
        inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
        rem_neg_lo1 = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
        out_s12[i] = _dist_from_precomp(
            la1,
            lo1,
            rem_neg_lo1,
            y1,
            x1,
            c2_1,
            s2_1,
            xc1,
            inv_xc1,
            la2,
            lo2,
            rem_lo2,
            y2,
            x2,
            c2_2,
            s2_2,
            xc2,
            inv_xc2,
        )


@numba.njit(fastmath=False, nogil=True, cache=True)
def _dist_mxk_serial(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    out_s12: FloatArray,
) -> None:
    m = lat1.size
    k = lat2.size
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    y2_a = np.empty(k, dtype=np.float64)
    x2_a = np.empty(k, dtype=np.float64)
    c2_2a = np.empty(k, dtype=np.float64)
    s2_2a = np.empty(k, dtype=np.float64)
    xc2_a = np.empty(k, dtype=np.float64)
    ixc2_a = np.empty(k, dtype=np.float64)
    rlo2_a = np.empty(k, dtype=np.float64)
    val2_a = np.empty(k, dtype=np.bool_)
    for j in range(k):
        la2 = np.float64(lat2[j])
        lo2 = np.float64(lon2[j])
        v2 = abs(la2) <= 90.0 and (lo2 - lo2) == 0.0
        val2_a[j] = v2
        if v2:
            y2, x2 = _sincosd_lat(la2)
            c2_2 = (x2 - y2) * (x2 + y2)
            s2_2 = x2 * y2
            xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
            y2_a[j] = y2
            x2_a[j] = x2
            c2_2a[j] = c2_2
            s2_2a[j] = s2_2
            xc2_a[j] = xc2
            ixc2_a[j] = 0.0 if xc2 == 0.0 else 1.0 / xc2
            rlo2_a[j] = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
    for i in range(m):
        la1 = np.float64(lat1[i])
        lo1 = np.float64(lon1[i])
        if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
            for j in range(k):
                out_s12[i, j] = math.nan
            continue
        y1, x1 = _sincosd_lat(la1)
        c2_1 = (x1 - y1) * (x1 + y1)
        s2_1 = x1 * y1
        xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
        inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
        rnl1 = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
        for j in range(k):
            if not val2_a[j]:
                out_s12[i, j] = math.nan
                continue
            out_s12[i, j] = _dist_from_precomp(
                la1,
                lo1,
                rnl1,
                y1,
                x1,
                c2_1,
                s2_1,
                xc1,
                inv_xc1,
                np.float64(lat2[j]),
                np.float64(lon2[j]),
                rlo2_a[j],
                y2_a[j],
                x2_a[j],
                c2_2a[j],
                s2_2a[j],
                xc2_a[j],
                ixc2_a[j],
            )


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _dist_mxk_parallel(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    out_s12: FloatArray,
) -> None:
    m = lat1.size
    k = lat2.size
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    y2_a = np.empty(k, dtype=np.float64)
    x2_a = np.empty(k, dtype=np.float64)
    c2_2a = np.empty(k, dtype=np.float64)
    s2_2a = np.empty(k, dtype=np.float64)
    xc2_a = np.empty(k, dtype=np.float64)
    ixc2_a = np.empty(k, dtype=np.float64)
    rlo2_a = np.empty(k, dtype=np.float64)
    val2_a = np.empty(k, dtype=np.bool_)
    for j in numba.prange(k):
        la2 = np.float64(lat2[j])
        lo2 = np.float64(lon2[j])
        v2 = abs(la2) <= 90.0 and (lo2 - lo2) == 0.0
        val2_a[j] = v2
        if v2:
            y2, x2 = _sincosd_lat(la2)
            c2_2 = (x2 - y2) * (x2 + y2)
            s2_2 = x2 * y2
            xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
            y2_a[j] = y2
            x2_a[j] = x2
            c2_2a[j] = c2_2
            s2_2a[j] = s2_2
            xc2_a[j] = xc2
            ixc2_a[j] = 0.0 if xc2 == 0.0 else 1.0 / xc2
            rlo2_a[j] = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
    if m >= 64:
        for i in numba.prange(m):
            la1 = np.float64(lat1[i])
            lo1 = np.float64(lon1[i])
            if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
                for j in range(k):
                    out_s12[i, j] = math.nan
                continue
            y1, x1 = _sincosd_lat(la1)
            c2_1 = (x1 - y1) * (x1 + y1)
            s2_1 = x1 * y1
            xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
            inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
            rnl1 = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
            for j in range(k):
                if not val2_a[j]:
                    out_s12[i, j] = math.nan
                    continue
                out_s12[i, j] = _dist_from_precomp(
                    la1,
                    lo1,
                    rnl1,
                    y1,
                    x1,
                    c2_1,
                    s2_1,
                    xc1,
                    inv_xc1,
                    np.float64(lat2[j]),
                    np.float64(lon2[j]),
                    rlo2_a[j],
                    y2_a[j],
                    x2_a[j],
                    c2_2a[j],
                    s2_2a[j],
                    xc2_a[j],
                    ixc2_a[j],
                )
    else:
        for i in range(m):
            la1 = np.float64(lat1[i])
            lo1 = np.float64(lon1[i])
            if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
                for j in numba.prange(k):
                    out_s12[i, j] = math.nan
                continue
            y1, x1 = _sincosd_lat(la1)
            c2_1 = (x1 - y1) * (x1 + y1)
            s2_1 = x1 * y1
            xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
            inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
            rnl1 = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
            for j in numba.prange(k):
                if not val2_a[j]:
                    out_s12[i, j] = math.nan
                    continue
                out_s12[i, j] = _dist_from_precomp(
                    la1,
                    lo1,
                    rnl1,
                    y1,
                    x1,
                    c2_1,
                    s2_1,
                    xc1,
                    inv_xc1,
                    np.float64(lat2[j]),
                    np.float64(lon2[j]),
                    rlo2_a[j],
                    y2_a[j],
                    x2_a[j],
                    c2_2a[j],
                    s2_2a[j],
                    xc2_a[j],
                    ixc2_a[j],
                )


@numba.njit(fastmath=False, nogil=True, cache=True)
def _rhumb_azimuth_loop(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    out_azi: FloatArray,
) -> None:
    n = lat1.size
    for i in range(n):
        out_azi[i] = _azi_elem(
            np.float64(lat1[i]), np.float64(lon1[i]), np.float64(lat2[i]), np.float64(lon2[i])
        )


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _rhumb_azimuth_loop_parallel(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    out_azi: FloatArray,
) -> None:
    n = lat1.size
    for i in numba.prange(n):
        out_azi[i] = _azi_elem(
            np.float64(lat1[i]), np.float64(lon1[i]), np.float64(lat2[i]), np.float64(lon2[i])
        )


@numba.njit(fastmath=False, nogil=True, cache=True)
def _azi_1tok_serial(
    la1: float, lo1: float, lat2: NDArray[Any], lon2: NDArray[Any], out_azi: FloatArray
) -> None:
    n = lat2.size
    if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
        for i in range(n):
            out_azi[i] = math.nan
        return
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    y1, x1 = _sincosd_lat(la1)
    c2_1 = (x1 - y1) * (x1 + y1)
    s2_1 = x1 * y1
    xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
    inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
    rem_neg_lo1 = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
    for i in range(n):
        la2 = np.float64(lat2[i])
        lo2 = np.float64(lon2[i])
        if not (abs(la2) <= 90.0 and (lo2 - lo2) == 0.0):
            out_azi[i] = math.nan
            continue
        y2, x2 = _sincosd_lat(la2)
        c2_2 = (x2 - y2) * (x2 + y2)
        s2_2 = x2 * y2
        xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
        inv_xc2 = 0.0 if xc2 == 0.0 else 1.0 / xc2
        rem_lo2 = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
        out_azi[i] = _azi_from_precomp(
            la1,
            lo1,
            rem_neg_lo1,
            y1,
            x1,
            c2_1,
            s2_1,
            xc1,
            inv_xc1,
            la2,
            lo2,
            rem_lo2,
            y2,
            x2,
            c2_2,
            s2_2,
            xc2,
            inv_xc2,
        )


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _azi_1tok_parallel(
    la1: float, lo1: float, lat2: NDArray[Any], lon2: NDArray[Any], out_azi: FloatArray
) -> None:
    n = lat2.size
    if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
        for i in numba.prange(n):
            out_azi[i] = math.nan
        return
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    y1, x1 = _sincosd_lat(la1)
    c2_1 = (x1 - y1) * (x1 + y1)
    s2_1 = x1 * y1
    xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
    inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
    rem_neg_lo1 = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
    for i in numba.prange(n):
        la2 = np.float64(lat2[i])
        lo2 = np.float64(lon2[i])
        if not (abs(la2) <= 90.0 and (lo2 - lo2) == 0.0):
            out_azi[i] = math.nan
            continue
        y2, x2 = _sincosd_lat(la2)
        c2_2 = (x2 - y2) * (x2 + y2)
        s2_2 = x2 * y2
        xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
        inv_xc2 = 0.0 if xc2 == 0.0 else 1.0 / xc2
        rem_lo2 = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
        out_azi[i] = _azi_from_precomp(
            la1,
            lo1,
            rem_neg_lo1,
            y1,
            x1,
            c2_1,
            s2_1,
            xc1,
            inv_xc1,
            la2,
            lo2,
            rem_lo2,
            y2,
            x2,
            c2_2,
            s2_2,
            xc2,
            inv_xc2,
        )


@numba.njit(fastmath=False, nogil=True, cache=True)
def _azi_kto1_serial(
    lat1: NDArray[Any], lon1: NDArray[Any], la2: float, lo2: float, out_azi: FloatArray
) -> None:
    n = lat1.size
    if not (abs(la2) <= 90.0 and (lo2 - lo2) == 0.0):
        for i in range(n):
            out_azi[i] = math.nan
        return
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    y2, x2 = _sincosd_lat(la2)
    c2_2 = (x2 - y2) * (x2 + y2)
    s2_2 = x2 * y2
    xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
    inv_xc2 = 0.0 if xc2 == 0.0 else 1.0 / xc2
    rem_lo2 = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
    for i in range(n):
        la1 = np.float64(lat1[i])
        lo1 = np.float64(lon1[i])
        if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
            out_azi[i] = math.nan
            continue
        y1, x1 = _sincosd_lat(la1)
        c2_1 = (x1 - y1) * (x1 + y1)
        s2_1 = x1 * y1
        xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
        inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
        rem_neg_lo1 = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
        out_azi[i] = _azi_from_precomp(
            la1,
            lo1,
            rem_neg_lo1,
            y1,
            x1,
            c2_1,
            s2_1,
            xc1,
            inv_xc1,
            la2,
            lo2,
            rem_lo2,
            y2,
            x2,
            c2_2,
            s2_2,
            xc2,
            inv_xc2,
        )


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _azi_kto1_parallel(
    lat1: NDArray[Any], lon1: NDArray[Any], la2: float, lo2: float, out_azi: FloatArray
) -> None:
    n = lat1.size
    if not (abs(la2) <= 90.0 and (lo2 - lo2) == 0.0):
        for i in numba.prange(n):
            out_azi[i] = math.nan
        return
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    y2, x2 = _sincosd_lat(la2)
    c2_2 = (x2 - y2) * (x2 + y2)
    s2_2 = x2 * y2
    xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
    inv_xc2 = 0.0 if xc2 == 0.0 else 1.0 / xc2
    rem_lo2 = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
    for i in numba.prange(n):
        la1 = np.float64(lat1[i])
        lo1 = np.float64(lon1[i])
        if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
            out_azi[i] = math.nan
            continue
        y1, x1 = _sincosd_lat(la1)
        c2_1 = (x1 - y1) * (x1 + y1)
        s2_1 = x1 * y1
        xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
        inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
        rem_neg_lo1 = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
        out_azi[i] = _azi_from_precomp(
            la1,
            lo1,
            rem_neg_lo1,
            y1,
            x1,
            c2_1,
            s2_1,
            xc1,
            inv_xc1,
            la2,
            lo2,
            rem_lo2,
            y2,
            x2,
            c2_2,
            s2_2,
            xc2,
            inv_xc2,
        )


@numba.njit(fastmath=False, nogil=True, cache=True)
def _azi_mxk_serial(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    out_azi: FloatArray,
) -> None:
    m = lat1.size
    k = lat2.size
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    y2_a = np.empty(k, dtype=np.float64)
    x2_a = np.empty(k, dtype=np.float64)
    c2_2a = np.empty(k, dtype=np.float64)
    s2_2a = np.empty(k, dtype=np.float64)
    xc2_a = np.empty(k, dtype=np.float64)
    ixc2_a = np.empty(k, dtype=np.float64)
    rlo2_a = np.empty(k, dtype=np.float64)
    val2_a = np.empty(k, dtype=np.bool_)
    for j in range(k):
        la2 = np.float64(lat2[j])
        lo2 = np.float64(lon2[j])
        v2 = abs(la2) <= 90.0 and (lo2 - lo2) == 0.0
        val2_a[j] = v2
        if v2:
            y2, x2 = _sincosd_lat(la2)
            c2_2 = (x2 - y2) * (x2 + y2)
            s2_2 = x2 * y2
            xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
            y2_a[j] = y2
            x2_a[j] = x2
            c2_2a[j] = c2_2
            s2_2a[j] = s2_2
            xc2_a[j] = xc2
            ixc2_a[j] = 0.0 if xc2 == 0.0 else 1.0 / xc2
            rlo2_a[j] = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
    for i in range(m):
        la1 = np.float64(lat1[i])
        lo1 = np.float64(lon1[i])
        if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
            for j in range(k):
                out_azi[i, j] = math.nan
            continue
        y1, x1 = _sincosd_lat(la1)
        c2_1 = (x1 - y1) * (x1 + y1)
        s2_1 = x1 * y1
        xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
        inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
        rnl1 = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
        for j in range(k):
            if not val2_a[j]:
                out_azi[i, j] = math.nan
                continue
            out_azi[i, j] = _azi_from_precomp(
                la1,
                lo1,
                rnl1,
                y1,
                x1,
                c2_1,
                s2_1,
                xc1,
                inv_xc1,
                np.float64(lat2[j]),
                np.float64(lon2[j]),
                rlo2_a[j],
                y2_a[j],
                x2_a[j],
                c2_2a[j],
                s2_2a[j],
                xc2_a[j],
                ixc2_a[j],
            )


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _azi_mxk_parallel(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    out_azi: FloatArray,
) -> None:
    m = lat1.size
    k = lat2.size
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    y2_a = np.empty(k, dtype=np.float64)
    x2_a = np.empty(k, dtype=np.float64)
    c2_2a = np.empty(k, dtype=np.float64)
    s2_2a = np.empty(k, dtype=np.float64)
    xc2_a = np.empty(k, dtype=np.float64)
    ixc2_a = np.empty(k, dtype=np.float64)
    rlo2_a = np.empty(k, dtype=np.float64)
    val2_a = np.empty(k, dtype=np.bool_)
    for j in numba.prange(k):
        la2 = np.float64(lat2[j])
        lo2 = np.float64(lon2[j])
        v2 = abs(la2) <= 90.0 and (lo2 - lo2) == 0.0
        val2_a[j] = v2
        if v2:
            y2, x2 = _sincosd_lat(la2)
            c2_2 = (x2 - y2) * (x2 + y2)
            s2_2 = x2 * y2
            xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
            y2_a[j] = y2
            x2_a[j] = x2
            c2_2a[j] = c2_2
            s2_2a[j] = s2_2
            xc2_a[j] = xc2
            ixc2_a[j] = 0.0 if xc2 == 0.0 else 1.0 / xc2
            rlo2_a[j] = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
    if m >= 64:
        for i in numba.prange(m):
            la1 = np.float64(lat1[i])
            lo1 = np.float64(lon1[i])
            if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
                for j in range(k):
                    out_azi[i, j] = math.nan
                continue
            y1, x1 = _sincosd_lat(la1)
            c2_1 = (x1 - y1) * (x1 + y1)
            s2_1 = x1 * y1
            xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
            inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
            rnl1 = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
            for j in range(k):
                if not val2_a[j]:
                    out_azi[i, j] = math.nan
                    continue
                out_azi[i, j] = _azi_from_precomp(
                    la1,
                    lo1,
                    rnl1,
                    y1,
                    x1,
                    c2_1,
                    s2_1,
                    xc1,
                    inv_xc1,
                    np.float64(lat2[j]),
                    np.float64(lon2[j]),
                    rlo2_a[j],
                    y2_a[j],
                    x2_a[j],
                    c2_2a[j],
                    s2_2a[j],
                    xc2_a[j],
                    ixc2_a[j],
                )
    else:
        for i in range(m):
            la1 = np.float64(lat1[i])
            lo1 = np.float64(lon1[i])
            if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
                for j in numba.prange(k):
                    out_azi[i, j] = math.nan
                continue
            y1, x1 = _sincosd_lat(la1)
            c2_1 = (x1 - y1) * (x1 + y1)
            s2_1 = x1 * y1
            xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
            inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
            rnl1 = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
            for j in numba.prange(k):
                if not val2_a[j]:
                    out_azi[i, j] = math.nan
                    continue
                out_azi[i, j] = _azi_from_precomp(
                    la1,
                    lo1,
                    rnl1,
                    y1,
                    x1,
                    c2_1,
                    s2_1,
                    xc1,
                    inv_xc1,
                    np.float64(lat2[j]),
                    np.float64(lon2[j]),
                    rlo2_a[j],
                    y2_a[j],
                    x2_a[j],
                    c2_2a[j],
                    s2_2a[j],
                    xc2_a[j],
                    ixc2_a[j],
                )


@numba.njit(fastmath=False, nogil=True, cache=True)
def _rhumb_leg_lengths_serial(lats: NDArray[Any], lons: NDArray[Any], out: FloatArray) -> None:
    """Vertex-hoisted zero-temp-array polyline leg lengths (`O(M)` trig/auxlat)."""
    m = lats.size
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    la1 = np.float64(lats[0])
    lo1 = np.float64(lons[0])
    v1 = abs(la1) <= 90.0 and (lo1 - lo1) == 0.0
    if v1:
        y1, x1 = _sincosd_lat(la1)
        c2_1 = (x1 - y1) * (x1 + y1)
        s2_1 = x1 * y1
        xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
        inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
        rlo1 = lo1 if abs(lo1) <= 180.0 else _rem360_ieee(lo1)
    else:
        y1 = x1 = c2_1 = s2_1 = xc1 = inv_xc1 = rlo1 = 0.0

    for i in range(m - 1):
        la2 = np.float64(lats[i + 1])
        lo2 = np.float64(lons[i + 1])
        v2 = abs(la2) <= 90.0 and (lo2 - lo2) == 0.0
        if v2:
            y2, x2 = _sincosd_lat(la2)
            c2_2 = (x2 - y2) * (x2 + y2)
            s2_2 = x2 * y2
            xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
            inv_xc2 = 0.0 if xc2 == 0.0 else 1.0 / xc2
            rlo2 = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
        else:
            y2 = x2 = c2_2 = s2_2 = xc2 = inv_xc2 = rlo2 = 0.0

        if v1 and v2:
            out[i] = _dist_from_precomp(
                la1,
                lo1,
                -rlo1,
                y1,
                x1,
                c2_1,
                s2_1,
                xc1,
                inv_xc1,
                la2,
                lo2,
                rlo2,
                y2,
                x2,
                c2_2,
                s2_2,
                xc2,
                inv_xc2,
            )
        else:
            out[i] = math.nan

        la1, lo1, v1 = la2, lo2, v2
        y1, x1, c2_1, s2_1, xc1, inv_xc1, rlo1 = y2, x2, c2_2, s2_2, xc2, inv_xc2, rlo2


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _rhumb_leg_lengths_parallel(lats: NDArray[Any], lons: NDArray[Any], out: FloatArray) -> None:
    """Parallel vertex-hoisted polyline leg lengths (`O(M)` trig/auxlat)."""
    m = lats.size
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    y_a = np.empty(m, dtype=np.float64)
    x_a = np.empty(m, dtype=np.float64)
    c2_a = np.empty(m, dtype=np.float64)
    s2_a = np.empty(m, dtype=np.float64)
    xc_a = np.empty(m, dtype=np.float64)
    ixc_a = np.empty(m, dtype=np.float64)
    rlo_a = np.empty(m, dtype=np.float64)
    val_a = np.empty(m, dtype=np.bool_)
    for i in numba.prange(m):
        la = np.float64(lats[i])
        lo = np.float64(lons[i])
        v = abs(la) <= 90.0 and (lo - lo) == 0.0
        val_a[i] = v
        if v:
            yv, xv = _sincosd_lat(la)
            c2v = (xv - yv) * (xv + yv)
            s2v = xv * yv
            xcv = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, yv, xv, c2v, s2v)
            y_a[i] = yv
            x_a[i] = xv
            c2_a[i] = c2v
            s2_a[i] = s2v
            xc_a[i] = xcv
            ixc_a[i] = 0.0 if xcv == 0.0 else 1.0 / xcv
            rlo_a[i] = lo if abs(lo) <= 180.0 else _rem360_ieee(lo)

    for i in numba.prange(m - 1):
        if val_a[i] and val_a[i + 1]:
            out[i] = _dist_from_precomp(
                np.float64(lats[i]),
                np.float64(lons[i]),
                -rlo_a[i],
                y_a[i],
                x_a[i],
                c2_a[i],
                s2_a[i],
                xc_a[i],
                ixc_a[i],
                np.float64(lats[i + 1]),
                np.float64(lons[i + 1]),
                rlo_a[i + 1],
                y_a[i + 1],
                x_a[i + 1],
                c2_a[i + 1],
                s2_a[i + 1],
                xc_a[i + 1],
                ixc_a[i + 1],
            )
        else:
            out[i] = math.nan


@numba.njit(fastmath=False, nogil=True, cache=True)
def _rhumb_path_length_loop(lats: NDArray[Any], lons: NDArray[Any]) -> float:
    """Zero-temp-array scalar reduction for polyline path length."""
    m = lats.size
    if m <= 1:
        return 0.0
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    la1 = np.float64(lats[0])
    lo1 = np.float64(lons[0])
    if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0):
        return math.nan
    y1, x1 = _sincosd_lat(la1)
    c2_1 = (x1 - y1) * (x1 + y1)
    s2_1 = x1 * y1
    xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
    inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
    rlo1 = lo1 if abs(lo1) <= 180.0 else _rem360_ieee(lo1)
    total = 0.0
    comp = 0.0
    for i in range(m - 1):
        la2 = np.float64(lats[i + 1])
        lo2 = np.float64(lons[i + 1])
        if not (abs(la2) <= 90.0 and (lo2 - lo2) == 0.0):
            return math.nan
        y2, x2 = _sincosd_lat(la2)
        c2_2 = (x2 - y2) * (x2 + y2)
        s2_2 = x2 * y2
        xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
        inv_xc2 = 0.0 if xc2 == 0.0 else 1.0 / xc2
        rlo2 = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
        seg = _dist_from_precomp(
            la1,
            lo1,
            -rlo1,
            y1,
            x1,
            c2_1,
            s2_1,
            xc1,
            inv_xc1,
            la2,
            lo2,
            rlo2,
            y2,
            x2,
            c2_2,
            s2_2,
            xc2,
            inv_xc2,
        )
        t_sum = total + seg
        if abs(total) >= abs(seg):
            comp += (total - t_sum) + seg
        else:
            comp += (seg - t_sum) + total
        total = t_sum
        la1, lo1 = la2, lo2
        y1, x1, c2_1, s2_1, xc1, inv_xc1, rlo1 = y2, x2, c2_2, s2_2, xc2, inv_xc2, rlo2
    return (total + comp) + 0.0


def rhumb_inverse_numba(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> tuple[FloatArray, FloatArray]:
    """Numba-accelerated WGS84 inverse rhumb kernel (`fastmath=False`)."""
    # Fast path for matched-shape 1-D float64/float32 arrays (contiguous or strided)
    if (
        lat1.ndim == 1
        and lon1.ndim == 1
        and lat2.ndim == 1
        and lon2.ndim == 1
        and lat1.shape[0] == lon1.shape[0] == lat2.shape[0] == lon2.shape[0]
    ):
        n1 = lat1.shape[0]
        if out is not None:
            out_az1, out_s1 = _validate_out2(out, (n1,))
            lat1, lon1, lat2, lon2 = _guard_alias4(lat1, lon1, lat2, lon2, (out_az1, out_s1))
        if n1 == 0:
            if out is not None:
                return out_az1, out_s1
            empty1: FloatArray = np.empty(0, dtype=np.float64)
            return empty1, empty1.copy()
        use_par1 = _use_parallel(parallel, n1, parallel_threshold)
        if (
            out is None
            and not use_par1
            and lat1.flags.c_contiguous
            and lon1.flags.c_contiguous
            and lat2.flags.c_contiguous
            and lon2.flags.c_contiguous
            and (lat1.dtype == _FLOAT64_DTYPE or lat1.dtype == _FLOAT32_DTYPE)
            and (lon1.dtype == _FLOAT64_DTYPE or lon1.dtype == _FLOAT32_DTYPE)
            and (lat2.dtype == _FLOAT64_DTYPE or lat2.dtype == _FLOAT32_DTYPE)
            and (lon2.dtype == _FLOAT64_DTYPE or lon2.dtype == _FLOAT32_DTYPE)
        ):
            res_inv1: tuple[FloatArray, FloatArray] = _inv_1d_alloc_serial(lat1, lon1, lat2, lon2)
            return res_inv1
        if n1 == 1 or (
            (lat1.strides[0] != 0 or lon1.strides[0] != 0)
            and (lat2.strides[0] != 0 or lon2.strides[0] != 0)
        ):
            if out is None:
                out_az1 = np.empty(n1, dtype=np.float64)
                out_s1 = np.empty(n1, dtype=np.float64)
            loop1 = _rhumb_inverse_loop_parallel if use_par1 else _rhumb_inverse_loop
            loop1(
                _as_1d_nocopy(lat1),
                _as_1d_nocopy(lon1),
                _as_1d_nocopy(lat2),
                _as_1d_nocopy(lon2),
                out_az1,
                out_s1,
            )
            return out_az1, out_s1

    s1 = lat1.shape
    same_shape = s1 == lon1.shape == lat2.shape == lon2.shape
    out_shape = s1 if same_shape else np.broadcast_shapes(s1, lon1.shape, lat2.shape, lon2.shape)
    n = lat1.size if same_shape else math.prod(out_shape)
    out_pair: tuple[FloatArray, FloatArray] | None = None
    if out is not None:
        out_pair = _validate_out2(out, out_shape)
        lat1, lon1, lat2, lon2 = _guard_alias4(lat1, lon1, lat2, lon2, out_pair)
    if n == 0:
        if out_pair is not None:
            return out_pair
        empty: FloatArray = np.empty(out_shape, dtype=np.float64)
        return empty, empty.copy()

    use_par = _use_parallel(parallel, n, parallel_threshold)

    # 1 -> K start-point hoisted path (zero copies of lat1/lon1)
    if n > 1 and _is_constant_array(lat1) and _is_constant_array(lon1):
        ba2 = lat2 if lat2.shape == out_shape else np.broadcast_to(lat2, out_shape)
        bo2 = lon2 if lon2.shape == out_shape else np.broadcast_to(lon2, out_shape)
        out_azi = out_pair[0].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
        out_s12 = out_pair[1].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
        loop_1k = _inv_1tok_parallel if use_par else _inv_1tok_serial
        loop_1k(
            float(lat1.flat[0]),
            float(lon1.flat[0]),
            _as_1d_nocopy(ba2),
            _as_1d_nocopy(bo2),
            out_azi,
            out_s12,
        )
        if out_pair is not None:
            return out_pair
        return out_azi.reshape(out_shape), out_s12.reshape(out_shape)

    # K -> 1 destination-point hoisted fan-in path (zero copies of lat2/lon2)
    if n > 1 and _is_constant_array(lat2) and _is_constant_array(lon2):
        ba1 = lat1 if lat1.shape == out_shape else np.broadcast_to(lat1, out_shape)
        bo1 = lon1 if lon1.shape == out_shape else np.broadcast_to(lon1, out_shape)
        out_azi = out_pair[0].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
        out_s12 = out_pair[1].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
        loop_k1 = _inv_kto1_parallel if use_par else _inv_kto1_serial
        loop_k1(
            _as_1d_nocopy(ba1),
            _as_1d_nocopy(bo1),
            float(lat2.flat[0]),
            float(lon2.flat[0]),
            out_azi,
            out_s12,
        )
        if out_pair is not None:
            return out_pair
        return out_azi.reshape(out_shape), out_s12.reshape(out_shape)

    # 2-D pairwise matrices: (M, 1) x (1, K) (`ij`) and (1, K) x (M, 1) (`xy`)
    if len(out_shape) == 2 and out_shape[0] >= 2 and out_shape[1] >= 2:
        m_dim, k_dim = out_shape
        la1_1d = _extract_axis0_1d(lat1, m_dim)
        lo1_1d = _extract_axis0_1d(lon1, m_dim)
        la2_1d = _extract_axis1_1d(lat2, k_dim)
        lo2_1d = _extract_axis1_1d(lon2, k_dim)
        if la1_1d is not None and lo1_1d is not None and la2_1d is not None and lo2_1d is not None:
            out_azi_2d: FloatArray = (
                out_pair[0] if out_pair is not None else np.empty((m_dim, k_dim), dtype=np.float64)
            )
            out_s12_2d: FloatArray = (
                out_pair[1] if out_pair is not None else np.empty((m_dim, k_dim), dtype=np.float64)
            )
            loop_mk = _inv_mxk_parallel if use_par else _inv_mxk_serial
            loop_mk(
                _as_1d_nocopy(la1_1d),
                _as_1d_nocopy(lo1_1d),
                _as_1d_nocopy(la2_1d),
                _as_1d_nocopy(lo2_1d),
                out_azi_2d,
                out_s12_2d,
            )
            return out_azi_2d, out_s12_2d

        la1_k = _extract_axis1_1d(lat1, k_dim)
        lo1_k = _extract_axis1_1d(lon1, k_dim)
        la2_m = _extract_axis0_1d(lat2, m_dim)
        lo2_m = _extract_axis0_1d(lon2, m_dim)
        if la1_k is not None and lo1_k is not None and la2_m is not None and lo2_m is not None:
            out_azi_2d = (
                out_pair[0] if out_pair is not None else np.empty((m_dim, k_dim), dtype=np.float64)
            )
            out_s12_2d = (
                out_pair[1] if out_pair is not None else np.empty((m_dim, k_dim), dtype=np.float64)
            )
            loop_xy = _inv_mxk_xy_parallel if use_par else _inv_mxk_xy_serial
            loop_xy(
                _as_1d_nocopy(la1_k),
                _as_1d_nocopy(lo1_k),
                _as_1d_nocopy(la2_m),
                _as_1d_nocopy(lo2_m),
                out_azi_2d,
                out_s12_2d,
            )
            return out_azi_2d, out_s12_2d

    # Batched N-D pairwise matrices: (..., M, 1) x (..., 1, K) and (..., 1, K) x (..., M, 1)
    if len(out_shape) >= 3 and out_shape[-2] >= 2 and out_shape[-1] >= 2:
        b_shape = out_shape[:-2]
        b_len = math.prod(b_shape)
        m_dim, k_dim = out_shape[-2], out_shape[-1]
        la1_bm = _extract_batch_axis_m(lat1, b_shape, b_len, m_dim)
        lo1_bm = _extract_batch_axis_m(lon1, b_shape, b_len, m_dim)
        la2_bk = _extract_batch_axis_k(lat2, b_shape, b_len, k_dim)
        lo2_bk = _extract_batch_axis_k(lon2, b_shape, b_len, k_dim)
        if la1_bm is not None and lo1_bm is not None and la2_bk is not None and lo2_bk is not None:
            out_az_3d: FloatArray = (
                out_pair[0].reshape((b_len, m_dim, k_dim))
                if out_pair is not None
                else np.empty((b_len, m_dim, k_dim), dtype=np.float64)
            )
            out_s_3d: FloatArray = (
                out_pair[1].reshape((b_len, m_dim, k_dim))
                if out_pair is not None
                else np.empty((b_len, m_dim, k_dim), dtype=np.float64)
            )
            loop_bmk = _inv_bmk_parallel if use_par else _inv_bmk_serial
            loop_bmk(la1_bm, lo1_bm, la2_bk, lo2_bk, out_az_3d, out_s_3d)
            if out_pair is not None:
                return out_pair
            return out_az_3d.reshape(out_shape), out_s_3d.reshape(out_shape)

        la1_bk = _extract_batch_axis_k(lat1, b_shape, b_len, k_dim)
        lo1_bk = _extract_batch_axis_k(lon1, b_shape, b_len, k_dim)
        la2_bm = _extract_batch_axis_m(lat2, b_shape, b_len, m_dim)
        lo2_bm = _extract_batch_axis_m(lon2, b_shape, b_len, m_dim)
        if la1_bk is not None and lo1_bk is not None and la2_bm is not None and lo2_bm is not None:
            out_az_bkm: FloatArray = np.empty((b_len, k_dim, m_dim), dtype=np.float64)
            out_s_bkm: FloatArray = np.empty((b_len, k_dim, m_dim), dtype=np.float64)
            loop_bmk = _inv_bmk_parallel if use_par else _inv_bmk_serial
            loop_bmk(la1_bk, lo1_bk, la2_bm, lo2_bm, out_az_bkm, out_s_bkm)
            if out_pair is not None:
                out_pair[0].reshape((b_len, m_dim, k_dim))[:] = out_az_bkm.swapaxes(-2, -1)
                out_pair[1].reshape((b_len, m_dim, k_dim))[:] = out_s_bkm.swapaxes(-2, -1)
                return out_pair
            az_out: FloatArray = np.ascontiguousarray(out_az_bkm.swapaxes(-2, -1))
            s_out: FloatArray = np.ascontiguousarray(out_s_bkm.swapaxes(-2, -1))
            return az_out.reshape(out_shape), s_out.reshape(out_shape)

    # General matching / arbitrary broadcast shapes
    if same_shape:
        ba1, bo1, ba2, bo2 = lat1, lon1, lat2, lon2
    else:
        ba1, bo1, ba2, bo2 = np.broadcast_arrays(lat1, lon1, lat2, lon2)

    out_azi = out_pair[0].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
    out_s12 = out_pair[1].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
    loop = _rhumb_inverse_loop_parallel if use_par else _rhumb_inverse_loop
    loop(
        _as_1d_nocopy(ba1),
        _as_1d_nocopy(bo1),
        _as_1d_nocopy(ba2),
        _as_1d_nocopy(bo2),
        out_azi,
        out_s12,
    )
    if out_pair is not None:
        return out_pair
    return out_azi.reshape(out_shape), out_s12.reshape(out_shape)


def rhumb_direct_numba(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    azi: NDArray[Any],
    s12: NDArray[Any],
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> tuple[FloatArray, FloatArray]:
    """Numba-accelerated WGS84 direct rhumb kernel (`fastmath=False`)."""
    # Fast path for matched-shape 1-D float64/float32 arrays (contiguous or strided)
    if (
        lat1.ndim == 1
        and lon1.ndim == 1
        and azi.ndim == 1
        and s12.ndim == 1
        and lat1.shape[0] == lon1.shape[0] == azi.shape[0] == s12.shape[0]
    ):
        n1 = lat1.shape[0]
        if out is not None:
            out_la1, out_lo1 = _validate_out2(out, (n1,))
            lat1, lon1, azi, s12 = _guard_alias4(lat1, lon1, azi, s12, (out_la1, out_lo1))
        if n1 == 0:
            if out is not None:
                return out_la1, out_lo1
            empty1: FloatArray = np.empty(0, dtype=np.float64)
            return empty1, empty1.copy()
        use_par1 = _use_parallel(parallel, n1, parallel_threshold)
        if (
            out is None
            and not use_par1
            and lat1.flags.c_contiguous
            and lon1.flags.c_contiguous
            and azi.flags.c_contiguous
            and s12.flags.c_contiguous
            and (lat1.dtype == _FLOAT64_DTYPE or lat1.dtype == _FLOAT32_DTYPE)
            and (lon1.dtype == _FLOAT64_DTYPE or lon1.dtype == _FLOAT32_DTYPE)
            and (azi.dtype == _FLOAT64_DTYPE or azi.dtype == _FLOAT32_DTYPE)
            and (s12.dtype == _FLOAT64_DTYPE or s12.dtype == _FLOAT32_DTYPE)
        ):
            res_dir1: tuple[FloatArray, FloatArray] = _dir_1d_alloc_serial(lat1, lon1, azi, s12)
            return res_dir1
        if n1 == 1 or lat1.strides[0] != 0 or lon1.strides[0] != 0:
            if out is None:
                out_la1 = np.empty(n1, dtype=np.float64)
                out_lo1 = np.empty(n1, dtype=np.float64)
            loop1 = _rhumb_direct_loop_parallel if use_par1 else _rhumb_direct_loop
            loop1(
                _as_1d_nocopy(lat1),
                _as_1d_nocopy(lon1),
                _as_1d_nocopy(azi),
                _as_1d_nocopy(s12),
                out_la1,
                out_lo1,
            )
            return out_la1, out_lo1

    s1 = lat1.shape
    same_shape = s1 == lon1.shape == azi.shape == s12.shape
    out_shape = s1 if same_shape else np.broadcast_shapes(s1, lon1.shape, azi.shape, s12.shape)
    n = lat1.size if same_shape else math.prod(out_shape)
    out_pair: tuple[FloatArray, FloatArray] | None = None
    if out is not None:
        out_pair = _validate_out2(out, out_shape)
        lat1, lon1, azi, s12 = _guard_alias4(lat1, lon1, azi, s12, out_pair)
    if n == 0:
        if out_pair is not None:
            return out_pair
        empty: FloatArray = np.empty(out_shape, dtype=np.float64)
        return empty, empty.copy()

    use_par = _use_parallel(parallel, n, parallel_threshold)

    # 1 -> K start-point hoisted path (plus optional scalar-azi hoisting)
    if n > 1 and _is_constant_array(lat1) and _is_constant_array(lon1):
        out_lat2 = (
            out_pair[0].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
        )
        out_lon2 = (
            out_pair[1].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
        )
        bdist = s12 if s12.shape == out_shape else np.broadcast_to(s12, out_shape)
        if _is_constant_array(azi):
            loop_1k_az = _dir_1tok_const_azi_parallel if use_par else _dir_1tok_const_azi_serial
            loop_1k_az(
                float(lat1.flat[0]),
                float(lon1.flat[0]),
                float(azi.flat[0]),
                _as_1d_nocopy(bdist),
                out_lat2,
                out_lon2,
            )
            if out_pair is not None:
                return out_pair
            return out_lat2.reshape(out_shape), out_lon2.reshape(out_shape)

        baz = azi if azi.shape == out_shape else np.broadcast_to(azi, out_shape)
        loop_1k = _dir_1tok_parallel if use_par else _dir_1tok_serial
        loop_1k(
            float(lat1.flat[0]),
            float(lon1.flat[0]),
            _as_1d_nocopy(baz),
            _as_1d_nocopy(bdist),
            out_lat2,
            out_lon2,
        )
        if out_pair is not None:
            return out_pair
        return out_lat2.reshape(out_shape), out_lon2.reshape(out_shape)

    # 2-D matrix hoisted paths: (M, 1) x (1, K)/scalar (`ij`) and (1, K) x (M, 1)/scalar (`xy`)
    if len(out_shape) == 2 and out_shape[0] >= 2 and out_shape[1] >= 2:
        m_dim, k_dim = out_shape
        la1_1d = _extract_axis0_1d(lat1, m_dim)
        lo1_1d = _extract_axis0_1d(lon1, m_dim)
        az_1d = _extract_axis1_or_const(azi, k_dim)
        s_1d = _extract_axis1_or_const(s12, k_dim)
        if la1_1d is not None and lo1_1d is not None and az_1d is not None and s_1d is not None:
            out_lat2_2d: FloatArray = (
                out_pair[0] if out_pair is not None else np.empty((m_dim, k_dim), dtype=np.float64)
            )
            out_lon2_2d: FloatArray = (
                out_pair[1] if out_pair is not None else np.empty((m_dim, k_dim), dtype=np.float64)
            )
            loop_mk = _dir_mxk_parallel if use_par else _dir_mxk_serial
            loop_mk(
                _as_1d_nocopy(la1_1d),
                _as_1d_nocopy(lo1_1d),
                _as_1d_nocopy(az_1d),
                _as_1d_nocopy(s_1d),
                out_lat2_2d,
                out_lon2_2d,
            )
            return out_lat2_2d, out_lon2_2d

        la1_k = _extract_axis1_1d(lat1, k_dim)
        lo1_k = _extract_axis1_1d(lon1, k_dim)
        az_m = _extract_axis0_or_const(azi, m_dim)
        s_m = _extract_axis0_or_const(s12, m_dim)
        if la1_k is not None and lo1_k is not None and az_m is not None and s_m is not None:
            out_lat2_2d = (
                out_pair[0] if out_pair is not None else np.empty((m_dim, k_dim), dtype=np.float64)
            )
            out_lon2_2d = (
                out_pair[1] if out_pair is not None else np.empty((m_dim, k_dim), dtype=np.float64)
            )
            loop_xy = _dir_mxk_xy_parallel if use_par else _dir_mxk_xy_serial
            loop_xy(
                _as_1d_nocopy(la1_k),
                _as_1d_nocopy(lo1_k),
                _as_1d_nocopy(az_m),
                _as_1d_nocopy(s_m),
                out_lat2_2d,
                out_lon2_2d,
            )
            return out_lat2_2d, out_lon2_2d

    # Batched N-D hoisted paths: (..., M, 1) x (..., 1, K)/scalar and (..., 1, K) x (..., M, 1)
    if len(out_shape) >= 3 and out_shape[-2] >= 2 and out_shape[-1] >= 2:
        b_shape = out_shape[:-2]
        b_len = math.prod(b_shape)
        m_dim, k_dim = out_shape[-2], out_shape[-1]
        la1_bm = _extract_batch_axis_m(lat1, b_shape, b_len, m_dim)
        lo1_bm = _extract_batch_axis_m(lon1, b_shape, b_len, m_dim)
        az_bk = _extract_batch_axis_k(azi, b_shape, b_len, k_dim)
        s_bk = _extract_batch_axis_k(s12, b_shape, b_len, k_dim)
        if la1_bm is not None and lo1_bm is not None and az_bk is not None and s_bk is not None:
            out_la_3d: FloatArray = (
                out_pair[0].reshape((b_len, m_dim, k_dim))
                if out_pair is not None
                else np.empty((b_len, m_dim, k_dim), dtype=np.float64)
            )
            out_lo_3d: FloatArray = (
                out_pair[1].reshape((b_len, m_dim, k_dim))
                if out_pair is not None
                else np.empty((b_len, m_dim, k_dim), dtype=np.float64)
            )
            loop_bmk = _dir_bmk_parallel if use_par else _dir_bmk_serial
            loop_bmk(la1_bm, lo1_bm, az_bk, s_bk, out_la_3d, out_lo_3d)
            if out_pair is not None:
                return out_pair
            return out_la_3d.reshape(out_shape), out_lo_3d.reshape(out_shape)

        la1_bk = _extract_batch_axis_k(lat1, b_shape, b_len, k_dim)
        lo1_bk = _extract_batch_axis_k(lon1, b_shape, b_len, k_dim)
        az_bm = _extract_batch_axis_m(azi, b_shape, b_len, m_dim)
        s_bm = _extract_batch_axis_m(s12, b_shape, b_len, m_dim)
        if la1_bk is not None and lo1_bk is not None and az_bm is not None and s_bm is not None:
            out_la_bkm: FloatArray = np.empty((b_len, k_dim, m_dim), dtype=np.float64)
            out_lo_bkm: FloatArray = np.empty((b_len, k_dim, m_dim), dtype=np.float64)
            loop_bmk = _dir_bmk_parallel if use_par else _dir_bmk_serial
            loop_bmk(la1_bk, lo1_bk, az_bm, s_bm, out_la_bkm, out_lo_bkm)
            if out_pair is not None:
                out_pair[0].reshape((b_len, m_dim, k_dim))[:] = out_la_bkm.swapaxes(-2, -1)
                out_pair[1].reshape((b_len, m_dim, k_dim))[:] = out_lo_bkm.swapaxes(-2, -1)
                return out_pair
            la_out: FloatArray = np.ascontiguousarray(out_la_bkm.swapaxes(-2, -1))
            lo_out: FloatArray = np.ascontiguousarray(out_lo_bkm.swapaxes(-2, -1))
            return la_out.reshape(out_shape), lo_out.reshape(out_shape)

    if same_shape:
        ba1, bo1, baz, bdist = lat1, lon1, azi, s12
    else:
        ba1, bo1, baz, bdist = np.broadcast_arrays(lat1, lon1, azi, s12)

    out_lat2 = out_pair[0].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
    out_lon2 = out_pair[1].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
    loop = _rhumb_direct_loop_parallel if use_par else _rhumb_direct_loop
    loop(
        _as_1d_nocopy(ba1),
        _as_1d_nocopy(bo1),
        _as_1d_nocopy(baz),
        _as_1d_nocopy(bdist),
        out_lat2,
        out_lon2,
    )
    if out_pair is not None:
        return out_pair
    return out_lat2.reshape(out_shape), out_lon2.reshape(out_shape)


def rhumb_distance_numba(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    *,
    out: FloatArray | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> FloatArray:
    """Numba-accelerated distance-only WGS84 rhumb kernel (`fastmath=False`)."""
    if (
        lat1.ndim == 1
        and lon1.ndim == 1
        and lat2.ndim == 1
        and lon2.ndim == 1
        and lat1.shape[0] == lon1.shape[0] == lat2.shape[0] == lon2.shape[0]
    ):
        n1 = lat1.shape[0]
        if out is not None:
            out_s1 = _validate_out1(out, (n1,))
            lat1, lon1, lat2, lon2 = _guard_alias4(lat1, lon1, lat2, lon2, (out_s1,))
        if n1 == 0:
            return out_s1 if out is not None else np.empty(0, dtype=np.float64)
        use_par1 = _use_parallel(parallel, n1, parallel_threshold)
        if (
            out is None
            and not use_par1
            and lat1.flags.c_contiguous
            and lon1.flags.c_contiguous
            and lat2.flags.c_contiguous
            and lon2.flags.c_contiguous
            and (lat1.dtype == _FLOAT64_DTYPE or lat1.dtype == _FLOAT32_DTYPE)
            and (lon1.dtype == _FLOAT64_DTYPE or lon1.dtype == _FLOAT32_DTYPE)
            and (lat2.dtype == _FLOAT64_DTYPE or lat2.dtype == _FLOAT32_DTYPE)
            and (lon2.dtype == _FLOAT64_DTYPE or lon2.dtype == _FLOAT32_DTYPE)
        ):
            res_dist1: FloatArray = _dist_1d_alloc_serial(lat1, lon1, lat2, lon2)
            return res_dist1
        if n1 == 1 or (
            (lat1.strides[0] != 0 or lon1.strides[0] != 0)
            and (lat2.strides[0] != 0 or lon2.strides[0] != 0)
        ):
            if out is None:
                out_s1 = np.empty(n1, dtype=np.float64)
            loop1 = _rhumb_distance_loop_parallel if use_par1 else _rhumb_distance_loop
            loop1(
                _as_1d_nocopy(lat1),
                _as_1d_nocopy(lon1),
                _as_1d_nocopy(lat2),
                _as_1d_nocopy(lon2),
                out_s1,
            )
            return out_s1

    s1 = lat1.shape
    same_shape = s1 == lon1.shape == lat2.shape == lon2.shape
    out_shape = s1 if same_shape else np.broadcast_shapes(s1, lon1.shape, lat2.shape, lon2.shape)
    n = lat1.size if same_shape else math.prod(out_shape)
    out_arr: FloatArray | None = None
    if out is not None:
        out_arr = _validate_out1(out, out_shape)
        lat1, lon1, lat2, lon2 = _guard_alias4(lat1, lon1, lat2, lon2, (out_arr,))
    if n == 0:
        return out_arr if out_arr is not None else np.empty(out_shape, dtype=np.float64)

    use_par = _use_parallel(parallel, n, parallel_threshold)

    if n > 1 and _is_constant_array(lat1) and _is_constant_array(lon1):
        ba2 = lat2 if lat2.shape == out_shape else np.broadcast_to(lat2, out_shape)
        bo2 = lon2 if lon2.shape == out_shape else np.broadcast_to(lon2, out_shape)
        out_s12 = out_arr.reshape(-1) if out_arr is not None else np.empty(n, dtype=np.float64)
        loop_1k = _dist_1tok_parallel if use_par else _dist_1tok_serial
        loop_1k(
            float(lat1.flat[0]),
            float(lon1.flat[0]),
            _as_1d_nocopy(ba2),
            _as_1d_nocopy(bo2),
            out_s12,
        )
        return out_arr if out_arr is not None else out_s12.reshape(out_shape)

    if n > 1 and _is_constant_array(lat2) and _is_constant_array(lon2):
        ba1 = lat1 if lat1.shape == out_shape else np.broadcast_to(lat1, out_shape)
        bo1 = lon1 if lon1.shape == out_shape else np.broadcast_to(lon1, out_shape)
        out_s12 = out_arr.reshape(-1) if out_arr is not None else np.empty(n, dtype=np.float64)
        loop_k1 = _dist_kto1_parallel if use_par else _dist_kto1_serial
        loop_k1(
            _as_1d_nocopy(ba1),
            _as_1d_nocopy(bo1),
            float(lat2.flat[0]),
            float(lon2.flat[0]),
            out_s12,
        )
        return out_arr if out_arr is not None else out_s12.reshape(out_shape)

    if len(out_shape) == 2 and out_shape[0] >= 2 and out_shape[1] >= 2:
        m_dim, k_dim = out_shape
        la1_1d = _extract_axis0_1d(lat1, m_dim)
        lo1_1d = _extract_axis0_1d(lon1, m_dim)
        la2_1d = _extract_axis1_1d(lat2, k_dim)
        lo2_1d = _extract_axis1_1d(lon2, k_dim)
        if la1_1d is not None and lo1_1d is not None and la2_1d is not None and lo2_1d is not None:
            out_s12_2d: FloatArray = (
                out_arr if out_arr is not None else np.empty((m_dim, k_dim), dtype=np.float64)
            )
            loop_mk = _dist_mxk_parallel if use_par else _dist_mxk_serial
            loop_mk(
                _as_1d_nocopy(la1_1d),
                _as_1d_nocopy(lo1_1d),
                _as_1d_nocopy(la2_1d),
                _as_1d_nocopy(lo2_1d),
                out_s12_2d,
            )
            return out_s12_2d

    if same_shape:
        ba1, bo1, ba2, bo2 = lat1, lon1, lat2, lon2
    else:
        ba1, bo1, ba2, bo2 = np.broadcast_arrays(lat1, lon1, lat2, lon2)

    out_s12 = out_arr.reshape(-1) if out_arr is not None else np.empty(n, dtype=np.float64)
    loop = _rhumb_distance_loop_parallel if use_par else _rhumb_distance_loop
    loop(
        _as_1d_nocopy(ba1),
        _as_1d_nocopy(bo1),
        _as_1d_nocopy(ba2),
        _as_1d_nocopy(bo2),
        out_s12,
    )
    return out_arr if out_arr is not None else out_s12.reshape(out_shape)


def rhumb_azimuth_numba(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    *,
    out: FloatArray | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> FloatArray:
    """Numba-accelerated azimuth-only WGS84 rhumb kernel (`fastmath=False`)."""
    if (
        lat1.ndim == 1
        and lon1.ndim == 1
        and lat2.ndim == 1
        and lon2.ndim == 1
        and lat1.shape[0] == lon1.shape[0] == lat2.shape[0] == lon2.shape[0]
    ):
        n1 = lat1.shape[0]
        if out is not None:
            out_az1 = _validate_out1(out, (n1,))
            lat1, lon1, lat2, lon2 = _guard_alias4(lat1, lon1, lat2, lon2, (out_az1,))
        if n1 == 0:
            return out_az1 if out is not None else np.empty(0, dtype=np.float64)
        use_par1 = _use_parallel(parallel, n1, parallel_threshold)
        if (
            out is None
            and not use_par1
            and lat1.flags.c_contiguous
            and lon1.flags.c_contiguous
            and lat2.flags.c_contiguous
            and lon2.flags.c_contiguous
            and (lat1.dtype == _FLOAT64_DTYPE or lat1.dtype == _FLOAT32_DTYPE)
            and (lon1.dtype == _FLOAT64_DTYPE or lon1.dtype == _FLOAT32_DTYPE)
            and (lat2.dtype == _FLOAT64_DTYPE or lat2.dtype == _FLOAT32_DTYPE)
            and (lon2.dtype == _FLOAT64_DTYPE or lon2.dtype == _FLOAT32_DTYPE)
        ):
            res_azi1: FloatArray = _azi_1d_alloc_serial(lat1, lon1, lat2, lon2)
            return res_azi1
        if n1 == 1 or (
            (lat1.strides[0] != 0 or lon1.strides[0] != 0)
            and (lat2.strides[0] != 0 or lon2.strides[0] != 0)
        ):
            if out is None:
                out_az1 = np.empty(n1, dtype=np.float64)
            loop1 = _rhumb_azimuth_loop_parallel if use_par1 else _rhumb_azimuth_loop
            loop1(
                _as_1d_nocopy(lat1),
                _as_1d_nocopy(lon1),
                _as_1d_nocopy(lat2),
                _as_1d_nocopy(lon2),
                out_az1,
            )
            return out_az1

    s1 = lat1.shape
    same_shape = s1 == lon1.shape == lat2.shape == lon2.shape
    out_shape = s1 if same_shape else np.broadcast_shapes(s1, lon1.shape, lat2.shape, lon2.shape)
    n = lat1.size if same_shape else math.prod(out_shape)
    out_arr: FloatArray | None = None
    if out is not None:
        out_arr = _validate_out1(out, out_shape)
        lat1, lon1, lat2, lon2 = _guard_alias4(lat1, lon1, lat2, lon2, (out_arr,))
    if n == 0:
        return out_arr if out_arr is not None else np.empty(out_shape, dtype=np.float64)

    use_par = _use_parallel(parallel, n, parallel_threshold)

    if n > 1 and _is_constant_array(lat1) and _is_constant_array(lon1):
        ba2 = lat2 if lat2.shape == out_shape else np.broadcast_to(lat2, out_shape)
        bo2 = lon2 if lon2.shape == out_shape else np.broadcast_to(lon2, out_shape)
        out_azi = out_arr.reshape(-1) if out_arr is not None else np.empty(n, dtype=np.float64)
        loop_1k = _azi_1tok_parallel if use_par else _azi_1tok_serial
        loop_1k(
            float(lat1.flat[0]),
            float(lon1.flat[0]),
            _as_1d_nocopy(ba2),
            _as_1d_nocopy(bo2),
            out_azi,
        )
        return out_arr if out_arr is not None else out_azi.reshape(out_shape)

    if n > 1 and _is_constant_array(lat2) and _is_constant_array(lon2):
        ba1 = lat1 if lat1.shape == out_shape else np.broadcast_to(lat1, out_shape)
        bo1 = lon1 if lon1.shape == out_shape else np.broadcast_to(lon1, out_shape)
        out_azi = out_arr.reshape(-1) if out_arr is not None else np.empty(n, dtype=np.float64)
        loop_k1 = _azi_kto1_parallel if use_par else _azi_kto1_serial
        loop_k1(
            _as_1d_nocopy(ba1),
            _as_1d_nocopy(bo1),
            float(lat2.flat[0]),
            float(lon2.flat[0]),
            out_azi,
        )
        return out_arr if out_arr is not None else out_azi.reshape(out_shape)

    if len(out_shape) == 2 and out_shape[0] >= 2 and out_shape[1] >= 2:
        m_dim, k_dim = out_shape
        la1_1d = _extract_axis0_1d(lat1, m_dim)
        lo1_1d = _extract_axis0_1d(lon1, m_dim)
        la2_1d = _extract_axis1_1d(lat2, k_dim)
        lo2_1d = _extract_axis1_1d(lon2, k_dim)
        if la1_1d is not None and lo1_1d is not None and la2_1d is not None and lo2_1d is not None:
            out_azi_2d: FloatArray = (
                out_arr if out_arr is not None else np.empty((m_dim, k_dim), dtype=np.float64)
            )
            loop_mk = _azi_mxk_parallel if use_par else _azi_mxk_serial
            loop_mk(
                _as_1d_nocopy(la1_1d),
                _as_1d_nocopy(lo1_1d),
                _as_1d_nocopy(la2_1d),
                _as_1d_nocopy(lo2_1d),
                out_azi_2d,
            )
            return out_azi_2d

    if same_shape:
        ba1, bo1, ba2, bo2 = lat1, lon1, lat2, lon2
    else:
        ba1, bo1, ba2, bo2 = np.broadcast_arrays(lat1, lon1, lat2, lon2)

    out_azi = out_arr.reshape(-1) if out_arr is not None else np.empty(n, dtype=np.float64)
    loop = _rhumb_azimuth_loop_parallel if use_par else _rhumb_azimuth_loop
    loop(
        _as_1d_nocopy(ba1),
        _as_1d_nocopy(bo1),
        _as_1d_nocopy(ba2),
        _as_1d_nocopy(bo2),
        out_azi,
    )
    return out_arr if out_arr is not None else out_azi.reshape(out_shape)


def rhumb_leg_lengths_numba(
    lats: NDArray[Any],
    lons: NDArray[Any],
    *,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> FloatArray:
    """Vertex-hoisted Numba polyline leg lengths (`fastmath=False`, shape `(max(0, M - 1),)`)."""
    if lats.ndim != 1 or lons.ndim != 1 or lats.shape[0] != lons.shape[0]:
        raise ValueError(
            f"lats and lons must be 1-D arrays of equal length, got {lats.shape} and {lons.shape}."
        )
    m = lats.shape[0]
    if m <= 1:
        return np.empty(0, dtype=np.float64)
    n_legs = m - 1
    out: FloatArray = np.empty(n_legs, dtype=np.float64)
    loop = (
        _rhumb_leg_lengths_parallel
        if _use_parallel(parallel, n_legs, parallel_threshold)
        else _rhumb_leg_lengths_serial
    )
    loop(_as_1d_nocopy(lats), _as_1d_nocopy(lons), out)
    return out


def rhumb_path_length_numba(lats: NDArray[Any], lons: NDArray[Any]) -> float:
    """Zero-temp-array scalar Numba polyline total path length (`fastmath=False`)."""
    if lats.ndim != 1 or lons.ndim != 1 or lats.shape[0] != lons.shape[0]:
        raise ValueError(
            f"lats and lons must be 1-D arrays of equal length, got {lats.shape} and {lons.shape}."
        )
    if lats.shape[0] <= 1:
        return 0.0
    return float(_rhumb_path_length_loop(_as_1d_nocopy(lats), _as_1d_nocopy(lons)))


# ---------------------------------------------------------------------------
# Packed Azimuth, Device-Callable State Packers, RhumbPointTable & cdist/pdist
# ---------------------------------------------------------------------------


@numba.njit(fastmath=False, nogil=True, cache=True)
def rhumb_point_azimuth_packed_numba(s1: FloatArray, s2: FloatArray) -> float:
    """Scalar Numba kernel for `RhumbPoint.azimuth_to` over packed 11-float states."""
    rem_lon1 = s1[3]
    rem_lon2 = s2[3]
    if math.isnan(rem_lon1) or math.isnan(rem_lon2):
        return math.nan
    la1 = s1[0]
    lo1 = s1[1]
    la2 = s2[0]
    lo2 = s2[1]

    if lo1 == lo2:
        lam12 = 0.0
    elif s1[2] != 0.0 and s2[2] != 0.0:
        dlon_raw = lo2 - lo1
        if -180.0 < dlon_raw < 180.0:
            lam12 = dlon_raw * _DEG2RAD
        else:
            lam12 = _ang_diff_prereduced(lo1, lo2, -rem_lon1, rem_lon2) * _DEG2RAD
    else:
        lam12 = _ang_diff_prereduced(lo1, lo2, -rem_lon1, rem_lon2) * _DEG2RAD

    if la1 == la2:
        if lam12 > 0.0:
            return 90.0
        if lam12 < 0.0:
            return 270.0
        return 0.0

    if lam12 == 0.0 or s1[4] != 0.0 or s2[4] != 0.0:
        return 0.0 if la2 > la1 else 180.0

    phi12 = (la2 - la1) * _DEG2RAD
    y_phi1 = s1[5]
    x_phi1 = s1[6]
    y_phi2 = s2[5]
    x_phi2 = s2[6]
    d2 = phi12 * phi12
    if abs(phi12) < 0.05:
        dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0)))
    else:
        dsinc = (y_phi2 * x_phi1 - y_phi1 * x_phi2) / phi12

    sin_sum = y_phi1 * x_phi2 + x_phi1 * y_phi2
    cos_sum = x_phi1 * x_phi2 - y_phi1 * y_phi2
    x_bar = s1[8] + s2[8]
    dx = -4.0 * sin_sum * dsinc
    d2q_dx = (0.25 * d2) * dx
    z_bar = s1[9] + s2[9]
    dz = 2.0 * cos_sum * dsinc

    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    d_chi = _dclenshaw_eval6(cp1, cp2, cp3, cp4, cp5, cp6, x_bar, dx, d2q_dx, z_bar, dz)
    chi12 = phi12 * (1.0 + d_chi)
    psi12 = math.asinh((s1[7] + s2[7]) * math.tan(0.5 * chi12))
    if psi12 == 0.0 and lam12 == 0.0:
        return 0.0
    return _atan2d_wrap360(lam12 + 0.0, psi12 + 0.0)


@numba.njit(fastmath=False, nogil=True, cache=True)
def pack_rhumb_point_numba(lat: float, lon: float) -> FloatArray:
    """Pack a single WGS84 `(lat, lon)` into the 11-float `RhumbPoint` state vector."""
    st = np.empty(11, dtype=np.float64)
    la = np.float64(lat) + 0.0
    lo = np.float64(lon) + 0.0
    st[0] = la
    st[1] = lo
    if not (-90.0 <= la <= 90.0 and math.isfinite(lo)):
        st[2] = 0.0
        st[3] = math.nan
        st[4] = 0.0
        st[5] = math.nan
        st[6] = math.nan
        st[7] = math.nan
        st[8] = math.nan
        st[9] = math.nan
        st[10] = math.nan
        return st

    in180 = -180.0 <= lo <= 180.0
    st[2] = 1.0 if in180 else 0.0
    st[3] = (0.0 if lo == 0.0 else lo) if in180 else _rem360_ieee(lo)
    st[4] = 1.0 if abs(la) == 90.0 else 0.0
    yp, xp = _sincosd_lat(la)
    c2 = (xp - yp) * (xp + yp)
    xy = xp * yp
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    xc = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, yp, xp, c2, xy)
    st[5] = yp
    st[6] = xp
    st[7] = (1.0 / xc) if xc != 0.0 else math.inf
    st[8] = c2
    st[9] = xy
    st[10] = WGS84_A * xp / math.sqrt(1.0 - WGS84_E2 * yp * yp)
    return st


@numba.njit(fastmath=False, nogil=True, cache=True)
def pack_rhumb_line_numba(lat1: float, lon1: float, azi: float) -> FloatArray:
    """Pack a WGS84 `(lat1, lon1, azi)` into the 17-float `RhumbLine` state vector."""
    st = np.empty(17, dtype=np.float64)
    la1 = np.float64(lat1) + 0.0
    lo1 = np.float64(lon1) + 0.0
    az = np.float64(azi) + 0.0
    st[0] = la1
    if not (-90.0 <= la1 <= 90.0 and math.isfinite(lo1) and math.isfinite(az)):
        for k in range(1, 14):
            st[k] = math.nan
        st[14] = 0.0
        st[15] = 0.0
        st[16] = 0.0
        return st

    s_azi, c_azi = _sincosd(az)
    yp, xp = _sincosd_lat(la1)
    c2_p = (xp - yp) * (xp + yp)
    xy_p = xp * yp
    mp1, mp2, mp3, mp4, mp5, mp6 = _C_MU_PHI
    ym1, xm1 = _convert_aux_cs(mp1, mp2, mp3, mp4, mp5, mp6, yp, xp, c2_p, xy_p)
    c2_m = (xm1 - ym1) * (xm1 + ym1)
    xy_m = xm1 * ym1
    cm1, cm2, cm3, cm4, cm5, cm6 = _C_CHI_MU
    xc1 = _convert_aux_cos_cs(cm1, cm2, cm3, cm4, cm5, cm6, ym1, xm1, c2_m, xy_m)

    colat_mu = math.atan2(xm1, abs(ym1))
    if ym1 >= 0.0:
        dist_n = colat_mu
        dist_s = _PI - colat_mu
    else:
        dist_n = _PI - colat_mu
        dist_s = colat_mu

    st[1] = la1
    st[2] = _wrap_lon180(lo1)
    st[3] = s_azi
    st[4] = c_azi
    st[5] = (s_azi / c_azi) if c_azi != 0.0 else 0.0
    st[6] = ym1
    st[7] = xm1
    st[8] = (1.0 / xc1) if xc1 != 0.0 else math.inf
    st[9] = c2_m
    st[10] = xy_m
    st[11] = dist_n
    st[12] = dist_s
    st[13] = WGS84_A * xp / math.sqrt(1.0 - WGS84_E2 * yp * yp)
    st[14] = 1.0 if abs(la1) == 90.0 else 0.0
    st[15] = 1.0 if s_azi == 0.0 else 0.0
    st[16] = 1.0 if c_azi == 0.0 else 0.0
    return st


@numba.njit(fastmath=False, nogil=True, cache=True)
def _build_point_table_row(state: FloatArray, i: int, lat: float, lon: float) -> None:
    la = np.float64(lat) + 0.0
    lo = np.float64(lon) + 0.0
    state[i, 0] = la
    state[i, 1] = lo
    if not (-90.0 <= la <= 90.0 and math.isfinite(lo)):
        state[i, 2] = 0.0
        state[i, 3] = math.nan
        state[i, 4] = 0.0
        state[i, 5] = math.nan
        state[i, 6] = math.nan
        state[i, 7] = math.nan
        state[i, 8] = math.nan
        state[i, 9] = math.nan
        state[i, 10] = math.nan
        return
    in180 = -180.0 <= lo <= 180.0
    state[i, 2] = 1.0 if in180 else 0.0
    state[i, 3] = (0.0 if lo == 0.0 else lo) if in180 else _rem360_ieee(lo)
    state[i, 4] = 1.0 if abs(la) == 90.0 else 0.0
    yp, xp = _sincosd_lat(la)
    c2 = (xp - yp) * (xp + yp)
    xy = xp * yp
    cp1, cp2, cp3, cp4, cp5, cp6 = _C_CHI_PHI
    xc = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, yp, xp, c2, xy)
    state[i, 5] = yp
    state[i, 6] = xp
    state[i, 7] = (1.0 / xc) if xc != 0.0 else math.inf
    state[i, 8] = c2
    state[i, 9] = xy
    state[i, 10] = WGS84_A * xp / math.sqrt(1.0 - WGS84_E2 * yp * yp)


@numba.njit(fastmath=False, nogil=True, cache=True)
def _build_point_table_serial(lats: NDArray[Any], lons: NDArray[Any], state: FloatArray) -> None:
    for i in range(lats.shape[0]):
        _build_point_table_row(state, i, np.float64(lats[i]), np.float64(lons[i]))


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _build_point_table_parallel(lats: NDArray[Any], lons: NDArray[Any], state: FloatArray) -> None:
    for i in numba.prange(lats.shape[0]):
        _build_point_table_row(state, i, np.float64(lats[i]), np.float64(lons[i]))


def build_point_table_numba(
    lats: NDArray[Any],
    lons: NDArray[Any],
    *,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> FloatArray:
    """Build packed `(V, 11)` float64 vertex table matching `RhumbPoint._nb_state`."""
    v = lats.shape[0]
    state: FloatArray = np.empty((v, 11), dtype=np.float64)
    if v == 0:
        return state
    loop = (
        _build_point_table_parallel
        if _use_parallel(parallel, v, parallel_threshold)
        else _build_point_table_serial
    )
    loop(_as_1d_nocopy(lats), _as_1d_nocopy(lons), state)
    return state


@numba.njit(fastmath=False, nogil=True, cache=True)
def _pt_table_dist_edges_serial(
    state: FloatArray, u_idx: NDArray[Any], v_idx: NDArray[Any], out: FloatArray
) -> None:
    for i in range(u_idx.shape[0]):
        out[i] = rhumb_point_distance_packed_numba(state[u_idx[i]], state[v_idx[i]])


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _pt_table_dist_edges_parallel(
    state: FloatArray, u_idx: NDArray[Any], v_idx: NDArray[Any], out: FloatArray
) -> None:
    for i in numba.prange(u_idx.shape[0]):
        out[i] = rhumb_point_distance_packed_numba(state[u_idx[i]], state[v_idx[i]])


@numba.njit(fastmath=False, nogil=True, cache=True)
def _pt_table_inv_edges_serial(
    state: FloatArray,
    u_idx: NDArray[Any],
    v_idx: NDArray[Any],
    out_azi: FloatArray,
    out_s12: FloatArray,
) -> None:
    for i in range(u_idx.shape[0]):
        az, s = rhumb_point_inverse_packed_numba(state[u_idx[i]], state[v_idx[i]])
        out_azi[i] = az
        out_s12[i] = s


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _pt_table_inv_edges_parallel(
    state: FloatArray,
    u_idx: NDArray[Any],
    v_idx: NDArray[Any],
    out_azi: FloatArray,
    out_s12: FloatArray,
) -> None:
    for i in numba.prange(u_idx.shape[0]):
        az, s = rhumb_point_inverse_packed_numba(state[u_idx[i]], state[v_idx[i]])
        out_azi[i] = az
        out_s12[i] = s


@numba.njit(fastmath=False, nogil=True, cache=True)
def _pt_table_azi_edges_serial(
    state: FloatArray, u_idx: NDArray[Any], v_idx: NDArray[Any], out_azi: FloatArray
) -> None:
    for i in range(u_idx.shape[0]):
        out_azi[i] = rhumb_point_azimuth_packed_numba(state[u_idx[i]], state[v_idx[i]])


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _pt_table_azi_edges_parallel(
    state: FloatArray, u_idx: NDArray[Any], v_idx: NDArray[Any], out_azi: FloatArray
) -> None:
    for i in numba.prange(u_idx.shape[0]):
        out_azi[i] = rhumb_point_azimuth_packed_numba(state[u_idx[i]], state[v_idx[i]])


@numba.njit(fastmath=False, nogil=True, cache=True)
def _pt_table_dist_1tok_serial(
    u_state: FloatArray, state: FloatArray, v_idx: NDArray[Any], out: FloatArray
) -> None:
    for i in range(v_idx.shape[0]):
        out[i] = rhumb_point_distance_packed_numba(u_state, state[v_idx[i]])


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _pt_table_dist_1tok_parallel(
    u_state: FloatArray, state: FloatArray, v_idx: NDArray[Any], out: FloatArray
) -> None:
    for i in numba.prange(v_idx.shape[0]):
        out[i] = rhumb_point_distance_packed_numba(u_state, state[v_idx[i]])


@numba.njit(fastmath=False, nogil=True, cache=True)
def _pt_table_inv_1tok_serial(
    u_state: FloatArray,
    state: FloatArray,
    v_idx: NDArray[Any],
    out_azi: FloatArray,
    out_s12: FloatArray,
) -> None:
    for i in range(v_idx.shape[0]):
        az, s = rhumb_point_inverse_packed_numba(u_state, state[v_idx[i]])
        out_azi[i] = az
        out_s12[i] = s


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _pt_table_inv_1tok_parallel(
    u_state: FloatArray,
    state: FloatArray,
    v_idx: NDArray[Any],
    out_azi: FloatArray,
    out_s12: FloatArray,
) -> None:
    for i in numba.prange(v_idx.shape[0]):
        az, s = rhumb_point_inverse_packed_numba(u_state, state[v_idx[i]])
        out_azi[i] = az
        out_s12[i] = s


def point_table_distance_edges_numba(
    state: FloatArray,
    u_idx: NDArray[Any],
    v_idx: NDArray[Any],
    out: FloatArray,
    *,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> None:
    loop = (
        _pt_table_dist_edges_parallel
        if _use_parallel(parallel, u_idx.shape[0], parallel_threshold)
        else _pt_table_dist_edges_serial
    )
    loop(state, u_idx, v_idx, out)


def point_table_inverse_edges_numba(
    state: FloatArray,
    u_idx: NDArray[Any],
    v_idx: NDArray[Any],
    out_azi: FloatArray,
    out_s12: FloatArray,
    *,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> None:
    loop = (
        _pt_table_inv_edges_parallel
        if _use_parallel(parallel, u_idx.shape[0], parallel_threshold)
        else _pt_table_inv_edges_serial
    )
    loop(state, u_idx, v_idx, out_azi, out_s12)


def point_table_azimuth_edges_numba(
    state: FloatArray,
    u_idx: NDArray[Any],
    v_idx: NDArray[Any],
    out_azi: FloatArray,
    *,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> None:
    loop = (
        _pt_table_azi_edges_parallel
        if _use_parallel(parallel, u_idx.shape[0], parallel_threshold)
        else _pt_table_azi_edges_serial
    )
    loop(state, u_idx, v_idx, out_azi)


def point_table_distance_1tok_numba(
    u_state: FloatArray,
    state: FloatArray,
    v_idx: NDArray[Any],
    out: FloatArray,
    *,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> None:
    loop = (
        _pt_table_dist_1tok_parallel
        if _use_parallel(parallel, v_idx.shape[0], parallel_threshold)
        else _pt_table_dist_1tok_serial
    )
    loop(u_state, state, v_idx, out)


def point_table_inverse_1tok_numba(
    u_state: FloatArray,
    state: FloatArray,
    v_idx: NDArray[Any],
    out_azi: FloatArray,
    out_s12: FloatArray,
    *,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> None:
    loop = (
        _pt_table_inv_1tok_parallel
        if _use_parallel(parallel, v_idx.shape[0], parallel_threshold)
        else _pt_table_inv_1tok_serial
    )
    loop(u_state, state, v_idx, out_azi, out_s12)


@numba.njit(fastmath=False, nogil=True, cache=True)
def _pdist_cond_row(state: FloatArray, i: int, m: int, out_cond: FloatArray) -> None:
    base = i * m - (i * (i + 1)) // 2 - i - 1
    si = state[i]
    for j in range(i + 1, m):
        out_cond[base + j] = rhumb_point_distance_packed_numba(si, state[j])


@numba.njit(fastmath=False, nogil=True, cache=True)
def _pdist_cond_serial(state: FloatArray, out_cond: FloatArray) -> None:
    m = state.shape[0]
    for i in range(m - 1):
        _pdist_cond_row(state, i, m, out_cond)


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _pdist_cond_parallel(state: FloatArray, out_cond: FloatArray) -> None:
    m = state.shape[0]
    half = m // 2
    for idx in numba.prange(half):
        _pdist_cond_row(state, idx, m, out_cond)
        i2 = m - 1 - idx
        if i2 < m - 1:
            _pdist_cond_row(state, i2, m, out_cond)
    if (m & 1) == 1 and half < m - 1:
        _pdist_cond_row(state, half, m, out_cond)


@numba.njit(fastmath=False, nogil=True, cache=True)
def _pdist_mat_row(state: FloatArray, i: int, m: int, out_mat: FloatArray) -> None:
    si = state[i]
    out_mat[i, i] = math.nan if math.isnan(si[3]) else 0.0
    for j in range(i + 1, m):
        d = rhumb_point_distance_packed_numba(si, state[j])
        out_mat[i, j] = d
        out_mat[j, i] = d


@numba.njit(fastmath=False, nogil=True, cache=True)
def _pdist_mat_serial(state: FloatArray, out_mat: FloatArray) -> None:
    m = state.shape[0]
    for i in range(m):
        _pdist_mat_row(state, i, m, out_mat)


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _pdist_mat_parallel(state: FloatArray, out_mat: FloatArray) -> None:
    m = state.shape[0]
    half = m // 2
    for idx in numba.prange(half):
        _pdist_mat_row(state, idx, m, out_mat)
        _pdist_mat_row(state, m - 1 - idx, m, out_mat)
    if (m & 1) == 1:
        _pdist_mat_row(state, half, m, out_mat)


def rhumb_cdist_numba(
    pts1: FloatArray,
    pts2: FloatArray,
    *,
    out: FloatArray | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> FloatArray:
    """Pairwise `(M, N)` WGS84 rhumb distance matrix in Numba (`fastmath=False`)."""
    m, n = pts1.shape[0], pts2.shape[0]
    out_arr: FloatArray | None = None
    if out is not None:
        out_arr = _validate_out1(out, (m, n))
        if np.may_share_memory(pts1, out_arr):
            pts1 = np.array(pts1, dtype=np.float64, order="C", copy=True)
        if np.may_share_memory(pts2, out_arr):
            pts2 = np.array(pts2, dtype=np.float64, order="C", copy=True)
    if m == 0 or n == 0:
        return out_arr if out_arr is not None else np.empty((m, n), dtype=np.float64)
    out_2d = out_arr if out_arr is not None else np.empty((m, n), dtype=np.float64)
    la1 = np.ascontiguousarray(pts1[:, 0], dtype=np.float64)
    lo1 = np.ascontiguousarray(pts1[:, 1], dtype=np.float64)
    la2 = np.ascontiguousarray(pts2[:, 0], dtype=np.float64)
    lo2 = np.ascontiguousarray(pts2[:, 1], dtype=np.float64)
    loop = (
        _dist_mxk_parallel
        if _use_parallel(parallel, m * n, parallel_threshold)
        else _dist_mxk_serial
    )
    loop(la1, lo1, la2, lo2, out_2d)
    return out_2d


def rhumb_pdist_numba(
    pts: FloatArray,
    *,
    condensed: bool = False,
    out: FloatArray | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> FloatArray:
    """Symmetric upper-triangle WGS84 rhumb pairwise distances in Numba (`fastmath=False`)."""
    m = pts.shape[0]
    k_pairs = (m * (m - 1)) // 2
    expected_shape: tuple[int, ...] = (k_pairs,) if condensed else (m, m)
    out_arr: FloatArray | None = None
    if out is not None:
        out_arr = _validate_out1(out, expected_shape)
        if np.may_share_memory(pts, out_arr):
            pts = np.array(pts, dtype=np.float64, order="C", copy=True)

    if condensed:
        cond = out_arr if out_arr is not None else np.empty(k_pairs, dtype=np.float64)
        if k_pairs == 0:
            return cond
        state = build_point_table_numba(
            np.ascontiguousarray(pts[:, 0], dtype=np.float64),
            np.ascontiguousarray(pts[:, 1], dtype=np.float64),
            parallel=parallel,
            parallel_threshold=parallel_threshold,
        )
        loop_c = (
            _pdist_cond_parallel
            if _use_parallel(parallel, k_pairs, parallel_threshold)
            else _pdist_cond_serial
        )
        loop_c(state, cond)
        return cond

    mat = out_arr if out_arr is not None else np.empty((m, m), dtype=np.float64)
    if m == 0:
        return mat
    state = build_point_table_numba(
        np.ascontiguousarray(pts[:, 0], dtype=np.float64),
        np.ascontiguousarray(pts[:, 1], dtype=np.float64),
        parallel=parallel,
        parallel_threshold=parallel_threshold,
    )
    loop_m = (
        _pdist_mat_parallel
        if _use_parallel(parallel, k_pairs, parallel_threshold)
        else _pdist_mat_serial
    )
    loop_m(state, mat)
    return mat


# ---------------------------------------------------------------------------
# RhumbPointTable Wave-1 Numba Extensions (azimuth_from, pdist, ECEF spatial)
# ---------------------------------------------------------------------------


@numba.njit(fastmath=False, nogil=True, cache=True)
def _pt_table_azi_1tok_serial(
    u_state: FloatArray, state: FloatArray, v_idx: NDArray[Any], out_azi: FloatArray
) -> None:
    for i in range(v_idx.shape[0]):
        out_azi[i] = rhumb_point_azimuth_packed_numba(u_state, state[v_idx[i]])


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _pt_table_azi_1tok_parallel(
    u_state: FloatArray, state: FloatArray, v_idx: NDArray[Any], out_azi: FloatArray
) -> None:
    for i in numba.prange(v_idx.shape[0]):
        out_azi[i] = rhumb_point_azimuth_packed_numba(u_state, state[v_idx[i]])


def point_table_azimuth_1tok_numba(
    u_state: FloatArray,
    state: FloatArray,
    v_idx: NDArray[Any],
    out_azi: FloatArray,
    *,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> None:
    """In-place `1 -> K` azimuth evaluation from pre-indexed `u_state` to `v_idx`."""
    loop = (
        _pt_table_azi_1tok_parallel
        if _use_parallel(parallel, v_idx.shape[0], parallel_threshold)
        else _pt_table_azi_1tok_serial
    )
    loop(u_state, state, v_idx, out_azi)


def table_azimuth_from_numba(
    state: FloatArray,
    u: int,
    vs: NDArray[Any],
    *,
    out: FloatArray | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> FloatArray:
    """Evaluate `1 -> K` constant rhumb azimuths `[0, 360)` from vertex `u` to `vs`."""
    shape = vs.shape
    out_arr = _validate_out1(out, shape) if out is not None else np.empty(shape, dtype=np.float64)
    n = vs.size
    if n == 0:
        return out_arr
    v_f = np.ascontiguousarray(vs, dtype=np.intp).reshape(-1)
    out_f = out_arr.reshape(-1)
    point_table_azimuth_1tok_numba(
        state[u],
        state,
        v_f,
        out_f,
        parallel=parallel,
        parallel_threshold=parallel_threshold,
    )
    return out_arr


def point_table_pdist_numba(
    state: FloatArray,
    *,
    condensed: bool = False,
    out: FloatArray | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> FloatArray:
    """Symmetric pairwise WGS84 rhumb distances directly from packed `(V, 11)` table state."""
    m = state.shape[0]
    k_pairs = (m * (m - 1)) // 2
    expected_shape: tuple[int, ...] = (k_pairs,) if condensed else (m, m)
    out_arr = _validate_out1(out, expected_shape) if out is not None else None
    if condensed:
        cond = out_arr if out_arr is not None else np.empty(k_pairs, dtype=np.float64)
        if k_pairs == 0:
            return cond
        loop_c = (
            _pdist_cond_parallel
            if _use_parallel(parallel, k_pairs, parallel_threshold)
            else _pdist_cond_serial
        )
        loop_c(state, cond)
        return cond
    mat = out_arr if out_arr is not None else np.empty((m, m), dtype=np.float64)
    if m == 0:
        return mat
    loop_m = (
        _pdist_mat_parallel
        if _use_parallel(parallel, k_pairs, parallel_threshold)
        else _pdist_mat_serial
    )
    loop_m(state, mat)
    return mat


_WGS84_ONE_M_E2: float = 1.0 - WGS84_E2


@numba.njit(fastmath=False, nogil=True, cache=True)
def _build_ecef_row(state: FloatArray, ecef: FloatArray, i: int) -> None:
    rem_lon = state[i, 3]
    if math.isnan(rem_lon):
        ecef[i, 0] = math.nan
        ecef[i, 1] = math.nan
        ecef[i, 2] = math.nan
        return
    yp = state[i, 5]
    r_par = state[i, 10]
    s_lo, c_lo = _sincosd(rem_lon)
    n_rad = WGS84_A / math.sqrt(1.0 - WGS84_E2 * yp * yp)
    ecef[i, 0] = r_par * c_lo
    ecef[i, 1] = r_par * s_lo
    ecef[i, 2] = (n_rad * _WGS84_ONE_M_E2) * yp


@numba.njit(fastmath=False, nogil=True, cache=True)
def _table_build_ecef_serial(state: FloatArray, ecef: FloatArray) -> None:
    for i in range(state.shape[0]):
        _build_ecef_row(state, ecef, i)


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _table_build_ecef_parallel(state: FloatArray, ecef: FloatArray) -> None:
    for i in numba.prange(state.shape[0]):
        _build_ecef_row(state, ecef, i)


def table_build_ecef_numba(
    state: FloatArray,
    *,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> FloatArray:
    """Build `(V, 3)` WGS84 ECEF coordinates from packed `(V, 11)` table state.

    Uses pre-reduced `state[:, 3]` (`rem_lon`) so huge longitudes (`|lon| >= 1e12`)
    retain full precision without false pruning, and emits `(nan, nan, nan)` cleanly
    for invalid vertices with zero floating-point warnings.
    """
    v = state.shape[0]
    ecef: FloatArray = np.empty((v, 3), dtype=np.float64)
    if v == 0:
        return ecef
    loop = (
        _table_build_ecef_parallel
        if _use_parallel(parallel, v, parallel_threshold)
        else _table_build_ecef_serial
    )
    loop(state, ecef)
    return ecef


@numba.njit(fastmath=False, nogil=True, cache=True)
def _table_ecef_dist_sq_serial(
    ecef: FloatArray, qx: float, qy: float, qz: float, out_d2: FloatArray
) -> None:
    for i in range(ecef.shape[0]):
        dx = ecef[i, 0] - qx
        dy = ecef[i, 1] - qy
        dz = ecef[i, 2] - qz
        out_d2[i] = dx * dx + dy * dy + dz * dz


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _table_ecef_dist_sq_parallel(
    ecef: FloatArray, qx: float, qy: float, qz: float, out_d2: FloatArray
) -> None:
    for i in numba.prange(ecef.shape[0]):
        dx = ecef[i, 0] - qx
        dy = ecef[i, 1] - qy
        dz = ecef[i, 2] - qz
        out_d2[i] = dx * dx + dy * dy + dz * dz


def table_ecef_dist_sq_numba(
    ecef: FloatArray,
    qx: float,
    qy: float,
    qz: float,
    *,
    out: FloatArray | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> FloatArray:
    """Compute squared 3-D ECEF chord distances from `(qx, qy, qz)` to every vertex in `ecef`."""
    v = ecef.shape[0]
    out_arr = _validate_out1(out, (v,)) if out is not None else np.empty(v, dtype=np.float64)
    if v == 0:
        return out_arr
    loop = (
        _table_ecef_dist_sq_parallel
        if _use_parallel(parallel, v, parallel_threshold)
        else _table_ecef_dist_sq_serial
    )
    loop(ecef, float(qx), float(qy), float(qz), out_arr)
    return out_arr


@numba.njit(fastmath=False, nogil=True, cache=True)
def _table_within_radius_mask_serial(
    ecef: FloatArray, qx: float, qy: float, qz: float, r_guard_sq: float, mask: NDArray[np.uint8]
) -> int:
    count = 0
    for i in range(ecef.shape[0]):
        dx = ecef[i, 0] - qx
        dy = ecef[i, 1] - qy
        dz = ecef[i, 2] - qz
        hit = 1 if (dx * dx + dy * dy + dz * dz) <= r_guard_sq else 0
        mask[i] = hit
        count += hit
    return count


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _table_within_radius_mask_parallel(
    ecef: FloatArray, qx: float, qy: float, qz: float, r_guard_sq: float, mask: NDArray[np.uint8]
) -> int:
    count = 0
    for i in numba.prange(ecef.shape[0]):
        dx = ecef[i, 0] - qx
        dy = ecef[i, 1] - qy
        dz = ecef[i, 2] - qz
        hit = 1 if (dx * dx + dy * dy + dz * dz) <= r_guard_sq else 0
        mask[i] = hit
        count += hit
    return count


@numba.njit(fastmath=False, nogil=True, cache=True)
def _pack_mask_indices(mask: NDArray[np.uint8], count: int) -> NDArray[np.intp]:
    out = np.empty(count, dtype=np.intp)
    pos = 0
    for i in range(mask.shape[0]):
        if mask[i] != 0:
            out[pos] = i
            pos += 1
    return out


def table_within_radius_ecef_candidates_numba(
    ecef: FloatArray,
    qx: float,
    qy: float,
    qz: float,
    r_guard_sq: float,
    *,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> NDArray[np.intp]:
    """Return sorted `intp` indices of vertices with 3-D ECEF `dist_sq <= r_guard_sq`."""
    v = ecef.shape[0]
    rq_sq = float(r_guard_sq)
    if v == 0 or not (rq_sq >= 0.0):
        return np.empty(0, dtype=np.intp)
    mask: NDArray[np.uint8] = np.empty(v, dtype=np.uint8)
    fn = (
        _table_within_radius_mask_parallel
        if _use_parallel(parallel, v, parallel_threshold)
        else _table_within_radius_mask_serial
    )
    count = int(fn(ecef, float(qx), float(qy), float(qz), rq_sq, mask))
    if count == 0:
        return np.empty(0, dtype=np.intp)
    res: NDArray[np.intp] = _pack_mask_indices(mask, count)
    return res


# ---------------------------------------------------------------------------
# Packed Custom Ellipsoid Device & Batch Kernels (`fastmath=False, cache=True`)
# ---------------------------------------------------------------------------


def pack_ellipsoid_params(
    a: float,
    f: float,
    e2: float,
    rq: float,
    is_sphere: bool,
    c_mu_phi: tuple[float, float, float, float, float, float],
    c_chi_phi: tuple[float, float, float, float, float, float],
    c_phi_mu: tuple[float, float, float, float, float, float],
    c_chi_mu: tuple[float, float, float, float, float, float],
) -> FloatArray:
    """Pack ellipsoid parameters into a read-only 29-float64 buffer for `@njit` kernels.

    Buffer layout (`shape=(29,)`, `dtype=float64`, read-only):
      - `[0]`: `a` (equatorial semi-major axis, m)
      - `[1]`: `f` (flattening)
      - `[2]`: `e2` (first eccentricity squared)
      - `[3]`: `rq` (rectifying radius, m)
      - `[4]`: `is_sphere` (`1.0` when `f == 0.0`, else `0.0`)
      - `[5:11]`: `c_mu_phi` (6th-order Fourier coefficients)
      - `[11:17]`: `c_chi_phi` (6th-order Fourier coefficients)
      - `[17:23]`: `c_phi_mu` (6th-order Fourier coefficients)
      - `[23:29]`: `c_chi_mu` (6th-order Fourier coefficients)
    """
    if len(c_mu_phi) != 6 or len(c_chi_phi) != 6 or len(c_phi_mu) != 6 or len(c_chi_mu) != 6:
        raise ValueError("Auxiliary latitude coefficient tables must each have length 6.")
    buf: FloatArray = np.empty(29, dtype=np.float64)
    buf[0] = float(a)
    buf[1] = float(f)
    buf[2] = float(e2)
    buf[3] = float(rq)
    buf[4] = 1.0 if is_sphere else 0.0
    buf[5:11] = c_mu_phi
    buf[11:17] = c_chi_phi
    buf[17:23] = c_phi_mu
    buf[23:29] = c_chi_mu
    buf.flags.writeable = False
    return buf


@numba.njit(fastmath=False, nogil=True, cache=True)
def rhumb_inverse_ellipsoid_scalar_numba(
    lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: FloatArray
) -> tuple[float, float]:
    """Device scalar Numba inverse rhumb kernel for an arbitrary packed ellipsoid."""
    la1 = np.float64(lat1)
    lo1 = np.float64(lon1)
    la2 = np.float64(lat2)
    lo2 = np.float64(lon2)
    if not (abs(la1) <= 90.0 and abs(la2) <= 90.0 and (lo1 - lo1) == 0.0 and (lo2 - lo2) == 0.0):
        return math.nan, math.nan

    a_rad = ell_buf[0]
    e2 = ell_buf[2]
    rq = ell_buf[3]
    is_sphere = ell_buf[4] != 0.0

    y1, x1 = _sincosd_lat(la1)
    y2, x2 = _sincosd_lat(la2)
    phi12 = (la2 - la1) * _DEG2RAD
    if lo1 == lo2:
        lam12 = 0.0
    else:
        a = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
        b = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
        lam12 = _ang_diff_prereduced(lo1, lo2, a, b) * _DEG2RAD

    same_pole = (x1 == 0.0) and (la1 == la2)

    if is_sphere:
        mu12 = phi12
        if same_pole:
            psi12 = 0.0
        elif x1 == 0.0 or x2 == 0.0:
            psi12 = math.copysign(math.inf, phi12)
        elif lam12 == 0.0:
            if phi12 == 0.0:
                return 0.0, 0.0
            return (0.0 if phi12 > 0.0 else 180.0), (rq * abs(mu12)) + 0.0
        else:
            psi12 = math.asinh((1.0 / x1 + 1.0 / x2) * math.tan(0.5 * phi12))

        if psi12 == 0.0 and lam12 == 0.0 and not same_pole:
            azi = 0.0
        else:
            azi = _atan2d_wrap360(lam12 + 0.0, psi12 + 0.0)

        if abs(phi12) < 1e-100 or psi12 == 0.0 or same_pole:
            s12 = (a_rad * x1) * abs(lam12)
        elif math.isinf(psi12):
            s12 = rq * abs(mu12)
        elif abs(psi12) < 1e100:
            s12 = rq * math.sqrt(lam12 * lam12 + psi12 * psi12) * abs(mu12 / psi12)
        else:
            s12 = rq * math.hypot(lam12, psi12) * abs(mu12 / psi12)
        return azi, s12 + 0.0

    mp1, mp2, mp3, mp4, mp5, mp6 = (
        ell_buf[5],
        ell_buf[6],
        ell_buf[7],
        ell_buf[8],
        ell_buf[9],
        ell_buf[10],
    )
    cp1, cp2, cp3, cp4, cp5, cp6 = (
        ell_buf[11],
        ell_buf[12],
        ell_buf[13],
        ell_buf[14],
        ell_buf[15],
        ell_buf[16],
    )

    c2_1 = (x1 - y1) * (x1 + y1)
    s2_1 = x1 * y1
    c2_2 = (x2 - y2) * (x2 + y2)
    s2_2 = x2 * y2
    xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
    xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
    inv_xc1 = 0.0 if xc1 == 0.0 else 1.0 / xc1
    inv_xc2 = 0.0 if xc2 == 0.0 else 1.0 / xc2

    d2 = phi12 * phi12
    if abs(phi12) < 0.05:
        dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0)))
    else:
        dsinc = (y2 * x1 - y1 * x2) / phi12
    sin_sum = y1 * x2 + x1 * y2
    cos_sum = x1 * x2 - y1 * y2
    x_bar = c2_1 + c2_2
    dx = -4.0 * sin_sum * dsinc
    d2q_dx = (0.25 * d2) * dx
    z_bar = s2_1 + s2_2
    dz = 2.0 * cos_sum * dsinc

    d_mu = _dclenshaw_eval6(mp1, mp2, mp3, mp4, mp5, mp6, x_bar, dx, d2q_dx, z_bar, dz)
    mu12 = phi12 * (1.0 + d_mu)

    if same_pole:
        psi12 = 0.0
    elif xc1 == 0.0 or xc2 == 0.0:
        psi12 = math.copysign(math.inf, phi12)
    elif lam12 == 0.0:
        if phi12 == 0.0:
            return 0.0, 0.0
        return (0.0 if phi12 > 0.0 else 180.0), (rq * abs(mu12)) + 0.0
    else:
        d_chi = _dclenshaw_eval6(cp1, cp2, cp3, cp4, cp5, cp6, x_bar, dx, d2q_dx, z_bar, dz)
        chi12 = phi12 * (1.0 + d_chi)
        psi12 = math.asinh((inv_xc1 + inv_xc2) * math.tan(0.5 * chi12))

    if psi12 == 0.0 and lam12 == 0.0 and not same_pole:
        azi = 0.0
    else:
        azi = _atan2d_wrap360(lam12 + 0.0, psi12 + 0.0)

    if abs(phi12) < 1e-100 or psi12 == 0.0 or same_pole:
        r_par = a_rad * x1 / math.sqrt(1.0 - e2 * y1 * y1)
        s12 = r_par * abs(lam12)
    elif math.isinf(psi12):
        s12 = rq * abs(mu12)
    elif abs(psi12) < 1e100:
        s12 = rq * math.sqrt(lam12 * lam12 + psi12 * psi12) * abs(mu12 / psi12)
    else:
        s12 = rq * math.hypot(lam12, psi12) * abs(mu12 / psi12)
    return azi, s12 + 0.0


@numba.njit(fastmath=False, nogil=True, cache=True)
def rhumb_distance_ellipsoid_scalar_numba(
    lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: FloatArray
) -> float:
    """Device scalar Numba distance-only rhumb kernel for an arbitrary packed ellipsoid."""
    la1 = np.float64(lat1)
    lo1 = np.float64(lon1)
    la2 = np.float64(lat2)
    lo2 = np.float64(lon2)
    if not (abs(la1) <= 90.0 and abs(la2) <= 90.0 and (lo1 - lo1) == 0.0 and (lo2 - lo2) == 0.0):
        return math.nan
    if la1 == la2 and (lo1 == lo2 or abs(la1) == 90.0):
        return 0.0

    a_rad = ell_buf[0]
    e2 = ell_buf[2]
    rq = ell_buf[3]
    is_sphere = ell_buf[4] != 0.0

    phi12 = (la2 - la1) * _DEG2RAD
    if lo1 == lo2:
        lam12 = 0.0
    else:
        a = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
        b = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
        lam12 = _ang_diff_prereduced(lo1, lo2, a, b) * _DEG2RAD

    y1, x1 = _sincosd_lat(la1)
    if phi12 == 0.0:
        r_par = a_rad * x1 if is_sphere else a_rad * x1 / math.sqrt(1.0 - e2 * y1 * y1)
        return (r_par * abs(lam12)) + 0.0

    y2, x2 = _sincosd_lat(la2)
    if is_sphere:
        mu12 = phi12
        if lam12 == 0.0 or x1 == 0.0 or x2 == 0.0:
            return (rq * abs(mu12)) + 0.0
        psi12 = math.asinh((1.0 / x1 + 1.0 / x2) * math.tan(0.5 * phi12))
        if abs(phi12) < 1e-100 or psi12 == 0.0:
            return (a_rad * x1 * abs(lam12)) + 0.0
        if math.isinf(psi12):
            return (rq * abs(mu12)) + 0.0
        if abs(psi12) < 1e100:
            return (rq * math.sqrt(lam12 * lam12 + psi12 * psi12) * abs(mu12 / psi12)) + 0.0
        return (rq * math.hypot(lam12, psi12) * abs(mu12 / psi12)) + 0.0

    c2_1 = (x1 - y1) * (x1 + y1)
    s2_1 = x1 * y1
    c2_2 = (x2 - y2) * (x2 + y2)
    s2_2 = x2 * y2
    mp1, mp2, mp3, mp4, mp5, mp6 = (
        ell_buf[5],
        ell_buf[6],
        ell_buf[7],
        ell_buf[8],
        ell_buf[9],
        ell_buf[10],
    )
    d2 = phi12 * phi12
    if abs(phi12) < 0.05:
        dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0)))
    else:
        dsinc = (y2 * x1 - y1 * x2) / phi12
    sin_sum = y1 * x2 + x1 * y2
    cos_sum = x1 * x2 - y1 * y2
    x_bar = c2_1 + c2_2
    dx = -4.0 * sin_sum * dsinc
    d2q_dx = (0.25 * d2) * dx
    z_bar = s2_1 + s2_2
    dz = 2.0 * cos_sum * dsinc

    d_mu = _dclenshaw_eval6(mp1, mp2, mp3, mp4, mp5, mp6, x_bar, dx, d2q_dx, z_bar, dz)
    mu12 = phi12 * (1.0 + d_mu)
    if lam12 == 0.0 or x1 == 0.0 or x2 == 0.0:
        return (rq * abs(mu12)) + 0.0

    cp1, cp2, cp3, cp4, cp5, cp6 = (
        ell_buf[11],
        ell_buf[12],
        ell_buf[13],
        ell_buf[14],
        ell_buf[15],
        ell_buf[16],
    )
    xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
    xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
    if xc1 == 0.0 or xc2 == 0.0:
        return (rq * abs(mu12)) + 0.0
    d_chi = _dclenshaw_eval6(cp1, cp2, cp3, cp4, cp5, cp6, x_bar, dx, d2q_dx, z_bar, dz)
    chi12 = phi12 * (1.0 + d_chi)
    psi12 = math.asinh((1.0 / xc1 + 1.0 / xc2) * math.tan(0.5 * chi12))

    if abs(phi12) < 1e-100 or psi12 == 0.0:
        r_par = a_rad * x1 / math.sqrt(1.0 - e2 * y1 * y1)
        return (r_par * abs(lam12)) + 0.0
    if math.isinf(psi12):
        return (rq * abs(mu12)) + 0.0
    if abs(psi12) < 1e100:
        return (rq * math.sqrt(lam12 * lam12 + psi12 * psi12) * abs(mu12 / psi12)) + 0.0
    return (rq * math.hypot(lam12, psi12) * abs(mu12 / psi12)) + 0.0


@numba.njit(fastmath=False, nogil=True, cache=True)
def rhumb_azimuth_ellipsoid_scalar_numba(
    lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: FloatArray
) -> float:
    """Device scalar Numba azimuth-only rhumb kernel for an arbitrary packed ellipsoid."""
    la1 = np.float64(lat1)
    lo1 = np.float64(lon1)
    la2 = np.float64(lat2)
    lo2 = np.float64(lon2)
    if not (abs(la1) <= 90.0 and abs(la2) <= 90.0 and (lo1 - lo1) == 0.0 and (lo2 - lo2) == 0.0):
        return math.nan
    phi12 = (la2 - la1) * _DEG2RAD
    if lo1 == lo2:
        lam12 = 0.0
    else:
        a = -lo1 if abs(lo1) <= 180.0 else _rem360_ieee(-lo1)
        b = lo2 if abs(lo2) <= 180.0 else _rem360_ieee(lo2)
        lam12 = _ang_diff_prereduced(lo1, lo2, a, b) * _DEG2RAD
    if abs(la1) == 90.0 and la1 == la2:
        return _atan2d_wrap360(lam12 + 0.0, 0.0)
    if phi12 == 0.0:
        if lam12 == 0.0:
            return 0.0
        return 90.0 if lam12 > 0.0 else 270.0
    if lam12 == 0.0 or abs(la1) == 90.0 or abs(la2) == 90.0:
        return 0.0 if phi12 > 0.0 else 180.0

    y1, x1 = _sincosd_lat(la1)
    y2, x2 = _sincosd_lat(la2)
    if ell_buf[4] != 0.0:
        psi12 = math.asinh((1.0 / x1 + 1.0 / x2) * math.tan(0.5 * phi12))
        if psi12 == 0.0 and lam12 == 0.0:
            return 0.0
        return _atan2d_wrap360(lam12 + 0.0, psi12 + 0.0)

    cp1, cp2, cp3, cp4, cp5, cp6 = (
        ell_buf[11],
        ell_buf[12],
        ell_buf[13],
        ell_buf[14],
        ell_buf[15],
        ell_buf[16],
    )
    c2_1 = (x1 - y1) * (x1 + y1)
    s2_1 = x1 * y1
    c2_2 = (x2 - y2) * (x2 + y2)
    s2_2 = x2 * y2
    xc1 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y1, x1, c2_1, s2_1)
    xc2 = _convert_aux_cos_cs(cp1, cp2, cp3, cp4, cp5, cp6, y2, x2, c2_2, s2_2)
    if xc1 == 0.0 or xc2 == 0.0:
        return 0.0 if phi12 > 0.0 else 180.0
    d2 = phi12 * phi12
    if abs(phi12) < 0.05:
        dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0)))
    else:
        dsinc = (y2 * x1 - y1 * x2) / phi12
    sin_sum = y1 * x2 + x1 * y2
    cos_sum = x1 * x2 - y1 * y2
    x_bar = c2_1 + c2_2
    dx = -4.0 * sin_sum * dsinc
    d2q_dx = (0.25 * d2) * dx
    z_bar = s2_1 + s2_2
    dz = 2.0 * cos_sum * dsinc
    d_chi = _dclenshaw_eval6(cp1, cp2, cp3, cp4, cp5, cp6, x_bar, dx, d2q_dx, z_bar, dz)
    chi12 = phi12 * (1.0 + d_chi)
    psi12 = math.asinh((1.0 / xc1 + 1.0 / xc2) * math.tan(0.5 * chi12))
    if psi12 == 0.0 and lam12 == 0.0:
        return 0.0
    return _atan2d_wrap360(lam12 + 0.0, psi12 + 0.0)


@numba.njit(fastmath=False, nogil=True, cache=True)
def rhumb_direct_ellipsoid_scalar_numba(
    lat1: float, lon1: float, azi: float, s12: float, ell_buf: FloatArray
) -> tuple[float, float]:
    """Device scalar Numba direct rhumb kernel for an arbitrary packed ellipsoid."""
    la1 = np.float64(lat1)
    lo1 = np.float64(lon1)
    az = np.float64(azi)
    dist = np.float64(s12)
    if not (abs(la1) <= 90.0 and (lo1 - lo1) == 0.0 and (az - az) == 0.0 and (dist - dist) == 0.0):
        return math.nan, math.nan

    a_rad = ell_buf[0]
    e2 = ell_buf[2]
    rq = ell_buf[3]
    is_sphere = ell_buf[4] != 0.0

    s_azi, c_azi = _sincosd(az)
    y_phi1, x_phi1 = _sincosd_lat(la1)

    if is_sphere:
        y_mu1, x_mu1 = y_phi1, x_phi1
    else:
        mp1, mp2, mp3, mp4, mp5, mp6 = (
            ell_buf[5],
            ell_buf[6],
            ell_buf[7],
            ell_buf[8],
            ell_buf[9],
            ell_buf[10],
        )
        c2_p1 = (x_phi1 - y_phi1) * (x_phi1 + y_phi1)
        s2_p1 = x_phi1 * y_phi1
        y_mu1, x_mu1 = _convert_aux_cs(mp1, mp2, mp3, mp4, mp5, mp6, y_phi1, x_phi1, c2_p1, s2_p1)

    mu12 = (dist * c_azi) / rq
    colat_mu = math.atan2(x_mu1, abs(y_mu1))
    if y_mu1 >= 0.0:
        dist_n, dist_s = colat_mu, _PI - colat_mu
    else:
        dist_n, dist_s = _PI - colat_mu, colat_mu

    if mu12 > dist_n + _POLE_EPS or -mu12 > dist_s + _POLE_EPS:
        return math.nan, math.nan

    at_north = (mu12 >= dist_n - _POLE_EPS) and (mu12 != 0.0 or la1 == 90.0)
    at_south = (-mu12 >= dist_s - _POLE_EPS) and (mu12 != 0.0 or la1 == -90.0)
    at_pole_end = at_north or at_south

    if at_north:
        y_mu2, x_mu2 = 1.0, 0.0
        lat2 = 90.0
    elif at_south:
        y_mu2, x_mu2 = -1.0, 0.0
        lat2 = -90.0
    else:
        s_m = math.sin(mu12)
        c_m = math.cos(mu12)
        y_mu2 = y_mu1 * c_m + x_mu1 * s_m
        x_mu2 = max(x_mu1 * c_m - y_mu1 * s_m, 0.0)
        inv_r = 1.5 - 0.5 * (x_mu2 * x_mu2 + y_mu2 * y_mu2)
        y_mu2 *= inv_r
        x_mu2 *= inv_r
        if mu12 == 0.0:
            lat2 = la1 + 0.0
        elif is_sphere:
            lat2 = _atan2d_lat(y_mu2, x_mu2) + 0.0
        else:
            pm1, pm2, pm3, pm4, pm5, pm6 = (
                ell_buf[17],
                ell_buf[18],
                ell_buf[19],
                ell_buf[20],
                ell_buf[21],
                ell_buf[22],
            )
            c2_mu2 = (x_mu2 - y_mu2) * (x_mu2 + y_mu2)
            s2_mu2 = x_mu2 * y_mu2
            y_phi2, x_phi2 = _convert_aux_cs(
                pm1, pm2, pm3, pm4, pm5, pm6, y_mu2, x_mu2, c2_mu2, s2_mu2
            )
            lat2 = _atan2d_lat(y_phi2, x_phi2) + 0.0

    if dist == 0.0 or s_azi == 0.0:
        lon2 = _wrap_lon180(lo1)
    elif x_phi1 == 0.0 or at_pole_end:
        lon2 = math.nan
    elif mu12 == 0.0:
        r_par1 = (
            a_rad * x_phi1 if is_sphere else a_rad * x_phi1 / math.sqrt(1.0 - e2 * y_phi1 * y_phi1)
        )
        dlon_deg = (dist * s_azi / r_par1) * _RAD2DEG
        lon2 = _add_lon_wrap180(lo1, dlon_deg) if math.isfinite(dlon_deg) else math.nan
    elif is_sphere:
        psi12 = math.asinh((1.0 / x_mu1 + 1.0 / x_mu2) * math.tan(0.5 * mu12))
        dlon_deg = (psi12 * (s_azi / c_azi)) * _RAD2DEG
        lon2 = _add_lon_wrap180(lo1, dlon_deg) if math.isfinite(dlon_deg) else math.nan
    else:
        cm1, cm2, cm3, cm4, cm5, cm6 = (
            ell_buf[23],
            ell_buf[24],
            ell_buf[25],
            ell_buf[26],
            ell_buf[27],
            ell_buf[28],
        )
        c2_mu1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
        s2_mu1 = x_mu1 * y_mu1
        c2_mu2 = (x_mu2 - y_mu2) * (x_mu2 + y_mu2)
        s2_mu2 = x_mu2 * y_mu2
        xc1 = _convert_aux_cos_cs(cm1, cm2, cm3, cm4, cm5, cm6, y_mu1, x_mu1, c2_mu1, s2_mu1)
        xc2 = _convert_aux_cos_cs(cm1, cm2, cm3, cm4, cm5, cm6, y_mu2, x_mu2, c2_mu2, s2_mu2)
        d2 = mu12 * mu12
        if abs(mu12) < 0.05:
            dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (
                1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0))
            )
        else:
            dsinc = (y_mu2 * x_mu1 - y_mu1 * x_mu2) / mu12
        sin_sum = y_mu1 * x_mu2 + x_mu1 * y_mu2
        cos_sum = x_mu1 * x_mu2 - y_mu1 * y_mu2
        x_bar = c2_mu1 + c2_mu2
        dx = -4.0 * sin_sum * dsinc
        d2q_dx = (0.25 * d2) * dx
        z_bar = s2_mu1 + s2_mu2
        dz = 2.0 * cos_sum * dsinc
        d_mc = _dclenshaw_eval6(cm1, cm2, cm3, cm4, cm5, cm6, x_bar, dx, d2q_dx, z_bar, dz)
        chi12 = mu12 * (1.0 + d_mc)
        psi12 = math.asinh((1.0 / xc1 + 1.0 / xc2) * math.tan(0.5 * chi12))
        dlon_deg = (psi12 * (s_azi / c_azi)) * _RAD2DEG
        lon2 = _add_lon_wrap180(lo1, dlon_deg) if math.isfinite(dlon_deg) else math.nan
    return lat2, lon2


@numba.njit(fastmath=False, nogil=True, cache=True)
def _inv_ell_loop_serial(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    ell_buf: FloatArray,
    out_azi: FloatArray,
    out_s12: FloatArray,
) -> None:
    for i in range(lat1.size):
        az, s = rhumb_inverse_ellipsoid_scalar_numba(
            np.float64(lat1[i]),
            np.float64(lon1[i]),
            np.float64(lat2[i]),
            np.float64(lon2[i]),
            ell_buf,
        )
        out_azi[i] = az
        out_s12[i] = s


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _inv_ell_loop_parallel(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    ell_buf: FloatArray,
    out_azi: FloatArray,
    out_s12: FloatArray,
) -> None:
    for i in numba.prange(lat1.size):
        az, s = rhumb_inverse_ellipsoid_scalar_numba(
            np.float64(lat1[i]),
            np.float64(lon1[i]),
            np.float64(lat2[i]),
            np.float64(lon2[i]),
            ell_buf,
        )
        out_azi[i] = az
        out_s12[i] = s


@numba.njit(fastmath=False, nogil=True, cache=True)
def _dir_ell_loop_serial(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    azi: NDArray[Any],
    s12: NDArray[Any],
    ell_buf: FloatArray,
    out_lat2: FloatArray,
    out_lon2: FloatArray,
) -> None:
    for i in range(lat1.size):
        la2, lo2 = rhumb_direct_ellipsoid_scalar_numba(
            np.float64(lat1[i]),
            np.float64(lon1[i]),
            np.float64(azi[i]),
            np.float64(s12[i]),
            ell_buf,
        )
        out_lat2[i] = la2
        out_lon2[i] = lo2


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _dir_ell_loop_parallel(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    azi: NDArray[Any],
    s12: NDArray[Any],
    ell_buf: FloatArray,
    out_lat2: FloatArray,
    out_lon2: FloatArray,
) -> None:
    for i in numba.prange(lat1.size):
        la2, lo2 = rhumb_direct_ellipsoid_scalar_numba(
            np.float64(lat1[i]),
            np.float64(lon1[i]),
            np.float64(azi[i]),
            np.float64(s12[i]),
            ell_buf,
        )
        out_lat2[i] = la2
        out_lon2[i] = lo2


@numba.njit(fastmath=False, nogil=True, cache=True)
def _dist_ell_loop_serial(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    ell_buf: FloatArray,
    out_s12: FloatArray,
) -> None:
    for i in range(lat1.size):
        out_s12[i] = rhumb_distance_ellipsoid_scalar_numba(
            np.float64(lat1[i]),
            np.float64(lon1[i]),
            np.float64(lat2[i]),
            np.float64(lon2[i]),
            ell_buf,
        )


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _dist_ell_loop_parallel(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    ell_buf: FloatArray,
    out_s12: FloatArray,
) -> None:
    for i in numba.prange(lat1.size):
        out_s12[i] = rhumb_distance_ellipsoid_scalar_numba(
            np.float64(lat1[i]),
            np.float64(lon1[i]),
            np.float64(lat2[i]),
            np.float64(lon2[i]),
            ell_buf,
        )


@numba.njit(fastmath=False, nogil=True, cache=True)
def _azi_ell_loop_serial(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    ell_buf: FloatArray,
    out_azi: FloatArray,
) -> None:
    for i in range(lat1.size):
        out_azi[i] = rhumb_azimuth_ellipsoid_scalar_numba(
            np.float64(lat1[i]),
            np.float64(lon1[i]),
            np.float64(lat2[i]),
            np.float64(lon2[i]),
            ell_buf,
        )


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def _azi_ell_loop_parallel(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    ell_buf: FloatArray,
    out_azi: FloatArray,
) -> None:
    for i in numba.prange(lat1.size):
        out_azi[i] = rhumb_azimuth_ellipsoid_scalar_numba(
            np.float64(lat1[i]),
            np.float64(lon1[i]),
            np.float64(lat2[i]),
            np.float64(lon2[i]),
            ell_buf,
        )


def rhumb_inverse_ellipsoid_numba(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    ell_buf: FloatArray,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> tuple[FloatArray, FloatArray]:
    """Numba-accelerated inverse rhumb kernel for an arbitrary packed ellipsoid."""
    s1 = lat1.shape
    same_shape = s1 == lon1.shape == lat2.shape == lon2.shape
    out_shape = s1 if same_shape else np.broadcast_shapes(s1, lon1.shape, lat2.shape, lon2.shape)
    n = lat1.size if same_shape else math.prod(out_shape)
    out_pair: tuple[FloatArray, FloatArray] | None = None
    if out is not None:
        out_pair = _validate_out2(out, out_shape)
        lat1, lon1, lat2, lon2 = _guard_alias4(lat1, lon1, lat2, lon2, out_pair)
    if n == 0:
        if out_pair is not None:
            return out_pair
        empty: FloatArray = np.empty(out_shape, dtype=np.float64)
        return empty, empty.copy()
    if same_shape:
        ba1, bo1, ba2, bo2 = lat1, lon1, lat2, lon2
    else:
        ba1, bo1, ba2, bo2 = np.broadcast_arrays(lat1, lon1, lat2, lon2)
    out_azi = out_pair[0].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
    out_s12 = out_pair[1].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
    loop = (
        _inv_ell_loop_parallel
        if _use_parallel(parallel, n, parallel_threshold)
        else _inv_ell_loop_serial
    )
    loop(
        _as_1d_nocopy(ba1),
        _as_1d_nocopy(bo1),
        _as_1d_nocopy(ba2),
        _as_1d_nocopy(bo2),
        ell_buf,
        out_azi,
        out_s12,
    )
    if out_pair is not None:
        return out_pair
    return out_azi.reshape(out_shape), out_s12.reshape(out_shape)


def rhumb_direct_ellipsoid_numba(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    azi: NDArray[Any],
    s12: NDArray[Any],
    ell_buf: FloatArray,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> tuple[FloatArray, FloatArray]:
    """Numba-accelerated direct rhumb kernel for an arbitrary packed ellipsoid."""
    s1 = lat1.shape
    same_shape = s1 == lon1.shape == azi.shape == s12.shape
    out_shape = s1 if same_shape else np.broadcast_shapes(s1, lon1.shape, azi.shape, s12.shape)
    n = lat1.size if same_shape else math.prod(out_shape)
    out_pair: tuple[FloatArray, FloatArray] | None = None
    if out is not None:
        out_pair = _validate_out2(out, out_shape)
        lat1, lon1, azi, s12 = _guard_alias4(lat1, lon1, azi, s12, out_pair)
    if n == 0:
        if out_pair is not None:
            return out_pair
        empty: FloatArray = np.empty(out_shape, dtype=np.float64)
        return empty, empty.copy()
    if same_shape:
        ba1, bo1, baz, bdist = lat1, lon1, azi, s12
    else:
        ba1, bo1, baz, bdist = np.broadcast_arrays(lat1, lon1, azi, s12)
    out_lat2 = out_pair[0].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
    out_lon2 = out_pair[1].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
    loop = (
        _dir_ell_loop_parallel
        if _use_parallel(parallel, n, parallel_threshold)
        else _dir_ell_loop_serial
    )
    loop(
        _as_1d_nocopy(ba1),
        _as_1d_nocopy(bo1),
        _as_1d_nocopy(baz),
        _as_1d_nocopy(bdist),
        ell_buf,
        out_lat2,
        out_lon2,
    )
    if out_pair is not None:
        return out_pair
    return out_lat2.reshape(out_shape), out_lon2.reshape(out_shape)


def rhumb_distance_ellipsoid_numba(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    ell_buf: FloatArray,
    *,
    out: FloatArray | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> FloatArray:
    """Numba-accelerated distance-only rhumb kernel for an arbitrary packed ellipsoid."""
    s1 = lat1.shape
    same_shape = s1 == lon1.shape == lat2.shape == lon2.shape
    out_shape = s1 if same_shape else np.broadcast_shapes(s1, lon1.shape, lat2.shape, lon2.shape)
    n = lat1.size if same_shape else math.prod(out_shape)
    out_arr: FloatArray | None = None
    if out is not None:
        out_arr = _validate_out1(out, out_shape)
        lat1, lon1, lat2, lon2 = _guard_alias4(lat1, lon1, lat2, lon2, (out_arr,))
    if n == 0:
        return out_arr if out_arr is not None else np.empty(out_shape, dtype=np.float64)
    if same_shape:
        ba1, bo1, ba2, bo2 = lat1, lon1, lat2, lon2
    else:
        ba1, bo1, ba2, bo2 = np.broadcast_arrays(lat1, lon1, lat2, lon2)
    out_s12 = out_arr.reshape(-1) if out_arr is not None else np.empty(n, dtype=np.float64)
    loop = (
        _dist_ell_loop_parallel
        if _use_parallel(parallel, n, parallel_threshold)
        else _dist_ell_loop_serial
    )
    loop(
        _as_1d_nocopy(ba1),
        _as_1d_nocopy(bo1),
        _as_1d_nocopy(ba2),
        _as_1d_nocopy(bo2),
        ell_buf,
        out_s12,
    )
    return out_arr if out_arr is not None else out_s12.reshape(out_shape)


def rhumb_azimuth_ellipsoid_numba(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    ell_buf: FloatArray,
    *,
    out: FloatArray | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> FloatArray:
    """Numba-accelerated azimuth-only rhumb kernel for an arbitrary packed ellipsoid."""
    s1 = lat1.shape
    same_shape = s1 == lon1.shape == lat2.shape == lon2.shape
    out_shape = s1 if same_shape else np.broadcast_shapes(s1, lon1.shape, lat2.shape, lon2.shape)
    n = lat1.size if same_shape else math.prod(out_shape)
    out_arr: FloatArray | None = None
    if out is not None:
        out_arr = _validate_out1(out, out_shape)
        lat1, lon1, lat2, lon2 = _guard_alias4(lat1, lon1, lat2, lon2, (out_arr,))
    if n == 0:
        return out_arr if out_arr is not None else np.empty(out_shape, dtype=np.float64)
    if same_shape:
        ba1, bo1, ba2, bo2 = lat1, lon1, lat2, lon2
    else:
        ba1, bo1, ba2, bo2 = np.broadcast_arrays(lat1, lon1, lat2, lon2)
    out_azi = out_arr.reshape(-1) if out_arr is not None else np.empty(n, dtype=np.float64)
    loop = (
        _azi_ell_loop_parallel
        if _use_parallel(parallel, n, parallel_threshold)
        else _azi_ell_loop_serial
    )
    loop(
        _as_1d_nocopy(ba1),
        _as_1d_nocopy(bo1),
        _as_1d_nocopy(ba2),
        _as_1d_nocopy(bo2),
        ell_buf,
        out_azi,
    )
    return out_arr if out_arr is not None else out_azi.reshape(out_shape)
