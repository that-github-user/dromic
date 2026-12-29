"""Geodesics for arrays of other libraries, by pure functions without branches.

All functions consist of operations of the Python Array API standard (2023.12). They write to no
array and wait for no values, so JAX can compile them and GPUs can run them. PyTorch comes in
through :mod:`dromic._torch`, which computes with tensors in main memory in faster ways.

- **Between two points, for** ``0 < f <= 1/290``, WGS84 included: two geodesics per pair, the first
  one at an explicit place, without iteration (:mod:`dromic._inverse_array_api`). The derivatives
  come from the second geodesic alone and are exact to rounding errors.
- **Between two points on a sphere:** one geodesic, whose place is known there.
- **Between two points, for other flattenings:** Karney's (2013) method with a start in closed form
  and 12 masked Newton steps. All singular operations (``sqrt``, ``hypot``, ``atan2``, ``cbrt``,
  ``/``) guard their arguments and results, so no derivative is ``NaN`` for coincident points,
  poles, the equator, meridians, and antipodes.
- **From a point in a direction:** Karney's series for all ellipsoids, as sums over products of a
  sine and a cosine (:func:`_sines`). Meridians, the equator, and poles are no special cases,
  neither for the results nor for their derivatives.

**Precision.** With ``float64``, the errors are at most 15 nanometers for ``|f| <= 0.01``, and the
relative errors of lengths up to 1,000 km on WGS84 are below ``1e-15``.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Any

import numpy as np

from dromic._arrays import (
    array,
    azimuth,
    empty,
    indices,
    latitude_sine_cosine,
    longitude,
    resolve,
    sine_cosine,
    spaced,
)
from dromic._constants import WGS84_A, WGS84_F
from dromic._geodesic_numpy import (
    WGS84_GEOD_PARAMS,
    GeodesicEllipsoidParams,
    make_geodesic_ellipsoid_params,
)
from dromic._inverse_array_api import inverse_arrays, sphere_arrays
from dromic._rhumb_array_api import _columns, _numbers, _same_length, check_intermediate, with_ends
from dromic._torch import geodesic_ends, geodesics, is_tensor

_PI: float = math.pi
_DEG2RAD: float = math.pi / 180.0
_RAD2DEG: float = 180.0 / math.pi
_NEWTON_ITERS: int = 12


def _get_ell(a: float, f: float) -> GeodesicEllipsoidParams:
    if a == WGS84_A and f == WGS84_F:
        return WGS84_GEOD_PARAMS
    return make_geodesic_ellipsoid_params(a, f)


# ---------------------------------------------------------------------------
# Autodiff-safe Array API 2023.12 math primitives (double-where guarded)
# ---------------------------------------------------------------------------


def _safe_sqrt_xp(xp: Any, v: Any, zero: Any, one: Any) -> Any:
    """Autodiff-safe `sqrt(max(v, 0))` avoiding `Inf -> NaN` VJP at `v <= 0`."""
    z = v <= 0.0
    return xp.where(z, zero, xp.sqrt(xp.where(z, one, v)))


def _safe_div_xp(xp: Any, num: Any, den: Any, zero: Any, one: Any) -> Any:
    """Autodiff-safe division `num / den` returning `0` when `den == 0` with zero NaN VJP."""
    z = den == 0.0
    return xp.where(z, zero, num / xp.where(z, one, den))


def _safe_hypot_xp(xp: Any, x: Any, y: Any, zero: Any, one: Any) -> Any:
    """Overflow-safe, autodiff-safe `sqrt(x^2 + y^2)` with zero NaN VJP at `(0, 0)`."""
    ax = xp.abs(x)
    ay = xp.abs(y)
    m = xp.maximum(ax, ay)
    z = m == 0.0
    safe_m = xp.where(z, one, m)
    rx = ax / safe_m
    ry = ay / safe_m
    s2 = rx * rx + ry * ry
    return xp.where(z, zero, safe_m * xp.sqrt(xp.where(z, one, s2)))


def _safe_norm2_xp(xp: Any, x: Any, y: Any, zero: Any, one: Any) -> tuple[Any, Any]:
    """Autodiff-safe normalization of `(x, y)` to unit length."""
    r = _safe_hypot_xp(xp, x, y, zero, one)
    z = r == 0.0
    safe_r = xp.where(z, one, r)
    return xp.where(z, zero, x / safe_r), xp.where(z, one, y / safe_r)


def _safe_atan2_xp(xp: Any, y: Any, x: Any, zero: Any, one: Any) -> Any:
    """Autodiff-safe `atan2(y, x)` guarding `(0, 0)` against `0/0 = NaN` VJP."""
    both0 = (y == 0.0) & (x == 0.0)
    return xp.where(both0, zero, xp.atan2(xp.where(both0, zero, y), xp.where(both0, one, x)))


def _safe_cbrt_xp(xp: Any, x: Any, zero: Any, one: Any, c_third: Any) -> Any:
    """Autodiff-safe real cube root targeting Array API 2023.12 (no `xp.cbrt` required)."""
    ax = xp.abs(x)
    z = ax == 0.0
    safe_ax = xp.where(z, one, ax)
    if hasattr(xp, "pow"):
        mag = xp.pow(safe_ax, c_third)
    else:
        s1 = xp.sqrt(safe_ax)
        s2 = xp.sqrt(s1)
        t = xp.sqrt(s1 * s2)
        for _ in range(6):
            t3 = t * t * t
            t = t * (t3 + 2.0 * safe_ax) / (2.0 * t3 + safe_ax)
        mag = t
    return xp.where(z, zero, xp.where(x < 0.0, -mag, mag))


def _rem360_xp(xp: Any, d: Any, zero: Any) -> Any:
    """Exact IEEE remainder in `[-180, 180]` across full floating range."""
    big = xp.abs(d) > 1e12
    safe_small = xp.where(big, zero, d)
    rem_small = safe_small - 360.0 * xp.round(safe_small / 360.0)
    safe_big = xp.where(big, d, zero)
    rem_big = xp.remainder(safe_big, xp.full_like(zero, 360.0))
    rem_big = xp.where(
        rem_big > 180.0,
        rem_big - 360.0,
        xp.where((rem_big == 180.0) & (safe_big < 0.0), -rem_big, rem_big),
    )
    return xp.where(big, rem_big, rem_small)


def _ang_normalize_xp(xp: Any, x: Any, zero: Any, c180: Any) -> Any:
    """Normalize angle in degrees into `(-180, 180]` (GeographicLib `AngNormalize`)."""
    in_r = (x >= -180.0) & (x <= 180.0)
    r = xp.where(in_r, x, _rem360_xp(xp, x, zero))
    return xp.where(r == -180.0, c180, r)


def _two_sum_xp(a: Any, b: Any) -> tuple[Any, Any]:
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


def _ang_diff_geod_xp(xp: Any, x: Any, y: Any, zero: Any, c180: Any) -> tuple[Any, Any]:
    s, t = _two_sum_xp(_ang_normalize_xp(xp, -x, zero, c180), _ang_normalize_xp(xp, y, zero, c180))
    d = _ang_normalize_xp(xp, s, zero, c180)
    d = xp.where((d == 180.0) & (t > 0.0), -c180, d)
    return _two_sum_xp(d, t)


def _ang_round_xp(xp: Any, x: Any, zero: Any) -> Any:
    """Small angles as multiples of `2^-57`. Zeros keep their sign, and their slope."""
    z = 1.0 / 16.0
    small = (xp.abs(x) < z) & (x != 0.0)
    y = xp.where(small, x, zero)
    return xp.where(small, xp.where(x < 0.0, (z + y) - z, z - (z - y)), x)


def _sincosdx_xp(xp: Any, x: Any, zero: Any) -> tuple[Any, Any]:
    """Exact quadrant-reduced `(sin(x deg), cos(x deg))` preserving `sin(-0.0) == -0.0`."""
    in_r = (x >= -180.0) & (x <= 180.0)
    r = xp.where(in_r, x, _rem360_xp(xp, x, zero))
    q = xp.round(r / 90.0)
    rem = (r - 90.0 * q) * _DEG2RAD
    sn = xp.sin(rem)
    cs = xp.cos(rem)
    q0 = q == 0.0
    q1 = q == 1.0
    q2 = (q == 2.0) | (q == -2.0)
    sinx = xp.where(q0, sn, xp.where(q1, cs, xp.where(q2, -sn, -cs)))
    cosx = xp.where(q0, cs, xp.where(q1, -sn, xp.where(q2, -cs, sn)))
    # A sum with zero has no negative sign if it is zero
    nz = x != 0.0
    return xp.where(nz, sinx + zero, sinx), xp.where(nz, cosx + zero, cosx)


def _atan2dx_xp(xp: Any, y: Any, x: Any, zero: Any, one: Any, c180: Any) -> Any:
    """Autodiff-safe octant-reduced `atan2(y, x)` in degrees in `(-180, 180]`."""
    ay = xp.abs(y)
    ax = xp.abs(x)
    swap = ay > ax
    x1 = xp.where(swap, y, x)
    y1 = xp.where(swap, x, y)
    neg_x = x1 < 0.0
    x2 = xp.where(neg_x, -x1, x1)
    ang = _safe_atan2_xp(xp, y1, x2, zero, one) * _RAD2DEG
    res_noswap = xp.where(neg_x, xp.where(y1 >= 0.0, c180, -c180) - ang, ang)
    res_swap = xp.where(neg_x, -90.0 + ang, 90.0 - ang)
    return xp.where(swap, res_swap, res_noswap)


def _azi_to_dromic_xp(xp: Any, az: Any, zero: Any) -> Any:
    out = xp.where(az < 0.0, az + 360.0, az)
    return xp.where(out >= 360.0, out - 360.0, out) + zero


# ---------------------------------------------------------------------------
# Karney (2013) order-6 functional Clenshaw & Astroid helpers
# ---------------------------------------------------------------------------


def _sin_cos_series_sin6_xp(
    sinx: Any,
    cosx: Any,
    c0: Any,
    c1: Any,
    c2: Any,
    c3: Any,
    c4: Any,
    c5: Any,
) -> Any:
    ar = 2.0 * (cosx - sinx) * (cosx + sinx)
    b5 = ar * c5 + c4
    b4 = ar * b5 - c5 + c3
    b3 = ar * b4 - b5 + c2
    b2 = ar * b3 - b4 + c1
    b1 = ar * b2 - b3 + c0
    return (2.0 * sinx * cosx) * b1


def _sin_cos_series_sin5_xp(
    sinx: Any,
    cosx: Any,
    c0: Any,
    c1: Any,
    c2: Any,
    c3: Any,
    c4: Any,
) -> Any:
    ar = 2.0 * (cosx - sinx) * (cosx + sinx)
    b4 = ar * c4 + c3
    b3 = ar * b4 - c4 + c2
    b2 = ar * b3 - b4 + c1
    b1 = ar * b2 - b3 + c0
    return (2.0 * sinx * cosx) * b1


def _a1m1f_xp(eps: Any) -> Any:
    e2 = eps * eps
    t = e2 * (((1.0 / 256.0) * e2 + 1.0 / 64.0) * e2 + 0.25)
    return (t + eps) / (1.0 - eps)


def _a2m1f_xp(eps: Any) -> Any:
    e2 = eps * eps
    t = e2 * (((-11.0 / 256.0) * e2 - 7.0 / 64.0) * e2 - 0.75)
    return (t - eps) / (1.0 + eps)


def _c1f_xp(eps: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
    e2 = eps * eps
    e3 = e2 * eps
    e4 = e2 * e2
    e5 = e4 * eps
    e6 = e4 * e2
    return (
        eps * (((-1.0 / 32.0) * e2 + 3.0 / 16.0) * e2 - 0.5),
        e2 * (((-9.0 / 2048.0) * e2 + 1.0 / 32.0) * e2 - 1.0 / 16.0),
        e3 * ((3.0 / 256.0) * e2 - 1.0 / 48.0),
        e4 * ((3.0 / 512.0) * e2 - 5.0 / 512.0),
        e5 * (-7.0 / 1280.0),
        e6 * (-7.0 / 2048.0),
    )


def _c2f_xp(eps: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
    e2 = eps * eps
    e3 = e2 * eps
    e4 = e2 * e2
    e5 = e4 * eps
    e6 = e4 * e2
    return (
        eps * (((1.0 / 32.0) * e2 + 1.0 / 16.0) * e2 + 0.5),
        e2 * (((35.0 / 2048.0) * e2 + 1.0 / 32.0) * e2 + 3.0 / 16.0),
        e3 * ((5.0 / 256.0) * e2 + 5.0 / 48.0),
        e4 * ((7.0 / 512.0) * e2 + 35.0 / 512.0),
        e5 * (63.0 / 1280.0),
        e6 * (77.0 / 2048.0),
    )


def _a3f_xp(a3x: tuple[float, float, float, float, float, float], eps: Any) -> Any:
    return ((((a3x[5] * eps + a3x[4]) * eps + a3x[3]) * eps + a3x[2]) * eps + a3x[1]) * eps + a3x[0]


def _c3f_xp(c3x: tuple[float, ...], eps: Any) -> tuple[Any, Any, Any, Any, Any]:
    e2 = eps * eps
    e3 = e2 * eps
    e4 = e2 * e2
    e5 = e4 * eps
    return (
        eps * ((((c3x[4] * eps + c3x[3]) * eps + c3x[2]) * eps + c3x[1]) * eps + c3x[0]),
        e2 * (((c3x[8] * eps + c3x[7]) * eps + c3x[6]) * eps + c3x[5]),
        e3 * ((c3x[11] * eps + c3x[10]) * eps + c3x[9]),
        e4 * (c3x[13] * eps + c3x[12]),
        e5 * c3x[14],
    )


def _astroid_xp(xp: Any, x: Any, y: Any, zero: Any, one: Any, c_third: Any) -> Any:
    """Branchless autodiff-safe closed-form Cardano/trigonometric Karney Astroid solver."""
    p = x * x
    q = y * y
    r = (p + q - 1.0) / 6.0
    deg = (q == 0.0) & (r <= 0.0)
    s = p * q * 0.25
    r2 = r * r
    r3 = r * r2
    disc = s * (s + 2.0 * r3)

    # disc >= 0 branch (Cardano real cube root)
    sqrt_d = _safe_sqrt_xp(xp, disc, zero, one)
    sr3 = s + r3
    t3 = sr3 + xp.where(sr3 < 0.0, -sqrt_d, sqrt_d)
    t = _safe_cbrt_xp(xp, t3, zero, one, c_third)
    u_pos = r + t + _safe_div_xp(xp, r2, t, zero, one)

    # disc < 0 branch (trigonometric casus irreducibilis)
    sqrt_nd = _safe_sqrt_xp(xp, -disc, zero, one)
    ang = _safe_atan2_xp(xp, sqrt_nd, -sr3, zero, one)
    u_neg = r + 2.0 * r * xp.cos(ang / 3.0)

    u = xp.where(disc >= 0.0, u_pos, u_neg)
    v = _safe_sqrt_xp(xp, u * u + q, zero, one)
    uv = xp.where(u < 0.0, _safe_div_xp(xp, q, v - u, zero, one), u + v)
    w = _safe_div_xp(xp, uv - q, 2.0 * v, zero, one)
    k = _safe_div_xp(xp, uv, _safe_sqrt_xp(xp, uv + w * w, zero, one) + w, zero, one)
    return xp.where(deg, zero, k)


def _lengths_m12b_xp(
    ell: GeodesicEllipsoidParams,
    eps: Any,
    sig12: Any,
    ssig1: Any,
    csig1: Any,
    dn1: Any,
    ssig2: Any,
    csig2: Any,
    dn2: Any,
) -> tuple[Any, Any, Any]:
    """Compute `(s12b, m12b, m0x)` functionally for Karney Newton derivative & meridian checks."""
    a1 = _a1m1f_xp(eps)
    c1 = _c1f_xp(eps)
    b1 = _sin_cos_series_sin6_xp(ssig2, csig2, *c1) - _sin_cos_series_sin6_xp(ssig1, csig1, *c1)
    ab1 = (1.0 + a1) * b1
    a2 = _a2m1f_xp(eps)
    c2 = _c2f_xp(eps)
    b2 = _sin_cos_series_sin6_xp(ssig2, csig2, *c2) - _sin_cos_series_sin6_xp(ssig1, csig1, *c2)
    ab2 = (1.0 + a2) * b2
    m0x = a1 - a2
    j12 = m0x * sig12 + (ab1 - ab2)
    s12b = (1.0 + a1) * sig12 + ab1
    m12b = dn2 * (csig1 * ssig2) - dn1 * (ssig1 * csig2) - csig1 * csig2 * j12
    return s12b, m12b, m0x


# ---------------------------------------------------------------------------
# Pure-Functional Inverse Geodesic Core
# ---------------------------------------------------------------------------


def _inverse(
    lat1: Any, lon1: Any, lat2: Any, lon2: Any, *, length: bool, azimuths: bool, a: float, f: float
) -> tuple[Any, Any, Any]:
    """`(azi1, azi2, s12)`. Results that are not asked for may be `None`."""
    ell = _get_ell(a, f)
    xp, dt, device, (la1, lo1, la2, lo2) = resolve(lat1, lon1, lat2, lon2)
    points = la1, lo1, la2, lo2
    solve: Any
    if ell.is_sphere:
        solve = partial(sphere_arrays, xp, device, a=ell.a)
    elif ell.inverse is not None:
        solve = partial(inverse_arrays, xp, device, series=ell.inverse)
    else:
        solve = partial(_iterated_xp, xp, dt, device, ell=ell)
    if is_tensor(la1):
        # All results, because the engine has them anyway
        whole = partial(solve, length=True, azimuths=azimuths)
        return geodesics(points, ell.a, ell.f, azimuths, whole)
    results: tuple[Any, Any, Any] = solve(points, length=length, azimuths=azimuths)
    return results


def _iterated_xp(
    xp: Any, dt: Any, device: Any, points: Any, ell: Any, *, length: bool, azimuths: bool
) -> tuple[Any, Any, Any]:
    """The inverse problem by Karney's (2013) method, for ``f < 0`` and for ``f > 1/290``.

    At a pole, the slopes for the latitude of this point are zero here.
    """
    la1_b, lo1_b, la2_b, lo2_b = xp.broadcast_arrays(*points)

    finfo = xp.finfo(dt)
    tol0 = float(finfo.eps)
    tol1 = 200.0 * tol0
    tol2 = math.sqrt(tol0)
    xthresh = 1000.0 * tol2
    tiny_f = math.sqrt(float(finfo.smallest_normal))
    etol2 = 0.1 * tol2 / math.sqrt(max(abs(ell.f), 0.001) * min(1.0 - 0.5 * ell.f, 1.0) * 0.5)

    zero = array(xp, 0.0, dt, device)
    one = array(xp, 1.0, dt, device)
    neg_one = array(xp, -1.0, dt, device)
    c180 = array(xp, 180.0, dt, device)
    tiny_s = array(xp, tiny_f, dt, device)
    c_third = array(xp, 1.0 / 3.0, dt, device)
    nan_s = array(xp, xp.nan, dt, device)

    valid = (
        (xp.abs(la1_b) <= 90.0) & (xp.abs(la2_b) <= 90.0) & xp.isfinite(lo1_b) & xp.isfinite(lo2_b)
    )
    la1 = xp.where(valid, la1_b, zero)
    lo1 = xp.where(valid, lo1_b, zero)
    la2 = xp.where(valid, la2_b, zero)
    lo2 = xp.where(valid, lo2_b, zero)

    lon12_raw, lon12s_raw = _ang_diff_geod_xp(xp, lo1, lo2, zero, c180)
    lonsign = xp.where(xp.copysign(one, lon12_raw) < 0.0, neg_one, one)
    lon12 = lonsign * _ang_round_xp(xp, lon12_raw, zero)
    lon12s = _ang_round_xp(xp, (180.0 - lon12) - lonsign * lon12s_raw, zero)
    lam12 = lon12 * _DEG2RAD

    gt90 = lon12 > 90.0
    ang_sc = xp.where(gt90, lon12s, lon12)
    slam12, clam12_raw = _sincosdx_xp(xp, ang_sc, zero)
    clam12 = xp.where(gt90, -clam12_raw, clam12_raw)

    la1_r = _ang_round_xp(xp, la1, zero)
    la2_r = _ang_round_xp(xp, la2, zero)
    swap = xp.abs(la1_r) < xp.abs(la2_r)
    swapp = xp.where(swap, neg_one, one)
    lonsign = xp.where(swap, -lonsign, lonsign)
    la1_s = xp.where(swap, la2_r, la1_r)
    la2_s = xp.where(swap, la1_r, la2_r)
    latsign = xp.where(xp.copysign(one, la1_s) < 0.0, one, neg_one)
    la1_c = la1_s * latsign
    la2_c = la2_s * latsign

    sbet1, cbet1 = _sincosdx_xp(xp, la1_c, zero)
    sbet2, cbet2 = _sincosdx_xp(xp, la2_c, zero)
    sbet1, cbet1 = _safe_norm2_xp(xp, sbet1 * ell.f1, cbet1, zero, one)
    sbet2, cbet2 = _safe_norm2_xp(xp, sbet2 * ell.f1, cbet2, zero, one)
    cbet1 = xp.maximum(cbet1, tiny_s)
    cbet2 = xp.maximum(cbet2, tiny_s)

    meridian = (la1_c == -90.0) | (slam12 == 0.0)

    # Ellipsoidal branchless Karney (2013) solver
    dn1 = _safe_sqrt_xp(xp, 1.0 + ell.ep2 * sbet1 * sbet1, zero, one)
    dn2 = _safe_sqrt_xp(xp, 1.0 + ell.ep2 * sbet2 * sbet2, zero, one)

    # 1. Meridian candidate (with prolate conjugate point check)
    csig1_m = clam12 * cbet1
    csig2_m = cbet2
    sig12_m = _safe_atan2_xp(
        xp,
        xp.maximum(csig1_m * sbet2 - sbet1 * csig2_m, zero),
        csig1_m * csig2_m + sbet1 * sbet2,
        zero,
        one,
    )
    eps_n = array(xp, ell.n, dt, device)
    s12b_m, m12b_m, _ = _lengths_m12b_xp(
        ell, eps_n, sig12_m, sbet1, csig1_m, dn1, sbet2, csig2_m, dn2
    )
    meridian_ok = meridian & ((sig12_m < 1.0) | (m12b_m >= 0.0))
    s12_merid = xp.where(sig12_m < 3.0 * tiny_f, zero, s12b_m * ell.b)

    # 2. Equatorial candidate
    if ell.f <= 0.0:
        equator = (~meridian_ok) & (sbet1 == 0.0)
    else:
        equator = (~meridian_ok) & (sbet1 == 0.0) & (lon12s >= ell.f * 180.0)
    s12_eq = ell.a * lam12

    # 3. Branchless InverseStart (shortline + spherical + Astroid cubic)
    sbet12 = sbet2 * cbet1 - cbet2 * sbet1
    cbet12 = cbet2 * cbet1 + sbet2 * sbet1
    sbet12a = sbet2 * cbet1 + cbet2 * sbet1
    shortline = (cbet12 >= 0.0) & (sbet12 < 0.5) & (cbet2 * lam12 < 0.5)

    sbetm2_num = xp.where(shortline, (sbet1 + sbet2) * (sbet1 + sbet2), zero)
    sbetm2_den = xp.where(shortline, sbetm2_num + (cbet1 + cbet2) * (cbet1 + cbet2), one)
    sbetm2 = sbetm2_num / sbetm2_den
    dnm = xp.where(shortline, _safe_sqrt_xp(xp, 1.0 + ell.ep2 * sbetm2, zero, one), one)
    omg12_sh = lam12 / (ell.f1 * dnm)
    somg12 = xp.where(shortline, xp.sin(omg12_sh), slam12)
    comg12 = xp.where(shortline, xp.cos(omg12_sh), clam12)

    salp1_sph = cbet2 * somg12
    calp1_sph = xp.where(
        comg12 >= 0.0,
        sbet12 + cbet2 * sbet1 * _safe_div_xp(xp, somg12 * somg12, 1.0 + comg12, zero, one),
        sbet12a - cbet2 * sbet1 * _safe_div_xp(xp, somg12 * somg12, 1.0 - comg12, zero, one),
    )
    ssig12_0 = _safe_hypot_xp(xp, salp1_sph, calp1_sph, zero, one)
    csig12_0 = sbet1 * sbet2 + cbet1 * cbet2 * comg12

    short_fast = (~meridian_ok) & (~equator) & shortline & (ssig12_0 < etol2)
    sig12_sh = _safe_atan2_xp(xp, ssig12_0, csig12_0, zero, one)
    s12_sh = sig12_sh * dnm * ell.b
    salp2_sh_raw = cbet1 * somg12
    calp2_sh_raw = sbet12 - cbet1 * sbet2 * xp.where(
        comg12 >= 0.0,
        _safe_div_xp(xp, somg12 * somg12, 1.0 + comg12, zero, one),
        1.0 - comg12,
    )
    salp2_sh, calp2_sh = _safe_norm2_xp(xp, salp2_sh_raw, calp2_sh_raw, zero, one)

    # Near-antipodal Astroid starter (double-where guarded so non-antipodal / polar lanes
    # never overflow `1 / cbet1^2` or leak NaN reverse-mode gradients!)
    near_antipodal = (
        valid
        & (~meridian_ok)
        & (~equator)
        & (~short_fast)
        & (csig12_0 < 0.0)
        & (ssig12_0 < 6.0 * abs(ell.n) * _PI * cbet1 * cbet1)
    )
    lam12x = xp.where(near_antipodal, _safe_atan2_xp(xp, -slam12, -clam12, zero, one), zero)
    sbet12a_a = xp.where(near_antipodal, sbet12a, zero)
    sbet1_a = xp.where(near_antipodal, sbet1, zero)
    cbet1_a = xp.where(near_antipodal, cbet1, one)
    sbet2_a = xp.where(near_antipodal, sbet2, zero)
    cbet2_a = xp.where(near_antipodal, cbet2, one)
    dn1_a = xp.where(near_antipodal, dn1, one)
    dn2_a = xp.where(near_antipodal, dn2, one)
    if ell.f >= 0.0:
        k2_a = sbet1_a * sbet1_a * ell.ep2
        eps_a = k2_a / (2.0 * (1.0 + _safe_sqrt_xp(xp, 1.0 + k2_a, zero, one)) + k2_a)
        lamscale = ell.f * cbet1_a * _a3f_xp(ell.a3x, eps_a) * _PI
        x_ast = _safe_div_xp(xp, lam12x, lamscale, zero, one)
        y_ast = _safe_div_xp(
            xp, _safe_div_xp(xp, sbet12a_a, cbet1_a, zero, one), lamscale, zero, one
        )
    else:
        cbet12a = cbet2_a * cbet1_a - sbet2_a * sbet1_a
        bet12a = _safe_atan2_xp(xp, sbet12a_a, cbet12a, zero, one)
        _, m12b_a, m0_a = _lengths_m12b_xp(
            ell, eps_n, _PI + bet12a, sbet1_a, -cbet1_a, dn1_a, sbet2_a, cbet2_a, dn2_a
        )
        x_ast = -1.0 + _safe_div_xp(
            xp,
            _safe_div_xp(xp, m12b_a, cbet1_a * cbet2_a, zero, one),
            m0_a * _PI,
            zero,
            one,
        )
        betscale = xp.where(
            x_ast < -0.01,
            _safe_div_xp(xp, sbet12a_a, x_ast, zero, one),
            (-ell.f * _PI) * cbet1_a * cbet1_a,
        )
        lamscale = _safe_div_xp(xp, betscale, cbet1_a, zero, one)
        y_ast = _safe_div_xp(xp, lam12x, lamscale, zero, one)

    strip_cut = (y_ast > -tol1) & (x_ast > -1.0 - xthresh)
    if ell.f >= 0.0:
        sa1_cut = xp.minimum(-x_ast, one)
        ca1_cut = -_safe_sqrt_xp(xp, 1.0 - sa1_cut * sa1_cut, zero, one)
    else:
        ca1_cut = xp.maximum(x_ast, xp.where(x_ast > -tol1, zero, neg_one))
        sa1_cut = _safe_sqrt_xp(xp, 1.0 - ca1_cut * ca1_cut, zero, one)

    k_ast = _astroid_xp(xp, x_ast, y_ast, zero, one, c_third)
    omg12a = lamscale * (
        _safe_div_xp(xp, -x_ast * k_ast, 1.0 + k_ast, zero, one)
        if ell.f >= 0.0
        else _safe_div_xp(xp, -y_ast * (1.0 + k_ast), k_ast, zero, one)
    )
    somg12_a = xp.sin(omg12a)
    comg12_a = -xp.cos(omg12a)
    sa1_ast = cbet2 * somg12_a
    ca1_ast = sbet12a - cbet2 * sbet1 * _safe_div_xp(
        xp, somg12_a * somg12_a, 1.0 - comg12_a, zero, one
    )

    sa1_na = xp.where(strip_cut, sa1_cut, sa1_ast)
    ca1_na = xp.where(strip_cut, ca1_cut, ca1_ast)

    salp1_raw = xp.where(near_antipodal, sa1_na, salp1_sph)
    calp1_raw = xp.where(near_antipodal, ca1_na, calp1_sph)
    salp1_n, calp1_n = _safe_norm2_xp(xp, salp1_raw, calp1_raw, zero, one)
    pos_sa1 = salp1_raw > 0.0
    salp1_init = xp.where(pos_sa1, salp1_n, one)
    calp1_init = xp.where(pos_sa1, calp1_n, zero)

    # 4. Fixed-count masked Karney Newton iterations with branchless bisection safeguard.
    # Double-where sanitize non-oblique lanes to a tame O(1) oblique dummy state so
    # inactive coincident/polar/equatorial lanes never underflow or leak NaN VJP gradients.
    oblique = valid & (~meridian_ok) & (~equator) & (~short_fast)
    c_half = array(xp, 0.5, dt, device)
    c_r3h = array(xp, 0.8660254037844386, dt, device)
    c_01 = array(xp, 0.1, dt, device)
    c_995 = array(xp, 0.99498743710662, dt, device)

    sb1_n = xp.where(oblique, sbet1, -c_half)
    cb1_n = xp.where(oblique, cbet1, c_r3h)
    dn1_n = xp.where(oblique, dn1, one)
    sb2_n = xp.where(oblique, sbet2, c_01)
    cb2_n = xp.where(oblique, cbet2, c_995)
    dn2_n = xp.where(oblique, dn2, one)
    sl12_n = xp.where(oblique, slam12, c_half)
    cl12_n = xp.where(oblique, clam12, c_r3h)

    salp1 = xp.where(oblique, salp1_init, c_half)
    calp1 = xp.where(oblique, calp1_init, c_r3h)

    salp1a = xp.full_like(salp1, tiny_f)
    calp1a = xp.full_like(calp1, 1.0)
    salp1b = xp.full_like(salp1, tiny_f)
    calp1b = xp.full_like(calp1, -1.0)

    active = oblique
    tripn = xp.zeros_like(oblique)

    diff_bet = xp.where(
        cb1_n < -sb1_n,
        (cb2_n - cb1_n) * (cb1_n + cb2_n),
        (sb1_n - sb2_n) * (sb1_n + sb2_n),
    )
    salp2_ob = salp1
    calp2_ob = calp1
    sig12_ob = xp.zeros_like(salp1)
    ssig1_ob = xp.zeros_like(salp1)
    csig1_ob = xp.ones_like(salp1)
    ssig2_ob = xp.zeros_like(salp1)
    csig2_ob = xp.ones_like(salp1)
    eps_ob = xp.zeros_like(salp1)

    for _ in range(_NEWTON_ITERS):
        ca1_eff = xp.where((sb1_n == 0.0) & (calp1 == 0.0), -tiny_s, calp1)
        sa0 = salp1 * cb1_n
        ca0 = _safe_hypot_xp(xp, ca1_eff, salp1 * sb1_n, zero, one)

        ca1cb1 = ca1_eff * cb1_n
        ss1, cs1 = _safe_norm2_xp(xp, sb1_n, ca1cb1, zero, one)
        so1, co1 = _safe_norm2_xp(xp, sa0 * sb1_n, ca1cb1, zero, one)

        sa2 = _safe_div_xp(xp, sa0, cb2_n, zero, one)
        ca2 = _safe_div_xp(
            xp, _safe_sqrt_xp(xp, ca1cb1 * ca1cb1 + diff_bet, zero, one), cb2_n, zero, one
        )
        ca2cb2 = ca2 * cb2_n
        ss2, cs2 = _safe_norm2_xp(xp, sb2_n, ca2cb2, zero, one)
        so2, co2 = _safe_norm2_xp(xp, sa0 * sb2_n, ca2cb2, zero, one)

        sig_it = _safe_atan2_xp(
            xp, xp.maximum(cs1 * ss2 - ss1 * cs2, zero), cs1 * cs2 + ss1 * ss2, zero, one
        )
        so12 = xp.maximum(co1 * so2 - so1 * co2, zero)
        co12 = co1 * co2 + so1 * so2
        eta = _safe_atan2_xp(
            xp, so12 * cl12_n - co12 * sl12_n, co12 * cl12_n + so12 * sl12_n, zero, one
        )

        k2_it = ca0 * ca0 * ell.ep2
        eps_it = k2_it / (2.0 * (1.0 + _safe_sqrt_xp(xp, 1.0 + k2_it, zero, one)) + k2_it)
        c3_it = _c3f_xp(ell.c3x, eps_it)
        b312 = _sin_cos_series_sin5_xp(ss2, cs2, *c3_it) - _sin_cos_series_sin5_xp(ss1, cs1, *c3_it)
        domg = (-ell.f) * _a3f_xp(ell.a3x, eps_it) * sa0 * (sig_it + b312)
        v = eta + domg

        # Record latest evaluation on active lanes
        salp2_ob = xp.where(active, sa2, salp2_ob)
        calp2_ob = xp.where(active, ca2, calp2_ob)
        sig12_ob = xp.where(active, sig_it, sig12_ob)
        ssig1_ob = xp.where(active, ss1, ssig1_ob)
        csig1_ob = xp.where(active, cs1, csig1_ob)
        ssig2_ob = xp.where(active, ss2, ssig2_ob)
        csig2_ob = xp.where(active, cs2, csig2_ob)
        eps_ob = xp.where(active, eps_it, eps_ob)

        tol_it = xp.where(tripn, array(xp, 8.0 * tol0, dt, device), array(xp, tol0, dt, device))
        conv = xp.abs(v) < tol_it
        still_act = active & (~conv)

        # Update bisection brackets safely (comparing calp1 * salp1b > calp1b * salp1 avoids div!)
        upd_b = still_act & (v > 0.0) & (calp1 * salp1b > calp1b * salp1)
        upd_a = still_act & (v < 0.0) & (calp1 * salp1a < calp1a * salp1)
        salp1b = xp.where(upd_b, salp1, salp1b)
        calp1b = xp.where(upd_b, calp1, calp1b)
        salp1a = xp.where(upd_a, salp1, salp1a)
        calp1a = xp.where(upd_a, calp1, calp1a)

        # Derivative dlambda12/dalpha1
        _, m12b_it, _ = _lengths_m12b_xp(ell, eps_it, sig_it, ss1, cs1, dn1_n, ss2, cs2, dn2_n)
        dv_gen = _safe_div_xp(xp, m12b_it * ell.f1, ca2 * cb2_n, zero, one)
        dv_z = _safe_div_xp(xp, -2.0 * ell.f1 * dn1_n, sb1_n, zero, one)
        dv = xp.where(ca2 == 0.0, dv_z, dv_gen)

        good_dv = xp.isfinite(dv) & (dv > 0.0)
        dalp1 = xp.where(good_dv, -_safe_div_xp(xp, v, dv, zero, one), zero)
        sd = xp.sin(dalp1)
        cd = xp.cos(dalp1)
        nsa_n = salp1 * cd + calp1 * sd
        nca_n = calp1 * cd - salp1 * sd
        newton_ok = good_dv & (xp.abs(dalp1) < _PI) & (nsa_n > 0.0)

        nsa_n, nca_n = _safe_norm2_xp(xp, nsa_n, nca_n, zero, one)
        nsa_b, nca_b = _safe_norm2_xp(
            xp, 0.5 * (salp1a + salp1b), 0.5 * (calp1a + calp1b), zero, one
        )

        nsa = xp.where(newton_ok, nsa_n, nsa_b)
        nca = xp.where(newton_ok, nca_n, nca_b)

        salp1 = xp.where(still_act, nsa, salp1)
        calp1 = xp.where(still_act, nca, calp1)
        tripn = xp.where(still_act, newton_ok & (xp.abs(v) <= 16.0 * tol0), tripn)
        active = still_act

    # 5. Assemble final outputs across meridian / equator / shortline / oblique regimes
    s12_out = None
    if length:
        a1_f = _a1m1f_xp(eps_ob)
        c1_f = _c1f_xp(eps_ob)
        b1_f = _sin_cos_series_sin6_xp(ssig2_ob, csig2_ob, *c1_f) - _sin_cos_series_sin6_xp(
            ssig1_ob, csig1_ob, *c1_f
        )
        s12_ob = ((1.0 + a1_f) * (sig12_ob + b1_f)) * ell.b
        s12_val = xp.where(
            meridian_ok, s12_merid, xp.where(equator, s12_eq, xp.where(short_fast, s12_sh, s12_ob))
        )
        s12_val = xp.where(s12_val == 0.0, zero, s12_val)
        s12_out = xp.where(valid, s12_val, nan_s)

    az1_out = None
    az2_out = None
    if azimuths:
        # Along a meridian or the equator, these are zeros with the slopes of the azimuths, which
        # follow from the reduced length
        along = (slam12 == 0.0) & (m12b_m > tol0)
        side = xp.where(along, slam12, zero) / xp.where(along, ell.f1 * m12b_m, one)
        arc = xp.where(equator, lam12 / ell.f1, one)
        up = one / xp.maximum(xp.sin(arc), one * tol0)
        sa1_mer, sa2_mer = xp.where(along, side * cbet2, slam12), side * cbet1
        ca1_eq = (sbet2 - xp.cos(arc) * sbet1) * up
        ca2_eq = (xp.cos(arc) * sbet2 - sbet1) * up

        sa1_fin = xp.where(
            meridian_ok, sa1_mer, xp.where(equator, one, xp.where(short_fast, salp1_init, salp1))
        )
        ca1_fin = xp.where(
            meridian_ok, clam12, xp.where(equator, ca1_eq, xp.where(short_fast, calp1_init, calp1))
        )
        sa2_fin = xp.where(
            meridian_ok, sa2_mer, xp.where(equator, one, xp.where(short_fast, salp2_sh, salp2_ob))
        )
        ca2_fin = xp.where(
            meridian_ok, one, xp.where(equator, ca2_eq, xp.where(short_fast, calp2_sh, calp2_ob))
        )

        s1_f = xp.where(swap, sa2_fin, sa1_fin) * (swapp * lonsign)
        c1_f = xp.where(swap, ca2_fin, ca1_fin) * (swapp * latsign)
        az1_out = xp.where(
            valid, _azi_to_dromic_xp(xp, _atan2dx_xp(xp, s1_f, c1_f, zero, one, c180), zero), nan_s
        )
        s2_f = xp.where(swap, sa1_fin, sa2_fin) * (swapp * lonsign)
        c2_f = xp.where(swap, ca1_fin, ca2_fin) * (swapp * latsign)
        az2_out = xp.where(
            valid, _azi_to_dromic_xp(xp, _atan2dx_xp(xp, s2_f, c2_f, zero, one, c180), zero), nan_s
        )

    return az1_out, az2_out, s12_out


# ---------------------------------------------------------------------------
# Public Array API 2023.12 Geodesic Functions
# ---------------------------------------------------------------------------


def geodesic_inverse_array_api(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
    *,
    a: float = WGS84_A,
    f: float = WGS84_F,
) -> tuple[Any, Any, Any]:
    """Array-API functional inverse geodesic `(azi1, azi2, s12)`."""
    return _inverse(lat1, lon1, lat2, lon2, length=True, azimuths=True, a=a, f=f)


def geodesic_distance_array_api(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
    *,
    a: float = WGS84_A,
    f: float = WGS84_F,
) -> Any:
    """Array-API functional distance-only geodesic `s12` (meters)."""
    _, _, s12 = _inverse(lat1, lon1, lat2, lon2, length=True, azimuths=False, a=a, f=f)
    return s12


def geodesic_azimuth_array_api(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
    *,
    a: float = WGS84_A,
    f: float = WGS84_F,
) -> Any:
    """Array-API functional initial forward geodesic azimuth `azi1` in `[0, 360)`."""
    az1, _, _ = _inverse(lat1, lon1, lat2, lon2, length=False, azimuths=True, a=a, f=f)
    return az1


def _c1_scaled(e2: Any) -> tuple[Any, ...]:
    """``C1[l] / eps^l`` for ``e2 = eps^2``."""
    return (
        ((-1.0 / 32.0) * e2 + 3.0 / 16.0) * e2 - 0.5,
        ((-9.0 / 2048.0) * e2 + 1.0 / 32.0) * e2 - 1.0 / 16.0,
        (3.0 / 256.0) * e2 - 1.0 / 48.0,
        (3.0 / 512.0) * e2 - 5.0 / 512.0,
        -7.0 / 1280.0,
        -7.0 / 2048.0,
    )


def _c1p_scaled(e2: Any) -> tuple[Any, ...]:
    """``C1p[l] / eps^l``."""
    return (
        ((205.0 / 1536.0) * e2 - 9.0 / 32.0) * e2 + 0.5,
        ((1335.0 / 4096.0) * e2 - 37.0 / 96.0) * e2 + 5.0 / 16.0,
        (-75.0 / 128.0) * e2 + 29.0 / 96.0,
        (-2391.0 / 2560.0) * e2 + 539.0 / 1536.0,
        3467.0 / 7680.0,
        38081.0 / 61440.0,
    )


def _c3_scaled(c: tuple[float, ...], eps: Any) -> tuple[Any, ...]:
    """``C3[l] / eps^l``."""
    return (
        (((c[4] * eps + c[3]) * eps + c[2]) * eps + c[1]) * eps + c[0],
        ((c[8] * eps + c[7]) * eps + c[6]) * eps + c[5],
        (c[11] * eps + c[10]) * eps + c[9],
        c[13] * eps + c[12],
        c[14],
    )


def _sines(c: tuple[Any, ...], scale: Any, square: Any, y: Any, x: Any) -> Any:
    """``sum_l c[l] eps^l sin(2 l sigma)`` for ``(y, x) = cos(alpha0) (sin(sigma), cos(sigma))``.

    With ``scale = eps / cos(alpha0)^2`` and ``square = eps^2``, this is a polynomial in ``y`` and
    ``x``. It stays smooth on the equator, where ``sigma`` has no meaning (Clenshaw).
    """
    twice = 2.0 * scale * ((x - y) * (x + y))
    b0: Any = c[-1]
    b1: Any = 0.0
    for value in reversed(c[:-1]):
        b0, b1 = twice * b0 - square * b1 + value, b0
    return (2.0 * scale) * (y * x) * b0


def _rotated(xp: Any, y: Any, x: Any, angle: Any) -> tuple[Any, Any, Any, Any]:
    """``(y, x)`` turned by an angle, and the sine and the cosine of the angle."""
    sin, cos = xp.sin(angle), xp.cos(angle)
    return y * cos + x * sin, x * cos - y * sin, sin, cos


def geodesic_direct_array_api(
    lat1: Any,
    lon1: Any,
    azi1: Any,
    s12: Any,
    *,
    a: float = WGS84_A,
    f: float = WGS84_F,
) -> tuple[Any, Any, Any]:
    """End points of the geodesics from given points with given azimuths and lengths.

    This is Karney's series solution (2013, Section 3) without its special cases for the equator,
    the meridians, and the poles. Neither the results nor their derivatives need any.
    """
    xp, dt, device, lines = resolve(lat1, lon1, azi1, s12)

    def solve(lines: Any) -> tuple[Any, Any, Any]:
        la1, lo1, az1, dist = lines
        return _ends(_numbers(xp, dt, device), la1, lo1, az1, dist, _get_ell(a, f))

    if is_tensor(lines[0]):
        ends: tuple[Any, Any, Any] = geodesic_ends(lines, a, f, solve)
        return ends
    return solve(lines)


def _ends(m: Any, la1: Any, lo1: Any, az1: Any, dist: Any, ell: Any) -> tuple[Any, Any, Any]:
    xp, zero, one = m.xp, m.zero, m.one
    start = (xp.abs(la1) <= 90.0) & xp.isfinite(lo1)
    straight, far = xp.isfinite(az1), xp.isfinite(dist)
    la1, lo1 = xp.where(start, la1, zero), xp.where(start, lo1, zero)
    dist = xp.where(far, dist, zero)

    # The reduced latitude beta, and the geodesic on the auxiliary sphere
    salp, calp = sine_cosine(xp, xp.where(straight, az1, zero), zero)
    y, x = latitude_sine_cosine(xp, la1)
    r = 1.0 / xp.sqrt(1.0 - ell.e2 * (y * y))
    s1, c1 = ell.f1 * y * r, x * r
    across = salp * s1
    k2 = ell.ep2 * (calp * calp + across * across)
    root = 1.0 / (2.0 * (1.0 + xp.sqrt(1.0 + k2)) + k2)
    scale, eps = ell.ep2 * root, k2 * root
    square = eps * eps
    # cos(alpha0) (sin(sigma1), cos(sigma1)), and sin(alpha0)
    y1, x1, side = s1, c1 * calp, salp * c1

    # The arc sigma from the length, by the reversed series
    bend = _sines(_c1_scaled(square), scale, square, y1, x1)
    ty, tx, _, _ = _rotated(xp, y1, x1, bend)
    tau = dist / (ell.b * (1.0 + _a1m1f_xp(eps)))
    uy, ux, _, _ = _rotated(xp, ty, tx, tau)
    back = _c1p_scaled(square)
    sigma = tau + (_sines(back, scale, square, uy, ux) - _sines(back, scale, square, ty, tx))
    y2, x2, sin, cos = _rotated(xp, y1, x1, sigma)

    # The second point
    level = side * side + x2 * x2
    polar = level == 0.0
    c2 = xp.where(polar, zero, xp.sqrt(xp.where(polar, one, level)))
    lat2 = xp.atan2(y2, ell.f1 * c2) * _RAD2DEG
    # Without a path, the point stays where it is, also to the last digit
    rate = calp / (ell.a * (1.0 - ell.e2) * (r * r * r)) * _RAD2DEG
    lat2 = xp.where(dist == 0.0, la1 + dist * rate, lat2)
    azi2 = azimuth(xp, side, xp.where(polar, one, x2), zero, m.turn)
    ahead = c1 * cos - s1 * calp * sin
    still = (ahead == 0.0) & (sin == 0.0)
    omega = xp.atan2(salp * sin, xp.where(still, one, ahead))
    c3 = _c3_scaled(ell.c3x, eps)
    wave = _sines(c3, scale, square, y2, x2) - _sines(c3, scale, square, y1, x1)
    lam = omega - ell.f * side * _a3f_xp(ell.a3x, eps) * (sigma + wave)
    lon2 = longitude(xp, lo1, lam * _RAD2DEG, zero, m.turn)

    known = start & straight & far
    return xp.where(known, lat2, m.nan), xp.where(known, lon2, m.nan), xp.where(known, azi2, m.nan)


def geodesic_cdist_array_api(
    pts1: Any,
    pts2: Any,
    *,
    a: float = WGS84_A,
    f: float = WGS84_F,
) -> Any:
    """Matrix of the lengths of the geodesics between two sets of points."""
    xp, dt, device, (p1, p2) = resolve(pts1, pts2)
    _columns(p1, "pts1")
    _columns(p2, "pts2")
    if p1.shape[0] == 0 or p2.shape[0] == 0:
        return empty(xp, (p1.shape[0], p2.shape[0]), dt, device)
    return geodesic_distance_array_api(
        p1[:, 0:1], p1[:, 1:2], p2[:, 0][None, :], p2[:, 1][None, :], a=a, f=f
    )


def geodesic_pdist_array_api(
    pts: Any,
    *,
    condensed: bool = False,
    a: float = WGS84_A,
    f: float = WGS84_F,
) -> Any:
    """Lengths of the geodesics between all points of a set, as a matrix or its upper half."""
    xp, dt, device, (p,) = resolve(pts)
    _columns(p, "pts")
    n = p.shape[0]
    if not condensed:
        return geodesic_cdist_array_api(p, p, a=a, f=f)
    if n <= 1:
        return empty(xp, (0,), dt, device)
    rows, columns = (indices(xp, index, device) for index in np.triu_indices(n, k=1))
    la, lo = p[:, 0], p[:, 1]
    return geodesic_distance_array_api(la[rows], lo[rows], la[columns], lo[columns], a=a, f=f)


def geodesic_leg_lengths_array_api(
    lats: Any,
    lons: Any,
    *,
    a: float = WGS84_A,
    f: float = WGS84_F,
) -> Any:
    """Lengths of the legs of a path."""
    xp, dt, device, (la, lo) = resolve(lats, lons)
    n = _same_length(la, lo)
    if n <= 1:
        return empty(xp, (0,), dt, device)
    first, second = slice(0, n - 1), slice(1, n)
    return geodesic_distance_array_api(la[first], lo[first], la[second], lo[second], a=a, f=f)


def geodesic_path_length_array_api(
    lats: Any,
    lons: Any,
    *,
    a: float = WGS84_A,
    f: float = WGS84_F,
) -> Any:
    """Length of a path, as an array without dimensions."""
    xp, dt, device, (la, lo) = resolve(lats, lons)
    if _same_length(la, lo) <= 1:
        return array(xp, 0.0, dt, device)
    return xp.sum(geodesic_leg_lengths_array_api(la, lo, a=a, f=f))


def geodesic_intermediate_array_api(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
    *,
    n_points: int,
    include_start: bool = True,
    include_end: bool = True,
    a: float = WGS84_A,
    f: float = WGS84_F,
) -> tuple[Any, Any]:
    """Points at equal distances on the geodesic between two points."""
    xp, dt, device, points = resolve(lat1, lon1, lat2, lon2)
    ends = bool(include_start), bool(include_end)
    n = check_intermediate(n_points, ends)
    if n == 0:
        return empty(xp, (0,), dt, device), empty(xp, (0,), dt, device)
    la1, lo1, la2, lo2 = points
    azi1, _, s12 = _inverse(la1, lo1, la2, lo2, length=True, azimuths=True, a=a, f=f)
    before, behind = 1 - ends[0], 1 - ends[1]
    parts = n + before + behind - 1
    share = spaced(xp, before / parts, (parts - behind) / parts, n, dt, device)
    lats, lons, _ = geodesic_direct_array_api(la1, lo1, azi1, s12 * share, a=a, f=f)
    m = _numbers(xp, dt, device)
    return with_ends(m, device, (la1, lo1, la2, lo2), ends, (lats, lons))


__all__ = [
    "geodesic_azimuth_array_api",
    "geodesic_cdist_array_api",
    "geodesic_direct_array_api",
    "geodesic_distance_array_api",
    "geodesic_intermediate_array_api",
    "geodesic_inverse_array_api",
    "geodesic_leg_lengths_array_api",
    "geodesic_path_length_array_api",
    "geodesic_pdist_array_api",
]
