"""Degree-exact math utilities, angle wrapping, and broadcasting helpers.

Ported in part from GeographicLib v2.4 `include/GeographicLib/Math.hpp`
(MIT License, Copyright (c) 2008-2024 Charles Karney):
- `sincosd`: quadrant-reduced degree sine/cosine exact at multiples of 90 deg.
- `atan2d`: octant-reduced degree atan2 exact at multiples of 45 deg.
- `two_sum` / `ang_normalize` / `ang_diff`: error-free angle subtraction preserving
  sub-ULP precision across the antimeridian.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from dromic._interop import _from_arrow_1d_float64
from dromic._types import ArrayLike, FloatArray

_DEG2RAD: float = math.pi / 180.0
_RAD2DEG: float = 180.0 / math.pi
_FLOAT64_DTYPE: np.dtype[np.float64] = np.dtype(np.float64)
_NDARRAY = np.ndarray

_sin = math.sin
_cos = math.cos
_atan2 = math.atan2
_copysign = math.copysign
_remainder = math.remainder
_isfinite = math.isfinite


def wrap360_scalar(deg: float) -> float:
    """Wrap scalar azimuth in degrees into [0, 360), preserving NaN.

    Examples
    --------
    >>> from dromic._math import wrap360_scalar
    >>> (wrap360_scalar(-90.0), wrap360_scalar(360.0), wrap360_scalar(-0.0))
    (270.0, 0.0, 0.0)
    """
    d = deg if type(deg) is float else float(deg)
    if not _isfinite(d):
        return math.nan
    out = d % 360.0
    if out >= 360.0 or out == 0.0:
        out = 0.0
    return out


def wrap360(deg: FloatArray) -> FloatArray:
    """Wrap azimuth array in degrees into [0, 360), preserving NaN.

    Guards against IEEE 754 `-1e-17 % 360.0 == 360.0` and canonicalizes
    `-0.0` to `+0.0`.
    """
    with np.errstate(invalid="ignore"):
        out: FloatArray = np.mod(deg, 360.0)
        out = np.where(out >= 360.0, 0.0, out)
        return out + 0.0


def wrap_lon180_scalar(deg: float) -> float:
    """Wrap scalar longitude in degrees into [-180, 180), preserving NaN.

    Examples
    --------
    >>> from dromic._math import wrap_lon180_scalar
    >>> (wrap_lon180_scalar(180.0), wrap_lon180_scalar(270.0), wrap_lon180_scalar(1e308))
    (-180.0, -90.0, -64.0)
    """
    d = deg if type(deg) is float else float(deg)
    if -180.0 <= d < 180.0:
        return 0.0 if d == 0.0 else d
    if not _isfinite(d):
        return math.nan
    r = _remainder(d, 360.0)
    if r >= 180.0:
        return -180.0
    return 0.0 if r == 0.0 else r


def _sincosd_lat_scalar(lat_deg: float) -> tuple[float, float]:
    """Exact `(sin, cos)` for scalar latitude in `[-90, 90]` deg via co-latitude reduction."""
    abs_lat = -lat_deg if lat_deg < 0.0 else lat_deg
    if abs_lat > 45.0:
        ang = (90.0 - abs_lat) * _DEG2RAD
        s_abs = _cos(ang)
        c_val = _sin(ang)
    else:
        ang = abs_lat * _DEG2RAD
        s_abs = _sin(ang)
        c_val = _cos(ang)
    return _copysign(s_abs, lat_deg) + 0.0, c_val + 0.0


def _sincosd_scalar(deg: float) -> tuple[float, float]:
    """Exact quadrant-reduced `(sin(deg), cos(deg))` in degrees for any finite scalar."""
    if -180.0 <= deg <= 180.0:
        r = deg
    elif 180.0 < deg <= 360.0:
        r = deg - 360.0
    elif -360.0 <= deg < -180.0:
        r = deg + 360.0
    else:
        r = _remainder(deg, 360.0)

    if -45.0 <= r <= 45.0:
        rad = r * _DEG2RAD
        return _sin(rad) + 0.0, _cos(rad)
    if 45.0 < r < 135.0:
        rad = (r - 90.0) * _DEG2RAD
        return _cos(rad), -_sin(rad) + 0.0
    if -135.0 < r < -45.0:
        rad = (r + 90.0) * _DEG2RAD
        return -_cos(rad), _sin(rad) + 0.0
    rad = ((r - 180.0) if r > 0.0 else (r + 180.0)) * _DEG2RAD
    return -_sin(rad) + 0.0, -_cos(rad)


def _atan2d_scalar(y: float, x: float) -> float:
    """Octant-reduced scalar `atan2(y, x)` in degrees in `[-180, 180]`."""
    ay = -y if y < 0.0 else y
    ax = -x if x < 0.0 else x
    if ay > ax:
        ang = _atan2(ax, ay) * _RAD2DEG
        pos = (90.0 + ang) if x < 0.0 else (90.0 - ang)
    else:
        ang = _atan2(ay, ax) * _RAD2DEG
        pos = (180.0 - ang) if x < 0.0 else ang
    return -pos if y < 0.0 else pos


def _wrap_lon180_noerr(deg: FloatArray) -> FloatArray:
    if deg.size == 0:
        return deg.copy()
    in_range = (deg >= -180.0) & (deg < 180.0)
    if bool(in_range.all()):
        out_fast = np.empty_like(deg, dtype=np.float64)
        np.add(deg, 0.0, out=out_fast)
        return out_fast
    finite = np.isfinite(deg)
    safe = np.where(finite, deg, 0.0)
    rem = _rem360_ieee_noerr(safe)
    rem = np.where(rem >= 180.0, -180.0, rem)
    out = np.where(in_range, deg, rem)
    res: FloatArray = np.where(finite, out + 0.0, np.nan)
    return res


def wrap_lon180(deg: FloatArray) -> FloatArray:
    """Wrap longitude array in degrees into [-180, 180), preserving NaN."""
    with np.errstate(invalid="ignore", over="ignore"):
        return _wrap_lon180_noerr(deg)


def _as_float64_masked_safe(x: Any) -> FloatArray:
    """Promote `x` to float64 ndarray, filling `np.ma.MaskedArray` and Arrow nulls with `NaN`."""
    if type(x) is _NDARRAY and x.dtype == _FLOAT64_DTYPE:
        res: FloatArray = x
        return res
    if isinstance(x, np.ma.MaskedArray):
        return np.asarray(np.ma.filled(x.astype(np.float64), np.nan), dtype=np.float64)
    if not isinstance(x, (_NDARRAY, list, tuple)):
        arrow_arr = _from_arrow_1d_float64(x)
        if arrow_arr is not None:
            return arrow_arr
    return np.asarray(x, dtype=np.float64)


def broadcast_float64(
    a: ArrayLike, b: ArrayLike, c: ArrayLike, d: ArrayLike
) -> tuple[bool, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Promote four inputs to float64 and broadcast like NumPy ufuncs."""
    if (
        type(a) is _NDARRAY
        and type(b) is _NDARRAY
        and type(c) is _NDARRAY
        and type(d) is _NDARRAY
        and a.dtype == _FLOAT64_DTYPE
        and b.dtype == _FLOAT64_DTYPE
        and c.dtype == _FLOAT64_DTYPE
        and d.dtype == _FLOAT64_DTYPE
    ):
        sa = a.shape
        if sa == b.shape == c.shape == d.shape:
            return not sa, a, b, c, d
        ba, bb, bc, bd = np.broadcast_arrays(a, b, c, d)
        return False, ba, bb, bc, bd

    a_arr = _as_float64_masked_safe(a)
    b_arr = _as_float64_masked_safe(b)
    c_arr = _as_float64_masked_safe(c)
    d_arr = _as_float64_masked_safe(d)
    sa = a_arr.shape
    if sa == b_arr.shape == c_arr.shape == d_arr.shape:
        return not sa, a_arr, b_arr, c_arr, d_arr
    ba, bb, bc, bd = np.broadcast_arrays(a_arr, b_arr, c_arr, d_arr)
    return False, ba, bb, bc, bd


def _sincosd_lat_noerr(lat_deg: FloatArray) -> tuple[FloatArray, FloatArray]:
    abs_lat = np.abs(lat_deg)
    high = abs_lat > 45.0
    ang = np.where(high, 90.0 - abs_lat, abs_lat) * _DEG2RAD
    s0 = np.sin(ang)
    c0 = np.cos(ang)
    sin_val: FloatArray = np.copysign(np.where(high, c0, s0), lat_deg) + 0.0
    cos_val: FloatArray = np.where(high, s0, c0) + 0.0
    return sin_val, cos_val


def sincosd_lat(lat_deg: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Fast exact (sin, cos) for latitudes in [-90, 90] deg via co-latitude reduction.

    Guarantees `cos(±90) == 0.0` and preserves full 53-bit precision of `90 - |lat|`
    without 4-quadrant fmod/int64 overhead.
    """
    with np.errstate(invalid="ignore"):
        return _sincosd_lat_noerr(lat_deg)


def sincosd(deg: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Compute (sin(deg), cos(deg)) in degrees with exact quadrant reduction.

    Ported from GeographicLib `Math::sincosd`. Guarantees `cosd(±90) == 0.0`,
    `sind(180) == 0.0`, and preserves full 53-bit precision of `90 - |lat|`
    near the poles.
    """
    with np.errstate(invalid="ignore"):
        r = np.fmod(deg, 360.0)
        q = np.rint(r / 90.0)
        d = r - 90.0 * q
        rad = d * _DEG2RAD
        s0 = np.sin(rad)
        c0 = np.cos(rad)

        finite = np.isfinite(q)
        qi = np.where(finite, q, 0.0).astype(np.int8) & 3
        odd = (qi & 1) != 0
        sin_val = np.where(odd, c0, s0)
        cos_val = np.where(odd, -s0, c0)

        neg_q = (qi & 2) != 0
        sin_val = np.where(neg_q, -sin_val, sin_val)
        cos_val = np.where(neg_q, -cos_val, cos_val)

        # Canonicalize -0.0 -> +0.0 and propagate NaN for non-finite inputs
        sin_out: FloatArray = np.where(finite, sin_val + 0.0, np.nan)
        cos_out: FloatArray = np.where(finite, cos_val + 0.0, np.nan)
        return sin_out, cos_out


def _atan2d_noerr(y: FloatArray, x: FloatArray) -> FloatArray:
    ay = np.abs(y)
    ax = np.abs(x)
    swap = ay > ax
    num = np.where(swap, ax, ay)
    den = np.where(swap, ay, ax)
    ang = np.arctan2(num, den) * _RAD2DEG

    x_neg = x < 0.0
    y_neg = y < 0.0
    pos_y_ang = np.where(
        swap,
        np.where(x_neg, 90.0 + ang, 90.0 - ang),
        np.where(x_neg, 180.0 - ang, ang),
    )
    out = np.where(y_neg, -pos_y_ang, pos_y_ang)
    res: FloatArray = np.where(np.isnan(y) | np.isnan(x), np.nan, out)
    return res


def atan2d(y: FloatArray, x: FloatArray) -> FloatArray:
    """Compute atan2(y, x) in degrees in [-180, 180] with exact octant reduction.

    Ported from GeographicLib `Math::atan2d`. Exact at multiples of 45 deg
    and avoids precision loss near ±90 deg.
    """
    with np.errstate(invalid="ignore"):
        return _atan2d_noerr(y, x)


def two_sum(a: FloatArray, b: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Knuth error-free transformation: returns (s, err) such that a + b == s + err."""
    with np.errstate(invalid="ignore", over="ignore"):
        s: FloatArray = a + b
        v = s - a
        err: FloatArray = (a - (s - v)) + (b - v)
        return s, err


def _rem360_ieee_noerr(deg: FloatArray) -> FloatArray:
    """IEEE round-half-to-even remainder of deg mod 360 in [-180, 180] (exact up to ±DBL_MAX)."""
    if deg.size == 0:
        return deg.copy()
    lo = float(np.min(deg))
    hi = float(np.max(deg))
    if lo >= -1e12 and hi <= 1e12:
        q = np.rint(deg / 360.0)
        res: FloatArray = deg - 360.0 * q
        return res
    r = np.fmod(deg, 360.0)
    r = np.where(r > 180.0, r - 360.0, r)
    r = np.where(r < -180.0, r + 360.0, r)
    tie = np.abs(r) == 180.0
    if bool(np.any(tie)):
        r720 = np.fmod(deg, 720.0)
        r = np.where((r == 180.0) & (r720 > 360.0), -180.0, r)
        r = np.where((r == -180.0) & (r720 < -360.0), 180.0, r)
    return np.asarray(r, dtype=np.float64)


def rem360_ieee(deg: FloatArray) -> FloatArray:
    """IEEE round-half-to-even remainder of deg mod 360 in [-180, 180]."""
    with np.errstate(invalid="ignore", over="ignore"):
        return _rem360_ieee_noerr(deg)


def ang_normalize(deg: FloatArray) -> FloatArray:
    """Normalize angle in degrees into (-180, 180] (GeographicLib `Math::AngNormalize`)."""
    with np.errstate(invalid="ignore"):
        r = _rem360_ieee_noerr(deg)
        r = np.where(r == -180.0, 180.0, r)
        res: FloatArray = r + 0.0
    return res


def ang_diff(lon1: FloatArray, lon2: FloatArray) -> FloatArray:
    """Compute shortest signed angle (lon2 - lon1) in [-180, 180] with TwoSum precision.

    Ported from GeographicLib 2.0+ `Math::AngDiff`. Preserves sub-ULP accuracy
    across the antimeridian and preserves sign at ±180 deg (e.g. `0 -> +180` is
    `+180`, `0 -> -180` is `-180`).
    """
    with np.errstate(invalid="ignore", over="ignore"):
        a = _rem360_ieee_noerr(-lon1)
        b = _rem360_ieee_noerr(lon2)
        s1 = a + b
        v1 = s1 - a
        t1 = (a - (s1 - v1)) + (b - v1)

        dr = _rem360_ieee_noerr(s1)
        d = dr + t1
        v2 = d - dr
        t = (dr - (d - v2)) + (t1 - v2)

        boundary = (d == 0.0) | (np.abs(d) == 180.0)
        if bool(np.any(boundary)):
            sign_src = np.where(t != 0.0, -t, lon2 - lon1)
            d = np.where(boundary, np.copysign(d, sign_src), d)
        res: FloatArray = d + t
        return res
