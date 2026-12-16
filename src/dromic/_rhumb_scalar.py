"""Pure-Python stdlib `math` scalar and tiny-1D WGS84 rhumb line kernels.

Ported from GeographicLib v2.4 (MIT License, Copyright (c) 2008-2024 Charles Karney):
- `src/Rhumb.cpp`: `Rhumb::GenInverse` and `RhumbLine::GenPosition`.
- `src/AuxLatitude.cpp`, `src/DAuxLatitude.cpp`: 6th-order auxiliary latitude series
  and divided-difference Clenshaw summation.
- `include/GeographicLib/Math.hpp`: `sincosd`, `atan2d`, TwoSum `AngDiff`.

Designed for minimal N=1 and tiny-1D (`N <= 64`) latency with zero NumPy dispatch or
`np.errstate` overhead inside scalar kernels, while maintaining 0-ULP parity with
`dromic._rhumb_numpy` and full IEEE 754 `math.remainder` precision up to `+-DBL_MAX`.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from typing import Any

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
from dromic._math import _sincosd_scalar
from dromic._types import FloatArray

# Unpacked module-level scalar constants (avoid per-call tuple/attribute overhead)
_PI: float = math.pi
_DEG2RAD: float = math.pi / 180.0
_RAD2DEG: float = 180.0 / math.pi
_NAN: float = math.nan
_INF: float = math.inf
# ~8.88e-16 rad (~5.65 nanometers on Earth): distinguishes exact pole landing from overshoot
_POLE_EPS: float = 4.0 * sys.float_info.epsilon

_WGS84_A: float = float(WGS84_A)
_WGS84_E2: float = float(WGS84_E2)
_WGS84_RQ: float = float(WGS84_RQ)

_INV6: float = 1.0 / 6.0
_INV20: float = 1.0 / 20.0
_INV24: float = 1.0 / 24.0
_INV42: float = 1.0 / 42.0
_INV120: float = 1.0 / 120.0

_CP1, _CP2, _CP3, _CP4, _CP5, _CP6 = (float(c) for c in C_CHI_PHI)
_CP4_M_6: float = _CP4 - _CP6

_MP1, _MP2, _MP3, _MP4, _MP5, _MP6 = (float(c) for c in C_MU_PHI)
_MP4_M_6: float = _MP4 - _MP6

_PM1, _PM2, _PM3, _PM4, _PM5, _PM6 = (float(c) for c in C_PHI_MU)
_PM4_M_6: float = _PM4 - _PM6

_CM1, _CM2, _CM3, _CM4, _CM5, _CM6 = (float(c) for c in C_CHI_MU)
_CM4_M_6: float = _CM4 - _CM6

# Local bindings to C-implemented stdlib math functions
_sin = math.sin
_cos = math.cos
_tan = math.tan
_asinh = math.asinh
_atan2 = math.atan2
_sqrt = math.sqrt
_copysign = math.copysign
_remainder = math.remainder


def _ang_diff_slow(lon1: float, lon2: float) -> float:
    """Exact Dekker TwoSum `AngDiff` for antimeridian / `|lon| > 180` / `|dlon| >= 180`."""
    if -180.0 <= lon1 <= 180.0 and -180.0 <= lon2 <= 180.0:
        d = lon2 - lon1
        a = -lon1
        v = d - a
        t = (a - (d - v)) + (lon2 - v)
        if d > 180.0:
            dr = d - 360.0
        elif d < -180.0:
            dr = d + 360.0
        else:
            dr = d
        s2 = dr + t
        v2 = s2 - dr
        t2 = (dr - (s2 - v2)) + (t - v2)
        if s2 == 0.0 or s2 == 180.0 or s2 == -180.0:
            s2 = _copysign(s2, -t2 if t2 != 0.0 else (lon2 - lon1))
        return s2 + t2
    a = _remainder(-lon1, 360.0)
    b = _remainder(lon2, 360.0)
    s1 = a + b
    v1 = s1 - a
    t1 = (a - (s1 - v1)) + (b - v1)
    dr = _remainder(s1, 360.0)
    s2 = dr + t1
    v2 = s2 - dr
    t2 = (dr - (s2 - v2)) + (t1 - v2)
    if s2 == 0.0 or s2 == 180.0 or s2 == -180.0:
        s2 = _copysign(s2, -t2 if t2 != 0.0 else (lon2 - lon1))
    return s2 + t2


def rhumb_inverse_scalar_math(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    _sin: Callable[[float], float] = math.sin,
    _cos: Callable[[float], float] = math.cos,
    _tan: Callable[[float], float] = math.tan,
    _asinh: Callable[[float], float] = math.asinh,
    _atan2: Callable[[float, float], float] = math.atan2,
    _sqrt: Callable[[float], float] = math.sqrt,
    _d2r: float = _DEG2RAD,
    _r2d: float = _RAD2DEG,
    _rq: float = _WGS84_RQ,
    _mp1: float = _MP1,
    _mp2: float = _MP2,
    _mp3: float = _MP3,
    _mp4m6: float = _MP4_M_6,
    _mp5: float = _MP5,
    _mp6: float = _MP6,
    _cp1: float = _CP1,
    _cp2: float = _CP2,
    _cp3: float = _CP3,
    _cp4m6: float = _CP4_M_6,
    _cp5: float = _CP5,
    _cp6: float = _CP6,
) -> tuple[float, float]:
    """Solve scalar WGS84 inverse rhumb problem in pure Python `math` (zero NumPy).

    Parameters
    ----------
    lat1, lon1 : float
        Start point latitude and longitude in degrees.
    lat2, lon2 : float
        End point latitude and longitude in degrees.

    Returns
    -------
    azi, s12 : tuple[float, float]
        Constant rhumb azimuth in degrees clockwise from true North in `[0, 360)`
        and rhumb distance `s12` in meters, or `(nan, nan)` on invalid domain.
    """
    # Fast common oblique in-range path (eliminates _copysign, +0.0, and slow checks)
    if (
        -90.0 < lat1 < 90.0
        and -90.0 < lat2 < 90.0
        and lat1 != lat2
        and -180.0 <= lon1 <= 180.0
        and -180.0 <= lon2 <= 180.0
        and lon1 != lon2
    ):
        d = lon2 - lon1
        if -180.0 < d < 180.0:
            lam12 = d * _d2r
            phi12 = (lat2 - lat1) * _d2r
            if lat1 > 0.0:
                if lat1 > 45.0:
                    ang1 = (90.0 - lat1) * _d2r
                    y1 = _cos(ang1)
                    x1 = _sin(ang1)
                else:
                    ang1 = lat1 * _d2r
                    y1 = _sin(ang1)
                    x1 = _cos(ang1)
            elif lat1 < 0.0:
                abs1 = -lat1
                if abs1 > 45.0:
                    ang1 = (90.0 - abs1) * _d2r
                    y1 = -_cos(ang1)
                    x1 = _sin(ang1)
                else:
                    ang1 = abs1 * _d2r
                    y1 = -_sin(ang1)
                    x1 = _cos(ang1)
            else:
                y1 = 0.0
                x1 = 1.0

            if lat2 > 0.0:
                if lat2 > 45.0:
                    ang2 = (90.0 - lat2) * _d2r
                    y2 = _cos(ang2)
                    x2 = _sin(ang2)
                else:
                    ang2 = lat2 * _d2r
                    y2 = _sin(ang2)
                    x2 = _cos(ang2)
            elif lat2 < 0.0:
                abs2 = -lat2
                if abs2 > 45.0:
                    ang2 = (90.0 - abs2) * _d2r
                    y2 = -_cos(ang2)
                    x2 = _sin(ang2)
                else:
                    ang2 = abs2 * _d2r
                    y2 = -_sin(ang2)
                    x2 = _cos(ang2)
            else:
                y2 = 0.0
                x2 = 1.0

            cos2_1 = (x1 - y1) * (x1 + y1)
            cos2_2 = (x2 - y2) * (x2 + y2)
            xy1 = x1 * y1
            xy2 = x2 * y2
            d2 = phi12 * phi12
            if -0.05 < phi12 < 0.05:
                dsinc = 1.0 - (d2 * 0.16666666666666666) * (
                    1.0 - (d2 * 0.05) * (1.0 - d2 * 0.023809523809523808)
                )
            else:
                dsinc = (y2 * x1 - y1 * x2) / phi12
            x_bar = cos2_1 + cos2_2
            dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc
            d2q_dx = (0.25 * d2) * dx
            z_bar = xy1 + xy2
            dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc

            b5_bar = _mp5 + x_bar * _mp6
            db5 = dx * _mp6
            b4_bar = _mp4m6 + x_bar * b5_bar + d2q_dx * db5
            db4 = x_bar * db5 + dx * b5_bar
            b3_bar = _mp3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
            db3 = x_bar * db4 + dx * b4_bar - db5
            b2_bar = _mp2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
            db2 = x_bar * db3 + dx * b3_bar - db4
            b1_bar = _mp1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
            db1 = x_bar * db2 + dx * b2_bar - db3
            mu12 = phi12 * (1.0 + (z_bar * db1 + dz * b1_bar))

            u1 = 2.0 * cos2_1
            b5 = u1 * _cp6 + _cp5
            b4 = u1 * b5 + _cp4m6
            b3 = u1 * b4 - b5 + _cp3
            b2 = u1 * b3 - b4 + _cp2
            b1 = u1 * b2 - b3 + _cp1
            d_eta1 = (2.0 * xy1) * b1
            d2_1 = d_eta1 * d_eta1
            xc1 = x1 * (1.0 - d2_1 * (0.5 - d2_1 * 0.041666666666666664)) - y1 * (
                d_eta1 * (1.0 - d2_1 * (0.16666666666666666 - d2_1 * 0.008333333333333333))
            )

            u2 = 2.0 * cos2_2
            b5 = u2 * _cp6 + _cp5
            b4 = u2 * b5 + _cp4m6
            b3 = u2 * b4 - b5 + _cp3
            b2 = u2 * b3 - b4 + _cp2
            b1 = u2 * b2 - b3 + _cp1
            d_eta2 = (2.0 * xy2) * b1
            d2_2 = d_eta2 * d_eta2
            xc2 = x2 * (1.0 - d2_2 * (0.5 - d2_2 * 0.041666666666666664)) - y2 * (
                d_eta2 * (1.0 - d2_2 * (0.16666666666666666 - d2_2 * 0.008333333333333333))
            )

            b5_bar = _cp5 + x_bar * _cp6
            db5 = dx * _cp6
            b4_bar = _cp4m6 + x_bar * b5_bar + d2q_dx * db5
            db4 = x_bar * db5 + dx * b5_bar
            b3_bar = _cp3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
            db3 = x_bar * db4 + dx * b4_bar - db5
            b2_bar = _cp2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
            db2 = x_bar * db3 + dx * b3_bar - db4
            b1_bar = _cp1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
            db1 = x_bar * db2 + dx * b2_bar - db3
            chi12 = phi12 * (1.0 + (z_bar * db1 + dz * b1_bar))

            psi12 = _asinh((1.0 / xc1 + 1.0 / xc2) * _tan(0.5 * chi12))
            if not (-1e-100 < phi12 < 1e-100 or psi12 == 0.0):
                ay = -lam12 if lam12 < 0.0 else lam12
                ax = -psi12 if psi12 < 0.0 else psi12
                if ay > ax:
                    ang = _atan2(ax, ay) * _r2d
                    pos = (90.0 + ang) if psi12 < 0.0 else (90.0 - ang)
                else:
                    ang = _atan2(ay, ax) * _r2d
                    pos = (180.0 - ang) if psi12 < 0.0 else ang
                azi = (360.0 - pos) if lam12 < 0.0 else pos
                if azi >= 360.0 or azi == 0.0:
                    azi = 0.0
                q = mu12 / psi12
                return (
                    azi,
                    _rq * _sqrt(lam12 * lam12 + psi12 * psi12) * (-q if q < 0.0 else q) + 0.0,
                )

    if not (
        -90.0 <= lat1 <= 90.0 and -90.0 <= lat2 <= 90.0 and ((lon1 - lon1) + (lon2 - lon2)) == 0.0
    ):
        return _NAN, _NAN

    # Exact GeographicLib AngDiff with meridional (lon1 == lon2) & in-range fast paths
    if lon1 == lon2:
        lam12 = 0.0
    elif -180.0 <= lon1 <= 180.0 and -180.0 <= lon2 <= 180.0:
        d = lon2 - lon1
        lam12 = d * _d2r if -180.0 < d < 180.0 else _ang_diff_slow(lon1, lon2) * _d2r
    else:
        lam12 = _ang_diff_slow(lon1, lon2) * _d2r

    # Exact zonal / coincident / same-pole short-circuit before trig
    if lat1 == lat2:
        if lam12 == 0.0:
            return 0.0, 0.0
        abs1 = -lat1 if lat1 < 0.0 else lat1
        if abs1 == 90.0:
            return (90.0 if lam12 > 0.0 else 270.0), 0.0
        if abs1 > 45.0:
            ang1 = (90.0 - abs1) * _d2r
            s1_abs = _cos(ang1)
            x1 = _sin(ang1)
        else:
            ang1 = abs1 * _d2r
            s1_abs = _sin(ang1)
            x1 = _cos(ang1)
        r_par = _WGS84_A * x1 / _sqrt(1.0 - _WGS84_E2 * s1_abs * s1_abs)
        if lam12 > 0.0:
            return 90.0, r_par * lam12 + 0.0
        return 270.0, r_par * (-lam12) + 0.0

    phi12 = (lat2 - lat1) * _d2r

    # sincosd_lat(lat1)
    abs1 = -lat1 if lat1 < 0.0 else lat1
    if abs1 > 45.0:
        ang1 = (90.0 - abs1) * _d2r
        s1_abs = _cos(ang1)
        x1 = _sin(ang1)
    else:
        ang1 = abs1 * _d2r
        s1_abs = _sin(ang1)
        x1 = _cos(ang1)
    y1 = _copysign(s1_abs, lat1) + 0.0

    # sincosd_lat(lat2)
    abs2 = -lat2 if lat2 < 0.0 else lat2
    if abs2 > 45.0:
        ang2 = (90.0 - abs2) * _d2r
        s2_abs = _cos(ang2)
        x2 = _sin(ang2)
    else:
        ang2 = abs2 * _d2r
        s2_abs = _sin(ang2)
        x2 = _cos(ang2)
    y2 = _copysign(s2_abs, lat2) + 0.0

    # Shared setup for divided-difference Clenshaw pair (C_MU_PHI first for meridional/polar)
    cos2_1 = (x1 - y1) * (x1 + y1)
    cos2_2 = (x2 - y2) * (x2 + y2)
    xy1 = x1 * y1
    xy2 = x2 * y2

    d2 = phi12 * phi12
    if -0.05 < phi12 < 0.05:
        dsinc = 1.0 - (d2 * _INV6) * (1.0 - (d2 * _INV20) * (1.0 - d2 * _INV42))
    else:
        dsinc = (y2 * x1 - y1 * x2) / phi12
    x_bar = cos2_1 + cos2_2
    dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc
    d2q_dx = (0.25 * d2) * dx
    z_bar = xy1 + xy2
    dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc

    # dclenshaw_eval6(C_MU_PHI)
    b5_bar = _mp5 + x_bar * _mp6
    db5 = dx * _mp6
    b4_bar = _mp4m6 + x_bar * b5_bar + d2q_dx * db5
    db4 = x_bar * db5 + dx * b5_bar
    b3_bar = _mp3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
    db3 = x_bar * db4 + dx * b4_bar - db5
    b2_bar = _mp2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
    db2 = x_bar * db3 + dx * b3_bar - db4
    b1_bar = _mp1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
    db1 = x_bar * db2 + dx * b2_bar - db3
    mu12 = phi12 * (1.0 + (z_bar * db1 + dz * b1_bar))

    # Meridional (lam12 == 0.0) or polar endpoint short-circuit: skip C_CHI_PHI/tan/asinh/atan2d
    if lam12 == 0.0 or x1 == 0.0 or x2 == 0.0:
        return (0.0 if phi12 > 0.0 else 180.0), (_rq * (-mu12 if mu12 < 0.0 else mu12)) + 0.0

    # convert_aux_cos(C_CHI_PHI, y1, x1) & (y2, x2)
    u1 = 2.0 * cos2_1
    b5 = u1 * _cp6 + _cp5
    b4 = u1 * b5 + _cp4m6
    b3 = u1 * b4 - b5 + _cp3
    b2 = u1 * b3 - b4 + _cp2
    b1 = u1 * b2 - b3 + _cp1
    d_eta1 = (2.0 * xy1) * b1
    d2_1 = d_eta1 * d_eta1
    xc1 = x1 * (1.0 - d2_1 * (0.5 - d2_1 * _INV24)) - y1 * (
        d_eta1 * (1.0 - d2_1 * (_INV6 - d2_1 * _INV120))
    )

    u2 = 2.0 * cos2_2
    b5 = u2 * _cp6 + _cp5
    b4 = u2 * b5 + _cp4m6
    b3 = u2 * b4 - b5 + _cp3
    b2 = u2 * b3 - b4 + _cp2
    b1 = u2 * b2 - b3 + _cp1
    d_eta2 = (2.0 * xy2) * b1
    d2_2 = d_eta2 * d_eta2
    xc2 = x2 * (1.0 - d2_2 * (0.5 - d2_2 * _INV24)) - y2 * (
        d_eta2 * (1.0 - d2_2 * (_INV6 - d2_2 * _INV120))
    )

    # dclenshaw_eval6(C_CHI_PHI)
    b5_bar = _cp5 + x_bar * _cp6
    db5 = dx * _cp6
    b4_bar = _cp4m6 + x_bar * b5_bar + d2q_dx * db5
    db4 = x_bar * db5 + dx * b5_bar
    b3_bar = _cp3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
    db3 = x_bar * db4 + dx * b4_bar - db5
    b2_bar = _cp2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
    db2 = x_bar * db3 + dx * b3_bar - db4
    b1_bar = _cp1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
    db1 = x_bar * db2 + dx * b2_bar - db3
    chi12 = phi12 * (1.0 + (z_bar * db1 + dz * b1_bar))

    psi12 = _asinh((1.0 / xc1 + 1.0 / xc2) * _tan(0.5 * chi12))

    # Azimuth via octant-reduced atan2d + wrap360 (canonicalizing -0.0 -> +0.0)
    ay_in = lam12 + 0.0
    ax_in = psi12 + 0.0
    ay = -ay_in if ay_in < 0.0 else ay_in
    ax = -ax_in if ax_in < 0.0 else ax_in
    if ay > ax:
        ang = _atan2(ax, ay) * _r2d
        pos = (90.0 + ang) if ax_in < 0.0 else (90.0 - ang)
    else:
        ang = _atan2(ay, ax) * _r2d
        pos = (180.0 - ang) if ax_in < 0.0 else ang
    azi = -pos if ay_in < 0.0 else pos
    if azi < 0.0:
        azi += 360.0
        if azi >= 360.0:
            azi = 0.0
    elif azi == 0.0:
        azi = 0.0

    # Distance s12 (else branch has |lam12| <= pi, 1e-100 <= |psi12| < 40: no over/underflow)
    if -1e-100 < phi12 < 1e-100 or psi12 == 0.0:
        r_par = _WGS84_A * x1 / _sqrt(1.0 - _WGS84_E2 * y1 * y1)
        s12 = r_par * (-lam12 if lam12 < 0.0 else lam12)
    else:
        q = mu12 / psi12
        s12 = _rq * _sqrt(lam12 * lam12 + psi12 * psi12) * (-q if q < 0.0 else q)

    return azi, s12 + 0.0


def rhumb_direct_scalar_math(
    lat1: float,
    lon1: float,
    azi: float,
    s12: float,
    _sin: Callable[[float], float] = math.sin,
    _cos: Callable[[float], float] = math.cos,
    _tan: Callable[[float], float] = math.tan,
    _asinh: Callable[[float], float] = math.asinh,
    _atan2: Callable[[float, float], float] = math.atan2,
    _sqrt: Callable[[float], float] = math.sqrt,
    _rem: Callable[[float, float], float] = math.remainder,
    _d2r: float = _DEG2RAD,
    _r2d: float = _RAD2DEG,
    _rq: float = _WGS84_RQ,
    _mp1: float = _MP1,
    _mp2: float = _MP2,
    _mp3: float = _MP3,
    _mp4m6: float = _MP4_M_6,
    _mp5: float = _MP5,
    _mp6: float = _MP6,
    _pm1: float = _PM1,
    _pm2: float = _PM2,
    _pm3: float = _PM3,
    _pm4m6: float = _PM4_M_6,
    _pm5: float = _PM5,
    _pm6: float = _PM6,
    _cm1: float = _CM1,
    _cm2: float = _CM2,
    _cm3: float = _CM3,
    _cm4m6: float = _CM4_M_6,
    _cm5: float = _CM5,
    _cm6: float = _CM6,
) -> tuple[float, float]:
    """Solve scalar WGS84 direct rhumb problem in pure Python `math` (zero NumPy).

    Parameters
    ----------
    lat1, lon1 : float
        Start point latitude and longitude in degrees.
    azi : float
        Constant rhumb azimuth in degrees clockwise from true North.
    s12 : float
        Signed rhumb distance in meters.

    Returns
    -------
    lat2, lon2 : tuple[float, float]
        Destination latitude in `[-90, 90]` and longitude in `[-180, 180)`.
        Paths that pass beyond a pole or have invalid inputs return `(nan, nan)`.
    """
    if not (-90.0 <= lat1 <= 90.0 and ((lon1 - lon1) + (azi - azi) + (s12 - s12)) == 0.0):
        return _NAN, _NAN

    # sincosd(azi): exact quadrant reduction without remainder/fmod for |azi| <= 360
    if -180.0 <= azi <= 180.0:
        r = azi
    elif 180.0 < azi <= 360.0:
        r = azi - 360.0
    elif -360.0 <= azi < -180.0:
        r = azi + 360.0
    else:
        r = _rem(azi, 360.0)

    if -45.0 <= r <= 45.0:
        rad = r * _d2r
        s_azi = _sin(rad) + 0.0
        c_azi = _cos(rad)
    elif 45.0 < r < 135.0:
        rad = (r - 90.0) * _d2r
        s_azi = _cos(rad)
        c_azi = -_sin(rad) + 0.0
    elif -135.0 < r < -45.0:
        rad = (r + 90.0) * _d2r
        s_azi = -_cos(rad)
        c_azi = _sin(rad) + 0.0
    else:
        rad = ((r - 180.0) if r > 0.0 else (r + 180.0)) * _d2r
        s_azi = -_sin(rad) + 0.0
        c_azi = -_cos(rad)

    # sincosd_lat(lat1)
    if lat1 > 0.0:
        if lat1 > 45.0:
            ang1 = (90.0 - lat1) * _d2r
            y_phi1 = _cos(ang1)
            x_phi1 = _sin(ang1)
        else:
            ang1 = lat1 * _d2r
            y_phi1 = _sin(ang1)
            x_phi1 = _cos(ang1)
    elif lat1 < 0.0:
        abs1 = -lat1
        if abs1 > 45.0:
            ang1 = (90.0 - abs1) * _d2r
            y_phi1 = -_cos(ang1)
            x_phi1 = _sin(ang1)
        else:
            ang1 = abs1 * _d2r
            y_phi1 = -_sin(ang1)
            x_phi1 = _cos(ang1)
    else:
        y_phi1 = 0.0
        x_phi1 = 1.0

    # convert_aux(C_MU_PHI, y_phi1, x_phi1) -> (y_mu1, x_mu1)
    u = 2.0 * (x_phi1 - y_phi1) * (x_phi1 + y_phi1)
    b5 = u * _mp6 + _mp5
    b4 = u * b5 + _mp4m6
    b3 = u * b4 - b5 + _mp3
    b2 = u * b3 - b4 + _mp2
    b1 = u * b2 - b3 + _mp1
    d_eta = (2.0 * x_phi1 * y_phi1) * b1
    d2 = d_eta * d_eta
    s_d = d_eta * (1.0 - d2 * (0.16666666666666666 - d2 * 0.008333333333333333))
    c_d = 1.0 - d2 * (0.5 - d2 * 0.041666666666666664)
    y_mu1 = y_phi1 * c_d + x_phi1 * s_d
    x_mu1 = x_phi1 * c_d - y_phi1 * s_d

    mu12 = (s12 * c_azi) / _rq
    abs_mu12 = -mu12 if mu12 < 0.0 else mu12

    # Fast chord pole-bound path: arcsin(x_mu1) >= x_mu1 guarantees no pole landing/overshoot
    if abs_mu12 < x_mu1 - 1e-9 and mu12 != 0.0 and s12 != 0.0 and s_azi != 0.0:
        s_m = _sin(mu12)
        c_m = _cos(mu12)
        y_mu2 = y_mu1 * c_m + x_mu1 * s_m
        x_mu2 = x_mu1 * c_m - y_mu1 * s_m
        if x_mu2 < 0.0:
            x_mu2 = 0.0
        inv_r = 1.5 - 0.5 * (x_mu2 * x_mu2 + y_mu2 * y_mu2)
        y_mu2 *= inv_r
        x_mu2 *= inv_r

        cos2_m2 = (x_mu2 - y_mu2) * (x_mu2 + y_mu2)
        xy_m2 = x_mu2 * y_mu2
        u2 = 2.0 * cos2_m2
        b5 = u2 * _pm6 + _pm5
        b4 = u2 * b5 + _pm4m6
        b3 = u2 * b4 - b5 + _pm3
        b2 = u2 * b3 - b4 + _pm2
        b1 = u2 * b2 - b3 + _pm1
        d_eta = (2.0 * xy_m2) * b1
        d2 = d_eta * d_eta
        s_d = d_eta * (1.0 - d2 * (0.16666666666666666 - d2 * 0.008333333333333333))
        c_d = 1.0 - d2 * (0.5 - d2 * 0.041666666666666664)
        y_phi2 = y_mu2 * c_d + x_mu2 * s_d
        x_phi2 = x_mu2 * c_d - y_mu2 * s_d

        ay = -y_phi2 if y_phi2 < 0.0 else y_phi2
        pos = (90.0 - _atan2(x_phi2, ay) * _r2d) if ay > x_phi2 else (_atan2(ay, x_phi2) * _r2d)
        lat2 = (-pos if y_phi2 < 0.0 else pos) + 0.0

        cos2_1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
        xy1 = x_mu1 * y_mu1
        u1 = 2.0 * cos2_1
        b5 = u1 * _cm6 + _cm5
        b4 = u1 * b5 + _cm4m6
        b3 = u1 * b4 - b5 + _cm3
        b2 = u1 * b3 - b4 + _cm2
        b1 = u1 * b2 - b3 + _cm1
        d_eta1 = (2.0 * xy1) * b1
        d2_1 = d_eta1 * d_eta1
        xc1 = x_mu1 * (1.0 - d2_1 * (0.5 - d2_1 * 0.041666666666666664)) - y_mu1 * (
            d_eta1 * (1.0 - d2_1 * (0.16666666666666666 - d2_1 * 0.008333333333333333))
        )

        b5 = u2 * _cm6 + _cm5
        b4 = u2 * b5 + _cm4m6
        b3 = u2 * b4 - b5 + _cm3
        b2 = u2 * b3 - b4 + _cm2
        b1 = u2 * b2 - b3 + _cm1
        d_eta2 = (2.0 * xy_m2) * b1
        d2_2 = d_eta2 * d_eta2
        xc2 = x_mu2 * (1.0 - d2_2 * (0.5 - d2_2 * 0.041666666666666664)) - y_mu2 * (
            d_eta2 * (1.0 - d2_2 * (0.16666666666666666 - d2_2 * 0.008333333333333333))
        )

        d2m = mu12 * mu12
        if abs_mu12 < 0.05:
            dsinc = 1.0 - (d2m * 0.16666666666666666) * (
                1.0 - (d2m * 0.05) * (1.0 - d2m * 0.023809523809523808)
            )
        else:
            dsinc = (y_mu2 * x_mu1 - y_mu1 * x_mu2) / mu12
        x_bar = cos2_1 + cos2_m2
        dx = -4.0 * (y_mu1 * x_mu2 + x_mu1 * y_mu2) * dsinc
        d2q_dx = (0.25 * d2m) * dx
        z_bar = xy1 + xy_m2
        dz = 2.0 * (x_mu1 * x_mu2 - y_mu1 * y_mu2) * dsinc

        b5_bar = _cm5 + x_bar * _cm6
        db5 = dx * _cm6
        b4_bar = _cm4m6 + x_bar * b5_bar + d2q_dx * db5
        db4 = x_bar * db5 + dx * b5_bar
        b3_bar = _cm3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
        db3 = x_bar * db4 + dx * b4_bar - db5
        b2_bar = _cm2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
        db2 = x_bar * db3 + dx * b3_bar - db4
        b1_bar = _cm1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
        db1 = x_bar * db2 + dx * b2_bar - db3
        chi12 = mu12 * (1.0 + (z_bar * db1 + dz * b1_bar))

        psi12 = _asinh((1.0 / xc1 + 1.0 / xc2) * _tan(0.5 * chi12))
        dlon_deg = (psi12 * (s_azi / c_azi)) * _r2d
        if (dlon_deg - dlon_deg) != 0.0:
            return lat2, _NAN
        if -180.0 <= lon1 < 180.0:
            base_lon = lon1
        else:
            base_lon = _rem(lon1, 360.0)
            if base_lon >= 180.0:
                base_lon = -180.0
        if dlon_deg >= 180.0 or dlon_deg <= -180.0:
            dlon_deg = _rem(dlon_deg, 360.0)
        lon_raw = base_lon + dlon_deg
        if lon_raw >= 180.0:
            lon2 = lon_raw - 360.0
        elif lon_raw < -180.0:
            lon2 = lon_raw + 360.0
            if lon2 >= 180.0:
                lon2 = -180.0
        else:
            lon2 = lon_raw
        return lat2, (0.0 if lon2 == 0.0 else lon2)

    # Remaining rectifying arc to North and South poles
    colat_mu = _atan2(x_mu1, -y_mu1 if y_mu1 < 0.0 else y_mu1)
    if y_mu1 >= 0.0:
        dist_n = colat_mu
        dist_s = _PI - colat_mu
    else:
        dist_n = _PI - colat_mu
        dist_s = colat_mu

    if mu12 > dist_n + _POLE_EPS or -mu12 > dist_s + _POLE_EPS:
        return _NAN, _NAN

    at_north = (mu12 >= dist_n - _POLE_EPS) and (mu12 != 0.0 or lat1 == 90.0)
    at_south = (-mu12 >= dist_s - _POLE_EPS) and (mu12 != 0.0 or lat1 == -90.0)
    at_pole_end = at_north or at_south
    at_pole_start = lat1 == 90.0 or lat1 == -90.0

    cos2_m2 = 0.0
    xy_m2 = 0.0
    if at_north:
        y_mu2 = 1.0
        x_mu2 = 0.0
        lat2 = 90.0
    elif at_south:
        y_mu2 = -1.0
        x_mu2 = 0.0
        lat2 = -90.0
    elif mu12 == 0.0:
        y_mu2 = y_mu1
        x_mu2 = x_mu1
        lat2 = lat1 + 0.0
    else:
        s_m = _sin(mu12)
        c_m = _cos(mu12)
        y_mu2 = y_mu1 * c_m + x_mu1 * s_m
        x_mu2 = x_mu1 * c_m - y_mu1 * s_m
        if x_mu2 < 0.0:
            x_mu2 = 0.0
        inv_r = 1.5 - 0.5 * (x_mu2 * x_mu2 + y_mu2 * y_mu2)
        y_mu2 *= inv_r
        x_mu2 *= inv_r

        # convert_aux(C_PHI_MU, y_mu2, x_mu2) -> (y_phi2, x_phi2)
        cos2_m2 = (x_mu2 - y_mu2) * (x_mu2 + y_mu2)
        xy_m2 = x_mu2 * y_mu2
        u = 2.0 * cos2_m2
        b5 = u * _pm6 + _pm5
        b4 = u * b5 + _pm4m6
        b3 = u * b4 - b5 + _pm3
        b2 = u * b3 - b4 + _pm2
        b1 = u * b2 - b3 + _pm1
        d_eta = (2.0 * xy_m2) * b1
        d2 = d_eta * d_eta
        s_d = d_eta * (1.0 - d2 * (_INV6 - d2 * _INV120))
        c_d = 1.0 - d2 * (0.5 - d2 * _INV24)
        y_phi2 = y_mu2 * c_d + x_mu2 * s_d
        x_phi2 = x_mu2 * c_d - y_mu2 * s_d

        # atan2d(y_phi2, x_phi2) + 0.0
        ay = -y_phi2 if y_phi2 < 0.0 else y_phi2
        ax = -x_phi2 if x_phi2 < 0.0 else x_phi2
        if ay > ax:
            ang = _atan2(ax, ay) * _r2d
            pos = (90.0 + ang) if x_phi2 < 0.0 else (90.0 - ang)
        else:
            ang = _atan2(ay, ax) * _r2d
            pos = (180.0 - ang) if x_phi2 < 0.0 else ang
        lat2 = (-pos if y_phi2 < 0.0 else pos) + 0.0

    # Longitude
    if s12 == 0.0 or s_azi == 0.0:
        if -180.0 <= lon1 < 180.0:
            return lat2, (0.0 if lon1 == 0.0 else lon1)
        r_lo = _rem(lon1, 360.0)
        if r_lo >= 180.0:
            return lat2, -180.0
        return lat2, (0.0 if r_lo == 0.0 else r_lo)
    elif at_pole_start or at_pole_end:
        return lat2, _NAN
    elif mu12 == 0.0:
        r_par = _WGS84_A * x_phi1 / _sqrt(1.0 - _WGS84_E2 * y_phi1 * y_phi1)
        dlon_deg = (s12 * s_azi / r_par) * _r2d
    else:
        # convert_aux_cos(C_CHI_MU, y_mu1, x_mu1) & (y_mu2, x_mu2)
        cos2_1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
        xy1 = x_mu1 * y_mu1
        u1 = 2.0 * cos2_1
        b5 = u1 * _cm6 + _cm5
        b4 = u1 * b5 + _cm4m6
        b3 = u1 * b4 - b5 + _cm3
        b2 = u1 * b3 - b4 + _cm2
        b1 = u1 * b2 - b3 + _cm1
        d_eta1 = (2.0 * xy1) * b1
        d2_1 = d_eta1 * d_eta1
        xc1 = x_mu1 * (1.0 - d2_1 * (0.5 - d2_1 * _INV24)) - y_mu1 * (
            d_eta1 * (1.0 - d2_1 * (_INV6 - d2_1 * _INV120))
        )

        # Reuse cos2_m2, xy_m2 already computed during C_PHI_MU conversion
        u2 = 2.0 * cos2_m2
        b5 = u2 * _cm6 + _cm5
        b4 = u2 * b5 + _cm4m6
        b3 = u2 * b4 - b5 + _cm3
        b2 = u2 * b3 - b4 + _cm2
        b1 = u2 * b2 - b3 + _cm1
        d_eta2 = (2.0 * xy_m2) * b1
        d2_2 = d_eta2 * d_eta2
        xc2 = x_mu2 * (1.0 - d2_2 * (0.5 - d2_2 * _INV24)) - y_mu2 * (
            d_eta2 * (1.0 - d2_2 * (_INV6 - d2_2 * _INV120))
        )

        # dclenshaw(C_CHI_MU, y_mu1, x_mu1, y_mu2, x_mu2, mu12)
        d2m = mu12 * mu12
        if -0.05 < mu12 < 0.05:
            dsinc = 1.0 - (d2m * _INV6) * (1.0 - (d2m * _INV20) * (1.0 - d2m * _INV42))
        else:
            dsinc = (y_mu2 * x_mu1 - y_mu1 * x_mu2) / mu12
        x_bar = cos2_1 + cos2_m2
        dx = -4.0 * (y_mu1 * x_mu2 + x_mu1 * y_mu2) * dsinc
        d2q_dx = (0.25 * d2m) * dx
        z_bar = xy1 + xy_m2
        dz = 2.0 * (x_mu1 * x_mu2 - y_mu1 * y_mu2) * dsinc

        b5_bar = _cm5 + x_bar * _cm6
        db5 = dx * _cm6
        b4_bar = _cm4m6 + x_bar * b5_bar + d2q_dx * db5
        db4 = x_bar * db5 + dx * b5_bar
        b3_bar = _cm3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
        db3 = x_bar * db4 + dx * b4_bar - db5
        b2_bar = _cm2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
        db2 = x_bar * db3 + dx * b3_bar - db4
        b1_bar = _cm1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
        db1 = x_bar * db2 + dx * b2_bar - db3
        chi12 = mu12 * (1.0 + (z_bar * db1 + dz * b1_bar))

        psi12 = _asinh((1.0 / xc1 + 1.0 / xc2) * _tan(0.5 * chi12))
        dlon_deg = (psi12 * (s_azi / c_azi)) * _r2d

    # Pre-wrap lon1 and reduce |dlon_deg| >= 180 before adding to preserve all 53 bits
    # near Greenwich and prevent absorption / 180-deg errors up to +-DBL_MAX.
    if (dlon_deg - dlon_deg) != 0.0:
        return lat2, _NAN
    if -180.0 <= lon1 < 180.0:
        base_lon = lon1
    else:
        base_lon = _rem(lon1, 360.0)
        if base_lon >= 180.0:
            base_lon = -180.0
    if dlon_deg >= 180.0 or dlon_deg <= -180.0:
        dlon_deg = _rem(dlon_deg, 360.0)
    lon_raw = base_lon + dlon_deg
    if lon_raw >= 180.0:
        lon2 = lon_raw - 360.0
    elif lon_raw < -180.0:
        lon2 = lon_raw + 360.0
        if lon2 >= 180.0:
            lon2 = -180.0
    else:
        lon2 = lon_raw
    return lat2, (0.0 if lon2 == 0.0 else lon2)


def rhumb_inverse_tiny_1d(
    lat1: NDArray[Any], lon1: NDArray[Any], lat2: NDArray[Any], lon2: NDArray[Any]
) -> tuple[FloatArray, FloatArray]:
    """Solve tiny 1-D (`N <= 64`) WGS84 inverse rhumb batches via pure-Python `math` loop.

    Expects four matching-length 1-D float64/float32 arrays (contiguous, strided, or
    0-strided broadcast views). Always returns `float64` `ndarray`s.
    """
    n = lat1.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if n == 1:
        az, s = rhumb_inverse_scalar_math(
            float(lat1[0]), float(lon1[0]), float(lat2[0]), float(lon2[0])
        )
        out_azi = np.empty(1, dtype=np.float64)
        out_s12 = np.empty(1, dtype=np.float64)
        out_azi[0] = az
        out_s12[0] = s
        return out_azi, out_s12

    inv_fn = rhumb_inverse_scalar_math
    if (
        lat1.flags.c_contiguous
        and lon1.flags.c_contiguous
        and lat2.flags.c_contiguous
        and lon2.flags.c_contiguous
        and lat1.flags.aligned
        and lon1.flags.aligned
        and lat2.flags.aligned
        and lon2.flags.aligned
        and lat1.dtype.isnative
        and lon1.dtype.isnative
        and lat2.dtype.isnative
        and lon2.dtype.isnative
    ):
        out_azi = np.empty(n, dtype=np.float64)
        out_s12 = np.empty(n, dtype=np.float64)
        b_la1: Any = lat1
        b_lo1: Any = lon1
        b_la2: Any = lat2
        b_lo2: Any = lon2
        b_az: Any = out_azi
        b_s: Any = out_s12
        mv_la1: Any = memoryview(b_la1)
        mv_lo1: Any = memoryview(b_lo1)
        mv_la2: Any = memoryview(b_la2)
        mv_lo2: Any = memoryview(b_lo2)
        mv_az: Any = memoryview(b_az)
        mv_s: Any = memoryview(b_s)
        sin = _sin
        cos = _cos
        tan = _tan
        asinh = _asinh
        atan2 = _atan2
        sqrt = _sqrt
        d2r = _DEG2RAD
        r2d = _RAD2DEG
        rq = _WGS84_RQ
        mp1, mp2, mp3, mp4m6, mp5, mp6 = _MP1, _MP2, _MP3, _MP4_M_6, _MP5, _MP6
        cp1, cp2, cp3, cp4m6, cp5, cp6 = _CP1, _CP2, _CP3, _CP4_M_6, _CP5, _CP6
        for i in range(n):
            la1: float = mv_la1[i]
            lo1: float = mv_lo1[i]
            la2: float = mv_la2[i]
            lo2: float = mv_lo2[i]
            if (
                -90.0 < la1 < 90.0
                and -90.0 < la2 < 90.0
                and la1 != la2
                and -180.0 <= lo1 <= 180.0
                and -180.0 <= lo2 <= 180.0
                and lo1 != lo2
            ):
                d = lo2 - lo1
                if -180.0 < d < 180.0:
                    lam12 = d * d2r
                    phi12 = (la2 - la1) * d2r
                    if la1 > 0.0:
                        if la1 > 45.0:
                            ang1 = (90.0 - la1) * d2r
                            y1 = cos(ang1)
                            x1 = sin(ang1)
                        else:
                            ang1 = la1 * d2r
                            y1 = sin(ang1)
                            x1 = cos(ang1)
                    elif la1 < 0.0:
                        abs1 = -la1
                        if abs1 > 45.0:
                            ang1 = (90.0 - abs1) * d2r
                            y1 = -cos(ang1)
                            x1 = sin(ang1)
                        else:
                            ang1 = abs1 * d2r
                            y1 = -sin(ang1)
                            x1 = cos(ang1)
                    else:
                        y1 = 0.0
                        x1 = 1.0
                    if la2 > 0.0:
                        if la2 > 45.0:
                            ang2 = (90.0 - la2) * d2r
                            y2 = cos(ang2)
                            x2 = sin(ang2)
                        else:
                            ang2 = la2 * d2r
                            y2 = sin(ang2)
                            x2 = cos(ang2)
                    elif la2 < 0.0:
                        abs2 = -la2
                        if abs2 > 45.0:
                            ang2 = (90.0 - abs2) * d2r
                            y2 = -cos(ang2)
                            x2 = sin(ang2)
                        else:
                            ang2 = abs2 * d2r
                            y2 = -sin(ang2)
                            x2 = cos(ang2)
                    else:
                        y2 = 0.0
                        x2 = 1.0
                    c21 = (x1 - y1) * (x1 + y1)
                    c22 = (x2 - y2) * (x2 + y2)
                    xy1 = x1 * y1
                    xy2 = x2 * y2
                    d2 = phi12 * phi12
                    if -0.05 < phi12 < 0.05:
                        dsinc = 1.0 - (d2 * 0.16666666666666666) * (
                            1.0 - (d2 * 0.05) * (1.0 - d2 * 0.023809523809523808)
                        )
                    else:
                        dsinc = (y2 * x1 - y1 * x2) / phi12
                    xb = c21 + c22
                    dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc
                    d2q = (0.25 * d2) * dx
                    zb = xy1 + xy2
                    dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc

                    b5b = mp5 + xb * mp6
                    db5 = dx * mp6
                    b4b = mp4m6 + xb * b5b + d2q * db5
                    db4 = xb * db5 + dx * b5b
                    b3b = mp3 + xb * b4b + d2q * db4 - b5b
                    db3 = xb * db4 + dx * b4b - db5
                    b2b = mp2 + xb * b3b + d2q * db3 - b4b
                    db2 = xb * db3 + dx * b3b - db4
                    b1b = mp1 + xb * b2b + d2q * db2 - b3b
                    db1 = xb * db2 + dx * b2b - db3
                    mu12 = phi12 * (1.0 + (zb * db1 + dz * b1b))

                    u1 = 2.0 * c21
                    b5 = u1 * cp6 + cp5
                    b4 = u1 * b5 + cp4m6
                    b3 = u1 * b4 - b5 + cp3
                    b2 = u1 * b3 - b4 + cp2
                    b1 = u1 * b2 - b3 + cp1
                    de1 = (2.0 * xy1) * b1
                    d21 = de1 * de1
                    xc1 = x1 * (1.0 - d21 * (0.5 - d21 * 0.041666666666666664)) - y1 * (
                        de1 * (1.0 - d21 * (0.16666666666666666 - d21 * 0.008333333333333333))
                    )
                    u2 = 2.0 * c22
                    b5 = u2 * cp6 + cp5
                    b4 = u2 * b5 + cp4m6
                    b3 = u2 * b4 - b5 + cp3
                    b2 = u2 * b3 - b4 + cp2
                    b1 = u2 * b2 - b3 + cp1
                    de2 = (2.0 * xy2) * b1
                    d22 = de2 * de2
                    xc2 = x2 * (1.0 - d22 * (0.5 - d22 * 0.041666666666666664)) - y2 * (
                        de2 * (1.0 - d22 * (0.16666666666666666 - d22 * 0.008333333333333333))
                    )

                    b5b = cp5 + xb * cp6
                    db5 = dx * cp6
                    b4b = cp4m6 + xb * b5b + d2q * db5
                    db4 = xb * db5 + dx * b5b
                    b3b = cp3 + xb * b4b + d2q * db4 - b5b
                    db3 = xb * db4 + dx * b4b - db5
                    b2b = cp2 + xb * b3b + d2q * db3 - b4b
                    db2 = xb * db3 + dx * b3b - db4
                    b1b = cp1 + xb * b2b + d2q * db2 - b3b
                    db1 = xb * db2 + dx * b2b - db3
                    chi12 = phi12 * (1.0 + (zb * db1 + dz * b1b))

                    psi12 = asinh((1.0 / xc1 + 1.0 / xc2) * tan(0.5 * chi12))
                    if not (-1e-100 < phi12 < 1e-100 or psi12 == 0.0):
                        ay = -lam12 if lam12 < 0.0 else lam12
                        ax = -psi12 if psi12 < 0.0 else psi12
                        if ay > ax:
                            ang = atan2(ax, ay) * r2d
                            pos = (90.0 + ang) if psi12 < 0.0 else (90.0 - ang)
                        else:
                            ang = atan2(ay, ax) * r2d
                            pos = (180.0 - ang) if psi12 < 0.0 else ang
                        azi_v = (360.0 - pos) if lam12 < 0.0 else pos
                        if azi_v >= 360.0 or azi_v == 0.0:
                            azi_v = 0.0
                        mv_az[i] = azi_v
                        q = mu12 / psi12
                        mv_s[i] = (
                            rq * sqrt(lam12 * lam12 + psi12 * psi12) * (-q if q < 0.0 else q) + 0.0
                        )
                        continue
            az, s = inv_fn(la1, lo1, la2, lo2)
            mv_az[i] = az
            mv_s[i] = s
        return out_azi, out_s12

    la1_list: list[float] = lat1.tolist()
    lo1_list: list[float] = lon1.tolist()
    la2_list: list[float] = lat2.tolist()
    lo2_list: list[float] = lon2.tolist()
    out_azi_list: list[float] = [0.0] * n
    out_s12_list: list[float] = [0.0] * n
    for i, (la1, lo1, la2, lo2) in enumerate(
        zip(la1_list, lo1_list, la2_list, lo2_list, strict=True)
    ):
        az, s = inv_fn(la1, lo1, la2, lo2)
        out_azi_list[i] = az
        out_s12_list[i] = s
    return np.array(out_azi_list, dtype=np.float64), np.array(out_s12_list, dtype=np.float64)


def rhumb_direct_tiny_1d(
    lat1: NDArray[Any], lon1: NDArray[Any], azi: NDArray[Any], s12: NDArray[Any]
) -> tuple[FloatArray, FloatArray]:
    """Solve tiny 1-D (`N <= 64`) WGS84 direct rhumb batches via pure-Python `math` loop.

    Expects four matching-length 1-D float64/float32 arrays (contiguous, strided, or
    0-strided broadcast views). Always returns `float64` `ndarray`s.
    """
    n = lat1.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if n == 1:
        la2, lo2 = rhumb_direct_scalar_math(
            float(lat1[0]), float(lon1[0]), float(azi[0]), float(s12[0])
        )
        out_la2 = np.empty(1, dtype=np.float64)
        out_lo2 = np.empty(1, dtype=np.float64)
        out_la2[0] = la2
        out_lo2[0] = lo2
        return out_la2, out_lo2

    dir_fn = rhumb_direct_scalar_math
    if (
        lat1.flags.c_contiguous
        and lon1.flags.c_contiguous
        and azi.flags.c_contiguous
        and s12.flags.c_contiguous
        and lat1.flags.aligned
        and lon1.flags.aligned
        and azi.flags.aligned
        and s12.flags.aligned
        and lat1.dtype.isnative
        and lon1.dtype.isnative
        and azi.dtype.isnative
        and s12.dtype.isnative
    ):
        out_la2 = np.empty(n, dtype=np.float64)
        out_lo2 = np.empty(n, dtype=np.float64)
        b_la1: Any = lat1
        b_lo1: Any = lon1
        b_az: Any = azi
        b_s: Any = s12
        b_ola2: Any = out_la2
        b_olo2: Any = out_lo2
        mv_la1: Any = memoryview(b_la1)
        mv_lo1: Any = memoryview(b_lo1)
        mv_az: Any = memoryview(b_az)
        mv_s: Any = memoryview(b_s)
        mv_ola2: Any = memoryview(b_ola2)
        mv_olo2: Any = memoryview(b_olo2)
        sin = _sin
        cos = _cos
        tan = _tan
        asinh = _asinh
        atan2 = _atan2
        rem = _remainder
        d2r = _DEG2RAD
        r2d = _RAD2DEG
        rq = _WGS84_RQ
        mp1, mp2, mp3, mp4m6, mp5, mp6 = _MP1, _MP2, _MP3, _MP4_M_6, _MP5, _MP6
        pm1, pm2, pm3, pm4m6, pm5, pm6 = _PM1, _PM2, _PM3, _PM4_M_6, _PM5, _PM6
        cm1, cm2, cm3, cm4m6, cm5, cm6 = _CM1, _CM2, _CM3, _CM4_M_6, _CM5, _CM6
        for i in range(n):
            la1: float = mv_la1[i]
            lo1: float = mv_lo1[i]
            az_i: float = mv_az[i]
            s_i: float = mv_s[i]
            if (
                -90.0 < la1 < 90.0
                and -180.0 <= lo1 < 180.0
                and -360.0 <= az_i <= 360.0
                and (s_i - s_i) == 0.0
                and s_i != 0.0
            ):
                if -180.0 <= az_i <= 180.0:
                    r = az_i
                elif az_i > 180.0:
                    r = az_i - 360.0
                else:
                    r = az_i + 360.0
                if -45.0 <= r <= 45.0:
                    rad = r * d2r
                    s_azi = sin(rad) + 0.0
                    c_azi = cos(rad)
                elif 45.0 < r < 135.0:
                    rad = (r - 90.0) * d2r
                    s_azi = cos(rad)
                    c_azi = -sin(rad) + 0.0
                elif -135.0 < r < -45.0:
                    rad = (r + 90.0) * d2r
                    s_azi = -cos(rad)
                    c_azi = sin(rad) + 0.0
                else:
                    rad = ((r - 180.0) if r > 0.0 else (r + 180.0)) * d2r
                    s_azi = -sin(rad) + 0.0
                    c_azi = -cos(rad)

                if la1 > 0.0:
                    if la1 > 45.0:
                        ang1 = (90.0 - la1) * d2r
                        y_phi1 = cos(ang1)
                        x_phi1 = sin(ang1)
                    else:
                        ang1 = la1 * d2r
                        y_phi1 = sin(ang1)
                        x_phi1 = cos(ang1)
                elif la1 < 0.0:
                    abs1 = -la1
                    if abs1 > 45.0:
                        ang1 = (90.0 - abs1) * d2r
                        y_phi1 = -cos(ang1)
                        x_phi1 = sin(ang1)
                    else:
                        ang1 = abs1 * d2r
                        y_phi1 = -sin(ang1)
                        x_phi1 = cos(ang1)
                else:
                    y_phi1 = 0.0
                    x_phi1 = 1.0

                u = 2.0 * (x_phi1 - y_phi1) * (x_phi1 + y_phi1)
                b5 = u * mp6 + mp5
                b4 = u * b5 + mp4m6
                b3 = u * b4 - b5 + mp3
                b2 = u * b3 - b4 + mp2
                b1 = u * b2 - b3 + mp1
                d_eta = (2.0 * x_phi1 * y_phi1) * b1
                d2 = d_eta * d_eta
                s_d = d_eta * (1.0 - d2 * (0.16666666666666666 - d2 * 0.008333333333333333))
                c_d = 1.0 - d2 * (0.5 - d2 * 0.041666666666666664)
                y_mu1 = y_phi1 * c_d + x_phi1 * s_d
                x_mu1 = x_phi1 * c_d - y_phi1 * s_d

                mu12 = (s_i * c_azi) / rq
                abs_mu12 = -mu12 if mu12 < 0.0 else mu12
                if abs_mu12 < x_mu1 - 1e-9 and mu12 != 0.0 and s_azi != 0.0:
                    s_m = sin(mu12)
                    c_m = cos(mu12)
                    y_mu2 = y_mu1 * c_m + x_mu1 * s_m
                    x_mu2 = x_mu1 * c_m - y_mu1 * s_m
                    if x_mu2 < 0.0:
                        x_mu2 = 0.0
                    inv_r = 1.5 - 0.5 * (x_mu2 * x_mu2 + y_mu2 * y_mu2)
                    y_mu2 *= inv_r
                    x_mu2 *= inv_r

                    c2m2 = (x_mu2 - y_mu2) * (x_mu2 + y_mu2)
                    xym2 = x_mu2 * y_mu2
                    u2 = 2.0 * c2m2
                    b5 = u2 * pm6 + pm5
                    b4 = u2 * b5 + pm4m6
                    b3 = u2 * b4 - b5 + pm3
                    b2 = u2 * b3 - b4 + pm2
                    b1 = u2 * b2 - b3 + pm1
                    d_eta = (2.0 * xym2) * b1
                    d2 = d_eta * d_eta
                    s_d = d_eta * (1.0 - d2 * (0.16666666666666666 - d2 * 0.008333333333333333))
                    c_d = 1.0 - d2 * (0.5 - d2 * 0.041666666666666664)
                    y_phi2 = y_mu2 * c_d + x_mu2 * s_d
                    x_phi2 = x_mu2 * c_d - y_mu2 * s_d

                    ay = -y_phi2 if y_phi2 < 0.0 else y_phi2
                    pos = (
                        (90.0 - atan2(x_phi2, ay) * r2d)
                        if ay > x_phi2
                        else (atan2(ay, x_phi2) * r2d)
                    )
                    la2_v = (-pos if y_phi2 < 0.0 else pos) + 0.0

                    c21 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
                    xy1 = x_mu1 * y_mu1
                    u1 = 2.0 * c21
                    b5 = u1 * cm6 + cm5
                    b4 = u1 * b5 + cm4m6
                    b3 = u1 * b4 - b5 + cm3
                    b2 = u1 * b3 - b4 + cm2
                    b1 = u1 * b2 - b3 + cm1
                    de1 = (2.0 * xy1) * b1
                    d21 = de1 * de1
                    xc1 = x_mu1 * (1.0 - d21 * (0.5 - d21 * 0.041666666666666664)) - y_mu1 * (
                        de1 * (1.0 - d21 * (0.16666666666666666 - d21 * 0.008333333333333333))
                    )
                    b5 = u2 * cm6 + cm5
                    b4 = u2 * b5 + cm4m6
                    b3 = u2 * b4 - b5 + cm3
                    b2 = u2 * b3 - b4 + cm2
                    b1 = u2 * b2 - b3 + cm1
                    de2 = (2.0 * xym2) * b1
                    d22 = de2 * de2
                    xc2 = x_mu2 * (1.0 - d22 * (0.5 - d22 * 0.041666666666666664)) - y_mu2 * (
                        de2 * (1.0 - d22 * (0.16666666666666666 - d22 * 0.008333333333333333))
                    )
                    d2m = mu12 * mu12
                    if abs_mu12 < 0.05:
                        dsinc = 1.0 - (d2m * 0.16666666666666666) * (
                            1.0 - (d2m * 0.05) * (1.0 - d2m * 0.023809523809523808)
                        )
                    else:
                        dsinc = (y_mu2 * x_mu1 - y_mu1 * x_mu2) / mu12
                    xb = c21 + c2m2
                    dx = -4.0 * (y_mu1 * x_mu2 + x_mu1 * y_mu2) * dsinc
                    d2q = (0.25 * d2m) * dx
                    zb = xy1 + xym2
                    dz = 2.0 * (x_mu1 * x_mu2 - y_mu1 * y_mu2) * dsinc
                    b5b = cm5 + xb * cm6
                    db5 = dx * cm6
                    b4b = cm4m6 + xb * b5b + d2q * db5
                    db4 = xb * db5 + dx * b5b
                    b3b = cm3 + xb * b4b + d2q * db4 - b5b
                    db3 = xb * db4 + dx * b4b - db5
                    b2b = cm2 + xb * b3b + d2q * db3 - b4b
                    db2 = xb * db3 + dx * b3b - db4
                    b1b = cm1 + xb * b2b + d2q * db2 - b3b
                    db1 = xb * db2 + dx * b2b - db3
                    chi12 = mu12 * (1.0 + (zb * db1 + dz * b1b))

                    psi12 = asinh((1.0 / xc1 + 1.0 / xc2) * tan(0.5 * chi12))
                    dlon_deg = (psi12 * (s_azi / c_azi)) * r2d
                    mv_ola2[i] = la2_v
                    if (dlon_deg - dlon_deg) != 0.0:
                        mv_olo2[i] = _NAN
                    else:
                        if dlon_deg >= 180.0 or dlon_deg <= -180.0:
                            dlon_deg = rem(dlon_deg, 360.0)
                        lon_raw = lo1 + dlon_deg
                        if lon_raw >= 180.0:
                            lo2_v = lon_raw - 360.0
                        elif lon_raw < -180.0:
                            lo2_v = lon_raw + 360.0
                            if lo2_v >= 180.0:
                                lo2_v = -180.0
                        else:
                            lo2_v = lon_raw
                        mv_olo2[i] = 0.0 if lo2_v == 0.0 else lo2_v
                    continue
            la2, lo2 = dir_fn(la1, lo1, az_i, s_i)
            mv_ola2[i] = la2
            mv_olo2[i] = lo2
        return out_la2, out_lo2

    la1_list: list[float] = lat1.tolist()
    lo1_list: list[float] = lon1.tolist()
    az_list: list[float] = azi.tolist()
    s_list: list[float] = s12.tolist()
    out_la2_list: list[float] = [0.0] * n
    out_lo2_list: list[float] = [0.0] * n
    for i, (la1, lo1, az, s) in enumerate(zip(la1_list, lo1_list, az_list, s_list, strict=True)):
        la2, lo2 = dir_fn(la1, lo1, az, s)
        out_la2_list[i] = la2
        out_lo2_list[i] = lo2
    return np.array(out_la2_list, dtype=np.float64), np.array(out_lo2_list, dtype=np.float64)


def _ang_diff_hoisted_slow(rem_neg_lo1: float, rem_lo2: float, lo1: float, lo2: float) -> float:
    """TwoSum `AngDiff` using pre-reduced `remainder(-lo1, 360)` and `remainder(lo2, 360)`."""
    s1 = rem_neg_lo1 + rem_lo2
    v1 = s1 - rem_neg_lo1
    t1 = (rem_neg_lo1 - (s1 - v1)) + (rem_lo2 - v1)
    if s1 > 180.0:
        dr = s1 - 360.0
    elif s1 < -180.0:
        dr = s1 + 360.0
    else:
        dr = s1
    s2 = dr + t1
    v2 = s2 - dr
    t2 = (dr - (s2 - v2)) + (t1 - v2)
    if s2 == 0.0 or s2 == 180.0 or s2 == -180.0:
        s2 = _copysign(s2, -t2 if t2 != 0.0 else (lo2 - lo1))
    return (s2 + t2) * _DEG2RAD


def rhumb_inverse_tiny_1_to_k(
    lat1: float, lon1: float, lat2: NDArray[Any], lon2: NDArray[Any]
) -> tuple[FloatArray, FloatArray]:
    """Solve tiny 1-to-K inverse rhumb fan-out, hoisting `(lat1, lon1)` trig & `C_CHI_PHI` once."""
    la1 = lat1 if type(lat1) is float else float(lat1)
    lo1 = lon1 if type(lon1) is float else float(lon1)
    n = lat2.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if n == 1:
        az, s = rhumb_inverse_scalar_math(la1, lo1, float(lat2[0]), float(lon2[0]))
        out_azi = np.empty(1, dtype=np.float64)
        out_s12 = np.empty(1, dtype=np.float64)
        out_azi[0] = az
        out_s12[0] = s
        return out_azi, out_s12

    if not (-90.0 <= la1 <= 90.0 and (lo1 - lo1) == 0.0):
        nans = np.full(n, _NAN, dtype=np.float64)
        return nans, nans.copy()

    in180_1 = -180.0 <= lo1 <= 180.0
    rem_neg_lo1 = -lo1 if in180_1 else _remainder(-lo1, 360.0)

    abs1 = -la1 if la1 < 0.0 else la1
    if abs1 > 45.0:
        ang1 = (90.0 - abs1) * _DEG2RAD
        s1_abs = _cos(ang1)
        x1 = _sin(ang1)
    else:
        ang1 = abs1 * _DEG2RAD
        s1_abs = _sin(ang1)
        x1 = _cos(ang1)
    y1 = _copysign(s1_abs, la1) + 0.0
    at_pole1 = x1 == 0.0
    cos2_1 = (x1 - y1) * (x1 + y1)
    xy1 = x1 * y1
    r_par1 = _WGS84_A * x1 / _sqrt(1.0 - _WGS84_E2 * y1 * y1)

    u1 = 2.0 * cos2_1
    b5 = u1 * _CP6 + _CP5
    b4 = u1 * b5 + _CP4_M_6
    b3 = u1 * b4 - b5 + _CP3
    b2 = u1 * b3 - b4 + _CP2
    b1 = u1 * b2 - b3 + _CP1
    d_eta1 = (2.0 * xy1) * b1
    d2_1 = d_eta1 * d_eta1
    xc1 = x1 * (1.0 - d2_1 * (0.5 - d2_1 * _INV24)) - y1 * (
        d_eta1 * (1.0 - d2_1 * (_INV6 - d2_1 * _INV120))
    )
    inv_xc1 = (1.0 / xc1) if xc1 != 0.0 else _INF

    la2_list: list[float] = lat2.tolist()
    lo2_list: list[float] = lon2.tolist()
    out_azi_list: list[float] = [0.0] * n
    out_s12_list: list[float] = [0.0] * n

    for i, (la2, lo2) in enumerate(zip(la2_list, lo2_list, strict=True)):
        if not (-90.0 <= la2 <= 90.0 and (lo2 - lo2) == 0.0):
            out_azi_list[i] = _NAN
            out_s12_list[i] = _NAN
            continue

        if lo1 == lo2:
            lam12 = 0.0
        elif in180_1 and -180.0 <= lo2 <= 180.0:
            d = lo2 - lo1
            lam12 = (
                d * _DEG2RAD
                if -180.0 < d < 180.0
                else _ang_diff_hoisted_slow(rem_neg_lo1, lo2, lo1, lo2)
            )
        else:
            rem_lo2 = lo2 if -180.0 <= lo2 <= 180.0 else _remainder(lo2, 360.0)
            lam12 = _ang_diff_hoisted_slow(rem_neg_lo1, rem_lo2, lo1, lo2)

        if la1 == la2:
            if lam12 == 0.0:
                continue
            if at_pole1:
                out_azi_list[i] = 90.0 if lam12 > 0.0 else 270.0
                continue
            if lam12 > 0.0:
                out_azi_list[i] = 90.0
                out_s12_list[i] = r_par1 * lam12 + 0.0
            else:
                out_azi_list[i] = 270.0
                out_s12_list[i] = r_par1 * (-lam12) + 0.0
            continue

        phi12 = (la2 - la1) * _DEG2RAD
        abs2 = -la2 if la2 < 0.0 else la2
        if abs2 > 45.0:
            ang2 = (90.0 - abs2) * _DEG2RAD
            s2_abs = _cos(ang2)
            x2 = _sin(ang2)
        else:
            ang2 = abs2 * _DEG2RAD
            s2_abs = _sin(ang2)
            x2 = _cos(ang2)
        y2 = _copysign(s2_abs, la2) + 0.0

        cos2_2 = (x2 - y2) * (x2 + y2)
        xy2 = x2 * y2
        d2 = phi12 * phi12
        if -0.05 < phi12 < 0.05:
            dsinc = 1.0 - (d2 * _INV6) * (1.0 - (d2 * _INV20) * (1.0 - d2 * _INV42))
        else:
            dsinc = (y2 * x1 - y1 * x2) / phi12
        x_bar = cos2_1 + cos2_2
        dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc
        d2q_dx = (0.25 * d2) * dx
        z_bar = xy1 + xy2
        dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc

        b5_bar = _MP5 + x_bar * _MP6
        db5 = dx * _MP6
        b4_bar = _MP4_M_6 + x_bar * b5_bar + d2q_dx * db5
        db4 = x_bar * db5 + dx * b5_bar
        b3_bar = _MP3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
        db3 = x_bar * db4 + dx * b4_bar - db5
        b2_bar = _MP2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
        db2 = x_bar * db3 + dx * b3_bar - db4
        b1_bar = _MP1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
        db1 = x_bar * db2 + dx * b2_bar - db3
        mu12 = phi12 * (1.0 + (z_bar * db1 + dz * b1_bar))

        if lam12 == 0.0 or at_pole1 or x2 == 0.0:
            out_azi_list[i] = 0.0 if phi12 > 0.0 else 180.0
            out_s12_list[i] = (_WGS84_RQ * (-mu12 if mu12 < 0.0 else mu12)) + 0.0
            continue

        u2 = 2.0 * cos2_2
        b5 = u2 * _CP6 + _CP5
        b4 = u2 * b5 + _CP4_M_6
        b3 = u2 * b4 - b5 + _CP3
        b2 = u2 * b3 - b4 + _CP2
        b1 = u2 * b2 - b3 + _CP1
        d_eta2 = (2.0 * xy2) * b1
        d2_2 = d_eta2 * d_eta2
        xc2 = x2 * (1.0 - d2_2 * (0.5 - d2_2 * _INV24)) - y2 * (
            d_eta2 * (1.0 - d2_2 * (_INV6 - d2_2 * _INV120))
        )

        b5_bar = _CP5 + x_bar * _CP6
        db5 = dx * _CP6
        b4_bar = _CP4_M_6 + x_bar * b5_bar + d2q_dx * db5
        db4 = x_bar * db5 + dx * b5_bar
        b3_bar = _CP3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
        db3 = x_bar * db4 + dx * b4_bar - db5
        b2_bar = _CP2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
        db2 = x_bar * db3 + dx * b3_bar - db4
        b1_bar = _CP1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
        db1 = x_bar * db2 + dx * b2_bar - db3
        chi12 = phi12 * (1.0 + (z_bar * db1 + dz * b1_bar))

        psi12 = _asinh((inv_xc1 + 1.0 / xc2) * _tan(0.5 * chi12))
        ay_in = lam12 + 0.0
        ax_in = psi12 + 0.0
        ay = -ay_in if ay_in < 0.0 else ay_in
        ax = -ax_in if ax_in < 0.0 else ax_in
        if ay > ax:
            ang = _atan2(ax, ay) * _RAD2DEG
            pos = (90.0 + ang) if ax_in < 0.0 else (90.0 - ang)
        else:
            ang = _atan2(ay, ax) * _RAD2DEG
            pos = (180.0 - ang) if ax_in < 0.0 else ang
        azi = -pos if ay_in < 0.0 else pos
        if azi < 0.0:
            azi += 360.0
            if azi >= 360.0:
                azi = 0.0
        elif azi == 0.0:
            azi = 0.0
        out_azi_list[i] = azi

        if -1e-100 < phi12 < 1e-100 or psi12 == 0.0:
            out_s12_list[i] = r_par1 * (-lam12 if lam12 < 0.0 else lam12) + 0.0
        else:
            q = mu12 / psi12
            out_s12_list[i] = (
                _WGS84_RQ * _sqrt(lam12 * lam12 + psi12 * psi12) * (-q if q < 0.0 else q)
            ) + 0.0

    return np.array(out_azi_list, dtype=np.float64), np.array(out_s12_list, dtype=np.float64)


def rhumb_inverse_tiny_k_to_1(
    lat1: NDArray[Any], lon1: NDArray[Any], lat2: float, lon2: float
) -> tuple[FloatArray, FloatArray]:
    """Solve tiny K-to-1 inverse rhumb fan-in, hoisting `(lat2, lon2)` trig & `C_CHI_PHI` once."""
    la2 = lat2 if type(lat2) is float else float(lat2)
    lo2 = lon2 if type(lon2) is float else float(lon2)
    n = lat1.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if n == 1:
        az, s = rhumb_inverse_scalar_math(float(lat1[0]), float(lon1[0]), la2, lo2)
        out_azi = np.empty(1, dtype=np.float64)
        out_s12 = np.empty(1, dtype=np.float64)
        out_azi[0] = az
        out_s12[0] = s
        return out_azi, out_s12

    if not (-90.0 <= la2 <= 90.0 and (lo2 - lo2) == 0.0):
        nans = np.full(n, _NAN, dtype=np.float64)
        return nans, nans.copy()

    in180_2 = -180.0 <= lo2 <= 180.0
    rem_lo2 = lo2 if in180_2 else _remainder(lo2, 360.0)

    abs2 = -la2 if la2 < 0.0 else la2
    if abs2 > 45.0:
        ang2 = (90.0 - abs2) * _DEG2RAD
        s2_abs = _cos(ang2)
        x2 = _sin(ang2)
    else:
        ang2 = abs2 * _DEG2RAD
        s2_abs = _sin(ang2)
        x2 = _cos(ang2)
    y2 = _copysign(s2_abs, la2) + 0.0
    at_pole2 = x2 == 0.0
    cos2_2 = (x2 - y2) * (x2 + y2)
    xy2 = x2 * y2
    r_par2 = _WGS84_A * x2 / _sqrt(1.0 - _WGS84_E2 * y2 * y2)

    u2 = 2.0 * cos2_2
    b5 = u2 * _CP6 + _CP5
    b4 = u2 * b5 + _CP4_M_6
    b3 = u2 * b4 - b5 + _CP3
    b2 = u2 * b3 - b4 + _CP2
    b1 = u2 * b2 - b3 + _CP1
    d_eta2 = (2.0 * xy2) * b1
    d2_2 = d_eta2 * d_eta2
    xc2 = x2 * (1.0 - d2_2 * (0.5 - d2_2 * _INV24)) - y2 * (
        d_eta2 * (1.0 - d2_2 * (_INV6 - d2_2 * _INV120))
    )
    inv_xc2 = (1.0 / xc2) if xc2 != 0.0 else _INF

    la1_list: list[float] = lat1.tolist()
    lo1_list: list[float] = lon1.tolist()
    out_azi_list: list[float] = [0.0] * n
    out_s12_list: list[float] = [0.0] * n

    for i, (la1, lo1) in enumerate(zip(la1_list, lo1_list, strict=True)):
        if not (-90.0 <= la1 <= 90.0 and (lo1 - lo1) == 0.0):
            out_azi_list[i] = _NAN
            out_s12_list[i] = _NAN
            continue

        if lo1 == lo2:
            lam12 = 0.0
        elif in180_2 and -180.0 <= lo1 <= 180.0:
            d = lo2 - lo1
            lam12 = (
                d * _DEG2RAD
                if -180.0 < d < 180.0
                else _ang_diff_hoisted_slow(-lo1, rem_lo2, lo1, lo2)
            )
        else:
            rem_neg_lo1 = -lo1 if -180.0 <= lo1 <= 180.0 else _remainder(-lo1, 360.0)
            lam12 = _ang_diff_hoisted_slow(rem_neg_lo1, rem_lo2, lo1, lo2)

        if la1 == la2:
            if lam12 == 0.0:
                continue
            if at_pole2:
                out_azi_list[i] = 90.0 if lam12 > 0.0 else 270.0
                continue
            if lam12 > 0.0:
                out_azi_list[i] = 90.0
                out_s12_list[i] = r_par2 * lam12 + 0.0
            else:
                out_azi_list[i] = 270.0
                out_s12_list[i] = r_par2 * (-lam12) + 0.0
            continue

        phi12 = (la2 - la1) * _DEG2RAD
        abs1 = -la1 if la1 < 0.0 else la1
        if abs1 > 45.0:
            ang1 = (90.0 - abs1) * _DEG2RAD
            s1_abs = _cos(ang1)
            x1 = _sin(ang1)
        else:
            ang1 = abs1 * _DEG2RAD
            s1_abs = _sin(ang1)
            x1 = _cos(ang1)
        y1 = _copysign(s1_abs, la1) + 0.0

        cos2_1 = (x1 - y1) * (x1 + y1)
        xy1 = x1 * y1
        d2 = phi12 * phi12
        if -0.05 < phi12 < 0.05:
            dsinc = 1.0 - (d2 * _INV6) * (1.0 - (d2 * _INV20) * (1.0 - d2 * _INV42))
        else:
            dsinc = (y2 * x1 - y1 * x2) / phi12
        x_bar = cos2_1 + cos2_2
        dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc
        d2q_dx = (0.25 * d2) * dx
        z_bar = xy1 + xy2
        dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc

        b5_bar = _MP5 + x_bar * _MP6
        db5 = dx * _MP6
        b4_bar = _MP4_M_6 + x_bar * b5_bar + d2q_dx * db5
        db4 = x_bar * db5 + dx * b5_bar
        b3_bar = _MP3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
        db3 = x_bar * db4 + dx * b4_bar - db5
        b2_bar = _MP2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
        db2 = x_bar * db3 + dx * b3_bar - db4
        b1_bar = _MP1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
        db1 = x_bar * db2 + dx * b2_bar - db3
        mu12 = phi12 * (1.0 + (z_bar * db1 + dz * b1_bar))

        if lam12 == 0.0 or x1 == 0.0 or at_pole2:
            out_azi_list[i] = 0.0 if phi12 > 0.0 else 180.0
            out_s12_list[i] = (_WGS84_RQ * (-mu12 if mu12 < 0.0 else mu12)) + 0.0
            continue

        u1 = 2.0 * cos2_1
        b5 = u1 * _CP6 + _CP5
        b4 = u1 * b5 + _CP4_M_6
        b3 = u1 * b4 - b5 + _CP3
        b2 = u1 * b3 - b4 + _CP2
        b1 = u1 * b2 - b3 + _CP1
        d_eta1 = (2.0 * xy1) * b1
        d2_1 = d_eta1 * d_eta1
        xc1 = x1 * (1.0 - d2_1 * (0.5 - d2_1 * _INV24)) - y1 * (
            d_eta1 * (1.0 - d2_1 * (_INV6 - d2_1 * _INV120))
        )

        b5_bar = _CP5 + x_bar * _CP6
        db5 = dx * _CP6
        b4_bar = _CP4_M_6 + x_bar * b5_bar + d2q_dx * db5
        db4 = x_bar * db5 + dx * b5_bar
        b3_bar = _CP3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
        db3 = x_bar * db4 + dx * b4_bar - db5
        b2_bar = _CP2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
        db2 = x_bar * db3 + dx * b3_bar - db4
        b1_bar = _CP1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
        db1 = x_bar * db2 + dx * b2_bar - db3
        chi12 = phi12 * (1.0 + (z_bar * db1 + dz * b1_bar))

        psi12 = _asinh((1.0 / xc1 + inv_xc2) * _tan(0.5 * chi12))
        ay_in = lam12 + 0.0
        ax_in = psi12 + 0.0
        ay = -ay_in if ay_in < 0.0 else ay_in
        ax = -ax_in if ax_in < 0.0 else ax_in
        if ay > ax:
            ang = _atan2(ax, ay) * _RAD2DEG
            pos = (90.0 + ang) if ax_in < 0.0 else (90.0 - ang)
        else:
            ang = _atan2(ay, ax) * _RAD2DEG
            pos = (180.0 - ang) if ax_in < 0.0 else ang
        azi = -pos if ay_in < 0.0 else pos
        if azi < 0.0:
            azi += 360.0
            if azi >= 360.0:
                azi = 0.0
        elif azi == 0.0:
            azi = 0.0
        out_azi_list[i] = azi

        if -1e-100 < phi12 < 1e-100 or psi12 == 0.0:
            r_par1 = _WGS84_A * x1 / _sqrt(1.0 - _WGS84_E2 * y1 * y1)
            out_s12_list[i] = r_par1 * (-lam12 if lam12 < 0.0 else lam12) + 0.0
        else:
            q = mu12 / psi12
            out_s12_list[i] = (
                _WGS84_RQ * _sqrt(lam12 * lam12 + psi12 * psi12) * (-q if q < 0.0 else q)
            ) + 0.0

    return np.array(out_azi_list, dtype=np.float64), np.array(out_s12_list, dtype=np.float64)


def rhumb_direct_tiny_1_to_k(
    lat1: float,
    lon1: float,
    azi: NDArray[Any] | float,
    s12: NDArray[Any] | float,
) -> tuple[FloatArray, FloatArray]:
    """Solve tiny 1-to-K direct rhumb fan-out, hoisting start `(lat1, lon1)` once.

    Supports `(azi: 1-D, s12: 1-D)`, `(azi: float, s12: 1-D)`, and `(azi: 1-D, s12: float)`.
    """
    la1 = lat1 if type(lat1) is float else float(lat1)
    lo1 = lon1 if type(lon1) is float else float(lon1)

    if isinstance(azi, np.ndarray) and azi.ndim > 0:
        azi_is_arr = True
        n = azi.shape[0]
        azi_list: list[float] = azi.tolist()
        az_scalar = 0.0
    else:
        azi_is_arr = False
        az_scalar = float(azi.item()) if isinstance(azi, np.ndarray) else float(azi)
        azi_list = []
        n = 0
    if isinstance(s12, np.ndarray) and s12.ndim > 0:
        s_is_arr = True
        n = s12.shape[0]
        s_list: list[float] = s12.tolist()
        s_scalar = 0.0
    else:
        s_is_arr = False
        s_scalar = float(s12.item()) if isinstance(s12, np.ndarray) else float(s12)
        s_list = []

    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    if not (-90.0 <= la1 <= 90.0 and (lo1 - lo1) == 0.0):
        nans = np.full(n, _NAN, dtype=np.float64)
        return nans, nans.copy()

    if (not azi_is_arr and (az_scalar - az_scalar) != 0.0) or (
        not s_is_arr and (s_scalar - s_scalar) != 0.0
    ):
        nans = np.full(n, _NAN, dtype=np.float64)
        return nans, nans.copy()

    # Pre-wrap lon1 once into [-180, 180) with +0.0 canonical
    if -180.0 <= lo1 < 180.0:
        base_lon = 0.0 if lo1 == 0.0 else lo1
    else:
        base_lon = _remainder(lo1, 360.0)
        if base_lon >= 180.0:
            base_lon = -180.0
        elif base_lon == 0.0:
            base_lon = 0.0

    # Hoist start-point trig, C_MU_PHI, polar margins, r_par, and C_CHI_MU
    lat1_canon = la1 + 0.0
    at_pole_start = la1 == 90.0 or la1 == -90.0
    abs1 = -la1 if la1 < 0.0 else la1
    if abs1 > 45.0:
        ang1 = (90.0 - abs1) * _DEG2RAD
        s1_abs = _cos(ang1)
        x_phi1 = _sin(ang1)
    else:
        ang1 = abs1 * _DEG2RAD
        s1_abs = _sin(ang1)
        x_phi1 = _cos(ang1)
    y_phi1 = _copysign(s1_abs, la1) + 0.0
    r_par = _WGS84_A * x_phi1 / _sqrt(1.0 - _WGS84_E2 * y_phi1 * y_phi1)

    u = 2.0 * (x_phi1 - y_phi1) * (x_phi1 + y_phi1)
    b5 = u * _MP6 + _MP5
    b4 = u * b5 + _MP4_M_6
    b3 = u * b4 - b5 + _MP3
    b2 = u * b3 - b4 + _MP2
    b1 = u * b2 - b3 + _MP1
    d_eta = (2.0 * x_phi1 * y_phi1) * b1
    d2 = d_eta * d_eta
    s_d = d_eta * (1.0 - d2 * (_INV6 - d2 * _INV120))
    c_d = 1.0 - d2 * (0.5 - d2 * _INV24)
    y_mu1 = y_phi1 * c_d + x_phi1 * s_d
    x_mu1 = x_phi1 * c_d - y_phi1 * s_d

    colat_mu = _atan2(x_mu1, -y_mu1 if y_mu1 < 0.0 else y_mu1)
    if y_mu1 >= 0.0:
        dist_n = colat_mu
        dist_s = _PI - colat_mu
    else:
        dist_n = _PI - colat_mu
        dist_s = colat_mu

    cos2_1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
    xy1 = x_mu1 * y_mu1
    u1 = 2.0 * cos2_1
    b5 = u1 * _CM6 + _CM5
    b4 = u1 * b5 + _CM4_M_6
    b3 = u1 * b4 - b5 + _CM3
    b2 = u1 * b3 - b4 + _CM2
    b1 = u1 * b2 - b3 + _CM1
    d_eta1 = (2.0 * xy1) * b1
    d2_1 = d_eta1 * d_eta1
    xc1 = x_mu1 * (1.0 - d2_1 * (0.5 - d2_1 * _INV24)) - y_mu1 * (
        d_eta1 * (1.0 - d2_1 * (_INV6 - d2_1 * _INV120))
    )
    inv_xc1 = (1.0 / xc1) if xc1 != 0.0 else _INF

    s_azi_h = 0.0
    c_azi_h = 0.0
    tan_azi_h = 0.0
    if not azi_is_arr:
        s_azi_h, c_azi_h = _sincosd_scalar(az_scalar)
        tan_azi_h = (s_azi_h / c_azi_h) if c_azi_h != 0.0 else 0.0

    out_la2: list[float] = [0.0] * n
    out_lo2: list[float] = [0.0] * n

    for i in range(n):
        az_i = azi_list[i] if azi_is_arr else az_scalar
        s_i = s_list[i] if s_is_arr else s_scalar
        if ((az_i - az_i) + (s_i - s_i)) != 0.0:
            out_la2[i] = _NAN
            out_lo2[i] = _NAN
            continue

        if azi_is_arr:
            s_azi, c_azi = _sincosd_scalar(az_i)
            tan_azi = (s_azi / c_azi) if c_azi != 0.0 else 0.0
        else:
            s_azi = s_azi_h
            c_azi = c_azi_h
            tan_azi = tan_azi_h

        if s_i == 0.0:
            out_la2[i] = lat1_canon
            out_lo2[i] = base_lon
            continue

        mu12 = (s_i * c_azi) / _WGS84_RQ
        if mu12 > dist_n + _POLE_EPS or -mu12 > dist_s + _POLE_EPS:
            out_la2[i] = _NAN
            out_lo2[i] = _NAN
            continue

        if mu12 == 0.0:
            out_la2[i] = lat1_canon
            if s_azi == 0.0:
                out_lo2[i] = base_lon
            elif at_pole_start:
                out_lo2[i] = _NAN
            else:
                dlon_deg = (s_i * s_azi / r_par) * _RAD2DEG
                if (dlon_deg - dlon_deg) != 0.0:
                    out_lo2[i] = _NAN
                else:
                    if dlon_deg >= 180.0 or dlon_deg <= -180.0:
                        dlon_deg = _remainder(dlon_deg, 360.0)
                    lon_raw = base_lon + dlon_deg
                    if lon_raw >= 180.0:
                        lo2_v = lon_raw - 360.0
                    elif lon_raw < -180.0:
                        lo2_v = lon_raw + 360.0
                        if lo2_v >= 180.0:
                            lo2_v = -180.0
                    else:
                        lo2_v = lon_raw
                    out_lo2[i] = 0.0 if lo2_v == 0.0 else lo2_v
            continue

        if mu12 >= dist_n - _POLE_EPS:
            out_la2[i] = 90.0
            out_lo2[i] = base_lon if s_azi == 0.0 else _NAN
            continue
        if -mu12 >= dist_s - _POLE_EPS:
            out_la2[i] = -90.0
            out_lo2[i] = base_lon if s_azi == 0.0 else _NAN
            continue

        s_m = _sin(mu12)
        c_m = _cos(mu12)
        y_mu2 = y_mu1 * c_m + x_mu1 * s_m
        x_mu2 = x_mu1 * c_m - y_mu1 * s_m
        if x_mu2 < 0.0:
            x_mu2 = 0.0
        inv_r = 1.5 - 0.5 * (x_mu2 * x_mu2 + y_mu2 * y_mu2)
        y_mu2 *= inv_r
        x_mu2 *= inv_r

        cos2_m2 = (x_mu2 - y_mu2) * (x_mu2 + y_mu2)
        xy_m2 = x_mu2 * y_mu2
        u2 = 2.0 * cos2_m2
        b5 = u2 * _PM6 + _PM5
        b4 = u2 * b5 + _PM4_M_6
        b3 = u2 * b4 - b5 + _PM3
        b2 = u2 * b3 - b4 + _PM2
        b1 = u2 * b2 - b3 + _PM1
        d_eta = (2.0 * xy_m2) * b1
        d2 = d_eta * d_eta
        s_d = d_eta * (1.0 - d2 * (_INV6 - d2 * _INV120))
        c_d = 1.0 - d2 * (0.5 - d2 * _INV24)
        y_phi2 = y_mu2 * c_d + x_mu2 * s_d
        x_phi2 = x_mu2 * c_d - y_mu2 * s_d

        ay = -y_phi2 if y_phi2 < 0.0 else y_phi2
        ax = -x_phi2 if x_phi2 < 0.0 else x_phi2
        if ay > ax:
            ang = _atan2(ax, ay) * _RAD2DEG
            pos = (90.0 + ang) if x_phi2 < 0.0 else (90.0 - ang)
        else:
            ang = _atan2(ay, ax) * _RAD2DEG
            pos = (180.0 - ang) if x_phi2 < 0.0 else ang
        out_la2[i] = (-pos if y_phi2 < 0.0 else pos) + 0.0

        if s_azi == 0.0:
            out_lo2[i] = base_lon
            continue
        if at_pole_start:
            out_lo2[i] = _NAN
            continue

        b5 = u2 * _CM6 + _CM5
        b4 = u2 * b5 + _CM4_M_6
        b3 = u2 * b4 - b5 + _CM3
        b2 = u2 * b3 - b4 + _CM2
        b1 = u2 * b2 - b3 + _CM1
        d_eta2 = (2.0 * xy_m2) * b1
        d2_2 = d_eta2 * d_eta2
        xc2 = x_mu2 * (1.0 - d2_2 * (0.5 - d2_2 * _INV24)) - y_mu2 * (
            d_eta2 * (1.0 - d2_2 * (_INV6 - d2_2 * _INV120))
        )

        d2m = mu12 * mu12
        if -0.05 < mu12 < 0.05:
            dsinc = 1.0 - (d2m * _INV6) * (1.0 - (d2m * _INV20) * (1.0 - d2m * _INV42))
        else:
            dsinc = (y_mu2 * x_mu1 - y_mu1 * x_mu2) / mu12
        x_bar = cos2_1 + cos2_m2
        dx = -4.0 * (y_mu1 * x_mu2 + x_mu1 * y_mu2) * dsinc
        d2q_dx = (0.25 * d2m) * dx
        z_bar = xy1 + xy_m2
        dz = 2.0 * (x_mu1 * x_mu2 - y_mu1 * y_mu2) * dsinc

        b5_bar = _CM5 + x_bar * _CM6
        db5 = dx * _CM6
        b4_bar = _CM4_M_6 + x_bar * b5_bar + d2q_dx * db5
        db4 = x_bar * db5 + dx * b5_bar
        b3_bar = _CM3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
        db3 = x_bar * db4 + dx * b4_bar - db5
        b2_bar = _CM2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
        db2 = x_bar * db3 + dx * b3_bar - db4
        b1_bar = _CM1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
        db1 = x_bar * db2 + dx * b2_bar - db3
        chi12 = mu12 * (1.0 + (z_bar * db1 + dz * b1_bar))

        psi12 = _asinh((inv_xc1 + 1.0 / xc2) * _tan(0.5 * chi12))
        dlon_deg = (psi12 * tan_azi) * _RAD2DEG
        if (dlon_deg - dlon_deg) != 0.0:
            out_lo2[i] = _NAN
            continue
        if dlon_deg >= 180.0 or dlon_deg <= -180.0:
            dlon_deg = _remainder(dlon_deg, 360.0)
        lon_raw = base_lon + dlon_deg
        if lon_raw >= 180.0:
            lo2_v = lon_raw - 360.0
        elif lon_raw < -180.0:
            lo2_v = lon_raw + 360.0
            if lo2_v >= 180.0:
                lo2_v = -180.0
        else:
            lo2_v = lon_raw
        out_lo2[i] = 0.0 if lo2_v == 0.0 else lo2_v

    return np.array(out_la2, dtype=np.float64), np.array(out_lo2, dtype=np.float64)


def rhumb_distance_scalar_math(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    _sin: Callable[[float], float] = math.sin,
    _cos: Callable[[float], float] = math.cos,
    _tan: Callable[[float], float] = math.tan,
    _asinh: Callable[[float], float] = math.asinh,
    _sqrt: Callable[[float], float] = math.sqrt,
    _d2r: float = _DEG2RAD,
    _rq: float = _WGS84_RQ,
    _mp1: float = _MP1,
    _mp2: float = _MP2,
    _mp3: float = _MP3,
    _mp4m6: float = _MP4_M_6,
    _mp5: float = _MP5,
    _mp6: float = _MP6,
    _cp1: float = _CP1,
    _cp2: float = _CP2,
    _cp3: float = _CP3,
    _cp4m6: float = _CP4_M_6,
    _cp5: float = _CP5,
    _cp6: float = _CP6,
) -> float:
    """Solve scalar WGS84 rhumb distance `s12` (m) only, bit-identical to the inverse `s12`.

    Skips `atan2d`/`wrap360` entirely and skips `C_CHI_PHI`/`tan`/`asinh` on meridional
    (`lam12 == 0`) and polar legs. Returns `nan` on invalid domain.
    """
    if (
        -90.0 < lat1 < 90.0
        and -90.0 < lat2 < 90.0
        and lat1 != lat2
        and -180.0 <= lon1 <= 180.0
        and -180.0 <= lon2 <= 180.0
        and lon1 != lon2
    ):
        d = lon2 - lon1
        if -180.0 < d < 180.0:
            lam12 = d * _d2r
            phi12 = (lat2 - lat1) * _d2r
            if lat1 > 0.0:
                if lat1 > 45.0:
                    ang1 = (90.0 - lat1) * _d2r
                    y1 = _cos(ang1)
                    x1 = _sin(ang1)
                else:
                    ang1 = lat1 * _d2r
                    y1 = _sin(ang1)
                    x1 = _cos(ang1)
            elif lat1 < 0.0:
                abs1 = -lat1
                if abs1 > 45.0:
                    ang1 = (90.0 - abs1) * _d2r
                    y1 = -_cos(ang1)
                    x1 = _sin(ang1)
                else:
                    ang1 = abs1 * _d2r
                    y1 = -_sin(ang1)
                    x1 = _cos(ang1)
            else:
                y1 = 0.0
                x1 = 1.0

            if lat2 > 0.0:
                if lat2 > 45.0:
                    ang2 = (90.0 - lat2) * _d2r
                    y2 = _cos(ang2)
                    x2 = _sin(ang2)
                else:
                    ang2 = lat2 * _d2r
                    y2 = _sin(ang2)
                    x2 = _cos(ang2)
            elif lat2 < 0.0:
                abs2 = -lat2
                if abs2 > 45.0:
                    ang2 = (90.0 - abs2) * _d2r
                    y2 = -_cos(ang2)
                    x2 = _sin(ang2)
                else:
                    ang2 = abs2 * _d2r
                    y2 = -_sin(ang2)
                    x2 = _cos(ang2)
            else:
                y2 = 0.0
                x2 = 1.0

            cos2_1 = (x1 - y1) * (x1 + y1)
            cos2_2 = (x2 - y2) * (x2 + y2)
            xy1 = x1 * y1
            xy2 = x2 * y2
            d2 = phi12 * phi12
            if -0.05 < phi12 < 0.05:
                dsinc = 1.0 - (d2 * 0.16666666666666666) * (
                    1.0 - (d2 * 0.05) * (1.0 - d2 * 0.023809523809523808)
                )
            else:
                dsinc = (y2 * x1 - y1 * x2) / phi12
            x_bar = cos2_1 + cos2_2
            dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc
            d2q_dx = (0.25 * d2) * dx
            z_bar = xy1 + xy2
            dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc

            b5_bar = _mp5 + x_bar * _mp6
            db5 = dx * _mp6
            b4_bar = _mp4m6 + x_bar * b5_bar + d2q_dx * db5
            db4 = x_bar * db5 + dx * b5_bar
            b3_bar = _mp3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
            db3 = x_bar * db4 + dx * b4_bar - db5
            b2_bar = _mp2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
            db2 = x_bar * db3 + dx * b3_bar - db4
            b1_bar = _mp1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
            db1 = x_bar * db2 + dx * b2_bar - db3
            mu12 = phi12 * (1.0 + (z_bar * db1 + dz * b1_bar))

            u1 = 2.0 * cos2_1
            b5 = u1 * _cp6 + _cp5
            b4 = u1 * b5 + _cp4m6
            b3 = u1 * b4 - b5 + _cp3
            b2 = u1 * b3 - b4 + _cp2
            b1 = u1 * b2 - b3 + _cp1
            d_eta1 = (2.0 * xy1) * b1
            d2_1 = d_eta1 * d_eta1
            xc1 = x1 * (1.0 - d2_1 * (0.5 - d2_1 * 0.041666666666666664)) - y1 * (
                d_eta1 * (1.0 - d2_1 * (0.16666666666666666 - d2_1 * 0.008333333333333333))
            )

            u2 = 2.0 * cos2_2
            b5 = u2 * _cp6 + _cp5
            b4 = u2 * b5 + _cp4m6
            b3 = u2 * b4 - b5 + _cp3
            b2 = u2 * b3 - b4 + _cp2
            b1 = u2 * b2 - b3 + _cp1
            d_eta2 = (2.0 * xy2) * b1
            d2_2 = d_eta2 * d_eta2
            xc2 = x2 * (1.0 - d2_2 * (0.5 - d2_2 * 0.041666666666666664)) - y2 * (
                d_eta2 * (1.0 - d2_2 * (0.16666666666666666 - d2_2 * 0.008333333333333333))
            )

            b5_bar = _cp5 + x_bar * _cp6
            db5 = dx * _cp6
            b4_bar = _cp4m6 + x_bar * b5_bar + d2q_dx * db5
            db4 = x_bar * db5 + dx * b5_bar
            b3_bar = _cp3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
            db3 = x_bar * db4 + dx * b4_bar - db5
            b2_bar = _cp2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
            db2 = x_bar * db3 + dx * b3_bar - db4
            b1_bar = _cp1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
            db1 = x_bar * db2 + dx * b2_bar - db3
            chi12 = phi12 * (1.0 + (z_bar * db1 + dz * b1_bar))

            psi12 = _asinh((1.0 / xc1 + 1.0 / xc2) * _tan(0.5 * chi12))
            if not (-1e-100 < phi12 < 1e-100 or psi12 == 0.0):
                q = mu12 / psi12
                return (_rq * _sqrt(lam12 * lam12 + psi12 * psi12) * (-q if q < 0.0 else q)) + 0.0

    if not (
        -90.0 <= lat1 <= 90.0 and -90.0 <= lat2 <= 90.0 and ((lon1 - lon1) + (lon2 - lon2)) == 0.0
    ):
        return _NAN

    if lat1 == lat2:
        if lon1 == lon2 or lat1 == 90.0 or lat1 == -90.0:
            return 0.0
        if -180.0 <= lon1 <= 180.0 and -180.0 <= lon2 <= 180.0:
            d = lon2 - lon1
            lam12 = d * _d2r if -180.0 < d < 180.0 else _ang_diff_slow(lon1, lon2) * _d2r
        else:
            lam12 = _ang_diff_slow(lon1, lon2) * _d2r
        abs1 = -lat1 if lat1 < 0.0 else lat1
        if abs1 > 45.0:
            ang1 = (90.0 - abs1) * _d2r
            s1_abs = _cos(ang1)
            x1 = _sin(ang1)
        else:
            ang1 = abs1 * _d2r
            s1_abs = _sin(ang1)
            x1 = _cos(ang1)
        r_par = _WGS84_A * x1 / _sqrt(1.0 - _WGS84_E2 * s1_abs * s1_abs)
        return r_par * (-lam12 if lam12 < 0.0 else lam12) + 0.0

    if lon1 == lon2:
        lam12 = 0.0
    elif -180.0 <= lon1 <= 180.0 and -180.0 <= lon2 <= 180.0:
        d = lon2 - lon1
        lam12 = d * _d2r if -180.0 < d < 180.0 else _ang_diff_slow(lon1, lon2) * _d2r
    else:
        lam12 = _ang_diff_slow(lon1, lon2) * _d2r

    phi12 = (lat2 - lat1) * _d2r

    abs1 = -lat1 if lat1 < 0.0 else lat1
    if abs1 > 45.0:
        ang1 = (90.0 - abs1) * _d2r
        s1_abs = _cos(ang1)
        x1 = _sin(ang1)
    else:
        ang1 = abs1 * _d2r
        s1_abs = _sin(ang1)
        x1 = _cos(ang1)
    y1 = _copysign(s1_abs, lat1) + 0.0

    abs2 = -lat2 if lat2 < 0.0 else lat2
    if abs2 > 45.0:
        ang2 = (90.0 - abs2) * _d2r
        s2_abs = _cos(ang2)
        x2 = _sin(ang2)
    else:
        ang2 = abs2 * _d2r
        s2_abs = _sin(ang2)
        x2 = _cos(ang2)
    y2 = _copysign(s2_abs, lat2) + 0.0

    cos2_1 = (x1 - y1) * (x1 + y1)
    cos2_2 = (x2 - y2) * (x2 + y2)
    xy1 = x1 * y1
    xy2 = x2 * y2

    d2 = phi12 * phi12
    if -0.05 < phi12 < 0.05:
        dsinc = 1.0 - (d2 * _INV6) * (1.0 - (d2 * _INV20) * (1.0 - d2 * _INV42))
    else:
        dsinc = (y2 * x1 - y1 * x2) / phi12
    x_bar = cos2_1 + cos2_2
    dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc
    d2q_dx = (0.25 * d2) * dx
    z_bar = xy1 + xy2
    dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc

    b5_bar = _mp5 + x_bar * _mp6
    db5 = dx * _mp6
    b4_bar = _mp4m6 + x_bar * b5_bar + d2q_dx * db5
    db4 = x_bar * db5 + dx * b5_bar
    b3_bar = _mp3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
    db3 = x_bar * db4 + dx * b4_bar - db5
    b2_bar = _mp2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
    db2 = x_bar * db3 + dx * b3_bar - db4
    b1_bar = _mp1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
    db1 = x_bar * db2 + dx * b2_bar - db3
    mu12 = phi12 * (1.0 + (z_bar * db1 + dz * b1_bar))

    if lam12 == 0.0 or x1 == 0.0 or x2 == 0.0:
        return (_rq * (-mu12 if mu12 < 0.0 else mu12)) + 0.0

    u1 = 2.0 * cos2_1
    b5 = u1 * _cp6 + _cp5
    b4 = u1 * b5 + _cp4m6
    b3 = u1 * b4 - b5 + _cp3
    b2 = u1 * b3 - b4 + _cp2
    b1 = u1 * b2 - b3 + _cp1
    d_eta1 = (2.0 * xy1) * b1
    d2_1 = d_eta1 * d_eta1
    xc1 = x1 * (1.0 - d2_1 * (0.5 - d2_1 * _INV24)) - y1 * (
        d_eta1 * (1.0 - d2_1 * (_INV6 - d2_1 * _INV120))
    )

    u2 = 2.0 * cos2_2
    b5 = u2 * _cp6 + _cp5
    b4 = u2 * b5 + _cp4m6
    b3 = u2 * b4 - b5 + _cp3
    b2 = u2 * b3 - b4 + _cp2
    b1 = u2 * b2 - b3 + _cp1
    d_eta2 = (2.0 * xy2) * b1
    d2_2 = d_eta2 * d_eta2
    xc2 = x2 * (1.0 - d2_2 * (0.5 - d2_2 * _INV24)) - y2 * (
        d_eta2 * (1.0 - d2_2 * (_INV6 - d2_2 * _INV120))
    )

    b5_bar = _cp5 + x_bar * _cp6
    db5 = dx * _cp6
    b4_bar = _cp4m6 + x_bar * b5_bar + d2q_dx * db5
    db4 = x_bar * db5 + dx * b5_bar
    b3_bar = _cp3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
    db3 = x_bar * db4 + dx * b4_bar - db5
    b2_bar = _cp2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
    db2 = x_bar * db3 + dx * b3_bar - db4
    b1_bar = _cp1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
    db1 = x_bar * db2 + dx * b2_bar - db3
    chi12 = phi12 * (1.0 + (z_bar * db1 + dz * b1_bar))

    psi12 = _asinh((1.0 / xc1 + 1.0 / xc2) * _tan(0.5 * chi12))
    if -1e-100 < phi12 < 1e-100 or psi12 == 0.0:
        r_par = _WGS84_A * x1 / _sqrt(1.0 - _WGS84_E2 * y1 * y1)
        return r_par * (-lam12 if lam12 < 0.0 else lam12) + 0.0
    q = mu12 / psi12
    return (_rq * _sqrt(lam12 * lam12 + psi12 * psi12) * (-q if q < 0.0 else q)) + 0.0


def rhumb_azimuth_scalar_math(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    _sin: Callable[[float], float] = math.sin,
    _cos: Callable[[float], float] = math.cos,
    _tan: Callable[[float], float] = math.tan,
    _asinh: Callable[[float], float] = math.asinh,
    _atan2: Callable[[float, float], float] = math.atan2,
    _d2r: float = _DEG2RAD,
    _r2d: float = _RAD2DEG,
    _cp1: float = _CP1,
    _cp2: float = _CP2,
    _cp3: float = _CP3,
    _cp4m6: float = _CP4_M_6,
    _cp5: float = _CP5,
    _cp6: float = _CP6,
) -> float:
    """Solve scalar WGS84 constant rhumb azimuth in `[0, 360)`, bit-identical to the inverse.

    Skips `C_MU_PHI`, `sqrt`, and `s12` entirely; zonal, meridional, and polar legs need
    zero transcendental calls. Returns `nan` on invalid domain.
    """
    if (
        -90.0 < lat1 < 90.0
        and -90.0 < lat2 < 90.0
        and lat1 != lat2
        and -180.0 <= lon1 <= 180.0
        and -180.0 <= lon2 <= 180.0
        and lon1 != lon2
    ):
        d = lon2 - lon1
        if -180.0 < d < 180.0:
            lam12 = d * _d2r
            phi12 = (lat2 - lat1) * _d2r
            if lat1 > 0.0:
                if lat1 > 45.0:
                    ang1 = (90.0 - lat1) * _d2r
                    y1 = _cos(ang1)
                    x1 = _sin(ang1)
                else:
                    ang1 = lat1 * _d2r
                    y1 = _sin(ang1)
                    x1 = _cos(ang1)
            elif lat1 < 0.0:
                abs1 = -lat1
                if abs1 > 45.0:
                    ang1 = (90.0 - abs1) * _d2r
                    y1 = -_cos(ang1)
                    x1 = _sin(ang1)
                else:
                    ang1 = abs1 * _d2r
                    y1 = -_sin(ang1)
                    x1 = _cos(ang1)
            else:
                y1 = 0.0
                x1 = 1.0

            if lat2 > 0.0:
                if lat2 > 45.0:
                    ang2 = (90.0 - lat2) * _d2r
                    y2 = _cos(ang2)
                    x2 = _sin(ang2)
                else:
                    ang2 = lat2 * _d2r
                    y2 = _sin(ang2)
                    x2 = _cos(ang2)
            elif lat2 < 0.0:
                abs2 = -lat2
                if abs2 > 45.0:
                    ang2 = (90.0 - abs2) * _d2r
                    y2 = -_cos(ang2)
                    x2 = _sin(ang2)
                else:
                    ang2 = abs2 * _d2r
                    y2 = -_sin(ang2)
                    x2 = _cos(ang2)
            else:
                y2 = 0.0
                x2 = 1.0

            cos2_1 = (x1 - y1) * (x1 + y1)
            cos2_2 = (x2 - y2) * (x2 + y2)
            xy1 = x1 * y1
            xy2 = x2 * y2
            u1 = 2.0 * cos2_1
            b5 = u1 * _cp6 + _cp5
            b4 = u1 * b5 + _cp4m6
            b3 = u1 * b4 - b5 + _cp3
            b2 = u1 * b3 - b4 + _cp2
            b1 = u1 * b2 - b3 + _cp1
            d_eta1 = (2.0 * xy1) * b1
            d2_1 = d_eta1 * d_eta1
            xc1 = x1 * (1.0 - d2_1 * (0.5 - d2_1 * 0.041666666666666664)) - y1 * (
                d_eta1 * (1.0 - d2_1 * (0.16666666666666666 - d2_1 * 0.008333333333333333))
            )

            u2 = 2.0 * cos2_2
            b5 = u2 * _cp6 + _cp5
            b4 = u2 * b5 + _cp4m6
            b3 = u2 * b4 - b5 + _cp3
            b2 = u2 * b3 - b4 + _cp2
            b1 = u2 * b2 - b3 + _cp1
            d_eta2 = (2.0 * xy2) * b1
            d2_2 = d_eta2 * d_eta2
            xc2 = x2 * (1.0 - d2_2 * (0.5 - d2_2 * 0.041666666666666664)) - y2 * (
                d_eta2 * (1.0 - d2_2 * (0.16666666666666666 - d2_2 * 0.008333333333333333))
            )

            d2 = phi12 * phi12
            if -0.05 < phi12 < 0.05:
                dsinc = 1.0 - (d2 * 0.16666666666666666) * (
                    1.0 - (d2 * 0.05) * (1.0 - d2 * 0.023809523809523808)
                )
            else:
                dsinc = (y2 * x1 - y1 * x2) / phi12
            x_bar = cos2_1 + cos2_2
            dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc
            d2q_dx = (0.25 * d2) * dx
            z_bar = xy1 + xy2
            dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc

            b5_bar = _cp5 + x_bar * _cp6
            db5 = dx * _cp6
            b4_bar = _cp4m6 + x_bar * b5_bar + d2q_dx * db5
            db4 = x_bar * db5 + dx * b5_bar
            b3_bar = _cp3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
            db3 = x_bar * db4 + dx * b4_bar - db5
            b2_bar = _cp2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
            db2 = x_bar * db3 + dx * b3_bar - db4
            b1_bar = _cp1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
            db1 = x_bar * db2 + dx * b2_bar - db3
            chi12 = phi12 * (1.0 + (z_bar * db1 + dz * b1_bar))

            psi12 = _asinh((1.0 / xc1 + 1.0 / xc2) * _tan(0.5 * chi12))
            if psi12 != 0.0:
                ay = -lam12 if lam12 < 0.0 else lam12
                ax = -psi12 if psi12 < 0.0 else psi12
                if ay > ax:
                    ang = _atan2(ax, ay) * _r2d
                    pos = (90.0 + ang) if psi12 < 0.0 else (90.0 - ang)
                else:
                    ang = _atan2(ay, ax) * _r2d
                    pos = (180.0 - ang) if psi12 < 0.0 else ang
                azi = (360.0 - pos) if lam12 < 0.0 else pos
                return 0.0 if (azi >= 360.0 or azi == 0.0) else azi

    if not (
        -90.0 <= lat1 <= 90.0 and -90.0 <= lat2 <= 90.0 and ((lon1 - lon1) + (lon2 - lon2)) == 0.0
    ):
        return _NAN

    if lon1 == lon2:
        lam12 = 0.0
    elif -180.0 <= lon1 <= 180.0 and -180.0 <= lon2 <= 180.0:
        d = lon2 - lon1
        lam12 = d * _d2r if -180.0 < d < 180.0 else _ang_diff_slow(lon1, lon2) * _d2r
    else:
        lam12 = _ang_diff_slow(lon1, lon2) * _d2r

    if lat1 == lat2:
        if lam12 > 0.0:
            return 90.0
        if lam12 < 0.0:
            return 270.0
        return 0.0

    phi12 = (lat2 - lat1) * _d2r
    if lam12 == 0.0 or lat1 == 90.0 or lat1 == -90.0 or lat2 == 90.0 or lat2 == -90.0:
        return 0.0 if phi12 > 0.0 else 180.0

    abs1 = -lat1 if lat1 < 0.0 else lat1
    if abs1 > 45.0:
        ang1 = (90.0 - abs1) * _d2r
        s1_abs = _cos(ang1)
        x1 = _sin(ang1)
    else:
        ang1 = abs1 * _d2r
        s1_abs = _sin(ang1)
        x1 = _cos(ang1)
    y1 = _copysign(s1_abs, lat1) + 0.0

    abs2 = -lat2 if lat2 < 0.0 else lat2
    if abs2 > 45.0:
        ang2 = (90.0 - abs2) * _d2r
        s2_abs = _cos(ang2)
        x2 = _sin(ang2)
    else:
        ang2 = abs2 * _d2r
        s2_abs = _sin(ang2)
        x2 = _cos(ang2)
    y2 = _copysign(s2_abs, lat2) + 0.0

    cos2_1 = (x1 - y1) * (x1 + y1)
    cos2_2 = (x2 - y2) * (x2 + y2)
    xy1 = x1 * y1
    xy2 = x2 * y2

    u1 = 2.0 * cos2_1
    b5 = u1 * _cp6 + _cp5
    b4 = u1 * b5 + _cp4m6
    b3 = u1 * b4 - b5 + _cp3
    b2 = u1 * b3 - b4 + _cp2
    b1 = u1 * b2 - b3 + _cp1
    d_eta1 = (2.0 * xy1) * b1
    d2_1 = d_eta1 * d_eta1
    xc1 = x1 * (1.0 - d2_1 * (0.5 - d2_1 * _INV24)) - y1 * (
        d_eta1 * (1.0 - d2_1 * (_INV6 - d2_1 * _INV120))
    )

    u2 = 2.0 * cos2_2
    b5 = u2 * _cp6 + _cp5
    b4 = u2 * b5 + _cp4m6
    b3 = u2 * b4 - b5 + _cp3
    b2 = u2 * b3 - b4 + _cp2
    b1 = u2 * b2 - b3 + _cp1
    d_eta2 = (2.0 * xy2) * b1
    d2_2 = d_eta2 * d_eta2
    xc2 = x2 * (1.0 - d2_2 * (0.5 - d2_2 * _INV24)) - y2 * (
        d_eta2 * (1.0 - d2_2 * (_INV6 - d2_2 * _INV120))
    )

    d2 = phi12 * phi12
    if -0.05 < phi12 < 0.05:
        dsinc = 1.0 - (d2 * _INV6) * (1.0 - (d2 * _INV20) * (1.0 - d2 * _INV42))
    else:
        dsinc = (y2 * x1 - y1 * x2) / phi12
    x_bar = cos2_1 + cos2_2
    dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc
    d2q_dx = (0.25 * d2) * dx
    z_bar = xy1 + xy2
    dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc

    b5_bar = _cp5 + x_bar * _cp6
    db5 = dx * _cp6
    b4_bar = _cp4m6 + x_bar * b5_bar + d2q_dx * db5
    db4 = x_bar * db5 + dx * b5_bar
    b3_bar = _cp3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
    db3 = x_bar * db4 + dx * b4_bar - db5
    b2_bar = _cp2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
    db2 = x_bar * db3 + dx * b3_bar - db4
    b1_bar = _cp1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
    db1 = x_bar * db2 + dx * b2_bar - db3
    chi12 = phi12 * (1.0 + (z_bar * db1 + dz * b1_bar))

    psi12 = _asinh((1.0 / xc1 + 1.0 / xc2) * _tan(0.5 * chi12))
    ay_in = lam12 + 0.0
    ax_in = psi12 + 0.0
    ay = -ay_in if ay_in < 0.0 else ay_in
    ax = -ax_in if ax_in < 0.0 else ax_in
    if ay > ax:
        ang = _atan2(ax, ay) * _r2d
        pos = (90.0 + ang) if ax_in < 0.0 else (90.0 - ang)
    else:
        ang = _atan2(ay, ax) * _r2d
        pos = (180.0 - ang) if ax_in < 0.0 else ang
    azi = -pos if ay_in < 0.0 else pos
    if azi < 0.0:
        azi += 360.0
        return 0.0 if azi >= 360.0 else azi
    return 0.0 if azi == 0.0 else azi


def rhumb_distance_tiny_1d(
    lat1: NDArray[Any], lon1: NDArray[Any], lat2: NDArray[Any], lon2: NDArray[Any]
) -> FloatArray:
    """Solve tiny 1-D (`N <= 64`) rhumb distances via pure-Python `math` loop (float64 out)."""
    n = lat1.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)
    fn = rhumb_distance_scalar_math
    if (
        lat1.flags.c_contiguous
        and lon1.flags.c_contiguous
        and lat2.flags.c_contiguous
        and lon2.flags.c_contiguous
        and lat1.flags.aligned
        and lon1.flags.aligned
        and lat2.flags.aligned
        and lon2.flags.aligned
        and lat1.dtype.isnative
        and lon1.dtype.isnative
        and lat2.dtype.isnative
        and lon2.dtype.isnative
    ):
        out = np.empty(n, dtype=np.float64)
        b_la1: Any = lat1
        b_lo1: Any = lon1
        b_la2: Any = lat2
        b_lo2: Any = lon2
        b_out: Any = out
        mv_la1: Any = memoryview(b_la1)
        mv_lo1: Any = memoryview(b_lo1)
        mv_la2: Any = memoryview(b_la2)
        mv_lo2: Any = memoryview(b_lo2)
        mv_out: Any = memoryview(b_out)
        for i in range(n):
            mv_out[i] = fn(mv_la1[i], mv_lo1[i], mv_la2[i], mv_lo2[i])
        return out
    out_list: list[float] = [
        fn(la1, lo1, la2, lo2)
        for la1, lo1, la2, lo2 in zip(
            lat1.tolist(), lon1.tolist(), lat2.tolist(), lon2.tolist(), strict=True
        )
    ]
    return np.array(out_list, dtype=np.float64)


def rhumb_azimuth_tiny_1d(
    lat1: NDArray[Any], lon1: NDArray[Any], lat2: NDArray[Any], lon2: NDArray[Any]
) -> FloatArray:
    """Solve tiny 1-D (`N <= 64`) rhumb azimuths via pure-Python `math` loop (float64 out)."""
    n = lat1.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)
    fn = rhumb_azimuth_scalar_math
    if (
        lat1.flags.c_contiguous
        and lon1.flags.c_contiguous
        and lat2.flags.c_contiguous
        and lon2.flags.c_contiguous
        and lat1.flags.aligned
        and lon1.flags.aligned
        and lat2.flags.aligned
        and lon2.flags.aligned
        and lat1.dtype.isnative
        and lon1.dtype.isnative
        and lat2.dtype.isnative
        and lon2.dtype.isnative
    ):
        out = np.empty(n, dtype=np.float64)
        b_la1: Any = lat1
        b_lo1: Any = lon1
        b_la2: Any = lat2
        b_lo2: Any = lon2
        b_out: Any = out
        mv_la1: Any = memoryview(b_la1)
        mv_lo1: Any = memoryview(b_lo1)
        mv_la2: Any = memoryview(b_la2)
        mv_lo2: Any = memoryview(b_lo2)
        mv_out: Any = memoryview(b_out)
        for i in range(n):
            mv_out[i] = fn(mv_la1[i], mv_lo1[i], mv_la2[i], mv_lo2[i])
        return out
    out_list: list[float] = [
        fn(la1, lo1, la2, lo2)
        for la1, lo1, la2, lo2 in zip(
            lat1.tolist(), lon1.tolist(), lat2.tolist(), lon2.tolist(), strict=True
        )
    ]
    return np.array(out_list, dtype=np.float64)


def rhumb_leg_lengths_scalar(lats: NDArray[Any], lons: NDArray[Any]) -> FloatArray:
    """Solve consecutive polyline rhumb leg lengths (m) with per-vertex hoisted trig.

    Each vertex's `sincosd_lat`, `C_CHI_PHI` conversion, and parallel radius are computed
    exactly once and shared by its two adjacent legs. Returns shape `(max(0, M - 1),)`
    `float64`; an invalid vertex yields `nan` on its adjacent leg(s). Each leg is
    bit-identical to `rhumb_distance_scalar_math` on the same endpoints.
    """
    la_list: list[float] = lats.tolist()
    lo_list: list[float] = lons.tolist()
    m = len(la_list)
    if m != len(lo_list):
        raise ValueError(f"lats and lons must have equal length, got {m} and {len(lo_list)}.")
    if m <= 1:
        return np.empty(0, dtype=np.float64)

    ok = [False] * m
    ys = [0.0] * m
    xs = [0.0] * m
    cos2s = [0.0] * m
    xys = [0.0] * m
    inv_xcs = [0.0] * m
    rpars = [0.0] * m
    for j, (la, lo) in enumerate(zip(la_list, lo_list, strict=True)):
        if not (-90.0 <= la <= 90.0 and (lo - lo) == 0.0):
            continue
        ok[j] = True
        abs_la = -la if la < 0.0 else la
        if abs_la > 45.0:
            ang = (90.0 - abs_la) * _DEG2RAD
            s_abs = _cos(ang)
            x = _sin(ang)
        else:
            ang = abs_la * _DEG2RAD
            s_abs = _sin(ang)
            x = _cos(ang)
        y = _copysign(s_abs, la) + 0.0
        cos2 = (x - y) * (x + y)
        xy = x * y
        u = 2.0 * cos2
        b5 = u * _CP6 + _CP5
        b4 = u * b5 + _CP4_M_6
        b3 = u * b4 - b5 + _CP3
        b2 = u * b3 - b4 + _CP2
        b1 = u * b2 - b3 + _CP1
        d_eta = (2.0 * xy) * b1
        d2e = d_eta * d_eta
        xc = x * (1.0 - d2e * (0.5 - d2e * _INV24)) - y * (
            d_eta * (1.0 - d2e * (_INV6 - d2e * _INV120))
        )
        ys[j] = y
        xs[j] = x
        cos2s[j] = cos2
        xys[j] = xy
        inv_xcs[j] = (1.0 / xc) if xc != 0.0 else _INF
        rpars[j] = _WGS84_A * x / _sqrt(1.0 - _WGS84_E2 * y * y)

    out: list[float] = [0.0] * (m - 1)
    for i in range(m - 1):
        if not (ok[i] and ok[i + 1]):
            out[i] = _NAN
            continue
        la1 = la_list[i]
        lo1 = lo_list[i]
        la2 = la_list[i + 1]
        lo2 = lo_list[i + 1]
        x1 = xs[i]
        x2 = xs[i + 1]

        if la1 == la2:
            if lo1 == lo2 or x1 == 0.0:
                continue
            if -180.0 <= lo1 <= 180.0 and -180.0 <= lo2 <= 180.0:
                d = lo2 - lo1
                lam12 = d * _DEG2RAD if -180.0 < d < 180.0 else _ang_diff_slow(lo1, lo2) * _DEG2RAD
            else:
                lam12 = _ang_diff_slow(lo1, lo2) * _DEG2RAD
            out[i] = rpars[i] * (-lam12 if lam12 < 0.0 else lam12) + 0.0
            continue

        if lo1 == lo2:
            lam12 = 0.0
        elif -180.0 <= lo1 <= 180.0 and -180.0 <= lo2 <= 180.0:
            d = lo2 - lo1
            lam12 = d * _DEG2RAD if -180.0 < d < 180.0 else _ang_diff_slow(lo1, lo2) * _DEG2RAD
        else:
            lam12 = _ang_diff_slow(lo1, lo2) * _DEG2RAD

        phi12 = (la2 - la1) * _DEG2RAD
        y1 = ys[i]
        y2 = ys[i + 1]
        d2 = phi12 * phi12
        if -0.05 < phi12 < 0.05:
            dsinc = 1.0 - (d2 * _INV6) * (1.0 - (d2 * _INV20) * (1.0 - d2 * _INV42))
        else:
            dsinc = (y2 * x1 - y1 * x2) / phi12
        x_bar = cos2s[i] + cos2s[i + 1]
        dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc
        d2q_dx = (0.25 * d2) * dx
        z_bar = xys[i] + xys[i + 1]
        dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc

        b5_bar = _MP5 + x_bar * _MP6
        db5 = dx * _MP6
        b4_bar = _MP4_M_6 + x_bar * b5_bar + d2q_dx * db5
        db4 = x_bar * db5 + dx * b5_bar
        b3_bar = _MP3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
        db3 = x_bar * db4 + dx * b4_bar - db5
        b2_bar = _MP2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
        db2 = x_bar * db3 + dx * b3_bar - db4
        b1_bar = _MP1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
        db1 = x_bar * db2 + dx * b2_bar - db3
        mu12 = phi12 * (1.0 + (z_bar * db1 + dz * b1_bar))

        if lam12 == 0.0 or x1 == 0.0 or x2 == 0.0:
            out[i] = (_WGS84_RQ * (-mu12 if mu12 < 0.0 else mu12)) + 0.0
            continue

        b5_bar = _CP5 + x_bar * _CP6
        db5 = dx * _CP6
        b4_bar = _CP4_M_6 + x_bar * b5_bar + d2q_dx * db5
        db4 = x_bar * db5 + dx * b5_bar
        b3_bar = _CP3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
        db3 = x_bar * db4 + dx * b4_bar - db5
        b2_bar = _CP2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
        db2 = x_bar * db3 + dx * b3_bar - db4
        b1_bar = _CP1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
        db1 = x_bar * db2 + dx * b2_bar - db3
        chi12 = phi12 * (1.0 + (z_bar * db1 + dz * b1_bar))

        psi12 = _asinh((inv_xcs[i] + inv_xcs[i + 1]) * _tan(0.5 * chi12))
        if -1e-100 < phi12 < 1e-100 or psi12 == 0.0:
            out[i] = rpars[i] * (-lam12 if lam12 < 0.0 else lam12) + 0.0
        else:
            q = mu12 / psi12
            out[i] = (
                _WGS84_RQ * _sqrt(lam12 * lam12 + psi12 * psi12) * (-q if q < 0.0 else q)
            ) + 0.0

    return np.array(out, dtype=np.float64)


__all__ = [
    "rhumb_azimuth_scalar_math",
    "rhumb_azimuth_tiny_1d",
    "rhumb_direct_scalar_math",
    "rhumb_direct_tiny_1_to_k",
    "rhumb_direct_tiny_1d",
    "rhumb_distance_scalar_math",
    "rhumb_distance_tiny_1d",
    "rhumb_inverse_scalar_math",
    "rhumb_inverse_tiny_1_to_k",
    "rhumb_inverse_tiny_1d",
    "rhumb_inverse_tiny_k_to_1",
    "rhumb_leg_lengths_scalar",
]
