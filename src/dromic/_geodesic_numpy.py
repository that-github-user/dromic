"""Pure-Python and vectorized NumPy Karney (2013) order-6 geodesic solver (zero `pyproj`).

The inverse problem for `0 < f <= 1/290`, WGS84 included, is solved without iteration by
`dromic._inverse_samples`. Karney's method remains for all other flattenings.

Upstream provenance and license:
- Ported from GeographicLib v2.4 `src/Geodesic.cpp` / `src/geodesic.c` / `src/PolygonArea.cpp`
  (MIT License, Copyright (c) 2008-2024 Charles Karney) and `dromic-core` Rust kernels.
- Algorithm published in C. F. F. Karney, "Algorithms for geodesics,"
  Journal of Geodesy 87(1), 43-55 (2013), DOI 10.1007/s00190-012-0578-z.

Provides:
- Exact scalar `math` kernels for WGS84 and arbitrary ellipsoids (`|f| <= 0.01`, plus an
  exact Clenshaw-free spherical `f == 0` fast path).
- Packed 36-float64 `GeodesicLine` state (layout-compatible with `dromic-core` `GEOD_LINE_LEN`)
  with scalar, vectorized array, and uniform sampling evaluators.
- 106-bit Dekker/Shewchuk compensated `geodesic_polygon_area_perimeter_numpy` (+ custom
  ellipsoid variant).
- Vectorized L2-tiled (`TILE = 16_384`) NumPy batch kernels (`inverse`, `direct`, `distance`,
  `azimuth`, `cdist`, `pdist` with 0-ULP symmetry, `leg_lengths`, `path_length`, `intermediate`)
  supporting `out=` and GIL-free multi-threading via `dromic._pool.run_in_pool` with strict
  `0-ULP` `1T == MT` parity.

Accuracy: `<= 15 nanometers` max distance error vs `pyproj.Geod` globally (short, equatorial,
polar, meridian, and near-antipodal regimes across oblate, spherical, and prolate ellipsoids).
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from dromic._constants import WGS84_A, WGS84_F
from dromic._inverse_samples import (
    AZIMUTH_SLOPES,
    FLOAT,
    LENGTH_SLOPES,
    InverseSeries,
    Wanted,
    azimuth_slopes,
    inverse_series,
    length_slopes,
    point,
    solve_arrays,
    solve_scalar,
)
from dromic._math import (
    _as_float64_masked_safe,
    _rem360_ieee_noerr,
    broadcast_float64,
    wrap360_scalar,
    wrap_lon180_scalar,
)
from dromic._pool import run_in_pool
from dromic._types import ArrayLike, FloatArray

_BoolArray = NDArray[np.bool_]

# ---------------------------------------------------------------------------
# Scalar stdlib bindings & Karney (2013) tolerances / masks
# ---------------------------------------------------------------------------

_PI: float = math.pi
_DEG2RAD: float = math.pi / 180.0
_RAD2DEG: float = 180.0 / math.pi
_NAN: float = math.nan
_F_MAX: float = 0.01
_FLOAT64_DTYPE: np.dtype[np.float64] = np.dtype(np.float64)
_NDARRAY = np.ndarray

_sin = math.sin
_cos = math.cos
_atan = math.atan
_atan2 = math.atan2
_atanh = math.atanh
_sqrt = math.sqrt
_cbrt = math.cbrt
_hypot = math.hypot
_copysign = math.copysign
_remainder = math.remainder
_isfinite = math.isfinite
_isnan = math.isnan

_TINY: float = math.sqrt(float(np.finfo(np.float64).tiny))
_TOL0: float = float(np.finfo(np.float64).eps)
_TOL1: float = 200.0 * _TOL0
_TOL2: float = math.sqrt(_TOL0)
_TOLB: float = _TOL0 * _TOL2
_XTHRESH: float = 1000.0 * _TOL2
_MAXIT1: int = 20
_MAXIT2: int = _MAXIT1 + 53 + 10

OUT_DISTANCE: int = 1 << 0
OUT_AZIMUTH: int = 1 << 1
OUT_REDUCEDLENGTH: int = 1 << 2
OUT_GEODESICSCALE: int = 1 << 3
OUT_AREA: int = 1 << 4
OUT_ALL: int = OUT_DISTANCE | OUT_AZIMUTH | OUT_REDUCEDLENGTH | OUT_GEODESICSCALE | OUT_AREA

GEOD_LINE_LEN: int = 36
_TILE: int = 16_384
_MIN_THREAD_WORK_ITEMS: int = 16_384
_PDIST_STREAM_THRESHOLD: int = 256
_MAX_VEC_NEWTON_IT: int = 10
_MIN_VECTOR_EDGES: int = 32

# ---------------------------------------------------------------------------
# Karney (2013) order-6 exact rational polynomial tables (matching dromic-core)
# ---------------------------------------------------------------------------

_A1M1_COEFFS: tuple[float, float, float] = (1.0 / 4.0, 1.0 / 64.0, 1.0 / 256.0)
_A2M1_COEFFS: tuple[float, float, float] = (-3.0 / 4.0, -7.0 / 64.0, -11.0 / 256.0)

_C1_COEFFS: tuple[tuple[float, ...], ...] = (
    (-1.0 / 2.0, 3.0 / 16.0, -1.0 / 32.0),
    (-1.0 / 16.0, 1.0 / 32.0, -9.0 / 2048.0),
    (-1.0 / 48.0, 3.0 / 256.0),
    (-5.0 / 512.0, 3.0 / 512.0),
    (-7.0 / 1280.0,),
    (-7.0 / 2048.0,),
)

_C1P_COEFFS: tuple[tuple[float, ...], ...] = (
    (1.0 / 2.0, -9.0 / 32.0, 205.0 / 1536.0),
    (5.0 / 16.0, -37.0 / 96.0, 1335.0 / 4096.0),
    (29.0 / 96.0, -75.0 / 128.0),
    (539.0 / 1536.0, -2391.0 / 2560.0),
    (3467.0 / 7680.0,),
    (38081.0 / 61440.0,),
)

_C2_COEFFS: tuple[tuple[float, ...], ...] = (
    (1.0 / 2.0, 1.0 / 16.0, 1.0 / 32.0),
    (3.0 / 16.0, 1.0 / 32.0, 35.0 / 2048.0),
    (5.0 / 48.0, 5.0 / 256.0),
    (35.0 / 512.0, 7.0 / 512.0),
    (63.0 / 1280.0,),
    (77.0 / 2048.0,),
)

_A3_EXACT_RAT: tuple[tuple[tuple[int, int], ...], ...] = (
    ((1, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)),
    ((-1, 2), (1, 2), (0, 1), (0, 1), (0, 1)),
    ((-1, 4), (-1, 8), (3, 8), (0, 1)),
    ((-1, 16), (-3, 16), (-1, 16)),
    ((-3, 64), (-1, 32)),
    ((-3, 128),),
)

_C3_EXACT_RAT: tuple[tuple[tuple[tuple[int, int], ...], ...], ...] = (
    (
        ((1, 4), (-1, 4), (0, 1), (0, 1), (0, 1)),
        ((1, 8), (0, 1), (-1, 8), (0, 1)),
        ((3, 64), (3, 64), (-1, 64)),
        ((5, 128), (1, 64)),
        ((3, 128),),
    ),
    (
        ((1, 16), (-3, 32), (1, 32), (0, 1)),
        ((3, 64), (-1, 32), (-3, 64)),
        ((3, 128), (1, 128)),
        ((5, 256),),
    ),
    (
        ((5, 192), (-3, 64), (5, 192)),
        ((3, 128), (-5, 192)),
        ((7, 512),),
    ),
    (
        ((7, 512), (-7, 256)),
        ((7, 512),),
    ),
    (((21, 2560),),),
)

_C4_EXACT_RAT: tuple[tuple[tuple[tuple[int, int], ...], ...], ...] = (
    (
        ((2, 3), (-4, 15), (8, 105), (4, 315), (16, 3465), (20, 9009)),
        ((-1, 5), (16, 35), (-32, 105), (16, 385), (64, 15015)),
        ((-2, 105), (-32, 315), (1088, 3465), (-1184, 5005)),
        ((11, 315), (-368, 3465), (-32, 6435)),
        ((4, 1155), (1088, 45045)),
        ((97, 15015),),
    ),
    (
        ((1, 45), (-16, 315), (32, 945), (-16, 3465), (-64, 135135)),
        ((-2, 105), (64, 945), (-128, 1485), (1984, 45045)),
        ((-1, 105), (16, 2079), (5792, 135135)),
        ((4, 1155), (-2944, 135135)),
        ((1, 9009),),
    ),
    (
        ((4, 525), (-32, 1575), (64, 3465), (-32, 5005)),
        ((-8, 1575), (128, 5775), (-256, 6825)),
        ((-8, 1925), (1856, 225225)),
        ((8, 10725),),
    ),
    (
        ((8, 2205), (-256, 24255), (512, 45045)),
        ((-16, 8085), (1024, 105105)),
        ((-136, 63063),),
    ),
    (
        ((64, 31185), (-512, 81081)),
        ((-128, 135135),),
    ),
    (((128, 99099),),),
)


def _eval_rat_poly(pairs: tuple[tuple[int, int], ...], x: float) -> float:
    acc = 0.0
    for num, den in reversed(pairs):
        acc = acc * x + (float(num) / float(den))
    return acc


def _compute_a3x(n: float) -> tuple[float, float, float, float, float, float]:
    vals = [_eval_rat_poly(row, n) for row in _A3_EXACT_RAT]
    return (vals[0], vals[1], vals[2], vals[3], vals[4], vals[5])


def _compute_c3x(n: float) -> tuple[float, ...]:
    out: list[float] = []
    for row in _C3_EXACT_RAT:
        for poly in row:
            out.append(_eval_rat_poly(poly, n))
    return tuple(out)


def _compute_c4x(n: float) -> tuple[float, ...]:
    out: list[float] = []
    for row in _C4_EXACT_RAT:
        for poly in row:
            out.append(_eval_rat_poly(poly, n))
    return tuple(out)


class GeodesicEllipsoidParams(NamedTuple):
    """Precomputed ellipsoid parameters for Karney (2013) order-6 geodesics."""

    a: float
    f: float
    f1: float
    e2: float
    ep2: float
    n: float
    b: float
    c2: float
    etol2: float
    is_sphere: bool
    a3x: tuple[float, float, float, float, float, float]
    c3x: tuple[float, ...]
    c4x: tuple[float, ...]
    inverse: InverseSeries | None = None
    """Constants of the inverse problem without iteration, for `0 < f <= 1/290`."""


@lru_cache(maxsize=64)
def make_geodesic_ellipsoid_params(a: float, f: float) -> GeodesicEllipsoidParams:
    """Validate `(a, f)` and construct cached Karney (2013) ellipsoid parameters."""
    a_f = float(a)
    f_f = float(f)
    if not (_isfinite(a_f) and a_f > 0.0):
        raise ValueError(f"Equatorial radius a must be finite and > 0, got {a!r}.")
    if not (_isfinite(f_f) and abs(f_f) <= _F_MAX):
        raise ValueError(f"Flattening f must satisfy |f| <= {_F_MAX}, got {f!r}.")
    if f_f == 0.0:
        f_f = 0.0
    f1 = 1.0 - f_f
    e2 = f_f * (2.0 - f_f)
    ep2 = e2 / (f1 * f1)
    n = f_f / (2.0 - f_f)
    b = a_f * f1
    is_sphere = f_f == 0.0
    if is_sphere:
        c2 = a_f * a_f
        a3x: tuple[float, float, float, float, float, float] = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        c3x: tuple[float, ...] = (0.0,) * 15
        c4x: tuple[float, ...] = (0.0,) * 21
    else:
        if f_f > 0.0:
            es = _sqrt(e2)
            e_term = _atanh(es) / es
        else:
            es = _sqrt(-e2)
            e_term = _atan(es) / es
        c2 = 0.5 * (a_f * a_f + b * b * e_term)
        a3x = _compute_a3x(n)
        c3x = _compute_c3x(n)
        c4x = _compute_c4x(n)
    f_max = max(abs(f_f), 0.001)
    min_term = min(1.0 - 0.5 * f_f, 1.0)
    etol2 = 0.1 * _TOL2 / _sqrt(f_max * min_term * 0.5)
    return GeodesicEllipsoidParams(
        a=a_f,
        f=f_f,
        f1=f1,
        e2=e2,
        ep2=ep2,
        n=n,
        b=b,
        c2=c2,
        etol2=etol2,
        is_sphere=is_sphere,
        a3x=a3x,
        c3x=c3x,
        c4x=c4x,
        inverse=None if is_sphere else inverse_series(a_f, f_f),
    )


WGS84_GEOD_PARAMS: GeodesicEllipsoidParams = make_geodesic_ellipsoid_params(WGS84_A, WGS84_F)


# ---------------------------------------------------------------------------
# Scalar Karney (2013) primitives
# ---------------------------------------------------------------------------


def _two_sum(a: float, b: float) -> tuple[float, float]:
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


def _ang_normalize(x: float) -> float:
    r = x if -180.0 <= x <= 180.0 else _remainder(x, 360.0)
    return 180.0 if r == -180.0 else r


def _ang_diff_geod(x: float, y: float) -> tuple[float, float]:
    s, t = _two_sum(_ang_normalize(-x), _ang_normalize(y))
    d = _ang_normalize(s)
    return _two_sum(-180.0 if (d == 180.0 and t > 0.0) else d, t)


def _ang_round(x: float) -> float:
    z = 1.0 / 16.0
    y = -x if x < 0.0 else x
    if y < z:
        y = z - (z - y)
    return _copysign(y, x)


def _sincosdx(x: float) -> tuple[float, float]:
    """Exact quadrant-reduced `(sin(x deg), cos(x deg))` preserving `sin(-0.0) == -0.0`."""
    r360 = x if -180.0 <= x <= 180.0 else _remainder(x, 360.0)
    if -45.0 <= r360 <= 45.0:
        rad = r360 * _DEG2RAD
        sinx, cosx = _sin(rad), _cos(rad)
    elif 45.0 < r360 <= 135.0:
        rad = (r360 - 90.0) * _DEG2RAD
        sinx, cosx = _cos(rad), -_sin(rad)
    elif -135.0 <= r360 < -45.0:
        rad = (r360 + 90.0) * _DEG2RAD
        sinx, cosx = -_cos(rad), _sin(rad)
    elif r360 > 135.0:
        rad = (r360 - 180.0) * _DEG2RAD
        sinx, cosx = -_sin(rad), -_cos(rad)
    else:
        rad = (r360 + 180.0) * _DEG2RAD
        sinx, cosx = -_sin(rad), -_cos(rad)
    if x != 0.0:
        sinx += 0.0
        cosx += 0.0
    return sinx, cosx


def _atan2dx(y: float, x: float) -> float:
    """Octant-reduced `atan2(y, x)` in degrees in `(-180, 180]` matching `atan2dx`."""
    q = 0
    if abs(y) > abs(x):
        x, y = y, x
        q = 2
    if x < 0.0:
        x = -x
        q += 1
    ang = _atan2(y, x) * _RAD2DEG
    if q == 1:
        return (180.0 if y >= 0.0 else -180.0) - ang
    if q == 2:
        return 90.0 - ang
    if q == 3:
        return -90.0 + ang
    return ang


def _norm2(x: float, y: float) -> tuple[float, float]:
    r = _hypot(x, y)
    return x / r, y / r


def _azi_to_dromic(az: float) -> float:
    if az < 0.0:
        az += 360.0
        if az >= 360.0:
            return 0.0
    elif az == 0.0:
        return 0.0
    return az


def _lon_to_dromic(lon: float) -> float:
    if lon >= 180.0:
        return -180.0
    return 0.0 if lon == 0.0 else lon


def _a1m1f(eps: float) -> float:
    eps2 = eps * eps
    t = eps2 * ((_A1M1_COEFFS[2] * eps2 + _A1M1_COEFFS[1]) * eps2 + _A1M1_COEFFS[0])
    return (t + eps) / (1.0 - eps)


def _a2m1f(eps: float) -> float:
    eps2 = eps * eps
    t = eps2 * ((_A2M1_COEFFS[2] * eps2 + _A2M1_COEFFS[1]) * eps2 + _A2M1_COEFFS[0])
    return (t - eps) / (1.0 + eps)


def _c1f(eps: float) -> tuple[float, float, float, float, float, float]:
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


def _c1pf(eps: float) -> tuple[float, float, float, float, float, float]:
    e2 = eps * eps
    e3 = e2 * eps
    e4 = e2 * e2
    e5 = e4 * eps
    e6 = e4 * e2
    return (
        eps * (((205.0 / 1536.0) * e2 - 9.0 / 32.0) * e2 + 0.5),
        e2 * (((1335.0 / 4096.0) * e2 - 37.0 / 96.0) * e2 + 5.0 / 16.0),
        e3 * ((-75.0 / 128.0) * e2 + 29.0 / 96.0),
        e4 * ((-2391.0 / 2560.0) * e2 + 539.0 / 1536.0),
        e5 * (3467.0 / 7680.0),
        e6 * (38081.0 / 61440.0),
    )


def _c2f(eps: float) -> tuple[float, float, float, float, float, float]:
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


def _a3f(a3x: tuple[float, float, float, float, float, float], eps: float) -> float:
    return ((((a3x[5] * eps + a3x[4]) * eps + a3x[3]) * eps + a3x[2]) * eps + a3x[1]) * eps + a3x[0]


def _c3f(c3x: tuple[float, ...], eps: float) -> tuple[float, float, float, float, float]:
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


def _c4f(c4x: tuple[float, ...], eps: float) -> tuple[float, float, float, float, float, float]:
    e2 = eps * eps
    e3 = e2 * eps
    e4 = e2 * e2
    e5 = e4 * eps
    return (
        (((((c4x[5] * eps + c4x[4]) * eps + c4x[3]) * eps + c4x[2]) * eps + c4x[1]) * eps + c4x[0]),
        eps * ((((c4x[10] * eps + c4x[9]) * eps + c4x[8]) * eps + c4x[7]) * eps + c4x[6]),
        e2 * (((c4x[14] * eps + c4x[13]) * eps + c4x[12]) * eps + c4x[11]),
        e3 * ((c4x[17] * eps + c4x[16]) * eps + c4x[15]),
        e4 * (c4x[19] * eps + c4x[18]),
        e5 * c4x[20],
    )


def _sin_cos_series_sin6(
    sinx: float, cosx: float, c: tuple[float, float, float, float, float, float]
) -> float:
    ar = 2.0 * (cosx - sinx) * (cosx + sinx)
    b5 = ar * c[5] + c[4]
    b4 = ar * b5 - c[5] + c[3]
    b3 = ar * b4 - b5 + c[2]
    b2 = ar * b3 - b4 + c[1]
    b1 = ar * b2 - b3 + c[0]
    return 2.0 * sinx * cosx * b1


def _sin_cos_series_sin5(
    sinx: float, cosx: float, c: tuple[float, float, float, float, float]
) -> float:
    ar = 2.0 * (cosx - sinx) * (cosx + sinx)
    b4 = ar * c[4] + c[3]
    b3 = ar * b4 - c[4] + c[2]
    b2 = ar * b3 - b4 + c[1]
    b1 = ar * b2 - b3 + c[0]
    return 2.0 * sinx * cosx * b1


def _sin_cos_series_cos6(
    sinx: float, cosx: float, c: tuple[float, float, float, float, float, float]
) -> float:
    ar = 2.0 * (cosx - sinx) * (cosx + sinx)
    b4 = ar * c[5] + c[4]
    b3 = ar * b4 - c[5] + c[3]
    b2 = ar * b3 - b4 + c[2]
    b1 = ar * b2 - b3 + c[1]
    b0 = ar * b1 - b2 + c[0]
    return cosx * (b0 - b1)


def _astroid(x: float, y: float) -> float:
    p = x * x
    q = y * y
    r = (p + q - 1.0) / 6.0
    if not (q == 0.0 and r <= 0.0):
        s = p * q * 0.25
        r2 = r * r
        r3 = r * r2
        disc = s * (s + 2.0 * r3)
        u = r
        if disc >= 0.0:
            t3 = s + r3
            t3 += -_sqrt(disc) if t3 < 0.0 else _sqrt(disc)
            t = _cbrt(t3)
            u += t + (r2 / t if t != 0.0 else 0.0)
        else:
            ang = _atan2(_sqrt(-disc), -(s + r3))
            u += 2.0 * r * _cos(ang / 3.0)
        v = _sqrt(u * u + q)
        uv = q / (v - u) if u < 0.0 else u + v
        w = (uv - q) / (2.0 * v)
        return uv / (_sqrt(uv + w * w) + w)
    return 0.0


def _lengths_scalar(
    ell: GeodesicEllipsoidParams,
    eps: float,
    sig12: float,
    ssig1: float,
    csig1: float,
    dn1: float,
    ssig2: float,
    csig2: float,
    dn2: float,
    cbet1: float,
    cbet2: float,
    outmask: int,
) -> tuple[float, float, float, float, float]:
    need_dist = (outmask & OUT_DISTANCE) != 0
    need_redl = (outmask & OUT_REDUCEDLENGTH) != 0
    need_scale = (outmask & OUT_GEODESICSCALE) != 0

    s12b = 0.0
    m12b = 0.0
    m0x = 0.0
    big_m12 = 0.0
    big_m21 = 0.0
    j12 = 0.0
    a1 = 0.0
    ab1 = 0.0

    if need_dist or need_redl or need_scale:
        a1 = _a1m1f(eps)
        c1 = _c1f(eps)
        b1 = _sin_cos_series_sin6(ssig2, csig2, c1) - _sin_cos_series_sin6(ssig1, csig1, c1)
        ab1 = (1.0 + a1) * b1
        if need_redl or need_scale:
            a2 = _a2m1f(eps)
            c2 = _c2f(eps)
            b2 = _sin_cos_series_sin6(ssig2, csig2, c2) - _sin_cos_series_sin6(ssig1, csig1, c2)
            ab2 = (1.0 + a2) * b2
            m0x = a1 - a2
            j12 = m0x * sig12 + (ab1 - ab2)
    if need_dist:
        s12b = (1.0 + a1) * sig12 + ab1
    if need_redl:
        m12b = dn2 * (csig1 * ssig2) - dn1 * (ssig1 * csig2) - csig1 * csig2 * j12
    if need_scale:
        csig12 = csig1 * csig2 + ssig1 * ssig2
        t = ell.ep2 * (cbet1 - cbet2) * (cbet1 + cbet2) / (dn1 + dn2)
        big_m12 = csig12 + (t * ssig2 - csig2 * j12) * ssig1 / dn1
        big_m21 = csig12 - (t * ssig1 - csig1 * j12) * ssig2 / dn2
    return s12b, m12b, m0x, big_m12, big_m21


def _inverse_start_scalar(
    ell: GeodesicEllipsoidParams,
    sbet1: float,
    cbet1: float,
    dn1: float,
    sbet2: float,
    cbet2: float,
    dn2: float,
    lam12: float,
    slam12: float,
    clam12: float,
) -> tuple[float, float, float, float, float, float]:
    sig12 = -1.0
    sbet12 = sbet2 * cbet1 - cbet2 * sbet1
    cbet12 = cbet2 * cbet1 + sbet2 * sbet1
    sbet12a = sbet2 * cbet1 + cbet2 * sbet1
    shortline = cbet12 >= 0.0 and sbet12 < 0.5 and cbet2 * lam12 < 0.5
    dnm = 1.0

    if shortline:
        sbetm2 = (sbet1 + sbet2) * (sbet1 + sbet2)
        sbetm2 /= sbetm2 + (cbet1 + cbet2) * (cbet1 + cbet2)
        dnm = _sqrt(1.0 + ell.ep2 * sbetm2)
        omg12 = lam12 / (ell.f1 * dnm)
        somg12 = _sin(omg12)
        comg12 = _cos(omg12)
    else:
        somg12 = slam12
        comg12 = clam12

    salp1 = cbet2 * somg12
    if comg12 >= 0.0:
        calp1 = sbet12 + cbet2 * sbet1 * (somg12 * somg12) / (1.0 + comg12)
    else:
        calp1 = sbet12a - cbet2 * sbet1 * (somg12 * somg12) / (1.0 - comg12)
    ssig12 = _hypot(salp1, calp1)
    csig12 = sbet1 * sbet2 + cbet1 * cbet2 * comg12
    salp2 = 0.0
    calp2 = 0.0

    if shortline and ssig12 < ell.etol2:
        salp2 = cbet1 * somg12
        calp2 = sbet12 - cbet1 * sbet2 * (
            (somg12 * somg12) / (1.0 + comg12) if comg12 >= 0.0 else (1.0 - comg12)
        )
        salp2, calp2 = _norm2(salp2, calp2)
        sig12 = _atan2(ssig12, csig12)
    elif abs(ell.n) > 0.1 or csig12 >= 0.0 or ssig12 >= 6.0 * abs(ell.n) * _PI * cbet1 * cbet1:
        pass
    else:
        lam12x = _atan2(-slam12, -clam12)
        if ell.f >= 0.0:
            k2 = sbet1 * sbet1 * ell.ep2
            eps = k2 / (2.0 * (1.0 + _sqrt(1.0 + k2)) + k2)
            lamscale = ell.f * cbet1 * _a3f(ell.a3x, eps) * _PI
            betscale = lamscale * cbet1
            x = lam12x / lamscale
            y = sbet12a / betscale
        else:
            cbet12a = cbet2 * cbet1 - sbet2 * sbet1
            bet12a = _atan2(sbet12a, cbet12a)
            _, m12b, m0, _, _ = _lengths_scalar(
                ell,
                ell.n,
                _PI + bet12a,
                sbet1,
                -cbet1,
                dn1,
                sbet2,
                cbet2,
                dn2,
                cbet1,
                cbet2,
                OUT_REDUCEDLENGTH,
            )
            x_val = -1.0 + m12b / (cbet1 * cbet2 * m0 * _PI)
            betscale = sbet12a / x_val if x_val < -0.01 else -ell.f * cbet1 * cbet1 * _PI
            lamscale = betscale / cbet1
            y = lam12x / lamscale
            x = x_val

        if y > -_TOL1 and x > -1.0 - _XTHRESH:
            if ell.f >= 0.0:
                salp1 = min(-x, 1.0)
                calp1 = -_sqrt(1.0 - salp1 * salp1)
            else:
                calp1 = max(x, 0.0 if x > -_TOL1 else -1.0)
                salp1 = _sqrt(1.0 - calp1 * calp1)
        else:
            k = _astroid(x, y)
            omg12a = lamscale * (-x * k / (1.0 + k) if ell.f >= 0.0 else -y * (1.0 + k) / k)
            somg12 = _sin(omg12a)
            comg12 = -_cos(omg12a)
            salp1 = cbet2 * somg12
            calp1 = sbet12a - cbet2 * sbet1 * (somg12 * somg12) / (1.0 - comg12)

    if salp1 > 0.0 or _isnan(salp1):
        salp1, calp1 = _norm2(salp1, calp1)
    else:
        salp1 = 1.0
        calp1 = 0.0
    return sig12, salp1, calp1, salp2, calp2, dnm


def _lambda12_scalar(
    ell: GeodesicEllipsoidParams,
    sbet1: float,
    cbet1: float,
    dn1: float,
    sbet2: float,
    cbet2: float,
    dn2: float,
    salp1: float,
    calp1: float,
    slam120: float,
    clam120: float,
    diffp: bool,
) -> tuple[float, float, float, float, float, float, float, float, float, float, float]:
    if sbet1 == 0.0 and calp1 == 0.0:
        calp1 = -_TINY
    salp0 = salp1 * cbet1
    calp0 = _hypot(calp1, salp1 * sbet1)

    ssig1, csig1 = _norm2(sbet1, calp1 * cbet1)
    somg1 = salp0 * sbet1
    comg1 = calp1 * cbet1

    salp2 = salp0 / cbet2 if cbet2 != cbet1 else salp1
    if cbet2 != cbet1 or abs(sbet2) != -sbet1:
        if cbet1 < -sbet1:
            diff = (cbet2 - cbet1) * (cbet1 + cbet2)
        else:
            diff = (sbet1 - sbet2) * (sbet1 + sbet2)
        calp2 = _sqrt(max((calp1 * cbet1) * (calp1 * cbet1) + diff, 0.0)) / cbet2
    else:
        calp2 = abs(calp1)

    ssig2, csig2 = _norm2(sbet2, calp2 * cbet2)
    somg2 = salp0 * sbet2
    comg2 = calp2 * cbet2

    ssig12_p = csig1 * ssig2 - ssig1 * csig2
    sig12 = _atan2(ssig12_p if ssig12_p > 0.0 else 0.0, csig1 * csig2 + ssig1 * ssig2)

    somg12_p = comg1 * somg2 - somg1 * comg2
    somg12 = somg12_p if somg12_p > 0.0 else 0.0
    comg12 = comg1 * comg2 + somg1 * somg2
    eta = _atan2(
        somg12 * clam120 - comg12 * slam120,
        comg12 * clam120 + somg12 * slam120,
    )

    k2 = calp0 * calp0 * ell.ep2
    eps = k2 / (2.0 * (1.0 + _sqrt(1.0 + k2)) + k2)
    c3 = _c3f(ell.c3x, eps)
    b312 = _sin_cos_series_sin5(ssig2, csig2, c3) - _sin_cos_series_sin5(ssig1, csig1, c3)
    domg12 = -ell.f * _a3f(ell.a3x, eps) * salp0 * (sig12 + b312)
    lam12 = eta + domg12

    if diffp:
        if calp2 == 0.0:
            dlam12 = -2.0 * ell.f1 * dn1 / sbet1
        else:
            _, m12b, _, _, _ = _lengths_scalar(
                ell,
                eps,
                sig12,
                ssig1,
                csig1,
                dn1,
                ssig2,
                csig2,
                dn2,
                cbet1,
                cbet2,
                OUT_REDUCEDLENGTH,
            )
            dlam12 = m12b * ell.f1 / (calp2 * cbet2)
            if not _isfinite(dlam12):
                dlam12 = 0.0
    else:
        dlam12 = 0.0

    return lam12, salp2, calp2, sig12, ssig1, csig1, ssig2, csig2, eps, domg12, dlam12


class _GenInverseResult(NamedTuple):
    s12: float
    azi1: float
    azi2: float
    big_s12: float
    salp1: float
    calp1: float
    a12: float = 0.0
    m12: float = 0.0
    big_m12: float = 0.0
    big_m21: float = 0.0


_GEN_INV_NAN = _GenInverseResult(_NAN, _NAN, _NAN, _NAN, _NAN, _NAN, _NAN, _NAN, _NAN, _NAN)


def _gen_inverse_sphere_scalar(
    ell: GeodesicEllipsoidParams,
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    outmask: int,
) -> _GenInverseResult:
    lon12_raw, lon12s_raw = _ang_diff_geod(lon1, lon2)
    lonsign = -1.0 if _copysign(1.0, lon12_raw) < 0.0 else 1.0
    lon12 = lonsign * _ang_round(lon12_raw)
    lon12s = _ang_round((180.0 - lon12) - lonsign * lon12s_raw)
    lam12 = lon12 * _DEG2RAD
    if lon12 > 90.0:
        slam12, c_tmp = _sincosdx(lon12s)
        clam12 = -c_tmp
    else:
        slam12, clam12 = _sincosdx(lon12)

    lat1 = _ang_round(lat1)
    lat2 = _ang_round(lat2)
    if abs(lat1) < abs(lat2):
        swapp = -1.0
        lonsign = -lonsign
        lat1, lat2 = lat2, lat1
    else:
        swapp = 1.0
    latsign = 1.0 if _copysign(1.0, lat1) < 0.0 else -1.0
    lat1 *= latsign
    lat2 *= latsign

    sbet1, cbet1 = _sincosdx(lat1)
    if cbet1 < _TINY:
        cbet1 = _TINY
    sbet2, cbet2 = _sincosdx(lat2)
    if cbet2 < _TINY:
        cbet2 = _TINY

    if cbet1 < -sbet1:
        if cbet2 == cbet1:
            sbet2 = _copysign(sbet1, sbet2)
    elif abs(sbet2) == -sbet1:
        cbet2 = cbet1

    meridian = lat1 == -90.0 or slam12 == 0.0
    if meridian:
        calp1 = clam12
        salp1 = slam12
        calp2 = 1.0
        salp2 = 0.0
        ssig1 = sbet1
        csig1 = calp1 * cbet1
        ssig2 = sbet2
        csig2 = calp2 * cbet2
        num = csig1 * ssig2 - ssig1 * csig2
        sig12 = _atan2(num if num > 0.0 else 0.0, csig1 * csig2 + ssig1 * ssig2)
        if sig12 < 3.0 * _TINY:
            sig12 = 0.0
    elif sbet1 == 0.0:
        calp1 = 0.0
        calp2 = 0.0
        salp1 = 1.0
        salp2 = 1.0
        sig12 = lam12
    else:
        sbet12 = sbet2 * cbet1 - cbet2 * sbet1
        sbet12a = sbet2 * cbet1 + cbet2 * sbet1
        salp1 = cbet2 * slam12
        if clam12 >= 0.0:
            calp1 = sbet12 + cbet2 * sbet1 * (slam12 * slam12) / (1.0 + clam12)
        else:
            calp1 = sbet12a - cbet2 * sbet1 * (slam12 * slam12) / (1.0 - clam12)
        ssig12 = _hypot(salp1, calp1)
        csig12 = sbet1 * sbet2 + cbet1 * cbet2 * clam12
        sig12 = _atan2(ssig12, csig12)
        salp2 = cbet1 * slam12
        calp2 = sbet12 - cbet1 * sbet2 * (
            (slam12 * slam12) / (1.0 + clam12) if clam12 >= 0.0 else (1.0 - clam12)
        )
        salp1, calp1 = _norm2(salp1, calp1)
        salp2, calp2 = _norm2(salp2, calp2)

    s12_raw = ell.a * sig12
    s12 = 0.0 if s12_raw == 0.0 else s12_raw
    a12_raw = sig12 * _RAD2DEG
    a12 = 0.0 if a12_raw == 0.0 else a12_raw
    if (outmask & OUT_REDUCEDLENGTH) != 0:
        m12_raw = ell.a * _sin(sig12)
        m12 = 0.0 if m12_raw == 0.0 else m12_raw
    else:
        m12 = 0.0
    big_m = _cos(sig12) if (outmask & OUT_GEODESICSCALE) != 0 else 0.0
    big_m12 = big_m
    big_m21 = big_m

    big_s12 = 0.0
    if (outmask & OUT_AREA) != 0:
        salp0 = salp1 * cbet1
        calp0 = _hypot(calp1, salp1 * sbet1)
        if meridian or calp0 == 0.0 or salp0 == 0.0:
            salp12 = salp2 * calp1 - calp2 * salp1
            calp12 = calp2 * calp1 + salp2 * salp1
            if salp12 == 0.0 and calp12 < 0.0:
                salp12 = _TINY * calp1
                calp12 = -1.0
        else:
            ssig1, csig1 = _norm2(sbet1, calp1 * cbet1)
            _, csig2 = _norm2(sbet2, calp2 * cbet2)
            ssig12_a = _sin(sig12)
            csig12_a = _cos(sig12)
            if csig12_a <= 0.0:
                salp12 = calp0 * salp0 * (csig1 * (1.0 - csig12_a) + ssig12_a * ssig1)
            else:
                salp12 = calp0 * salp0 * ssig12_a * (csig1 * ssig12_a / (1.0 + csig12_a) + ssig1)
            calp12 = salp0 * salp0 + calp0 * calp0 * csig1 * csig2
        big_s12_raw = ell.c2 * _atan2(salp12, calp12) * swapp * lonsign * latsign
        big_s12 = 0.0 if big_s12_raw == 0.0 else big_s12_raw

    if swapp < 0.0:
        salp1, salp2 = salp2, salp1
        calp1, calp2 = calp2, calp1
        big_m12, big_m21 = big_m21, big_m12
    salp1 *= swapp * lonsign
    calp1 *= swapp * latsign
    salp2 *= swapp * lonsign
    calp2 *= swapp * latsign

    if (outmask & OUT_AZIMUTH) != 0:
        azi1 = _atan2dx(salp1, calp1)
        azi2 = _atan2dx(salp2, calp2)
    else:
        azi1 = 0.0
        azi2 = 0.0

    return _GenInverseResult(s12, azi1, azi2, big_s12, salp1, calp1, a12, m12, big_m12, big_m21)


def _gen_inverse_samples(
    ell: GeodesicEllipsoidParams,
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    outmask: int,
) -> _GenInverseResult | None:
    """The solution without iteration for `ell.inverse` and valid coordinates.

    Coincident points and points at opposite poles have none. Karney's method has closed forms for
    them.
    """
    area = (outmask & OUT_AREA) != 0
    wanted = Wanted(
        azimuths=(outmask & OUT_AZIMUTH) != 0,
        scales=(outmask & (OUT_REDUCEDLENGTH | OUT_GEODESICSCALE)) != 0,
        area=area,
    )
    x = solve_scalar(lat1, lon1, lat2, lon2, ell, wanted)
    if x is None:
        return None
    big_s12 = 0.0
    if x.known:
        big_s12 = x.big_s12
    elif area:
        # Karney's closed form for meridians over a pole
        plain = ell._replace(inverse=None)
        big_s12 = _gen_inverse_scalar(plain, lat1, lon1, lat2, lon2, OUT_AREA).big_s12
    azi1 = azi2 = salp1 = calp1 = 0.0
    if x.ends is not None:
        azi1 = x.azi1 - 360.0 if x.azi1 > 180.0 else x.azi1
        azi2 = x.azi2 - 360.0 if x.azi2 > 180.0 else x.azi2
        salp1, calp1 = _norm2(*x.ends)
    if not wanted.scales:
        return _GenInverseResult(x.s12, azi1, azi2, big_s12, salp1, calp1)
    return _GenInverseResult(
        x.s12, azi1, azi2, big_s12, salp1, calp1, x.a12, x.m12, x.big_m12, x.big_m21
    )


def _gen_inverse_scalar(
    ell: GeodesicEllipsoidParams,
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    outmask: int,
) -> _GenInverseResult:
    if not (
        -90.0 <= lat1 <= 90.0 and -90.0 <= lat2 <= 90.0 and _isfinite(lon1) and _isfinite(lon2)
    ):
        return _GEN_INV_NAN
    if ell.is_sphere:
        return _gen_inverse_sphere_scalar(ell, lat1, lon1, lat2, lon2, outmask)
    if ell.inverse is not None:
        known = _gen_inverse_samples(ell, lat1, lon1, lat2, lon2, outmask)
        if known is not None:
            return known

    lon12_raw, lon12s_raw = _ang_diff_geod(lon1, lon2)
    lonsign = -1.0 if _copysign(1.0, lon12_raw) < 0.0 else 1.0
    lon12 = lonsign * _ang_round(lon12_raw)
    lon12s = _ang_round((180.0 - lon12) - lonsign * lon12s_raw)
    lam12 = lon12 * _DEG2RAD
    if lon12 > 90.0:
        slam12, c_tmp = _sincosdx(lon12s)
        clam12 = -c_tmp
    else:
        slam12, clam12 = _sincosdx(lon12)

    lat1 = _ang_round(lat1)
    lat2 = _ang_round(lat2)
    if abs(lat1) < abs(lat2):
        swapp = -1.0
        lonsign = -lonsign
        lat1, lat2 = lat2, lat1
    else:
        swapp = 1.0
    latsign = 1.0 if _copysign(1.0, lat1) < 0.0 else -1.0
    lat1 *= latsign
    lat2 *= latsign

    sbet1, cbet1 = _sincosdx(lat1)
    sbet1 *= ell.f1
    sbet1, cbet1 = _norm2(sbet1, cbet1)
    if cbet1 < _TINY:
        cbet1 = _TINY

    sbet2, cbet2 = _sincosdx(lat2)
    sbet2 *= ell.f1
    sbet2, cbet2 = _norm2(sbet2, cbet2)
    if cbet2 < _TINY:
        cbet2 = _TINY

    if cbet1 < -sbet1:
        if cbet2 == cbet1:
            sbet2 = _copysign(sbet1, sbet2)
    elif abs(sbet2) == -sbet1:
        cbet2 = cbet1

    dn1 = _sqrt(1.0 + ell.ep2 * sbet1 * sbet1)
    dn2 = _sqrt(1.0 + ell.ep2 * sbet2 * sbet2)

    meridian = lat1 == -90.0 or slam12 == 0.0
    s12x = 0.0
    m12x = 0.0
    big_m12 = 0.0
    big_m21 = 0.0
    a12 = 0.0
    sig12 = 0.0
    salp1 = 0.0
    calp1 = 0.0
    salp2 = 0.0
    calp2 = 0.0
    omg12 = 0.0
    need_redl = (outmask & OUT_REDUCEDLENGTH) != 0
    need_scale = (outmask & OUT_GEODESICSCALE) != 0
    need_area = (outmask & OUT_AREA) != 0

    if meridian:
        calp1 = clam12
        salp1 = slam12
        calp2 = 1.0
        salp2 = 0.0
        ssig1 = sbet1
        csig1 = calp1 * cbet1
        ssig2 = sbet2
        csig2 = calp2 * cbet2
        num = csig1 * ssig2 - ssig1 * csig2
        sig12 = _atan2(num if num > 0.0 else 0.0, csig1 * csig2 + ssig1 * ssig2)
        s12b, m12b, _, big_m12, big_m21 = _lengths_scalar(
            ell,
            ell.n,
            sig12,
            ssig1,
            csig1,
            dn1,
            ssig2,
            csig2,
            dn2,
            cbet1,
            cbet2,
            OUT_DISTANCE | OUT_REDUCEDLENGTH | (OUT_GEODESICSCALE if need_scale else 0),
        )
        if sig12 < 1.0 or m12b >= 0.0:
            if sig12 < 3.0 * _TINY:
                sig12 = 0.0
                m12b = 0.0
                s12b = 0.0
            m12x = m12b * ell.b
            s12x = s12b * ell.b
            a12 = sig12 * _RAD2DEG
        else:
            meridian = False

    if not meridian and sbet1 == 0.0 and (ell.f <= 0.0 or lon12s >= ell.f * 180.0):
        calp1 = 0.0
        calp2 = 0.0
        salp1 = 1.0
        salp2 = 1.0
        s12x = ell.a * lam12
        sig12 = lam12 / ell.f1
        omg12 = sig12
        m12x = ell.b * _sin(sig12)
        if need_scale:
            big_m12 = _cos(sig12)
            big_m21 = big_m12
        a12 = lon12 / ell.f1
    elif not meridian:
        sig12, salp1, calp1, salp2, calp2, dnm = _inverse_start_scalar(
            ell, sbet1, cbet1, dn1, sbet2, cbet2, dn2, lam12, slam12, clam12
        )
        if sig12 >= 0.0:
            s12x = sig12 * dnm * ell.b
            m12x = dnm * dnm * ell.b * _sin(sig12 / dnm)
            if need_scale:
                big_m12 = _cos(sig12 / dnm)
                big_m21 = big_m12
            a12 = sig12 * _RAD2DEG
            omg12 = lam12 / (ell.f1 * dnm)
        else:
            ssig1 = 0.0
            csig1 = 0.0
            ssig2 = 0.0
            csig2 = 0.0
            eps = 0.0
            domg12 = 0.0

            numit = 0
            salp1a = _TINY
            calp1a = 1.0
            salp1b = _TINY
            calp1b = -1.0
            tripn = False
            tripb = False

            while numit < _MAXIT2:
                (
                    v,
                    salp2,
                    calp2,
                    sig12,
                    ssig1,
                    csig1,
                    ssig2,
                    csig2,
                    eps,
                    domg12,
                    dv,
                ) = _lambda12_scalar(
                    ell,
                    sbet1,
                    cbet1,
                    dn1,
                    sbet2,
                    cbet2,
                    dn2,
                    salp1,
                    calp1,
                    slam12,
                    clam12,
                    numit < _MAXIT1,
                )
                if tripb or abs(v) < (8.0 if tripn else 1.0) * _TOL0:
                    break
                if v > 0.0 and (numit > _MAXIT1 or calp1 / salp1 > calp1b / salp1b):
                    salp1b = salp1
                    calp1b = calp1
                elif v < 0.0 and (numit > _MAXIT1 or calp1 / salp1 < calp1a / salp1a):
                    salp1a = salp1
                    calp1a = calp1
                numit += 1
                if numit < _MAXIT1 and dv > 0.0:
                    dalp1 = -v / dv
                    if abs(dalp1) < _PI:
                        sdalp1 = _sin(dalp1)
                        cdalp1 = _cos(dalp1)
                        nsalp1 = salp1 * cdalp1 + calp1 * sdalp1
                        if nsalp1 > 0.0:
                            calp1 = calp1 * cdalp1 - salp1 * sdalp1
                            salp1 = nsalp1
                            salp1, calp1 = _norm2(salp1, calp1)
                            tripn = abs(v) <= 16.0 * _TOL0
                            continue
                salp1 = (salp1a + salp1b) * 0.5
                calp1 = (calp1a + calp1b) * 0.5
                salp1, calp1 = _norm2(salp1, calp1)
                tripn = False
                tripb = (
                    abs(salp1a - salp1) + (calp1a - calp1) < _TOLB
                    or abs(salp1 - salp1b) + (calp1 - calp1b) < _TOLB
                )

            lengthmask = (
                (OUT_DISTANCE if (outmask & OUT_DISTANCE) != 0 else 0)
                | (OUT_REDUCEDLENGTH if need_redl else 0)
                | (OUT_GEODESICSCALE if need_scale else 0)
            )
            if lengthmask != 0:
                s12b, m12b, _, big_m12, big_m21 = _lengths_scalar(
                    ell,
                    eps,
                    sig12,
                    ssig1,
                    csig1,
                    dn1,
                    ssig2,
                    csig2,
                    dn2,
                    cbet1,
                    cbet2,
                    lengthmask,
                )
                s12x = s12b * ell.b
                m12x = m12b * ell.b
            if need_area:
                omg12 = lam12 - domg12
            a12 = sig12 * _RAD2DEG

    s12 = 0.0 if s12x == 0.0 else s12x
    m12 = 0.0 if m12x == 0.0 else m12x
    a12 = 0.0 if a12 == 0.0 else a12

    big_s12 = 0.0
    if need_area:
        salp0 = salp1 * cbet1
        calp0 = _hypot(calp1, salp1 * sbet1)
        if not meridian and calp0 != 0.0 and salp0 != 0.0:
            ssig1, csig1 = _norm2(sbet1, calp1 * cbet1)
            ssig2, csig2 = _norm2(sbet2, calp2 * cbet2)
            k2 = calp0 * calp0 * ell.ep2
            eps = k2 / (2.0 * (1.0 + _sqrt(1.0 + k2)) + k2)
            a4 = ell.a * ell.a * calp0 * salp0 * ell.e2
            c4 = _c4f(ell.c4x, eps)
            b41 = _sin_cos_series_cos6(ssig1, csig1, c4)
            b42 = _sin_cos_series_cos6(ssig2, csig2, c4)
            s12_series = a4 * (b42 - b41)
            if omg12 == 0.0:
                salp12 = salp2 * calp1 - calp2 * salp1
                calp12 = calp2 * calp1 + salp2 * salp1
            else:
                ssig12_a = _sin(sig12)
                csig12_a = _cos(sig12)
                if csig12_a <= 0.0:
                    salp12 = calp0 * salp0 * (csig1 * (1.0 - csig12_a) + ssig12_a * ssig1)
                else:
                    salp12 = (
                        calp0 * salp0 * ssig12_a * (csig1 * ssig12_a / (1.0 + csig12_a) + ssig1)
                    )
                calp12 = salp0 * salp0 + calp0 * calp0 * csig1 * csig2
            big_s12_raw = (ell.c2 * _atan2(salp12, calp12) + s12_series) * swapp * lonsign * latsign
            big_s12 = 0.0 if big_s12_raw == 0.0 else big_s12_raw
        else:
            salp12 = salp2 * calp1 - calp2 * salp1
            calp12 = calp2 * calp1 + salp2 * salp1
            if salp12 == 0.0 and calp12 < 0.0:
                salp12 = _TINY * calp1
                calp12 = -1.0
            big_s12_raw = ell.c2 * _atan2(salp12, calp12) * swapp * lonsign * latsign
            big_s12 = 0.0 if big_s12_raw == 0.0 else big_s12_raw

    if swapp < 0.0:
        salp1, salp2 = salp2, salp1
        calp1, calp2 = calp2, calp1
        big_m12, big_m21 = big_m21, big_m12
    salp1 *= swapp * lonsign
    calp1 *= swapp * latsign
    salp2 *= swapp * lonsign
    calp2 *= swapp * latsign

    if (outmask & OUT_AZIMUTH) != 0:
        azi1 = _atan2dx(salp1, calp1)
        azi2 = _atan2dx(salp2, calp2)
    else:
        azi1 = 0.0
        azi2 = 0.0

    return _GenInverseResult(s12, azi1, azi2, big_s12, salp1, calp1, a12, m12, big_m12, big_m21)


# ---------------------------------------------------------------------------
# Public Scalar Exact `math` Geodesic APIs (WGS84 & Custom Ellipsoid)
# ---------------------------------------------------------------------------


def geodesic_inverse_full_ellipsoid_scalar_math(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    a: float,
    f: float,
) -> tuple[float, float, float, float, float, float, float, float]:
    """Solve full inverse geodesic on `(a, f)` returning 8-tuple `(azi1..S12)`."""
    ell = make_geodesic_ellipsoid_params(a, f)
    r = _gen_inverse_scalar(ell, float(lat1), float(lon1), float(lat2), float(lon2), OUT_ALL)
    if _isnan(r.s12):
        return _NAN, _NAN, _NAN, _NAN, _NAN, _NAN, _NAN, _NAN
    return (
        _azi_to_dromic(r.azi1),
        _azi_to_dromic(r.azi2),
        r.s12,
        r.a12,
        r.m12,
        0.0 if r.big_m12 == 0.0 else r.big_m12,
        0.0 if r.big_m21 == 0.0 else r.big_m21,
        r.big_s12,
    )


def geodesic_inverse_full_scalar_math(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> tuple[float, float, float, float, float, float, float, float]:
    """Solve full WGS84 inverse geodesic returning `(azi1, azi2, s12, a12, m12, M12, M21, S12)`."""
    r = _gen_inverse_scalar(
        WGS84_GEOD_PARAMS, float(lat1), float(lon1), float(lat2), float(lon2), OUT_ALL
    )
    if _isnan(r.s12):
        return _NAN, _NAN, _NAN, _NAN, _NAN, _NAN, _NAN, _NAN
    return (
        _azi_to_dromic(r.azi1),
        _azi_to_dromic(r.azi2),
        r.s12,
        r.a12,
        r.m12,
        0.0 if r.big_m12 == 0.0 else r.big_m12,
        0.0 if r.big_m21 == 0.0 else r.big_m21,
        r.big_s12,
    )


def geodesic_inverse_ellipsoid_scalar_math(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    a: float,
    f: float,
) -> tuple[float, float, float]:
    """Solve scalar inverse geodesic on `(a, f)` returning `(azi1, azi2, s12)`."""
    ell = make_geodesic_ellipsoid_params(a, f)
    r = _gen_inverse_scalar(
        ell, float(lat1), float(lon1), float(lat2), float(lon2), OUT_DISTANCE | OUT_AZIMUTH
    )
    if _isnan(r.s12):
        return _NAN, _NAN, _NAN
    return _azi_to_dromic(r.azi1), _azi_to_dromic(r.azi2), r.s12


def geodesic_distance_ellipsoid_scalar_math(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    a: float,
    f: float,
) -> float:
    """Solve scalar geodesic distance `s12` (meters) on `(a, f)`."""
    ell = make_geodesic_ellipsoid_params(a, f)
    return _gen_inverse_scalar(
        ell, float(lat1), float(lon1), float(lat2), float(lon2), OUT_DISTANCE
    ).s12


def geodesic_azimuth_ellipsoid_scalar_math(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    a: float,
    f: float,
) -> float:
    """Solve scalar initial forward geodesic azimuth in `[0, 360)` on `(a, f)`."""
    ell = make_geodesic_ellipsoid_params(a, f)
    r = _gen_inverse_scalar(ell, float(lat1), float(lon1), float(lat2), float(lon2), OUT_AZIMUTH)
    if _isnan(r.azi1):
        return _NAN
    return _azi_to_dromic(r.azi1)


def geodesic_direct_ellipsoid_scalar_math(
    lat1: float,
    lon1: float,
    azi1: float,
    s12: float,
    a: float,
    f: float,
) -> tuple[float, float, float]:
    """Solve scalar direct geodesic on `(a, f)` returning `(lat2, lon2, azi2)`."""
    ell = make_geodesic_ellipsoid_params(a, f)
    return _geodesic_direct_ell_scalar(float(lat1), float(lon1), float(azi1), float(s12), ell)


def _geodesic_direct_ell_scalar(
    lat1: float,
    lon1: float,
    azi1: float,
    s12: float,
    ell: GeodesicEllipsoidParams,
) -> tuple[float, float, float]:
    if not (-90.0 <= lat1 <= 90.0 and _isfinite(lon1) and _isfinite(azi1) and _isfinite(s12)):
        return _NAN, _NAN, _NAN
    if s12 == 0.0:
        return (0.0 if lat1 == 0.0 else lat1), wrap_lon180_scalar(lon1), wrap360_scalar(azi1)

    azi1_r = _ang_round(_ang_normalize(azi1))
    salp1, calp1 = _sincosdx(azi1_r)

    sbet1, cbet1 = _sincosdx(_ang_round(lat1))
    if not ell.is_sphere:
        sbet1 *= ell.f1
        sbet1, cbet1 = _norm2(sbet1, cbet1)
    if cbet1 < _TINY:
        cbet1 = _TINY

    salp0 = salp1 * cbet1
    calp0 = _hypot(calp1, salp1 * sbet1)

    ssig1 = sbet1
    somg1 = salp0 * sbet1
    csig1 = cbet1 * calp1 if (sbet1 != 0.0 or calp1 != 0.0) else 1.0
    comg1 = csig1
    ssig1, csig1 = _norm2(ssig1, csig1)
    somg1, comg1 = _norm2(somg1, comg1)

    if ell.is_sphere:
        sig12 = s12 / ell.a
        ssig12 = _sin(sig12)
        csig12 = _cos(sig12)
        ssig2 = ssig1 * csig12 + csig1 * ssig12
        csig2 = csig1 * csig12 - ssig1 * ssig12
        sbet2 = calp0 * ssig2
        cbet2 = _hypot(salp0, calp0 * csig2)
        if cbet2 == 0.0:
            cbet2 = _TINY
            csig2 = _TINY
        lat2_raw = _atan2dx(sbet2, cbet2)
        lat2 = 0.0 if lat2_raw == 0.0 else lat2_raw
        somg2 = salp0 * ssig2
        comg2 = csig2
        omg12 = _atan2(somg2 * comg1 - comg2 * somg1, comg2 * comg1 + somg2 * somg1)
        lon12 = omg12 * _RAD2DEG
        lon2 = _lon_to_dromic(_ang_normalize(_ang_normalize(lon1) + _ang_normalize(lon12)))
        azi2 = _azi_to_dromic(_atan2dx(salp0, calp0 * csig2))
        return lat2, lon2, azi2

    k2 = calp0 * calp0 * ell.ep2
    eps = k2 / (2.0 * (1.0 + _sqrt(1.0 + k2)) + k2)
    a1m1 = _a1m1f(eps)
    c1a = _c1f(eps)
    b11 = _sin_cos_series_sin6(ssig1, csig1, c1a)
    s_b = _sin(b11)
    c_b = _cos(b11)
    stau1 = ssig1 * c_b + csig1 * s_b
    ctau1 = csig1 * c_b - ssig1 * s_b
    c1pa = _c1pf(eps)
    c3a = _c3f(ell.c3x, eps)
    a3c = -ell.f * salp0 * _a3f(ell.a3x, eps)
    b31 = _sin_cos_series_sin5(ssig1, csig1, c3a)

    tau12 = s12 / (ell.b * (1.0 + a1m1))
    st = _sin(tau12)
    ct = _cos(tau12)
    b12 = -_sin_cos_series_sin6(stau1 * ct + ctau1 * st, ctau1 * ct - stau1 * st, c1pa)
    sig12 = tau12 - (b12 - b11)
    ssig12 = _sin(sig12)
    csig12 = _cos(sig12)

    ssig2 = ssig1 * csig12 + csig1 * ssig12
    csig2 = csig1 * csig12 - ssig1 * ssig12
    sbet2 = calp0 * ssig2
    cbet2 = _hypot(salp0, calp0 * csig2)
    if cbet2 == 0.0:
        cbet2 = _TINY
        csig2 = _TINY

    lat2_raw = _atan2dx(sbet2, ell.f1 * cbet2)
    lat2 = 0.0 if lat2_raw == 0.0 else lat2_raw
    somg2 = salp0 * ssig2
    comg2 = csig2
    omg12 = _atan2(somg2 * comg1 - comg2 * somg1, comg2 * comg1 + somg2 * somg1)
    b312 = _sin_cos_series_sin5(ssig2, csig2, c3a) - b31
    lam12 = omg12 + a3c * (sig12 + b312)
    lon12 = lam12 * _RAD2DEG
    lon2 = _lon_to_dromic(_ang_normalize(_ang_normalize(lon1) + _ang_normalize(lon12)))
    azi2 = _azi_to_dromic(_atan2dx(salp0, calp0 * csig2))
    return lat2, lon2, azi2


def geodesic_inverse_scalar_math(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> tuple[float, float, float]:
    """Solve scalar WGS84 inverse geodesic returning `(azi1, azi2, s12)`."""
    r = _gen_inverse_scalar(
        WGS84_GEOD_PARAMS,
        float(lat1),
        float(lon1),
        float(lat2),
        float(lon2),
        OUT_DISTANCE | OUT_AZIMUTH,
    )
    if _isnan(r.s12):
        return _NAN, _NAN, _NAN
    return _azi_to_dromic(r.azi1), _azi_to_dromic(r.azi2), r.s12


def geodesic_direct_scalar_math(
    lat1: float, lon1: float, azi1: float, s12: float
) -> tuple[float, float, float]:
    """Solve scalar WGS84 direct geodesic returning `(lat2, lon2, azi2)`."""
    return _geodesic_direct_ell_scalar(
        float(lat1), float(lon1), float(azi1), float(s12), WGS84_GEOD_PARAMS
    )


def geodesic_distance_scalar_math(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Solve scalar WGS84 geodesic distance `s12` (meters)."""
    return _gen_inverse_scalar(
        WGS84_GEOD_PARAMS, float(lat1), float(lon1), float(lat2), float(lon2), OUT_DISTANCE
    ).s12


def geodesic_azimuth_scalar_math(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Solve scalar WGS84 initial forward geodesic azimuth in `[0, 360)`."""
    r = _gen_inverse_scalar(
        WGS84_GEOD_PARAMS, float(lat1), float(lon1), float(lat2), float(lon2), OUT_AZIMUTH
    )
    if _isnan(r.azi1):
        return _NAN
    return _azi_to_dromic(r.azi1)


# ---------------------------------------------------------------------------
# GeodesicLine 36-float64 State Packing & Evaluation (Rust-compatible layout)
# ---------------------------------------------------------------------------


def _pack_geodesic_line_from_sincos(
    lat1: float,
    lon1: float,
    azi1_canon: float,
    salp1: float,
    calp1: float,
    ell: GeodesicEllipsoidParams,
) -> FloatArray:
    sbet1, cbet1 = _sincosdx(_ang_round(lat1))
    if not ell.is_sphere:
        sbet1 *= ell.f1
        sbet1, cbet1 = _norm2(sbet1, cbet1)
    if cbet1 < _TINY:
        cbet1 = _TINY

    salp0 = salp1 * cbet1
    calp0 = _hypot(calp1, salp1 * sbet1)

    ssig1 = sbet1
    somg1 = salp0 * sbet1
    csig1 = cbet1 * calp1 if (sbet1 != 0.0 or calp1 != 0.0) else 1.0
    comg1 = csig1
    ssig1, csig1 = _norm2(ssig1, csig1)
    somg1, comg1 = _norm2(somg1, comg1)
    lon1_norm = _ang_normalize(lon1)

    la1_c = 0.0 if lat1 == 0.0 else lat1
    lo1_c = 0.0 if lon1 == 0.0 else lon1

    if ell.is_sphere:
        arr = np.array(
            [
                1.0,
                1.0,
                0.0,
                1.0,
                ell.a,
                la1_c,
                lo1_c,
                lon1_norm,
                azi1_canon,
                salp1,
                calp1,
                salp0,
                calp0,
                ssig1,
                csig1,
                somg1,
                comg1,
                ssig1,
                csig1,
                0.0,
                0.0,
                1.0 / ell.a,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            dtype=np.float64,
        )
        arr.flags.writeable = False
        return arr

    k2 = calp0 * calp0 * ell.ep2
    eps = k2 / (2.0 * (1.0 + _sqrt(1.0 + k2)) + k2)
    a1m1 = _a1m1f(eps)
    c1a = _c1f(eps)
    b11 = _sin_cos_series_sin6(ssig1, csig1, c1a)
    s_b = _sin(b11)
    c_b = _cos(b11)
    stau1 = ssig1 * c_b + csig1 * s_b
    ctau1 = csig1 * c_b - ssig1 * s_b
    c1pa = _c1pf(eps)
    c3a = _c3f(ell.c3x, eps)
    a3c = -ell.f * salp0 * _a3f(ell.a3x, eps)
    b31 = _sin_cos_series_sin5(ssig1, csig1, c3a)
    inv_b_a1 = 1.0 / (ell.b * (1.0 + a1m1))

    arr = np.array(
        [
            1.0,
            0.0,
            ell.f,
            ell.f1,
            ell.b,
            la1_c,
            lo1_c,
            lon1_norm,
            azi1_canon,
            salp1,
            calp1,
            salp0,
            calp0,
            ssig1,
            csig1,
            somg1,
            comg1,
            stau1,
            ctau1,
            k2,
            a1m1,
            inv_b_a1,
            b11,
            a3c,
            b31,
            c1pa[0],
            c1pa[1],
            c1pa[2],
            c1pa[3],
            c1pa[4],
            c1pa[5],
            c3a[0],
            c3a[1],
            c3a[2],
            c3a[3],
            c3a[4],
        ],
        dtype=np.float64,
    )
    arr.flags.writeable = False
    return arr


def _invalid_geodesic_line_state(lat1: float, lon1: float, azi1: float) -> FloatArray:
    arr = np.full(GEOD_LINE_LEN, _NAN, dtype=np.float64)
    arr[0] = 0.0
    arr[1] = 0.0
    arr[5] = 0.0 if lat1 == 0.0 else lat1
    arr[6] = 0.0 if lon1 == 0.0 else lon1
    arr[8] = 0.0 if azi1 == 0.0 else azi1
    arr.flags.writeable = False
    return arr


def pack_geodesic_line_numpy(
    lat1: float,
    lon1: float,
    azi1: float,
    *,
    ell: GeodesicEllipsoidParams = WGS84_GEOD_PARAMS,
) -> FloatArray:
    """Pack `(lat1, lon1, azi1)` into a read-only 36-float64 geodesic line state."""
    la1 = float(lat1)
    lo1 = float(lon1)
    az1 = float(azi1)
    if not (-90.0 <= la1 <= 90.0 and _isfinite(lo1) and _isfinite(az1)):
        return _invalid_geodesic_line_state(la1, lo1, az1)
    az_c = 0.0 if az1 == 0.0 else az1
    salp1, calp1 = _sincosdx(_ang_round(_ang_normalize(az1)))
    return _pack_geodesic_line_from_sincos(la1, lo1, az_c, salp1, calp1, ell)


def pack_geodesic_line_from_sincos_numpy(
    lat1: float,
    lon1: float,
    salp1: float,
    calp1: float,
    *,
    ell: GeodesicEllipsoidParams = WGS84_GEOD_PARAMS,
) -> FloatArray:
    """Pack a geodesic line from a start and sine and cosine of the azimuth there."""
    sa, ca = _norm2(float(salp1), float(calp1))
    az1 = _azi_to_dromic(_atan2dx(sa, ca))
    return _pack_geodesic_line_from_sincos(float(lat1), float(lon1), az1, sa, ca, ell)


def pack_geodesic_line_from_inverse_numpy(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    *,
    ell: GeodesicEllipsoidParams = WGS84_GEOD_PARAMS,
) -> tuple[FloatArray, float]:
    """Pack a geodesic line from `(lat1, lon1)` to `(lat2, lon2)`, returning `(state, s12)`."""
    la1 = float(lat1)
    lo1 = float(lon1)
    la2 = float(lat2)
    lo2 = float(lon2)
    inv = _gen_inverse_scalar(ell, la1, lo1, la2, lo2, OUT_DISTANCE | OUT_AZIMUTH)
    if _isnan(inv.s12):
        return _invalid_geodesic_line_state(la1, lo1, _NAN), _NAN
    az1 = _azi_to_dromic(inv.azi1)
    return _pack_geodesic_line_from_sincos(la1, lo1, az1, inv.salp1, inv.calp1, ell), inv.s12


def pack_geodesic_line_from_inverse_full_numpy(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    *,
    ell: GeodesicEllipsoidParams = WGS84_GEOD_PARAMS,
) -> tuple[FloatArray, float, float, float]:
    """Pack a geodesic line from two endpoints, returning `(state, s12, azi1, azi2)`."""
    la1 = float(lat1)
    lo1 = float(lon1)
    la2 = float(lat2)
    lo2 = float(lon2)
    inv = _gen_inverse_scalar(ell, la1, lo1, la2, lo2, OUT_DISTANCE | OUT_AZIMUTH)
    if _isnan(inv.s12):
        return _invalid_geodesic_line_state(la1, lo1, _NAN), _NAN, _NAN, _NAN
    az1 = _azi_to_dromic(inv.azi1)
    az2 = _azi_to_dromic(inv.azi2)
    return (
        _pack_geodesic_line_from_sincos(la1, lo1, az1, inv.salp1, inv.calp1, ell),
        inv.s12,
        az1,
        az2,
    )


def geodesic_line_pos_scalar_math(s12: float, state: FloatArray) -> tuple[float, float, float]:
    """Evaluate `(lat2, lon2, azi2)` at distance `s12` (m) along a packed 36-float64 line state."""
    s = float(s12)
    if state.shape[0] < GEOD_LINE_LEN or float(state[0]) != 1.0 or not _isfinite(s):
        return _NAN, _NAN, _NAN
    if s == 0.0:
        la1 = float(state[5])
        return (
            0.0 if la1 == 0.0 else la1,
            wrap_lon180_scalar(float(state[6])),
            wrap360_scalar(float(state[8])),
        )

    is_sphere = float(state[1]) == 1.0
    f1 = float(state[3])
    lon1_norm = float(state[7])
    salp0 = float(state[11])
    calp0 = float(state[12])
    ssig1 = float(state[13])
    csig1 = float(state[14])
    somg1 = float(state[15])
    comg1 = float(state[16])
    inv_b_a1 = float(state[21])

    if is_sphere:
        sig12 = s * inv_b_a1
        ssig12 = _sin(sig12)
        csig12 = _cos(sig12)
        ssig2 = ssig1 * csig12 + csig1 * ssig12
        csig2 = csig1 * csig12 - ssig1 * ssig12
        sbet2 = calp0 * ssig2
        cbet2 = _hypot(salp0, calp0 * csig2)
        if cbet2 == 0.0:
            cbet2 = _TINY
            csig2 = _TINY
        lat2_raw = _atan2dx(sbet2, cbet2)
        lat2 = 0.0 if lat2_raw == 0.0 else lat2_raw
        somg2 = salp0 * ssig2
        comg2 = csig2
        omg12 = _atan2(somg2 * comg1 - comg2 * somg1, comg2 * comg1 + somg2 * somg1)
        lon12 = omg12 * _RAD2DEG
        lon2 = _lon_to_dromic(_ang_normalize(lon1_norm + _ang_normalize(lon12)))
        azi2 = _azi_to_dromic(_atan2dx(salp0, calp0 * csig2))
        return lat2, lon2, azi2

    stau1 = float(state[17])
    ctau1 = float(state[18])
    b11 = float(state[22])
    a3c = float(state[23])
    b31 = float(state[24])
    c1pa = (
        float(state[25]),
        float(state[26]),
        float(state[27]),
        float(state[28]),
        float(state[29]),
        float(state[30]),
    )
    c3a = (
        float(state[31]),
        float(state[32]),
        float(state[33]),
        float(state[34]),
        float(state[35]),
    )

    tau12 = s * inv_b_a1
    st = _sin(tau12)
    ct = _cos(tau12)
    b12 = -_sin_cos_series_sin6(stau1 * ct + ctau1 * st, ctau1 * ct - stau1 * st, c1pa)
    sig12 = tau12 - (b12 - b11)
    ssig12 = _sin(sig12)
    csig12 = _cos(sig12)

    ssig2 = ssig1 * csig12 + csig1 * ssig12
    csig2 = csig1 * csig12 - ssig1 * ssig12
    sbet2 = calp0 * ssig2
    cbet2 = _hypot(salp0, calp0 * csig2)
    if cbet2 == 0.0:
        cbet2 = _TINY
        csig2 = _TINY
    lat2_raw = _atan2dx(sbet2, f1 * cbet2)
    lat2 = 0.0 if lat2_raw == 0.0 else lat2_raw
    somg2 = salp0 * ssig2
    comg2 = csig2
    omg12 = _atan2(somg2 * comg1 - comg2 * somg1, comg2 * comg1 + somg2 * somg1)
    b312 = _sin_cos_series_sin5(ssig2, csig2, c3a) - b31
    lam12 = omg12 + a3c * (sig12 + b312)
    lon12 = lam12 * _RAD2DEG
    lon2 = _lon_to_dromic(_ang_normalize(lon1_norm + _ang_normalize(lon12)))
    azi2 = _azi_to_dromic(_atan2dx(salp0, calp0 * csig2))
    return lat2, lon2, azi2


# ---------------------------------------------------------------------------
# Vectorized NumPy helpers
# ---------------------------------------------------------------------------


def _ang_normalize_vec(x: FloatArray) -> FloatArray:
    r = _rem360_ieee_noerr(x)
    out: FloatArray = np.where(r == -180.0, 180.0, r)
    return out


def _two_sum_vec(a: FloatArray, b: FloatArray) -> tuple[FloatArray, FloatArray]:
    s: FloatArray = a + b
    v = s - a
    err: FloatArray = (a - (s - v)) + (b - v)
    return s, err


def _ang_diff_geod_vec(x: FloatArray, y: FloatArray) -> tuple[FloatArray, FloatArray]:
    s, t = _two_sum_vec(_ang_normalize_vec(-x), _ang_normalize_vec(y))
    d = _ang_normalize_vec(s)
    d = np.where((d == 180.0) & (t > 0.0), -180.0, d)
    return _two_sum_vec(d, t)


def _ang_round_vec(x: FloatArray) -> FloatArray:
    z = 1.0 / 16.0
    y = np.abs(x)
    small = y < z
    y = np.where(small, z - (z - np.where(small, y, 0.0)), y)
    res: FloatArray = np.copysign(y, x)
    return res


def _sincosdx_vec(x: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Exact quadrant-reduced vectorized `(sin(x deg), cos(x deg))` preserving `sin(-0.0)`."""
    r360 = _rem360_ieee_noerr(x)
    q = np.rint(r360 / 90.0)
    rem = r360 - 90.0 * q
    rad = rem * _DEG2RAD
    s0 = np.sin(rad)
    c0 = np.cos(rad)
    qi = q.astype(np.int8) & 3
    odd = (qi & 1) != 0
    sinx = np.where(odd, c0, s0)
    cosx = np.where(odd, -s0, c0)
    neg = (qi & 2) != 0
    sinx = np.where(neg, -sinx, sinx)
    cosx = np.where(neg, -cosx, cosx)
    nonzero = x != 0.0
    sin_out: FloatArray = np.where(nonzero, sinx + 0.0, sinx)
    cos_out: FloatArray = np.where(nonzero, cosx + 0.0, cosx)
    return sin_out, cos_out


def _atan2dx_vec(y: FloatArray, x: FloatArray) -> FloatArray:
    ay = np.abs(y)
    ax = np.abs(x)
    swap = ay > ax
    x1 = np.where(swap, y, x)
    y1 = np.where(swap, x, y)
    neg_x = x1 < 0.0
    x2 = np.where(neg_x, -x1, x1)
    ang = np.arctan2(y1, x2) * _RAD2DEG
    res_noswap = np.where(neg_x, np.where(y1 >= 0.0, 180.0, -180.0) - ang, ang)
    res_swap = np.where(neg_x, -90.0 + ang, 90.0 - ang)
    out: FloatArray = np.where(swap, res_swap, res_noswap)
    return out


def _azi_to_dromic_vec(az: FloatArray) -> FloatArray:
    out = np.where(az < 0.0, az + 360.0, az)
    out = np.where(out >= 360.0, 0.0, out)
    res: FloatArray = out + 0.0
    return res


def _lon_to_dromic_vec(lon: FloatArray) -> FloatArray:
    out = np.where(lon >= 180.0, -180.0, lon)
    res: FloatArray = out + 0.0
    return res


def _sin_cos_series_sin6_vec(
    sinx: FloatArray,
    cosx: FloatArray,
    c0: FloatArray | float,
    c1: FloatArray | float,
    c2: FloatArray | float,
    c3: FloatArray | float,
    c4: FloatArray | float,
    c5: FloatArray | float,
) -> FloatArray:
    ar = 2.0 * (cosx - sinx) * (cosx + sinx)
    b5 = ar * c5 + c4
    b4 = ar * b5 - c5 + c3
    b3 = ar * b4 - b5 + c2
    b2 = ar * b3 - b4 + c1
    b1 = ar * b2 - b3 + c0
    res: FloatArray = (2.0 * sinx * cosx) * b1
    return res


def _sin_cos_series_sin5_vec(
    sinx: FloatArray,
    cosx: FloatArray,
    c0: FloatArray | float,
    c1: FloatArray | float,
    c2: FloatArray | float,
    c3: FloatArray | float,
    c4: FloatArray | float,
) -> FloatArray:
    ar = 2.0 * (cosx - sinx) * (cosx + sinx)
    b4 = ar * c4 + c3
    b3 = ar * b4 - c4 + c2
    b2 = ar * b3 - b4 + c1
    b1 = ar * b2 - b3 + c0
    res: FloatArray = (2.0 * sinx * cosx) * b1
    return res


def _a1m1f_vec(eps: FloatArray) -> FloatArray:
    e2 = eps * eps
    t = e2 * (((1.0 / 256.0) * e2 + 1.0 / 64.0) * e2 + 0.25)
    res: FloatArray = (t + eps) / (1.0 - eps)
    return res


def _a2m1f_vec(eps: FloatArray) -> FloatArray:
    e2 = eps * eps
    t = e2 * (((-11.0 / 256.0) * e2 - 7.0 / 64.0) * e2 - 0.75)
    res: FloatArray = (t - eps) / (1.0 + eps)
    return res


def _c1f_vec(
    eps: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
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


def _c1pf_vec(
    eps: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    e2 = eps * eps
    e3 = e2 * eps
    e4 = e2 * e2
    e5 = e4 * eps
    e6 = e4 * e2
    return (
        eps * (((205.0 / 1536.0) * e2 - 9.0 / 32.0) * e2 + 0.5),
        e2 * (((1335.0 / 4096.0) * e2 - 37.0 / 96.0) * e2 + 5.0 / 16.0),
        e3 * ((-75.0 / 128.0) * e2 + 29.0 / 96.0),
        e4 * ((-2391.0 / 2560.0) * e2 + 539.0 / 1536.0),
        e5 * (3467.0 / 7680.0),
        e6 * (38081.0 / 61440.0),
    )


def _c2f_vec(
    eps: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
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


def _a3f_vec(a3x: tuple[float, float, float, float, float, float], eps: FloatArray) -> FloatArray:
    res: FloatArray = (
        (((a3x[5] * eps + a3x[4]) * eps + a3x[3]) * eps + a3x[2]) * eps + a3x[1]
    ) * eps + a3x[0]
    return res


def _c3f_vec(
    c3x: tuple[float, ...], eps: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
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


# ---------------------------------------------------------------------------
# Threading & Output Validation Helpers
# ---------------------------------------------------------------------------


def _check_threads(threads: int | None) -> None:
    if threads is not None and (
        isinstance(threads, bool) or not isinstance(threads, (int, np.integer)) or int(threads) < 1
    ):
        raise ValueError(f"threads must be an integer >= 1, got {threads!r}.")


def _effective_workers(threads: int | None, n: int) -> int:
    if threads is None or int(threads) <= 1 or n < _MIN_THREAD_WORK_ITEMS * 2:
        return 1
    actual = min(int(threads), 16, n // _MIN_THREAD_WORK_ITEMS)
    return actual if actual > 1 else 1


def _tile_aligned_ranges(total: int, workers: int, step: int) -> list[tuple[int, int]]:
    """Partition `[0, total)` strictly on multiples of `step` for 0-ULP `1T == MT` parity."""
    n_tiles = (total + step - 1) // step
    w = min(workers, n_tiles)
    ranges: list[tuple[int, int]] = []
    for i in range(w):
        t0 = (i * n_tiles) // w
        t1 = ((i + 1) * n_tiles) // w
        if t0 < t1:
            ranges.append((t0 * step, min(total, t1 * step)))
    return ranges


def _validate_out1(out: Any, expected_shape: tuple[int, ...], name: str = "out") -> FloatArray:
    if not isinstance(out, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(out).__name__}.")
    if out.dtype != _FLOAT64_DTYPE:
        raise TypeError(f"{name} must have dtype float64, got {out.dtype}.")
    if out.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {out.shape}.")
    if not out.flags.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous.")
    if not out.flags.writeable:
        raise ValueError(f"{name} must be writeable.")
    res: FloatArray = out
    return res


def _validate_out3(
    out: Any, expected_shape: tuple[int, ...]
) -> tuple[FloatArray, FloatArray, FloatArray]:
    if not isinstance(out, (tuple, list)):
        raise TypeError(f"out must be a tuple of 3 numpy.ndarrays, got {type(out).__name__}.")
    if len(out) != 3:
        raise ValueError(f"out must contain exactly 3 arrays, got {len(out)}.")
    o0 = _validate_out1(out[0], expected_shape, "out[0]")
    o1 = _validate_out1(out[1], expected_shape, "out[1]")
    o2 = _validate_out1(out[2], expected_shape, "out[2]")
    if o0 is o1 or np.may_share_memory(o0, o1):
        raise ValueError("out[0] and out[1] must not share memory.")
    if o0 is o2 or np.may_share_memory(o0, o2):
        raise ValueError("out[0] and out[2] must not share memory.")
    if o1 is o2 or np.may_share_memory(o1, o2):
        raise ValueError("out[1] and out[2] must not share memory.")
    return o0, o1, o2


def _dealias(
    inputs: tuple[FloatArray, ...], outs: tuple[FloatArray, ...]
) -> tuple[FloatArray, ...]:
    return tuple(
        arr.copy() if any(np.may_share_memory(arr, o) for o in outs) else arr for arr in inputs
    )


def _flat_slice(arr: FloatArray, view: FloatArray | None, t0: int, t1: int) -> FloatArray:
    if view is not None:
        res: FloatArray = view[t0:t1]
        return res
    return np.asarray(arr.flat[t0:t1], dtype=np.float64)


# ---------------------------------------------------------------------------
# Vectorized GeodesicLine Tile Evaluator (Direct + Uniform Sampling)
# ---------------------------------------------------------------------------


def _line_pos_tile(
    s_in: FloatArray,
    state: FloatArray,
    o_lat: FloatArray,
    o_lon: FloatArray,
    o_azi: FloatArray | None,
) -> None:
    """Branchless vectorized Karney line evaluation for a 1-D chunk `s_in`."""
    valid_s = np.isfinite(s_in)
    all_valid = bool(valid_s.all())
    s = s_in if all_valid else np.where(valid_s, s_in, 0.0)

    is_sphere = float(state[1]) == 1.0
    f1 = float(state[3])
    la1_c = 0.0 if float(state[5]) == 0.0 else float(state[5])
    lo1_w = wrap_lon180_scalar(float(state[6]))
    lon1_norm = float(state[7])
    az1_w = wrap360_scalar(float(state[8]))
    salp0 = float(state[11])
    calp0 = float(state[12])
    ssig1 = float(state[13])
    csig1 = float(state[14])
    somg1 = float(state[15])
    comg1 = float(state[16])
    inv_b_a1 = float(state[21])

    if is_sphere:
        sig12 = s * inv_b_a1
        ssig12 = np.sin(sig12)
        csig12 = np.cos(sig12)
        ssig2 = ssig1 * csig12 + csig1 * ssig12
        csig2 = csig1 * csig12 - ssig1 * ssig12
        sbet2 = calp0 * ssig2
        cbet2 = np.hypot(salp0, calp0 * csig2)
        zero_c = cbet2 == 0.0
        if bool(zero_c.any()):
            cbet2 = np.where(zero_c, _TINY, cbet2)
            csig2 = np.where(zero_c, _TINY, csig2)
        lat2 = _atan2dx_vec(sbet2, cbet2) + 0.0
        somg2 = salp0 * ssig2
        comg2 = csig2
        omg12 = np.arctan2(somg2 * comg1 - comg2 * somg1, comg2 * comg1 + somg2 * somg1)
        lon12 = omg12 * _RAD2DEG
        lon2 = _lon_to_dromic_vec(_ang_normalize_vec(lon1_norm + _ang_normalize_vec(lon12)))
    else:
        stau1 = float(state[17])
        ctau1 = float(state[18])
        b11 = float(state[22])
        a3c = float(state[23])
        b31 = float(state[24])
        tau12 = s * inv_b_a1
        st = np.sin(tau12)
        ct = np.cos(tau12)
        b12 = -_sin_cos_series_sin6_vec(
            stau1 * ct + ctau1 * st,
            ctau1 * ct - stau1 * st,
            float(state[25]),
            float(state[26]),
            float(state[27]),
            float(state[28]),
            float(state[29]),
            float(state[30]),
        )
        sig12 = tau12 - (b12 - b11)
        ssig12 = np.sin(sig12)
        csig12 = np.cos(sig12)
        ssig2 = ssig1 * csig12 + csig1 * ssig12
        csig2 = csig1 * csig12 - ssig1 * ssig12
        sbet2 = calp0 * ssig2
        cbet2 = np.hypot(salp0, calp0 * csig2)
        zero_c = cbet2 == 0.0
        if bool(zero_c.any()):
            cbet2 = np.where(zero_c, _TINY, cbet2)
            csig2 = np.where(zero_c, _TINY, csig2)
        lat2 = _atan2dx_vec(sbet2, f1 * cbet2) + 0.0
        somg2 = salp0 * ssig2
        comg2 = csig2
        omg12 = np.arctan2(somg2 * comg1 - comg2 * somg1, comg2 * comg1 + somg2 * somg1)
        b312 = (
            _sin_cos_series_sin5_vec(
                ssig2,
                csig2,
                float(state[31]),
                float(state[32]),
                float(state[33]),
                float(state[34]),
                float(state[35]),
            )
            - b31
        )
        lam12 = omg12 + a3c * (sig12 + b312)
        lon12 = lam12 * _RAD2DEG
        lon2 = _lon_to_dromic_vec(_ang_normalize_vec(lon1_norm + _ang_normalize_vec(lon12)))

    zero_s = s == 0.0
    if bool(zero_s.any()):
        lat2 = np.where(zero_s, la1_c, lat2)
        lon2 = np.where(zero_s, lo1_w, lon2)

    if o_azi is not None:
        azi2 = _azi_to_dromic_vec(_atan2dx_vec(np.full_like(csig2, salp0), calp0 * csig2))
        if bool(zero_s.any()):
            azi2 = np.where(zero_s, az1_w, azi2)
        if not all_valid:
            azi2 = np.where(valid_s, azi2, _NAN)
        np.copyto(o_azi, azi2)

    if not all_valid:
        lat2 = np.where(valid_s, lat2, _NAN)
        lon2 = np.where(valid_s, lon2, _NAN)
    np.copyto(o_lat, lat2)
    np.copyto(o_lon, lon2)


def geodesic_line_pos_array_numpy(
    s12: ArrayLike,
    state: FloatArray,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Vectorized tiled evaluation of `(lat2, lon2, azi2)` along a packed 36-float64 line state."""
    _check_threads(threads)
    s_arr = _as_float64_masked_safe(s12)
    shape = s_arr.shape
    n = s_arr.size

    if out is not None:
        o_lat, o_lon, o_azi = _validate_out3(out, shape)
        if any(np.may_share_memory(s_arr, o) for o in (o_lat, o_lon, o_azi)):
            s_arr = s_arr.copy()
    else:
        o_lat = np.empty(shape, dtype=np.float64)
        o_lon = np.empty(shape, dtype=np.float64)
        o_azi = np.empty(shape, dtype=np.float64)

    if n == 0:
        return o_lat, o_lon, o_azi
    if state.shape[0] < GEOD_LINE_LEN or float(state[0]) != 1.0:
        o_lat.fill(_NAN)
        o_lon.fill(_NAN)
        o_azi.fill(_NAN)
        return o_lat, o_lon, o_azi

    s_view = s_arr.reshape(-1) if s_arr.flags.c_contiguous else None
    fl_lat = o_lat.reshape(-1)
    fl_lon = o_lon.reshape(-1)
    fl_azi = o_azi.reshape(-1)

    def _run_range(rng: tuple[int, int]) -> None:
        lo, hi = rng
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            for t0 in range(lo, hi, _TILE):
                t1 = min(t0 + _TILE, hi)
                _line_pos_tile(
                    _flat_slice(s_arr, s_view, t0, t1),
                    state,
                    fl_lat[t0:t1],
                    fl_lon[t0:t1],
                    fl_azi[t0:t1],
                )

    workers = _effective_workers(threads, n)
    if workers > 1:
        run_in_pool(_run_range, _tile_aligned_ranges(n, workers, _TILE))
    else:
        _run_range((0, n))
    return o_lat, o_lon, o_azi


def geodesic_line_sample_uniform_numpy(
    state: FloatArray,
    n_points: int,
    step_m: float,
    include_start: bool = True,
    *,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Sample `n_points` uniformly spaced `(lats, lons)` every `step_m` meters along `state`."""
    _check_threads(threads)
    n = int(n_points)
    if n <= 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    step = float(step_m)
    if state.shape[0] < GEOD_LINE_LEN or float(state[0]) != 1.0 or not _isfinite(step):
        return np.full(n, _NAN, dtype=np.float64), np.full(n, _NAN, dtype=np.float64)
    if step == 0.0:
        la0 = 0.0 if float(state[5]) == 0.0 else float(state[5])
        lo0 = wrap_lon180_scalar(float(state[6]))
        return np.full(n, la0, dtype=np.float64), np.full(n, lo0, dtype=np.float64)

    o_lat = np.empty(n, dtype=np.float64)
    o_lon = np.empty(n, dtype=np.float64)
    idx_off = 0 if include_start else 1

    def _run_range(rng: tuple[int, int]) -> None:
        lo, hi = rng
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            for t0 in range(lo, hi, _TILE):
                t1 = min(t0 + _TILE, hi)
                s_chunk = np.arange(t0 + idx_off, t1 + idx_off, dtype=np.float64) * step
                _line_pos_tile(s_chunk, state, o_lat[t0:t1], o_lon[t0:t1], None)

    workers = _effective_workers(threads, n)
    if workers > 1:
        run_in_pool(_run_range, _tile_aligned_ranges(n, workers, _TILE))
    else:
        _run_range((0, n))
    return o_lat, o_lon


# ---------------------------------------------------------------------------
# Vectorized Direct Geodesic Kernel (Branchless Clenshaw + Sphere Fast Path)
# ---------------------------------------------------------------------------


class _Course(NamedTuple):
    """What a direct problem finds out about the geodesic, for the slopes of its results.

    All angles come as sine and cosine.
    """

    valid: Any
    azi1: tuple[Any, Any]
    azi0: tuple[Any, Any]
    """The azimuth at the equator."""
    beta1: tuple[Any, Any]
    beta2: tuple[Any, Any]
    """Reduced latitudes."""
    k2: Any
    eps: Any
    sigma1: tuple[Any, Any]
    sigma2: tuple[Any, Any]
    """Arcs from the equator."""
    sigma12: Any
    turn12: tuple[Any, Any]


def _direct_tile(
    la1_in: FloatArray,
    lo1_in: FloatArray,
    az1_in: FloatArray,
    s12_in: FloatArray,
    ell: GeodesicEllipsoidParams,
    o_lat: FloatArray,
    o_lon: FloatArray,
    o_azi: FloatArray,
) -> _Course:
    """Branchless vectorized Karney (2013) direct geodesic tile."""
    valid = (
        (np.abs(la1_in) <= 90.0) & np.isfinite(lo1_in) & np.isfinite(az1_in) & np.isfinite(s12_in)
    )
    all_valid = bool(valid.all())
    if all_valid:
        la1, lo1, az1, s12 = la1_in, lo1_in, az1_in, s12_in
    else:
        la1 = np.where(valid, la1_in, 0.0)
        lo1 = np.where(valid, lo1_in, 0.0)
        az1 = np.where(valid, az1_in, 0.0)
        s12 = np.where(valid, s12_in, 0.0)

    salp1, calp1 = _sincosdx_vec(_ang_round_vec(_ang_normalize_vec(az1)))
    sbet1, cbet1 = _sincosdx_vec(_ang_round_vec(la1))
    if not ell.is_sphere:
        sbet1 = sbet1 * ell.f1
        r_bet = np.hypot(sbet1, cbet1)
        sbet1 = sbet1 / r_bet
        cbet1 = cbet1 / r_bet
    cbet1 = np.maximum(cbet1, _TINY)

    salp0 = salp1 * cbet1
    calp0 = np.hypot(calp1, salp1 * sbet1)

    ssig1 = sbet1
    somg1 = salp0 * sbet1
    csig1 = np.where((sbet1 != 0.0) | (calp1 != 0.0), cbet1 * calp1, 1.0)
    comg1 = csig1
    r_sig = np.hypot(ssig1, csig1)
    ssig1 = ssig1 / r_sig
    csig1 = csig1 / r_sig
    r_omg = np.hypot(somg1, comg1)
    somg1 = somg1 / r_omg
    comg1 = comg1 / r_omg

    k2: Any = 0.0
    eps: Any = 0.0
    if ell.is_sphere:
        sig12 = s12 / ell.a
        ssig12 = np.sin(sig12)
        csig12 = np.cos(sig12)
        ssig2 = ssig1 * csig12 + csig1 * ssig12
        csig2 = csig1 * csig12 - ssig1 * ssig12
        sbet2 = calp0 * ssig2
        cbet2 = np.hypot(salp0, calp0 * csig2)
        zero_c = cbet2 == 0.0
        if bool(zero_c.any()):
            cbet2 = np.where(zero_c, _TINY, cbet2)
            csig2 = np.where(zero_c, _TINY, csig2)
        lat2 = _atan2dx_vec(sbet2, cbet2) + 0.0
        somg2 = salp0 * ssig2
        comg2 = csig2
        omg12 = np.arctan2(somg2 * comg1 - comg2 * somg1, comg2 * comg1 + somg2 * somg1)
        lon12 = omg12 * _RAD2DEG
        lon2 = _lon_to_dromic_vec(
            _ang_normalize_vec(_ang_normalize_vec(lo1) + _ang_normalize_vec(lon12))
        )
        azi2 = _azi_to_dromic_vec(_atan2dx_vec(salp0, calp0 * csig2))
    else:
        k2 = calp0 * calp0 * ell.ep2
        eps = k2 / (2.0 * (1.0 + np.sqrt(1.0 + k2)) + k2)
        a1m1 = _a1m1f_vec(eps)
        c1_0, c1_1, c1_2, c1_3, c1_4, c1_5 = _c1f_vec(eps)
        b11 = _sin_cos_series_sin6_vec(ssig1, csig1, c1_0, c1_1, c1_2, c1_3, c1_4, c1_5)
        sb = np.sin(b11)
        cb = np.cos(b11)
        stau1 = ssig1 * cb + csig1 * sb
        ctau1 = csig1 * cb - ssig1 * sb
        cp_0, cp_1, cp_2, cp_3, cp_4, cp_5 = _c1pf_vec(eps)
        c3_0, c3_1, c3_2, c3_3, c3_4 = _c3f_vec(ell.c3x, eps)
        a3c = (-ell.f) * salp0 * _a3f_vec(ell.a3x, eps)
        b31 = _sin_cos_series_sin5_vec(ssig1, csig1, c3_0, c3_1, c3_2, c3_3, c3_4)

        tau12 = s12 / (ell.b * (1.0 + a1m1))
        st = np.sin(tau12)
        ct = np.cos(tau12)
        b12 = -_sin_cos_series_sin6_vec(
            stau1 * ct + ctau1 * st,
            ctau1 * ct - stau1 * st,
            cp_0,
            cp_1,
            cp_2,
            cp_3,
            cp_4,
            cp_5,
        )
        sig12 = tau12 - (b12 - b11)
        ssig12 = np.sin(sig12)
        csig12 = np.cos(sig12)

        ssig2 = ssig1 * csig12 + csig1 * ssig12
        csig2 = csig1 * csig12 - ssig1 * ssig12
        sbet2 = calp0 * ssig2
        cbet2 = np.hypot(salp0, calp0 * csig2)
        zero_c = cbet2 == 0.0
        if bool(zero_c.any()):
            cbet2 = np.where(zero_c, _TINY, cbet2)
            csig2 = np.where(zero_c, _TINY, csig2)

        lat2 = _atan2dx_vec(sbet2, ell.f1 * cbet2) + 0.0
        somg2 = salp0 * ssig2
        comg2 = csig2
        omg12 = np.arctan2(somg2 * comg1 - comg2 * somg1, comg2 * comg1 + somg2 * somg1)
        b312 = _sin_cos_series_sin5_vec(ssig2, csig2, c3_0, c3_1, c3_2, c3_3, c3_4) - b31
        lam12 = omg12 + a3c * (sig12 + b312)
        lon12 = lam12 * _RAD2DEG
        lon2 = _lon_to_dromic_vec(
            _ang_normalize_vec(_ang_normalize_vec(lo1) + _ang_normalize_vec(lon12))
        )
        azi2 = _azi_to_dromic_vec(_atan2dx_vec(salp0, calp0 * csig2))

    zero_s = s12 == 0.0
    if bool(zero_s.any()):
        lat2 = np.where(zero_s, la1 + 0.0, lat2)
        lon2 = np.where(zero_s, _lon_to_dromic_vec(_ang_normalize_vec(lo1)), lon2)
        az1_w = np.mod(az1, 360.0)
        az1_w = np.where(az1_w >= 360.0, 0.0, az1_w) + 0.0
        azi2 = np.where(zero_s, az1_w, azi2)

    if not all_valid:
        lat2 = np.where(valid, lat2, _NAN)
        lon2 = np.where(valid, lon2, _NAN)
        azi2 = np.where(valid, azi2, _NAN)

    np.copyto(o_lat, lat2)
    np.copyto(o_lon, lon2)
    np.copyto(o_azi, azi2)
    return _Course(
        valid,
        (salp1, calp1),
        (salp0, calp0),
        (sbet1, cbet1),
        (sbet2, cbet2),
        k2,
        eps,
        (ssig1, csig1),
        (ssig2, csig2),
        sig12,
        (ssig12, csig12),
    )


_AT_POLE: float = 1e-15
"""Cosines of the reduced latitude up to which a point is a pole."""


class _Spread(NamedTuple):
    """How neighboring geodesics spread from the start to the end."""

    length: Any
    """Reduced length over the polar semi-axis."""
    scale12: Any
    scale21: Any
    turn: Any
    """The curvature that turns the azimuth."""


def _spread(way: _Course, ell: GeodesicEllipsoidParams) -> _Spread:
    (s1, c1), (s2, c2), (sin, cos) = way.sigma1, way.sigma2, way.turn12
    if ell.is_sphere:
        return _Spread(sin, cos, cos, sin)
    a1, a2 = _a1m1f_vec(way.eps), _a2m1f_vec(way.eps)
    pairs = zip(_c1f_vec(way.eps), _c2f_vec(way.eps), strict=True)
    waves = [(1.0 + a1) * first - (1.0 + a2) * second for first, second in pairs]
    j = _sin_cos_series_sin6_vec(s2, c2, *waves) - _sin_cos_series_sin6_vec(s1, c1, *waves)
    j += (a1 - a2) * way.sigma12
    dn1, dn2 = np.sqrt(1.0 + way.k2 * s1 * s1), np.sqrt(1.0 + way.k2 * s2 * s2)
    rise = way.k2 * sin * (s1 * c2 + c1 * s2) / (dn1 + dn2)
    return _Spread(
        dn1 * sin + rise * c1 * s2 - c1 * c2 * j,
        cos + s1 * (rise * s2 - c2 * j) / dn1,
        cos - s2 * (rise * s1 - c1 * j) / dn2,
        (dn1 * sin - rise * c2 * s1 - s1 * s2 * j) / (dn1 * dn2),
    )


def _direct_slopes(way: _Course, ell: GeodesicEllipsoidParams) -> list[FloatArray]:
    """Slopes of the latitude, the longitude, and the azimuth at the end of a geodesic.

    Each of them has slopes for the latitude and the azimuth at the start, both per degree, and for
    the length, in degrees per meter (`docs/derivation.md`, Section 5.6).
    """
    (sbet1, _), (sbet2, cbet2) = way.beta1, way.beta2
    c2 = way.sigma2[1]
    length, scale12, scale21, turn = _spread(way, ell)

    # Radii of curvature of the meridian over a (1 - f)^2
    radius1 = (1.0 + ell.ep2 * sbet1 * sbet1) ** 1.5
    w2 = np.sqrt(1.0 + ell.ep2 * sbet2 * sbet2)
    radius2 = w2 * w2 * w2
    salp1, calp1 = way.azi1
    salp2, calp2 = way.azi0[0] / cbet2, way.azi0[1] * c2 / cbet2
    # Motion of the end along and across the geodesic when the start moves to the north
    north = calp1 * calp2 + salp1 * scale12 * salp2
    east = calp1 * salp2 - salp1 * scale12 * calp2
    f1, per_meter = ell.f1, _RAD2DEG / ell.a
    lats = [
        radius1 * north / radius2,
        -length * salp2 / (f1 * radius2),
        calp2 / radius2 * (per_meter / (f1 * f1)),
    ]
    lons = [
        f1 * f1 * radius1 * east / cbet2,
        f1 * length * calp2 / cbet2,
        salp2 / cbet2 * per_meter,
    ]
    # The azimuth turns against the meridians, and with them
    sin_phi2 = sbet2 / (f1 * w2)
    azis = [
        f1 * radius1 * salp1 * turn + sin_phi2 * lons[0],
        scale21 + sin_phi2 * lons[1],
        sin_phi2 * lons[2],
    ]
    found = lats + lons + azis
    known = way.valid & (cbet2 >= _AT_POLE)
    return found if known.all() else [np.where(known, v, 0.0) for v in found]


# ---------------------------------------------------------------------------
# Vectorized Inverse Geodesic Kernel (Karney Newton + Exact Scalar Fallback)
# ---------------------------------------------------------------------------


def _inverse_tile_sphere(
    la1_in: FloatArray,
    lo1_in: FloatArray,
    la2_in: FloatArray,
    lo2_in: FloatArray,
    ell: GeodesicEllipsoidParams,
    o_az1: FloatArray | None,
    o_az2: FloatArray | None,
    o_s12: FloatArray | None,
) -> None:
    """Exact branchless vectorized spherical inverse tile."""
    valid = (
        (np.abs(la1_in) <= 90.0)
        & (np.abs(la2_in) <= 90.0)
        & np.isfinite(lo1_in)
        & np.isfinite(lo2_in)
    )
    all_valid = bool(valid.all())
    if all_valid:
        la1, lo1, la2, lo2 = la1_in, lo1_in, la2_in, lo2_in
    else:
        la1 = np.where(valid, la1_in, 0.0)
        lo1 = np.where(valid, lo1_in, 0.0)
        la2 = np.where(valid, la2_in, 0.0)
        lo2 = np.where(valid, lo2_in, 0.0)

    lon12_raw, lon12s_raw = _ang_diff_geod_vec(lo1, lo2)
    lonsign = np.where(np.signbit(lon12_raw), -1.0, 1.0)
    lon12 = lonsign * _ang_round_vec(lon12_raw)
    lon12s = _ang_round_vec((180.0 - lon12) - lonsign * lon12s_raw)
    lam12 = lon12 * _DEG2RAD

    gt90 = lon12 > 90.0
    ang_sc = np.where(gt90, lon12s, lon12)
    slam12, clam12_raw = _sincosdx_vec(ang_sc)
    clam12 = np.where(gt90, -clam12_raw, clam12_raw)

    lat1 = _ang_round_vec(la1)
    lat2 = _ang_round_vec(la2)
    swap = np.abs(lat1) < np.abs(lat2)
    swapp = np.where(swap, -1.0, 1.0)
    lonsign = np.where(swap, -lonsign, lonsign)
    lat1_s = np.where(swap, lat2, lat1)
    lat2_s = np.where(swap, lat1, lat2)
    latsign = np.where(np.signbit(lat1_s), 1.0, -1.0)
    lat1_c = lat1_s * latsign
    lat2_c = lat2_s * latsign

    sbet1, cbet1 = _sincosdx_vec(lat1_c)
    cbet1 = np.maximum(cbet1, _TINY)
    sbet2, cbet2 = _sincosdx_vec(lat2_c)
    cbet2 = np.maximum(cbet2, _TINY)

    cond_c = cbet1 < -sbet1
    sbet2 = np.where(cond_c & (cbet2 == cbet1), np.copysign(sbet1, sbet2), sbet2)
    cbet2 = np.where((~cond_c) & (np.abs(sbet2) == -sbet1), cbet1, cbet2)

    meridian = (lat1_c == -90.0) | (slam12 == 0.0)
    equator = (~meridian) & (sbet1 == 0.0)

    sbet12 = sbet2 * cbet1 - cbet2 * sbet1
    sbet12a = sbet2 * cbet1 + cbet2 * sbet1
    salp1_g = cbet2 * slam12
    calp1_g = np.where(
        clam12 >= 0.0,
        sbet12 + cbet2 * sbet1 * (slam12 * slam12) / np.where(clam12 >= 0.0, 1.0 + clam12, 1.0),
        sbet12a - cbet2 * sbet1 * (slam12 * slam12) / np.where(clam12 < 0.0, 1.0 - clam12, 1.0),
    )
    ssig12_g = np.hypot(salp1_g, calp1_g)
    csig12_g = sbet1 * sbet2 + cbet1 * cbet2 * clam12
    sig12_g = np.arctan2(ssig12_g, csig12_g)

    # Meridian arc length
    csig1_m = clam12 * cbet1
    csig2_m = cbet2
    sig12_m = np.arctan2(
        np.maximum(csig1_m * sbet2 - sbet1 * csig2_m, 0.0),
        csig1_m * csig2_m + sbet1 * sbet2,
    )
    sig12_m = np.where(sig12_m < 3.0 * _TINY, 0.0, sig12_m)

    sig12 = np.where(meridian, sig12_m, np.where(equator, lam12, sig12_g))

    if o_s12 is not None:
        s12 = (ell.a * sig12) + 0.0
        if not all_valid:
            s12 = np.where(valid, s12, _NAN)
        np.copyto(o_s12, s12)

    if o_az1 is not None or o_az2 is not None:
        r1 = np.hypot(salp1_g, calp1_g)
        r1_safe = np.where(r1 > 0.0, r1, 1.0)
        salp1_n = salp1_g / r1_safe
        calp1_n = calp1_g / r1_safe

        salp2_g = cbet1 * slam12
        calp2_g = sbet12 - cbet1 * sbet2 * np.where(
            clam12 >= 0.0,
            (slam12 * slam12) / np.where(clam12 >= 0.0, 1.0 + clam12, 1.0),
            1.0 - clam12,
        )
        r2 = np.hypot(salp2_g, calp2_g)
        r2_safe = np.where(r2 > 0.0, r2, 1.0)
        salp2_n = salp2_g / r2_safe
        calp2_n = calp2_g / r2_safe

        salp1 = np.where(meridian, slam12, np.where(equator, 1.0, salp1_n))
        calp1 = np.where(meridian, clam12, np.where(equator, 0.0, calp1_n))
        salp2 = np.where(meridian, 0.0, np.where(equator, 1.0, salp2_n))
        calp2 = np.where(meridian, 1.0, np.where(equator, 0.0, calp2_n))

        s1_f = np.where(swap, salp2, salp1) * (swapp * lonsign)
        c1_f = np.where(swap, calp2, calp1) * (swapp * latsign)
        if o_az1 is not None:
            az1 = _azi_to_dromic_vec(_atan2dx_vec(s1_f, c1_f))
            if not all_valid:
                az1 = np.where(valid, az1, _NAN)
            np.copyto(o_az1, az1)
        if o_az2 is not None:
            s2_f = np.where(swap, salp1, salp2) * (swapp * lonsign)
            c2_f = np.where(swap, calp1, calp2) * (swapp * latsign)
            az2 = _azi_to_dromic_vec(_atan2dx_vec(s2_f, c2_f))
            if not all_valid:
                az2 = np.where(valid, az2, _NAN)
            np.copyto(o_az2, az2)


def _inverse_tile_samples(
    la1: FloatArray,
    lo1: FloatArray,
    la2: FloatArray,
    lo2: FloatArray,
    ell: GeodesicEllipsoidParams,
    wanted: Wanted,
    out: dict[str, FloatArray],
) -> None:
    """Fills the arrays in `out` without iteration, for `ell.inverse`."""
    outmask = (
        OUT_DISTANCE
        | (OUT_AZIMUTH if wanted.azimuths else 0)
        | (OUT_REDUCEDLENGTH | OUT_GEODESICSCALE if wanted.scales else 0)
        | (OUT_AREA if wanted.area else 0)
    )
    for i in solve_arrays(la1, lo1, la2, lo2, ell, wanted, out).tolist():
        q = float(la1[i]), float(lo1[i]), float(la2[i]), float(lo2[i])
        r = _gen_inverse_scalar(ell, *q, outmask)
        for name, array in out.items():
            value = getattr(r, name)
            array[i] = _azi_to_dromic(value) if name in ("azi1", "azi2") else value


def _inverse_tile(
    la1_in: FloatArray,
    lo1_in: FloatArray,
    la2_in: FloatArray,
    lo2_in: FloatArray,
    ell: GeodesicEllipsoidParams,
    o_az1: FloatArray | None,
    o_az2: FloatArray | None,
    o_s12: FloatArray | None,
) -> None:
    """Vectorized Karney (2013) inverse tile with exact scalar fallback on edge cases."""
    if ell.is_sphere:
        _inverse_tile_sphere(la1_in, lo1_in, la2_in, lo2_in, ell, o_az1, o_az2, o_s12)
        return
    if ell.inverse is not None:
        columns = {"azi1": o_az1, "azi2": o_az2, "s12": o_s12}
        out = {name: array for name, array in columns.items() if array is not None}
        wanted = Wanted(azimuths=o_az1 is not None or o_az2 is not None)
        _inverse_tile_samples(la1_in, lo1_in, la2_in, lo2_in, ell, wanted, out)
        return

    n = la1_in.shape[0]
    valid = (
        (np.abs(la1_in) <= 90.0)
        & (np.abs(la2_in) <= 90.0)
        & np.isfinite(lo1_in)
        & np.isfinite(lo2_in)
    )
    all_valid = bool(valid.all())
    if all_valid:
        la1, lo1, la2, lo2 = la1_in, lo1_in, la2_in, lo2_in
    else:
        la1 = np.where(valid, la1_in, 0.0)
        lo1 = np.where(valid, lo1_in, 0.0)
        la2 = np.where(valid, la2_in, 0.0)
        lo2 = np.where(valid, lo2_in, 0.0)

    lon12_raw, lon12s_raw = _ang_diff_geod_vec(lo1, lo2)
    lonsign = np.where(np.signbit(lon12_raw), -1.0, 1.0)
    lon12 = lonsign * _ang_round_vec(lon12_raw)
    lon12s = _ang_round_vec((180.0 - lon12) - lonsign * lon12s_raw)
    lam12 = lon12 * _DEG2RAD

    gt90 = lon12 > 90.0
    ang_sc = np.where(gt90, lon12s, lon12)
    slam12, clam12_raw = _sincosdx_vec(ang_sc)
    clam12 = np.where(gt90, -clam12_raw, clam12_raw)

    lat1 = _ang_round_vec(la1)
    lat2 = _ang_round_vec(la2)
    swap = np.abs(lat1) < np.abs(lat2)
    swapp = np.where(swap, -1.0, 1.0)
    lonsign = np.where(swap, -lonsign, lonsign)
    lat1_s = np.where(swap, lat2, lat1)
    lat2_s = np.where(swap, lat1, lat2)
    latsign = np.where(np.signbit(lat1_s), 1.0, -1.0)
    lat1_c = lat1_s * latsign
    lat2_c = lat2_s * latsign

    sbet1, cbet1 = _sincosdx_vec(lat1_c)
    sbet1 = sbet1 * ell.f1
    rb1 = np.hypot(sbet1, cbet1)
    sbet1 = sbet1 / rb1
    cbet1 = np.maximum(cbet1 / rb1, _TINY)

    sbet2, cbet2 = _sincosdx_vec(lat2_c)
    sbet2 = sbet2 * ell.f1
    rb2 = np.hypot(sbet2, cbet2)
    sbet2 = sbet2 / rb2
    cbet2 = np.maximum(cbet2 / rb2, _TINY)

    cond_c = cbet1 < -sbet1
    sbet2 = np.where(cond_c & (cbet2 == cbet1), np.copysign(sbet1, sbet2), sbet2)
    cbet2 = np.where((~cond_c) & (np.abs(sbet2) == -sbet1), cbet1, cbet2)

    dn1 = np.sqrt(1.0 + ell.ep2 * sbet1 * sbet1)
    dn2 = np.sqrt(1.0 + ell.ep2 * sbet2 * sbet2)

    meridian = (lat1_c == -90.0) | (slam12 == 0.0)
    equator = (~meridian) & (sbet1 == 0.0) & ((ell.f <= 0.0) | (lon12s >= ell.f * 180.0))

    # InverseStart spherical approximation (for oblique + shortline classification)
    sbet12 = sbet2 * cbet1 - cbet2 * sbet1
    cbet12 = cbet2 * cbet1 + sbet2 * sbet1
    sbet12a = sbet2 * cbet1 + cbet2 * sbet1
    shortline = (cbet12 >= 0.0) & (sbet12 < 0.5) & (cbet2 * lam12 < 0.5)

    sbetm2 = (sbet1 + sbet2) * (sbet1 + sbet2)
    denom_m = sbetm2 + (cbet1 + cbet2) * (cbet1 + cbet2)
    sbetm2 = sbetm2 / np.where(denom_m > 0.0, denom_m, 1.0)
    dnm = np.where(shortline, np.sqrt(1.0 + ell.ep2 * sbetm2), 1.0)
    omg12_sh = lam12 / (ell.f1 * dnm)
    somg12 = np.where(shortline, np.sin(omg12_sh), slam12)
    comg12 = np.where(shortline, np.cos(omg12_sh), clam12)

    salp1_0 = cbet2 * somg12
    calp1_0 = np.where(
        comg12 >= 0.0,
        sbet12 + cbet2 * sbet1 * (somg12 * somg12) / np.where(comg12 >= 0.0, 1.0 + comg12, 1.0),
        sbet12a - cbet2 * sbet1 * (somg12 * somg12) / np.where(comg12 < 0.0, 1.0 - comg12, 1.0),
    )
    ssig12_0 = np.hypot(salp1_0, calp1_0)
    csig12_0 = sbet1 * sbet2 + cbet1 * cbet2 * comg12

    short_fast = (~meridian) & (~equator) & shortline & (ssig12_0 < ell.etol2)
    near_antipodal = (
        (~meridian)
        & (~equator)
        & (~short_fast)
        & (csig12_0 < 0.0)
        & (ssig12_0 < 6.0 * abs(ell.n) * _PI * cbet1 * cbet1)
    )

    fallback = valid & near_antipodal
    oblique = valid & (~meridian) & (~equator) & (~short_fast) & (~near_antipodal)

    s12_res = np.zeros(n, dtype=np.float64)
    salp1_res = np.zeros(n, dtype=np.float64)
    calp1_res = np.zeros(n, dtype=np.float64)
    salp2_res = np.zeros(n, dtype=np.float64)
    calp2_res = np.zeros(n, dtype=np.float64)

    # 1. Meridian lanes (vectorized; prolate conjugate points routed to scalar fallback)
    if bool((valid & meridian).any()):
        m_idx = np.flatnonzero(valid & meridian)
        sb1_m = sbet1[m_idx]
        cb1_m = cbet1[m_idx]
        sb2_m = sbet2[m_idx]
        cb2_m = cbet2[m_idx]
        ca1_m = clam12[m_idx]
        sa1_m = slam12[m_idx]
        cs1_m = ca1_m * cb1_m
        cs2_m = cb2_m
        sig_m = np.arctan2(
            np.maximum(cs1_m * sb2_m - sb1_m * cs2_m, 0.0), cs1_m * cs2_m + sb1_m * sb2_m
        )
        a1_m = _a1m1f(ell.n)
        c1_m = _c1f(ell.n)
        b1_m = _sin_cos_series_sin6_vec(
            sb2_m, cs2_m, c1_m[0], c1_m[1], c1_m[2], c1_m[3], c1_m[4], c1_m[5]
        ) - _sin_cos_series_sin6_vec(
            sb1_m, cs1_m, c1_m[0], c1_m[1], c1_m[2], c1_m[3], c1_m[4], c1_m[5]
        )
        ab1_m = (1.0 + a1_m) * b1_m
        s12b_m = (1.0 + a1_m) * sig_m + ab1_m

        if ell.f < 0.0 and bool((sig_m >= 1.0).any()):
            # Check reduced length m12b >= 0 on prolate ellipsoids
            a2_m = _a2m1f(ell.n)
            c2_m = _c2f(ell.n)
            b2_m = _sin_cos_series_sin6_vec(
                sb2_m, cs2_m, c2_m[0], c2_m[1], c2_m[2], c2_m[3], c2_m[4], c2_m[5]
            ) - _sin_cos_series_sin6_vec(
                sb1_m, cs1_m, c2_m[0], c2_m[1], c2_m[2], c2_m[3], c2_m[4], c2_m[5]
            )
            j12_m = (a1_m - a2_m) * sig_m + (ab1_m - (1.0 + a2_m) * b2_m)
            m12b_m = (
                dn2[m_idx] * (cs1_m * sb2_m) - dn1[m_idx] * (sb1_m * cs2_m) - cs1_m * cs2_m * j12_m
            )
            bad_prolate = (sig_m >= 1.0) & (m12b_m < 0.0)
            if bool(bad_prolate.any()):
                fallback[m_idx[bad_prolate]] = True

        tiny_m = sig_m < 3.0 * _TINY
        s12_res[m_idx] = np.where(tiny_m, 0.0, s12b_m * ell.b)
        salp1_res[m_idx] = sa1_m
        calp1_res[m_idx] = ca1_m
        salp2_res[m_idx] = 0.0
        calp2_res[m_idx] = 1.0

    # 2. Equatorial lanes
    if bool((valid & equator).any()):
        e_idx = np.flatnonzero(valid & equator)
        s12_res[e_idx] = ell.a * lam12[e_idx]
        salp1_res[e_idx] = 1.0
        calp1_res[e_idx] = 0.0
        salp2_res[e_idx] = 1.0
        calp2_res[e_idx] = 0.0

    # 3. Short-line lanes
    if bool((valid & short_fast).any()):
        sh_idx = np.flatnonzero(valid & short_fast)
        s1_s = salp1_0[sh_idx]
        c1_s = calp1_0[sh_idx]
        pos_s = s1_s > 0.0
        r1_s = np.hypot(s1_s, c1_s)
        r1_s = np.where(r1_s > 0.0, r1_s, 1.0)
        salp1_res[sh_idx] = np.where(pos_s, s1_s / r1_s, 1.0)
        calp1_res[sh_idx] = np.where(pos_s, c1_s / r1_s, 0.0)

        som_s = somg12[sh_idx]
        com_s = comg12[sh_idx]
        s2_s = cbet1[sh_idx] * som_s
        c2_s = sbet12[sh_idx] - cbet1[sh_idx] * sbet2[sh_idx] * np.where(
            com_s >= 0.0,
            (som_s * som_s) / np.where(com_s >= 0.0, 1.0 + com_s, 1.0),
            1.0 - com_s,
        )
        r2_s = np.hypot(s2_s, c2_s)
        r2_s = np.where(r2_s > 0.0, r2_s, 1.0)
        salp2_res[sh_idx] = s2_s / r2_s
        calp2_res[sh_idx] = c2_s / r2_s
        sig_s = np.arctan2(ssig12_0[sh_idx], csig12_0[sh_idx])
        s12_res[sh_idx] = sig_s * dnm[sh_idx] * ell.b

    # 4. General oblique vectorized Karney Newton with active-index compaction
    if bool(oblique.any()):
        ob_idx = np.flatnonzero(oblique)
        sb1 = sbet1[ob_idx]
        cb1 = cbet1[ob_idx]
        d1 = dn1[ob_idx]
        sb2 = sbet2[ob_idx]
        cb2 = cbet2[ob_idx]
        d2 = dn2[ob_idx]
        sl0 = slam12[ob_idx]
        cl0 = clam12[ob_idx]

        s1 = salp1_0[ob_idx]
        c1 = calp1_0[ob_idx]
        pos1 = s1 > 0.0
        r1 = np.hypot(s1, c1)
        r1 = np.where(r1 > 0.0, r1, 1.0)
        sa1 = np.where(pos1, s1 / r1, 1.0)
        ca1 = np.where(pos1, c1 / r1, 0.0)

        m_ob = ob_idx.shape[0]
        sa2_out = np.empty(m_ob, dtype=np.float64)
        ca2_out = np.empty(m_ob, dtype=np.float64)
        sig_out = np.empty(m_ob, dtype=np.float64)
        ss1_out = np.empty(m_ob, dtype=np.float64)
        cs1_out = np.empty(m_ob, dtype=np.float64)
        ss2_out = np.empty(m_ob, dtype=np.float64)
        cs2_out = np.empty(m_ob, dtype=np.float64)
        eps_out = np.empty(m_ob, dtype=np.float64)
        tripn = np.zeros(m_ob, dtype=np.bool_)

        act = np.arange(m_ob, dtype=np.intp)
        diff_bet = np.where(cb1 < -sb1, (cb2 - cb1) * (cb1 + cb2), (sb1 - sb2) * (sb1 + sb2))
        same_lat_sym = (cb2 == cb1) & (np.abs(sb2) == -sb1)

        for _ in range(_MAX_VEC_NEWTON_IT):
            if act.shape[0] == 0:
                break
            sb1_a = sb1[act]
            cb1_a = cb1[act]
            d1_a = d1[act]
            sb2_a = sb2[act]
            cb2_a = cb2[act]
            d2_a = d2[act]
            sl0_a = sl0[act]
            cl0_a = cl0[act]
            sa1_a = sa1[act]
            ca1_a = ca1[act]
            ca1_eff = np.where((sb1_a == 0.0) & (ca1_a == 0.0), -_TINY, ca1_a)

            sa0 = sa1_a * cb1_a
            ca0 = np.hypot(ca1_eff, sa1_a * sb1_a)
            ca1cb1 = ca1_eff * cb1_a
            rs1 = np.hypot(sb1_a, ca1cb1)
            ss1_a = sb1_a / rs1
            cs1_a = ca1cb1 / rs1
            so1 = sa0 * sb1_a
            co1 = ca1cb1

            sa2_a = np.where(cb2_a != cb1_a, sa0 / cb2_a, sa1_a)
            rad_c2 = np.maximum(ca1cb1 * ca1cb1 + diff_bet[act], 0.0)
            ca2_a = np.where(same_lat_sym[act], np.abs(ca1_eff), np.sqrt(rad_c2) / cb2_a)

            ca2cb2 = ca2_a * cb2_a
            rs2 = np.hypot(sb2_a, ca2cb2)
            ss2_a = sb2_a / rs2
            cs2_a = ca2cb2 / rs2
            so2 = sa0 * sb2_a
            co2 = ca2cb2

            sig_a = np.arctan2(
                np.maximum(cs1_a * ss2_a - ss1_a * cs2_a, 0.0), cs1_a * cs2_a + ss1_a * ss2_a
            )
            so12 = np.maximum(co1 * so2 - so1 * co2, 0.0)
            co12 = co1 * co2 + so1 * so2
            eta = np.arctan2(so12 * cl0_a - co12 * sl0_a, co12 * cl0_a + so12 * sl0_a)

            k2_a = ca0 * ca0 * ell.ep2
            eps_a = k2_a / (2.0 * (1.0 + np.sqrt(1.0 + k2_a)) + k2_a)
            c3_0, c3_1, c3_2, c3_3, c3_4 = _c3f_vec(ell.c3x, eps_a)
            b312 = _sin_cos_series_sin5_vec(
                ss2_a, cs2_a, c3_0, c3_1, c3_2, c3_3, c3_4
            ) - _sin_cos_series_sin5_vec(ss1_a, cs1_a, c3_0, c3_1, c3_2, c3_3, c3_4)
            domg = (-ell.f) * _a3f_vec(ell.a3x, eps_a) * sa0 * (sig_a + b312)
            v = eta + domg

            tol_a = np.where(tripn[act], 8.0 * _TOL0, _TOL0)
            conv = np.abs(v) < tol_a
            if bool(conv.any()):
                done = act[conv]
                sa2_out[done] = sa2_a[conv]
                ca2_out[done] = ca2_a[conv]
                sig_out[done] = sig_a[conv]
                ss1_out[done] = ss1_a[conv]
                cs1_out[done] = cs1_a[conv]
                ss2_out[done] = ss2_a[conv]
                cs2_out[done] = cs2_a[conv]
                eps_out[done] = eps_a[conv]

            keep = ~conv
            if not bool(keep.any()):
                act = act[:0]
                break

            # Compute dlambda12/dalpha1 only on remaining active lanes
            act_k = act[keep]
            v_k = v[keep]
            sa1_k = sa1_a[keep]
            ca1_k = ca1_a[keep]
            ca2_k = ca2_a[keep]
            cb2_k = cb2_a[keep]
            sb1_k = sb1_a[keep]
            d1_k = d1_a[keep]
            d2_k = d2_a[keep]
            sig_k = sig_a[keep]
            ss1_k = ss1_a[keep]
            cs1_k = cs1_a[keep]
            ss2_k = ss2_a[keep]
            cs2_k = cs2_a[keep]
            eps_k = eps_a[keep]

            a1_k = _a1m1f_vec(eps_k)
            c1_0, c1_1, c1_2, c1_3, c1_4, c1_5 = _c1f_vec(eps_k)
            b1_k = _sin_cos_series_sin6_vec(
                ss2_k, cs2_k, c1_0, c1_1, c1_2, c1_3, c1_4, c1_5
            ) - _sin_cos_series_sin6_vec(ss1_k, cs1_k, c1_0, c1_1, c1_2, c1_3, c1_4, c1_5)
            a2_k = _a2m1f_vec(eps_k)
            c2_0, c2_1, c2_2, c2_3, c2_4, c2_5 = _c2f_vec(eps_k)
            b2_k = _sin_cos_series_sin6_vec(
                ss2_k, cs2_k, c2_0, c2_1, c2_2, c2_3, c2_4, c2_5
            ) - _sin_cos_series_sin6_vec(ss1_k, cs1_k, c2_0, c2_1, c2_2, c2_3, c2_4, c2_5)
            j12_k = (a1_k - a2_k) * sig_k + ((1.0 + a1_k) * b1_k - (1.0 + a2_k) * b2_k)
            m12b_k = d2_k * (cs1_k * ss2_k) - d1_k * (ss1_k * cs2_k) - cs1_k * cs2_k * j12_k

            ca2_z = ca2_k == 0.0
            dv_gen = m12b_k * ell.f1 / np.where(ca2_z, 1.0, ca2_k * cb2_k)
            dv_z = -2.0 * ell.f1 * d1_k / np.where(sb1_k != 0.0, sb1_k, 1.0)
            dv = np.where(ca2_z, dv_z, dv_gen)

            good_dv = np.isfinite(dv) & (dv > 0.0)
            dalp1 = np.where(good_dv, -v_k / np.where(good_dv, dv, 1.0), 0.0)
            good_step = good_dv & (np.abs(dalp1) < _PI)
            sd = np.sin(dalp1)
            cd = np.cos(dalp1)
            nsa1 = sa1_k * cd + ca1_k * sd
            nca1 = ca1_k * cd - sa1_k * sd
            step_ok = good_step & (nsa1 > 0.0)

            if not bool(step_ok.all()):
                fallback[ob_idx[act_k[~step_ok]]] = True
                act_k = act_k[step_ok]
                if act_k.shape[0] == 0:
                    act = act_k
                    break
                nsa1 = nsa1[step_ok]
                nca1 = nca1[step_ok]
                v_k = v_k[step_ok]

            rn = np.hypot(nsa1, nca1)
            sa1[act_k] = nsa1 / rn
            ca1[act_k] = nca1 / rn
            tripn[act_k] = np.abs(v_k) <= 16.0 * _TOL0
            act = act_k

        if act.shape[0] > 0:
            fallback[ob_idx[act]] = True

        # Compute s12 for converged oblique lanes
        conv_mask = ~fallback[ob_idx]
        if bool(conv_mask.any()):
            c_local = np.flatnonzero(conv_mask)
            c_glob = ob_idx[c_local]
            salp1_res[c_glob] = sa1[c_local]
            calp1_res[c_glob] = ca1[c_local]
            salp2_res[c_glob] = sa2_out[c_local]
            calp2_res[c_glob] = ca2_out[c_local]
            if o_s12 is not None:
                eps_c = eps_out[c_local]
                a1_c = _a1m1f_vec(eps_c)
                c1_0, c1_1, c1_2, c1_3, c1_4, c1_5 = _c1f_vec(eps_c)
                b1_c = _sin_cos_series_sin6_vec(
                    ss2_out[c_local], cs2_out[c_local], c1_0, c1_1, c1_2, c1_3, c1_4, c1_5
                ) - _sin_cos_series_sin6_vec(
                    ss1_out[c_local], cs1_out[c_local], c1_0, c1_1, c1_2, c1_3, c1_4, c1_5
                )
                s12_res[c_glob] = ((1.0 + a1_c) * (sig_out[c_local] + b1_c)) * ell.b

    # Assemble outputs from vectorized lanes
    if o_s12 is not None:
        s12_out = s12_res + 0.0
        if not all_valid:
            s12_out = np.where(valid, s12_out, _NAN)
        np.copyto(o_s12, s12_out)

    if o_az1 is not None or o_az2 is not None:
        s1_f = np.where(swap, salp2_res, salp1_res) * (swapp * lonsign)
        c1_f = np.where(swap, calp2_res, calp1_res) * (swapp * latsign)
        if o_az1 is not None:
            az1_out = _azi_to_dromic_vec(_atan2dx_vec(s1_f, c1_f))
            if not all_valid:
                az1_out = np.where(valid, az1_out, _NAN)
            np.copyto(o_az1, az1_out)
        if o_az2 is not None:
            s2_f = np.where(swap, salp1_res, salp2_res) * (swapp * lonsign)
            c2_f = np.where(swap, calp1_res, calp2_res) * (swapp * latsign)
            az2_out = _azi_to_dromic_vec(_atan2dx_vec(s2_f, c2_f))
            if not all_valid:
                az2_out = np.where(valid, az2_out, _NAN)
            np.copyto(o_az2, az2_out)

    # 5. Exact scalar Karney fallback for Astroid / antipodal / prolate-conjugate / non-converged
    if bool(fallback.any()):
        outmask = (OUT_DISTANCE if o_s12 is not None else 0) | (
            OUT_AZIMUTH if (o_az1 is not None or o_az2 is not None) else 0
        )
        for i_np in np.flatnonzero(fallback):
            i = int(i_np)
            r = _gen_inverse_scalar(
                ell,
                float(la1_in[i]),
                float(lo1_in[i]),
                float(la2_in[i]),
                float(lo2_in[i]),
                outmask,
            )
            if o_s12 is not None:
                o_s12[i] = r.s12
            if o_az1 is not None:
                o_az1[i] = _NAN if _isnan(r.azi1) else _azi_to_dromic(r.azi1)
            if o_az2 is not None:
                o_az2[i] = _NAN if _isnan(r.azi2) else _azi_to_dromic(r.azi2)


# ---------------------------------------------------------------------------
# Public Vectorized Tiled Batch APIs (WGS84 & Custom Ellipsoid)
# ---------------------------------------------------------------------------


def _run_inverse_core(
    la1: FloatArray,
    lo1: FloatArray,
    la2: FloatArray,
    lo2: FloatArray,
    ell: GeodesicEllipsoidParams,
    o_az1: FloatArray | None,
    o_az2: FloatArray | None,
    o_s12: FloatArray | None,
    threads: int | None,
) -> None:
    n = la1.size
    if n == 0:
        return

    v_la1 = la1.reshape(-1) if la1.flags.c_contiguous else None
    v_lo1 = lo1.reshape(-1) if lo1.flags.c_contiguous else None
    v_la2 = la2.reshape(-1) if la2.flags.c_contiguous else None
    v_lo2 = lo2.reshape(-1) if lo2.flags.c_contiguous else None
    f_az1 = o_az1.reshape(-1) if o_az1 is not None else None
    f_az2 = o_az2.reshape(-1) if o_az2 is not None else None
    f_s12 = o_s12.reshape(-1) if o_s12 is not None else None

    def _run_range(rng: tuple[int, int]) -> None:
        lo, hi = rng
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            for t0 in range(lo, hi, _TILE):
                t1 = min(t0 + _TILE, hi)
                _inverse_tile(
                    _flat_slice(la1, v_la1, t0, t1),
                    _flat_slice(lo1, v_lo1, t0, t1),
                    _flat_slice(la2, v_la2, t0, t1),
                    _flat_slice(lo2, v_lo2, t0, t1),
                    ell,
                    None if f_az1 is None else f_az1[t0:t1],
                    None if f_az2 is None else f_az2[t0:t1],
                    None if f_s12 is None else f_s12[t0:t1],
                )

    workers = _effective_workers(threads, n)
    if workers > 1:
        run_in_pool(_run_range, _tile_aligned_ranges(n, workers, _TILE))
    else:
        _run_range((0, n))


def _run_inverse_all_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    ell: GeodesicEllipsoidParams,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    _check_threads(threads)
    _, la1, lo1, la2, lo2 = broadcast_float64(lat1, lon1, lat2, lon2)
    shape = la1.shape
    if out is not None:
        o_az1, o_az2, o_s12 = _validate_out3(out, shape)
        la1, lo1, la2, lo2 = _dealias((la1, lo1, la2, lo2), (o_az1, o_az2, o_s12))
    else:
        o_az1 = np.empty(shape, dtype=np.float64)
        o_az2 = np.empty(shape, dtype=np.float64)
        o_s12 = np.empty(shape, dtype=np.float64)
    _run_inverse_core(la1, lo1, la2, lo2, ell, o_az1, o_az2, o_s12, threads)
    return o_az1, o_az2, o_s12


def _run_distance_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    ell: GeodesicEllipsoidParams,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray:
    _check_threads(threads)
    _, la1, lo1, la2, lo2 = broadcast_float64(lat1, lon1, lat2, lon2)
    shape = la1.shape
    if out is not None:
        o_s12 = _validate_out1(out, shape)
        la1, lo1, la2, lo2 = _dealias((la1, lo1, la2, lo2), (o_s12,))
    else:
        o_s12 = np.empty(shape, dtype=np.float64)
    _run_inverse_core(la1, lo1, la2, lo2, ell, None, None, o_s12, threads)
    return o_s12


def _run_azimuth_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    ell: GeodesicEllipsoidParams,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray:
    _check_threads(threads)
    _, la1, lo1, la2, lo2 = broadcast_float64(lat1, lon1, lat2, lon2)
    shape = la1.shape
    if out is not None:
        o_az1 = _validate_out1(out, shape)
        la1, lo1, la2, lo2 = _dealias((la1, lo1, la2, lo2), (o_az1,))
    else:
        o_az1 = np.empty(shape, dtype=np.float64)
    _run_inverse_core(la1, lo1, la2, lo2, ell, o_az1, None, None, threads)
    return o_az1


def _run_inverse_full_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    ell: GeodesicEllipsoidParams,
    threads: int | None = None,
) -> tuple[
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
]:
    _check_threads(threads)
    _, la1, lo1, la2, lo2 = broadcast_float64(lat1, lon1, lat2, lon2)
    shape = la1.shape
    n = la1.size
    o_az1 = np.empty(shape, dtype=np.float64)
    o_az2 = np.empty(shape, dtype=np.float64)
    o_s12 = np.empty(shape, dtype=np.float64)
    o_a12 = np.empty(shape, dtype=np.float64)
    o_m12 = np.empty(shape, dtype=np.float64)
    o_M12 = np.empty(shape, dtype=np.float64)
    o_M21 = np.empty(shape, dtype=np.float64)
    o_S12 = np.empty(shape, dtype=np.float64)
    if n == 0:
        return o_az1, o_az2, o_s12, o_a12, o_m12, o_M12, o_M21, o_S12

    f_la1 = np.ascontiguousarray(la1, dtype=np.float64).reshape(-1)
    f_lo1 = np.ascontiguousarray(lo1, dtype=np.float64).reshape(-1)
    f_la2 = np.ascontiguousarray(la2, dtype=np.float64).reshape(-1)
    f_lo2 = np.ascontiguousarray(lo2, dtype=np.float64).reshape(-1)
    v_az1 = o_az1.reshape(-1)
    v_az2 = o_az2.reshape(-1)
    v_s12 = o_s12.reshape(-1)
    v_a12 = o_a12.reshape(-1)
    v_m12 = o_m12.reshape(-1)
    v_M12 = o_M12.reshape(-1)
    v_M21 = o_M21.reshape(-1)
    v_S12 = o_S12.reshape(-1)
    if ell.inverse is not None:
        columns = {
            "azi1": v_az1,
            "azi2": v_az2,
            "s12": v_s12,
            "a12": v_a12,
            "m12": v_m12,
            "big_m12": v_M12,
            "big_m21": v_M21,
            "big_s12": v_S12,
        }
        wanted = Wanted(azimuths=True, scales=True, area=True)

        def _run_tiles(rng: tuple[int, int]) -> None:
            with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                for t0 in range(rng[0], rng[1], _TILE):
                    part = slice(t0, min(t0 + _TILE, rng[1]))
                    _inverse_tile_samples(
                        f_la1[part],
                        f_lo1[part],
                        f_la2[part],
                        f_lo2[part],
                        ell,
                        wanted,
                        {name: array[part] for name, array in columns.items()},
                    )

        tile_workers = _effective_workers(threads, n)
        if tile_workers > 1:
            run_in_pool(_run_tiles, _tile_aligned_ranges(n, tile_workers, _TILE))
        else:
            _run_tiles((0, n))
        return o_az1, o_az2, o_s12, o_a12, o_m12, o_M12, o_M21, o_S12
    la1_l: list[float] = f_la1.tolist()
    lo1_l: list[float] = f_lo1.tolist()
    la2_l: list[float] = f_la2.tolist()
    lo2_l: list[float] = f_lo2.tolist()

    def _run_range(rng: tuple[int, int]) -> None:
        lo_i, hi_i = rng
        for i in range(lo_i, hi_i):
            r = _gen_inverse_scalar(ell, la1_l[i], lo1_l[i], la2_l[i], lo2_l[i], OUT_ALL)
            if _isnan(r.s12):
                v_az1[i] = _NAN
                v_az2[i] = _NAN
                v_s12[i] = _NAN
                v_a12[i] = _NAN
                v_m12[i] = _NAN
                v_M12[i] = _NAN
                v_M21[i] = _NAN
                v_S12[i] = _NAN
            else:
                v_az1[i] = _azi_to_dromic(r.azi1)
                v_az2[i] = _azi_to_dromic(r.azi2)
                v_s12[i] = r.s12
                v_a12[i] = r.a12
                v_m12[i] = r.m12
                v_M12[i] = 0.0 if r.big_m12 == 0.0 else r.big_m12
                v_M21[i] = 0.0 if r.big_m21 == 0.0 else r.big_m21
                v_S12[i] = r.big_s12

    workers = _effective_workers(threads, n)
    if workers > 1:
        ranges = [((i * n) // workers, ((i + 1) * n) // workers) for i in range(workers)]
        run_in_pool(_run_range, [r for r in ranges if r[0] < r[1]])
    else:
        _run_range((0, n))
    return o_az1, o_az2, o_s12, o_a12, o_m12, o_M12, o_M21, o_S12


def geodesic_inverse_full_numpy(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    threads: int | None = None,
) -> tuple[
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
]:
    """Batch WGS84 differential inverse `(azi1, azi2, s12, a12, m12, M12, M21, S12)`."""
    return _run_inverse_full_batch(lat1, lon1, lat2, lon2, ell=WGS84_GEOD_PARAMS, threads=threads)


def geodesic_inverse_full_ellipsoid_numpy(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    a: float,
    f: float,
    threads: int | None = None,
) -> tuple[
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
]:
    """Batch full inverse on `(a, f)` returning 8 arrays `(azi1..S12)`."""
    ell = make_geodesic_ellipsoid_params(a, f)
    return _run_inverse_full_batch(lat1, lon1, lat2, lon2, ell=ell, threads=threads)


def _special_slopes(
    ell: GeodesicEllipsoidParams, lat1: float, lon1: float, lat2: float, lon2: float
) -> dict[str, float]:
    """Results and slopes for the pairs that `solve_arrays` leaves over.

    Slopes that do not exist are zero, and so are those for invalid coordinates.
    """
    names = ("azi1", "azi2", "s12", *LENGTH_SLOPES, *AZIMUTH_SLOPES)
    if ell.inverse is None or not (
        -90.0 <= lat1 <= 90.0 and -90.0 <= lat2 <= 90.0 and _isfinite(lon1) and _isfinite(lon2)
    ):
        return dict.fromkeys(names[:3], _NAN) | dict.fromkeys(names[3:], 0.0)
    known = solve_scalar(lat1, lon1, lat2, lon2, ell, Wanted(azimuths=True, slopes=True))
    if known is not None:
        return {name: getattr(known, name) for name in names}
    # Coincident points, opposite poles, and points at the antipode on the equator
    outmask = OUT_DISTANCE | OUT_AZIMUTH | OUT_REDUCEDLENGTH | OUT_GEODESICSCALE
    r = _gen_inverse_scalar(ell, lat1, lon1, lat2, lon2, outmask)
    x = dict.fromkeys(names, 0.0)
    x.update(azi1=_azi_to_dromic(r.azi1), azi2=_azi_to_dromic(r.azi2), s12=r.s12)
    p, q = point(lat1, lon1, ell.inverse, FLOAT), point(lat2, lon2, ell.inverse, FLOAT)
    first, second = (r.salp1, r.calp1), _sincosdx(r.azi2)
    poles = p.c == 0.0 and q.c == 0.0
    if poles:
        # From pole to pole, a point can only come closer to the other one, on its meridian. The
        # azimuth of a meridian is its longitude, or that of the opposite one.
        first, second = (0.0, -_copysign(1.0, lat1)), (0.0, _copysign(1.0, lat2))
        x["azi1_lon"] = -_copysign(1.0, lat1)
    if r.s12 > 0.0:
        slopes = length_slopes(p, q, first, second[1], ell.inverse)
        x.update(zip(LENGTH_SLOPES, slopes, strict=True))
    if r.m12 > 0.0 and not poles:
        scales = r.m12, r.big_m12, r.big_m21
        turns = azimuth_slopes(p, q, first, second, scales, ell.inverse)
        x.update(zip(AZIMUTH_SLOPES, turns, strict=True))
    return x


def geodesic_slopes_numpy(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    azimuths: bool,
    ell: GeodesicEllipsoidParams = WGS84_GEOD_PARAMS,
    threads: int | None = None,
) -> tuple[FloatArray, ...]:
    """Lengths of geodesics with their slopes per degree of `lat1`, `lat2`, and `lon2`.

    The slope for `lon1` is the opposite of that for `lon2`. With `azimuths`, the results are both
    azimuths, the length, and the slopes of the length and of each azimuth. This needs
    `ell.inverse`.
    """
    _, la1, lo1, la2, lo2 = broadcast_float64(lat1, lon1, lat2, lon2)
    n = la1.size
    names = ("s12", *LENGTH_SLOPES)
    if azimuths:
        names = ("azi1", "azi2", *names, *AZIMUTH_SLOPES)
    results = tuple(np.empty(la1.shape, dtype=np.float64) for _ in names)
    columns = {name: x.reshape(-1) for name, x in zip(names, results, strict=True)}
    x1, y1, x2, y2 = (
        np.ascontiguousarray(x, dtype=np.float64).reshape(-1) for x in (la1, lo1, la2, lo2)
    )
    wanted = Wanted(azimuths=azimuths, slopes=True)

    def _run_tiles(rng: tuple[int, int]) -> None:
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            for t0 in range(rng[0], rng[1], _TILE):
                part = slice(t0, min(t0 + _TILE, rng[1]))
                tile = x1[part], y1[part], x2[part], y2[part]
                out = {name: x[part] for name, x in columns.items()}
                for i in solve_arrays(*tile, ell, wanted, out).tolist():
                    special = _special_slopes(ell, *(float(x[i]) for x in tile))
                    for name, x in out.items():
                        x[i] = special[name]

    workers = _effective_workers(threads, n)
    if workers > 1:
        run_in_pool(_run_tiles, _tile_aligned_ranges(n, workers, _TILE))
    else:
        _run_tiles((0, n))
    return results


def geodesic_inverse_numpy(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Vectorized tiled NumPy WGS84 inverse geodesic returning `(azi1, azi2, s12)`."""
    return _run_inverse_all_batch(
        lat1, lon1, lat2, lon2, ell=WGS84_GEOD_PARAMS, out=out, threads=threads
    )


def geodesic_inverse_ellipsoid_numpy(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    a: float,
    f: float,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Vectorized tiled NumPy inverse geodesic on `(a, f)` returning `(azi1, azi2, s12)`."""
    ell = make_geodesic_ellipsoid_params(a, f)
    return _run_inverse_all_batch(lat1, lon1, lat2, lon2, ell=ell, out=out, threads=threads)


def geodesic_distance_numpy(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray:
    """Vectorized tiled NumPy WGS84 geodesic distance `s12` (meters)."""
    return _run_distance_batch(
        lat1, lon1, lat2, lon2, ell=WGS84_GEOD_PARAMS, out=out, threads=threads
    )


def geodesic_distance_ellipsoid_numpy(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    a: float,
    f: float,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray:
    """Vectorized tiled NumPy geodesic distance `s12` (meters) on `(a, f)`."""
    ell = make_geodesic_ellipsoid_params(a, f)
    return _run_distance_batch(lat1, lon1, lat2, lon2, ell=ell, out=out, threads=threads)


def geodesic_azimuth_numpy(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray:
    """Vectorized tiled NumPy WGS84 initial forward geodesic azimuth in `[0, 360)`."""
    return _run_azimuth_batch(
        lat1, lon1, lat2, lon2, ell=WGS84_GEOD_PARAMS, out=out, threads=threads
    )


def geodesic_azimuth_ellipsoid_numpy(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    a: float,
    f: float,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray:
    """Vectorized tiled NumPy initial forward geodesic azimuth in `[0, 360)` on `(a, f)`."""
    ell = make_geodesic_ellipsoid_params(a, f)
    return _run_azimuth_batch(lat1, lon1, lat2, lon2, ell=ell, out=out, threads=threads)


def _run_direct_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi1: ArrayLike,
    s12: ArrayLike,
    *,
    ell: GeodesicEllipsoidParams,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
    slopes: list[FloatArray] | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Ends of geodesics. The arrays of their slopes are added to `slopes`."""
    _check_threads(threads)
    _, la1, lo1, az1, s = broadcast_float64(lat1, lon1, azi1, s12)
    shape = la1.shape
    n = la1.size
    columns: list[FloatArray] = []
    if slopes is not None:
        slopes += [np.empty(shape, dtype=np.float64) for _ in range(9)]
        columns = [column.reshape(-1) for column in slopes]

    if out is not None:
        o_lat, o_lon, o_azi = _validate_out3(out, shape)
        la1, lo1, az1, s = _dealias((la1, lo1, az1, s), (o_lat, o_lon, o_azi))
    else:
        o_lat = np.empty(shape, dtype=np.float64)
        o_lon = np.empty(shape, dtype=np.float64)
        o_azi = np.empty(shape, dtype=np.float64)

    if n == 0:
        return o_lat, o_lon, o_azi

    v_la1 = la1.reshape(-1) if la1.flags.c_contiguous else None
    v_lo1 = lo1.reshape(-1) if lo1.flags.c_contiguous else None
    v_az1 = az1.reshape(-1) if az1.flags.c_contiguous else None
    v_s = s.reshape(-1) if s.flags.c_contiguous else None
    f_lat = o_lat.reshape(-1)
    f_lon = o_lon.reshape(-1)
    f_azi = o_azi.reshape(-1)

    def _run_range(rng: tuple[int, int]) -> None:
        lo, hi = rng
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            for t0 in range(lo, hi, _TILE):
                t1 = min(t0 + _TILE, hi)
                way = _direct_tile(
                    _flat_slice(la1, v_la1, t0, t1),
                    _flat_slice(lo1, v_lo1, t0, t1),
                    _flat_slice(az1, v_az1, t0, t1),
                    _flat_slice(s, v_s, t0, t1),
                    ell,
                    f_lat[t0:t1],
                    f_lon[t0:t1],
                    f_azi[t0:t1],
                )
                if columns:
                    for column, slope in zip(columns, _direct_slopes(way, ell), strict=True):
                        column[t0:t1] = slope

    workers = _effective_workers(threads, n)
    if workers > 1:
        run_in_pool(_run_range, _tile_aligned_ranges(n, workers, _TILE))
    else:
        _run_range((0, n))
    return o_lat, o_lon, o_azi


def geodesic_direct_numpy(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi1: ArrayLike,
    s12: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Vectorized tiled NumPy WGS84 direct geodesic returning `(lat2, lon2, azi2)`."""
    return _run_direct_batch(lat1, lon1, azi1, s12, ell=WGS84_GEOD_PARAMS, out=out, threads=threads)


def geodesic_direct_slopes_numpy(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi1: ArrayLike,
    s12: ArrayLike,
    *,
    ell: GeodesicEllipsoidParams = WGS84_GEOD_PARAMS,
    threads: int | None = None,
) -> tuple[FloatArray, ...]:
    """Ends of geodesics as `(lat2, lon2, azi2)`, and the slopes of each of these results for
    `lat1`, `azi1` (both per degree), and `s12` (in degrees per meter)."""
    slopes: list[FloatArray] = []
    ends = _run_direct_batch(lat1, lon1, azi1, s12, ell=ell, threads=threads, slopes=slopes)
    return (*ends, *slopes)


def geodesic_direct_ellipsoid_numpy(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi1: ArrayLike,
    s12: ArrayLike,
    *,
    a: float,
    f: float,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Vectorized tiled NumPy direct geodesic on `(a, f)` returning `(lat2, lon2, azi2)`."""
    ell = make_geodesic_ellipsoid_params(a, f)
    return _run_direct_batch(lat1, lon1, azi1, s12, ell=ell, out=out, threads=threads)


# ---------------------------------------------------------------------------
# Pairwise Matrices (`cdist`, `pdist`), Polylines, Intermediate & Polygon Area
# ---------------------------------------------------------------------------


def _as_coords_2d(pts: ArrayLike, name: str) -> FloatArray:
    arr = _as_float64_masked_safe(pts)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"{name} must have shape (N, 2) of (lat, lon) pairs, got {arr.shape}.")
    return arr


def _as_vertex_arrays(lats: ArrayLike, lons: ArrayLike) -> tuple[FloatArray, FloatArray]:
    la = _as_float64_masked_safe(lats)
    lo = _as_float64_masked_safe(lons)
    if la.ndim != 1 or lo.ndim != 1 or la.shape != lo.shape:
        raise ValueError(
            f"lats and lons must be 1-D arrays of equal length, got shapes {la.shape} and "
            f"{lo.shape}."
        )
    return la, lo


def geodesic_cdist_numpy(
    pts1: ArrayLike,
    pts2: ArrayLike,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
    ell: GeodesicEllipsoidParams = WGS84_GEOD_PARAMS,
) -> FloatArray:
    """Compute `(M, N)` pairwise geodesic distance matrix (m) with 0-ULP `1T == MT` parity."""
    _check_threads(threads)
    p1 = _as_coords_2d(pts1, "pts1")
    p2 = _as_coords_2d(pts2, "pts2")
    m, n = p1.shape[0], p2.shape[0]
    if out is not None:
        out_arr = _validate_out1(out, (m, n))
        if np.may_share_memory(p1, out_arr):
            p1 = p1.copy()
        if np.may_share_memory(p2, out_arr):
            p2 = p2.copy()
    else:
        out_arr = np.empty((m, n), dtype=np.float64)
    if m == 0 or n == 0:
        return out_arr

    la1 = np.ascontiguousarray(p1[:, 0], dtype=np.float64)
    lo1 = np.ascontiguousarray(p1[:, 1], dtype=np.float64)
    la2 = np.ascontiguousarray(p2[:, 0], dtype=np.float64)
    lo2 = np.ascontiguousarray(p2[:, 1], dtype=np.float64)

    def _run_rows(rng: tuple[int, int]) -> None:
        r0, r1 = rng
        # Short rows are solved several at a time
        rows, width = max(1, _TILE // n), min(_TILE, n)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            for i0 in range(r0, r1, rows):
                i1 = min(i0 + rows, r1)
                for j0 in range(0, n, width):
                    j1 = min(j0 + width, n)
                    d = np.empty((i1 - i0) * (j1 - j0), dtype=np.float64)
                    _inverse_tile(
                        np.repeat(la1[i0:i1], j1 - j0),
                        np.repeat(lo1[i0:i1], j1 - j0),
                        np.tile(la2[j0:j1], i1 - i0),
                        np.tile(lo2[j0:j1], i1 - i0),
                        ell,
                        None,
                        None,
                        d,
                    )
                    out_arr[i0:i1, j0:j1] = d.reshape(i1 - i0, j1 - j0)

    workers = _effective_workers(threads, m * n)
    if workers > 1 and m >= workers:
        ranges = [((i * m) // workers, ((i + 1) * m) // workers) for i in range(workers)]
        run_in_pool(_run_rows, [r for r in ranges if r[0] < r[1]])
    elif workers > 1:
        _run_distance_batch(
            la1[:, None],
            lo1[:, None],
            la2[None, :],
            lo2[None, :],
            ell=ell,
            out=out_arr,
            threads=threads,
        )
    else:
        _run_rows((0, m))
    return out_arr


def geodesic_pdist_numpy(
    pts: ArrayLike,
    *,
    condensed: bool = False,
    out: FloatArray | None = None,
    threads: int | None = None,
    ell: GeodesicEllipsoidParams = WGS84_GEOD_PARAMS,
) -> FloatArray:
    """Compute symmetric pairwise geodesic distances with exact `0-ULP` symmetry & `1T == MT`."""
    _check_threads(threads)
    p = _as_coords_2d(pts, "pts")
    m = p.shape[0]
    k_pairs = (m * (m - 1)) // 2
    expected_shape: tuple[int, ...] = (k_pairs,) if condensed else (m, m)

    out_arr: FloatArray | None = None
    if out is not None:
        out_arr = _validate_out1(out, expected_shape)
        if np.may_share_memory(p, out_arr):
            p = p.copy()

    la = np.ascontiguousarray(p[:, 0], dtype=np.float64)
    lo = np.ascontiguousarray(p[:, 1], dtype=np.float64)
    valid = (np.abs(la) <= 90.0) & np.isfinite(lo)

    if condensed:
        cond_buf = out_arr if out_arr is not None else np.empty(k_pairs, dtype=np.float64)
        if k_pairs == 0:
            return cond_buf
        if m < _PDIST_STREAM_THRESHOLD:
            iu, ju = np.triu_indices(m, k=1)
            return _run_distance_batch(
                la[iu], lo[iu], la[ju], lo[ju], ell=ell, out=cond_buf, threads=threads
            )
        mat_buf: FloatArray | None = None
        result_buf: FloatArray = cond_buf
    else:
        mat_buf = out_arr if out_arr is not None else np.empty((m, m), dtype=np.float64)
        if m == 0:
            return mat_buf
        np.fill_diagonal(mat_buf, np.where(valid, 0.0, _NAN))
        if k_pairs == 0:
            return mat_buf
        if m < _PDIST_STREAM_THRESHOLD:
            iu, ju = np.triu_indices(m, k=1)
            d_tmp = _run_distance_batch(la[iu], lo[iu], la[ju], lo[ju], ell=ell, threads=threads)
            mat_buf[iu, ju] = d_tmp
            mat_buf[ju, iu] = d_tmp
            return mat_buf
        cond_buf = None
        result_buf = mat_buf

    def _run_strip(rng: tuple[int, int]) -> None:
        i0, r1 = rng
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            while i0 < r1:
                # Short rows are solved several at a time
                i1, count = i0 + 1, m - 1 - i0
                while i1 < r1 and count + (m - 1 - i1) <= _TILE:
                    count += m - 1 - i1
                    i1 += 1
                first = np.repeat(np.arange(i0, i1), np.arange(m - 1 - i0, m - 1 - i1, -1))
                second = np.concatenate([np.arange(i + 1, m) for i in range(i0, i1)])
                base = i0 * (2 * m - i0 - 1) // 2
                for t0 in range(0, count, _TILE):
                    t1 = min(t0 + _TILE, count)
                    i, j = first[t0:t1], second[t0:t1]
                    d = np.empty(t1 - t0, dtype=np.float64)
                    _inverse_tile(la[i], lo[i], la[j], lo[j], ell, None, None, d)
                    if cond_buf is not None:
                        cond_buf[base + t0 : base + t1] = d
                    if mat_buf is not None:
                        mat_buf[i, j] = d
                        mat_buf[j, i] = d
                i0 = i1

    workers = min(_effective_workers(threads, k_pairs), m - 1)
    if workers > 1:
        cuts = [0]
        target = k_pairs / workers
        acc = 0
        next_t = target
        for i in range(m - 1):
            acc += m - 1 - i
            if acc >= next_t and len(cuts) < workers:
                cuts.append(i + 1)
                next_t += target
        cuts.append(m - 1)
        strips = [(cuts[t], cuts[t + 1]) for t in range(len(cuts) - 1) if cuts[t] < cuts[t + 1]]
        run_in_pool(_run_strip, strips)
    else:
        _run_strip((0, m - 1))
    return result_buf


def geodesic_leg_lengths_numpy(
    lats: ArrayLike,
    lons: ArrayLike,
    *,
    threads: int | None = None,
    ell: GeodesicEllipsoidParams = WGS84_GEOD_PARAMS,
) -> FloatArray:
    """Return geodesic length (meters) of each consecutive leg of a 1-D polyline."""
    la, lo = _as_vertex_arrays(lats, lons)
    if la.shape[0] <= 1:
        return np.empty(0, dtype=np.float64)
    return _run_distance_batch(la[:-1], lo[:-1], la[1:], lo[1:], ell=ell, threads=threads)


def geodesic_path_length_numpy(
    lats: ArrayLike,
    lons: ArrayLike,
    *,
    threads: int | None = None,
    ell: GeodesicEllipsoidParams = WGS84_GEOD_PARAMS,
) -> float:
    """Return total geodesic length (meters) of a 1-D polyline with compensated summation."""
    la, lo = _as_vertex_arrays(lats, lons)
    if la.shape[0] <= 1:
        return 0.0
    valid = (np.abs(la) <= 90.0) & np.isfinite(lo)
    if not bool(valid.all()):
        return _NAN
    legs = geodesic_leg_lengths_numpy(la, lo, threads=threads, ell=ell)
    total = float(math.fsum(legs.tolist()))
    return 0.0 if total == 0.0 else total


def geodesic_intermediate_numpy(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    *,
    n_points: int | None = None,
    max_del_s: float | None = None,
    include_start: bool = True,
    include_end: bool = True,
    threads: int | None = None,
    ell: GeodesicEllipsoidParams = WGS84_GEOD_PARAMS,
) -> tuple[FloatArray, FloatArray]:
    """Sample equally spaced `(lats, lons)` along a geodesic without `pyproj`."""
    _check_threads(threads)
    if (n_points is None) == (max_del_s is None):
        raise ValueError("Exactly one of n_points or max_del_s must be given.")
    n_req: int | None = None
    ds_max: float = 0.0
    if n_points is not None:
        if isinstance(n_points, bool) or not isinstance(n_points, (int, np.integer)):
            raise ValueError(f"n_points must be an int >= 0, got {n_points!r}.")
        n_req_i = int(n_points)
        if n_req_i < 0:
            raise ValueError(f"n_points must be >= 0, got {n_points!r}.")
        if n_req_i == 1 and include_start and include_end:
            raise ValueError(
                "n_points must be >= 2 when both include_start and include_end are True."
            )
        if n_req_i == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        n_req = n_req_i
    else:
        if isinstance(max_del_s, bool) or not isinstance(
            max_del_s, (int, float, np.integer, np.floating)
        ):
            raise ValueError(f"max_del_s must be a finite float > 0, got {max_del_s!r}.")
        ds_max = float(max_del_s)
        if not (_isfinite(ds_max) and ds_max > 0.0):
            raise ValueError(f"max_del_s must be a finite float > 0, got {max_del_s!r}.")

    la1, lo1, la2, lo2 = float(lat1), float(lon1), float(lat2), float(lon2)
    if not (-90.0 <= la1 <= 90.0 and -90.0 <= la2 <= 90.0 and _isfinite(lo1) and _isfinite(lo2)):
        k = 1 if n_req is None else n_req
        return np.full(k, _NAN, dtype=np.float64), np.full(k, _NAN, dtype=np.float64)

    initial_idx = 0 if include_start else 1
    terminus_idx = 0 if include_end else 1
    state, s12 = pack_geodesic_line_from_inverse_numpy(la1, lo1, la2, lo2, ell=ell)

    if n_req is not None:
        n_segs = n_req - 1 + initial_idx + terminus_idx
        npts = n_req
        step_m = 0.0 if n_segs == 0 else s12 / float(n_segs)
    else:
        if s12 == 0.0:
            npts = max(0, 2 - initial_idx - terminus_idx)
            step_m = 0.0
        else:
            n_segs = max(1, math.ceil(s12 / ds_max))
            npts = max(0, n_segs + 1 - initial_idx - terminus_idx)
            step_m = s12 / float(n_segs)

    if npts == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    lats, lons = geodesic_line_sample_uniform_numpy(
        state, npts, step_m, include_start=include_start, threads=threads
    )
    if include_start:
        lats[0] = 0.0 if la1 == 0.0 else la1
        lons[0] = wrap_lon180_scalar(lo1)
    if include_end:
        lats[-1] = 0.0 if la2 == 0.0 else la2
        lons[-1] = wrap_lon180_scalar(lo2)
    return lats, lons


class _Accumulator:
    """106-bit Dekker/Shewchuk compensated accumulator matching GeographicLib `Accumulator`."""

    __slots__ = ("s0", "s1")

    def __init__(self) -> None:
        self.s0: float = 0.0
        self.s1: float = 0.0

    def add(self, y: float) -> None:
        z, u = _two_sum(y, self.s1)
        s0, s1 = _two_sum(z, self.s0)
        if s0 == 0.0:
            self.s0 = u
            self.s1 = 0.0
        else:
            self.s0 = s0
            self.s1 = s1 + u

    def negate(self) -> None:
        self.s0 = -self.s0
        self.s1 = -self.s1

    def rem(self, y: float) -> None:
        self.s0 = _remainder(self.s0, y)
        self.add(0.0)


def _transit_geod(lon1: float, lon2: float) -> int:
    lon12, _ = _ang_diff_geod(lon1, lon2)
    l1 = _ang_normalize(lon1)
    l2 = _ang_normalize(lon2)
    if lon12 > 0.0 and ((l1 < 0.0 and l2 >= 0.0) or (l1 > 0.0 and l2 == 0.0)):
        return 1
    if lon12 < 0.0 and l1 >= 0.0 and l2 < 0.0:
        return -1
    return 0


def _geodesic_polygon_core(
    lats: ArrayLike,
    lons: ArrayLike,
    *,
    ell: GeodesicEllipsoidParams,
    polyline: bool,
) -> tuple[float, float]:
    la, lo = _as_vertex_arrays(lats, lons)
    m = la.shape[0]
    if m <= 1:
        return 0.0, 0.0

    lats_list: list[float] = la.tolist()
    lons_list: list[float] = lo.tolist()
    for i in range(m):
        if not (-90.0 <= lats_list[i] <= 90.0 and _isfinite(lons_list[i])):
            return _NAN, _NAN

    area0 = 4.0 * _PI * ell.c2
    area_acc = _Accumulator()
    perim_acc = _Accumulator()
    crossings = 0

    mask = OUT_DISTANCE if polyline else (OUT_DISTANCE | OUT_AREA)
    lat0 = lats_list[0]
    lon0 = _ang_normalize(lons_list[0])
    lat1 = lat0
    lon1 = lon0

    if ell.inverse is not None and m > _MIN_VECTOR_EDGES:
        # All edges together, with the closing one of a polygon
        edges = m - 1 if polyline else m
        la2, lo2 = np.roll(la, -1)[:edges], np.roll(lo, -1)[:edges]
        columns = {"s12": np.empty(edges, dtype=np.float64)}
        if not polyline:
            columns["big_s12"] = np.empty(edges, dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            _inverse_tile_samples(
                la[:edges], lo[:edges], la2, lo2, ell, Wanted(area=not polyline), columns
            )
        for value in columns["s12"].tolist():
            perim_acc.add(value)
        if polyline:
            return 0.0, 0.0 if perim_acc.s0 == 0.0 else perim_acc.s0
        for value in columns["big_s12"].tolist():
            area_acc.add(value)
        for i in range(m):
            crossings += _transit_geod(lons_list[i], lons_list[(i + 1) % m])
    else:
        for i in range(1, m):
            lat2 = lats_list[i]
            lon2 = _ang_normalize(lons_list[i])
            inv = _gen_inverse_scalar(ell, lat1, lon1, lat2, lon2, mask)
            perim_acc.add(inv.s12)
            if not polyline:
                area_acc.add(inv.big_s12)
                crossings += _transit_geod(lon1, lon2)
            lat1, lon1 = lat2, lon2

        if polyline:
            return 0.0, 0.0 if perim_acc.s0 == 0.0 else perim_acc.s0

        # Close polygon implicitly
        inv_c = _gen_inverse_scalar(ell, lat1, lon1, lat0, lon0, OUT_DISTANCE | OUT_AREA)
        perim_acc.add(inv_c.s12)
        area_acc.add(inv_c.big_s12)
        crossings += _transit_geod(lon1, lon0)

    area_acc.rem(area0)
    if (crossings & 1) != 0:
        area_acc.add((1.0 if area_acc.s0 < 0.0 else -1.0) * 0.5 * area0)
    area_acc.negate()
    if area_acc.s0 > 0.5 * area0:
        area_acc.add(-area0)
    elif area_acc.s0 <= -0.5 * area0:
        area_acc.add(area0)

    return (
        0.0 if area_acc.s0 == 0.0 else area_acc.s0,
        0.0 if perim_acc.s0 == 0.0 else perim_acc.s0,
    )


def geodesic_polygon_area_perimeter_numpy(
    lats: ArrayLike,
    lons: ArrayLike,
    *,
    polyline: bool = False,
) -> tuple[float, float]:
    """Compute signed WGS84 geodesic polygon `(area_m2, perimeter_m)` without `pyproj`."""
    return _geodesic_polygon_core(lats, lons, ell=WGS84_GEOD_PARAMS, polyline=polyline)


def geodesic_polygon_area_perimeter_ellipsoid_numpy(
    lats: ArrayLike,
    lons: ArrayLike,
    *,
    a: float,
    f: float,
    polyline: bool = False,
) -> tuple[float, float]:
    """Compute signed geodesic polygon `(area_m2, perimeter_m)` on `(a, f)` without `pyproj`."""
    ell = make_geodesic_ellipsoid_params(a, f)
    return _geodesic_polygon_core(lats, lons, ell=ell, polyline=polyline)


__all__ = [
    "GEOD_LINE_LEN",
    "OUT_ALL",
    "OUT_AREA",
    "OUT_AZIMUTH",
    "OUT_DISTANCE",
    "OUT_GEODESICSCALE",
    "OUT_REDUCEDLENGTH",
    "WGS84_GEOD_PARAMS",
    "GeodesicEllipsoidParams",
    "geodesic_azimuth_ellipsoid_numpy",
    "geodesic_azimuth_ellipsoid_scalar_math",
    "geodesic_azimuth_numpy",
    "geodesic_azimuth_scalar_math",
    "geodesic_cdist_numpy",
    "geodesic_direct_ellipsoid_numpy",
    "geodesic_direct_ellipsoid_scalar_math",
    "geodesic_direct_numpy",
    "geodesic_direct_scalar_math",
    "geodesic_distance_ellipsoid_numpy",
    "geodesic_distance_ellipsoid_scalar_math",
    "geodesic_distance_numpy",
    "geodesic_distance_scalar_math",
    "geodesic_intermediate_numpy",
    "geodesic_inverse_ellipsoid_numpy",
    "geodesic_inverse_ellipsoid_scalar_math",
    "geodesic_inverse_full_ellipsoid_numpy",
    "geodesic_inverse_full_ellipsoid_scalar_math",
    "geodesic_inverse_full_numpy",
    "geodesic_inverse_full_scalar_math",
    "geodesic_inverse_numpy",
    "geodesic_inverse_scalar_math",
    "geodesic_leg_lengths_numpy",
    "geodesic_line_pos_array_numpy",
    "geodesic_line_pos_scalar_math",
    "geodesic_line_sample_uniform_numpy",
    "geodesic_path_length_numpy",
    "geodesic_pdist_numpy",
    "geodesic_polygon_area_perimeter_ellipsoid_numpy",
    "geodesic_polygon_area_perimeter_numpy",
    "make_geodesic_ellipsoid_params",
    "pack_geodesic_line_from_inverse_full_numpy",
    "pack_geodesic_line_from_inverse_numpy",
    "pack_geodesic_line_numpy",
]
