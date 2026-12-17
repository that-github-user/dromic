"""Exact Karney (2024b) ellipsoidal rhumb polygon area and perimeter solver.

Upstream provenance and license:
- Algorithm published in C. F. F. Karney, "The area of rhumb polygons,"
  Studia Geophysica et Geodaetica 68, 99-120 (2024) (arXiv:2303.03219).
- Auxiliary-latitude series and 2x2 divided-difference Clenshaw summation ported from
  GeographicLib v2.4 `src/Rhumb.cpp`, `src/AuxLatitude.cpp`, `src/DAuxLatitude.cpp`,
  and `src/PolygonArea.cpp` (MIT License, Copyright (c) 2008-2024 Charles Karney).
- Exact O(n^6) rational Fourier coefficients `RHUMB_AREA_R_EXACT` independently derived
  from first principles and verified bit-for-bit by `scripts/derive_coeffs.py --check`.

Supports WGS84, exact spheres (`f == 0`), and arbitrary oblate/prolate ellipsoids with
`|f| <= 0.01`, achieving `< 1e-2 m^2` area accuracy and nanometer-level perimeter
accuracy globally (including tiny, antimeridian, pole-touching, and pole-enclosing
polygons) via 106-bit Dekker/Shewchuk compensated accumulation.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

import numpy as np

from dromic._constants import (
    C_CHI_PHI,
    C_CHI_PHI_EXACT,
    C_MU_PHI,
    C_MU_PHI_EXACT,
    WGS84_A,
    WGS84_E2,
    WGS84_F,
    WGS84_N,
    WGS84_RQ,
    _eval_horner_n,
)
from dromic._math import (
    _as_float64_masked_safe,
    _rem360_ieee_noerr,
    _sincosd_lat_noerr,
    _sincosd_lat_scalar,
)
from dromic._types import ArrayLike, FloatArray

_Coeff6 = tuple[float, float, float, float, float, float]

_PI: float = math.pi
_DEG2RAD: float = math.pi / 180.0
_NAN: float = math.nan
_F_MAX: float = 0.01

_asinh = math.asinh
_atan = math.atan
_atanh = math.atanh
_exp = math.exp
_expm1 = math.expm1
_hypot = math.hypot
_isfinite = math.isfinite
_log1p = math.log1p
_remainder = math.remainder
_sqrt = math.sqrt
_tan = math.tan
_tanh = math.tanh

# Exact O(n^6) Karney (2024b) rhumb-area Fourier coefficients R_l(n), l = 1..6:
#   p(chi) = ln(sec(chi)) + sum_{l=1..6} R_l(n) * cos(2 * l * chi)
# Verified symbolically against first principles by `scripts/derive_coeffs.py --check`.
RHUMB_AREA_R_EXACT: tuple[tuple[Fraction, ...], ...] = (
    (
        Fraction(-1, 3),
        Fraction(22, 45),
        Fraction(-356, 945),
        Fraction(1772, 14175),
        Fraction(41662, 467775),
        Fraction(-114456994, 638512875),
    ),
    (
        Fraction(-2, 15),
        Fraction(106, 315),
        Fraction(-1747, 4725),
        Fraction(18118, 155925),
        Fraction(51304574, 212837625),
    ),
    (
        Fraction(-31, 315),
        Fraction(104, 315),
        Fraction(-23011, 51975),
        Fraction(1554472, 14189175),
    ),
    (
        Fraction(-41, 420),
        Fraction(274, 693),
        Fraction(-1228489, 2027025),
    ),
    (
        Fraction(-668, 5775),
        Fraction(1092376, 2027025),
    ),
    (Fraction(-313076, 2027025),),
)


def compute_authalic_c2(a: float, f: float) -> float:
    """Compute exact authalic radius squared `c^2` (`4 * pi * c^2 = total ellipsoid area`).

    Supports oblate (`f > 0`), exact spherical (`f == 0`), and prolate (`f < 0`) ellipsoids.
    """
    if f == 0.0:
        return a * a
    b = a * (1.0 - f)
    e2 = f * (2.0 - f)
    if f > 0.0:
        e = _sqrt(e2)
        e_term = _atanh(e) / e
    else:
        e = _sqrt(-e2)
        e_term = _atan(e) / e
    return 0.5 * (a * a + b * b * e_term)


def compute_rhumb_area_r(n: float) -> _Coeff6:
    """Evaluate Karney (2024b) O(n^6) rhumb-area Fourier coefficients `R_1..R_6` at `n`."""
    if n == 0.0:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    vals = _eval_horner_n(RHUMB_AREA_R_EXACT, n)
    return (vals[0], vals[1], vals[2], vals[3], vals[4], vals[5])


WGS84_RHUMB_AREA_R: _Coeff6 = compute_rhumb_area_r(WGS84_N)
WGS84_C2: float = compute_authalic_c2(WGS84_A, WGS84_F)
WGS84_TOTAL_AREA: float = 4.0 * _PI * WGS84_C2

_WGS84_C_CHI_PHI: _Coeff6 = (
    float(C_CHI_PHI[0]),
    float(C_CHI_PHI[1]),
    float(C_CHI_PHI[2]),
    float(C_CHI_PHI[3]),
    float(C_CHI_PHI[4]),
    float(C_CHI_PHI[5]),
)
_WGS84_C_MU_PHI: _Coeff6 = (
    float(C_MU_PHI[0]),
    float(C_MU_PHI[1]),
    float(C_MU_PHI[2]),
    float(C_MU_PHI[3]),
    float(C_MU_PHI[4]),
    float(C_MU_PHI[5]),
)


# ---------------------------------------------------------------------------
# 106-bit Dekker / Shewchuk compensated accumulator & angle helpers
# ---------------------------------------------------------------------------


def _two_sum(a: float, b: float) -> tuple[float, float]:
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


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


def _ang_normalize(x: float) -> float:
    """Normalize angle in degrees into `(-180, 180]`, matching GeographicLib `AngNormalize`."""
    r = x if -180.0 <= x <= 180.0 else _remainder(x, 360.0)
    return 180.0 if r == -180.0 else r


def _ang_diff(x: float, y: float) -> tuple[float, float]:
    """Error-free shortest angle `y - x (mod 360)` in `(-180, 180]` matching `AngDiff`."""
    s, t = _two_sum(_ang_normalize(-x), _ang_normalize(y))
    d = _ang_normalize(s)
    return _two_sum(-180.0 if (d == 180.0 and t > 0.0) else d, t)


def _transit(l1: float, l2: float, lon12: float) -> int:
    """Prime-meridian (`lon = 0`) crossing parity for normalized `l1, l2` in `(-180, 180]`."""
    if lon12 > 0.0 and ((l1 < 0.0 and l2 >= 0.0) or (l1 > 0.0 and l2 == 0.0)):
        return 1
    if lon12 < 0.0 and l1 >= 0.0 and l2 < 0.0:
        return -1
    return 0


# ---------------------------------------------------------------------------
# Auxiliary latitude & divided-difference Clenshaw scalar primitives
# ---------------------------------------------------------------------------


def _convert_aux_scalar(c: _Coeff6, y: float, x: float) -> tuple[float, float]:
    c1, c2, c3, c4, c5, c6 = c
    u = 2.0 * (x - y) * (x + y)
    b5 = u * c6 + c5
    b4 = u * b5 + (c4 - c6)
    b3 = u * b4 - b5 + c3
    b2 = u * b3 - b4 + c2
    b1 = u * b2 - b3 + c1
    d = (2.0 * x * y) * b1
    d2 = d * d
    sd = d * (1.0 - d2 * (1.0 / 6.0 - d2 * (1.0 / 120.0)))
    cd = 1.0 - d2 * (0.5 - d2 * (1.0 / 24.0))
    return y * cd + x * sd, x * cd - y * sd


def _dclenshaw_sin6_scalar(
    c: _Coeff6,
    y1: float,
    x1: float,
    y2: float,
    x2: float,
    d: float,
) -> float:
    """Divided difference `(S(eta2) - S(eta1)) / d` for `S(eta) = sum c_k sin(2*k*eta)`."""
    d2 = d * d
    if -0.05 < d < 0.05:
        dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0)))
    else:
        dsinc = (y2 * x1 - y1 * x2) / d
    x_bar = (x1 - y1) * (x1 + y1) + (x2 - y2) * (x2 + y2)
    dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc
    d2q_dx = (0.25 * d2) * dx
    z_bar = x1 * y1 + x2 * y2
    dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc

    c1, c2, c3, c4, c5, c6 = c
    b5 = c5 + x_bar * c6
    db5 = dx * c6
    b4 = (c4 - c6) + x_bar * b5 + d2q_dx * db5
    db4 = x_bar * db5 + dx * b5
    b3 = c3 + x_bar * b4 + d2q_dx * db4 - b5
    db3 = x_bar * db4 + dx * b4 - db5
    b2 = c2 + x_bar * b3 + d2q_dx * db3 - b4
    db2 = x_bar * db3 + dx * b3 - db4
    b1 = c1 + x_bar * b2 + d2q_dx * db2 - b3
    db1 = x_bar * db2 + dx * b2 - db3
    return z_bar * db1 + dz * b1


def _dclenshaw_cos6_scalar(
    r: _Coeff6,
    y1: float,
    x1: float,
    y2: float,
    x2: float,
    d: float,
) -> float:
    """Divided difference `(C(chi2) - C(chi1)) / d` for `C(chi) = sum R_l cos(2*l*chi)`.

    Uses Karney (2024b) Appendix B 2x2 matrix Clenshaw recurrence. At `d == 0`,
    analytically evaluates the exact derivative `-sum_{l=1..6} 2*l*R_l*sin(2*l*chi)`.
    """
    d2 = d * d
    if -0.05 < d < 0.05:
        dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0)))
    else:
        dsinc = (y2 * x1 - y1 * x2) / d
    x_bar = (x1 - y1) * (x1 + y1) + (x2 - y2) * (x2 + y2)
    dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc
    d2q_dx = (0.25 * d2) * dx

    r1, r2, r3, r4, r5, r6 = r
    b5 = r5 + x_bar * r6
    db5 = dx * r6
    b4 = (r4 - r6) + x_bar * b5 + d2q_dx * db5
    db4 = x_bar * db5 + dx * b5
    b3 = r3 + x_bar * b4 + d2q_dx * db4 - b5
    db3 = x_bar * db4 + dx * b4 - db5
    b2 = r2 + x_bar * b3 + d2q_dx * db3 - b4
    db2 = x_bar * db3 + dx * b3 - db4
    b1 = r1 + x_bar * b2 + d2q_dx * db2 - b3
    db1 = x_bar * db2 + dx * b2 - db3
    return 0.5 * (x_bar * db1 + dx * b1) - db2


def _p0_divided_diff(psi1: float, psi2: float, psi12: float, yc1: float) -> float:
    """Cancellation-free & overflow-safe `(ln(cosh(psi2)) - ln(cosh(psi1))) / psi12`."""
    if psi12 == 0.0:
        return yc1
    p_bar = 0.5 * (psi1 + psi2)
    delta = 0.5 * psi12
    u = _tanh(p_bar) * _tanh(delta)
    if -0.5 <= u <= 0.5:
        return _atanh(u) / delta
    a1 = -psi1 if psi1 < 0.0 else psi1
    a2 = -psi2 if psi2 < 0.0 else psi2
    e1 = _log1p(_exp(-2.0 * a1)) if a1 < 360.0 else 0.0
    e2 = _log1p(_exp(-2.0 * a2)) if a2 < 360.0 else 0.0
    return ((a2 - a1) + (e2 - e1)) / psi12


def _p0_shifted_polar(
    psi1: float,
    psi2: float,
    psi12: float,
    yc1: float,
    xc1: float,
    yc2: float,
    xc2: float,
    s_shift: float,
) -> float:
    """Cancellation-free `p_0(psi1, psi2) - s_shift` for high-latitude polar polygons.

    When all vertices share the same polar hemisphere (`s_shift = +1` for North or `-1`
    for South), avoids 14-digit float64 cancellation between `~1` and `s_shift` by using:
        `D0(|psi1|, |psi2|) - 1 = log1p(z_lo * expm1(-2 * |psi12|) / (1 + z_lo)) / |psi12|`
    where `z_lo = xc_lo^2 / (1 + |yc_lo|)^2`.
    """
    if psi12 == 0.0:
        ay1 = -yc1 if yc1 < 0.0 else yc1
        diff = -(xc1 * xc1) / (1.0 + ay1)
        return diff if s_shift > 0.0 else -diff
    a1 = -psi1 if psi1 < 0.0 else psi1
    a2 = -psi2 if psi2 < 0.0 else psi2
    if a1 <= a2:
        xc_lo = xc1
        ay_lo = -yc1 if yc1 < 0.0 else yc1
    else:
        xc_lo = xc2
        ay_lo = -yc2 if yc2 < 0.0 else yc2
    one_p_y = 1.0 + ay_lo
    z_lo = (xc_lo * xc_lo) / (one_p_y * one_p_y)
    d_pos = -psi12 if psi12 < 0.0 else psi12
    diff = _log1p((z_lo * _expm1(-2.0 * d_pos)) / (1.0 + z_lo)) / d_pos
    return diff if s_shift > 0.0 else -diff


def _as_vertex_arrays(lats: ArrayLike, lons: ArrayLike) -> tuple[FloatArray, FloatArray]:
    la = _as_float64_masked_safe(lats)
    lo = _as_float64_masked_safe(lons)
    if la.ndim != 1 or lo.ndim != 1 or la.shape != lo.shape:
        raise ValueError(
            f"lats and lons must be 1-D arrays of equal length, got shapes {la.shape} and "
            f"{lo.shape}."
        )
    return la, lo


def _ang_normalize_np(deg: FloatArray) -> FloatArray:
    """Vectorized GeographicLib `AngNormalize` mapping angles into `(-180, 180]`."""
    lo = float(np.min(deg))
    hi = float(np.max(deg))
    r = deg if (-180.0 <= lo and hi <= 180.0) else _rem360_ieee_noerr(deg)
    if lo == -180.0 or hi > 180.0 or lo < -180.0:
        return np.where(r == -180.0, 180.0, r)
    return r


def _ang_diff_np(x: FloatArray, y: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Vectorized error-free shortest angle `y - x (mod 360)` in `(-180, 180]`."""
    nx = np.where(x == 180.0, 180.0, -x)
    s = nx + y
    v = s - nx
    t = (nx - (s - v)) + (y - v)
    # `nx, y` are already normalized in `(-180, 180]`, so `s` lies in `[-360, 360]`.
    d = np.where(s > 180.0, s - 360.0, np.where(s <= -180.0, s + 360.0, s))
    d = np.where((d == 180.0) & (t > 0.0), -180.0, d)
    s2 = d + t
    v2 = s2 - d
    e2 = (d - (s2 - v2)) + (t - v2)
    return s2, e2


def _convert_aux_np(
    c: _Coeff6,
    y: FloatArray,
    x: FloatArray,
    c2_phi: FloatArray,
    xy_phi: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Vectorized 6-term auxiliary latitude conversion to conformal `(sin chi, cos chi)`."""
    c1, c2, c3, c4, c5, c6 = c
    u = 2.0 * c2_phi
    b5 = u * c6 + c5
    b4 = u * b5 + (c4 - c6)
    b3 = u * b4 - b5 + c3
    b2 = u * b3 - b4 + c2
    b1 = u * b2 - b3 + c1
    d = (2.0 * xy_phi) * b1
    d2 = d * d
    sd = d * (1.0 - d2 * (1.0 / 6.0 - d2 * (1.0 / 120.0)))
    cd = 1.0 - d2 * (0.5 - d2 * (1.0 / 24.0))
    return y * cd + x * sd, x * cd - y * sd


def _dclenshaw_sin6_np(
    c: _Coeff6,
    x_bar: FloatArray,
    dx: FloatArray,
    d2q_dx: FloatArray,
    z_bar: FloatArray,
    dz: FloatArray,
) -> FloatArray:
    """Vectorized 6-term odd-sine divided-difference Clenshaw summation."""
    c1, c2, c3, c4, c5, c6 = c
    b5 = c5 + x_bar * c6
    db5 = dx * c6
    b4 = (c4 - c6) + x_bar * b5 + d2q_dx * db5
    db4 = x_bar * db5 + dx * b5
    b3 = c3 + x_bar * b4 + d2q_dx * db4 - b5
    db3 = x_bar * db4 + dx * b4 - db5
    b2 = c2 + x_bar * b3 + d2q_dx * db3 - b4
    db2 = x_bar * db3 + dx * b3 - db4
    b1 = c1 + x_bar * b2 + d2q_dx * db2 - b3
    db1 = x_bar * db2 + dx * b2 - db3
    res: FloatArray = z_bar * db1 + dz * b1
    return res


def _dclenshaw_cos6_np(
    r: _Coeff6,
    y1: FloatArray,
    x1: FloatArray,
    y2: FloatArray,
    x2: FloatArray,
    c2_1: FloatArray,
    c2_2: FloatArray,
    d: FloatArray,
) -> FloatArray:
    """Vectorized 6-term even-cosine divided-difference Clenshaw summation."""
    d2 = d * d
    max_d = float(np.max(np.abs(d)))
    if max_d < 0.05:
        dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0)))
    else:
        small = np.abs(d) < 0.05
        dsinc_small = 1.0 - (d2 * (1.0 / 6.0)) * (
            1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0))
        )
        dsinc = np.where(small, dsinc_small, (y2 * x1 - y1 * x2) / d)
    x_bar = c2_1 + c2_2
    dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc
    d2q_dx = (0.25 * d2) * dx

    r1, r2, r3, r4, r5, r6 = r
    b5 = r5 + x_bar * r6
    db5 = dx * r6
    b4 = (r4 - r6) + x_bar * b5 + d2q_dx * db5
    db4 = x_bar * db5 + dx * b5
    b3 = r3 + x_bar * b4 + d2q_dx * db4 - b5
    db3 = x_bar * db4 + dx * b4 - db5
    b2 = r2 + x_bar * b3 + d2q_dx * db3 - b4
    db2 = x_bar * db3 + dx * b3 - db4
    b1 = r1 + x_bar * b2 + d2q_dx * db2 - b3
    db1 = x_bar * db2 + dx * b2 - db3
    res: FloatArray = 0.5 * (x_bar * db1 + dx * b1) - db2
    return res


def _two_atanh_small_np(u: FloatArray) -> FloatArray:
    """Evaluate `2 * atanh(u)` to `< 0.5 ULP` for `|u| <= 0.125` with 9 odd Taylor terms."""
    u2 = u * u
    p = 1.0 / 15.0 + u2 * (1.0 / 17.0)
    p = 1.0 / 13.0 + u2 * p
    p = 1.0 / 11.0 + u2 * p
    p = 1.0 / 9.0 + u2 * p
    p = 1.0 / 7.0 + u2 * p
    p = 1.0 / 5.0 + u2 * p
    p = 1.0 / 3.0 + u2 * p
    p = 1.0 + u2 * p
    res: FloatArray = (2.0 * u) * p
    return res


def _fold_compensated_np(s0: FloatArray, s1: FloatArray) -> _Accumulator:
    """Pairwise Dekker-fold `(s0, s1)` arrays into a scalar 106-bit `_Accumulator`."""
    cur = s0.shape[0]
    while cur > 32:
        half = cur // 2
        a0 = s0[:half]
        a1 = s1[:half]
        b0 = s0[half : 2 * half]
        b1 = s1[half : 2 * half]
        t = a0 + b0
        v = t - a0
        e = (a0 - (t - v)) + (b0 - v)
        if cur & 1:
            last0 = float(s0[cur - 1])
            last1 = float(s1[cur - 1])
            ns0 = np.empty(half + 1, dtype=np.float64)
            ns1 = np.empty(half + 1, dtype=np.float64)
            ns0[:half] = t
            ns1[:half] = e + a1 + b1
            ns0[half] = last0
            ns1[half] = last1
            s0, s1 = ns0, ns1
            cur = half + 1
        else:
            s0 = t
            s1 = e + a1 + b1
            cur = half

    acc = _Accumulator()
    for v0, v1 in zip(s0.tolist(), s1.tolist(), strict=True):
        acc.add(v0)
        acc.add(v1)
    return acc


def _two_sum_add_inplace(
    s0: FloatArray, s1: FloatArray, vals: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Dekker-accumulate `vals` into compensated lane arrays `(s0, s1)`."""
    z = vals + s1
    v = z - vals
    u = (vals - (z - v)) + (s1 - v)
    ns0 = z + s0
    v2 = ns0 - z
    ns1 = (z - (ns0 - v2)) + (s0 - v2)
    return ns0, ns1 + u


def _rhumb_polygon_core_scalar(
    la_arr: FloatArray,
    lo_arr: FloatArray,
    *,
    a: float,
    e2: float,
    rq: float,
    c2: float,
    c_chi_phi: _Coeff6,
    c_mu_phi: _Coeff6,
    r_area: _Coeff6,
    is_sphere: bool,
    polyline: bool,
) -> tuple[float, float]:
    m = la_arr.shape[0]
    if m <= 1:
        return 0.0, 0.0

    # Validate all vertices upfront and determine whether a polar shift eliminates cancellation.
    need_area = (not polyline) and (m >= 3)
    all_north_high = need_area
    all_south_high = need_area
    lats_list: list[float] = la_arr.tolist()
    lons_list: list[float] = lo_arr.tolist()
    for i in range(m):
        lat = lats_list[i]
        lon = lons_list[i]
        if not (-90.0 <= lat <= 90.0 and _isfinite(lon)):
            return _NAN, _NAN
        if all_north_high and lat <= 45.0:
            all_north_high = False
        if all_south_high and lat >= -45.0:
            all_south_high = False

    s_shift: float = 1.0 if all_north_high else (-1.0 if all_south_high else 0.0)
    area0 = 4.0 * _PI * c2

    area_acc = _Accumulator()
    perim_acc = _Accumulator()
    crossings = 0

    def _vertex_state(lat: float, lon: float) -> tuple[float, float, float, float, float, float]:
        y, x = _sincosd_lat_scalar(lat)
        if is_sphere:
            yc, xc = y, x
        else:
            yc, xc = _convert_aux_scalar(c_chi_phi, y, x)
        if xc == 0.0:
            psi = math.inf if yc > 0.0 else -math.inf
        else:
            psi = _asinh(yc / xc)
        return _ang_normalize(lon), y, x, yc, xc, psi

    lon0_n, y0, x0, yc0, xc0, psi0 = _vertex_state(lats_list[0], lons_list[0])
    lat1 = lats_list[0]
    lon1_n, y1, x1, yc1, xc1, psi1 = lon0_n, y0, x0, yc0, xc0, psi0

    n_edges = m - 1 if polyline else m
    for idx in range(n_edges):
        if idx + 1 < m:
            lat2 = lats_list[idx + 1]
            lon2_n, y2, x2, yc2, xc2, psi2 = _vertex_state(lat2, lons_list[idx + 1])
        else:
            lat2 = lats_list[0]
            lon2_n, y2, x2, yc2, xc2, psi2 = lon0_n, y0, x0, yc0, xc0, psi0

        lon12_d, lon12_e = _ang_diff(lon1_n, lon2_n)
        lon12 = lon12_d + lon12_e
        lam12 = lon12 * _DEG2RAD

        pole1 = xc1 == 0.0
        pole2 = xc2 == 0.0
        phi12 = (lat2 - lat1) * _DEG2RAD

        # Rhumb edge length `s12` + shared `chi12` / `psi12`
        if lat1 == lat2:
            if pole1:
                s12 = 0.0
            else:
                r_par = a * x1 if is_sphere else (a * x1 / _sqrt(1.0 - e2 * y1 * y1))
                s12 = r_par * (-lam12 if lam12 < 0.0 else lam12)
            chi12 = 0.0
            psi12 = 0.0
        else:
            if is_sphere:
                mu12 = phi12
                chi12 = phi12
            else:
                mu12 = phi12 * (1.0 + _dclenshaw_sin6_scalar(c_mu_phi, y1, x1, y2, x2, phi12))
                chi12 = phi12 * (1.0 + _dclenshaw_sin6_scalar(c_chi_phi, y1, x1, y2, x2, phi12))

            if pole1 or pole2:
                psi12 = math.inf if phi12 > 0.0 else -math.inf
                s12 = rq * (-mu12 if mu12 < 0.0 else mu12)
            else:
                psi12 = _asinh((1.0 / xc1 + 1.0 / xc2) * _tan(0.5 * chi12))
                if lon12 == 0.0:
                    s12 = rq * (-mu12 if mu12 < 0.0 else mu12)
                elif psi12 == 0.0:
                    r_par = a * x1 if is_sphere else (a * x1 / _sqrt(1.0 - e2 * y1 * y1))
                    s12 = r_par * (-lam12 if lam12 < 0.0 else lam12)
                else:
                    s12 = rq * _hypot(lam12, psi12) * abs(mu12 / psi12)

        perim_acc.add(s12)

        if need_area:
            if lon12 != 0.0:
                if pole1 or pole2:
                    if pole1 and pole2:
                        if (yc1 > 0.0) == (yc2 > 0.0):
                            mean_sin_xi = 1.0 if yc1 > 0.0 else -1.0
                        else:
                            mean_sin_xi = 0.0
                    elif pole1:
                        mean_sin_xi = 1.0 if yc1 > 0.0 else -1.0
                    else:
                        mean_sin_xi = 1.0 if yc2 > 0.0 else -1.0
                    mean_shifted = mean_sin_xi - s_shift
                else:
                    if s_shift != 0.0:
                        d0_shifted = _p0_shifted_polar(
                            psi1, psi2, psi12, yc1, xc1, yc2, xc2, s_shift
                        )
                    else:
                        d0_shifted = _p0_divided_diff(psi1, psi2, psi12, yc1)

                    if is_sphere:
                        mean_shifted = d0_shifted
                    elif psi12 == 0.0:
                        dc = _dclenshaw_cos6_scalar(r_area, yc1, xc1, yc2, xc2, 0.0)
                        mean_shifted = d0_shifted + xc1 * dc
                    else:
                        dc = _dclenshaw_cos6_scalar(r_area, yc1, xc1, yc2, xc2, chi12)
                        mean_shifted = d0_shifted + (chi12 / psi12) * dc

                area_acc.add(c2 * lam12 * mean_shifted)
            crossings += _transit(lon1_n, lon2_n, lon12_d)

        lat1, lon1_n, y1, x1, yc1, xc1, psi1 = lat2, lon2_n, y2, x2, yc2, xc2, psi2

    perim = 0.0 if perim_acc.s0 == 0.0 else perim_acc.s0
    if not need_area:
        return 0.0, perim

    area_acc.rem(area0)
    # When `s_shift == 0.0`, apply Karney's meridian-crossing hemisphere adjustment `+-area0/2`.
    # When `s_shift == +-1.0`, the shift `+-2*pi*c^2*w` has already absorbed the parity term
    # analytically (so high-latitude polar polygons lose zero digits to `2.55e14 - 2.55e14`).
    if s_shift == 0.0 and (crossings & 1) != 0:
        area_acc.add((1.0 if area_acc.s0 < 0.0 else -1.0) * 0.5 * area0)

    # Negate for counter-clockwise positive area (matching `geodesic_polygon_area_perimeter`)
    area_acc.negate()

    if area_acc.s0 > 0.5 * area0:
        area_acc.add(-area0)
    elif area_acc.s0 <= -0.5 * area0:
        area_acc.add(area0)

    area = 0.0 if area_acc.s0 == 0.0 else area_acc.s0
    return area, perim


def _rhumb_polygon_core(
    la_arr: FloatArray,
    lo_arr: FloatArray,
    *,
    a: float,
    e2: float,
    rq: float,
    c2: float,
    c_chi_phi: _Coeff6,
    c_mu_phi: _Coeff6,
    r_area: _Coeff6,
    is_sphere: bool,
    polyline: bool,
) -> tuple[float, float]:
    m = la_arr.shape[0]
    if m <= 1:
        return 0.0, 0.0
    if m <= 32:
        return _rhumb_polygon_core_scalar(
            la_arr,
            lo_arr,
            a=a,
            e2=e2,
            rq=rq,
            c2=c2,
            c_chi_phi=c_chi_phi,
            c_mu_phi=c_mu_phi,
            r_area=r_area,
            is_sphere=is_sphere,
            polyline=polyline,
        )

    # Single-pass upfront domain validation & polar-shift detection (`min`/`max` propagate NaN).
    la_min = float(np.min(la_arr))
    la_max = float(np.max(la_arr))
    lo_min = float(np.min(lo_arr))
    lo_max = float(np.max(lo_arr))
    if not (la_min >= -90.0 and la_max <= 90.0 and _isfinite(lo_min) and _isfinite(lo_max)):
        return _NAN, _NAN

    need_area = (not polyline) and (m >= 3)
    all_north_high = need_area and la_min > 45.0
    all_south_high = need_area and (not all_north_high) and la_max < -45.0
    s_shift: float = 1.0 if all_north_high else (-1.0 if all_south_high else 0.0)
    area0 = 4.0 * _PI * c2
    lons_in_range = -180.0 < lo_min and lo_max <= 180.0

    # Process open edges `0..m-1` in L1-cache-resident chunks of 4096 edges so all intermediates
    # (~32 KB each) stay hot in L1/L2 cache instead of thrashing DRAM.
    chunk_edges = 4096
    n_open = m - 1
    acc_width = min(chunk_edges, n_open)
    perim_acc = _Accumulator()
    area_s0: FloatArray = np.zeros(acc_width if need_area else 0, dtype=np.float64)
    area_s1: FloatArray = np.zeros(acc_width if need_area else 0, dtype=np.float64)
    crossings = 0
    maybe_pole = la_min <= -90.0 or la_max >= 90.0
    strict_lons = -180.0 < lo_min and lo_max < 180.0

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for lo_i in range(0, n_open, chunk_edges):
            hi_i = min(lo_i + chunk_edges, n_open)
            k = hi_i - lo_i
            la_c = la_arr[lo_i : hi_i + 1]
            lo_c = lo_arr[lo_i : hi_i + 1]
            lon_c = lo_c if lons_in_range else _ang_normalize_np(lo_c)

            y_c, x_c = _sincosd_lat_noerr(la_c)
            c2_phi = (x_c - y_c) * (x_c + y_c)
            xy_phi = x_c * y_c
            if is_sphere:
                yc_c, xc_c = y_c, x_c
            else:
                yc_c, xc_c = _convert_aux_np(c_chi_phi, y_c, x_c, c2_phi, xy_phi)
            inv_xc = 1.0 / xc_c

            lat1 = la_c[:-1]
            lat2 = la_c[1:]
            lon1 = lon_c[:-1]
            lon2 = lon_c[1:]
            y1 = y_c[:-1]
            y2 = y_c[1:]
            x1 = x_c[:-1]
            x2 = x_c[1:]
            yc1 = yc_c[:-1]
            yc2 = yc_c[1:]
            xc1 = xc_c[:-1]
            xc2 = xc_c[1:]
            ixc1 = inv_xc[:-1]
            ixc2 = inv_xc[1:]

            if strict_lons:
                # Fast TwoSum for `lon2 - lon1` when both lie strictly in `(-180, 180)`.
                s_l = lon2 - lon1
                v_l = s_l - lon2
                t_l = (lon2 - (s_l - v_l)) - (lon1 + v_l)
                d_l = np.where(s_l > 180.0, s_l - 360.0, np.where(s_l <= -180.0, s_l + 360.0, s_l))
                lon12_d = d_l + t_l
                v2_l = lon12_d - d_l
                lon12_e = (d_l - (lon12_d - v2_l)) + (t_l - v2_l)
            else:
                lon12_d, lon12_e = _ang_diff_np(lon1, lon2)
            lon12 = lon12_d + lon12_e
            lam12 = lon12 * _DEG2RAD
            phi12 = (lat2 - lat1) * _DEG2RAD

            if maybe_pole:
                pole1 = xc1 == 0.0
                pole2 = xc2 == 0.0
                any_pole = pole1 | pole2
                has_pole = bool(np.any(any_pole))
            else:
                pole1 = np.empty(0, dtype=np.bool_)
                pole2 = pole1
                any_pole = pole1
                has_pole = False
            same_lat = lat1 == lat2
            has_same_lat = bool(np.any(same_lat))

            if is_sphere:
                mu12 = phi12
                chi12 = phi12
            else:
                d2 = phi12 * phi12
                if float(np.max(np.abs(phi12))) < 0.05:
                    dsinc_p = 1.0 - (d2 * (1.0 / 6.0)) * (
                        1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0))
                    )
                else:
                    small_p = np.abs(phi12) < 0.05
                    dsinc_small_p = 1.0 - (d2 * (1.0 / 6.0)) * (
                        1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0))
                    )
                    dsinc_p = np.where(small_p, dsinc_small_p, (y2 * x1 - y1 * x2) / phi12)
                x_bar_p = c2_phi[:-1] + c2_phi[1:]
                dx_p = -4.0 * (y1 * x2 + x1 * y2) * dsinc_p
                d2q_dx_p = (0.25 * d2) * dx_p
                z_bar_p = xy_phi[:-1] + xy_phi[1:]
                dz_p = 2.0 * (x1 * x2 - y1 * y2) * dsinc_p
                mu12 = phi12 * (
                    1.0 + _dclenshaw_sin6_np(c_mu_phi, x_bar_p, dx_p, d2q_dx_p, z_bar_p, dz_p)
                )
                chi12 = phi12 * (
                    1.0 + _dclenshaw_sin6_np(c_chi_phi, x_bar_p, dx_p, d2q_dx_p, z_bar_p, dz_p)
                )

            t_half = np.tan(0.5 * chi12)
            psi12 = np.arcsinh((ixc1 + ixc2) * t_half)
            inv_psi = 1.0 / psi12

            # Edge distances `s12` (`sqrt(a*a + b*b)` is overflow-free for finite `|psi12| < 710`)
            s_oblique = rq * np.sqrt(lam12 * lam12 + psi12 * psi12) * np.abs(mu12 * inv_psi)
            lon_zero = lon12 == 0.0
            has_lon_zero = bool(np.any(lon_zero))
            psi_inf = np.isinf(psi12) if maybe_pole else np.empty(0, dtype=np.bool_)
            has_psi_inf = maybe_pole and bool(np.any(psi_inf))
            if has_pole or has_lon_zero or has_psi_inf:
                use_merid = lon_zero
                if has_pole:
                    use_merid = use_merid | any_pole
                if has_psi_inf:
                    use_merid = use_merid | psi_inf
                s12 = np.where(use_merid, rq * np.abs(mu12), s_oblique)
            else:
                use_merid = np.empty(0, dtype=np.bool_)
                s12 = s_oblique
            psi_zero_raw = psi12 == 0.0
            has_psi_zero_raw = bool(np.any(psi_zero_raw))
            if has_same_lat or has_psi_zero_raw:
                use_par = (
                    same_lat | ((~use_merid) & psi_zero_raw)
                    if use_merid.size > 0
                    else (same_lat | psi_zero_raw)
                )
                r_par = a * x1 if is_sphere else (a * x1 / np.sqrt(1.0 - e2 * y1 * y1))
                s_par = (
                    np.where(pole1, 0.0, r_par * np.abs(lam12))
                    if has_pole
                    else (r_par * np.abs(lam12))
                )
                s12 = np.where(use_par, s_par, s12)

            perim_acc.add(float(np.sum(s12)))

            if need_area:
                has_psi_zero = has_same_lat or has_psi_zero_raw
                psi_zero = (same_lat | psi_zero_raw) if has_psi_zero else same_lat
                if s_shift != 0.0:
                    u_pol = (xc1 + xc2) * t_half / (2.0 + np.abs(yc1) + np.abs(yc2))
                    if s_shift > 0.0:
                        u_pol = -u_pol
                    p0_s = _two_atanh_small_np(u_pol) * inv_psi
                    if has_psi_zero:
                        p0_z = -(xc1 * xc1) / (1.0 + np.abs(yc1))
                        if s_shift < 0.0:
                            p0_z = -p0_z
                        p0_s = np.where(psi_zero, p0_z, p0_s)
                else:
                    u = (yc1 + yc2) * t_half / (xc1 + xc2)
                    if float(np.max(np.abs(u))) <= 0.125:
                        num = _two_atanh_small_np(u)
                    else:
                        small_u = np.abs(u) <= 0.125
                        u_safe = np.where(small_u, u, 0.0)
                        num = np.where(small_u, _two_atanh_small_np(u_safe), np.log(xc1 * ixc2))
                    p0_s = num * inv_psi
                    if has_psi_zero:
                        p0_s = np.where(psi_zero, yc1, p0_s)

                if is_sphere:
                    mean_shifted = p0_s
                else:
                    c2_c = (xc_c - yc_c) * (xc_c + yc_c)
                    chi_eff = np.where(psi_zero, 0.0, chi12) if has_psi_zero else chi12
                    dc = _dclenshaw_cos6_np(
                        r_area, yc1, xc1, yc2, xc2, c2_c[:-1], c2_c[1:], chi_eff
                    )
                    if has_psi_zero or has_psi_inf:
                        chi_over_psi = (
                            np.where(psi_inf, 0.0, chi12 * inv_psi)
                            if has_psi_inf
                            else (chi12 * inv_psi)
                        )
                        if has_psi_zero:
                            chi_over_psi = np.where(psi_zero, xc1, chi_over_psi)
                    else:
                        chi_over_psi = chi12 * inv_psi
                    mean_shifted = p0_s + chi_over_psi * dc

                if has_pole:
                    both_pole = pole1 & pole2
                    same_hemi_poles = (yc1 > 0.0) == (yc2 > 0.0)
                    mean_pole = np.where(
                        both_pole,
                        np.where(same_hemi_poles, np.where(yc1 > 0.0, 1.0, -1.0), 0.0),
                        np.where(
                            pole1,
                            np.where(yc1 > 0.0, 1.0, -1.0),
                            np.where(yc2 > 0.0, 1.0, -1.0),
                        ),
                    )
                    mean_shifted = np.where(any_pole, mean_pole - s_shift, mean_shifted)

                big_s12 = (
                    np.where(lon_zero, 0.0, c2 * lam12 * mean_shifted)
                    if has_lon_zero
                    else (c2 * lam12 * mean_shifted)
                )
                if k == acc_width:
                    area_s0, area_s1 = _two_sum_add_inplace(area_s0, area_s1, big_s12)
                else:
                    na0, na1 = _two_sum_add_inplace(area_s0[:k], area_s1[:k], big_s12)
                    area_s0[:k] = na0
                    area_s1[:k] = na1

                pos_t = (lon12_d > 0.0) & (
                    ((lon1 < 0.0) & (lon2 >= 0.0)) | ((lon1 > 0.0) & (lon2 == 0.0))
                )
                neg_t = (lon12_d < 0.0) & (lon1 >= 0.0) & (lon2 < 0.0)
                crossings += int(np.count_nonzero(pos_t)) - int(np.count_nonzero(neg_t))

    area_acc = _fold_compensated_np(area_s0, area_s1) if need_area else _Accumulator()

    # Closing edge `(m - 1) -> 0` for closed polygons (avoids `np.roll` array copies).
    if not polyline:
        c_lat1 = float(la_arr[m - 1])
        c_lat2 = float(la_arr[0])
        c_lon1 = _ang_normalize(float(lo_arr[m - 1]))
        c_lon2 = _ang_normalize(float(lo_arr[0]))
        c_y1, c_x1 = _sincosd_lat_scalar(c_lat1)
        c_y2, c_x2 = _sincosd_lat_scalar(c_lat2)
        if is_sphere:
            c_yc1, c_xc1 = c_y1, c_x1
            c_yc2, c_xc2 = c_y2, c_x2
        else:
            c_yc1, c_xc1 = _convert_aux_scalar(c_chi_phi, c_y1, c_x1)
            c_yc2, c_xc2 = _convert_aux_scalar(c_chi_phi, c_y2, c_x2)
        c_psi1 = (math.inf if c_yc1 > 0.0 else -math.inf) if c_xc1 == 0.0 else _asinh(c_yc1 / c_xc1)
        c_psi2 = (math.inf if c_yc2 > 0.0 else -math.inf) if c_xc2 == 0.0 else _asinh(c_yc2 / c_xc2)

        c_lon12_d, c_lon12_e = _ang_diff(c_lon1, c_lon2)
        c_lon12 = c_lon12_d + c_lon12_e
        c_lam12 = c_lon12 * _DEG2RAD
        c_pole1 = c_xc1 == 0.0
        c_pole2 = c_xc2 == 0.0
        c_phi12 = (c_lat2 - c_lat1) * _DEG2RAD

        if c_lat1 == c_lat2:
            if c_pole1:
                c_s12 = 0.0
            else:
                c_r_par = a * c_x1 if is_sphere else (a * c_x1 / _sqrt(1.0 - e2 * c_y1 * c_y1))
                c_s12 = c_r_par * (-c_lam12 if c_lam12 < 0.0 else c_lam12)
            c_chi12 = 0.0
            c_psi12 = 0.0
        else:
            if is_sphere:
                c_mu12 = c_phi12
                c_chi12 = c_phi12
            else:
                c_mu12 = c_phi12 * (
                    1.0 + _dclenshaw_sin6_scalar(c_mu_phi, c_y1, c_x1, c_y2, c_x2, c_phi12)
                )
                c_chi12 = c_phi12 * (
                    1.0 + _dclenshaw_sin6_scalar(c_chi_phi, c_y1, c_x1, c_y2, c_x2, c_phi12)
                )
            if c_pole1 or c_pole2:
                c_psi12 = math.inf if c_phi12 > 0.0 else -math.inf
                c_s12 = rq * (-c_mu12 if c_mu12 < 0.0 else c_mu12)
            else:
                c_psi12 = _asinh((1.0 / c_xc1 + 1.0 / c_xc2) * _tan(0.5 * c_chi12))
                if c_lon12 == 0.0:
                    c_s12 = rq * (-c_mu12 if c_mu12 < 0.0 else c_mu12)
                elif c_psi12 == 0.0:
                    c_r_par = a * c_x1 if is_sphere else (a * c_x1 / _sqrt(1.0 - e2 * c_y1 * c_y1))
                    c_s12 = c_r_par * (-c_lam12 if c_lam12 < 0.0 else c_lam12)
                else:
                    c_s12 = rq * _hypot(c_lam12, c_psi12) * abs(c_mu12 / c_psi12)

        perim_acc.add(c_s12)

        if need_area:
            if c_lon12 != 0.0:
                if c_pole1 or c_pole2:
                    if c_pole1 and c_pole2:
                        if (c_yc1 > 0.0) == (c_yc2 > 0.0):
                            c_ms = 1.0 if c_yc1 > 0.0 else -1.0
                        else:
                            c_ms = 0.0
                    elif c_pole1:
                        c_ms = 1.0 if c_yc1 > 0.0 else -1.0
                    else:
                        c_ms = 1.0 if c_yc2 > 0.0 else -1.0
                    c_mean = c_ms - s_shift
                else:
                    if s_shift != 0.0:
                        c_d0 = _p0_shifted_polar(
                            c_psi1, c_psi2, c_psi12, c_yc1, c_xc1, c_yc2, c_xc2, s_shift
                        )
                    else:
                        c_d0 = _p0_divided_diff(c_psi1, c_psi2, c_psi12, c_yc1)
                    if is_sphere:
                        c_mean = c_d0
                    elif c_psi12 == 0.0:
                        c_dc = _dclenshaw_cos6_scalar(r_area, c_yc1, c_xc1, c_yc2, c_xc2, 0.0)
                        c_mean = c_d0 + c_xc1 * c_dc
                    else:
                        c_dc = _dclenshaw_cos6_scalar(r_area, c_yc1, c_xc1, c_yc2, c_xc2, c_chi12)
                        c_mean = c_d0 + (c_chi12 / c_psi12) * c_dc
                area_acc.add(c2 * c_lam12 * c_mean)
            crossings += _transit(c_lon1, c_lon2, c_lon12_d)

    perim = 0.0 if perim_acc.s0 == 0.0 else perim_acc.s0
    if not need_area:
        return 0.0, perim

    area_acc.rem(area0)
    if s_shift == 0.0 and (crossings & 1) != 0:
        area_acc.add((1.0 if area_acc.s0 < 0.0 else -1.0) * 0.5 * area0)

    area_acc.negate()
    if area_acc.s0 > 0.5 * area0:
        area_acc.add(-area0)
    elif area_acc.s0 <= -0.5 * area0:
        area_acc.add(area0)

    area = 0.0 if area_acc.s0 == 0.0 else area_acc.s0
    return area, perim


def rhumb_polygon_area_perimeter_numpy(
    lats: ArrayLike,
    lons: ArrayLike,
    *,
    polyline: bool = False,
) -> tuple[float, float]:
    """Compute signed WGS84 rhumb polygon `(area_m2, perimeter_m)` using Karney (2024b).

    Counter-clockwise vertex order yields positive area in `(-area0/2, area0/2]`, matching
    `geodesic_polygon_area_perimeter`. The polygon is closed implicitly unless
    `polyline=True` (which returns `(0.0, path_length_m)`). `M <= 1` returns `(0.0, 0.0)`;
    any domain-invalid vertex returns `(NaN, NaN)`.
    """
    la, lo = _as_vertex_arrays(lats, lons)
    return _rhumb_polygon_core(
        la,
        lo,
        a=WGS84_A,
        e2=WGS84_E2,
        rq=WGS84_RQ,
        c2=WGS84_C2,
        c_chi_phi=_WGS84_C_CHI_PHI,
        c_mu_phi=_WGS84_C_MU_PHI,
        r_area=WGS84_RHUMB_AREA_R,
        is_sphere=False,
        polyline=polyline,
    )


def rhumb_polygon_area_perimeter_ellipsoid_numpy(
    lats: ArrayLike,
    lons: ArrayLike,
    *,
    a: float,
    f: float,
    rq: float | None = None,
    c_chi_phi: _Coeff6 | None = None,
    c_mu_phi: _Coeff6 | None = None,
    r_area: _Coeff6 | None = None,
    c2: float | None = None,
    polyline: bool = False,
) -> tuple[float, float]:
    """Compute signed rhumb polygon `(area_m2, perimeter_m)` on an arbitrary ellipsoid `(a, f)`.

    Supports oblate (`0 < f <= 0.01`), exact spherical (`f == 0`), and prolate
    (`-0.01 <= f < 0`) ellipsoids.
    """
    a_f = float(a)
    f_f = float(f)
    if not (_isfinite(a_f) and a_f > 0.0):
        raise ValueError(f"Equatorial radius a must be finite and > 0, got {a!r}.")
    if not (_isfinite(f_f) and abs(f_f) <= _F_MAX):
        raise ValueError(
            f"Flattening f must satisfy |f| <= {_F_MAX} (1/100) for O(n^6) accuracy, got {f!r}."
        )
    la, lo = _as_vertex_arrays(lats, lons)
    is_sphere = f_f == 0.0
    if is_sphere:
        zero6: _Coeff6 = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return _rhumb_polygon_core(
            la,
            lo,
            a=a_f,
            e2=0.0,
            rq=a_f,
            c2=a_f * a_f,
            c_chi_phi=zero6,
            c_mu_phi=zero6,
            r_area=zero6,
            is_sphere=True,
            polyline=polyline,
        )

    n = f_f / (2.0 - f_f)
    e2 = f_f * (2.0 - f_f)
    rq_v = (
        rq
        if rq is not None
        else (a_f / (1.0 + n))
        * (
            1.0
            + n**2 * (1.0 / 4.0)
            + n**4 * (1.0 / 64.0)
            + n**6 * (1.0 / 256.0)
            + n**8 * (25.0 / 16384.0)
        )
    )
    c2_v = c2 if c2 is not None else compute_authalic_c2(a_f, f_f)
    if c_chi_phi is None:
        t_cp = _eval_horner_n(C_CHI_PHI_EXACT, n)
        c_cp: _Coeff6 = (t_cp[0], t_cp[1], t_cp[2], t_cp[3], t_cp[4], t_cp[5])
    else:
        c_cp = c_chi_phi
    if c_mu_phi is None:
        t_mp = _eval_horner_n(C_MU_PHI_EXACT, n)
        c_mp: _Coeff6 = (t_mp[0], t_mp[1], t_mp[2], t_mp[3], t_mp[4], t_mp[5])
    else:
        c_mp = c_mu_phi
    r_v = r_area if r_area is not None else compute_rhumb_area_r(n)
    return _rhumb_polygon_core(
        la,
        lo,
        a=a_f,
        e2=e2,
        rq=rq_v,
        c2=c2_v,
        c_chi_phi=c_cp,
        c_mu_phi=c_mp,
        r_area=r_v,
        is_sphere=False,
        polyline=polyline,
    )


def rhumb_polygon_area_perimeter(
    lats: ArrayLike,
    lons: ArrayLike,
    *,
    ellipsoid: Any = None,
    polyline: bool = False,
) -> tuple[float, float]:
    """Compute signed rhumb polygon `(area_m2, perimeter_m)` on WGS84 or a custom `Ellipsoid`."""
    if ellipsoid is None:
        return rhumb_polygon_area_perimeter_numpy(lats, lons, polyline=polyline)
    if getattr(ellipsoid, "_is_wgs84", False):
        return rhumb_polygon_area_perimeter_numpy(lats, lons, polyline=polyline)
    return rhumb_polygon_area_perimeter_ellipsoid_numpy(
        lats,
        lons,
        a=float(ellipsoid._a),
        f=float(ellipsoid._f),
        rq=float(ellipsoid._rq),
        c_chi_phi=ellipsoid._c_chi_phi,
        c_mu_phi=ellipsoid._c_mu_phi,
        polyline=polyline,
    )


__all__ = [
    "RHUMB_AREA_R_EXACT",
    "WGS84_C2",
    "WGS84_RHUMB_AREA_R",
    "WGS84_TOTAL_AREA",
    "compute_authalic_c2",
    "compute_rhumb_area_r",
    "rhumb_polygon_area_perimeter",
    "rhumb_polygon_area_perimeter_ellipsoid_numpy",
    "rhumb_polygon_area_perimeter_numpy",
]
