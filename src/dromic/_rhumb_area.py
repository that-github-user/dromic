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
from dromic._math import _as_float64_masked_safe, _sincosd_lat_scalar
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
