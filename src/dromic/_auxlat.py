"""WGS84 auxiliary latitude conversions and divided-difference Clenshaw summation.

Ported from GeographicLib v2.4 (MIT License, Copyright (c) 2008-2024 Charles Karney):
- `include/GeographicLib/AuxAngle.hpp`: normalized 2D `(y, x) = (sin, cos)` angle representation.
- `src/AuxLatitude.cpp`: 6th-order Clenshaw series conversions between phi, chi, mu, psi.
- `src/DAuxLatitude.cpp`: 2x2 matrix divided-difference Clenshaw summation (`DClenshaw`).

References:
- C. F. F. Karney, "On auxiliary latitudes," Survey Review 56(395), 165-180 (2024),
  Section 6, Eqs. (38)-(43) (arXiv:2212.05818).
- C. F. F. Karney, "The area of rhumb polygons," Stud. Geophys. Geod. 68, 99-120 (2024),
  Appendix B (arXiv:2303.03219).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from dromic._constants import (
    C_CHI_MU,
    C_CHI_PHI,
    C_MU_CHI,
    C_MU_PHI,
    C_PHI_CHI,
    C_PHI_MU,
)
from dromic._math import atan2d, sincosd
from dromic._types import ArrayLike, FloatArray

_BoolArray = NDArray[np.bool_]


def clenshaw_sin6(coeffs: tuple[float, ...], y: FloatArray, x: FloatArray) -> FloatArray:
    """Evaluate sum_{k=1..6} coeffs[k-1] * sin(2*k*eta) given (y, x) = (sin eta, cos eta).

    Uses Clenshaw backward recurrence on u = 2*cos(2*eta) = 2*(x - y)*(x + y),
    multiplying by sin(2*eta) = 2*x*y at the end so the factor x = cos(eta) is
    preserved down to x == 0 at the poles.
    """
    c1, c2, c3, c4, c5, c6 = coeffs
    u = 2.0 * (x - y) * (x + y)
    b5 = u * c6 + c5
    b4 = u * b5 + (c4 - c6)
    b3 = u * b4 - b5 + c3
    b2 = u * b3 - b4 + c2
    b1 = u * b2 - b3 + c1
    return (2.0 * x * y) * b1


def _small_sincos(d_eta: FloatArray) -> tuple[FloatArray, FloatArray]:
    """53-bit exact (sin(d), cos(d)) for WGS84 auxiliary deltas |d| <= 2*n ~= 3.36e-3 rad.

    Truncation errors: |d|^7/5040 <= 1e-21 (sin) and |d|^6/720 <= 2e-18 (cos),
    both > 50x below IEEE 754 float64 half-ULP (1.11e-16).
    """
    d2 = d_eta * d_eta
    s_d = d_eta * (1.0 - d2 * (1.0 / 6.0 - d2 * (1.0 / 120.0)))
    c_d = 1.0 - d2 * (0.5 - d2 * (1.0 / 24.0))
    return s_d, c_d


def convert_aux(
    coeffs: tuple[float, ...], y: FloatArray, x: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Convert normalized AuxAngle (y, x) via 6th-order series and small-angle rotation.

    Ported from GeographicLib `AuxLatitude::Convert` and `AuxAngle::operator+=`.
    Retains full 53-bit precision in x = cos(zeta) up to the poles (`x == 0`).
    """
    d_eta = clenshaw_sin6(coeffs, y, x)
    s_d, c_d = _small_sincos(d_eta)
    y_out = y * c_d + x * s_d
    x_out = x * c_d - y * s_d
    return y_out, x_out


def convert_aux_cos(coeffs: tuple[float, ...], y: FloatArray, x: FloatArray) -> FloatArray:
    """Return only x_out = cos(zeta) from convert_aux (skips y_out when unused)."""
    d_eta = clenshaw_sin6(coeffs, y, x)
    s_d, c_d = _small_sincos(d_eta)
    return x * c_d - y * s_d


def _convert_aux_cos_from_cs_inplace(
    coeffs: tuple[float, float, float, float, float, float],
    y: FloatArray,
    x: FloatArray,
    c2: FloatArray,
    s2: FloatArray,
    out: FloatArray,
    u: FloatArray,
    b0: FloatArray,
    b1: FloatArray,
    t0: FloatArray,
) -> None:
    """In-place `convert_aux_cos` reusing precomputed `c2=(x-y)*(x+y)` and `s2=x*y`."""
    c1, c2c, c3, c4, c5, c6 = coeffs
    np.multiply(c2, 2.0, out=u)
    np.multiply(u, c6, out=b0)
    b0 += c5
    np.multiply(u, b0, out=b1)
    b1 += c4 - c6
    np.multiply(u, b1, out=t0)
    t0 -= b0
    np.add(t0, c3, out=b0)
    np.multiply(u, b0, out=t0)
    t0 -= b1
    np.add(t0, c2c, out=b1)
    np.multiply(u, b1, out=t0)
    t0 -= b0
    np.add(t0, c1, out=b0)
    np.multiply(s2, 2.0, out=u)
    u *= b0
    np.multiply(u, u, out=b0)
    np.multiply(b0, 1.0 / 120.0, out=b1)
    np.subtract(1.0 / 6.0, b1, out=b1)
    b1 *= b0
    np.subtract(1.0, b1, out=b1)
    b1 *= u
    np.multiply(b0, 1.0 / 24.0, out=t0)
    np.subtract(0.5, t0, out=t0)
    t0 *= b0
    np.subtract(1.0, t0, out=t0)
    np.multiply(x, t0, out=out)
    b1 *= y
    out -= b1


def _convert_aux_from_cs_inplace(
    coeffs: tuple[float, float, float, float, float, float],
    y: FloatArray,
    x: FloatArray,
    c2: FloatArray,
    s2: FloatArray,
    y_out: FloatArray,
    x_out: FloatArray,
    u: FloatArray,
    b0: FloatArray,
    b1: FloatArray,
    t0: FloatArray,
) -> None:
    """In-place `convert_aux` reusing precomputed `c2=(x-y)*(x+y)` and `s2=x*y`."""
    c1, c2c, c3, c4, c5, c6 = coeffs
    np.multiply(c2, 2.0, out=u)
    np.multiply(u, c6, out=b0)
    b0 += c5
    np.multiply(u, b0, out=b1)
    b1 += c4 - c6
    np.multiply(u, b1, out=t0)
    t0 -= b0
    np.add(t0, c3, out=b0)
    np.multiply(u, b0, out=t0)
    t0 -= b1
    np.add(t0, c2c, out=b1)
    np.multiply(u, b1, out=t0)
    t0 -= b0
    np.add(t0, c1, out=b0)
    np.multiply(s2, 2.0, out=u)
    u *= b0
    np.multiply(u, u, out=b0)
    np.multiply(b0, 1.0 / 120.0, out=b1)
    np.subtract(1.0 / 6.0, b1, out=b1)
    b1 *= b0
    np.subtract(1.0, b1, out=b1)
    b1 *= u
    np.multiply(b0, 1.0 / 24.0, out=t0)
    np.subtract(0.5, t0, out=t0)
    t0 *= b0
    np.subtract(1.0, t0, out=t0)
    np.multiply(y, t0, out=y_out)
    np.multiply(x, b1, out=u)
    y_out += u
    np.multiply(x, t0, out=x_out)
    np.multiply(y, b1, out=u)
    x_out -= u


def _dclenshaw_setup_from_cs_inplace(
    y1: FloatArray | float,
    x1: FloatArray | float,
    y2: FloatArray | float,
    x2: FloatArray | float,
    c2_1: FloatArray | float,
    s2_1: FloatArray | float,
    c2_2: FloatArray | float,
    s2_2: FloatArray | float,
    d: FloatArray,
    x_bar: FloatArray,
    dx: FloatArray,
    d2q_dx: FloatArray,
    z_bar: FloatArray,
    dz: FloatArray,
    t0: FloatArray,
    t1: FloatArray,
    t2: FloatArray,
    b0: _BoolArray,
) -> None:
    """In-place divided-difference Clenshaw setup reusing precomputed `c2` and `s2`."""
    np.multiply(d, d, out=t0)
    np.abs(d, out=t1)
    np.less(t1, 0.05, out=b0)
    if bool(b0.any()):
        if bool(b0.all()):
            np.multiply(t0, 1.0 / 42.0, out=t1)
            np.subtract(1.0, t1, out=t1)
            np.multiply(t0, 1.0 / 20.0, out=t2)
            t1 *= t2
            np.subtract(1.0, t1, out=t1)
            np.multiply(t0, 1.0 / 6.0, out=t2)
            t1 *= t2
            np.subtract(1.0, t1, out=t1)
        else:
            np.multiply(y2, x1, out=t1)
            np.multiply(y1, x2, out=t2)
            t1 -= t2
            d_safe = np.where(b0, 1.0, d)
            t1 /= d_safe
            d2_s = t0[b0]
            t1[b0] = 1.0 - (d2_s * (1.0 / 6.0)) * (
                1.0 - (d2_s * (1.0 / 20.0)) * (1.0 - d2_s * (1.0 / 42.0))
            )
    else:
        np.multiply(y2, x1, out=t1)
        np.multiply(y1, x2, out=t2)
        t1 -= t2
        t1 /= d

    np.add(c2_1, c2_2, out=x_bar)
    np.add(s2_1, s2_2, out=z_bar)

    np.multiply(y1, x2, out=dx)
    np.multiply(x1, y2, out=t2)
    dx += t2
    dx *= -4.0
    dx *= t1

    np.multiply(t0, 0.25, out=d2q_dx)
    d2q_dx *= dx

    np.multiply(x1, x2, out=dz)
    np.multiply(y1, y2, out=t2)
    dz -= t2
    dz *= 2.0
    dz *= t1


def _dclenshaw_eval6_inplace(
    coeffs: tuple[float, float, float, float, float, float],
    x_bar: FloatArray,
    dx: FloatArray,
    d2q_dx: FloatArray,
    z_bar: FloatArray,
    dz: FloatArray,
    out: FloatArray,
    b_prev: FloatArray,
    b_cur: FloatArray,
    db_prev: FloatArray,
    db_cur: FloatArray,
    t0: FloatArray,
    t1: FloatArray,
) -> None:
    """In-place 6th-order divided-difference Clenshaw eval (zero temporary allocations)."""
    c1, c2, c3, c4, c5, c6 = coeffs
    np.multiply(x_bar, c6, out=b_prev)
    b_prev += c5
    np.multiply(dx, c6, out=db_prev)

    np.multiply(x_bar, b_prev, out=b_cur)
    b_cur += c4 - c6
    np.multiply(d2q_dx, db_prev, out=t0)
    b_cur += t0
    np.multiply(x_bar, db_prev, out=db_cur)
    np.multiply(dx, b_prev, out=t0)
    db_cur += t0

    bc, bp, dbc, dbp = b_cur, b_prev, db_cur, db_prev
    for ck in (c3, c2, c1):
        np.multiply(x_bar, bc, out=t0)
        t0 += ck
        np.multiply(d2q_dx, dbc, out=t1)
        t0 += t1
        np.subtract(t0, bp, out=bp)
        np.multiply(x_bar, dbc, out=t0)
        np.multiply(dx, bc, out=t1)
        t0 += t1
        np.subtract(t0, dbp, out=dbp)
        bc, bp = bp, bc
        dbc, dbp = dbp, dbc

    np.multiply(z_bar, dbc, out=out)
    np.multiply(dz, bc, out=t0)
    out += t0


def _dclenshaw_setup(
    y1: FloatArray,
    x1: FloatArray,
    y2: FloatArray,
    x2: FloatArray,
    d: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Precompute shared midpoint/difference factors for 2x2 divided-difference Clenshaw."""
    d2 = d * d
    small = np.abs(d) < 0.05
    if bool(np.any(small)):
        d_safe = np.where(small, 1.0, d)
        dsinc_small = 1.0 - (d2 * (1.0 / 6.0)) * (
            1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0))
        )
        dsinc_large = (y2 * x1 - y1 * x2) / d_safe
        dsinc = np.where(small, dsinc_small, dsinc_large)
    else:
        dsinc = (y2 * x1 - y1 * x2) / d

    sin_sum = y1 * x2 + x1 * y2
    cos_sum = x1 * x2 - y1 * y2

    x_bar = (x1 - y1) * (x1 + y1) + (x2 - y2) * (x2 + y2)
    dx = -4.0 * sin_sum * dsinc
    d2_quarter_dx = (0.25 * d2) * dx
    z_bar = x1 * y1 + x2 * y2
    dz = 2.0 * cos_sum * dsinc
    return x_bar, dx, d2_quarter_dx, z_bar, dz


def _dclenshaw_eval6(
    coeffs: tuple[float, ...],
    x_bar: FloatArray,
    dx: FloatArray,
    d2_quarter_dx: FloatArray,
    z_bar: FloatArray,
    dz: FloatArray,
) -> FloatArray:
    c1, c2, c3, c4, c5, c6 = coeffs
    b5_bar = c5 + x_bar * c6
    db5 = dx * c6
    b4_bar = (c4 - c6) + x_bar * b5_bar + d2_quarter_dx * db5
    db4 = x_bar * db5 + dx * b5_bar
    b3_bar = c3 + x_bar * b4_bar + d2_quarter_dx * db4 - b5_bar
    db3 = x_bar * db4 + dx * b4_bar - db5
    b2_bar = c2 + x_bar * b3_bar + d2_quarter_dx * db3 - b4_bar
    db2 = x_bar * db3 + dx * b3_bar - db4
    b1_bar = c1 + x_bar * b2_bar + d2_quarter_dx * db2 - b3_bar
    db1 = x_bar * db2 + dx * b2_bar - db3
    return z_bar * db1 + dz * b1_bar


def dclenshaw_sin6(
    coeffs: tuple[float, ...],
    y1: FloatArray,
    x1: FloatArray,
    y2: FloatArray,
    x2: FloatArray,
    d: FloatArray,
) -> FloatArray:
    """Compute divided difference (S(eta2) - S(eta1)) / (eta2 - eta1) for S = sum c_k sin(2k eta).

    Implements the 2x2 matrix divided-difference Clenshaw recurrence from Karney (2024b)
    Appendix B (`DAuxLatitude::DClenshaw`). At d == 0, analytically evaluates the exact
    derivative sum_{k=1..6} 2*k*c_k*cos(2*k*eta).
    """
    x_bar, dx, d2_quarter_dx, z_bar, dz = _dclenshaw_setup(y1, x1, y2, x2, d)
    return _dclenshaw_eval6(coeffs, x_bar, dx, d2_quarter_dx, z_bar, dz)


def dclenshaw_sin6_pair(
    coeffs_a: tuple[float, ...],
    coeffs_b: tuple[float, ...],
    y1: FloatArray,
    x1: FloatArray,
    y2: FloatArray,
    x2: FloatArray,
    d: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Evaluate two 6th-order divided-difference Clenshaw sums sharing setup arrays."""
    x_bar, dx, d2_quarter_dx, z_bar, dz = _dclenshaw_setup(y1, x1, y2, x2, d)
    res_a = _dclenshaw_eval6(coeffs_a, x_bar, dx, d2_quarter_dx, z_bar, dz)
    res_b = _dclenshaw_eval6(coeffs_b, x_bar, dx, d2_quarter_dx, z_bar, dz)
    return res_a, res_b


def _deg_convert(coeffs: tuple[float, ...], lat_deg: ArrayLike) -> FloatArray:
    arr = np.asarray(lat_deg, dtype=np.float64)
    y, x = sincosd(arr)
    yo, xo = convert_aux(coeffs, y, x)
    return atan2d(yo, xo)


def phi_to_chi(phi_deg: ArrayLike) -> FloatArray:
    """Convert geodetic latitude phi (deg) to conformal latitude chi (deg)."""
    return _deg_convert(C_CHI_PHI, phi_deg)


def chi_to_phi(chi_deg: ArrayLike) -> FloatArray:
    """Convert conformal latitude chi (deg) to geodetic latitude phi (deg)."""
    return _deg_convert(C_PHI_CHI, chi_deg)


def phi_to_mu(phi_deg: ArrayLike) -> FloatArray:
    """Convert geodetic latitude phi (deg) to rectifying latitude mu (deg)."""
    return _deg_convert(C_MU_PHI, phi_deg)


def mu_to_phi(mu_deg: ArrayLike) -> FloatArray:
    """Convert rectifying latitude mu (deg) to geodetic latitude phi (deg)."""
    return _deg_convert(C_PHI_MU, mu_deg)


def chi_to_mu(chi_deg: ArrayLike) -> FloatArray:
    """Convert conformal latitude chi (deg) to rectifying latitude mu (deg)."""
    return _deg_convert(C_MU_CHI, chi_deg)


def mu_to_chi(mu_deg: ArrayLike) -> FloatArray:
    """Convert rectifying latitude mu (deg) to conformal latitude chi (deg)."""
    return _deg_convert(C_CHI_MU, mu_deg)


def chi_to_psi(chi_deg: ArrayLike) -> FloatArray:
    """Convert conformal latitude chi (deg) to isometric latitude psi (rad)."""
    arr = np.asarray(chi_deg, dtype=np.float64)
    y, x = sincosd(arr)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.arcsinh(y / x)


def psi_to_chi(psi_rad: ArrayLike) -> FloatArray:
    """Convert isometric latitude psi (rad) to conformal latitude chi (deg)."""
    arr = np.asarray(psi_rad, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        finite_small = np.abs(arr) <= 700.0
        s = np.where(finite_small, np.sinh(np.where(finite_small, arr, 0.0)), np.sign(arr))
        c = np.where(finite_small, 1.0, 0.0)
        out = atan2d(s, c)
        return np.where(np.isnan(arr), np.nan, out)


def phi_to_psi(phi_deg: ArrayLike) -> FloatArray:
    """Convert geodetic latitude phi (deg) to isometric latitude psi (rad)."""
    arr = np.asarray(phi_deg, dtype=np.float64)
    y, x = sincosd(arr)
    yc, xc = convert_aux(C_CHI_PHI, y, x)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.arcsinh(yc / xc)


def psi_to_phi(psi_rad: ArrayLike) -> FloatArray:
    """Convert isometric latitude psi (rad) to geodetic latitude phi (deg)."""
    arr = np.asarray(psi_rad, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        finite_small = np.abs(arr) <= 700.0
        s = np.where(finite_small, np.sinh(np.where(finite_small, arr, 0.0)), np.sign(arr))
        c = np.where(finite_small, 1.0, 0.0)
        h = np.hypot(c, s)
        yc = s / np.where(h == 0.0, 1.0, h)
        xc = c / np.where(h == 0.0, 1.0, h)
        yp, xp = convert_aux(C_PHI_CHI, yc, xc)
        out = atan2d(yp, xp)
        return np.where(np.isnan(arr), np.nan, out)
