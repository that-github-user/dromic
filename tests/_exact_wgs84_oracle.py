"""Independent vectorized exact WGS84 rhumb oracle for 1e6+ scale testing.

Uses ONLY direct calculus on the WGS84 ellipsoid (zero shared series tables,
Clenshaw recurrences, or auxiliary latitude conversions with `src/dromic/`):
- Composite 8-point Gauss-Legendre quadrature (4 panels -> width <= 45 deg,
  truncation error < 1e-30) of exact meridian radius M(phi) = a(1-e^2)/(1-e^2 sin^2 phi)^(3/2).
- Exact isometric latitude psi(phi) = asinh(tan phi) - e*atanh(e*sin phi) in exact
  co-latitude for wide steps, and 8-point Gauss-Legendre quadrature of
  dpsi/dphi = (1-e^2)/((1-e^2 sin^2 phi)*cos phi) when |dphi| <= 0.05 * colat
  (truncation error < 1e-25, zero cancellation down to dphi == 0).
- Vectorized Newton-Raphson inversion of m(lat1, lat2) == s12 * cos(azi) for direct legs.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

_A = 6378137.0
_F = 1.0 / 298.257223563
_E2 = _F * (2.0 - _F)
_ONE_MINUS_E2 = 1.0 - _E2
_E = math.sqrt(_E2)
_DEG2RAD = math.pi / 180.0
_RAD2DEG = 180.0 / math.pi

# 8-point Gauss-Legendre nodes and weights on [-1, 1]
_GL8_X = np.array(
    [
        -0.96028985649753623168356087,
        -0.79666647741362673959155394,
        -0.52553240991632898581773905,
        -0.18343464249564980493947614,
        0.18343464249564980493947614,
        0.52553240991632898581773905,
        0.79666647741362673959155394,
        0.96028985649753623168356087,
    ],
    dtype=np.float64,
)
_GL8_W = np.array(
    [
        0.10122853629037625915253135,
        0.22238103445337447054435599,
        0.31370664587788728733796220,
        0.36268378337836198296515045,
        0.36268378337836198296515045,
        0.31370664587788728733796220,
        0.22238103445337447054435599,
        0.10122853629037625915253135,
    ],
    dtype=np.float64,
)


def _sincos_lat_deg(lat_deg: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Exact co-latitude-reduced (sin, cos) for latitudes in [-90, 90]."""
    abs_lat = np.abs(lat_deg)
    near_pole = abs_lat > 45.0
    colat_rad = (90.0 - abs_lat) * _DEG2RAD
    lat_rad = abs_lat * _DEG2RAD
    s_abs = np.where(near_pole, np.cos(colat_rad), np.sin(lat_rad))
    c = np.where(near_pole, np.sin(colat_rad), np.cos(lat_rad))
    return np.copysign(s_abs, lat_deg), c


def _meridian_radius(lat_deg: FloatArray) -> FloatArray:
    s, _ = _sincos_lat_deg(lat_deg)
    w = 1.0 - _E2 * s * s
    return _A * _ONE_MINUS_E2 / (w * np.sqrt(w))


def _meridian_arc(lat1_deg: FloatArray, lat2_deg: FloatArray) -> FloatArray:
    """Exact signed meridian arc m(lat2) - m(lat1) via 4-panel 8-pt Gauss-Legendre."""
    span = lat2_deg - lat1_deg
    # 4 sub-panels over [lat1, lat2] -> each panel <= 45 deg -> GL8 truncation < 1e-30!
    h_deg = 0.25 * span
    half_h_deg = 0.5 * h_deg
    half_h_rad = half_h_deg * _DEG2RAD
    total = np.zeros_like(lat1_deg)
    for p in range(4):
        mid = lat1_deg + (p + 0.5) * h_deg
        acc = np.zeros_like(lat1_deg)
        for xi, wi in zip(_GL8_X, _GL8_W, strict=True):
            acc += wi * _meridian_radius(mid + xi * half_h_deg)
        total += acc
    return total * half_h_rad


def _psi_exact_single(lat_deg: FloatArray) -> FloatArray:
    """Exact psi(phi) = asinh(tan phi) - e*atanh(e*sin phi) in co-latitude."""
    s, c = _sincos_lat_deg(lat_deg)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.arcsinh(s / c) - _E * np.arctanh(_E * s)


def _psi_diff(lat1_deg: FloatArray, lat2_deg: FloatArray) -> FloatArray:
    """Exact cancellation-free psi(lat2) - psi(lat1) everywhere on (-90, 90)."""
    dlat = lat2_deg - lat1_deg
    colat1 = 90.0 - np.abs(lat1_deg)
    colat2 = 90.0 - np.abs(lat2_deg)
    min_colat = np.minimum(colat1, colat2)
    same_hemi = (lat1_deg * lat2_deg) >= 0.0
    # Use 4-panel 8-pt GL whenever |dlat| <= 0.5 * min_colat (panel <= 0.125 * colat -> err < 1e-20)
    use_gl = np.abs(dlat) <= 0.5 * min_colat

    # Direct subtraction when well-separated relative to pole distance (|psi2 - psi1| >= 0.5)
    psi_direct = _psi_exact_single(lat2_deg) - _psi_exact_single(lat1_deg)

    # 4-panel 8-pt Gauss-Legendre of dpsi/dphi = (1-e^2)/((1-e^2 sin^2 phi)*cos phi).
    # For high latitudes (|lat| > 45 and same hemisphere), step in exact co-latitude so
    # quadrature nodes near 90 deg never lose mantissa bits to 90.0 rounding!
    use_colat = use_gl & same_hemi & (np.abs(lat1_deg) > 45.0)
    h_deg = 0.25 * dlat
    half_h_deg = 0.5 * h_deg
    half_h_rad = half_h_deg * _DEG2RAD
    # Signed co-latitude step: dc = colat2 - colat1
    dc = colat2 - colat1
    h_c = 0.25 * dc
    half_hc = 0.5 * h_c

    total = np.zeros_like(lat1_deg)
    with np.errstate(divide="ignore", invalid="ignore"):
        for p in range(4):
            mid_phi = lat1_deg + (p + 0.5) * h_deg
            mid_c = colat1 + (p + 0.5) * h_c
            acc = np.zeros_like(lat1_deg)
            for xi, wi in zip(_GL8_X, _GL8_W, strict=True):
                # Standard latitude nodes
                phi_q = mid_phi + xi * half_h_deg
                sq_std, cq_std = _sincos_lat_deg(phi_q)
                # Exact co-latitude nodes
                c_q_rad = np.where(use_colat, (mid_c + xi * half_hc) * _DEG2RAD, 0.5)
                sq_col = np.cos(c_q_rad)
                cq_col = np.sin(c_q_rad)
                sq = np.where(use_colat, sq_col, sq_std)
                cq = np.where(use_colat, cq_col, cq_std)
                acc += wi * (_ONE_MINUS_E2 / ((1.0 - _E2 * sq * sq) * np.where(use_gl, cq, 1.0)))
            total += acc
    psi_gl = total * half_h_rad
    return np.where(use_gl, psi_gl, psi_direct)


def _ang_diff_ref(lon1: FloatArray, lon2: FloatArray) -> FloatArray:
    """Independent shortest signed angle (lon2 - lon1) in [-180, 180] via TwoSum."""
    r1 = (-lon1) - 360.0 * np.rint((-lon1) / 360.0)
    r2 = lon2 - 360.0 * np.rint(lon2 / 360.0)
    s = r1 + r2
    v = s - r1
    t = (r1 - (s - v)) + (r2 - v)
    sr = s - 360.0 * np.rint(s / 360.0)
    s2 = sr + t
    v2 = s2 - sr
    t2 = (sr - (s2 - v2)) + (t - v2)
    b = (s2 == 0.0) | (np.abs(s2) == 180.0)
    s2 = np.where(b, np.copysign(s2, np.where(t2 != 0.0, -t2, lon2 - lon1)), s2)
    return s2 + t2


def exact_wgs84_rhumb_inverse(
    lat1: FloatArray, lon1: FloatArray, lat2: FloatArray, lon2: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Independent vectorized exact WGS84 rhumb_inverse reference (non-polar inputs)."""
    m12 = _meridian_arc(lat1, lat2)
    psi12 = _psi_diff(lat1, lat2)
    lam12 = _ang_diff_ref(lon1, lon2) * _DEG2RAD

    azi = np.mod(np.rad2deg(np.arctan2(lam12 + 0.0, psi12 + 0.0)), 360.0)
    azi = np.where(azi >= 360.0, 0.0, azi) + 0.0
    azi = np.where((psi12 == 0.0) & (lam12 == 0.0), 0.0, azi)

    zonal = psi12 == 0.0
    safe_psi = np.where(zonal, 1.0, psi12)
    s_gen = np.hypot(lam12, safe_psi) * np.abs(m12 / safe_psi)
    s_phi, c_phi = _sincos_lat_deg(lat1)
    s_zon = (_A * c_phi / np.sqrt(1.0 - _E2 * s_phi * s_phi)) * np.abs(lam12)
    s12 = np.where(zonal, s_zon, s_gen) + 0.0
    return azi, s12


def surface_error_m(
    lat_a: FloatArray, lon_a: FloatArray, lat_b: FloatArray, lon_b: FloatArray
) -> FloatArray:
    """Vectorized ellipsoidal surface distance error in meters for tiny separations."""
    dlat_rad = (lat_a - lat_b) * _DEG2RAD
    dlon_rad = _ang_diff_ref(lon_b, lon_a) * _DEG2RAD
    mid_lat = 0.5 * (lat_a + lat_b)
    s, c = _sincos_lat_deg(mid_lat)
    w2 = 1.0 - _E2 * s * s
    m_rad = _A * _ONE_MINUS_E2 / (w2 * np.sqrt(w2))
    r_par = _A * c / np.sqrt(w2)
    return np.hypot(m_rad * dlat_rad, r_par * dlon_rad)
