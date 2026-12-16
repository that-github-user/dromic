"""Pure-Python / NumPy ellipsoidal loxodrome-orthodrome (rhumb-geodesic) intersection solvers.

1-to-1 mathematical mirror of ``dromic-core/src/geometry/rhumb_geodesic.rs`` with zero hard
dependency on ``pyproj`` (pure stdlib ``math`` + ``numpy`` + ``dromic._geodesic_numpy``).

Provides:
- Unbounded geodesic-rhumb line intersection (:func:`geodesic_rhumb_intersect`,
  :func:`geodesic_rhumb_intersect_scalar`) minimizing ``|s_geod| + |s_rhumb|``.
- Finite geodesic-rhumb segment multi-root intersection
  (:func:`geodesic_rhumb_segment_intersections`,
  :func:`geodesic_rhumb_segment_intersections_scalar`) returning all ``0..=N`` hits sorted
  by ascending ``s_geod``.
- Finite geodesic-rhumb segment first-hit intersection
  (:func:`geodesic_rhumb_segment_intersect`,
  :func:`geodesic_rhumb_segment_intersect_scalar`) returning the smallest-``s_geod`` hit
  (or ``NaN`` when disjoint, collinear, degenerate, or domain-invalid).
- Broadcasted batch execution with ``threads=`` via ``dromic._pool.run_in_pool`` and
  strict ``0-ULP`` single-thread / multi-thread determinism (``1T == MT``).
- Full arbitrary-ellipsoid support (oblate, spherical ``f == 0``, and prolate with
  ``|f| <= 0.01``) achieving ``<= 15 nanometers`` surface residual globally.
"""

from __future__ import annotations

import math
import os
import sys
from functools import lru_cache
from typing import Any, NamedTuple, overload

import numpy as np

from dromic._constants import (
    C_CHI_MU,
    C_CHI_MU_EXACT,
    C_CHI_PHI,
    C_CHI_PHI_EXACT,
    C_MU_PHI,
    C_MU_PHI_EXACT,
    C_PHI_CHI,
    C_PHI_CHI_EXACT,
    C_PHI_MU,
    C_PHI_MU_EXACT,
    WGS84_A,
    WGS84_E2,
    WGS84_F,
    WGS84_RQ,
    _eval_horner_n,
)
from dromic._geodesic_numpy import (
    OUT_AZIMUTH,
    OUT_DISTANCE,
    WGS84_GEOD_PARAMS,
    GeodesicEllipsoidParams,
    _azi_to_dromic,
    _c1f,
    _gen_inverse_scalar,
    _norm2,
    _sin_cos_series_sin5,
    _sin_cos_series_sin6,
    geodesic_line_pos_scalar_math,
    make_geodesic_ellipsoid_params,
    pack_geodesic_line_from_inverse_numpy,
    pack_geodesic_line_numpy,
)
from dromic._math import (
    _as_float64_masked_safe,
    _atan2d_scalar,
    _sincosd_lat_scalar,
    _sincosd_scalar,
    wrap_lon180_scalar,
)
from dromic._pool import run_in_pool
from dromic._rhumb_scalar import _ang_diff_slow
from dromic._types import ArrayInput, ArrayLike, FloatArray, ScalarInput

_PI: float = math.pi
_FRAC_PI_2: float = 0.5 * math.pi
_TAU: float = math.tau
_DEG2RAD: float = math.pi / 180.0
_RAD2DEG: float = 180.0 / math.pi
_NAN: float = math.nan
_INF: float = math.inf
_POLE_EPS: float = 4.0 * sys.float_info.epsilon
_F_MAX: float = 0.01

_INV6: float = 1.0 / 6.0
_INV20: float = 1.0 / 20.0
_INV24: float = 1.0 / 24.0
_INV42: float = 1.0 / 42.0
_INV120: float = 1.0 / 120.0

_INTERSECT_RESIDUAL_MAX_M: float = 1e-6
_TANGENT_SNAP_TOL_M: float = 20e-9
_SCALE_RESIDUAL_FACTOR: float = 1e-13
_SEG_TOL_M: float = 1e-6
_NEXT_BOUND_TOL_M: float = 1e-9
_DEDUP_TOL_M: float = 1e-5
_SPECIAL_GEOD_TOL: float = 1e-15
_MAX_SHEET_K: float = 4.5e15
_MAX_SHEET_K_INT: int = 4_500_000_000_000_000
_TWO_PI_HI: float = _TAU
_TWO_PI_LO: float = 2.4492935982947064e-16
_MAX_FINITE_PSI: float = 40.0
_MAX_NONPOLE_LAT_DEG: float = math.nextafter(90.0, 0.0)
_MAX_SEGMENT_HITS: int = 6
_DEKKER_SPLIT: float = 134217729.0  # 2**27 + 1

_SCALAR_TYPES = (int, float, np.floating, np.integer)
_NDARRAY = np.ndarray
_THREAD_CHUNK: int = 64

_sin = math.sin
_cos = math.cos
_tan = math.tan
_asin = math.asin
_acos = math.acos
_asinh = math.asinh
_atan = math.atan
_atanh = math.atanh
_sinh = math.sinh
_atan2 = math.atan2
_sqrt = math.sqrt
_hypot = math.hypot
_floor = math.floor
_ceil = math.ceil
_log = math.log
_isfinite = math.isfinite
_remainder = math.remainder
_copysign = math.copysign


# ---------------------------------------------------------------------------
# Public Hit Record & Ellipsoid Bundle
# ---------------------------------------------------------------------------


class GeodRhumbHit(NamedTuple):
    """Single ellipsoidal geodesic-rhumb intersection point.

    Attributes
    ----------
    lat : float
        Intersection geodetic latitude in degrees (``[-90, 90]``, canonical ``+0.0``).
    lon : float
        Intersection geodetic longitude in degrees (``[-180, 180)``, canonical ``+0.0``).
    s_geod : float
        Signed arc length along the geodesic from its start point, in meters.
    s_rhumb : float
        Signed arc length along the rhumb line from its start point, in meters.
    """

    lat: float
    lon: float
    s_geod: float
    s_rhumb: float


_Coeff6 = tuple[float, float, float, float, float, float]
_Coeff5 = tuple[float, float, float, float, float]


class _RhumbGeodEllipsoid(NamedTuple):
    a: float
    f: float
    e2: float
    rq: float
    is_sphere: bool
    c_mu_phi: _Coeff6
    c_chi_phi: _Coeff6
    c_phi_chi: _Coeff6
    c_phi_mu: _Coeff6
    c_chi_mu: _Coeff6
    geod: GeodesicEllipsoidParams


def _as_coeff6(vals: tuple[float, ...]) -> _Coeff6:
    return (
        float(vals[0]),
        float(vals[1]),
        float(vals[2]),
        float(vals[3]),
        float(vals[4]),
        float(vals[5]),
    )


_WGS84_ELL: _RhumbGeodEllipsoid = _RhumbGeodEllipsoid(
    a=float(WGS84_A),
    f=float(WGS84_F),
    e2=float(WGS84_E2),
    rq=float(WGS84_RQ),
    is_sphere=False,
    c_mu_phi=_as_coeff6(C_MU_PHI),
    c_chi_phi=_as_coeff6(C_CHI_PHI),
    c_phi_chi=_as_coeff6(C_PHI_CHI),
    c_phi_mu=_as_coeff6(C_PHI_MU),
    c_chi_mu=_as_coeff6(C_CHI_MU),
    geod=WGS84_GEOD_PARAMS,
)


@lru_cache(maxsize=64)
def _make_ellipsoid(a: float, f: float) -> _RhumbGeodEllipsoid:
    a_f = float(a)
    f_f = float(f)
    if not (_isfinite(a_f) and a_f > 0.0):
        raise ValueError(f"Equatorial radius a must be finite and > 0, got {a!r}.")
    if not (_isfinite(f_f) and abs(f_f) <= _F_MAX):
        raise ValueError(
            f"Flattening f must satisfy |f| <= {_F_MAX} (1/100) for O(n^6) nanometer accuracy, "
            f"got {f!r}."
        )
    if a_f == WGS84_A and f_f == WGS84_F:
        return _WGS84_ELL
    geod = make_geodesic_ellipsoid_params(a_f, f_f)
    if f_f == 0.0:
        z6: _Coeff6 = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return _RhumbGeodEllipsoid(
            a=a_f,
            f=0.0,
            e2=0.0,
            rq=a_f,
            is_sphere=True,
            c_mu_phi=z6,
            c_chi_phi=z6,
            c_phi_chi=z6,
            c_phi_mu=z6,
            c_chi_mu=z6,
            geod=geod,
        )
    n = f_f / (2.0 - f_f)
    n2 = n * n
    n4 = n2 * n2
    rq = (a_f / (1.0 + n)) * (
        1.0
        + n2 * 0.25
        + n4 * (1.0 / 64.0)
        + (n4 * n2) * (1.0 / 256.0)
        + (n4 * n4) * (25.0 / 16384.0)
    )
    return _RhumbGeodEllipsoid(
        a=a_f,
        f=f_f,
        e2=f_f * (2.0 - f_f),
        rq=rq,
        is_sphere=False,
        c_mu_phi=_as_coeff6(_eval_horner_n(C_MU_PHI_EXACT, n)),
        c_chi_phi=_as_coeff6(_eval_horner_n(C_CHI_PHI_EXACT, n)),
        c_phi_chi=_as_coeff6(_eval_horner_n(C_PHI_CHI_EXACT, n)),
        c_phi_mu=_as_coeff6(_eval_horner_n(C_PHI_MU_EXACT, n)),
        c_chi_mu=_as_coeff6(_eval_horner_n(C_CHI_MU_EXACT, n)),
        geod=geod,
    )


def _resolve_ellipsoid(
    a: float = WGS84_A, f: float = WGS84_F, ellipsoid: Any = None
) -> _RhumbGeodEllipsoid:
    if ellipsoid is not None:
        ea = float(ellipsoid.a)
        ef = float(ellipsoid.f)
        if ea == WGS84_A and ef == WGS84_F:
            return _WGS84_ELL
        return _make_ellipsoid(ea, ef)
    if a == WGS84_A and f == WGS84_F:
        return _WGS84_ELL
    return _make_ellipsoid(a, f)


# ---------------------------------------------------------------------------
# Scalar Degree / Auxiliary-Latitude / Rhumb Helpers (Zero pyproj)
# ---------------------------------------------------------------------------


def _canon_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _ang_diff_deg(lon1: float, lon2: float) -> float:
    if not (_isfinite(lon1) and _isfinite(lon2)):
        return _NAN
    if lon1 == lon2:
        return 0.0
    if -180.0 <= lon1 <= 180.0 and -180.0 <= lon2 <= 180.0:
        d = lon2 - lon1
        if -180.0 < d < 180.0:
            return 0.0 if d == 0.0 else d
    return _ang_diff_slow(lon1, lon2)


def _add_lon_wrap180(lon1: float, dlon_deg: float) -> float:
    lo = _remainder(lon1, 360.0) if (lon1 < -180.0 or lon1 > 180.0) else lon1
    dl = _remainder(dlon_deg, 360.0) if (dlon_deg < -180.0 or dlon_deg > 180.0) else dlon_deg
    s = lo + dl
    v = s - lo
    err = (lo - (s - v)) + (dl - v)
    r = _remainder(s, 360.0) + err
    return wrap_lon180_scalar(r)


def _convert_aux_cs(
    c: _Coeff6, y: float, x: float, c2_ang: float, s2_ang: float
) -> tuple[float, float]:
    c1, c2, c3, c4, c5, c6 = c
    u = 2.0 * c2_ang
    b5 = u * c6 + c5
    b4 = u * b5 + (c4 - c6)
    b3 = u * b4 - b5 + c3
    b2 = u * b3 - b4 + c2
    b1 = u * b2 - b3 + c1
    d_eta = (2.0 * s2_ang) * b1
    d2 = d_eta * d_eta
    s_d = d_eta * (1.0 - d2 * (_INV6 - d2 * _INV120))
    c_d = 1.0 - d2 * (0.5 - d2 * _INV24)
    return y * c_d + x * s_d, x * c_d - y * s_d


def _convert_aux_cos_cs(c: _Coeff6, y: float, x: float, c2_ang: float, s2_ang: float) -> float:
    c1, c2, c3, c4, c5, c6 = c
    u = 2.0 * c2_ang
    b5 = u * c6 + c5
    b4 = u * b5 + (c4 - c6)
    b3 = u * b4 - b5 + c3
    b2 = u * b3 - b4 + c2
    b1 = u * b2 - b3 + c1
    d_eta = (2.0 * s2_ang) * b1
    d2 = d_eta * d_eta
    s_d = d_eta * (1.0 - d2 * (_INV6 - d2 * _INV120))
    c_d = 1.0 - d2 * (0.5 - d2 * _INV24)
    return x * c_d - y * s_d


def _dclenshaw_eval6(
    c: _Coeff6,
    x_bar: float,
    dx: float,
    d2q_dx: float,
    z_bar: float,
    dz: float,
) -> float:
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


def _dsinc_from_cs(y1: float, x1: float, y2: float, x2: float, delta: float) -> float:
    if abs(delta) < 0.05:
        d2 = delta * delta
        return 1.0 - (d2 * _INV6) * (1.0 - (d2 * _INV20) * (1.0 - d2 * _INV42))
    return (y2 * x1 - y1 * x2) / delta


def _atan2d_wrap360(y: float, x: float) -> float:
    az = _atan2d_scalar(y, x)
    if az < 0.0:
        az += 360.0
    if az >= 360.0 or az == 0.0:
        return 0.0
    return az


def _parallel_radius_sc(y_phi: float, x_phi: float, ell: _RhumbGeodEllipsoid) -> float:
    if ell.is_sphere:
        return ell.a * x_phi
    return ell.a * x_phi / _sqrt(1.0 - ell.e2 * y_phi * y_phi)


def _rhumb_inverse_ell_scalar(
    lat1: float, lon1: float, lat2: float, lon2: float, ell: _RhumbGeodEllipsoid
) -> tuple[float, float]:
    """Exact closed-form inverse rhumb `(azi_deg, s12_m)` using exact isometric `psi12`."""
    if not (
        -90.0 <= lat1 <= 90.0 and -90.0 <= lat2 <= 90.0 and _isfinite(lon1) and _isfinite(lon2)
    ):
        return _NAN, _NAN
    lam12 = _ang_diff_deg(lon1, lon2) * _DEG2RAD
    y1, x1 = _sincosd_lat_scalar(lat1)

    if lat1 == lat2:
        if lam12 == 0.0:
            return 0.0, 0.0
        if x1 == 0.0:
            return (90.0 if lam12 > 0.0 else 270.0), 0.0
        r_par = _parallel_radius_sc(y1, x1, ell)
        azi = 90.0 if lam12 > 0.0 else 270.0
        return azi, _canon_zero(r_par * abs(lam12))

    y2, x2 = _sincosd_lat_scalar(lat2)
    c2_1 = (x1 - y1) * (x1 + y1)
    xy1 = x1 * y1
    phi12, mu12, psi12 = _diff_mu_psi_from_sc(y1, x1, c2_1, xy1, y2, x2, ell)
    if lam12 == 0.0 or x1 == 0.0 or x2 == 0.0:
        return (0.0 if phi12 > 0.0 else 180.0), _canon_zero(ell.rq * abs(mu12))

    azi = (
        0.0
        if (psi12 == 0.0 and lam12 == 0.0)
        else _atan2d_wrap360(_canon_zero(lam12), _canon_zero(psi12))
    )
    if abs(phi12) < 1e-100 or psi12 == 0.0:
        s12 = _parallel_radius_sc(y1, x1, ell) * abs(lam12)
    elif not _isfinite(psi12):
        s12 = ell.rq * abs(mu12)
    else:
        s12 = ell.rq * _hypot(lam12, psi12) * abs(mu12 / psi12)
    return azi, _canon_zero(s12)


def _rhumb_direct_ell_scalar(
    lat1: float, lon1: float, azi: float, s12: float, ell: _RhumbGeodEllipsoid
) -> tuple[float, float]:
    if not (-90.0 <= lat1 <= 90.0 and _isfinite(lon1) and _isfinite(azi) and _isfinite(s12)):
        return _NAN, _NAN
    s_azi, c_azi = _sincosd_scalar(azi)
    y_phi1, x_phi1 = _sincosd_lat_scalar(lat1)

    if ell.is_sphere:
        y_mu1, x_mu1 = y_phi1, x_phi1
    else:
        c2_p1 = (x_phi1 - y_phi1) * (x_phi1 + y_phi1)
        xy_p1 = x_phi1 * y_phi1
        y_mu1, x_mu1 = _convert_aux_cs(ell.c_mu_phi, y_phi1, x_phi1, c2_p1, xy_p1)

    mu12 = (s12 * c_azi) / ell.rq
    colat_mu = _atan2(x_mu1, abs(y_mu1))
    if y_mu1 >= 0.0:
        dist_n, dist_s = colat_mu, _PI - colat_mu
    else:
        dist_n, dist_s = _PI - colat_mu, colat_mu

    if mu12 > dist_n + _POLE_EPS or -mu12 > dist_s + _POLE_EPS:
        return _NAN, _NAN

    at_north = (mu12 >= dist_n - _POLE_EPS) and (mu12 != 0.0 or lat1 == 90.0)
    at_south = (-mu12 >= dist_s - _POLE_EPS) and (mu12 != 0.0 or lat1 == -90.0)
    at_pole_end = at_north or at_south
    at_pole_start = x_phi1 == 0.0

    if at_north:
        y_mu2, x_mu2, c2_m2, xy_m2, lat2 = 1.0, 0.0, -1.0, 0.0, 90.0
    elif at_south:
        y_mu2, x_mu2, c2_m2, xy_m2, lat2 = -1.0, 0.0, -1.0, 0.0, -90.0
    elif mu12 == 0.0:
        y_mu2 = y_mu1
        x_mu2 = x_mu1
        c2_m2 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
        xy_m2 = x_mu1 * y_mu1
        lat2 = _canon_zero(lat1)
    else:
        s_m = _sin(mu12)
        c_m = _cos(mu12)
        ym2 = y_mu1 * c_m + x_mu1 * s_m
        xm2 = max(x_mu1 * c_m - y_mu1 * s_m, 0.0)
        inv_r = 1.5 - 0.5 * (xm2 * xm2 + ym2 * ym2)
        ym2 *= inv_r
        xm2 *= inv_r
        c2_m2 = (xm2 - ym2) * (xm2 + ym2)
        xy_m2 = xm2 * ym2
        if ell.is_sphere:
            lat2 = _canon_zero(_atan2d_scalar(ym2, xm2))
        else:
            yp2, xp2 = _convert_aux_cs(ell.c_phi_mu, ym2, xm2, c2_m2, xy_m2)
            lat2 = _canon_zero(_atan2d_scalar(yp2, xp2))
        y_mu2, x_mu2 = ym2, xm2

    if s12 == 0.0 or s_azi == 0.0:
        lon2 = wrap_lon180_scalar(lon1)
    elif at_pole_start or at_pole_end:
        lon2 = _NAN
    elif mu12 == 0.0:
        r_par = _parallel_radius_sc(y_phi1, x_phi1, ell)
        dlon_deg = (s12 * s_azi / r_par) * _RAD2DEG
        lon2 = _add_lon_wrap180(lon1, dlon_deg)
    elif ell.is_sphere:
        psi12 = _asinh((1.0 / x_mu1 + 1.0 / x_mu2) * _tan(0.5 * mu12))
        dlon_deg = (psi12 * (s_azi / c_azi)) * _RAD2DEG
        lon2 = _add_lon_wrap180(lon1, dlon_deg)
    else:
        c2_m1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
        xy_m1 = x_mu1 * y_mu1
        xc1 = _convert_aux_cos_cs(ell.c_chi_mu, y_mu1, x_mu1, c2_m1, xy_m1)
        xc2 = _convert_aux_cos_cs(ell.c_chi_mu, y_mu2, x_mu2, c2_m2, xy_m2)
        d2m = mu12 * mu12
        dsinc = _dsinc_from_cs(y_mu1, x_mu1, y_mu2, x_mu2, mu12)
        x_bar = c2_m1 + c2_m2
        dx = -4.0 * (y_mu1 * x_mu2 + x_mu1 * y_mu2) * dsinc
        d2q_dx = (0.25 * d2m) * dx
        z_bar = xy_m1 + xy_m2
        dz = 2.0 * (x_mu1 * x_mu2 - y_mu1 * y_mu2) * dsinc
        chi12 = mu12 * (1.0 + _dclenshaw_eval6(ell.c_chi_mu, x_bar, dx, d2q_dx, z_bar, dz))
        psi12 = _asinh((1.0 / xc1 + 1.0 / xc2) * _tan(0.5 * chi12))
        dlon_deg = (psi12 * (s_azi / c_azi)) * _RAD2DEG
        lon2 = _add_lon_wrap180(lon1, dlon_deg)

    return lat2, lon2


def _mu_rad_from_lat(lat_deg: float, ell: _RhumbGeodEllipsoid) -> float:
    if lat_deg == 90.0:
        return _FRAC_PI_2
    if lat_deg == -90.0:
        return -_FRAC_PI_2
    if ell.is_sphere:
        return lat_deg * _DEG2RAD
    y, x = _sincosd_lat_scalar(lat_deg)
    c2 = (x - y) * (x + y)
    xy = x * y
    ym, xm = _convert_aux_cs(ell.c_mu_phi, y, x, c2, xy)
    return _atan2(ym, xm)


def _psi_exact_from_sc(y_phi: float, x_phi: float, ell: _RhumbGeodEllipsoid) -> float:
    if x_phi == 0.0:
        return _INF if y_phi >= 0.0 else -_INF
    psi_sph = _asinh(y_phi / x_phi)
    if ell.is_sphere:
        return psi_sph
    if ell.e2 > 0.0:
        e = _sqrt(ell.e2)
        return psi_sph - e * _atanh(e * y_phi)
    ep = _sqrt(-ell.e2)
    return psi_sph + ep * _atan(ep * y_phi)


def _psi_diff_exact_from_sc(
    y1: float,
    x1: float,
    y2: float,
    x2: float,
    phi12: float,
    ell: _RhumbGeodEllipsoid,
) -> float:
    if phi12 == 0.0:
        return 0.0
    if x1 == 0.0 or x2 == 0.0:
        return _INF if phi12 > 0.0 else -_INF
    if abs(y2 - y1) >= 0.5 or abs(x2 - x1) >= 0.5:
        return _psi_exact_from_sc(y2, x2, ell) - _psi_exact_from_sc(y1, x1, ell)
    half = 0.5 * phi12
    psi_sph = _asinh((1.0 / x1 + 1.0 / x2) * _tan(half))
    if ell.is_sphere:
        return psi_sph
    sh = _sin(half)
    ch = _cos(half)
    dy = 2.0 * sh * (x1 * ch - y1 * sh)
    denom = 1.0 - ell.e2 * y1 * y2
    if ell.e2 > 0.0:
        e = _sqrt(ell.e2)
        return psi_sph - e * _atanh((e * dy) / denom)
    ep = _sqrt(-ell.e2)
    return psi_sph + ep * _atan((ep * dy) / denom)


def _psi_to_geodetic(psi: float, ell: _RhumbGeodEllipsoid) -> tuple[float, float, float] | None:
    if not _isfinite(psi) or abs(psi) > _MAX_FINITE_PSI:
        return None
    t = _sinh(psi)
    inv_h = 1.0 / _hypot(1.0, t)
    yc = t * inv_h
    xc = inv_h
    if xc == 0.0:
        return None
    if ell.is_sphere:
        yp, xp = yc, xc
    else:
        c2 = (xc - yc) * (xc + yc)
        xy = xc * yc
        yp, xp = _convert_aux_cs(ell.c_phi_chi, yc, xc, c2, xy)
        if xp > 0.0:
            psi_cur = _psi_exact_from_sc(yp, xp, ell)
            dpsi = psi - psi_cur
            if dpsi != 0.0 and _isfinite(dpsi):
                dphi = dpsi * (xp * (1.0 - ell.e2 * yp * yp)) / (1.0 - ell.e2)
                sd = _sin(dphi)
                cd = _cos(dphi)
                yp, xp = _norm2(yp * cd + xp * sd, max(xp * cd - yp * sd, 0.0))
    lat = _canon_zero(_atan2d_scalar(yp, xp))
    if abs(lat) >= 90.0:
        return None
    return lat, yp, xp


def _diff_mu_psi_from_sc(
    y1: float,
    x1: float,
    c2_1: float,
    xy1: float,
    y2: float,
    x2: float,
    ell: _RhumbGeodEllipsoid,
) -> tuple[float, float, float]:
    phi12 = _atan2(y2 * x1 - x2 * y1, x2 * x1 + y2 * y1)
    if phi12 == 0.0:
        return 0.0, 0.0, 0.0
    psi12 = _psi_diff_exact_from_sc(y1, x1, y2, x2, phi12, ell)
    if ell.is_sphere:
        return phi12, phi12, psi12

    c2_2 = (x2 - y2) * (x2 + y2)
    xy2 = x2 * y2
    d2 = phi12 * phi12
    dsinc = _dsinc_from_cs(y1, x1, y2, x2, phi12)
    x_bar = c2_1 + c2_2
    dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc
    d2q_dx = (0.25 * d2) * dx
    z_bar = xy1 + xy2
    dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc

    mu12 = phi12 * (1.0 + _dclenshaw_eval6(ell.c_mu_phi, x_bar, dx, d2q_dx, z_bar, dz))
    return phi12, mu12, psi12


def _compute_s_rhumb_well_conditioned(
    y_r: float,
    x_r: float,
    c2_r: float,
    xy_r: float,
    s_r: float,
    c_r: float,
    y2: float,
    x2: float,
    dlam: float,
    ell: _RhumbGeodEllipsoid,
) -> float:
    phi12, mu12, psi12 = _diff_mu_psi_from_sc(y_r, x_r, c2_r, xy_r, y2, x2, ell)
    if c_r == 0.0:
        r_mid = 0.5 * (_parallel_radius_sc(y_r, x_r, ell) + _parallel_radius_sc(y2, x2, ell))
        return (r_mid * dlam) / s_r
    if s_r == 0.0 or not _isfinite(psi12):
        return (ell.rq * mu12) / c_r
    if abs(phi12) < 1e-12 or psi12 == 0.0:
        if abs(c_r) >= abs(s_r):
            return (ell.rq * mu12) / c_r
        r_mid = 0.5 * (_parallel_radius_sc(y_r, x_r, ell) + _parallel_radius_sc(y2, x2, ell))
        return (r_mid * dlam) / s_r
    # Exact L2 surface-perturbation condition-number switch:
    #   Latitude branch:  ||grad s_r^(phi)||_2^2 = 1 / c_r^2
    #   Longitude branch: ||grad s_r^(lam)||_2^2 = ((R_bar/R_par - 1)/c_r)^2
    #                                             + (R_bar/(R_par*s_r))^2
    # Algebraically, ||grad s_r^(phi)||_2 <= ||grad s_r^(lam)||_2 iff
    #   R_bar >= 2 * R_par(phi2) * s_r^2.
    # This accounts for BOTH longitude noise and latitude noise through psi12,
    # reduces to |c_r| >= |s_r| when R_bar = R_par, and selects the latitude
    # branch whenever R_bar >= 2 * R_par near a pole even for near-parallel rhumbs.
    r_bar = ell.rq * abs(mu12 / psi12)
    r_par2 = _parallel_radius_sc(y2, x2, ell)
    if r_bar >= 2.0 * r_par2 * (s_r * s_r):
        return (ell.rq * mu12) / c_r
    return ell.rq * (mu12 / psi12) * (dlam / s_r)


def _perp_rhumb_residual_m(
    gla: float,
    glo: float,
    lat_r: float,
    lon_r: float,
    azi_r: float,
    s_r: float,
    ell: _RhumbGeodEllipsoid,
) -> float | None:
    """Exact 106-bit perpendicular Mercator residual (m) from ``(gla, glo)`` to the rhumb line.

    Returns ``None`` if ``s_r`` is inconsistent with the meridian-arc relation
    ``s_r * cos(azi_r) = m(gla) - m(lat_r)`` or if the point/origin lies at a pole.
    """
    if not (abs(gla) < 90.0 and abs(lat_r) < 90.0):
        return None
    s_u, c_u = _sincosd_scalar(azi_r)
    if c_u == 0.0:
        return None
    mu_g = _mu_rad_from_lat(gla, ell)
    mu_r = _mu_rad_from_lat(lat_r, ell)
    merid_arc = ell.rq * (mu_g - mu_r)
    merid_err = abs(s_r * c_u - merid_arc)
    if merid_err > max(_INTERSECT_RESIDUAL_MAX_M, _SCALE_RESIDUAL_FACTOR * abs(merid_arc)):
        return None
    yg, xg = _sincosd_lat_scalar(gla)
    yr, xr = _sincosd_lat_scalar(lat_r)
    psi_g = _psi_exact_from_sc(yg, xg, ell)
    psi_r = _psi_exact_from_sc(yr, xr, ell)
    if not (_isfinite(psi_g) and _isfinite(psi_r)):
        return None
    dlam_wrap = _ang_diff_deg(lon_r, glo) * _DEG2RAD
    f0 = c_u * dlam_wrap - s_u * (psi_g - psi_r)
    k_near = _to_sheet_int(f0 / (_TAU * c_u))
    if k_near is None:
        return None
    s_hi, s_lo = _sheet_shift_hilo(c_u, float(k_near))
    d_perp = abs((f0 - s_hi) - s_lo) * _parallel_radius_sc(yg, xg, ell)
    return d_perp if _isfinite(d_perp) else None


def _to_sheet_int(x: float) -> int | None:
    if _isfinite(x) and abs(x) <= _MAX_SHEET_K:
        return round(x)
    return None


def _residual_limit(s_g: float, s_r: float) -> float:
    return max(_INTERSECT_RESIDUAL_MAX_M, _SCALE_RESIDUAL_FACTOR * (abs(s_g) + abs(s_r)))


def _two_prod(a: float, b: float) -> tuple[float, float]:
    """Error-free IEEE-754 binary64 product ``a * b = hi + lo`` (Dekker 1971)."""
    p = a * b
    ca = _DEKKER_SPLIT * a
    ah = ca - (ca - a)
    al = a - ah
    cb = _DEKKER_SPLIT * b
    bh = cb - (cb - b)
    bl = b - bh
    err = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, err


def _sheet_shift_hilo(c_r: float, kf: float) -> tuple[float, float]:
    """Compensated 106-bit product ``c_r * (2*pi) * k = (hi, lo)``."""
    p_hi, p_err = _two_prod(c_r, _TWO_PI_HI)
    p_lo = p_err + c_r * _TWO_PI_LO
    s_hi, s_err = _two_prod(p_hi, kf)
    s_lo = s_err + p_lo * kf
    return s_hi, s_lo


def _clairaut_critical_angle(salp0: float, calp0: float, s_r: float, c_r: float) -> float | None:
    """Cancellation-free Clairaut critical angle ``acos((salp0*c_r)/(calp0*s_r))``."""
    denom = calp0 * s_r
    if denom == 0.0:
        return None
    d_hi, d_lo = _two_prod(calp0, s_r)
    n_hi, n_lo = _two_prod(salp0, c_r)
    one_minus_q = ((d_hi - n_hi) + (d_lo - n_lo)) / denom
    one_plus_q = ((d_hi + n_hi) + (d_lo + n_lo)) / denom
    if one_minus_q < 0.0 or one_plus_q < 0.0:
        return None
    q = min(max(n_hi / denom, -1.0), 1.0)
    sin_tc = _sqrt(max(one_minus_q * one_plus_q, 0.0))
    return _atan2(sin_tc, q)


# ---------------------------------------------------------------------------
# Unpacked Geodesic Line Adapter Around dromic._geodesic_numpy
# ---------------------------------------------------------------------------


class _GeodLine(NamedTuple):
    valid: bool
    is_sphere: bool
    a: float
    f: float
    f1: float
    b: float
    lat1: float
    lon1: float
    azi1: float
    salp1: float
    calp1: float
    salp0: float
    calp0: float
    ssig1: float
    csig1: float
    somg1: float
    comg1: float
    stau1: float
    ctau1: float
    k2: float
    a1m1: float
    inv_b_a1: float
    b11: float
    a3c: float
    b31: float
    c1a: _Coeff6
    c1pa: _Coeff6
    c3a: _Coeff5
    state: FloatArray


def _unpack_geod_line(state: FloatArray, ell: _RhumbGeodEllipsoid) -> _GeodLine:
    valid = float(state[0]) == 1.0
    is_sphere = float(state[1]) == 1.0
    k2 = float(state[19])
    if is_sphere or not valid:
        c1a: _Coeff6 = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    else:
        eps = k2 / (2.0 * (1.0 + _sqrt(1.0 + k2)) + k2)
        c1a = _c1f(eps)
    c1pa: _Coeff6 = (
        float(state[25]),
        float(state[26]),
        float(state[27]),
        float(state[28]),
        float(state[29]),
        float(state[30]),
    )
    c3a: _Coeff5 = (
        float(state[31]),
        float(state[32]),
        float(state[33]),
        float(state[34]),
        float(state[35]),
    )
    return _GeodLine(
        valid=valid,
        is_sphere=is_sphere,
        a=ell.a,
        f=float(state[2]),
        f1=float(state[3]),
        b=float(state[4]),
        lat1=float(state[5]),
        lon1=float(state[6]),
        azi1=float(state[8]),
        salp1=float(state[9]),
        calp1=float(state[10]),
        salp0=float(state[11]),
        calp0=float(state[12]),
        ssig1=float(state[13]),
        csig1=float(state[14]),
        somg1=float(state[15]),
        comg1=float(state[16]),
        stau1=float(state[17]),
        ctau1=float(state[18]),
        k2=k2,
        a1m1=float(state[20]),
        inv_b_a1=float(state[21]),
        b11=float(state[22]),
        a3c=float(state[23]),
        b31=float(state[24]),
        c1a=c1a,
        c1pa=c1pa,
        c3a=c3a,
        state=state,
    )


class _GeodEval(NamedTuple):
    ssig2: float
    csig2: float
    cbet2: float
    y_phi2: float
    x_phi2: float
    psi2: float
    lam_g: float


def _eval_geod_unwrapped(
    line: _GeodLine, lam_g0: float, sig12: float, ell: _RhumbGeodEllipsoid
) -> _GeodEval:
    s12 = _sin(sig12)
    c12 = _cos(sig12)
    ssig2 = line.ssig1 * c12 + line.csig1 * s12
    csig2 = line.csig1 * c12 - line.ssig1 * s12
    sbet2 = line.calp0 * ssig2
    cbet2 = _hypot(line.salp0, line.calp0 * csig2)

    if line.is_sphere:
        y_phi2, x_phi2 = sbet2, cbet2
    else:
        y_phi2, x_phi2 = _norm2(sbet2, line.f1 * cbet2)
    psi2 = _psi_exact_from_sc(y_phi2, x_phi2, ell)

    m_int = round(sig12 / _PI)
    m = float(m_int)
    dsig = sig12 - m * _PI
    sign_m = 1.0 if (m_int & 1) == 0 else -1.0
    somg_ref = sign_m * line.somg1
    comg_ref = sign_m * line.comg1
    somg2 = line.salp0 * ssig2
    comg2 = csig2
    s_diff = somg2 * comg_ref - comg2 * somg_ref
    c_diff = comg2 * comg_ref + somg2 * somg_ref
    domg = _atan2(s_diff, c_diff)
    if c_diff < 0.0:
        expected = line.salp0 * dsig
        if expected > 0.0 and domg < 0.0:
            domg += _TAU
        elif expected < 0.0 and domg > 0.0:
            domg -= _TAU
    m_signed = m if line.salp0 > 0.0 else -m
    omg12 = m_signed * _PI + domg

    if line.is_sphere:
        lam12 = omg12
    else:
        b312 = _sin_cos_series_sin5(ssig2, csig2, line.c3a) - line.b31
        lam12 = omg12 + line.a3c * (sig12 + b312)
    lam_g = lam_g0 + lam12

    return _GeodEval(ssig2, csig2, cbet2, y_phi2, x_phi2, psi2, lam_g)


def _s_geod_from_sig12(line: _GeodLine, sig12: float, ssig2: float, csig2: float) -> float:
    if line.is_sphere:
        return line.a * sig12
    b12 = _sin_cos_series_sin6(ssig2, csig2, line.c1a)
    return line.b * (1.0 + line.a1m1) * (sig12 + (b12 - line.b11))


def _sig12_from_s_geod(line: _GeodLine, s12: float) -> float:
    if line.is_sphere:
        return s12 * line.inv_b_a1
    tau12 = s12 * line.inv_b_a1
    st = _sin(tau12)
    ct = _cos(tau12)
    b12 = -_sin_cos_series_sin6(
        line.stau1 * ct + line.ctau1 * st,
        line.ctau1 * ct - line.stau1 * st,
        line.c1pa,
    )
    sig12 = tau12 - (b12 - line.b11)
    for _ in range(2):
        s12s = _sin(sig12)
        c12s = _cos(sig12)
        ssig2 = line.ssig1 * c12s + line.csig1 * s12s
        csig2 = line.csig1 * c12s - line.ssig1 * s12s
        b12_ref = _sin_cos_series_sin6(ssig2, csig2, line.c1a)
        serr = (1.0 + line.a1m1) * (sig12 + (b12_ref - line.b11)) - s12 / line.b
        d_sig = serr / _sqrt(1.0 + line.k2 * ssig2 * ssig2)
        sig12 -= d_sig
        if abs(d_sig) <= 1e-15 * (1.0 + abs(sig12)):
            break
    return sig12


# ---------------------------------------------------------------------------
# Candidate Collector (Unbounded Best-Cost vs Finite Segment Multi-Hit)
# ---------------------------------------------------------------------------


class _Collector:
    __slots__ = (
        "best",
        "best_cost",
        "best_sg",
        "hits",
        "is_segment",
        "len_g",
        "len_r",
        "max_hits",
        "mode",
        "res",
        "s_geod_max",
        "s_geod_min",
        "s_rhumb_max",
    )

    def __init__(
        self,
        *,
        is_segment: bool = False,
        len_g: float = 0.0,
        len_r: float = 0.0,
        mode: str | None = None,
        s_geod_min: float = 0.0,
        s_geod_max: float = 0.0,
        s_rhumb_max: float | None = None,
        max_hits: int = _MAX_SEGMENT_HITS,
    ) -> None:
        if mode is None:
            mode = "segment" if is_segment else "unbounded"
        self.mode: str = mode
        self.is_segment: bool = mode == "segment"
        self.len_g = len_g
        self.len_r = len_r
        self.s_geod_min = s_geod_min
        self.s_geod_max = s_geod_max
        self.s_rhumb_max = s_rhumb_max
        self.max_hits = max_hits
        self.best_cost: float = _INF
        self.best_sg: float = _INF
        self.best: GeodRhumbHit | None = None
        self.hits: list[GeodRhumbHit] = []
        self.res: list[float] = []

    def best_cost_finite(self) -> float | None:
        if self.mode == "unbounded" and self.best is not None and _isfinite(self.best_cost):
            return self.best_cost
        return None

    def best_sg_finite(self) -> float | None:
        if self.mode == "next" and self.best is not None and _isfinite(self.best_sg):
            return self.best_sg
        return None

    def is_within_full(self) -> bool:
        return self.mode == "within" and len(self.hits) >= self.max_hits

    def try_record(
        self,
        line_g: _GeodLine,
        lat_r: float,
        lon_r: float,
        azi_r: float,
        s_g: float,
        s_r: float,
        allow_polish: bool,
        ell: _RhumbGeodEllipsoid,
    ) -> None:
        if not (_isfinite(s_g) and _isfinite(s_r)):
            return

        if self.mode == "segment" and (
            s_g < -10.0 * _SEG_TOL_M - 1.0
            or s_g > self.len_g + 10.0 * _SEG_TOL_M + 1.0
            or s_r < -10.0 * _SEG_TOL_M - 1.0
            or s_r > self.len_r + 10.0 * _SEG_TOL_M + 1.0
        ):
            return
        if self.mode == "next" and (s_g < self.s_geod_min - 1.0 or s_g > self.best_sg + 1.0):
            return
        if self.mode == "within":
            if (
                len(self.hits) >= self.max_hits
                or s_g < self.s_geod_min - 10.0 * _SEG_TOL_M - 1.0
                or s_g > self.s_geod_max + 10.0 * _SEG_TOL_M + 1.0
            ):
                return
            if (
                self.s_rhumb_max is not None
                and abs(s_r) > self.s_rhumb_max + 10.0 * _SEG_TOL_M + 1.0
            ):
                return

        gla, glo, gaz = geodesic_line_pos_scalar_math(s_g, line_g.state)
        rla, rlo = _rhumb_direct_ell_scalar(lat_r, lon_r, azi_r, s_r, ell)
        if abs(rla) == 90.0 and not _isfinite(rlo) and _isfinite(gla) and _isfinite(glo):
            # At an exact pole (+-90 deg), longitude is indeterminate and all meridians coincide.
            rlo = glo
        if not (_isfinite(gla) and _isfinite(glo) and _isfinite(rla) and _isfinite(rlo)):
            return

        inv0 = _gen_inverse_scalar(ell.geod, gla, glo, rla, rlo, OUT_DISTANCE | OUT_AZIMUTH)
        d_res = inv0.s12
        if not _isfinite(d_res):
            return
        a12 = _azi_to_dromic(inv0.azi1)
        a2f = _azi_to_dromic(inv0.azi2)

        polish_floor = 50e-9 if abs(ell.f) > 0.005 else 1e-10
        if (
            allow_polish
            and abs(s_r) <= 2e7
            and d_res > polish_floor
            and abs(gla) < 89.999999
            and abs(rla) < 89.999999
        ):
            for _ in range(4):
                ugx, ugy = _sincosd_scalar(gaz)
                urx, ury = _sincosd_scalar(azi_r - (a2f - a12))
                det = urx * ugy - ugx * ury
                if abs(det) <= 1e-6:
                    break
                sa12, ca12 = _sincosd_scalar(a12)
                px = d_res * sa12
                py = d_res * ca12
                ds_g = (-px * ury + urx * py) / det
                ds_r = (ugx * py - px * ugy) / det
                if not (_isfinite(ds_g) and _isfinite(ds_r)):
                    break
                if abs(ds_g) > 10.0 * d_res + 1.0 or abs(ds_r) > 10.0 * d_res / abs(det) + 1.0:
                    break
                sg_new = s_g + ds_g
                sr_new = s_r + ds_r
                gla_n, glo_n, gaz_n = geodesic_line_pos_scalar_math(sg_new, line_g.state)
                rla_n, rlo_n = _rhumb_direct_ell_scalar(lat_r, lon_r, azi_r, sr_new, ell)
                if not (
                    _isfinite(gla_n) and _isfinite(glo_n) and _isfinite(rla_n) and _isfinite(rlo_n)
                ):
                    break
                inv_n = _gen_inverse_scalar(
                    ell.geod, gla_n, glo_n, rla_n, rlo_n, OUT_DISTANCE | OUT_AZIMUTH
                )
                d_new = inv_n.s12
                if not _isfinite(d_new) or d_new >= d_res:
                    break
                s_g = sg_new
                s_r = sr_new
                gla = gla_n
                glo = glo_n
                gaz = gaz_n
                a12 = _azi_to_dromic(inv_n.azi1)
                a2f = _azi_to_dromic(inv_n.azi2)
                d_res = d_new
                if d_res <= 1e-10:
                    break

        if d_res > _residual_limit(s_g, s_r):
            d_perp = _perp_rhumb_residual_m(gla, glo, lat_r, lon_r, azi_r, s_r, ell)
            if d_perp is None or d_perp > _INTERSECT_RESIDUAL_MAX_M:
                return
            d_res = d_perp

        hit_lat = rla if abs(rla) == 90.0 else _canon_zero(gla)
        hit_lon = wrap_lon180_scalar(glo)

        if self.mode == "unbounded":
            cost = abs(s_g) + abs(s_r)
            if cost < self.best_cost:
                self.best_cost = cost
                self.best = GeodRhumbHit(hit_lat, hit_lon, _canon_zero(s_g), _canon_zero(s_r))
            return

        if self.mode == "next":
            if s_g < self.s_geod_min - _NEXT_BOUND_TOL_M:
                return
            sg_c = _canon_zero(self.s_geod_min if s_g < self.s_geod_min else s_g)
            sr_c = _canon_zero(s_r)
            if self.best is None:
                prefer = True
            elif abs(sg_c - self.best_sg) <= _NEXT_BOUND_TOL_M:
                prefer = abs(sr_c) < abs(self.best.s_rhumb)
            else:
                prefer = sg_c < self.best_sg
            if prefer:
                self.best_sg = sg_c
                self.best = GeodRhumbHit(hit_lat, hit_lon, sg_c, sr_c)
            return

        if self.mode == "within":
            if s_g < self.s_geod_min - _SEG_TOL_M or s_g > self.s_geod_max + _SEG_TOL_M:
                return
            if self.s_rhumb_max is not None and abs(s_r) > self.s_rhumb_max + _SEG_TOL_M:
                return
            sg_c = _canon_zero(min(max(s_g, self.s_geod_min), self.s_geod_max))
            sr_c = _canon_zero(s_r)
            hit = GeodRhumbHit(hit_lat, hit_lon, sg_c, sr_c)
            for prev in self.hits:
                if (
                    abs(prev.s_geod - sg_c) <= _DEDUP_TOL_M
                    and abs(prev.s_rhumb - sr_c) <= _DEDUP_TOL_M
                ):
                    return
            if len(self.hits) < self.max_hits:
                self.hits.append(hit)
            return

        if not (-_SEG_TOL_M <= s_g <= self.len_g + _SEG_TOL_M) or not (
            -_SEG_TOL_M <= s_r <= self.len_r + _SEG_TOL_M
        ):
            return
        sg_c = _canon_zero(min(max(s_g, 0.0), self.len_g))
        sr_c = _canon_zero(min(max(s_r, 0.0), self.len_r))
        hit = GeodRhumbHit(hit_lat, hit_lon, sg_c, sr_c)

        for idx, prev in enumerate(self.hits):
            if abs(prev.s_geod - sg_c) <= _DEDUP_TOL_M and abs(prev.s_rhumb - sr_c) <= _DEDUP_TOL_M:
                if d_res < self.res[idx]:
                    self.hits[idx] = hit
                    self.res[idx] = d_res
                return

        if len(self.hits) < _MAX_SEGMENT_HITS:
            self.hits.append(hit)
            self.res.append(d_res)

    def finish_unbounded(self) -> tuple[float, float, float, float]:
        if self.best is None:
            return _NAN, _NAN, _NAN, _NAN
        return (self.best.lat, self.best.lon, self.best.s_geod, self.best.s_rhumb)

    def finish_next(self) -> tuple[float, float, float, float]:
        if self.best is None:
            return _NAN, _NAN, _NAN, _NAN
        return (self.best.lat, self.best.lon, self.best.s_geod, self.best.s_rhumb)

    def finish_segment(self) -> list[GeodRhumbHit]:
        self.hits.sort(key=lambda h: h.s_geod)
        return self.hits

    def finish_within(self) -> list[GeodRhumbHit]:
        self.hits.sort(key=lambda h: (h.s_geod, abs(h.s_rhumb)))
        return self.hits


# ---------------------------------------------------------------------------
# Special Case 1: Equatorial Geodesic
# ---------------------------------------------------------------------------


def _solve_equatorial_geodesic(
    line_g: _GeodLine,
    lat_r: float,
    lon_r: float,
    azi_r: float,
    s_r_unit: float,
    c_r_unit: float,
    ell: _RhumbGeodEllipsoid,
    collector: _Collector,
) -> None:
    if c_r_unit == 0.0:
        return
    if abs(lat_r) == 90.0 and s_r_unit != 0.0:
        return

    mu_r = _mu_rad_from_lat(lat_r, ell)
    s_r = -(ell.rq * mu_r) / c_r_unit
    if not _isfinite(s_r):
        return
    if collector.is_segment:
        if not (-_SEG_TOL_M <= s_r <= collector.len_r + _SEG_TOL_M):
            return
        s_r = min(max(s_r, 0.0), collector.len_r)

    lat_c, lon_c = _rhumb_direct_ell_scalar(lat_r, lon_r, azi_r, s_r, ell)
    if not (_isfinite(lat_c) and _isfinite(lon_c) and abs(lat_c) <= 1e-6):
        return

    dir_lon = 1.0 if line_g.salp0 >= 0.0 else -1.0
    dlon_rad = _ang_diff_deg(line_g.lon1, lon_c) * _DEG2RAD
    s_g0 = dir_lon * ell.a * dlon_rad
    circ = _TAU * ell.a

    if collector.mode == "segment":
        for shift in (0.0, circ, -circ):
            cand = s_g0 + shift
            if -_SEG_TOL_M <= cand <= collector.len_g + _SEG_TOL_M:
                collector.try_record(line_g, lat_r, lon_r, azi_r, cand, s_r, False, ell)
    elif collector.mode == "unbounded":
        collector.try_record(line_g, lat_r, lon_r, azi_r, s_g0, s_r, False, ell)
    elif collector.mode == "next":
        m0 = int(_ceil((collector.s_geod_min - _NEXT_BOUND_TOL_M - s_g0) / circ))
        for dm in (-1, 0, 1):
            cand = s_g0 + circ * float(m0 + dm)
            collector.try_record(line_g, lat_r, lon_r, azi_r, cand, s_r, False, ell)
    else:
        if collector.s_rhumb_max is not None and abs(s_r) > collector.s_rhumb_max + _SEG_TOL_M:
            return
        m_lo = int(_floor((collector.s_geod_min - _SEG_TOL_M - s_g0) / circ))
        m_hi = int(_ceil((collector.s_geod_max + _SEG_TOL_M - s_g0) / circ))
        for m in range(m_lo, m_hi + 1):
            if collector.is_within_full():
                break
            cand = s_g0 + circ * float(m)
            if collector.s_geod_min - _SEG_TOL_M <= cand <= collector.s_geod_max + _SEG_TOL_M:
                collector.try_record(line_g, lat_r, lon_r, azi_r, cand, s_r, False, ell)


# ---------------------------------------------------------------------------
# Special Case 2: Meridian Geodesic (Including Polar Starts)
# ---------------------------------------------------------------------------


def _meridian_geodesic_params(
    line_g: _GeodLine, ell: _RhumbGeodEllipsoid
) -> tuple[float, float, float, float]:
    quarter_m = _FRAC_PI_2 * ell.rq
    if line_g.lat1 == 90.0 or (line_g.lat1 >= 90.0 - 1e-12 and abs(line_g.salp1) > 1e-3):
        lon_fwd = wrap_lon180_scalar(line_g.lon1 + 180.0 - line_g.azi1)
        lon_anti = wrap_lon180_scalar(lon_fwd + 180.0)
        return lon_fwd, lon_anti, quarter_m, -1.0
    if line_g.lat1 == -90.0 or (line_g.lat1 <= -90.0 + 1e-12 and abs(line_g.salp1) > 1e-3):
        lon_fwd = wrap_lon180_scalar(line_g.lon1 + line_g.azi1)
        lon_anti = wrap_lon180_scalar(lon_fwd + 180.0)
        return lon_fwd, lon_anti, -quarter_m, 1.0
    lon_fwd = wrap_lon180_scalar(line_g.lon1)
    lon_anti = wrap_lon180_scalar(lon_fwd + 180.0)
    u0 = ell.rq * _mu_rad_from_lat(line_g.lat1, ell)
    dir_sign = 1.0 if line_g.calp1 >= 0.0 else -1.0
    return lon_fwd, lon_anti, u0, dir_sign


def _record_meridian_sg_candidates(
    line_g: _GeodLine,
    u0: float,
    dir_sign: float,
    u_base: float,
    quarter_m: float,
    lat_r: float,
    lon_r: float,
    azi_r: float,
    s_r: float,
    allow_polish: bool,
    ell: _RhumbGeodEllipsoid,
    collector: _Collector,
) -> None:
    full_m = 4.0 * quarter_m
    if collector.mode == "segment":
        for j in (-1, 0, 1):
            s_g = dir_sign * (u_base + full_m * float(j) - u0)
            collector.try_record(line_g, lat_r, lon_r, azi_r, s_g, s_r, allow_polish, ell)
    elif collector.mode == "unbounded":
        j0 = round((u0 - u_base) / full_m)
        for dj in (-1, 0, 1):
            s_g = dir_sign * (u_base + full_m * float(j0 + dj) - u0)
            collector.try_record(line_g, lat_r, lon_r, azi_r, s_g, s_r, allow_polish, ell)
    elif collector.mode == "next":
        s_g0 = dir_sign * (u_base - u0)
        step = dir_sign * full_m
        j0 = (
            int(_ceil((collector.s_geod_min - _NEXT_BOUND_TOL_M - s_g0) / step))
            if step > 0.0
            else int(_floor((collector.s_geod_min - _NEXT_BOUND_TOL_M - s_g0) / step))
        )
        for dj in (-1, 0, 1):
            s_g = s_g0 + step * float(j0 + dj)
            collector.try_record(line_g, lat_r, lon_r, azi_r, s_g, s_r, allow_polish, ell)
    else:
        if collector.s_rhumb_max is not None and abs(s_r) > collector.s_rhumb_max + _SEG_TOL_M:
            return
        s_g0 = dir_sign * (u_base - u0)
        step = dir_sign * full_m
        ja = (collector.s_geod_min - _SEG_TOL_M - s_g0) / step
        jb = (collector.s_geod_max + _SEG_TOL_M - s_g0) / step
        j_lo = int(_floor(min(ja, jb)))
        j_hi = int(_ceil(max(ja, jb)))
        for j in range(j_lo, j_hi + 1):
            if collector.is_within_full():
                break
            s_g = s_g0 + step * float(j)
            if collector.s_geod_min - _SEG_TOL_M <= s_g <= collector.s_geod_max + _SEG_TOL_M:
                collector.try_record(line_g, lat_r, lon_r, azi_r, s_g, s_r, allow_polish, ell)


def _solve_meridian_geodesic(
    line_g: _GeodLine,
    lat_r: float,
    lon_r: float,
    azi_r: float,
    s_r_unit: float,
    c_r_unit: float,
    ell: _RhumbGeodEllipsoid,
    collector: _Collector,
) -> None:
    lon_fwd, lon_anti, u0, dir_sign = _meridian_geodesic_params(line_g, ell)
    quarter_m = _FRAC_PI_2 * ell.rq

    # D1: Meridional rhumb
    if s_r_unit == 0.0:
        if (
            abs(_ang_diff_deg(lon_r, lon_fwd)) <= 1e-12
            or abs(_ang_diff_deg(lon_r, lon_anti)) <= 1e-12
        ):
            return
        u_r = ell.rq * _mu_rad_from_lat(lat_r, ell)
        for u_p in (quarter_m, -quarter_m):
            s_r = c_r_unit * (u_p - u_r)
            _record_meridian_sg_candidates(
                line_g,
                u0,
                dir_sign,
                u_p,
                quarter_m,
                lat_r,
                lon_r,
                azi_r,
                s_r,
                False,
                ell,
                collector,
            )
        return

    # D2: Non-meridional rhumb anchored at a pole
    if abs(lat_r) == 90.0:
        u_p = quarter_m if lat_r > 0.0 else -quarter_m
        _record_meridian_sg_candidates(
            line_g, u0, dir_sign, u_p, quarter_m, lat_r, lon_r, azi_r, 0.0, False, ell, collector
        )
        return

    y_r, x_r = _sincosd_lat_scalar(lat_r)

    # D3: Parallel rhumb
    if c_r_unit == 0.0:
        r_par = _parallel_radius_sc(y_r, x_r, ell)
        circ_par = _TAU * r_par
        u_lat = ell.rq * _mu_rad_from_lat(lat_r, ell)
        for lon_m, u_base in ((lon_fwd, u_lat), (lon_anti, 2.0 * quarter_m - u_lat)):
            dlon = _ang_diff_deg(lon_r, lon_m) * _DEG2RAD
            s_r0 = s_r_unit * r_par * dlon
            if collector.is_segment:
                for shift in (0.0, circ_par, -circ_par):
                    _record_meridian_sg_candidates(
                        line_g,
                        u0,
                        dir_sign,
                        u_base,
                        quarter_m,
                        lat_r,
                        lon_r,
                        azi_r,
                        s_r0 + shift,
                        False,
                        ell,
                        collector,
                    )
            else:
                _record_meridian_sg_candidates(
                    line_g,
                    u0,
                    dir_sign,
                    u_base,
                    quarter_m,
                    lat_r,
                    lon_r,
                    azi_r,
                    s_r0,
                    False,
                    ell,
                    collector,
                )
        return

    # D4: Oblique rhumb
    c2_r = (x_r - y_r) * (x_r + y_r)
    xy_r = x_r * y_r
    psi_r = _psi_exact_from_sc(y_r, x_r, ell)
    u_r = ell.rq * _mu_rad_from_lat(lat_r, ell)
    cot_r = c_r_unit / s_r_unit
    tried_n_pole = False
    tried_s_pole = False

    if collector.mode == "next":
        lat_s, _, _ = geodesic_line_pos_scalar_math(collector.s_geod_min, line_g.state)
        if abs(lat_s) >= 90.0 - 1e-13:
            return

    psi_anchor_opt: float | None = None
    if collector.mode == "next":
        lat_s, _, _ = geodesic_line_pos_scalar_math(collector.s_geod_min, line_g.state)
        if abs(lat_s) < 90.0:
            ys, xs = _sincosd_lat_scalar(lat_s)
            ps = _psi_exact_from_sc(ys, xs, ell)
            if _isfinite(ps):
                psi_anchor_opt = ps
    elif abs(line_g.lat1) < 90.0:
        yg1, xg1 = _sincosd_lat_scalar(line_g.lat1)
        psig1 = _psi_exact_from_sc(yg1, xg1, ell)
        if _isfinite(psig1):
            psi_anchor_opt = psig1

    if collector.mode == "within":
        if collector.s_rhumb_max is not None and collector.s_rhumb_max < -_SEG_TOL_M:
            return
        # Partition [s_geod_min, s_geod_max] chronologically at every pole crossing into
        # half-meridian sub-arcs m: u in [(2m - 1)*Q, (2m + 1)*Q], where
        #   even m -> lon_fwd (is_anti=False), u_lat = u - 2*m*Q in [-Q, +Q]
        #   odd  m -> lon_anti (is_anti=True), u_lat = 2*m*Q - u in [-Q, +Q]
        # On each sub-arc, s_g is strictly monotone in u_lat, psi, and wrap sheet k.
        two_q = 2.0 * quarter_m
        s_win_lo = collector.s_geod_min - _SEG_TOL_M
        s_win_hi = collector.s_geod_max + _SEG_TOL_M
        u_a = u0 + dir_sign * s_win_lo
        u_b = u0 + dir_sign * s_win_hi

        y_max_f64, x_max_f64 = _sincosd_lat_scalar(_MAX_NONPOLE_LAT_DEG)
        psi_max_f64 = _psi_exact_from_sc(y_max_f64, x_max_f64, ell)
        psi_dedup = _log(10.0 * ell.a / (_DEDUP_TOL_M * abs(c_r_unit)))
        psi_pole_cap = min(psi_max_f64, psi_dedup)

        if dir_sign > 0.0:
            m_start = int(_floor((u_a + quarter_m) / two_q))
            m_end = int(_floor((u_b + quarter_m) / two_q))
            m_step = 1
        else:
            m_start = int(_ceil((u_a - quarter_m) / two_q))
            m_end = int(_ceil((u_b - quarter_m) / two_q))
            m_step = -1

        pole_eps = 1e-7
        empty_full_arcs = 0
        m = m_start
        while True:
            if collector.is_within_full():
                break
            u_lo_arc = float(2 * m - 1) * quarter_m
            u_hi_arc = float(2 * m + 1) * quarter_m
            if dir_sign > 0.0:
                u_sub_s = max(u_a, u_lo_arc)
                u_sub_e = min(u_b, u_hi_arc)
                valid_arc = u_sub_s <= u_sub_e + 1e-9
                is_full_arc = u_a <= u_lo_arc and u_b >= u_hi_arc
            else:
                u_sub_s = min(u_a, u_hi_arc)
                u_sub_e = max(u_b, u_lo_arc)
                valid_arc = u_sub_s >= u_sub_e - 1e-9
                is_full_arc = u_a >= u_hi_arc and u_b <= u_lo_arc

            hits_before = len(collector.hits)
            if valid_arc:
                is_anti = (m & 1) != 0
                lon_m = lon_anti if is_anti else lon_fwd
                dlam0 = _ang_diff_deg(lon_r, lon_m) * _DEG2RAD
                two_m_q = float(2 * m) * quarter_m
                ulat_s = (two_m_q - u_sub_s) if is_anti else (u_sub_s - two_m_q)
                ulat_e = (two_m_q - u_sub_e) if is_anti else (u_sub_e - two_m_q)
                ulat_s = min(max(ulat_s, -quarter_m), quarter_m)
                ulat_e = min(max(ulat_e, -quarter_m), quarter_m)

                arc_ok = True
                if collector.s_rhumb_max is not None:
                    du_max = (collector.s_rhumb_max + _SEG_TOL_M) * abs(c_r_unit)
                    ru_lo = u_r - du_max
                    ru_hi = u_r + du_max
                    if ulat_s <= ulat_e:
                        ulat_s = max(ulat_s, ru_lo)
                        ulat_e = min(ulat_e, ru_hi)
                        arc_ok = ulat_s <= ulat_e + 1e-9
                    else:
                        ulat_s = min(ulat_s, ru_hi)
                        ulat_e = max(ulat_e, ru_lo)
                        arc_ok = ulat_s >= ulat_e - 1e-9

                if arc_ok:
                    pole_at_start = abs(ulat_s) >= quarter_m - pole_eps
                    pole_at_end = abs(ulat_e) >= quarter_m - pole_eps
                    touches_n = (pole_at_start and ulat_s > 0.0) or (pole_at_end and ulat_e > 0.0)
                    touches_s = (pole_at_start and ulat_s < 0.0) or (pole_at_end and ulat_e < 0.0)
                    psi_hi_lim = psi_pole_cap if touches_n else psi_max_f64
                    psi_lo_lim = -psi_pole_cap if touches_s else -psi_max_f64

                    # 1. If sub-arc starts at a pole, record the pole hit first
                    if pole_at_start and not collector.is_within_full():
                        u_p = quarter_m if ulat_s > 0.0 else -quarter_m
                        u_hit_p = (two_m_q - u_p) if is_anti else (two_m_q + u_p)
                        s_g_p = dir_sign * (u_hit_p - u0)
                        if s_win_lo <= s_g_p <= s_win_hi:
                            s_r_p = (u_p - u_r) / c_r_unit
                            collector.try_record(
                                line_g, lat_r, lon_r, azi_r, s_g_p, s_r_p, False, ell
                            )

                    # 2. Convert sub-arc endpoints to isometric latitude & step k in ascending s_g
                    def _ulat_to_psi(
                        u_val: float,
                        _is_anti: bool = is_anti,
                        _two_m_q: float = two_m_q,
                        _psi_lo: float = psi_lo_lim,
                        _psi_hi: float = psi_hi_lim,
                    ) -> float:
                        if u_val >= quarter_m - pole_eps:
                            return _psi_hi
                        if u_val <= -quarter_m + pole_eps:
                            return _psi_lo
                        u_h = (_two_m_q - u_val) if _is_anti else (_two_m_q + u_val)
                        s_h = dir_sign * (u_h - u0)
                        la_h, _, _ = geodesic_line_pos_scalar_math(s_h, line_g.state)
                        if abs(la_h) >= _MAX_NONPOLE_LAT_DEG:
                            return _psi_hi if la_h > 0.0 else _psi_lo
                        yh, xh = _sincosd_lat_scalar(la_h)
                        ph = _psi_exact_from_sc(yh, xh, ell)
                        return min(max(ph, _psi_lo), _psi_hi)

                    psi_s = _ulat_to_psi(ulat_s)
                    psi_e = _ulat_to_psi(ulat_e)
                    kf_s = ((psi_s - psi_r) / cot_r - dlam0) / _TAU
                    kf_e = ((psi_e - psi_r) / cot_r - dlam0) / _TAU
                    if (
                        _isfinite(kf_s)
                        and _isfinite(kf_e)
                        and abs(kf_s) <= _MAX_SHEET_K
                        and abs(kf_e) <= _MAX_SHEET_K
                    ):
                        if kf_e >= kf_s:
                            k_cur = int(_floor(kf_s)) - 1
                            k_lim = int(_ceil(kf_e)) + 1
                            k_step = 1
                        else:
                            k_cur = int(_ceil(kf_s)) + 1
                            k_lim = int(_floor(kf_e)) - 1
                            k_step = -1

                        while True:
                            if collector.is_within_full():
                                break
                            kf = float(k_cur)
                            dlam_k = (dlam0 + _TWO_PI_LO * kf) + _TWO_PI_HI * kf
                            psi_k = psi_r + cot_r * dlam_k
                            if psi_lo_lim - 1e-12 <= psi_k <= psi_hi_lim + 1e-12:
                                geod_k = _psi_to_geodetic(psi_k, ell)
                                if geod_k is not None:
                                    lat_k, yk, xk = geod_k
                                    u_lat = ell.rq * _mu_rad_from_lat(lat_k, ell)
                                    u_hit = (two_m_q - u_lat) if is_anti else (two_m_q + u_lat)
                                    s_g = dir_sign * (u_hit - u0)
                                    if s_win_lo <= s_g <= s_win_hi:
                                        s_r = _compute_s_rhumb_well_conditioned(
                                            y_r,
                                            x_r,
                                            c2_r,
                                            xy_r,
                                            s_r_unit,
                                            c_r_unit,
                                            yk,
                                            xk,
                                            dlam_k,
                                            ell,
                                        )
                                        collector.try_record(
                                            line_g, lat_r, lon_r, azi_r, s_g, s_r, True, ell
                                        )
                            if k_cur == k_lim:
                                break
                            k_cur += k_step

                    # 3. If sub-arc ends at a pole, record the pole hit last
                    if pole_at_end and not collector.is_within_full():
                        u_p = quarter_m if ulat_e > 0.0 else -quarter_m
                        u_hit_p = (two_m_q - u_p) if is_anti else (two_m_q + u_p)
                        s_g_p = dir_sign * (u_hit_p - u0)
                        if s_win_lo <= s_g_p <= s_win_hi:
                            s_r_p = (u_p - u_r) / c_r_unit
                            collector.try_record(
                                line_g, lat_r, lon_r, azi_r, s_g_p, s_r_p, False, ell
                            )

            if is_full_arc:
                if len(collector.hits) == hits_before:
                    empty_full_arcs += 1
                    if empty_full_arcs >= 2:
                        break
                else:
                    empty_full_arcs = 0
            if m == m_end:
                break
            m += m_step
        return

    for lon_m, is_anti in ((lon_fwd, False), (lon_anti, True)):
        dlam0 = _ang_diff_deg(lon_r, lon_m) * _DEG2RAD

        ks: list[int] = []
        seen: set[int] = set()
        if collector.is_segment:
            for k in (-1, 0, 1):
                ks.append(k)
        else:
            for k in range(-4, 5):
                ks.append(k)
                seen.add(k)
            if psi_anchor_opt is not None:
                kg = _to_sheet_int(((psi_anchor_opt - psi_r) / cot_r - dlam0) / _TAU)
                if kg is not None:
                    for dk in range(-4, 5):
                        kv = kg + dk
                        if kv not in seen:
                            seen.add(kv)
                            ks.append(kv)

        for k in ks:
            kf = float(k)
            dlam_k = (dlam0 + _TWO_PI_LO * kf) + _TWO_PI_HI * kf
            psi_k = psi_r + cot_r * dlam_k
            geod_k = _psi_to_geodetic(psi_k, ell)
            if geod_k is None:
                if _isfinite(psi_k):
                    is_n = psi_k > 0.0
                    if (is_n and not tried_n_pole) or (not is_n and not tried_s_pole):
                        if is_n:
                            tried_n_pole = True
                        else:
                            tried_s_pole = True
                        u_p = quarter_m if is_n else -quarter_m
                        s_r = (u_p - u_r) / c_r_unit
                        _record_meridian_sg_candidates(
                            line_g,
                            u0,
                            dir_sign,
                            u_p,
                            quarter_m,
                            lat_r,
                            lon_r,
                            azi_r,
                            s_r,
                            False,
                            ell,
                            collector,
                        )
                continue
            lat_k, yk, xk = geod_k
            s_r = _compute_s_rhumb_well_conditioned(
                y_r, x_r, c2_r, xy_r, s_r_unit, c_r_unit, yk, xk, dlam_k, ell
            )
            u_lat = ell.rq * _mu_rad_from_lat(lat_k, ell)
            u_base = (2.0 * quarter_m - u_lat) if is_anti else u_lat
            _record_meridian_sg_candidates(
                line_g,
                u0,
                dir_sign,
                u_base,
                quarter_m,
                lat_r,
                lon_r,
                azi_r,
                s_r,
                True,
                ell,
                collector,
            )


# ---------------------------------------------------------------------------
# General Case: Clairaut Critical-Point Partitioning + Mercator Newton
# ---------------------------------------------------------------------------


class _MercatorCtx:
    __slots__ = (
        "azi_r",
        "c2_r",
        "c_r",
        "ell",
        "lam_g0",
        "lam_r0",
        "lat_r",
        "line_g",
        "lon_r",
        "psi_r",
        "rhumb_sbet_bounds",
        "s_r",
        "seg_lam_bounds",
        "x_r",
        "xy_r",
        "y_r",
    )

    def __init__(
        self,
        line_g: _GeodLine,
        ell: _RhumbGeodEllipsoid,
        lam_g0: float,
        lat_r: float,
        lon_r: float,
        azi_r: float,
        lam_r0: float,
        s_r: float,
        c_r: float,
        y_r: float,
        x_r: float,
        c2_r: float,
        xy_r: float,
        psi_r: float,
        seg_lam_bounds: tuple[float, float] | None,
        rhumb_sbet_bounds: tuple[float, float] | None = None,
    ) -> None:
        self.line_g = line_g
        self.ell = ell
        self.lam_g0 = lam_g0
        self.lat_r = lat_r
        self.lon_r = lon_r
        self.azi_r = azi_r
        self.lam_r0 = lam_r0
        self.s_r = s_r
        self.c_r = c_r
        self.y_r = y_r
        self.x_r = x_r
        self.c2_r = c2_r
        self.xy_r = xy_r
        self.psi_r = psi_r
        self.seg_lam_bounds = seg_lam_bounds
        self.rhumb_sbet_bounds = rhumb_sbet_bounds

    def _psi_diff(self, ev: _GeodEval) -> float:
        if abs(ev.y_phi2 - self.y_r) < 0.5 and abs(ev.x_phi2 - self.x_r) < 0.5:
            phi12 = _atan2(
                ev.y_phi2 * self.x_r - ev.x_phi2 * self.y_r,
                ev.x_phi2 * self.x_r + ev.y_phi2 * self.y_r,
            )
            return _psi_diff_exact_from_sc(
                self.y_r, self.x_r, ev.y_phi2, ev.x_phi2, phi12, self.ell
            )
        return ev.psi2 - self.psi_r

    def eval_fk(self, sig12: float, k: int) -> tuple[float, float, _GeodEval]:
        ev = _eval_geod_unwrapped(self.line_g, self.lam_g0, sig12, self.ell)
        if self.c_r == 0.0:
            f_val = -self.s_r * self._psi_diff(ev)
        else:
            if self.s_r == 0.0:
                f0 = self.c_r * (ev.lam_g - self.lam_r0)
            else:
                f0 = self.c_r * (ev.lam_g - self.lam_r0) - self.s_r * self._psi_diff(ev)
            if k == 0:
                f_val = f0
            else:
                s_hi, s_lo = _sheet_shift_hilo(self.c_r, float(k))
                f_val = (f0 - s_hi) - s_lo
        ds_dsig_over_a = self.line_g.f1 * _sqrt(1.0 + self.line_g.k2 * ev.ssig2 * ev.ssig2)
        f_prime = (ds_dsig_over_a / (ev.cbet2 * ev.cbet2)) * (
            self.line_g.salp0 * self.c_r - self.line_g.calp0 * self.s_r * ev.csig2
        )
        return f_val, f_prime, ev

    def record_root(
        self, sig12: float, ev: _GeodEval, k: int, allow_polish: bool, collector: _Collector
    ) -> None:
        s_g = _s_geod_from_sig12(self.line_g, sig12, ev.ssig2, ev.csig2)
        if self.c_r == 0.0:
            _, lon_g, _ = geodesic_line_pos_scalar_math(s_g, self.line_g.state)
            if not _isfinite(lon_g):
                return
            r_par = _parallel_radius_sc(self.y_r, self.x_r, self.ell)
            dlon = _ang_diff_deg(self.lon_r, lon_g) * _DEG2RAD
            s_r0 = self.s_r * r_par * dlon
            if collector.is_segment:
                circ = _TAU * r_par
                for shift in (0.0, circ, -circ):
                    collector.try_record(
                        self.line_g,
                        self.lat_r,
                        self.lon_r,
                        self.azi_r,
                        s_g,
                        s_r0 + shift,
                        allow_polish,
                        self.ell,
                    )
            else:
                collector.try_record(
                    self.line_g,
                    self.lat_r,
                    self.lon_r,
                    self.azi_r,
                    s_g,
                    s_r0,
                    allow_polish,
                    self.ell,
                )
            return

        kf = float(k)
        dlam = ((ev.lam_g - self.lam_r0) - _TWO_PI_LO * kf) - _TWO_PI_HI * kf
        s_r = _compute_s_rhumb_well_conditioned(
            self.y_r,
            self.x_r,
            self.c2_r,
            self.xy_r,
            self.s_r,
            self.c_r,
            ev.y_phi2,
            ev.x_phi2,
            dlam,
            self.ell,
        )
        collector.try_record(
            self.line_g, self.lat_r, self.lon_r, self.azi_r, s_g, s_r, allow_polish, self.ell
        )

    def solve_bracket(
        self, lo: float, hi: float, f_lo: float, f_hi: float, k: int
    ) -> tuple[float, _GeodEval]:
        if f_lo == 0.0:
            _, _, ev = self.eval_fk(lo, k)
            return lo, ev
        if f_hi == 0.0:
            _, _, ev = self.eval_fk(hi, k)
            return hi, ev

        span = hi - lo
        if abs(f_hi - f_lo) > 0.0:
            frac = min(max(-f_lo / (f_hi - f_lo), 0.05), 0.95)
            sig = lo + frac * span
        else:
            sig = 0.5 * (lo + hi)

        for it in range(64):
            fv, fp, ev = self.eval_fk(sig, k)
            if fv == 0.0:
                return sig, ev
            if (fv > 0.0) == (f_lo > 0.0):
                lo = sig
                f_lo = fv
            else:
                hi = sig
            tol = 1e-15 * (1.0 + abs(sig))
            if hi - lo <= tol:
                mid = 0.5 * (lo + hi)
                _, _, ev_mid = self.eval_fk(mid, k)
                return mid, ev_mid
            if fp != 0.0 and _isfinite(fp):
                step = fv / fp
                if abs(step) <= tol:
                    s_fin = min(max(sig - step, lo), hi)
                    _, _, ev_fin = self.eval_fk(s_fin, k)
                    return s_fin, ev_fin
                cand = sig - step
                if (it % 8) != 7 and lo < cand < hi:
                    sig = cand
                    continue
            sig = 0.5 * (lo + hi)

        mid = 0.5 * (lo + hi)
        _, _, ev_mid = self.eval_fk(mid, k)
        return mid, ev_mid

    def check_sheet_on_subinterval(
        self,
        lo: float,
        hi: float,
        f0_lo: float,
        f0_hi: float,
        ev_lo: _GeodEval,
        ev_hi: _GeodEval,
        k: int,
        collector: _Collector,
    ) -> None:
        if k == 0 or self.c_r == 0.0:
            f_lo = f0_lo
            f_hi = f0_hi
        else:
            s_hi, s_lo = _sheet_shift_hilo(self.c_r, float(k))
            f_lo = (f0_lo - s_hi) - s_lo
            f_hi = (f0_hi - s_hi) - s_lo

        if (f_lo <= 0.0 <= f_hi) or (f_hi <= 0.0 <= f_lo):
            sig_star, ev_star = self.solve_bracket(lo, hi, f_lo, f_hi, k)
            self.record_root(sig_star, ev_star, k, True, collector)
            return

        if abs(f_lo) * (self.ell.a * ev_lo.cbet2) <= _TANGENT_SNAP_TOL_M:
            self.record_root(lo, ev_lo, k, False, collector)
        if abs(f_hi) * (self.ell.a * ev_hi.cbet2) <= _TANGENT_SNAP_TOL_M:
            self.record_root(hi, ev_hi, k, False, collector)

    def _collect_spiral_sheets(
        self, lo: float, hi: float, f0_lo: float, f0_hi: float, step: float, sig1: float
    ) -> list[int]:
        ks: list[int] = []
        seen: set[int] = set()

        def add_window(center: int | None, half_w: int) -> None:
            if center is None:
                return
            for d in range(-half_w, half_w + 1):
                kv = center + d
                if kv not in seen:
                    seen.add(kv)
                    ks.append(kv)

        # 1. Roots of phi(sig) == lat_r (exact c_r cancellation -> O(1) sheet k)
        if self.ell.is_sphere:
            sbet_r = self.y_r
        else:
            sbet_r, _ = _norm2(self.line_g.f1 * self.y_r, self.x_r)
        ratio = sbet_r / self.line_g.calp0
        if abs(ratio) <= 1.0:
            a_sig = _asin(ratio)
            m_lo = int(_floor((sig1 + lo) / _TAU)) - 1
            m_hi = int(_ceil((sig1 + hi) / _TAU)) + 1
            for m in range(m_lo, m_hi + 1):
                base = _TAU * float(m)
                for sig2_lat in (base + a_sig, base + _PI - a_sig):
                    s12 = sig2_lat - sig1
                    if lo - 1e-9 <= s12 <= hi + 1e-9:
                        ev = _eval_geod_unwrapped(
                            self.line_g, self.lam_g0, min(max(s12, lo), hi), self.ell
                        )
                        add_window(_to_sheet_int((ev.lam_g - self.lam_r0) / _TAU), 4)

        # 2. Geodesic vertices (sig2 = +-pi/2 + 2*pi*m)
        mv_lo = int(_floor((sig1 + lo - _FRAC_PI_2) / _PI)) - 1
        mv_hi = int(_ceil((sig1 + hi - _FRAC_PI_2) / _PI)) + 1
        for m in range(mv_lo, mv_hi + 1):
            s12 = _FRAC_PI_2 + _PI * float(m) - sig1
            if lo <= s12 <= hi:
                fv, _, _ = self.eval_fk(s12, 0)
                add_window(_to_sheet_int(fv / step), 4)

        # 3. Geodesic start sig12 == 0
        if lo <= 0.0 <= hi:
            f_zero, _, _ = self.eval_fk(0.0, 0)
            add_window(_to_sheet_int(f_zero / step), 4)

        # 4. Subinterval endpoints (incl. Clairaut critical points)
        add_window(_to_sheet_int(f0_lo / step), 2)
        add_window(_to_sheet_int(f0_hi / step), 2)
        return ks

    def _build_clairaut_knots(self, sig_lo: float, sig_hi: float, sig1: float) -> list[float]:
        knots: list[float] = [sig_lo, sig_hi]
        theta_c = _clairaut_critical_angle(self.line_g.salp0, self.line_g.calp0, self.s_r, self.c_r)
        if theta_c is not None:
            m_lo = int(_floor((sig1 + sig_lo) / _TAU)) - 1
            m_hi = int(_ceil((sig1 + sig_hi) / _TAU)) + 1
            for m in range(m_lo, m_hi + 1):
                base = _TAU * float(m)
                for sig2_c in (base + theta_c, base - theta_c):
                    s12 = sig2_c - sig1
                    if sig_lo + 1e-13 < s12 < sig_hi - 1e-13:
                        knots.append(s12)
        knots.sort()
        unique_knots: list[float] = [knots[0]]
        for val in knots[1:]:
            if val - unique_knots[-1] > 1e-13:
                unique_knots.append(val)
        unique_knots[-1] = sig_hi
        return unique_knots

    def solve_interval(self, sig_lo: float, sig_hi: float, collector: _Collector) -> None:
        sig1 = _atan2(self.line_g.ssig1, self.line_g.csig1)
        unique_knots = self._build_clairaut_knots(sig_lo, sig_hi, sig1)

        f0_prev, _, ev_prev = self.eval_fk(unique_knots[0], 0)
        step = _TAU * self.c_r

        for idx in range(len(unique_knots) - 1):
            lo = unique_knots[idx]
            hi = unique_knots[idx + 1]
            f0_curr, _, ev_curr = self.eval_fk(hi, 0)

            if self.c_r == 0.0:
                self.check_sheet_on_subinterval(
                    lo, hi, f0_prev, f0_curr, ev_prev, ev_curr, 0, collector
                )
            elif self.seg_lam_bounds is not None:
                lam_r_min, lam_r_max = self.seg_lam_bounds
                lam_g_min = min(ev_prev.lam_g, ev_curr.lam_g)
                lam_g_max = max(ev_prev.lam_g, ev_curr.lam_g)
                k_lo = int(_floor((lam_g_min - lam_r_max) / _TAU)) - 1
                k_hi = int(_ceil((lam_g_max - lam_r_min) / _TAU)) + 1
                for k in range(k_lo, k_hi + 1):
                    self.check_sheet_on_subinterval(
                        lo, hi, f0_prev, f0_curr, ev_prev, ev_curr, k, collector
                    )
            else:
                span = abs(f0_curr - f0_prev) / abs(step)
                if span <= 24.0:
                    ka = f0_prev / step
                    kb = f0_curr / step
                    k_min_f = min(ka, kb)
                    k_max_f = max(ka, kb)
                    if (
                        _isfinite(k_min_f)
                        and _isfinite(k_max_f)
                        and max(abs(k_min_f), abs(k_max_f)) <= _MAX_SHEET_K
                    ):
                        k_lo = int(_floor(k_min_f)) - 1
                        k_hi = int(_ceil(k_max_f)) + 1
                        for k in range(k_lo, k_hi + 1):
                            self.check_sheet_on_subinterval(
                                lo, hi, f0_prev, f0_curr, ev_prev, ev_curr, k, collector
                            )
                else:
                    for k in self._collect_spiral_sheets(lo, hi, f0_prev, f0_curr, step, sig1):
                        self.check_sheet_on_subinterval(
                            lo, hi, f0_prev, f0_curr, ev_prev, ev_curr, k, collector
                        )

            f0_prev = f0_curr
            ev_prev = ev_curr

    def _root_sg_for_sheet(
        self, lo: float, hi: float, f0_lo: float, f0_hi: float, k: int
    ) -> float | None:
        if k == 0 or self.c_r == 0.0:
            f_lo = f0_lo
            f_hi = f0_hi
        else:
            s_hi, s_lo = _sheet_shift_hilo(self.c_r, float(k))
            f_lo = (f0_lo - s_hi) - s_lo
            f_hi = (f0_hi - s_hi) - s_lo
        if (f_lo <= 0.0 <= f_hi) or (f_hi <= 0.0 <= f_lo):
            sig_star, ev_star = self.solve_bracket(lo, hi, f_lo, f_hi, k)
            return _s_geod_from_sig12(self.line_g, sig_star, ev_star.ssig2, ev_star.csig2)
        return None

    def solve_interval_next(
        self, sig_lo: float, sig_hi: float, sig_min_bound: float, collector: _Collector
    ) -> None:
        sig1 = _atan2(self.line_g.ssig1, self.line_g.csig1)
        unique_knots = self._build_clairaut_knots(sig_lo, sig_hi, sig1)
        f0_prev, _, ev_prev = self.eval_fk(unique_knots[0], 0)
        step = _TAU * self.c_r
        sg_min_tol = collector.s_geod_min - _NEXT_BOUND_TOL_M

        for idx in range(len(unique_knots) - 1):
            lo = unique_knots[idx]
            hi = unique_knots[idx + 1]
            f0_curr, _, ev_curr = self.eval_fk(hi, 0)

            best_sg = collector.best_sg_finite()
            if best_sg is not None:
                sg_lo = _s_geod_from_sig12(self.line_g, lo, ev_prev.ssig2, ev_prev.csig2)
                if best_sg + 1e-3 < sg_lo:
                    break

            if hi < sig_min_bound - 1e-12:
                f0_prev = f0_curr
                ev_prev = ev_curr
                continue

            if self.c_r == 0.0:
                self.check_sheet_on_subinterval(
                    lo, hi, f0_prev, f0_curr, ev_prev, ev_curr, 0, collector
                )
            else:
                if lo < sig_min_bound < hi:
                    f0_start, _, _ = self.eval_fk(sig_min_bound, 0)
                    ka_eff = f0_start / step
                else:
                    ka_eff = f0_prev / step
                kb = f0_curr / step
                increasing = (f0_curr - f0_prev) * step >= 0.0
                sg_hi = _s_geod_from_sig12(self.line_g, hi, ev_curr.ssig2, ev_curr.csig2)

                if _isfinite(ka_eff) and _isfinite(kb) and abs(ka_eff) <= _MAX_SHEET_K:
                    ks: list[int] = []
                    if increasing:
                        k0 = int(_ceil(ka_eff))
                        for dk in (-1, 0, 1, 2):
                            kv = k0 + dk
                            if abs(kv) <= _MAX_SHEET_K_INT and kv not in ks:
                                ks.append(kv)
                    else:
                        k0 = int(_floor(ka_eff))
                        for dk in (1, 0, -1, -2):
                            kv = k0 + dk
                            if abs(kv) <= _MAX_SHEET_K_INT and kv not in ks:
                                ks.append(kv)
                    for k in ks:
                        self.check_sheet_on_subinterval(
                            lo, hi, f0_prev, f0_curr, ev_prev, ev_curr, k, collector
                        )

                    # Safety fallback if extreme s_geod_min / polar ULP drift pushed k0+-2 below
                    # s_geod_min: O(log |dk|) integer bisection guarantees the exact first sheet.
                    best_now = collector.best_sg_finite()
                    if (best_now is None or best_now > sg_hi - 1e-3) and sg_hi >= sg_min_tol:
                        if increasing:
                            k_a = min(max(k0 + 2, -_MAX_SHEET_K_INT), _MAX_SHEET_K_INT)
                            k_b = min(
                                max(int(_floor(min(kb, _MAX_SHEET_K))), -_MAX_SHEET_K_INT),
                                _MAX_SHEET_K_INT,
                            )
                            if k_a < k_b:
                                sg_a = self._root_sg_for_sheet(lo, hi, f0_prev, f0_curr, k_a)
                                if sg_a is not None and sg_a < sg_min_tol:
                                    while k_a + 1 < k_b:
                                        km = k_a + (k_b - k_a) // 2
                                        sg_m = self._root_sg_for_sheet(lo, hi, f0_prev, f0_curr, km)
                                        if sg_m is None or sg_m >= sg_min_tol:
                                            k_b = km
                                        else:
                                            k_a = km
                                    for dk in (-1, 0, 1):
                                        kv = k_b + dk
                                        if abs(kv) <= _MAX_SHEET_K_INT:
                                            self.check_sheet_on_subinterval(
                                                lo,
                                                hi,
                                                f0_prev,
                                                f0_curr,
                                                ev_prev,
                                                ev_curr,
                                                kv,
                                                collector,
                                            )
                        else:
                            k_b = min(max(k0 - 2, -_MAX_SHEET_K_INT), _MAX_SHEET_K_INT)
                            k_a = min(
                                max(int(_ceil(max(kb, -_MAX_SHEET_K))), -_MAX_SHEET_K_INT),
                                _MAX_SHEET_K_INT,
                            )
                            if k_a < k_b:
                                sg_b = self._root_sg_for_sheet(lo, hi, f0_prev, f0_curr, k_b)
                                if sg_b is not None and sg_b < sg_min_tol:
                                    while k_a + 1 < k_b:
                                        km = k_a + (k_b - k_a) // 2
                                        sg_m = self._root_sg_for_sheet(lo, hi, f0_prev, f0_curr, km)
                                        if sg_m is None or sg_m >= sg_min_tol:
                                            k_a = km
                                        else:
                                            k_b = km
                                    for dk in (1, 0, -1):
                                        kv = k_a + dk
                                        if abs(kv) <= _MAX_SHEET_K_INT:
                                            self.check_sheet_on_subinterval(
                                                lo,
                                                hi,
                                                f0_prev,
                                                f0_curr,
                                                ev_prev,
                                                ev_curr,
                                                kv,
                                                collector,
                                            )

                    # Only inspect hi boundary sheet for exact critical-knot tangency when no
                    # strictly earlier interior crossing was found on [lo, hi].
                    best_after = collector.best_sg_finite()
                    if (best_after is None or best_after > sg_hi - 1e-3) and abs(
                        kb
                    ) <= _MAX_SHEET_K:
                        khi = round(kb)
                        if khi not in ks:
                            self.check_sheet_on_subinterval(
                                lo, hi, f0_prev, f0_curr, ev_prev, ev_curr, khi, collector
                            )

            f0_prev = f0_curr
            ev_prev = ev_curr

    def solve_interval_within(
        self,
        sig_lo: float,
        sig_hi: float,
        sig_min_exact: float,
        sig_max_exact: float,
        collector: _Collector,
    ) -> None:
        sig1 = _atan2(self.line_g.ssig1, self.line_g.csig1)
        unique_knots = self._build_clairaut_knots(sig_lo, sig_hi, sig1)
        f0_prev, _, ev_prev = self.eval_fk(unique_knots[0], 0)
        step = _TAU * self.c_r

        for idx in range(len(unique_knots) - 1):
            if collector.is_within_full():
                break
            lo = unique_knots[idx]
            hi = unique_knots[idx + 1]
            f0_curr, _, ev_curr = self.eval_fk(hi, 0)

            if hi < sig_min_exact - 1e-12 or lo > sig_max_exact + 1e-12:
                f0_prev = f0_curr
                ev_prev = ev_curr
                continue

            if self.rhumb_sbet_bounds is not None:
                sbet_lo, sbet_hi = self.rhumb_sbet_bounds
                sig_a = max(lo, sig_min_exact - 1e-12)
                sig_b = min(hi, sig_max_exact + 1e-12)
                if sig_a <= sig_b:
                    t_a = sig1 + sig_a
                    t_b = sig1 + sig_b
                    sin_a = _sin(t_a)
                    sin_b = _sin(t_b)
                    s_min = min(sin_a, sin_b)
                    s_max = max(sin_a, sin_b)
                    if _ceil((t_a - _FRAC_PI_2) / _TAU) <= _floor((t_b - _FRAC_PI_2) / _TAU):
                        s_max = 1.0
                    if _ceil((t_a + _FRAC_PI_2) / _TAU) <= _floor((t_b + _FRAC_PI_2) / _TAU):
                        s_min = -1.0
                    calp0 = self.line_g.calp0
                    if calp0 * s_max < sbet_lo or calp0 * s_min > sbet_hi:
                        f0_prev = f0_curr
                        ev_prev = ev_curr
                        continue

            if self.c_r == 0.0:
                self.check_sheet_on_subinterval(
                    lo, hi, f0_prev, f0_curr, ev_prev, ev_curr, 0, collector
                )
            else:
                if lo < sig_min_exact < hi:
                    f0_s, _, ev_s = self.eval_fk(sig_min_exact, 0)
                    ka_eff = f0_s / step
                else:
                    ka_eff = f0_prev / step
                    ev_s = ev_prev
                if lo < sig_max_exact < hi:
                    f0_e, _, ev_e = self.eval_fk(sig_max_exact, 0)
                    kb_eff = f0_e / step
                else:
                    kb_eff = f0_curr / step
                    ev_e = ev_curr
                increasing = (f0_curr - f0_prev) * step >= 0.0
                if _isfinite(ka_eff) and _isfinite(kb_eff):
                    k_min_f = min(ka_eff, kb_eff)
                    k_max_f = max(ka_eff, kb_eff)
                    if k_min_f <= _MAX_SHEET_K and k_max_f >= -_MAX_SHEET_K:
                        k_lo = max(int(_floor(max(k_min_f, -_MAX_SHEET_K))) - 1, -_MAX_SHEET_K_INT)
                        k_hi = min(int(_ceil(min(k_max_f, _MAX_SHEET_K))) + 1, _MAX_SHEET_K_INT)
                        if self.seg_lam_bounds is not None:
                            lam_r_min, lam_r_max = self.seg_lam_bounds
                            lam_g_min = min(ev_s.lam_g, ev_e.lam_g)
                            lam_g_max = max(ev_s.lam_g, ev_e.lam_g)
                            if _isfinite(lam_r_max):
                                k_lo = max(k_lo, int(_floor((lam_g_min - lam_r_max) / _TAU)) - 1)
                            if _isfinite(lam_r_min):
                                k_hi = min(k_hi, int(_ceil((lam_g_max - lam_r_min) / _TAU)) + 1)
                        if k_lo <= k_hi:
                            k_iter = (
                                range(k_lo, k_hi + 1) if increasing else range(k_hi, k_lo - 1, -1)
                            )
                            for k in k_iter:
                                if collector.is_within_full():
                                    break
                                self.check_sheet_on_subinterval(
                                    lo, hi, f0_prev, f0_curr, ev_prev, ev_curr, k, collector
                                )

            f0_prev = f0_curr
            ev_prev = ev_curr


def _geod_band_s_r_min(
    line_g: _GeodLine, y_r: float, x_r: float, c_r: float, ell: _RhumbGeodEllipsoid
) -> float | None:
    if line_g.is_sphere:
        y_max, x_max = line_g.calp0, abs(line_g.salp0)
    else:
        y_max, x_max = _norm2(line_g.calp0, line_g.f1 * abs(line_g.salp0))
    y_r_abs = abs(y_r)
    if y_r_abs <= y_max:
        return 0.0
    c2_max = (x_max - y_max) * (x_max + y_max)
    xy_max = x_max * y_max
    _, mu_gap, _ = _diff_mu_psi_from_sc(y_max, x_max, c2_max, xy_max, y_r_abs, x_r, ell)
    m_gap = abs(ell.rq * mu_gap)
    if c_r == 0.0:
        if m_gap > 1e-6:
            return None
        return 0.0
    return max(m_gap / abs(c_r) - 1.0, 0.0)


def _rhumb_range_lam_bounds(
    lat_r: float,
    lon_r: float,
    azi_r: float,
    lam_r0: float,
    s_r: float,
    c_r: float,
    psi_r: float,
    s_rhumb_max: float | None,
    ell: _RhumbGeodEllipsoid,
) -> tuple[float, float] | None:
    """Compute unwrapped rhumb longitude bounds `(lam_lo, lam_hi)` for `|s_rhumb| <= s_rhumb_max`.

    Preserves one-sided bounds `(lam_lo, +inf)` or `(-inf, lam_hi)` when `s_rhumb_max` reaches
    only one pole so tight near-parallel spirals remain `O(1)` when out-of-band.
    """
    if s_rhumb_max is None or not _isfinite(s_rhumb_max) or s_rhumb_max < 0.0:
        return None
    if s_r == 0.0:
        return (lam_r0, lam_r0)
    if c_r == 0.0:
        return None
    if s_rhumb_max == 0.0:
        return (lam_r0 - 1e-6, lam_r0 + 1e-6)

    mu_r = _mu_rad_from_lat(lat_r, ell)
    dmu = (s_rhumb_max * abs(c_r)) / ell.rq
    tan_r = s_r / c_r

    if mu_r + dmu >= _FRAC_PI_2 - 1e-11:
        lam_north = _INF if tan_r > 0.0 else -_INF
    else:
        s_north = s_rhumb_max if c_r > 0.0 else -s_rhumb_max
        lat_n, _ = _rhumb_direct_ell_scalar(lat_r, lon_r, azi_r, s_north, ell)
        if _isfinite(lat_n) and abs(lat_n) < 90.0:
            yn, xn = _sincosd_lat_scalar(lat_n)
            psi_n = _psi_exact_from_sc(yn, xn, ell)
            cand_n = lam_r0 + (psi_n - psi_r) * tan_r if _isfinite(psi_n) else _NAN
            lam_north = cand_n if _isfinite(cand_n) else (_INF if tan_r > 0.0 else -_INF)
        else:
            lam_north = _INF if tan_r > 0.0 else -_INF

    if mu_r - dmu <= -_FRAC_PI_2 + 1e-11:
        lam_south = -_INF if tan_r > 0.0 else _INF
    else:
        s_south = -s_rhumb_max if c_r > 0.0 else s_rhumb_max
        lat_s, _ = _rhumb_direct_ell_scalar(lat_r, lon_r, azi_r, s_south, ell)
        if _isfinite(lat_s) and abs(lat_s) < 90.0:
            ys, xs = _sincosd_lat_scalar(lat_s)
            psi_s = _psi_exact_from_sc(ys, xs, ell)
            cand_s = lam_r0 + (psi_s - psi_r) * tan_r if _isfinite(psi_s) else _NAN
            lam_south = cand_s if _isfinite(cand_s) else (-_INF if tan_r > 0.0 else _INF)
        else:
            lam_south = -_INF if tan_r > 0.0 else _INF

    lam_lo = min(lam_north, lam_south)
    lam_hi = max(lam_north, lam_south)
    if not _isfinite(lam_lo) and not _isfinite(lam_hi):
        return None
    if _isfinite(lam_lo):
        lam_lo -= 1e-6
    if _isfinite(lam_hi):
        lam_hi += 1e-6
    return (lam_lo, lam_hi)


def _rhumb_range_sbet_bounds(
    line_g: _GeodLine,
    lat_r: float,
    c_r: float,
    s_rhumb_max: float | None,
    ell: _RhumbGeodEllipsoid,
) -> tuple[float, float] | None:
    """Compute conservative reachable parametric-latitude `sin(beta)` band `[sbet_lo, sbet_hi]`."""
    if s_rhumb_max is None or not _isfinite(s_rhumb_max) or s_rhumb_max < 0.0:
        return None
    if c_r == 0.0:
        return None
    mu_r = _mu_rad_from_lat(lat_r, ell)
    dmu = ((s_rhumb_max + 10.0 * _SEG_TOL_M + 1.0) * abs(c_r)) / ell.rq + 1e-12
    mu_lo = max(-_FRAC_PI_2, mu_r - dmu)
    mu_hi = min(_FRAC_PI_2, mu_r + dmu)
    if mu_lo <= -_FRAC_PI_2 and mu_hi >= _FRAC_PI_2:
        return None

    def _mu_to_sbet(mu: float) -> float:
        if mu >= _FRAC_PI_2:
            return 1.0
        if mu <= -_FRAC_PI_2:
            return -1.0
        ym = _sin(mu)
        xm = max(_cos(mu), 0.0)
        if ell.is_sphere:
            return ym
        c2_m = (xm - ym) * (xm + ym)
        xy_m = xm * ym
        yp, xp = _convert_aux_cs(ell.c_phi_mu, ym, xm, c2_m, xy_m)
        sbet, _ = _norm2(line_g.f1 * yp, xp)
        return sbet

    sbet_lo = max(-1.0, _mu_to_sbet(mu_lo) - 1e-12) if mu_lo > -_FRAC_PI_2 else -1.0
    sbet_hi = min(1.0, _mu_to_sbet(mu_hi) + 1e-12) if mu_hi < _FRAC_PI_2 else 1.0
    return (sbet_lo, sbet_hi)


# ---------------------------------------------------------------------------
# Core Scalar Dispatch
# ---------------------------------------------------------------------------


def _solve_unbounded_core(
    lat_g: float,
    lon_g: float,
    azi_g: float,
    lat_r: float,
    lon_r: float,
    azi_r: float,
    ell: _RhumbGeodEllipsoid,
) -> tuple[float, float, float, float]:
    if not (
        -90.0 <= lat_g <= 90.0
        and _isfinite(lon_g)
        and _isfinite(azi_g)
        and -90.0 <= lat_r <= 90.0
        and _isfinite(lon_r)
        and _isfinite(azi_r)
    ):
        return _NAN, _NAN, _NAN, _NAN

    state_g = pack_geodesic_line_numpy(lat_g, lon_g, azi_g, ell=ell.geod)
    line_g = _unpack_geod_line(state_g, ell)
    if not line_g.valid:
        return _NAN, _NAN, _NAN, _NAN

    s_r, c_r = _sincosd_scalar(azi_r)
    collector = _Collector(mode="unbounded")

    if line_g.calp0 <= _SPECIAL_GEOD_TOL:
        _solve_equatorial_geodesic(line_g, lat_r, lon_r, azi_r, s_r, c_r, ell, collector)
        return collector.finish_unbounded()

    if abs(line_g.salp0) <= _SPECIAL_GEOD_TOL:
        _solve_meridian_geodesic(line_g, lat_r, lon_r, azi_r, s_r, c_r, ell, collector)
        return collector.finish_unbounded()

    if abs(lat_r) == 90.0 and s_r != 0.0:
        return _NAN, _NAN, _NAN, _NAN

    if lat_g == lat_r and _ang_diff_deg(lon_g, lon_r) == 0.0:
        return _canon_zero(lat_g), wrap_lon180_scalar(lon_g), 0.0, 0.0

    y_r, x_r = _sincosd_lat_scalar(lat_r)
    s_r_min = _geod_band_s_r_min(line_g, y_r, x_r, c_r, ell)
    if s_r_min is None:
        return _NAN, _NAN, _NAN, _NAN

    c2_r = (x_r - y_r) * (x_r + y_r)
    xy_r = x_r * y_r
    psi_r = _psi_exact_from_sc(y_r, x_r, ell)
    lon_r_w = wrap_lon180_scalar(lon_r)
    ctx = _MercatorCtx(
        line_g=line_g,
        ell=ell,
        lam_g0=wrap_lon180_scalar(lon_g) * _DEG2RAD,
        lat_r=lat_r,
        lon_r=lon_r_w,
        azi_r=azi_r,
        lam_r0=lon_r_w * _DEG2RAD,
        s_r=s_r,
        c_r=c_r,
        y_r=y_r,
        x_r=x_r,
        c2_r=c2_r,
        xy_r=xy_r,
        psi_r=psi_r,
        seg_lam_bounds=None,
    )

    searched_lo = -_PI
    searched_hi = _PI
    ctx.solve_interval(searched_lo, searched_hi, collector)

    for _ in range(16):
        j_best = collector.best_cost_finite()
        if j_best is not None:
            cushion = max(1.0, 1e-12 * j_best)
            s_cap = max(j_best - s_r_min, 0.0) + cushion
            sig_pos = _sig12_from_s_geod(line_g, s_cap) + 1e-6
            sig_neg = _sig12_from_s_geod(line_g, -s_cap) - 1e-6
            if sig_neg >= searched_lo and sig_pos <= searched_hi:
                break
            need_lo = max(sig_neg, searched_lo - _PI) if sig_neg < searched_lo else searched_lo
            need_hi = min(sig_pos, searched_hi + _PI) if sig_pos > searched_hi else searched_hi
        else:
            if c_r == 0.0:
                break
            need_lo = searched_lo - _PI
            need_hi = searched_hi + _PI

        if need_lo < searched_lo:
            ctx.solve_interval(need_lo, searched_lo, collector)
            searched_lo = need_lo
        if need_hi > searched_hi:
            ctx.solve_interval(searched_hi, need_hi, collector)
            searched_hi = need_hi

    return collector.finish_unbounded()


def _solve_next_core(
    lat_g: float,
    lon_g: float,
    azi_g: float,
    lat_r: float,
    lon_r: float,
    azi_r: float,
    s_geod_min: float,
    ell: _RhumbGeodEllipsoid,
) -> tuple[float, float, float, float]:
    if not (
        -90.0 <= lat_g <= 90.0
        and _isfinite(lon_g)
        and _isfinite(azi_g)
        and -90.0 <= lat_r <= 90.0
        and _isfinite(lon_r)
        and _isfinite(azi_r)
        and _isfinite(s_geod_min)
    ):
        return _NAN, _NAN, _NAN, _NAN

    state_g = pack_geodesic_line_numpy(lat_g, lon_g, azi_g, ell=ell.geod)
    line_g = _unpack_geod_line(state_g, ell)
    if not line_g.valid:
        return _NAN, _NAN, _NAN, _NAN

    s_r, c_r = _sincosd_scalar(azi_r)
    collector = _Collector(mode="next", s_geod_min=s_geod_min)

    if line_g.calp0 <= _SPECIAL_GEOD_TOL:
        _solve_equatorial_geodesic(line_g, lat_r, lon_r, azi_r, s_r, c_r, ell, collector)
        return collector.finish_next()

    if abs(line_g.salp0) <= _SPECIAL_GEOD_TOL:
        _solve_meridian_geodesic(line_g, lat_r, lon_r, azi_r, s_r, c_r, ell, collector)
        return collector.finish_next()

    if abs(lat_r) == 90.0 and s_r != 0.0:
        return _NAN, _NAN, _NAN, _NAN

    y_r, x_r = _sincosd_lat_scalar(lat_r)
    if _geod_band_s_r_min(line_g, y_r, x_r, c_r, ell) is None:
        return _NAN, _NAN, _NAN, _NAN

    c2_r = (x_r - y_r) * (x_r + y_r)
    xy_r = x_r * y_r
    psi_r = _psi_exact_from_sc(y_r, x_r, ell)
    lon_r_w = wrap_lon180_scalar(lon_r)
    lam_g0 = wrap_lon180_scalar(lon_g) * _DEG2RAD
    ctx = _MercatorCtx(
        line_g=line_g,
        ell=ell,
        lam_g0=lam_g0,
        lat_r=lat_r,
        lon_r=lon_r_w,
        azi_r=azi_r,
        lam_r0=lon_r_w * _DEG2RAD,
        s_r=s_r,
        c_r=c_r,
        y_r=y_r,
        x_r=x_r,
        c2_r=c2_r,
        xy_r=xy_r,
        psi_r=psi_r,
        seg_lam_bounds=None,
    )

    sig_start = _sig12_from_s_geod(line_g, s_geod_min)
    sig_min_bound = _sig12_from_s_geod(line_g, s_geod_min - _NEXT_BOUND_TOL_M)
    sig_pad = max(10.0 * _NEXT_BOUND_TOL_M / line_g.b, 1e-11)
    cur = sig_start - sig_pad
    max_shells = 3 if c_r == 0.0 else 8
    for _ in range(max_shells):
        next_end = cur + _PI
        ctx.solve_interval_next(cur, next_end, sig_min_bound, collector)
        best_sg = collector.best_sg_finite()
        if best_sg is not None:
            ev_end = _eval_geod_unwrapped(line_g, lam_g0, next_end, ell)
            sg_end = _s_geod_from_sig12(line_g, next_end, ev_end.ssig2, ev_end.csig2)
            if best_sg + 1e-3 < sg_end:
                break
        cur = next_end

    return collector.finish_next()


def _solve_within_core(
    lat_g: float,
    lon_g: float,
    azi_g: float,
    lat_r: float,
    lon_r: float,
    azi_r: float,
    s_geod_min: float,
    s_geod_max: float,
    s_rhumb_max: float | None,
    max_hits: int,
    ell: _RhumbGeodEllipsoid,
) -> list[GeodRhumbHit]:
    if max_hits <= 0 or not (
        -90.0 <= lat_g <= 90.0
        and _isfinite(lon_g)
        and _isfinite(azi_g)
        and -90.0 <= lat_r <= 90.0
        and _isfinite(lon_r)
        and _isfinite(azi_r)
        and _isfinite(s_geod_min)
        and _isfinite(s_geod_max)
        and s_geod_max >= s_geod_min
    ):
        return []
    if s_rhumb_max is not None and (not _isfinite(s_rhumb_max) or s_rhumb_max < 0.0):
        return []

    state_g = pack_geodesic_line_numpy(lat_g, lon_g, azi_g, ell=ell.geod)
    line_g = _unpack_geod_line(state_g, ell)
    if not line_g.valid:
        return []

    s_r, c_r = _sincosd_scalar(azi_r)
    collector = _Collector(
        mode="within",
        s_geod_min=s_geod_min,
        s_geod_max=s_geod_max,
        s_rhumb_max=s_rhumb_max,
        max_hits=max_hits,
    )

    if line_g.calp0 <= _SPECIAL_GEOD_TOL:
        _solve_equatorial_geodesic(line_g, lat_r, lon_r, azi_r, s_r, c_r, ell, collector)
        return collector.finish_within()

    if abs(line_g.salp0) <= _SPECIAL_GEOD_TOL:
        _solve_meridian_geodesic(line_g, lat_r, lon_r, azi_r, s_r, c_r, ell, collector)
        return collector.finish_within()

    if abs(lat_r) == 90.0 and s_r != 0.0:
        return []

    y_r, x_r = _sincosd_lat_scalar(lat_r)
    s_r_min = _geod_band_s_r_min(line_g, y_r, x_r, c_r, ell)
    if s_r_min is None:
        return []
    if s_rhumb_max is not None and s_r_min > s_rhumb_max + 2.0:
        return []

    c2_r = (x_r - y_r) * (x_r + y_r)
    xy_r = x_r * y_r
    psi_r = _psi_exact_from_sc(y_r, x_r, ell)
    lon_r_w = wrap_lon180_scalar(lon_r)
    lam_r0 = lon_r_w * _DEG2RAD
    seg_lam_bounds = _rhumb_range_lam_bounds(
        lat_r, lon_r_w, azi_r, lam_r0, s_r, c_r, psi_r, s_rhumb_max, ell
    )
    rhumb_sbet_bounds = _rhumb_range_sbet_bounds(line_g, lat_r, c_r, s_rhumb_max, ell)

    ctx = _MercatorCtx(
        line_g=line_g,
        ell=ell,
        lam_g0=wrap_lon180_scalar(lon_g) * _DEG2RAD,
        lat_r=lat_r,
        lon_r=lon_r_w,
        azi_r=azi_r,
        lam_r0=lam_r0,
        s_r=s_r,
        c_r=c_r,
        y_r=y_r,
        x_r=x_r,
        c2_r=c2_r,
        xy_r=xy_r,
        psi_r=psi_r,
        seg_lam_bounds=seg_lam_bounds,
        rhumb_sbet_bounds=rhumb_sbet_bounds,
    )

    sig_min_exact = _sig12_from_s_geod(line_g, s_geod_min - _SEG_TOL_M)
    sig_max_exact = _sig12_from_s_geod(line_g, s_geod_max + _SEG_TOL_M)
    sig_pad = max(10.0 * _SEG_TOL_M / line_g.b, 1e-11)
    sig_lo = sig_min_exact - sig_pad
    sig_hi = sig_max_exact + sig_pad

    cur = sig_lo
    chunks = 0
    while cur < sig_hi and not collector.is_within_full() and chunks < 16_384:
        next_end = min(cur + _TAU, sig_hi)
        ctx.solve_interval_within(cur, next_end, sig_min_exact, sig_max_exact, collector)
        cur = next_end
        chunks += 1

    return collector.finish_within()


def _solve_segment_core(
    lat_g1: float,
    lon_g1: float,
    lat_g2: float,
    lon_g2: float,
    lat_r1: float,
    lon_r1: float,
    lat_r2: float,
    lon_r2: float,
    ell: _RhumbGeodEllipsoid,
) -> list[GeodRhumbHit]:
    if not (
        -90.0 <= lat_g1 <= 90.0
        and _isfinite(lon_g1)
        and -90.0 <= lat_g2 <= 90.0
        and _isfinite(lon_g2)
        and -90.0 <= lat_r1 <= 90.0
        and _isfinite(lon_r1)
        and -90.0 <= lat_r2 <= 90.0
        and _isfinite(lon_r2)
    ):
        return []

    state_g, len_g = pack_geodesic_line_from_inverse_numpy(
        lat_g1, lon_g1, lat_g2, lon_g2, ell=ell.geod
    )
    line_g = _unpack_geod_line(state_g, ell)
    if not line_g.valid or not _isfinite(len_g) or len_g <= 0.0:
        return []

    azi_r, len_r = _rhumb_inverse_ell_scalar(lat_r1, lon_r1, lat_r2, lon_r2, ell)
    if not _isfinite(len_r) or len_r <= 0.0 or not _isfinite(azi_r):
        return []

    lon_r_anchor = (
        wrap_lon180_scalar(lon_r2)
        if (abs(lat_r1) == 90.0 and abs(lat_r2) < 90.0)
        else wrap_lon180_scalar(lon_r1)
    )
    s_r, c_r = _sincosd_scalar(azi_r)
    collector = _Collector(is_segment=True, len_g=len_g, len_r=len_r)

    if line_g.calp0 <= _SPECIAL_GEOD_TOL:
        _solve_equatorial_geodesic(line_g, lat_r1, lon_r_anchor, azi_r, s_r, c_r, ell, collector)
        return collector.finish_segment()

    if abs(line_g.salp0) <= _SPECIAL_GEOD_TOL:
        _solve_meridian_geodesic(line_g, lat_r1, lon_r_anchor, azi_r, s_r, c_r, ell, collector)
        return collector.finish_segment()

    y_r, x_r = _sincosd_lat_scalar(lat_r1)
    c2_r = (x_r - y_r) * (x_r + y_r)
    xy_r = x_r * y_r
    psi_r = _psi_exact_from_sc(y_r, x_r, ell)
    lam_r0 = lon_r_anchor * _DEG2RAD
    dlam_r_seg = 0.0 if s_r == 0.0 else _ang_diff_deg(lon_r_anchor, lon_r2) * _DEG2RAD
    lam_r_end = lam_r0 + dlam_r_seg
    seg_lam_bounds = (min(lam_r0, lam_r_end), max(lam_r0, lam_r_end))

    sig12_max = _sig12_from_s_geod(line_g, len_g)
    sig_pad = max(10.0 * _SEG_TOL_M / line_g.b, 1e-6)

    ctx = _MercatorCtx(
        line_g=line_g,
        ell=ell,
        lam_g0=wrap_lon180_scalar(lon_g1) * _DEG2RAD,
        lat_r=lat_r1,
        lon_r=lon_r_anchor,
        azi_r=azi_r,
        lam_r0=lam_r0,
        s_r=s_r,
        c_r=c_r,
        y_r=y_r,
        x_r=x_r,
        c2_r=c2_r,
        xy_r=xy_r,
        psi_r=psi_r,
        seg_lam_bounds=seg_lam_bounds,
    )
    if lat_g1 == lat_r1 and _ang_diff_deg(lon_g1, lon_r_anchor) == 0.0:
        collector.try_record(line_g, lat_r1, lon_r_anchor, azi_r, 0.0, 0.0, False, ell)
    ctx.solve_interval(-sig_pad, sig12_max + sig_pad, collector)
    return collector.finish_segment()


# ---------------------------------------------------------------------------
# Threading Validation & Helpers
# ---------------------------------------------------------------------------


def _check_threads(threads: int | None) -> None:
    if threads is not None and (
        isinstance(threads, bool) or not isinstance(threads, (int, np.integer)) or int(threads) < 1
    ):
        raise ValueError(f"threads must be an integer >= 1, got {threads!r}.")


def _is_scalar(x: Any) -> bool:
    return isinstance(x, _SCALAR_TYPES) or (isinstance(x, _NDARRAY) and x.ndim == 0)


def _broadcast_n(*inputs: ArrayLike) -> tuple[list[FloatArray], bool]:
    arrs: list[FloatArray] = [_as_float64_masked_safe(x) for x in inputs]
    all_scalar = all(a.ndim == 0 for a in arrs)
    bcast = [np.asarray(b, dtype=np.float64) for b in np.broadcast_arrays(*arrs)]
    return bcast, all_scalar


def _is_gil_enabled() -> bool:
    """Return True when the Python GIL is active (always True on CPython < 3.13)."""
    fn = getattr(sys, "_is_gil_enabled", None)
    return True if fn is None else bool(fn())


def _chunk_ranges(n: int, threads: int | None) -> list[tuple[int, int]]:
    if n < _THREAD_CHUNK * 2:
        return [(0, n)]
    if threads is None:
        # Pure-Python bytecode loops thrash under the GIL; only auto-thread on free-threaded builds.
        if _is_gil_enabled():
            return [(0, n)]
        eff_threads = min(os.cpu_count() or 1, 16)
    else:
        eff_threads = int(threads)
    if eff_threads <= 1:
        return [(0, n)]
    workers = min(eff_threads, 16, n // _THREAD_CHUNK)
    if workers <= 1:
        return [(0, n)]
    n_blocks = (n + _THREAD_CHUNK - 1) // _THREAD_CHUNK
    w = min(workers, n_blocks)
    ranges: list[tuple[int, int]] = []
    for i in range(w):
        b0 = (i * n_blocks) // w
        b1 = ((i + 1) * n_blocks) // w
        if b0 < b1:
            ranges.append((b0 * _THREAD_CHUNK, min(n, b1 * _THREAD_CHUNK)))
    return ranges


# ---------------------------------------------------------------------------
# Public Scalar & Broadcasted Batch APIs
# ---------------------------------------------------------------------------


def geodesic_rhumb_intersect_scalar(
    lat_g: float,
    lon_g: float,
    azi_g: float,
    lat_r: float,
    lon_r: float,
    azi_r: float,
    *,
    a: float = WGS84_A,
    f: float = WGS84_F,
    ellipsoid: Any = None,
) -> tuple[float, float, float, float]:
    """Solve scalar unbounded ellipsoidal geodesic-rhumb intersection.

    Returns ``(lat, lon, s_geod, s_rhumb)`` minimizing ``|s_geod| + |s_rhumb|``, or
    ``(NaN, NaN, NaN, NaN)`` if disjoint, collinear, or domain-invalid.
    """
    ell = _resolve_ellipsoid(a, f, ellipsoid)
    return _solve_unbounded_core(
        float(lat_g), float(lon_g), float(azi_g), float(lat_r), float(lon_r), float(azi_r), ell
    )


def geodesic_rhumb_segment_intersections_scalar(
    lat_g1: float,
    lon_g1: float,
    lat_g2: float,
    lon_g2: float,
    lat_r1: float,
    lon_r1: float,
    lat_r2: float,
    lon_r2: float,
    *,
    a: float = WGS84_A,
    f: float = WGS84_F,
    ellipsoid: Any = None,
) -> list[GeodRhumbHit]:
    """Return all ``0..=N`` intersections between finite geodesic and rhumb segments.

    Hits are returned sorted by ascending ``s_geod``.
    """
    ell = _resolve_ellipsoid(a, f, ellipsoid)
    return _solve_segment_core(
        float(lat_g1),
        float(lon_g1),
        float(lat_g2),
        float(lon_g2),
        float(lat_r1),
        float(lon_r1),
        float(lat_r2),
        float(lon_r2),
        ell,
    )


def geodesic_rhumb_segment_intersect_scalar(
    lat_g1: float,
    lon_g1: float,
    lat_g2: float,
    lon_g2: float,
    lat_r1: float,
    lon_r1: float,
    lat_r2: float,
    lon_r2: float,
    *,
    a: float = WGS84_A,
    f: float = WGS84_F,
    ellipsoid: Any = None,
) -> tuple[float, float, float, float]:
    """Return the first intersection (smallest ``s_geod``) of finite geodesic & rhumb segments."""
    hits = geodesic_rhumb_segment_intersections_scalar(
        lat_g1,
        lon_g1,
        lat_g2,
        lon_g2,
        lat_r1,
        lon_r1,
        lat_r2,
        lon_r2,
        a=a,
        f=f,
        ellipsoid=ellipsoid,
    )
    if not hits:
        return _NAN, _NAN, _NAN, _NAN
    h = hits[0]
    return h.lat, h.lon, h.s_geod, h.s_rhumb


def geodesic_rhumb_segment_intersections(
    lat_g1: float,
    lon_g1: float,
    lat_g2: float,
    lon_g2: float,
    lat_r1: float,
    lon_r1: float,
    lat_r2: float,
    lon_r2: float,
    *,
    a: float = WGS84_A,
    f: float = WGS84_F,
    ellipsoid: Any = None,
) -> list[GeodRhumbHit]:
    """Find all intersections (0, 1, 2, or 3) between finite geodesic and rhumb segments."""
    return geodesic_rhumb_segment_intersections_scalar(
        lat_g1,
        lon_g1,
        lat_g2,
        lon_g2,
        lat_r1,
        lon_r1,
        lat_r2,
        lon_r2,
        a=a,
        f=f,
        ellipsoid=ellipsoid,
    )


@overload
def geodesic_rhumb_intersect(
    lat_g: ScalarInput,
    lon_g: ScalarInput,
    azi_g: ScalarInput,
    lat_r: ScalarInput,
    lon_r: ScalarInput,
    azi_r: ScalarInput,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[float, float, float, float]: ...


@overload
def geodesic_rhumb_intersect(
    lat_g: ArrayInput,
    lon_g: ArrayLike,
    azi_g: ArrayLike,
    lat_r: ArrayLike,
    lon_r: ArrayLike,
    azi_r: ArrayLike,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_rhumb_intersect(
    lat_g: ArrayLike,
    lon_g: ArrayInput,
    azi_g: ArrayLike,
    lat_r: ArrayLike,
    lon_r: ArrayLike,
    azi_r: ArrayLike,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_rhumb_intersect(
    lat_g: ArrayLike,
    lon_g: ArrayLike,
    azi_g: ArrayInput,
    lat_r: ArrayLike,
    lon_r: ArrayLike,
    azi_r: ArrayLike,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_rhumb_intersect(
    lat_g: ArrayLike,
    lon_g: ArrayLike,
    azi_g: ArrayLike,
    lat_r: ArrayInput,
    lon_r: ArrayLike,
    azi_r: ArrayLike,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_rhumb_intersect(
    lat_g: ArrayLike,
    lon_g: ArrayLike,
    azi_g: ArrayLike,
    lat_r: ArrayLike,
    lon_r: ArrayInput,
    azi_r: ArrayLike,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_rhumb_intersect(
    lat_g: ArrayLike,
    lon_g: ArrayLike,
    azi_g: ArrayLike,
    lat_r: ArrayLike,
    lon_r: ArrayLike,
    azi_r: ArrayInput,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_rhumb_intersect(
    lat_g: ArrayLike,
    lon_g: ArrayLike,
    azi_g: ArrayLike,
    lat_r: ArrayLike,
    lon_r: ArrayLike,
    azi_r: ArrayLike,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


def geodesic_rhumb_intersect(
    lat_g: ArrayLike,
    lon_g: ArrayLike,
    azi_g: ArrayLike,
    lat_r: ArrayLike,
    lon_r: ArrayLike,
    azi_r: ArrayLike,
    *,
    a: float = WGS84_A,
    f: float = WGS84_F,
    ellipsoid: Any = None,
    threads: int | None = None,
) -> tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Solve scalar or NumPy-broadcasted unbounded ellipsoidal geodesic-rhumb intersection.

    Parameters
    ----------
    lat_g, lon_g, azi_g : ArrayLike
        Geodesic start latitude, longitude, and initial forward azimuth (degrees).
    lat_r, lon_r, azi_r : ArrayLike
        Rhumb line start latitude, longitude, and constant azimuth (degrees).
    a : float, default WGS84_A
        Equatorial semi-major axis in meters.
    f : float, default WGS84_F
        Flattening ``(a - b) / a`` with ``|f| <= 0.01``.
    ellipsoid : Ellipsoid | None, optional
        Optional ellipsoid object providing ``.a`` and ``.f`` attributes.
    threads : int | None, optional
        Worker thread count (``>= 1``) for batched arrays; strict ``0-ULP`` ``1T == MT``.

    Returns
    -------
    tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]
        ``(lat, lon, s_geod, s_rhumb)`` with ``NaN`` for disjoint, collinear, or invalid entries.
    """
    _check_threads(threads)
    ell = _resolve_ellipsoid(a, f, ellipsoid)

    if (
        _is_scalar(lat_g)
        and _is_scalar(lon_g)
        and _is_scalar(azi_g)
        and _is_scalar(lat_r)
        and _is_scalar(lon_r)
        and _is_scalar(azi_r)
    ):
        return _solve_unbounded_core(
            float(lat_g),  # type: ignore[arg-type]
            float(lon_g),  # type: ignore[arg-type]
            float(azi_g),  # type: ignore[arg-type]
            float(lat_r),  # type: ignore[arg-type]
            float(lon_r),  # type: ignore[arg-type]
            float(azi_r),  # type: ignore[arg-type]
            ell,
        )

    bcast, is_all_scalar = _broadcast_n(lat_g, lon_g, azi_g, lat_r, lon_r, azi_r)
    lg_a, log_a, ag_a, lr_a, lor_a, ar_a = bcast
    if is_all_scalar:
        return _solve_unbounded_core(
            float(lg_a.item()),
            float(log_a.item()),
            float(ag_a.item()),
            float(lr_a.item()),
            float(lor_a.item()),
            float(ar_a.item()),
            ell,
        )

    shape = lg_a.shape
    n = lg_a.size
    out_lat = np.empty(n, dtype=np.float64)
    out_lon = np.empty(n, dtype=np.float64)
    out_sg = np.empty(n, dtype=np.float64)
    out_sr = np.empty(n, dtype=np.float64)
    if n == 0:
        return (
            out_lat.reshape(shape),
            out_lon.reshape(shape),
            out_sg.reshape(shape),
            out_sr.reshape(shape),
        )

    lg_f = np.ascontiguousarray(lg_a, dtype=np.float64).ravel()
    log_f = np.ascontiguousarray(log_a, dtype=np.float64).ravel()
    ag_f = np.ascontiguousarray(ag_a, dtype=np.float64).ravel()
    lr_f = np.ascontiguousarray(lr_a, dtype=np.float64).ravel()
    lor_f = np.ascontiguousarray(lor_a, dtype=np.float64).ravel()
    ar_f = np.ascontiguousarray(ar_a, dtype=np.float64).ravel()

    def _run_slice(bounds: tuple[int, int]) -> None:
        i0, i1 = bounds
        for i in range(i0, i1):
            la, lo, sg, sr = _solve_unbounded_core(
                float(lg_f[i]),
                float(log_f[i]),
                float(ag_f[i]),
                float(lr_f[i]),
                float(lor_f[i]),
                float(ar_f[i]),
                ell,
            )
            out_lat[i] = la
            out_lon[i] = lo
            out_sg[i] = sg
            out_sr[i] = sr

    ranges = _chunk_ranges(n, threads)
    if len(ranges) == 1:
        _run_slice(ranges[0])
    else:
        run_in_pool(_run_slice, ranges)

    return (
        out_lat.reshape(shape),
        out_lon.reshape(shape),
        out_sg.reshape(shape),
        out_sr.reshape(shape),
    )


@overload
def geodesic_rhumb_segment_intersect(
    lat_g1: ScalarInput,
    lon_g1: ScalarInput,
    lat_g2: ScalarInput,
    lon_g2: ScalarInput,
    lat_r1: ScalarInput,
    lon_r1: ScalarInput,
    lat_r2: ScalarInput,
    lon_r2: ScalarInput,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[float, float, float, float]: ...


@overload
def geodesic_rhumb_segment_intersect(
    lat_g1: ArrayInput,
    lon_g1: ArrayLike,
    lat_g2: ArrayLike,
    lon_g2: ArrayLike,
    lat_r1: ArrayLike,
    lon_r1: ArrayLike,
    lat_r2: ArrayLike,
    lon_r2: ArrayLike,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_rhumb_segment_intersect(
    lat_g1: ArrayLike,
    lon_g1: ArrayInput,
    lat_g2: ArrayLike,
    lon_g2: ArrayLike,
    lat_r1: ArrayLike,
    lon_r1: ArrayLike,
    lat_r2: ArrayLike,
    lon_r2: ArrayLike,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_rhumb_segment_intersect(
    lat_g1: ArrayLike,
    lon_g1: ArrayLike,
    lat_g2: ArrayInput,
    lon_g2: ArrayLike,
    lat_r1: ArrayLike,
    lon_r1: ArrayLike,
    lat_r2: ArrayLike,
    lon_r2: ArrayLike,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_rhumb_segment_intersect(
    lat_g1: ArrayLike,
    lon_g1: ArrayLike,
    lat_g2: ArrayLike,
    lon_g2: ArrayInput,
    lat_r1: ArrayLike,
    lon_r1: ArrayLike,
    lat_r2: ArrayLike,
    lon_r2: ArrayLike,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_rhumb_segment_intersect(
    lat_g1: ArrayLike,
    lon_g1: ArrayLike,
    lat_g2: ArrayLike,
    lon_g2: ArrayLike,
    lat_r1: ArrayInput,
    lon_r1: ArrayLike,
    lat_r2: ArrayLike,
    lon_r2: ArrayLike,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_rhumb_segment_intersect(
    lat_g1: ArrayLike,
    lon_g1: ArrayLike,
    lat_g2: ArrayLike,
    lon_g2: ArrayLike,
    lat_r1: ArrayLike,
    lon_r1: ArrayInput,
    lat_r2: ArrayLike,
    lon_r2: ArrayLike,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_rhumb_segment_intersect(
    lat_g1: ArrayLike,
    lon_g1: ArrayLike,
    lat_g2: ArrayLike,
    lon_g2: ArrayLike,
    lat_r1: ArrayLike,
    lon_r1: ArrayLike,
    lat_r2: ArrayInput,
    lon_r2: ArrayLike,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_rhumb_segment_intersect(
    lat_g1: ArrayLike,
    lon_g1: ArrayLike,
    lat_g2: ArrayLike,
    lon_g2: ArrayLike,
    lat_r1: ArrayLike,
    lon_r1: ArrayLike,
    lat_r2: ArrayLike,
    lon_r2: ArrayInput,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_rhumb_segment_intersect(
    lat_g1: ArrayLike,
    lon_g1: ArrayLike,
    lat_g2: ArrayLike,
    lon_g2: ArrayLike,
    lat_r1: ArrayLike,
    lon_r1: ArrayLike,
    lat_r2: ArrayLike,
    lon_r2: ArrayLike,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


def geodesic_rhumb_segment_intersect(
    lat_g1: ArrayLike,
    lon_g1: ArrayLike,
    lat_g2: ArrayLike,
    lon_g2: ArrayLike,
    lat_r1: ArrayLike,
    lon_r1: ArrayLike,
    lat_r2: ArrayLike,
    lon_r2: ArrayLike,
    *,
    a: float = WGS84_A,
    f: float = WGS84_F,
    ellipsoid: Any = None,
    threads: int | None = None,
) -> tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Solve scalar or NumPy-broadcasted finite geodesic-rhumb segment intersection (first hit).

    Returns ``(lat, lon, s_geod, s_rhumb)`` for the first intersection along the geodesic
    segment (smallest ``s_geod``), or ``NaN`` when disjoint, collinear, degenerate, or invalid.
    """
    _check_threads(threads)
    ell = _resolve_ellipsoid(a, f, ellipsoid)

    if (
        _is_scalar(lat_g1)
        and _is_scalar(lon_g1)
        and _is_scalar(lat_g2)
        and _is_scalar(lon_g2)
        and _is_scalar(lat_r1)
        and _is_scalar(lon_r1)
        and _is_scalar(lat_r2)
        and _is_scalar(lon_r2)
    ):
        hits = _solve_segment_core(
            float(lat_g1),  # type: ignore[arg-type]
            float(lon_g1),  # type: ignore[arg-type]
            float(lat_g2),  # type: ignore[arg-type]
            float(lon_g2),  # type: ignore[arg-type]
            float(lat_r1),  # type: ignore[arg-type]
            float(lon_r1),  # type: ignore[arg-type]
            float(lat_r2),  # type: ignore[arg-type]
            float(lon_r2),  # type: ignore[arg-type]
            ell,
        )
        if not hits:
            return _NAN, _NAN, _NAN, _NAN
        h = hits[0]
        return h.lat, h.lon, h.s_geod, h.s_rhumb

    bcast, is_all_scalar = _broadcast_n(
        lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2
    )
    lg1_a, log1_a, lg2_a, log2_a, lr1_a, lor1_a, lr2_a, lor2_a = bcast
    if is_all_scalar:
        hits = _solve_segment_core(
            float(lg1_a.item()),
            float(log1_a.item()),
            float(lg2_a.item()),
            float(log2_a.item()),
            float(lr1_a.item()),
            float(lor1_a.item()),
            float(lr2_a.item()),
            float(lor2_a.item()),
            ell,
        )
        if not hits:
            return _NAN, _NAN, _NAN, _NAN
        h = hits[0]
        return h.lat, h.lon, h.s_geod, h.s_rhumb

    shape = lg1_a.shape
    n = lg1_a.size
    out_lat = np.empty(n, dtype=np.float64)
    out_lon = np.empty(n, dtype=np.float64)
    out_sg = np.empty(n, dtype=np.float64)
    out_sr = np.empty(n, dtype=np.float64)
    if n == 0:
        return (
            out_lat.reshape(shape),
            out_lon.reshape(shape),
            out_sg.reshape(shape),
            out_sr.reshape(shape),
        )

    lg1_f = np.ascontiguousarray(lg1_a, dtype=np.float64).ravel()
    log1_f = np.ascontiguousarray(log1_a, dtype=np.float64).ravel()
    lg2_f = np.ascontiguousarray(lg2_a, dtype=np.float64).ravel()
    log2_f = np.ascontiguousarray(log2_a, dtype=np.float64).ravel()
    lr1_f = np.ascontiguousarray(lr1_a, dtype=np.float64).ravel()
    lor1_f = np.ascontiguousarray(lor1_a, dtype=np.float64).ravel()
    lr2_f = np.ascontiguousarray(lr2_a, dtype=np.float64).ravel()
    lor2_f = np.ascontiguousarray(lor2_a, dtype=np.float64).ravel()

    def _run_slice(bounds: tuple[int, int]) -> None:
        i0, i1 = bounds
        for i in range(i0, i1):
            hits = _solve_segment_core(
                float(lg1_f[i]),
                float(log1_f[i]),
                float(lg2_f[i]),
                float(log2_f[i]),
                float(lr1_f[i]),
                float(lor1_f[i]),
                float(lr2_f[i]),
                float(lor2_f[i]),
                ell,
            )
            if not hits:
                out_lat[i] = _NAN
                out_lon[i] = _NAN
                out_sg[i] = _NAN
                out_sr[i] = _NAN
            else:
                h = hits[0]
                out_lat[i] = h.lat
                out_lon[i] = h.lon
                out_sg[i] = h.s_geod
                out_sr[i] = h.s_rhumb

    ranges = _chunk_ranges(n, threads)
    if len(ranges) == 1:
        _run_slice(ranges[0])
    else:
        run_in_pool(_run_slice, ranges)

    return (
        out_lat.reshape(shape),
        out_lon.reshape(shape),
        out_sg.reshape(shape),
        out_sr.reshape(shape),
    )


def geodesic_rhumb_intersect_next_scalar(
    lat_g: float,
    lon_g: float,
    azi_g: float,
    lat_r: float,
    lon_r: float,
    azi_r: float,
    s_geod_min: float = 0.0,
    *,
    a: float = WGS84_A,
    f: float = WGS84_F,
    ellipsoid: Any = None,
) -> tuple[float, float, float, float]:
    """Find the first forward intersection (``s_geod >= s_geod_min``) of unbounded lines."""
    ell = _resolve_ellipsoid(a, f, ellipsoid)
    return _solve_next_core(
        float(lat_g),
        float(lon_g),
        float(azi_g),
        float(lat_r),
        float(lon_r),
        float(azi_r),
        float(s_geod_min),
        ell,
    )


def geodesic_rhumb_intersections_within_scalar(
    lat_g: float,
    lon_g: float,
    azi_g: float,
    lat_r: float,
    lon_r: float,
    azi_r: float,
    s_geod_max: float,
    *,
    s_geod_min: float = 0.0,
    s_rhumb_max: float | None = None,
    max_hits: int = 1024,
    a: float = WGS84_A,
    f: float = WGS84_F,
    ellipsoid: Any = None,
) -> list[GeodRhumbHit]:
    """Enumerate all intersections with ``s_geod in [s_geod_min, s_geod_max]``."""
    ell = _resolve_ellipsoid(a, f, ellipsoid)
    return _solve_within_core(
        float(lat_g),
        float(lon_g),
        float(azi_g),
        float(lat_r),
        float(lon_r),
        float(azi_r),
        float(s_geod_min),
        float(s_geod_max),
        None if s_rhumb_max is None else float(s_rhumb_max),
        int(max_hits),
        ell,
    )


@overload
def geodesic_rhumb_intersect_next(
    lat_g: ScalarInput,
    lon_g: ScalarInput,
    azi_g: ScalarInput,
    lat_r: ScalarInput,
    lon_r: ScalarInput,
    azi_r: ScalarInput,
    s_geod_min: ScalarInput = ...,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[float, float, float, float]: ...


@overload
def geodesic_rhumb_intersect_next(
    lat_g: ArrayInput,
    lon_g: ArrayLike,
    azi_g: ArrayLike,
    lat_r: ArrayLike,
    lon_r: ArrayLike,
    azi_r: ArrayLike,
    s_geod_min: ArrayLike = ...,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_rhumb_intersect_next(
    lat_g: ArrayLike,
    lon_g: ArrayInput,
    azi_g: ArrayLike,
    lat_r: ArrayLike,
    lon_r: ArrayLike,
    azi_r: ArrayLike,
    s_geod_min: ArrayLike = ...,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_rhumb_intersect_next(
    lat_g: ArrayLike,
    lon_g: ArrayLike,
    azi_g: ArrayInput,
    lat_r: ArrayLike,
    lon_r: ArrayLike,
    azi_r: ArrayLike,
    s_geod_min: ArrayLike = ...,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_rhumb_intersect_next(
    lat_g: ArrayLike,
    lon_g: ArrayLike,
    azi_g: ArrayLike,
    lat_r: ArrayInput,
    lon_r: ArrayLike,
    azi_r: ArrayLike,
    s_geod_min: ArrayLike = ...,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_rhumb_intersect_next(
    lat_g: ArrayLike,
    lon_g: ArrayLike,
    azi_g: ArrayLike,
    lat_r: ArrayLike,
    lon_r: ArrayInput,
    azi_r: ArrayLike,
    s_geod_min: ArrayLike = ...,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_rhumb_intersect_next(
    lat_g: ArrayLike,
    lon_g: ArrayLike,
    azi_g: ArrayLike,
    lat_r: ArrayLike,
    lon_r: ArrayLike,
    azi_r: ArrayInput,
    s_geod_min: ArrayLike = ...,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_rhumb_intersect_next(
    lat_g: ArrayLike,
    lon_g: ArrayLike,
    azi_g: ArrayLike,
    lat_r: ArrayLike,
    lon_r: ArrayLike,
    azi_r: ArrayLike,
    s_geod_min: ArrayInput,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_rhumb_intersect_next(
    lat_g: ArrayLike,
    lon_g: ArrayLike,
    azi_g: ArrayLike,
    lat_r: ArrayLike,
    lon_r: ArrayLike,
    azi_r: ArrayLike,
    s_geod_min: ArrayLike = ...,
    *,
    a: float = ...,
    f: float = ...,
    ellipsoid: Any = ...,
    threads: int | None = ...,
) -> tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


def geodesic_rhumb_intersect_next(
    lat_g: ArrayLike,
    lon_g: ArrayLike,
    azi_g: ArrayLike,
    lat_r: ArrayLike,
    lon_r: ArrayLike,
    azi_r: ArrayLike,
    s_geod_min: ArrayLike = 0.0,
    *,
    a: float = WGS84_A,
    f: float = WGS84_F,
    ellipsoid: Any = None,
    threads: int | None = None,
) -> tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Solve scalar or NumPy-broadcasted next forward geodesic-rhumb intersection."""
    _check_threads(threads)
    ell = _resolve_ellipsoid(a, f, ellipsoid)

    if (
        _is_scalar(lat_g)
        and _is_scalar(lon_g)
        and _is_scalar(azi_g)
        and _is_scalar(lat_r)
        and _is_scalar(lon_r)
        and _is_scalar(azi_r)
        and _is_scalar(s_geod_min)
    ):
        return _solve_next_core(
            float(lat_g),  # type: ignore[arg-type]
            float(lon_g),  # type: ignore[arg-type]
            float(azi_g),  # type: ignore[arg-type]
            float(lat_r),  # type: ignore[arg-type]
            float(lon_r),  # type: ignore[arg-type]
            float(azi_r),  # type: ignore[arg-type]
            float(s_geod_min),  # type: ignore[arg-type]
            ell,
        )

    bcast, is_all_scalar = _broadcast_n(lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_min)
    lg_a, log_a, ag_a, lr_a, lor_a, ar_a, smin_a = bcast
    if is_all_scalar:
        return _solve_next_core(
            float(lg_a.item()),
            float(log_a.item()),
            float(ag_a.item()),
            float(lr_a.item()),
            float(lor_a.item()),
            float(ar_a.item()),
            float(smin_a.item()),
            ell,
        )

    shape = lg_a.shape
    n = lg_a.size
    out_lat = np.empty(n, dtype=np.float64)
    out_lon = np.empty(n, dtype=np.float64)
    out_sg = np.empty(n, dtype=np.float64)
    out_sr = np.empty(n, dtype=np.float64)
    if n == 0:
        return (
            out_lat.reshape(shape),
            out_lon.reshape(shape),
            out_sg.reshape(shape),
            out_sr.reshape(shape),
        )

    lg_f = np.ascontiguousarray(lg_a, dtype=np.float64).ravel()
    log_f = np.ascontiguousarray(log_a, dtype=np.float64).ravel()
    ag_f = np.ascontiguousarray(ag_a, dtype=np.float64).ravel()
    lr_f = np.ascontiguousarray(lr_a, dtype=np.float64).ravel()
    lor_f = np.ascontiguousarray(lor_a, dtype=np.float64).ravel()
    ar_f = np.ascontiguousarray(ar_a, dtype=np.float64).ravel()
    sm_f = np.ascontiguousarray(smin_a, dtype=np.float64).ravel()

    def _run_slice(bounds: tuple[int, int]) -> None:
        i0, i1 = bounds
        for i in range(i0, i1):
            la, lo, sg, sr = _solve_next_core(
                float(lg_f[i]),
                float(log_f[i]),
                float(ag_f[i]),
                float(lr_f[i]),
                float(lor_f[i]),
                float(ar_f[i]),
                float(sm_f[i]),
                ell,
            )
            out_lat[i] = la
            out_lon[i] = lo
            out_sg[i] = sg
            out_sr[i] = sr

    ranges = _chunk_ranges(n, threads)
    if len(ranges) == 1:
        _run_slice(ranges[0])
    else:
        run_in_pool(_run_slice, ranges)

    return (
        out_lat.reshape(shape),
        out_lon.reshape(shape),
        out_sg.reshape(shape),
        out_sr.reshape(shape),
    )


__all__ = [
    "GeodRhumbHit",
    "geodesic_rhumb_intersect",
    "geodesic_rhumb_intersect_next",
    "geodesic_rhumb_intersect_next_scalar",
    "geodesic_rhumb_intersect_scalar",
    "geodesic_rhumb_intersections_within_scalar",
    "geodesic_rhumb_segment_intersect",
    "geodesic_rhumb_segment_intersect_scalar",
    "geodesic_rhumb_segment_intersections",
    "geodesic_rhumb_segment_intersections_scalar",
]
