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
_DEDUP_TOL_M: float = 1e-5
_SPECIAL_GEOD_TOL: float = 1e-15
_UNBOUNDED_SIG_BOUND: float = _PI + 0.15
_MAX_SHEET_K: float = 4.5e15
_TWO_PI_HI: float = _TAU
_TWO_PI_LO: float = 2.4492935982947064e-16
_MAX_FINITE_PSI: float = 40.0
_MAX_SEGMENT_HITS: int = 6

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
        return _make_ellipsoid(float(ellipsoid.a), float(ellipsoid.f))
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
    if abs(c_r) >= abs(s_r):
        return (ell.rq * mu12) / c_r
    if abs(phi12) < 1e-12 or psi12 == 0.0 or not _isfinite(psi12):
        r_mid = 0.5 * (_parallel_radius_sc(y_r, x_r, ell) + _parallel_radius_sc(y2, x2, ell))
        return (r_mid * dlam) / s_r
    return ell.rq * (mu12 / psi12) * (dlam / s_r)


def _to_sheet_int(x: float) -> int | None:
    if _isfinite(x) and abs(x) <= _MAX_SHEET_K:
        return round(x)
    return None


def _residual_limit(s_g: float, s_r: float) -> float:
    return max(_INTERSECT_RESIDUAL_MAX_M, _SCALE_RESIDUAL_FACTOR * (abs(s_g) + abs(s_r)))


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
    s12s = _sin(sig12)
    c12s = _cos(sig12)
    ssig2 = line.ssig1 * c12s + line.csig1 * s12s
    csig2 = line.csig1 * c12s - line.ssig1 * s12s
    b12_ref = _sin_cos_series_sin6(ssig2, csig2, line.c1a)
    serr = (1.0 + line.a1m1) * (sig12 + (b12_ref - line.b11)) - s12 / line.b
    sig12 -= serr / _sqrt(1.0 + line.k2 * ssig2 * ssig2)
    return sig12


# ---------------------------------------------------------------------------
# Candidate Collector (Unbounded Best-Cost vs Finite Segment Multi-Hit)
# ---------------------------------------------------------------------------


class _Collector:
    __slots__ = ("best", "best_cost", "hits", "is_segment", "len_g", "len_r", "res")

    def __init__(self, *, is_segment: bool, len_g: float = 0.0, len_r: float = 0.0) -> None:
        self.is_segment = is_segment
        self.len_g = len_g
        self.len_r = len_r
        self.best_cost: float = _INF
        self.best: GeodRhumbHit | None = None
        self.hits: list[GeodRhumbHit] = []
        self.res: list[float] = []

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

        if self.is_segment and (
            s_g < -10.0 * _SEG_TOL_M - 1.0
            or s_g > self.len_g + 10.0 * _SEG_TOL_M + 1.0
            or s_r < -10.0 * _SEG_TOL_M - 1.0
            or s_r > self.len_r + 10.0 * _SEG_TOL_M + 1.0
        ):
            return

        gla, glo, gaz = geodesic_line_pos_scalar_math(s_g, line_g.state)
        rla, rlo = _rhumb_direct_ell_scalar(lat_r, lon_r, azi_r, s_r, ell)
        if not (_isfinite(gla) and _isfinite(glo) and _isfinite(rla) and _isfinite(rlo)):
            return

        inv0 = _gen_inverse_scalar(ell.geod, gla, glo, rla, rlo, OUT_DISTANCE | OUT_AZIMUTH)
        d_res = inv0.s12
        if not _isfinite(d_res):
            return
        a12 = _azi_to_dromic(inv0.azi1)
        a2f = _azi_to_dromic(inv0.azi2)

        # Direct 2-D tangent-plane polish on transverse crossings.
        # For extreme flattening (|f| > 0.005), skip polish when already within 50 nanometers
        # so the exact closed-form Mercator root is not pulled toward order-6 C_CHI_MU truncation.
        polish_floor = 50e-9 if abs(ell.f) > 0.005 else 1e-10
        if allow_polish and d_res > polish_floor and abs(gla) < 89.999999 and abs(rla) < 89.999999:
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
            return

        hit_lat = rla if abs(rla) == 90.0 else _canon_zero(gla)
        hit_lon = wrap_lon180_scalar(glo)

        if not self.is_segment:
            cost = abs(s_g) + abs(s_r)
            if cost < self.best_cost:
                self.best_cost = cost
                self.best = GeodRhumbHit(hit_lat, hit_lon, _canon_zero(s_g), _canon_zero(s_r))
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

    def finish_segment(self) -> list[GeodRhumbHit]:
        self.hits.sort(key=lambda h: h.s_geod)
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

    if collector.is_segment:
        circ = _TAU * ell.a
        for shift in (0.0, circ, -circ):
            cand = s_g0 + shift
            if -_SEG_TOL_M <= cand <= collector.len_g + _SEG_TOL_M:
                collector.try_record(line_g, lat_r, lon_r, azi_r, cand, s_r, False, ell)
    else:
        collector.try_record(line_g, lat_r, lon_r, azi_r, s_g0, s_r, False, ell)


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
    if collector.is_segment:
        for j in (-1, 0, 1):
            s_g = dir_sign * (u_base + full_m * float(j) - u0)
            collector.try_record(line_g, lat_r, lon_r, azi_r, s_g, s_r, allow_polish, ell)
    else:
        j0 = round((u0 - u_base) / full_m)
        for dj in (-1, 0, 1):
            s_g = dir_sign * (u_base + full_m * float(j0 + dj) - u0)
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
    cot_r = c_r_unit / s_r_unit

    psi_g1_opt: float | None = None
    if abs(line_g.lat1) < 90.0:
        yg1, xg1 = _sincosd_lat_scalar(line_g.lat1)
        psig1 = _psi_exact_from_sc(yg1, xg1, ell)
        if _isfinite(psig1):
            psi_g1_opt = psig1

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
            if psi_g1_opt is not None:
                kg = _to_sheet_int(((psi_g1_opt - psi_r) / cot_r - dlam0) / _TAU)
                if kg is not None:
                    for dk in range(-4, 5):
                        kv = kg + dk
                        if kv not in seen:
                            seen.add(kv)
                            ks.append(kv)

        for k in ks:
            kf = float(k)
            dlam_k = dlam0 + _TWO_PI_HI * kf + _TWO_PI_LO * kf
            psi_k = psi_r + cot_r * dlam_k
            geod_k = _psi_to_geodetic(psi_k, ell)
            if geod_k is None:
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
        kf = float(k)
        dlam = (ev.lam_g - self.lam_r0) - _TWO_PI_HI * kf - _TWO_PI_LO * kf
        if self.s_r == 0.0:
            f_val = self.c_r * dlam
        elif self.c_r == 0.0:
            f_val = -self.s_r * self._psi_diff(ev)
        else:
            f_val = self.c_r * dlam - self.s_r * self._psi_diff(ev)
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
        dlam = (ev.lam_g - self.lam_r0) - _TWO_PI_HI * kf - _TWO_PI_LO * kf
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
                return 0.5 * (lo + hi), ev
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
        kf = float(k)
        shift = self.c_r * (_TWO_PI_HI * kf) + self.c_r * (_TWO_PI_LO * kf)
        f_lo = f0_lo - shift
        f_hi = f0_hi - shift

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

    def solve_interval(self, sig_lo: float, sig_hi: float, collector: _Collector) -> None:
        sig1 = _atan2(self.line_g.ssig1, self.line_g.csig1)
        knots: list[float] = [sig_lo, sig_hi]

        denom = self.line_g.calp0 * self.s_r
        if abs(denom) > 0.0:
            q = (self.line_g.salp0 * self.c_r) / denom
            if abs(q) <= 1.0:
                theta_c = _acos(q)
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
    collector = _Collector(is_segment=False)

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
    ctx.solve_interval(-_UNBOUNDED_SIG_BOUND, _UNBOUNDED_SIG_BOUND, collector)
    return collector.finish_unbounded()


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


def _chunk_ranges(n: int, threads: int | None) -> list[tuple[int, int]]:
    if threads is None or int(threads) <= 1 or n < _THREAD_CHUNK * 2:
        return [(0, n)]
    workers = min(int(threads), 16, n // _THREAD_CHUNK)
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


__all__ = [
    "GeodRhumbHit",
    "geodesic_rhumb_intersect",
    "geodesic_rhumb_intersect_scalar",
    "geodesic_rhumb_segment_intersect",
    "geodesic_rhumb_segment_intersect_scalar",
    "geodesic_rhumb_segment_intersections",
    "geodesic_rhumb_segment_intersections_scalar",
]
