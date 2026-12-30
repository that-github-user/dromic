"""Pure-Python / NumPy ellipsoidal loxodrome-orthodrome (rhumb-geodesic) intersection solvers.

1-to-1 mathematical mirror of ``dromic-core/src/geometry/rhumb_geodesic.rs`` with zero hard
dependency on ``pyproj`` (pure stdlib ``math`` + ``numpy`` + ``dromic._geodesic_numpy``).

Crossings follow from fixed samples of the geodesic as quotients of two sums
(:mod:`dromic._crossing_samples`), without Newton steps or any other root iteration. The sheet of
the nearest crossing follows from the First-Integer Rule on pieces of the geodesic on which the
sheet coordinate and the cost are monotone. The geodesic between the end points of a segment needs
no iteration, either (:mod:`dromic._inverse_samples`), for flattenings from 0 to 1/290.
Karney's method, which uses Newton steps, solves this inverse problem for the other flattenings.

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
    C_PHI_MU,
    C_PHI_MU_EXACT,
    WGS84_A,
    WGS84_E2,
    WGS84_F,
    WGS84_RQ,
    _eval_horner_n,
)
from dromic._crossing_samples import (
    Arc as _Arc,
)
from dromic._crossing_samples import (
    Crossing as _Crossing,
)
from dromic._crossing_samples import (
    CrossingSamples as _CrossingSamples,
)
from dromic._crossing_samples import (
    isometric_series as _isometric_series,
)
from dromic._crossing_samples import (
    parity as _parity,
)
from dromic._geodesic_numpy import (
    WGS84_GEOD_PARAMS,
    GeodesicEllipsoidParams,
    _c1f,
    _norm2,
    _sin_cos_series_sin5,
    _sin_cos_series_sin6,
    geodesic_line_pos_scalar_math,
    make_geodesic_ellipsoid_params,
    pack_geodesic_line_from_inverse_numpy,
    pack_geodesic_line_from_sincos_numpy,
    pack_geodesic_line_numpy,
)
from dromic._inverse_samples import inverse_samples, inverse_series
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
# A forward query finds crossings that lie up to this distance before its lower bound, and two
# crossings closer than the second distance count as one place
_NEXT_BOUND_TOL_M: float = 3e-8
_NEXT_TIE_TOL_M: float = 1e-9
_DEDUP_TOL_M: float = 1e-5
_SPECIAL_GEOD_TOL: float = 1e-15
_MAX_SHEET_K: float = 4.5e15
_MAX_SHEET_K_INT: int = 4_500_000_000_000_000
_TWO_PI_HI: float = _TAU
_TWO_PI_LO: float = 2.4492935982947064e-16
_PI_LO: float = 0.5 * _TWO_PI_LO
_MAX_PIECES: int = 4096
_MAX_QUARTERS: int = 65_536
# Distance (rad) beyond the ends of an ordered query within which a contact still counts
_ARC_MARGIN: float = 1e-11
# Bound of the rounding error of an arc from the start of the geodesic, relative to 1 + |arc|
_ARC_ROUNDING: float = 1e-15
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

# Conformal to geodetic latitude, phi - chi = sum_k C_k(n) sin(2 k chi), to order n^8. The first six
# orders are those of C_PHI_CHI_EXACT; the last two reduce the error at |f| = 0.01 from 1.7e-14 to
# 4e-18 rad.
C_PHI_CHI_8: tuple[tuple[float, ...], ...] = (
    (2, -2 / 3, -2, 116 / 45, 26 / 45, -2854 / 675, 16822 / 4725, 189416 / 99225),
    (7 / 3, -8 / 5, -227 / 45, 2704 / 315, 2323 / 945, -31256 / 1575, 141514 / 8505),
    (56 / 15, -136 / 35, -1262 / 105, 73814 / 2835, 98738 / 14175, -2363828 / 31185),
    (4279 / 630, -332 / 35, -399572 / 14175, 11763988 / 155925, 14416399 / 935550),
    (4174 / 315, -144838 / 6237, -2046082 / 31185, 258316372 / 1216215),
    (601676 / 22275, -115444544 / 2027025, -2155215124 / 14189175),
    (38341552 / 675675, -170079376 / 1216215),
    (1383243703 / 11351340,),
)


def _phi_chi_series(f: float) -> tuple[float, ...]:
    n = f / (2.0 - f)
    out = []
    power = n
    for row in C_PHI_CHI_8:
        acc = 0.0
        for c in reversed(row):
            acc = acc * n + c
        out.append(acc * power)
        power *= n
    return tuple(out)


class _RhumbGeodEllipsoid(NamedTuple):
    a: float
    f: float
    e2: float
    rq: float
    is_sphere: bool
    c_mu_phi: _Coeff6
    c_chi_phi: _Coeff6
    c_phi_chi: tuple[float, ...]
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
    c_phi_chi=_phi_chi_series(float(WGS84_F)),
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
            c_phi_chi=(0.0,) * 8,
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
        c_phi_chi=_phi_chi_series(f_f),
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
        # Explicit series of order n^8 in the conformal latitude
        u = 2.0 * (xc - yc) * (xc + yc)
        b1, b2 = 0.0, 0.0
        for c in reversed(ell.c_phi_chi):
            b1, b2 = u * b1 - b2 + c, b1
        d = 2.0 * xc * yc * b1
        sd, cd = _sin(d), _cos(d)
        yp, xp = yc * cd + xc * sd, max(xc * cd - yc * sd, 0.0)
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
    return _s_rhumb_from_diffs(y_r, x_r, s_r, c_r, y2, x2, dlam, phi12, mu12, psi12, ell)


def _s_rhumb_from_diffs(
    y_r: float,
    x_r: float,
    s_r: float,
    c_r: float,
    y2: float,
    x2: float,
    dlam: float,
    phi12: float,
    mu12: float,
    psi12: float,
    ell: _RhumbGeodEllipsoid,
) -> float:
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


def _surface_gap(
    lat1: float, lon1: float, lat2: float, lon2: float, ell: _RhumbGeodEllipsoid
) -> float:
    """Distance (m) between two points that nearly coincide, from the radii of curvature."""
    y, x = _sincosd_lat_scalar(lat1)
    w2 = 1.0 - ell.e2 * y * y
    normal = ell.a / _sqrt(w2)
    north = normal * (1.0 - ell.e2) / w2 * ((lat2 - lat1) * _DEG2RAD)
    east = normal * x * (_ang_diff_deg(lon1, lon2) * _DEG2RAD)
    return _hypot(north, east)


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


def _s_geod_from_sig12(line: _GeodLine, sig12: float, ssig2: float, csig2: float) -> float:
    if line.is_sphere:
        return line.a * sig12
    b12 = _sin_cos_series_sin6(ssig2, csig2, line.c1a)
    return line.b * (1.0 + line.a1m1) * (sig12 + (b12 - line.b11))


def _sig12_from_s_geod(line: _GeodLine, s12: float) -> float:
    """Arc of a geodesic length by Karney's reverted series (error below 1e-16 rad)."""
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
    return tau12 - (b12 - line.b11)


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
        "s_geod_max",
        "s_geod_min",
        "s_rhumb_max",
        "shared",
        "start",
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
        # Exactly shared end points of two segments, or a common start of two lines: auxiliary arc
        # from the start, and longitude
        self.shared: list[tuple[float, float]] = []
        # The common start of an enumeration, which `hits` does not contain before the end
        self.start: GeodRhumbHit | None = None

    def is_within_full(self) -> bool:
        return self.mode == "within" and len(self.hits) >= self.max_hits

    def is_complete(self) -> bool:
        """Whether no crossing further along the geodesic can matter (ascending order)."""
        return (self.mode == "next" and self.best is not None) or self.is_within_full()

    def accepts_s_geod(self, s_g: float) -> bool:
        """Range test on ``s_geod`` alone."""
        if self.mode == "unbounded":
            return True
        if self.mode == "segment":
            return -_SEG_TOL_M <= s_g <= self.len_g + _SEG_TOL_M
        if self.mode == "next":
            return s_g >= self.s_geod_min - _NEXT_BOUND_TOL_M
        return self.s_geod_min - _SEG_TOL_M <= s_g <= self.s_geod_max + _SEG_TOL_M

    def record_shared_ends(
        self,
        geod: tuple[tuple[float, float], tuple[float, float]],
        rhumb: tuple[tuple[float, float], tuple[float, float]],
        arc: float,
    ) -> None:
        """Records the end points ``(latitude, longitude)`` that two segments share exactly.

        ``arc`` is the auxiliary arc between the ends of the geodesic.
        """
        for g, s_g, sig12 in ((geod[0], 0.0, 0.0), (geod[1], self.len_g, arc)):
            for r, s_r in ((rhumb[0], 0.0), (rhumb[1], self.len_r)):
                if g[0] == r[0] and _ang_diff_deg(g[1], r[1]) == 0.0 and len(self.shared) < 2:
                    lon = wrap_lon180_scalar(g[1])
                    self.hits.append(GeodRhumbHit(_canon_zero(g[0]), lon, s_g, s_r))
                    self.shared.append((sig12, lon))

    def record_start(self, geod: tuple[float, float], rhumb: tuple[float, float]) -> None:
        """Records a common start ``(latitude, longitude)`` of two lines for an enumeration.

        It is a crossing with the lengths 0 and takes the place of the computed crossing on the same
        branch. At a small angle between the curves rounding errors could place that one far outside
        of the range.
        """
        common = geod[0] == rhumb[0] and _ang_diff_deg(geod[1], rhumb[1]) == 0.0
        if common and self.accepts_s_geod(0.0):
            lon = wrap_lon180_scalar(geod[1])
            s_g = _canon_zero(min(max(0.0, self.s_geod_min), self.s_geod_max))
            self.start = GeodRhumbHit(_canon_zero(geod[0]), lon, s_g, 0.0)
            self.shared.append((0.0, lon))

    def record_direct(
        self,
        line_g: _GeodLine,
        lat_r: float,
        lon_r: float,
        azi_r: float,
        s_g: float,
        s_r: float,
        ell: _RhumbGeodEllipsoid,
    ) -> None:
        """Evaluates both curves with the direct solvers and records the point if they agree.

        Used for the closed forms of meridian and equatorial geodesics.
        """
        if not (_isfinite(s_g) and _isfinite(s_r) and self.accepts_s_geod(s_g)):
            return
        gla, glo, _ = geodesic_line_pos_scalar_math(s_g, line_g.state)
        rla, rlo = _rhumb_direct_ell_scalar(lat_r, lon_r, azi_r, s_r, ell)
        if abs(rla) == 90.0 and not _isfinite(rlo):
            # At an exact pole (+-90 deg), longitude is indeterminate and all meridians coincide.
            rlo = glo
        if not (_isfinite(gla) and _isfinite(glo) and _isfinite(rla) and _isfinite(rlo)):
            return
        if _surface_gap(gla, glo, rla, rlo, ell) > _residual_limit(s_g, s_r):
            # On very long loxodromes one rounding of s_rhumb moves the end point; the perpendicular
            # residual does not depend on it.
            d_perp = _perp_rhumb_residual_m(gla, glo, lat_r, lon_r, azi_r, s_r, ell)
            if d_perp is None or d_perp > _INTERSECT_RESIDUAL_MAX_M:
                return
        lat = rla if abs(rla) == 90.0 else _canon_zero(gla)
        self.push(GeodRhumbHit(lat, wrap_lon180_scalar(glo), _canon_zero(s_g), _canon_zero(s_r)))

    def _repeats(self, hit: GeodRhumbHit) -> bool:
        """Whether the hit coincides with a recorded one within the deduplication distance."""
        if (
            self.start is not None
            and abs(self.start.s_geod - hit.s_geod) <= _DEDUP_TOL_M
            and abs(self.start.s_rhumb - hit.s_rhumb) <= _DEDUP_TOL_M
        ):
            return True
        for h in reversed(self.hits):
            if abs(h.s_geod - hit.s_geod) > _DEDUP_TOL_M:
                if self.mode == "within":
                    return False  # these hits are in ascending order along the geodesic
            elif abs(h.s_rhumb - hit.s_rhumb) <= _DEDUP_TOL_M:
                return True
        return False

    def push(self, hit: GeodRhumbHit) -> None:
        """Enforces the bounds of the query on a verified crossing and records it."""
        s_g, s_r = hit.s_geod, hit.s_rhumb
        if not self.accepts_s_geod(s_g):
            return
        if self.mode == "unbounded":
            cost = abs(s_g) + abs(s_r)
            if cost < self.best_cost:
                self.best_cost = cost
                self.best = hit
            return
        if self.mode == "next":
            sg_c = _canon_zero(max(s_g, self.s_geod_min))
            if self.best is None:
                prefer = True
            elif abs(sg_c - self.best_sg) <= _NEXT_TIE_TOL_M:
                prefer = abs(s_r) < abs(self.best.s_rhumb)
            else:
                prefer = sg_c < self.best_sg
            if prefer:
                self.best_sg = sg_c
                self.best = hit._replace(s_geod=sg_c)
            return
        if self.mode == "within":
            if self.s_rhumb_max is not None and abs(s_r) > self.s_rhumb_max + _SEG_TOL_M:
                return
            hit = hit._replace(s_geod=_canon_zero(min(max(s_g, self.s_geod_min), self.s_geod_max)))
            if not self.is_within_full() and not self._repeats(hit):
                self.hits.append(hit)
            return
        if not (-_SEG_TOL_M <= s_r <= self.len_r + _SEG_TOL_M):
            return
        hit = hit._replace(
            s_geod=_canon_zero(min(max(s_g, 0.0), self.len_g)),
            s_rhumb=_canon_zero(min(max(s_r, 0.0), self.len_r)),
        )
        if len(self.hits) < _MAX_SEGMENT_HITS and not self._repeats(hit):
            self.hits.append(hit)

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
        if self.start is not None:
            self.hits.append(self.start)
        self.hits.sort(key=lambda h: (h.s_geod, abs(h.s_rhumb)))
        # Without space for all hits the last one is left out
        return self.hits[: self.max_hits]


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

    # The loxodrome crosses the equator only once
    if collector.shared:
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
                collector.record_direct(line_g, lat_r, lon_r, azi_r, cand, s_r, ell)
    elif collector.mode == "unbounded":
        collector.record_direct(line_g, lat_r, lon_r, azi_r, s_g0, s_r, ell)
    elif collector.mode == "next":
        m0 = int(_ceil((collector.s_geod_min - _NEXT_BOUND_TOL_M - s_g0) / circ))
        for dm in (-1, 0, 1):
            cand = s_g0 + circ * float(m0 + dm)
            collector.record_direct(line_g, lat_r, lon_r, azi_r, cand, s_r, ell)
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
                collector.record_direct(line_g, lat_r, lon_r, azi_r, cand, s_r, ell)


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


def _record_meridian_places(
    line_g: _GeodLine,
    u0: float,
    dir_sign: float,
    places: list[tuple[float, float]],
    quarter_m: float,
    lat_r: float,
    lon_r: float,
    azi_r: float,
    ell: _RhumbGeodEllipsoid,
    collector: _Collector,
) -> None:
    """Records the crossings of a meridian geodesic at ``places``.

    A place is given by its distance from the equator along the meridian and by the length of the
    loxodrome up to there. The geodesic passes it once in every revolution.
    """
    full_m = 4.0 * quarter_m
    step = dir_sign * full_m
    if collector.mode == "within":
        # Lengths at the last pass before the range, in the order of the geodesic, so that the first
        # crossings remain if there is no space for all of them
        passes = []
        for u, s_r in places:
            if collector.s_rhumb_max is None or abs(s_r) <= collector.s_rhumb_max + _SEG_TOL_M:
                s_g0 = dir_sign * (u - u0)
                turns = (collector.s_geod_min - _SEG_TOL_M - s_g0) / step
                first = float(_floor(turns) if step > 0.0 else _ceil(turns))
                passes.append((s_g0 + step * first, s_g0, first, s_r))
        passes.sort()
        later = 0.0
        while passes:
            for _, s_g0, first, s_r in passes:
                s_g = s_g0 + step * (first + later)
                ahead = s_g <= collector.s_geod_max + _SEG_TOL_M and s_g + full_m > s_g
                if not ahead or collector.is_within_full():
                    return
                collector.record_direct(line_g, lat_r, lon_r, azi_r, s_g, s_r, ell)
            later += dir_sign
        return
    for u, s_r in places:
        if collector.mode == "segment":
            lengths = [dir_sign * (u + full_m * float(j) - u0) for j in (-1, 0, 1)]
        elif collector.mode == "unbounded":
            j0 = round((u0 - u) / full_m)
            lengths = [dir_sign * (u + full_m * float(j0 + dj) - u0) for dj in (-1, 0, 1)]
        else:
            s_g0 = dir_sign * (u - u0)
            turns = (collector.s_geod_min - _NEXT_BOUND_TOL_M - s_g0) / step
            j0 = int(_ceil(turns) if step > 0.0 else _floor(turns))
            lengths = [s_g0 + step * float(j0 + dj) for dj in (-1, 0, 1)]
        for s_g in lengths:
            collector.record_direct(line_g, lat_r, lon_r, azi_r, s_g, s_r, ell)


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
        poles = [(u_p, c_r_unit * (u_p - u_r)) for u_p in (quarter_m, -quarter_m)]
        _record_meridian_places(
            line_g, u0, dir_sign, poles, quarter_m, lat_r, lon_r, azi_r, ell, collector
        )
        return

    # D2: Non-meridional rhumb anchored at a pole
    if abs(lat_r) == 90.0:
        pole = [(quarter_m if lat_r > 0.0 else -quarter_m, 0.0)]
        _record_meridian_places(
            line_g, u0, dir_sign, pole, quarter_m, lat_r, lon_r, azi_r, ell, collector
        )
        return

    y_r, x_r = _sincosd_lat_scalar(lat_r)

    # D3: Parallel rhumb
    if c_r_unit == 0.0:
        r_par = _parallel_radius_sc(y_r, x_r, ell)
        circ_par = _TAU * r_par
        u_lat = ell.rq * _mu_rad_from_lat(lat_r, ell)
        shifts = (0.0, circ_par, -circ_par) if collector.is_segment else (0.0,)
        places = [
            (u, s_r_unit * r_par * (_ang_diff_deg(lon_r, lon_m) * _DEG2RAD) + shift)
            for lon_m, u in ((lon_fwd, u_lat), (lon_anti, 2.0 * quarter_m - u_lat))
            for shift in shifts
        ]
        _record_meridian_places(
            line_g, u0, dir_sign, places, quarter_m, lat_r, lon_r, azi_r, ell, collector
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
                            collector.record_direct(line_g, lat_r, lon_r, azi_r, s_g_p, s_r_p, ell)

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
                                        collector.record_direct(
                                            line_g, lat_r, lon_r, azi_r, s_g, s_r, ell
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
                            collector.record_direct(line_g, lat_r, lon_r, azi_r, s_g_p, s_r_p, ell)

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
        # The loxodrome of a segment crosses a half meridian only once
        if any(abs(_ang_diff_deg(lon, lon_m)) < 90.0 for _, lon in collector.shared):
            continue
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
                        _record_meridian_places(
                            line_g,
                            u0,
                            dir_sign,
                            [(u_p, (u_p - u_r) / c_r_unit)],
                            quarter_m,
                            lat_r,
                            lon_r,
                            azi_r,
                            ell,
                            collector,
                        )
                continue
            lat_k, yk, xk = geod_k
            s_r = _compute_s_rhumb_well_conditioned(
                y_r, x_r, c2_r, xy_r, s_r_unit, c_r_unit, yk, xk, dlam_k, ell
            )
            u_lat = ell.rq * _mu_rad_from_lat(lat_k, ell)
            place = [((2.0 * quarter_m - u_lat) if is_anti else u_lat, s_r)]
            _record_meridian_places(
                line_g, u0, dir_sign, place, quarter_m, lat_r, lon_r, azi_r, ell, collector
            )


# ---------------------------------------------------------------------------
# General Case: Oblique Geodesic (Clairaut + Mercator)
# ---------------------------------------------------------------------------


class _CrossingPair:
    """An oblique geodesic and a loxodrome that is not a parallel.

    The pair is reflected so that the geodesic runs eastward and starts on a northward half
    revolution, and the arc is counted from the node next to its start.
    """

    __slots__ = (
        "_a1",
        "_costs",
        "_ell",
        "_line",
        "_s_r",
        "a3",
        "c0",
        "c3",
        "c_r",
        "critical",
        "east",
        "iso",
        "k_start",
        "lam0",
        "level",
        "m_per_mu",
        "mu0",
        "north",
        "psi0",
        "s0",
        "s_half",
        "start",
        "tan",
        "vertex",
        "x_r",
        "y_r",
    )

    def __init__(
        self,
        line_g: _GeodLine,
        lat_g: float,
        lat_r: float,
        lon_r: float,
        s_r: float,
        c_r: float,
        ell: _RhumbGeodEllipsoid,
        costs: bool,
    ) -> None:
        self._line, self._ell, self._s_r, self.c_r = line_g, ell, s_r, c_r
        # Whether arcs need the lengths of both curves, which only the nearest crossing requires
        self._costs = costs
        self.east = 1.0 if line_g.salp0 >= 0.0 else -1.0
        self.north = 1.0 if line_g.csig1 >= 0.0 else -1.0
        s0, c0 = abs(line_g.salp0), line_g.calp0
        self.s0, self.c0 = s0, c0
        self.a3 = 0.0 if line_g.is_sphere else self.east * line_g.a3c
        self.c3: _Coeff5 = (0.0, 0.0, 0.0, 0.0, 0.0) if line_g.is_sphere else line_g.c3a
        self.iso = _isometric_series(ell.e2)
        self._a1 = line_g.a if line_g.is_sphere else line_g.b * (1.0 + line_g.a1m1)
        self.s_half = self._a1 * _PI
        self.y_r, self.x_r = _sincosd_lat_scalar(lat_r)
        self.tan = self.east * self.north * (s_r / c_r)
        self.lam0 = self.east * _ang_diff_deg(line_g.lon1, lon_r) * _DEG2RAD
        self.mu0 = self.north * _mu_rad_from_lat(lat_r, ell)
        self.m_per_mu = ell.rq / abs(c_r)
        self.start = self.arc(self.north * line_g.ssig1, abs(line_g.csig1))
        self.vertex = self.arc(1.0, 0.0)

        # Isometric latitude of the start of the loxodrome; a meridian needs none
        self.psi0 = 0.0
        dpsi = 0.0
        if s_r != 0.0:
            self.psi0 = self.north * _psi_exact_from_sc(self.y_r, self.x_r, ell)
            y_g, x_g = _sincosd_lat_scalar(lat_g)
            phi12 = _atan2(y_g * self.x_r - x_g * self.y_r, x_g * self.x_r + y_g * self.y_r)
            dpsi = self.north * _psi_diff_exact_from_sc(self.y_r, self.x_r, y_g, x_g, phi12, ell)
        self.k_start = -(self.lam0 + self.tan * dpsi) / _TAU

        # cos(sigma_c) = (s0 |c_r|) / (c0 |s_r|), with an error-free difference near triple contact
        num, num_lo = _two_prod(s0, abs(c_r))
        den, den_lo = _two_prod(c0, abs(s_r))
        gap = (den - num) + (den_lo - num_lo)
        self.critical: _Arc | None = None
        if gap > 0.0:
            self.critical = self.arc(_sqrt(gap * (den + num)) / den, num / den)

        # Arc at the start latitude of the loxodrome, where the length of the loxodrome vanishes
        self.level: _Arc | None = None
        if not costs:
            return
        sbet_r, cbet_r = _norm2(line_g.f1 * self.y_r, self.x_r)
        if cbet_r > s0 and sbet_r != 0.0:
            csig = _sqrt((cbet_r - s0) * (cbet_r + s0)) / c0
            self.level = self.arc(abs(sbet_r) / c0, csig)._replace(
                psi=abs(self.psi0), mu=abs(self.mu0)
            )

    def arc(self, ssig: float, csig: float) -> _Arc:
        """Point of the geodesic at an arc between ``-pi/2`` and ``pi/2`` from a northern node."""
        line, ell = self._line, self._ell
        x = _atan2(ssig, csig)
        sbet, cbet = self.c0 * ssig, _hypot(self.s0, self.c0 * csig)
        y_phi, x_phi = _norm2(sbet, line.f1 * cbet)
        lam_series, s_series, mu = x, x, 0.0
        if not line.is_sphere:
            lam_series += _sin_cos_series_sin5(ssig, csig, line.c3a)
        if self._costs and line.is_sphere:
            mu = _atan2(y_phi, x_phi)
        elif self._costs:
            s_series += _sin_cos_series_sin6(ssig, csig, line.c1a)
            ym, xm = _convert_aux_cs(
                ell.c_mu_phi, y_phi, x_phi, (x_phi - y_phi) * (x_phi + y_phi), x_phi * y_phi
            )
            mu = _atan2(ym, xm)
        return _Arc(
            x=x,
            lam=_atan2(self.s0 * ssig, csig) + self.a3 * lam_series,
            psi=_psi_exact_from_sc(y_phi, x_phi, ell),
            s=self._a1 * s_series,
            mu=mu,
            sbet=sbet,
            cbet=cbet,
            lam_series=lam_series,
        )

    def point(self, sig12: float) -> tuple[int, _Arc]:
        """Point at an arc from the start: half revolution and values from its node."""
        x = self.start.x + sig12
        m = round(x / _PI)
        offset = (x - m * _PI) - m * _PI_LO
        return m, self.arc(_sin(offset), max(_cos(offset), 0.0))

    def residual(self, m: int, lam: float, psi: float, n: float) -> float:
        """``F`` at a point given by its half revolution, longitude from the node, and latitude.

        ``psi`` is the isometric latitude. Whole turns are removed before anything is rounded.
        """
        half_turns = m - 2.0 * n
        total, low = _two_prod(half_turns, _PI)
        low += half_turns * _PI_LO
        for term in (
            lam,
            -self.start.lam,
            -self.lam0,
            -self.tan * (psi - self.psi0),
            m * (self.a3 * _PI),
        ):
            following = total + term
            back = following - total
            low += (total - (following - back)) + (term - back)
            total = following
        return total + low

    def longitude(self, m: int, lam: float) -> float:
        """Unwrapped longitude from the start of the geodesic."""
        return (m * (_PI + self.a3 * _PI) - self.start.lam) + lam

    def sheet(self, m: int, lam: float, psi: float) -> float:
        """Sheet coordinate ``K``: the loxodrome crosses the point on the sheet ``n = K``."""
        return ((self.longitude(m, lam) - self.lam0) - self.tan * (psi - self.psi0)) / _TAU

    def is_folded(self, m: int) -> bool:
        """Whether the half revolution contains the critical arcs, if there are any."""
        return (_parity(m) > 0.0) == (self.tan >= 0.0)

    def hit(self, c: _Crossing) -> GeodRhumbHit | None:
        """Position and both lengths of a crossing.

        Returns ``None`` if the point misses the loxodrome by more than the residual ceiling
        according to the closed-form equations of both curves.
        """
        line, ell = self._line, self._ell
        m = c.m
        direction = 1.0 if c.ahead else -1.0
        x = direction * ((_FRAC_PI_2 - c.chi) + 0.5 * _PI_LO)
        ssig, csig = direction * _cos(c.chi), _sin(c.chi)
        sign = self.north * _parity(m)
        sig12 = (m * _PI - self.start.x) + (x + m * _PI_LO)
        s_g = _s_geod_from_sig12(line, sig12, sign * ssig, sign * csig)

        sbet2 = self.c0 * sign * ssig
        cbet2 = _hypot(self.s0, self.c0 * csig)
        y2, x2 = _norm2(sbet2, line.f1 * cbet2)

        # Longitude from the node, and from both starts
        lam = _atan2(self.s0 * ssig, csig)
        if not line.is_sphere:
            series = x + _sin_cos_series_sin5(ssig, csig, line.c3a)
            lam += self.a3 * series + m * (self.a3 * _PI)
        dlam_g = lam - self.start.lam
        half_turns = m - 2.0 * c.n
        turn, turn_lo = _two_prod(half_turns, _PI)
        dlam_r = self.east * ((turn + (dlam_g - self.lam0)) + (turn_lo + half_turns * _PI_LO))

        y1, x1 = self.y_r, self.x_r
        phi12, mu12, psi12 = _diff_mu_psi_from_sc(
            y1, x1, (x1 - y1) * (x1 + y1), x1 * y1, y2, x2, ell
        )
        s_r = _s_rhumb_from_diffs(
            y1, x1, self._s_r, self.c_r, y2, x2, dlam_r, phi12, mu12, psi12, ell
        )
        miss = self.c_r * dlam_r
        if self._s_r != 0.0:
            miss -= self._s_r * psi12
        if not (abs(miss) * (ell.a * cbet2) <= _residual_limit(s_g, s_r)) or not _isfinite(s_r):
            return None
        half = 180.0 if m % 2 else 0.0
        return GeodRhumbHit(
            _canon_zero(_atan2d_scalar(y2, x2)),
            _add_lon_wrap180(line.lon1, self.east * (half + dlam_g * _RAD2DEG)),
            _canon_zero(s_g),
            _canon_zero(s_r),
        )


class _Knot(NamedTuple):
    """End point of a piece on which the sheet coordinate and the cost are monotone."""

    m: int
    offset: float
    k: float
    s_g: float
    cost: float
    kind: str


_NODE_ARC = _Arc(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)


class _GeneralPair:
    """Queries for an oblique geodesic and a loxodrome that is not a parallel."""

    def __init__(
        self,
        line_g: _GeodLine,
        lat_g: float,
        lat_r: float,
        lon_r: float,
        s_r: float,
        c_r: float,
        ell: _RhumbGeodEllipsoid,
        *,
        costs: bool = False,
    ) -> None:
        self.pair = _CrossingPair(line_g, lat_g, lat_r, lon_r, s_r, c_r, ell, costs)
        self._samples: _CrossingSamples | None = None
        self.a = ell.a

    @property
    def samples(self) -> _CrossingSamples:
        """The samples of the geodesic, set up for the first crossing."""
        if self._samples is None:
            self._samples = _CrossingSamples(self.pair)
        return self._samples

    def reflect_limits(self, limits: tuple[float, float] | None) -> tuple[float, float] | None:
        """Longitudes that the loxodrome can reach from its start, in the reflected picture."""
        if limits is None or self.pair.east > 0.0:
            return limits
        return (-limits[1], -limits[0])

    def _contact(self, m: int, ahead: bool, k: float, maximum: bool) -> _Crossing | None:
        """The point at which the geodesic touches the sheet next to ``k`` within the snap ceiling.

        ``k`` is an extremum of the sheet coordinate; there is no contact if it reaches the sheet,
        because then the curves cross.
        """
        n = float(round(k))
        arc = self.pair.critical
        if arc is None or not (k < n if maximum else k > n) or abs(n) > _MAX_SHEET_K:
            return None
        d = 1.0 if ahead else -1.0
        f = self.pair.residual(m, d * arc.lam, d * _parity(m) * arc.psi, n)
        if abs(f * self.pair.c_r) * (self.a * arc.cbet) > _TANGENT_SNAP_TOL_M:
            return None
        return _Crossing(m, ahead, _FRAC_PI_2 - arc.x, n)

    def _breaks(self, m: int) -> list[tuple[float, _Arc, str]]:
        """Break points of a half revolution between which ``K`` and the cost are monotone.

        They are the node, the vertex, the critical arcs with their mirror images, and the arc at
        the start latitude of the loxodrome. The start of the geodesic is the remaining break point.
        """
        p = self.pair
        out = [(1.0, _NODE_ARC, "node"), (1.0, p.vertex, "vertex")]
        if p.critical is not None:
            kind = "critical" if p.is_folded(m) else "mirror"
            out += [(-1.0, p.critical, kind), (1.0, p.critical, kind)]
        if p.level is not None:
            northern = p.north * _parity(m) > 0.0
            out.append((1.0 if (p.y_r > 0.0) == northern else -1.0, p.level, "level"))
        out.sort(key=lambda b: b[0] * b[1].x)
        return out

    def _knot(self, m: int, sign: float, arc: _Arc, kind: str) -> _Knot:
        p = self.pair
        lat_sign = sign * _parity(m)
        s_g = (m * p.s_half - p.start.s) + sign * arc.s
        cost = abs(s_g) + p.m_per_mu * abs(lat_sign * arc.mu - p.mu0)
        k = p.sheet(m, sign * arc.lam, lat_sign * arc.psi)
        return _Knot(m, sign * arc.x, k, s_g, cost, kind)

    def nearest(self, s_r_min: float) -> GeodRhumbHit | None:
        """Crossing with the smallest ``|s_geod| + |s_rhumb|`` (First-Integer Rule).

        On each piece between two break points, ``K`` and the cost are monotone. The sheets that
        cross a piece are the integers between its end values of ``K``, so the first integer from
        the cheaper end is the only candidate of the piece. The search goes outward from the start
        of the geodesic in both directions and ends as soon as ``|s_geod|`` plus the smallest
        possible ``|s_rhumb|`` exceeds the best cost.
        """
        p = self.pair
        breaks = (self._breaks(0), self._breaks(1))
        # Rounding error of the costs of the break points
        slack = 1e-15 * (self.a + p.m_per_mu)
        cost = p.m_per_mu * abs(p.start.mu - p.mu0)
        start = _Knot(0, p.start.x, p.k_start, 0.0, cost, "start")
        first = [b[0] * b[1].x for b in breaks[0]]
        ahead_of = [i for i, x in enumerate(first) if x > start.offset]
        behind = [i for i, x in enumerate(first) if x < start.offset]
        place = [
            (0, ahead_of[0]) if ahead_of else (1, 0),
            (0, behind[-1]) if behind else (-1, len(breaks[1]) - 1),
        ]
        near = [start, start]
        done = [False, False]
        best_cost = _INF
        best: GeodRhumbHit | None = None

        for _ in range(_MAX_PIECES):
            if all(done):
                break
            for d in (0, 1):
                if done[d]:
                    continue
                a = near[d]
                if abs(a.s_g) + s_r_min - slack >= best_cost:
                    done[d] = True
                    continue
                m, i = place[d]
                b = self._knot(m, *breaks[m % 2][i])
                near[d] = b
                if d == 0:
                    place[0] = (m + 1, 0) if i + 1 == len(breaks[m % 2]) else (m, i + 1)
                else:
                    place[1] = (m - 1, len(breaks[(m - 1) % 2]) - 1) if i == 0 else (m, i - 1)

                # First integer from the cheaper end
                lo, hi = (a, b) if a.cost <= b.cost else (b, a)
                if lo.cost - slack >= best_cost:
                    continue
                rising = hi.k > lo.k
                n = float(_ceil(lo.k) if rising else _floor(lo.k))
                found: list[_Crossing] = []
                if (n <= hi.k if rising else n >= hi.k) and abs(n) <= _MAX_SHEET_K:
                    # Quarter turn of the piece: its node and the direction from it
                    if d == 0:
                        node, forward = b.m, b.offset > 0.0
                    elif b.kind == "vertex":
                        node, forward = b.m + 1, False
                    else:
                        node, forward = b.m, b.offset >= 0.0
                    middle = 0.5 * sum((e.m - node) * _PI + e.offset for e in (a, b))
                    inner = p.critical is not None and abs(middle) < p.critical.x
                    found.append(self.samples.crossing(node, forward, inner, n))
                if b.kind == "critical":
                    touch = self._contact(b.m, b.offset > 0.0, b.k, a.k < b.k)
                    if touch is not None:
                        found.append(touch)
                for c in found:
                    hit = p.hit(c)
                    if hit is not None and abs(hit.s_geod) + abs(hit.s_rhumb) < best_cost:
                        best_cost = abs(hit.s_geod) + abs(hit.s_rhumb)
                        best = hit
        return best

    def _branch(self, m: int, ahead: bool, inner: bool) -> int:
        """Index of the part of the geodesic between two critical arcs that contains a piece.

        The sheet coordinate is monotone there, so a crossing is determined by its branch and its
        sheet.
        """
        if self.pair.critical is None:
            return 0
        if inner or not self.pair.is_folded(m):
            return m
        return m + 1 if ahead else m - 1

    def collect(
        self,
        sig_lo: float,
        sig_hi: float,
        margin: float,
        limits: tuple[float, float] | None,
        latitudes: tuple[float, float] | None,
        collector: _Collector,
    ) -> None:
        """Records crossings and contacts with ``sig_lo <= sigma_12 <= sig_hi`` in ascending order.

        Every quarter turn is divided at its critical arc into pieces on which the sheet coordinate
        ``K`` is monotone, so the sheets of a piece are the integers between its end values.

        Contacts are accepted up to ``margin`` beyond the ends of the interval. Its sheets begin and
        end at the ends themselves, moved by the rounding error of an arc, so that a tightly wound
        loxodrome has no superfluous crossings.
        """
        p = self.pair

        def end(m: int, sign: float, arc: _Arc) -> tuple[float, float, float]:
            """Sheet coordinate, longitude from the start, and sine of the reduced latitude."""
            lat = sign * _parity(m)
            return (
                p.sheet(m, sign * arc.lam, lat * arc.psi),
                p.longitude(m, sign * arc.lam),
                lat * p.north * arc.sbet,
            )

        x_lo, x_hi = p.start.x + (sig_lo - margin), p.start.x + (sig_hi + margin)
        sig_from = sig_lo - _ARC_ROUNDING * (1.0 + abs(sig_lo))
        sig_to = sig_hi + _ARC_ROUNDING * (1.0 + abs(sig_hi))
        x_from, x_to = p.start.x + sig_from, p.start.x + sig_to
        m_lo, arc_lo = p.point(sig_from)
        start = end(m_lo, 1.0, arc_lo)
        stop = (_INF, _INF, 0.0)
        if _isfinite(sig_hi):
            m_hi, arc_hi = p.point(sig_to)
            stop = end(m_hi, 1.0, arc_hi)
        # Branch and sheet of the end points that are recorded already
        known = set()
        for sig12, _ in collector.shared:
            m, arc = p.point(sig12)
            inner = p.critical is not None and abs(arc.x) < p.critical.x
            known.add((self._branch(m, arc.x >= 0.0, inner), round(end(m, 1.0, arc)[0])))
        # Rounding error of K at the ends of the interval
        guard_lo = (1e-12 + 4e-16 * abs(p.tan)) * (1.0 + abs(sig_lo))
        guard_hi = (1e-12 + 4e-16 * abs(p.tan)) * (1.0 + abs(sig_hi))
        lam_pad = min(2.0 * _SEG_TOL_M / (self.a * p.s0), _TAU)

        first = _floor(x_lo / _FRAC_PI_2)
        for q in range(first, first + _MAX_QUARTERS):
            if q * _FRAC_PI_2 >= x_hi:
                return
            ahead = q % 2 == 0
            m = q // 2 if ahead else (q + 1) // 2
            d = 1.0 if ahead else -1.0
            critical = p.critical if p.is_folded(m) else None
            # End points of the pieces in the direction of travel
            inside = [] if critical is None else [critical]
            ends = [_NODE_ARC, *inside, p.vertex] if ahead else [p.vertex, *inside, _NODE_ARC]
            for i in range(len(ends) - 1):
                xa, xb = m * _PI + d * ends[i].x, m * _PI + d * ends[i + 1].x
                if xb < x_lo:
                    continue
                if xa > x_hi:
                    return
                a, b = end(m, d, ends[i]), end(m, d, ends[i + 1])
                starts_here, ends_here = xa <= x_from, xb >= x_to
                cut_a = start if starts_here else a
                cut_b = stop if ends_here else b
                visible = (xb >= x_from and xa <= x_to) and (
                    latitudes is None
                    or (
                        max(cut_a[2], cut_b[2]) >= latitudes[0]
                        and min(cut_a[2], cut_b[2]) <= latitudes[1]
                    )
                )
                if visible:
                    up = b[0] > a[0]
                    step = 1 if up else -1
                    # Integers of the piece; one exactly at its start belongs to the piece before
                    n = _ceil(a[0]) if up else _floor(a[0])
                    if n == a[0] and not starts_here:
                        n += step
                    last = _floor(b[0]) if up else _ceil(b[0])
                    if starts_here:
                        n = (
                            max(n, _ceil(start[0] - guard_lo))
                            if up
                            else min(n, _floor(start[0] + guard_lo))
                        )
                    if ends_here:
                        last = (
                            min(last, _floor(stop[0] + guard_hi))
                            if up
                            else max(last, _ceil(stop[0] - guard_hi))
                        )
                    if limits is not None:
                        # The crossing has the longitude Lambda - lambda_0 - 2 pi n on the loxodrome
                        low = (cut_a[1] - p.lam0 - limits[1] - lam_pad) / _TAU
                        high = (cut_b[1] - p.lam0 - limits[0] + lam_pad) / _TAU
                        if up:
                            n = max(n, _ceil(low)) if low > -_INF else n
                            last = min(last, _floor(high)) if high < _INF else last
                        else:
                            n = min(n, _floor(high)) if high < _INF else n
                            last = max(last, _ceil(low)) if low > -_INF else last
                    n = min(max(n, -_MAX_SHEET_K_INT), _MAX_SHEET_K_INT)
                    last = min(max(last, -_MAX_SHEET_K_INT), _MAX_SHEET_K_INT)
                    inner = critical is not None and (i == 0) == ahead
                    branch = self._branch(m, ahead, inner)
                    for sheet in range(n, last + step, step):
                        if (branch, sheet) in known:
                            continue
                        hit = p.hit(self.samples.crossing(m, ahead, inner, float(sheet)))
                        if hit is not None:
                            collector.push(hit)
                            if collector.is_complete():
                                return
                if critical is not None and i == 0 and x_lo <= xb <= x_hi:
                    touch = self._contact(m, ahead, b[0], b[0] > a[0])
                    if touch is not None and any(
                        (branch, int(touch.n)) in known
                        for branch in (m, self._branch(m, ahead, False))
                    ):
                        touch = None
                    hit = None if touch is None else p.hit(touch)
                    if hit is not None:
                        collector.push(hit)
                        if collector.is_complete():
                            return


def _solve_parallel(
    line_g: _GeodLine,
    lat_r: float,
    lon_r: float,
    s_r_unit: float,
    sig_lo: float,
    sig_hi: float,
    ell: _RhumbGeodEllipsoid,
    collector: _Collector,
) -> None:
    """Crossings of an oblique geodesic with a parallel.

    They have ``sin(sigma) = sin(beta_r) / cos(alpha_0)``.
    """
    y_r, x_r = _sincosd_lat_scalar(lat_r)
    sbet_r, cbet_r = _norm2(line_g.f1 * y_r, x_r)
    s0, c0 = abs(line_g.salp0), line_g.calp0
    if ell.a * (abs(sbet_r) * s0 - cbet_r * c0) > _TANGENT_SNAP_TOL_M:
        return  # the parallel lies outside the latitude band of the geodesic
    r_par = _parallel_radius_sc(y_r, x_r, ell)
    circ = _TAU * r_par
    ssig = min(max(sbet_r / c0, -1.0), 1.0)
    # cos(alpha_0)^2 - sin(beta_r)^2 = cos(beta_r)^2 - sin(alpha_0)^2 from the smaller terms, which
    # have the smaller rounding errors
    low, high = (abs(sbet_r), c0) if c0 < s0 else (s0, cbet_r)
    csig = _sqrt(max((high - low) * (high + low), 0.0)) / c0
    sig = _atan2(ssig, csig)
    sig1 = _atan2(line_g.ssig1, line_g.csig1)
    # sig + 2 pi turn on the way toward the vertex, pi - sig + 2 pi turn behind it
    branches = [(sig, csig), (_PI - sig, -csig)] if csig > 0.0 else [(sig, csig)]
    first = _floor((sig_lo + sig1) / _TAU) - 1
    last = _ceil((sig_hi + sig1) / _TAU) + 1 if _isfinite(sig_hi) else first + 4
    for turn in range(first, min(last, first + _MAX_QUARTERS // 4) + 1):
        for base, csig2 in branches:
            sig12 = (base - sig1) + (_TWO_PI_HI * turn + _TWO_PI_LO * turn)
            if not (sig_lo <= sig12 <= sig_hi):
                continue
            # An exactly shared end point on the same side of the vertex is recorded already
            if any(
                abs(s - sig12) < _FRAC_PI_2
                and (csig == 0.0 or (_cos(sig1 + s) < 0.0) == (csig2 < 0.0))
                for s, _ in collector.shared
            ):
                continue
            omg12 = _atan2(line_g.salp0 * ssig, csig2) - _atan2(line_g.somg1, line_g.comg1)
            if not line_g.is_sphere:
                b312 = _sin_cos_series_sin5(ssig, csig2, line_g.c3a) - line_g.b31
                omg12 += line_g.a3c * (sig12 + b312)
            lon = _add_lon_wrap180(line_g.lon1, omg12 * _RAD2DEG)
            s_g = _canon_zero(_s_geod_from_sig12(line_g, sig12, ssig, csig2))
            s_r0 = s_r_unit * r_par * (_ang_diff_deg(lon_r, lon) * _DEG2RAD)
            for shift in (0.0, circ, -circ) if collector.is_segment else (0.0,):
                collector.push(
                    GeodRhumbHit(_canon_zero(lat_r), lon, s_g, _canon_zero(s_r0 + shift))
                )
            if collector.is_complete():
                return


def _geod_band_s_r_min(
    line_g: _GeodLine, y_r: float, x_r: float, c_r: float, ell: _RhumbGeodEllipsoid
) -> float:
    """Smallest length of the loxodrome between its start and the latitude band of the geodesic."""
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
    return max(m_gap / abs(c_r) - 1.0, 0.0)


def _rhumb_range_lam_bounds(
    lat_r: float,
    azi_r: float,
    s_r: float,
    c_r: float,
    psi_r: float,
    s_rhumb_max: float | None,
    ell: _RhumbGeodEllipsoid,
) -> tuple[float, float] | None:
    """Longitude bounds `(lam_lo, lam_hi)` of a rhumb with `|s_rhumb| <= s_rhumb_max`.

    The bounds are relative to the start of the rhumb.

    Preserves one-sided bounds `(lam_lo, +inf)` or `(-inf, lam_hi)` when `s_rhumb_max` reaches
    only one pole so tight near-parallel spirals remain `O(1)` when out-of-band.
    """
    if s_rhumb_max is None or not _isfinite(s_rhumb_max) or s_rhumb_max < 0.0:
        return None
    if s_r == 0.0:
        return (0.0, 0.0)
    if c_r == 0.0:
        return None
    if s_rhumb_max == 0.0:
        return (-1e-6, 1e-6)

    mu_r = _mu_rad_from_lat(lat_r, ell)
    dmu = (s_rhumb_max * abs(c_r)) / ell.rq
    tan_r = s_r / c_r

    if mu_r + dmu >= _FRAC_PI_2 - 1e-11:
        lam_north = _INF if tan_r > 0.0 else -_INF
    else:
        s_north = s_rhumb_max if c_r > 0.0 else -s_rhumb_max
        lat_n, _ = _rhumb_direct_ell_scalar(lat_r, 0.0, azi_r, s_north, ell)
        if _isfinite(lat_n) and abs(lat_n) < 90.0:
            yn, xn = _sincosd_lat_scalar(lat_n)
            psi_n = _psi_exact_from_sc(yn, xn, ell)
            cand_n = (psi_n - psi_r) * tan_r if _isfinite(psi_n) else _NAN
            lam_north = cand_n if _isfinite(cand_n) else (_INF if tan_r > 0.0 else -_INF)
        else:
            lam_north = _INF if tan_r > 0.0 else -_INF

    if mu_r - dmu <= -_FRAC_PI_2 + 1e-11:
        lam_south = -_INF if tan_r > 0.0 else _INF
    else:
        s_south = -s_rhumb_max if c_r > 0.0 else s_rhumb_max
        lat_s, _ = _rhumb_direct_ell_scalar(lat_r, 0.0, azi_r, s_south, ell)
        if _isfinite(lat_s) and abs(lat_s) < 90.0:
            ys, xs = _sincosd_lat_scalar(lat_s)
            psi_s = _psi_exact_from_sc(ys, xs, ell)
            cand_s = (psi_s - psi_r) * tan_r if _isfinite(psi_s) else _NAN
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


def _solve_special_lines(
    line_g: _GeodLine,
    lat_r: float,
    lon_r: float,
    azi_r: float,
    s_r: float,
    c_r: float,
    ell: _RhumbGeodEllipsoid,
    collector: _Collector,
) -> bool:
    """Closed forms of equatorial and meridian geodesics; ``False`` for all other geodesics."""
    if line_g.calp0 <= _SPECIAL_GEOD_TOL:
        _solve_equatorial_geodesic(line_g, lat_r, lon_r, azi_r, s_r, c_r, ell, collector)
        return True
    if abs(line_g.salp0) <= _SPECIAL_GEOD_TOL:
        _solve_meridian_geodesic(line_g, lat_r, lon_r, azi_r, s_r, c_r, ell, collector)
        return True
    return False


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
    if _solve_special_lines(line_g, lat_r, lon_r, azi_r, s_r, c_r, ell, collector):
        return collector.finish_unbounded()

    if abs(lat_r) == 90.0 and s_r != 0.0:
        return _NAN, _NAN, _NAN, _NAN

    if lat_g == lat_r and _ang_diff_deg(lon_g, lon_r) == 0.0:
        return _canon_zero(lat_g), wrap_lon180_scalar(lon_g), 0.0, 0.0

    if c_r == 0.0:
        # Both lengths of the first crossing are at most half a circumference
        reach = _TAU + 0.1
        _solve_parallel(line_g, lat_r, lon_r, s_r, -reach, reach, ell, collector)
        return collector.finish_unbounded()

    general = _GeneralPair(line_g, lat_g, lat_r, lon_r, s_r, c_r, ell, costs=True)
    s_r_min = _geod_band_s_r_min(line_g, general.pair.y_r, general.pair.x_r, c_r, ell)
    hit = general.nearest(s_r_min)
    if hit is None:
        return _NAN, _NAN, _NAN, _NAN
    return hit.lat, hit.lon, hit.s_geod, hit.s_rhumb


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
    found = _first_ahead(lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_min, ell)
    # A common start of both curves is a crossing with the lengths 0. The search computes it like
    # any other one, and at a small angle between the curves the rounding errors can place it far
    # before the start. A result behind the start is another crossing, and NaN belongs to coinciding
    # curves
    if (
        lat_g == lat_r
        and s_geod_min <= 0.0
        and found[2] >= 0.0
        and abs(lat_g) < 90.0
        and _ang_diff_deg(lon_g, lon_r) == 0.0
    ):
        return _canon_zero(lat_g), wrap_lon180_scalar(lon_g), 0.0, 0.0
    return found


def _first_ahead(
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
    if _solve_special_lines(line_g, lat_r, lon_r, azi_r, s_r, c_r, ell, collector):
        return collector.finish_next()

    if abs(lat_r) == 90.0 and s_r != 0.0:
        return _NAN, _NAN, _NAN, _NAN

    sig_lo = _sig12_from_s_geod(line_g, s_geod_min - _NEXT_BOUND_TOL_M)
    if c_r == 0.0:
        _solve_parallel(line_g, lat_r, lon_r, s_r, sig_lo - _ARC_MARGIN, _INF, ell, collector)
    else:
        general = _GeneralPair(line_g, lat_g, lat_r, lon_r, s_r, c_r, ell)
        general.collect(sig_lo, _INF, _ARC_MARGIN, None, None, collector)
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
    if _solve_special_lines(line_g, lat_r, lon_r, azi_r, s_r, c_r, ell, collector):
        return collector.finish_within()

    if abs(lat_r) == 90.0 and s_r != 0.0:
        return []

    collector.record_start((lat_g, lon_g), (lat_r, lon_r))
    sig_lo = _sig12_from_s_geod(line_g, s_geod_min - _SEG_TOL_M)
    sig_hi = _sig12_from_s_geod(line_g, s_geod_max + _SEG_TOL_M)
    if c_r == 0.0:
        sig_lo, sig_hi = sig_lo - _ARC_MARGIN, sig_hi + _ARC_MARGIN
        _solve_parallel(line_g, lat_r, lon_r, s_r, sig_lo, sig_hi, ell, collector)
        return collector.finish_within()

    general = _GeneralPair(line_g, lat_g, lat_r, lon_r, s_r, c_r, ell)
    y_r, x_r = general.pair.y_r, general.pair.x_r
    if (
        s_rhumb_max is not None
        and _geod_band_s_r_min(line_g, y_r, x_r, c_r, ell) > s_rhumb_max + 2.0
    ):
        return []

    # Longitudes and latitudes that a loxodrome of the admitted length can reach
    psi_r = _psi_exact_from_sc(y_r, x_r, ell)
    longitudes = _rhumb_range_lam_bounds(lat_r, azi_r, s_r, c_r, psi_r, s_rhumb_max, ell)
    latitudes = _rhumb_range_sbet_bounds(line_g, lat_r, c_r, s_rhumb_max, ell)
    limits = general.reflect_limits(longitudes)
    general.collect(sig_lo, sig_hi, _ARC_MARGIN, limits, latitudes, collector)
    return collector.finish_within()


def _longitudes_apart(
    lat_g: tuple[float, float],
    lon_g: tuple[float, float],
    lat_r: tuple[float, float],
    lon_r: tuple[float, float],
) -> bool:
    """Whether two segments cannot meet because their longitudes are too far apart.

    Both curves have monotone longitudes. The conditions on the geodesic keep it at least 97 m away
    from the poles, where the margin of 0.06 degrees still measures 10 cm and exceeds all
    tolerances.
    """
    d_g, d_r = _ang_diff_deg(*lon_g), _ang_diff_deg(*lon_r)
    # Distance of the middles of both ranges on the circle
    middles = abs(_ang_diff_deg(lon_g[0], lon_r[0]) + 0.5 * (d_r - d_g))
    return (
        min(middles, 360.0 - middles) > 0.5 * (abs(d_g) + abs(d_r)) + 0.06
        and max(abs(lat_g[0]), abs(lat_g[1])) <= 89.9
        and abs(d_g) <= 179.0
        and max(abs(lat_r[0]), abs(lat_r[1])) < 90.0
        and abs(d_r) < 180.0
    )


def _geodesic_between(
    lat1: float, lon1: float, lat2: float, lon2: float, ell: _RhumbGeodEllipsoid
) -> tuple[FloatArray, float]:
    """The shortest geodesic between two points as a packed line, and its length."""
    series = inverse_series(ell.a, ell.f)
    if series is not None:
        found = inverse_samples(lat1, lon1, lat2, lon2, series)
        if found is not None:
            salp1, calp1, s12 = found
            state = pack_geodesic_line_from_sincos_numpy(lat1, lon1, salp1, calp1, ell=ell.geod)
            return state, s12
    # Coincident points and opposite poles have closed forms here, and Karney's method solves the
    # inverse problem for all other flattenings
    return pack_geodesic_line_from_inverse_numpy(lat1, lon1, lat2, lon2, ell=ell.geod)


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
    ) or _longitudes_apart((lat_g1, lat_g2), (lon_g1, lon_g2), (lat_r1, lat_r2), (lon_r1, lon_r2)):
        return []

    state_g, len_g = _geodesic_between(lat_g1, lon_g1, lat_g2, lon_g2, ell)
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
    arc = _sig12_from_s_geod(line_g, len_g)
    # Exactly shared end points are crossings, unless both curves lie on one meridian or on the
    # equator. Recorded first, they take the place of the computed crossings on the same branch.
    equatorial = line_g.calp0 <= _SPECIAL_GEOD_TOL
    meridian = abs(line_g.salp0) <= _SPECIAL_GEOD_TOL
    if not ((equatorial and c_r == 0.0) or (meridian and s_r == 0.0)):
        collector.record_shared_ends(
            ((lat_g1, lon_g1), (lat_g2, lon_g2)), ((lat_r1, lon_r1), (lat_r2, lon_r2)), arc
        )
    if _solve_special_lines(line_g, lat_r1, lon_r_anchor, azi_r, s_r, c_r, ell, collector):
        return collector.finish_segment()

    sig_pad = max(10.0 * _SEG_TOL_M / line_g.b, 1e-6)
    sig_hi = arc + sig_pad
    if c_r == 0.0:
        _solve_parallel(line_g, lat_r1, lon_r_anchor, s_r, -sig_pad, sig_hi, ell, collector)
        return collector.finish_segment()

    # Both curves have monotone latitudes if the geodesic passes no vertex on the way
    csig2 = line_g.csig1 * _cos(arc) - line_g.ssig1 * _sin(arc)
    if line_g.csig1 * csig2 > 0.0 and (
        min(lat_g1, lat_g2) > max(lat_r1, lat_r2) + 1e-9
        or max(lat_g1, lat_g2) < min(lat_r1, lat_r2) - 1e-9
    ):
        return collector.finish_segment()

    # Exact unwrapped longitude span of the shortest rhumb segment
    span = 0.0 if s_r == 0.0 else _ang_diff_deg(lon_r1, lon_r2) * _DEG2RAD
    general = _GeneralPair(line_g, lat_g1, lat_r1, lon_r_anchor, s_r, c_r, ell)
    limits = general.reflect_limits((min(span, 0.0), max(span, 0.0)))
    general.collect(-sig_pad, sig_hi, 0.0, limits, None, collector)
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
