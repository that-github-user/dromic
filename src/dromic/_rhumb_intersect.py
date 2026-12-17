"""Ellipsoidal rhumb-rhumb (loxodrome-loxodrome) intersection solvers.

Completes ``dromic``'s curve-intersection triad alongside ``geodesic_intersect``
(geodesic-geodesic) and ``geodesic_rhumb_intersect`` (geodesic-rhumb), providing:

- ``rhumb_intersect`` / ``rhumb_intersect_scalar``: Primary crossing minimizing
  ``|s1| + |s2|`` over the infinite longitude-wrap sheet family ``k * 2*pi``.
- ``rhumb_segment_intersect`` / ``rhumb_segment_intersect_scalar``: First crossing
  (smallest ``s1 >= 0``) between two finite shortest rhumb segments.
- ``rhumb_segment_intersections``: All crossings (``0``, ``1``, or ``2``) between two
  finite shortest rhumb segments, sorted by ascending ``s1``.

Supports WGS84 and arbitrary oblate (``f > 0``), spherical (``f == 0``), and prolate
(``f < 0``) ellipsoids with ``|f| <= 0.01`` in both native Rust (Rayon-parallel,
``0-ULP`` ``1T == MT``) and pure-Python/NumPy backends (zero ``pyproj`` import).
"""

from __future__ import annotations

import math
import os
import sys
from collections.abc import Callable
from functools import lru_cache
from typing import TYPE_CHECKING, Any, NamedTuple, overload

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
from dromic._geodesic import _validate_ellipsoid
from dromic._math import (
    _as_float64_masked_safe,
    _atan2d_scalar,
    _sincosd_lat_scalar,
    _sincosd_scalar,
    wrap_lon180_scalar,
)
from dromic._pool import run_in_pool
from dromic._rhumb_numpy import _check_rhumb_threads
from dromic._rhumb_scalar import _ang_diff_slow
from dromic._types import ArrayInput, ArrayLike, FloatArray, ScalarInput

if TYPE_CHECKING:
    from dromic._ellipsoid import Ellipsoid

_PI: float = math.pi
_TAU: float = math.tau
DEG2RAD: float = _PI / 180.0
RAD2DEG: float = 180.0 / _PI
_NAN: float = math.nan
_INF: float = math.inf
_POLE_EPS: float = 4.0 * sys.float_info.epsilon
_F_MAX: float = 0.01

_PARALLEL_TOL: float = 1e-12
_MERIDIAN_LON_TOL_DEG: float = 1e-12
_INTERSECT_RESIDUAL_MAX_M: float = 1e-6
_SCALE_RESIDUAL_FACTOR: float = 1e-13
_SEG_TOL_M: float = 1e-6
_DEDUP_TOL_M: float = 1e-5
_COST_TIE_REL_TOL: float = 1e-13
_COST_TIE_ABS_TOL: float = 1e-7
_MAX_SHEET_K: float = 4.5e15
_TWO_PI_HI: float = _TAU
_TWO_PI_LO: float = 2.4492935982947064e-16
_MAX_FINITE_PSI: float = 40.0
_MAX_RHUMB_SEGMENT_HITS: int = 6
_DEKKER_SPLIT: float = 134217729.0  # 2**27 + 1

_SCALAR_TYPES = (int, float, np.floating, np.integer)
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
_isfinite = math.isfinite
_remainder = math.remainder
_copysign = math.copysign

_Coeff6 = tuple[float, float, float, float, float, float]


# ---------------------------------------------------------------------------
# Backend Dispatch Bundle (Mirrors `_LinesBundle` / `_EllipsoidBundle`)
# ---------------------------------------------------------------------------


class _RhumbIntersectBundle(NamedTuple):
    """Immutable snapshot of optional native Rust rhumb-rhumb intersection kernels."""

    intersect_scalar: Any = None
    intersect_batch: Any = None
    ell_intersect_scalar: Any = None
    ell_intersect_batch: Any = None
    seg_intersect_scalar: Any = None
    seg_intersect_batch: Any = None
    ell_seg_intersect_scalar: Any = None
    ell_seg_intersect_batch: Any = None
    seg_intersections_scalar: Any = None
    ell_seg_intersections_scalar: Any = None
    pack_ellipsoid_params: Any = None
    parallel: bool = True
    parallel_threshold: int = 2048


_EMPTY_RHUMB_INTERSECT_BUNDLE: _RhumbIntersectBundle = _RhumbIntersectBundle()
_RHUMB_INTERSECT_BUNDLE: _RhumbIntersectBundle = _EMPTY_RHUMB_INTERSECT_BUNDLE
_RHUMB_INTERSECT_CTX_GETTER: Callable[[], _RhumbIntersectBundle] | None = None


def _set_rhumb_intersect_bundle(bundle: _RhumbIntersectBundle) -> None:
    global _RHUMB_INTERSECT_BUNDLE
    _RHUMB_INTERSECT_BUNDLE = bundle


def _set_rhumb_intersect_context_getter(
    getter: Callable[[], _RhumbIntersectBundle] | None,
) -> None:
    global _RHUMB_INTERSECT_CTX_GETTER
    _RHUMB_INTERSECT_CTX_GETTER = getter


def _active_bundle() -> _RhumbIntersectBundle:
    getter = _RHUMB_INTERSECT_CTX_GETTER
    if getter is not None:
        return getter()
    return _RHUMB_INTERSECT_BUNDLE


# ---------------------------------------------------------------------------
# Internal Ellipsoid State & Exact Auxiliary-Latitude Helpers (Zero pyproj)
# ---------------------------------------------------------------------------


class _RhumbHit(NamedTuple):
    lat: float
    lon: float
    s1: float
    s2: float


class _RhumbEllipsoid(NamedTuple):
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


def _as_coeff6(vals: tuple[float, ...]) -> _Coeff6:
    return (
        float(vals[0]),
        float(vals[1]),
        float(vals[2]),
        float(vals[3]),
        float(vals[4]),
        float(vals[5]),
    )


_WGS84_ELL: _RhumbEllipsoid = _RhumbEllipsoid(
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
)


@lru_cache(maxsize=64)
def _make_ellipsoid(a: float, f: float) -> _RhumbEllipsoid:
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
    if f_f == 0.0:
        z6: _Coeff6 = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return _RhumbEllipsoid(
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
    return _RhumbEllipsoid(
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
    )


def _resolve_ellipsoid(ellipsoid: Any) -> _RhumbEllipsoid:
    if ellipsoid is None:
        return _WGS84_ELL
    ea = float(ellipsoid.a)
    ef = float(ellipsoid.f)
    if ea == WGS84_A and ef == WGS84_F:
        return _WGS84_ELL
    return _make_ellipsoid(ea, ef)


def _canon_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _two_sum(a: float, b: float) -> tuple[float, float]:
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _two_prod(a: float, b: float) -> tuple[float, float]:
    hi = a * b
    ca = _DEKKER_SPLIT * a
    ah = ca - (ca - a)
    al = a - ah
    cb = _DEKKER_SPLIT * b
    bh = cb - (cb - b)
    bl = b - bh
    lo = ((ah * bh - hi) + ah * bl + al * bh) + al * bl
    return hi, lo


def _sheet_shift_hilo(coeff: float, kf: float) -> tuple[float, float]:
    p_hi, p_err = _two_prod(coeff, _TWO_PI_HI)
    p_lo = p_err + coeff * _TWO_PI_LO
    s_hi, s_err = _two_prod(p_hi, kf)
    s_lo = s_err + p_lo * kf
    return s_hi, s_lo


def _eval_mercator_num(s: float, dpsi: float, c: float, dlam0: float, k: int) -> float:
    p1_hi, p1_lo = _two_prod(s, dpsi)
    p2_hi, p2_lo = _two_prod(c, dlam0)
    a_hi, a_err = _two_sum(p1_hi, -p2_hi)
    a_lo = a_err + (p1_lo - p2_lo)
    if k == 0:
        return a_hi + a_lo
    sh_hi, sh_lo = _sheet_shift_hilo(c, float(k))
    r_hi, r_err = _two_sum(a_hi, -sh_hi)
    return r_hi + (r_err + a_lo - sh_lo)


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
    if s >= 180.0:
        s -= 360.0
    elif s < -180.0:
        s += 360.0
    return 0.0 if s == 0.0 else s


def _atan2d_lat_scalar(y: float, x: float) -> float:
    ang = _atan2d_scalar(y, x)
    if ang > 90.0:
        return 90.0
    if ang < -90.0:
        return -90.0
    return 0.0 if ang == 0.0 else ang


def _atan2d_wrap360(y: float, x: float) -> float:
    ang = _atan2d_scalar(y, x)
    if ang < 0.0:
        ang += 360.0
        if ang >= 360.0:
            ang = 0.0
    return 0.0 if ang == 0.0 else ang


def _convert_aux_cs(
    c: _Coeff6, y: float, x: float, c2_ang: float, s2_ang: float
) -> tuple[float, float]:
    c2 = 2.0 * c2_ang
    b2 = 0.0
    b1 = c[5]
    b1, b2 = c[4] + c2 * b1 - b2, b1
    b1, b2 = c[3] + c2 * b1 - b2, b1
    b1, b2 = c[2] + c2 * b1 - b2, b1
    b1, b2 = c[1] + c2 * b1 - b2, b1
    b1, b2 = c[0] + c2 * b1 - b2, b1
    delta = (2.0 * s2_ang) * b1
    sd = _sin(delta)
    cd = _cos(delta)
    return y * cd + x * sd, max(0.0, x * cd - y * sd)


def _convert_aux_cos_cs(c: _Coeff6, y: float, x: float, c2_ang: float, s2_ang: float) -> float:
    c2 = 2.0 * c2_ang
    b2 = 0.0
    b1 = c[5]
    b1, b2 = c[4] + c2 * b1 - b2, b1
    b1, b2 = c[3] + c2 * b1 - b2, b1
    b1, b2 = c[2] + c2 * b1 - b2, b1
    b1, b2 = c[1] + c2 * b1 - b2, b1
    b1, b2 = c[0] + c2 * b1 - b2, b1
    delta = (2.0 * s2_ang) * b1
    return max(0.0, x * _cos(delta) - y * _sin(delta))


def _dclenshaw_eval6(
    c: _Coeff6,
    x_bar: float,
    dx: float,
    d2q_dx: float,
    z_bar: float,
    dz: float,
) -> float:
    u0 = c[5]
    u1 = 0.0
    t0 = 0.0
    t1 = 0.0
    for k in (4, 3, 2, 1, 0):
        u0_n = c[k] + x_bar * u0 + d2q_dx * t0 - u1
        t0_n = dx * u0 + x_bar * t0 - t1
        u1, u0 = u0, u0_n
        t1, t0 = t0, t0_n
    return z_bar * t0 + dz * u0


def _dsinc_from_cs(y1: float, x1: float, y2: float, x2: float, delta: float) -> float:
    if delta == 0.0:
        return 1.0
    if abs(delta) < 1e-6:
        d2 = delta * delta
        return 1.0 - d2 * (1.0 / 6.0 - d2 * (1.0 / 120.0 - d2 * (1.0 / 5040.0)))
    return (y2 * x1 - x2 * y1) / delta


def _parallel_radius_sc(y_phi: float, x_phi: float, ell: _RhumbEllipsoid) -> float:
    if ell.is_sphere:
        return ell.a * x_phi
    return ell.a * x_phi / _sqrt(1.0 - ell.e2 * y_phi * y_phi)


def _mu_and_pole_dists_from_sc(
    y_phi: float, x_phi: float, ell: _RhumbEllipsoid
) -> tuple[float, float, float]:
    if ell.is_sphere:
        y_mu, x_mu = y_phi, x_phi
    else:
        c2 = (x_phi - y_phi) * (x_phi + y_phi)
        xy = x_phi * y_phi
        y_mu, x_mu = _convert_aux_cs(ell.c_mu_phi, y_phi, x_phi, c2, xy)
    mu = _atan2(y_mu, x_mu)
    colat = _atan2(x_mu, abs(y_mu))
    if y_mu >= 0.0:
        return mu, colat, _PI - colat
    return mu, _PI - colat, colat


def _psi_exact_from_sc(y_phi: float, x_phi: float, ell: _RhumbEllipsoid) -> float:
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
    ell: _RhumbEllipsoid,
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


def _psi_to_geodetic(psi: float, ell: _RhumbEllipsoid) -> tuple[float, float, float] | None:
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
    if not ell.is_sphere and xp > 0.0:
        psi_cur = _psi_exact_from_sc(yp, xp, ell)
        dpsi = psi - psi_cur
        if dpsi != 0.0 and _isfinite(dpsi):
            dphi = dpsi * (xp * (1.0 - ell.e2 * yp * yp)) / (1.0 - ell.e2)
            sd = _sin(dphi)
            cd = _cos(dphi)
            y_n = yp * cd + xp * sd
            x_n = max(0.0, xp * cd - yp * sd)
            r = _hypot(y_n, x_n)
            if r > 0.0:
                yp, xp = y_n / r, x_n / r
    lat = _atan2d_lat_scalar(yp, xp)
    if abs(lat) >= 90.0:
        return None
    return lat, yp, xp


def _psi_from_mu_rad(mu: float, ell: _RhumbEllipsoid) -> float:
    ym = _sin(mu)
    xm = max(0.0, _cos(mu))
    if ell.is_sphere:
        return _psi_exact_from_sc(ym, xm, ell)
    c2 = (xm - ym) * (xm + ym)
    xy = xm * ym
    yp, xp = _convert_aux_cs(ell.c_phi_mu, ym, xm, c2, xy)
    return _psi_exact_from_sc(yp, xp, ell)


def _diff_mu_psi_from_sc(
    y1: float,
    x1: float,
    c2_1: float,
    xy1: float,
    y2: float,
    x2: float,
    ell: _RhumbEllipsoid,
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


def _rhumb_segment_inverse_exact(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    ell: _RhumbEllipsoid,
) -> tuple[float, float]:
    if not (abs(lat1) <= 90.0 and abs(lat2) <= 90.0 and _isfinite(lon1) and _isfinite(lon2)):
        return _NAN, _NAN
    lam12 = _ang_diff_deg(lon1, lon2) * DEG2RAD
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
    lat1: float,
    lon1: float,
    azi: float,
    s12: float,
    ell: _RhumbEllipsoid,
) -> tuple[float, float]:
    if not (abs(lat1) <= 90.0 and _isfinite(lon1) and _isfinite(azi) and _isfinite(s12)):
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

    if at_north:
        y_mu2, x_mu2, lat2 = 1.0, 0.0, 90.0
    elif at_south:
        y_mu2, x_mu2, lat2 = -1.0, 0.0, -90.0
    elif mu12 == 0.0:
        y_mu2, x_mu2, lat2 = y_mu1, x_mu1, _canon_zero(lat1)
    else:
        s_m = _sin(mu12)
        c_m = _cos(mu12)
        ym2 = y_mu1 * c_m + x_mu1 * s_m
        xm2 = max(0.0, x_mu1 * c_m - y_mu1 * s_m)
        inv_r = 1.5 - 0.5 * (xm2 * xm2 + ym2 * ym2)
        ym2 *= inv_r
        xm2 *= inv_r
        if ell.is_sphere:
            lat2 = _atan2d_lat_scalar(ym2, xm2)
        else:
            c2_m2 = (xm2 - ym2) * (xm2 + ym2)
            xy_m2 = xm2 * ym2
            y_phi2, x_phi2 = _convert_aux_cs(ell.c_phi_mu, ym2, xm2, c2_m2, xy_m2)
            lat2 = _atan2d_lat_scalar(y_phi2, x_phi2)
        y_mu2, x_mu2 = ym2, xm2

    if s12 == 0.0 or s_azi == 0.0:
        lon2 = wrap_lon180_scalar(lon1)
    elif x_phi1 == 0.0 or at_pole_end:
        lon2 = _NAN
    elif mu12 == 0.0:
        r_par1 = _parallel_radius_sc(y_phi1, x_phi1, ell)
        dlon_deg = (s12 * s_azi / r_par1) * RAD2DEG
        lon2 = _add_lon_wrap180(lon1, dlon_deg)
    elif ell.is_sphere:
        psi12 = _asinh((1.0 / x_mu1 + 1.0 / x_mu2) * _tan(0.5 * mu12))
        dlon_deg = (psi12 * (s_azi / c_azi)) * RAD2DEG
        lon2 = _add_lon_wrap180(lon1, dlon_deg)
    else:
        c2_m1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
        xy_m1 = x_mu1 * y_mu1
        c2_m2 = (x_mu2 - y_mu2) * (x_mu2 + y_mu2)
        xy_m2 = x_mu2 * y_mu2
        xc1 = _convert_aux_cos_cs(ell.c_chi_mu, y_mu1, x_mu1, c2_m1, xy_m1)
        xc2 = _convert_aux_cos_cs(ell.c_chi_mu, y_mu2, x_mu2, c2_m2, xy_m2)
        if xc1 == 0.0 or xc2 == 0.0:
            lon2 = _NAN
        else:
            d2m = mu12 * mu12
            dsinc = _dsinc_from_cs(y_mu1, x_mu1, y_mu2, x_mu2, mu12)
            x_bar = c2_m1 + c2_m2
            dx = -4.0 * (y_mu1 * x_mu2 + x_mu1 * y_mu2) * dsinc
            d2q_dx = (0.25 * d2m) * dx
            z_bar = xy_m1 + xy_m2
            dz = 2.0 * (x_mu1 * x_mu2 - y_mu1 * y_mu2) * dsinc
            chi12 = mu12 * (1.0 + _dclenshaw_eval6(ell.c_chi_mu, x_bar, dx, d2q_dx, z_bar, dz))
            psi12 = _asinh((1.0 / xc1 + 1.0 / xc2) * _tan(0.5 * chi12))
            dlon_deg = (psi12 * (s_azi / c_azi)) * RAD2DEG
            lon2 = _add_lon_wrap180(lon1, dlon_deg)

    return _canon_zero(lat2), lon2


def _compute_s_rhumb_well_conditioned(
    y1: float,
    x1: float,
    c2_1: float,
    xy1: float,
    s_u: float,
    c_u: float,
    y2: float,
    x2: float,
    dlam: float,
    ell: _RhumbEllipsoid,
) -> float:
    phi12, mu12, psi12 = _diff_mu_psi_from_sc(y1, x1, c2_1, xy1, y2, x2, ell)
    if c_u == 0.0:
        r_mid = 0.5 * (_parallel_radius_sc(y1, x1, ell) + _parallel_radius_sc(y2, x2, ell))
        return (r_mid * dlam) / s_u
    if s_u == 0.0 or not _isfinite(psi12):
        return (ell.rq * mu12) / c_u
    if abs(phi12) < 1e-12 or psi12 == 0.0:
        if abs(c_u) >= abs(s_u):
            return (ell.rq * mu12) / c_u
        r_mid = 0.5 * (_parallel_radius_sc(y1, x1, ell) + _parallel_radius_sc(y2, x2, ell))
        return (r_mid * dlam) / s_u
    r_bar = ell.rq * abs(mu12 / psi12)
    r_par2 = _parallel_radius_sc(y2, x2, ell)
    if r_bar >= 2.0 * r_par2 * (s_u * s_u):
        return (ell.rq * mu12) / c_u
    return ell.rq * (mu12 / psi12) * (dlam / s_u)


def _to_sheet_int(x: float) -> int | None:
    if _isfinite(x) and abs(x) <= _MAX_SHEET_K:
        return round(x)
    return None


def _residual_limit(s1: float, s2: float) -> float:
    return max(_INTERSECT_RESIDUAL_MAX_M, _SCALE_RESIDUAL_FACTOR * (abs(s1) + abs(s2)))


# ---------------------------------------------------------------------------
# Candidate Collector (Unbounded & Finite Segment)
# ---------------------------------------------------------------------------


class _Collector:
    __slots__ = (
        "best_cost",
        "best_hit",
        "best_max_s",
        "hits",
        "is_segment",
        "len1",
        "len2",
        "res",
    )

    def __init__(self, *, is_segment: bool, len1: float = 0.0, len2: float = 0.0) -> None:
        self.is_segment: bool = is_segment
        self.len1: float = len1
        self.len2: float = len2
        self.best_cost: float = _INF
        self.best_max_s: float = _INF
        self.best_hit: _RhumbHit | None = None
        self.hits: list[_RhumbHit] = []
        self.res: list[float] = []

    def record_pole(self, lat_pole: float, lon_pole: float, s1: float, s2: float) -> None:
        if not (_isfinite(s1) and _isfinite(s2)):
            return
        if self.is_segment:
            if (
                s1 < -_SEG_TOL_M
                or s1 > self.len1 + _SEG_TOL_M
                or s2 < -_SEG_TOL_M
                or s2 > self.len2 + _SEG_TOL_M
            ):
                return
            s1 = min(max(s1, 0.0), self.len1)
            s2 = min(max(s2, 0.0), self.len2)
        hit = _RhumbHit(
            lat=lat_pole,
            lon=wrap_lon180_scalar(lon_pole),
            s1=_canon_zero(s1),
            s2=_canon_zero(s2),
        )
        self._insert_hit(hit, 0.0)

    def try_record(
        self,
        lat1: float,
        lon1: float,
        azi1: float,
        s1_u: float,
        c1_u: float,
        lat2: float,
        lon2: float,
        azi2: float,
        s2_u: float,
        c2_u: float,
        det: float,
        s1: float,
        s2: float,
        fallback_lat: float,
        fallback_lon: float,
        allow_polish: bool,
        ell: _RhumbEllipsoid,
    ) -> None:
        if not (_isfinite(s1) and _isfinite(s2)):
            return
        if self.is_segment and (
            s1 < -10.0 * _SEG_TOL_M - 1.0
            or s1 > self.len1 + 10.0 * _SEG_TOL_M + 1.0
            or s2 < -10.0 * _SEG_TOL_M - 1.0
            or s2 > self.len2 + 10.0 * _SEG_TOL_M + 1.0
        ):
            return

        p1_lat, p1_lon = _rhumb_direct_ell_scalar(lat1, lon1, azi1, s1, ell)
        p2_lat, p2_lon = _rhumb_direct_ell_scalar(lat2, lon2, azi2, s2, ell)

        if abs(p1_lat) == 90.0 and p2_lat == p1_lat:
            lon_p = p1_lon if _isfinite(p1_lon) else (p2_lon if _isfinite(p2_lon) else 0.0)
            self.record_pole(p1_lat, lon_p, s1, s2)
            return

        if _isfinite(p1_lat) and _isfinite(p1_lon) and _isfinite(p2_lat) and _isfinite(p2_lon):
            a12, d_res = _rhumb_segment_inverse_exact(p1_lat, p1_lon, p2_lat, p2_lon, ell)
            if not _isfinite(d_res):
                return
            if (
                allow_polish
                and abs(det) > 1e-6
                and abs(s1) <= 2e7
                and abs(s2) <= 2e7
                and d_res > 1e-10
                and abs(p1_lat) < 89.999999
                and abs(p2_lat) < 89.999999
            ):
                for _ in range(4):
                    sa12, ca12 = _sincosd_scalar(a12)
                    px = d_res * sa12
                    py = d_res * ca12
                    ds1 = (s2_u * py - c2_u * px) / det
                    ds2 = (s1_u * py - c1_u * px) / det
                    if not (_isfinite(ds1) and _isfinite(ds2)):
                        break
                    max_step = 10.0 * d_res / abs(det) + 1.0
                    if abs(ds1) > max_step or abs(ds2) > max_step:
                        break
                    s1_n = s1 + ds1
                    s2_n = s2 + ds2
                    la1_n, lo1_n = _rhumb_direct_ell_scalar(lat1, lon1, azi1, s1_n, ell)
                    la2_n, lo2_n = _rhumb_direct_ell_scalar(lat2, lon2, azi2, s2_n, ell)
                    if not (
                        _isfinite(la1_n)
                        and _isfinite(lo1_n)
                        and _isfinite(la2_n)
                        and _isfinite(lo2_n)
                    ):
                        break
                    a12_n, d_n = _rhumb_segment_inverse_exact(la1_n, lo1_n, la2_n, lo2_n, ell)
                    if not _isfinite(d_n) or d_n >= d_res:
                        break
                    s1, s2 = s1_n, s2_n
                    p1_lat, p1_lon = la1_n, lo1_n
                    p2_lat, p2_lon = la2_n, lo2_n
                    a12, d_res = a12_n, d_n
                    if d_res <= 1e-10:
                        break
        else:
            if not (_isfinite(fallback_lat) and _isfinite(fallback_lon)):
                return
            d_res = 0.0

        max_res = _residual_limit(s1, s2)
        if d_res > max_res:
            if not (
                _isfinite(fallback_lat)
                and _isfinite(fallback_lon)
                and (abs(s1) > 2e7 or abs(s2) > 2e7)
            ):
                return
            d_res = 0.0

        if self.is_segment:
            if (
                s1 < -_SEG_TOL_M
                or s1 > self.len1 + _SEG_TOL_M
                or s2 < -_SEG_TOL_M
                or s2 > self.len2 + _SEG_TOL_M
            ):
                return
            s1 = min(max(s1, 0.0), self.len1)
            s2 = min(max(s2, 0.0), self.len2)

        if (
            _isfinite(p1_lat)
            and _isfinite(p1_lon)
            and _isfinite(p2_lat)
            and _isfinite(p2_lon)
            and abs(s1) <= 2e7
            and abs(s2) <= 2e7
        ):
            if abs(s1) <= abs(s2):
                hit_lat, hit_lon = _canon_zero(p1_lat), wrap_lon180_scalar(p1_lon)
            else:
                hit_lat, hit_lon = _canon_zero(p2_lat), wrap_lon180_scalar(p2_lon)
        else:
            hit_lat, hit_lon = _canon_zero(fallback_lat), wrap_lon180_scalar(fallback_lon)

        hit = _RhumbHit(lat=hit_lat, lon=hit_lon, s1=_canon_zero(s1), s2=_canon_zero(s2))
        self._insert_hit(hit, d_res)

    def _insert_hit(self, hit: _RhumbHit, d_res: float) -> None:
        if not self.is_segment:
            cost = abs(hit.s1) + abs(hit.s2)
            max_s = max(abs(hit.s1), abs(hit.s2))
            tie_tol = max(_COST_TIE_ABS_TOL, _COST_TIE_REL_TOL * max(cost, self.best_cost))
            if self.best_hit is None:
                better = True
            elif cost + tie_tol < self.best_cost:
                better = True
            elif self.best_cost + tie_tol < cost:
                better = False
            elif max_s + tie_tol < self.best_max_s:
                better = True
            elif self.best_max_s + tie_tol < max_s:
                better = False
            else:
                prev = self.best_hit
                better = hit.lat > prev.lat if hit.lat != prev.lat else abs(hit.lon) < abs(prev.lon)
            if better:
                self.best_cost = cost
                self.best_max_s = max_s
                self.best_hit = hit
            return

        for i, existing in enumerate(self.hits):
            if (
                abs(existing.s1 - hit.s1) <= _DEDUP_TOL_M
                and abs(existing.s2 - hit.s2) <= _DEDUP_TOL_M
            ):
                if d_res < self.res[i]:
                    self.hits[i] = hit
                    self.res[i] = d_res
                return
        if len(self.hits) < _MAX_RHUMB_SEGMENT_HITS:
            self.hits.append(hit)
            self.res.append(d_res)

    def finish_unbounded(self) -> tuple[float, float, float, float]:
        if self.best_hit is None:
            return _NAN, _NAN, _NAN, _NAN
        h = self.best_hit
        return h.lat, h.lon, h.s1, h.s2

    def finish_segment(self) -> list[_RhumbHit]:
        self.hits.sort(key=lambda h: (h.s1, h.s2))
        return self.hits


# ---------------------------------------------------------------------------
# Core Pure-Python Solver
# ---------------------------------------------------------------------------


def _solve_pair_core(
    lat1: float,
    lon1: float,
    azi1: float,
    lat2: float,
    lon2: float,
    azi2: float,
    ell: _RhumbEllipsoid,
    collector: _Collector,
) -> None:
    lon1_w = wrap_lon180_scalar(lon1)
    lon2_w = wrap_lon180_scalar(lon2)
    s1_u, c1_u = _sincosd_scalar(azi1)
    s2_u, c2_u = _sincosd_scalar(azi2)
    y1, x1 = _sincosd_lat_scalar(lat1)
    y2, x2 = _sincosd_lat_scalar(lat2)
    mu1, dist1_n, dist1_s = _mu_and_pole_dists_from_sc(y1, x1, ell)
    mu2, dist2_n, dist2_s = _mu_and_pole_dists_from_sc(y2, x2, ell)

    # Case 1: Both meridians
    if s1_u == 0.0 and s2_u == 0.0:
        dlon = abs(_ang_diff_deg(lon1_w, lon2_w))
        if dlon <= _MERIDIAN_LON_TOL_DEG or abs(180.0 - dlon) <= _MERIDIAN_LON_TOL_DEG:
            return
        collector.record_pole(90.0, lon1_w, c1_u * (ell.rq * dist1_n), c2_u * (ell.rq * dist2_n))
        collector.record_pole(-90.0, lon1_w, -c1_u * (ell.rq * dist1_s), -c2_u * (ell.rq * dist2_s))
        return

    # Case 2: Both parallels
    if c1_u == 0.0 and c2_u == 0.0:
        return

    # Case 3: Pole-anchored non-meridional rhumb(s)
    if (abs(lat1) == 90.0 and s1_u != 0.0) or (abs(lat2) == 90.0 and s2_u != 0.0):
        if abs(lat1) == 90.0 and s1_u != 0.0 and s2_u == 0.0:
            s2_p = c2_u * (ell.rq * dist2_n) if lat1 > 0.0 else -c2_u * (ell.rq * dist2_s)
            collector.record_pole(lat1, lon2_w, 0.0, s2_p)
        elif abs(lat2) == 90.0 and s2_u != 0.0 and s1_u == 0.0:
            s1_p = c1_u * (ell.rq * dist1_n) if lat2 > 0.0 else -c1_u * (ell.rq * dist1_s)
            collector.record_pole(lat2, lon1_w, s1_p, 0.0)
        return

    det, _ = _sincosd_scalar(_ang_diff_deg(azi1, azi2))
    if abs(det) <= _PARALLEL_TOL:
        return

    # Case 4: Exact parallel vs meridian
    if c1_u == 0.0 and s2_u == 0.0:
        r_par = _parallel_radius_sc(y1, x1, ell)
        dlam = _ang_diff_deg(lon1_w, lon2_w) * DEG2RAD
        s1_base = s1_u * r_par * dlam
        c2_2 = (x2 - y2) * (x2 + y2)
        xy2 = x2 * y2
        _, mu21, _ = _diff_mu_psi_from_sc(y2, x2, c2_2, xy2, y1, x1, ell)
        s2 = (ell.rq * mu21) / c2_u
        shifts = (0.0, _TAU * r_par, -_TAU * r_par) if collector.is_segment else (0.0,)
        for shift in shifts:
            collector.try_record(
                lat1,
                lon1_w,
                azi1,
                s1_u,
                c1_u,
                lat2,
                lon2_w,
                azi2,
                s2_u,
                c2_u,
                det,
                s1_base + shift,
                s2,
                lat1,
                lon2_w,
                False,
                ell,
            )
        return

    if s1_u == 0.0 and c2_u == 0.0:
        r_par = _parallel_radius_sc(y2, x2, ell)
        dlam = _ang_diff_deg(lon2_w, lon1_w) * DEG2RAD
        s2_base = s2_u * r_par * dlam
        c2_1 = (x1 - y1) * (x1 + y1)
        xy1 = x1 * y1
        _, mu12, _ = _diff_mu_psi_from_sc(y1, x1, c2_1, xy1, y2, x2, ell)
        s1 = (ell.rq * mu12) / c1_u
        shifts = (0.0, _TAU * r_par, -_TAU * r_par) if collector.is_segment else (0.0,)
        for shift in shifts:
            collector.try_record(
                lat1,
                lon1_w,
                azi1,
                s1_u,
                c1_u,
                lat2,
                lon2_w,
                azi2,
                s2_u,
                c2_u,
                det,
                s1,
                s2_base + shift,
                lat2,
                lon1_w,
                False,
                ell,
            )
        return

    # Case 5: Exact parallel vs oblique
    if c1_u == 0.0:
        c2_2 = (x2 - y2) * (x2 + y2)
        xy2 = x2 * y2
        _, mu21, psi21 = _diff_mu_psi_from_sc(y2, x2, c2_2, xy2, y1, x1, ell)
        dlam2 = psi21 * (s2_u / c2_u)
        if not _isfinite(dlam2):
            return
        lon_x = _add_lon_wrap180(lon2_w, dlam2 * RAD2DEG)
        s2 = (ell.rq * mu21) / c2_u
        r_par = _parallel_radius_sc(y1, x1, ell)
        s1_base = s1_u * r_par * (_ang_diff_deg(lon1_w, lon_x) * DEG2RAD)
        shifts = (0.0, _TAU * r_par, -_TAU * r_par) if collector.is_segment else (0.0,)
        for shift in shifts:
            collector.try_record(
                lat1,
                lon1_w,
                azi1,
                s1_u,
                c1_u,
                lat2,
                lon2_w,
                azi2,
                s2_u,
                c2_u,
                det,
                s1_base + shift,
                s2,
                lat1,
                lon_x,
                True,
                ell,
            )
        return

    if c2_u == 0.0:
        c2_1 = (x1 - y1) * (x1 + y1)
        xy1 = x1 * y1
        _, mu12, psi12 = _diff_mu_psi_from_sc(y1, x1, c2_1, xy1, y2, x2, ell)
        dlam1 = psi12 * (s1_u / c1_u)
        if not _isfinite(dlam1):
            return
        lon_x = _add_lon_wrap180(lon1_w, dlam1 * RAD2DEG)
        s1 = (ell.rq * mu12) / c1_u
        r_par = _parallel_radius_sc(y2, x2, ell)
        s2_base = s2_u * r_par * (_ang_diff_deg(lon2_w, lon_x) * DEG2RAD)
        shifts = (0.0, _TAU * r_par, -_TAU * r_par) if collector.is_segment else (0.0,)
        for shift in shifts:
            collector.try_record(
                lat1,
                lon1_w,
                azi1,
                s1_u,
                c1_u,
                lat2,
                lon2_w,
                azi2,
                s2_u,
                c2_u,
                det,
                s1,
                s2_base + shift,
                lat2,
                lon_x,
                True,
                ell,
            )
        return

    # Case 6: Meridian vs Oblique
    if s1_u == 0.0 or s2_u == 0.0:
        m_is_1 = s1_u == 0.0
        if m_is_1:
            lon_m, ym, xm, c_m, dist_m_n, dist_m_s = lon1_w, y1, x1, c1_u, dist1_n, dist1_s
            lon_o, yo, xo, s_o, c_o, dist_o_n, dist_o_s = (
                lon2_w,
                y2,
                x2,
                s2_u,
                c2_u,
                dist2_n,
                dist2_s,
            )
        else:
            lon_m, ym, xm, c_m, dist_m_n, dist_m_s = lon2_w, y2, x2, c2_u, dist2_n, dist2_s
            lon_o, yo, xo, s_o, c_o, dist_o_n, dist_o_s = (
                lon1_w,
                y1,
                x1,
                s1_u,
                c1_u,
                dist1_n,
                dist1_s,
            )

        c2_m = (xm - ym) * (xm + ym)
        xym = xm * ym
        c2_o = (xo - yo) * (xo + yo)
        xyo = xo * yo
        psi_o = _psi_exact_from_sc(yo, xo, ell)
        dlam0 = _ang_diff_deg(lon_o, lon_m) * DEG2RAD
        cot_o = c_o / s_o

        ks_set: set[int] = {-2, -1, 0, 1, 2}
        if not collector.is_segment and xm > 0.0:
            psi_m = _psi_exact_from_sc(ym, xm, ell)
            if _isfinite(psi_m):
                km = _to_sheet_int(((psi_m - psi_o) / cot_o - dlam0) / _TAU)
                if km is not None:
                    for dk in (-2, -1, 0, 1, 2):
                        ks_set.add(km + dk)

        tried_n_pole = False
        tried_s_pole = False
        for k in sorted(ks_set):
            sh_hi, sh_lo = _sheet_shift_hilo(1.0, float(k))
            dl_hi, dl_err = _two_sum(dlam0, sh_hi)
            dlam_k = dl_hi + (dl_err + sh_lo)
            psi_k = psi_o + cot_o * dlam_k
            geo = _psi_to_geodetic(psi_k, ell)
            if geo is None:
                if _isfinite(psi_k):
                    is_n = psi_k > 0.0
                    if (is_n and not tried_n_pole) or (not is_n and not tried_s_pole):
                        if is_n:
                            tried_n_pole = True
                            s_m_p = c_m * (ell.rq * dist_m_n)
                            s_o_p = (ell.rq * dist_o_n) / c_o
                            lat_p = 90.0
                        else:
                            tried_s_pole = True
                            s_m_p = -c_m * (ell.rq * dist_m_s)
                            s_o_p = -(ell.rq * dist_o_s) / c_o
                            lat_p = -90.0
                        s1_p, s2_p = (s_m_p, s_o_p) if m_is_1 else (s_o_p, s_m_p)
                        collector.record_pole(lat_p, lon_m, s1_p, s2_p)
                continue
            lat_k, yk, xk = geo
            _, mu_m, _ = _diff_mu_psi_from_sc(ym, xm, c2_m, xym, yk, xk, ell)
            s_m = (ell.rq * mu_m) / c_m
            s_o_len = _compute_s_rhumb_well_conditioned(
                yo, xo, c2_o, xyo, s_o, c_o, yk, xk, dlam_k, ell
            )
            s1_val, s2_val = (s_m, s_o_len) if m_is_1 else (s_o_len, s_m)
            collector.try_record(
                lat1,
                lon1_w,
                azi1,
                s1_u,
                c1_u,
                lat2,
                lon2_w,
                azi2,
                s2_u,
                c2_u,
                det,
                s1_val,
                s2_val,
                lat_k,
                lon_m,
                True,
                ell,
            )
        return

    # Case 7: General Oblique vs Oblique
    if lat1 == lat2 and _ang_diff_deg(lon1_w, lon2_w) == 0.0 and not collector.is_segment:
        collector.try_record(
            lat1,
            lon1_w,
            azi1,
            s1_u,
            c1_u,
            lat2,
            lon2_w,
            azi2,
            s2_u,
            c2_u,
            det,
            0.0,
            0.0,
            lat1,
            lon1_w,
            False,
            ell,
        )
        return

    c2_1 = (x1 - y1) * (x1 + y1)
    xy1 = x1 * y1
    c2_2 = (x2 - y2) * (x2 + y2)
    xy2 = x2 * y2

    psi1 = _psi_exact_from_sc(y1, x1, ell)
    psi2 = _psi_exact_from_sc(y2, x2, ell)
    phi12 = _atan2(y2 * x1 - x2 * y1, x2 * x1 + y2 * y1)
    dpsi = _psi_diff_exact_from_sc(y1, x1, y2, x2, phi12, ell)
    dlam0 = _ang_diff_deg(lon1_w, lon2_w) * DEG2RAD

    ks_set = {-2, -1, 0, 1, 2}
    if not collector.is_segment:
        k1 = _to_sheet_int(((s2_u / c2_u) * dpsi - dlam0) / _TAU)
        if k1 is not None:
            for dk in (-2, -1, 0, 1, 2):
                ks_set.add(k1 + dk)
        k2 = _to_sheet_int(((s1_u / c1_u) * dpsi - dlam0) / _TAU)
        if k2 is not None:
            for dk in (-2, -1, 0, 1, 2):
                ks_set.add(k2 + dk)
        psi_mid = _psi_from_mu_rad(0.5 * (mu1 + mu2), ell)
        if _isfinite(psi_mid):
            km = _to_sheet_int(
                ((s1_u / c1_u) * (psi_mid - psi1) - (s2_u / c2_u) * (psi_mid - psi2) - dlam0) / _TAU
            )
            if km is not None:
                for dk in (-2, -1, 0, 1, 2):
                    ks_set.add(km + dk)

    tried_n_pole = False
    tried_s_pole = False
    for k in sorted(ks_set):
        num1 = _eval_mercator_num(s2_u, dpsi, c2_u, dlam0, k)
        num2 = _eval_mercator_num(s1_u, dpsi, c1_u, dlam0, k)
        t1 = num1 / det
        t2 = num2 / det
        if not (_isfinite(t1) and _isfinite(t2)):
            continue
        dpsi1 = c1_u * t1
        dpsi2 = c2_u * t2
        psi_k = psi1 + dpsi1 if abs(dpsi1) <= abs(dpsi2) else psi2 + dpsi2

        geo = _psi_to_geodetic(psi_k, ell)
        if geo is None:
            if not collector.is_segment and _isfinite(psi_k):
                is_n = psi_k > 0.0
                if (is_n and not tried_n_pole) or (not is_n and not tried_s_pole):
                    if is_n:
                        tried_n_pole = True
                        s1_p = (ell.rq * dist1_n) / c1_u
                        s2_p = (ell.rq * dist2_n) / c2_u
                        lat_p = 90.0
                    else:
                        tried_s_pole = True
                        s1_p = -(ell.rq * dist1_s) / c1_u
                        s2_p = -(ell.rq * dist2_s) / c2_u
                        lat_p = -90.0
                    collector.record_pole(lat_p, 0.0, s1_p, s2_p)
            continue

        lat_k, yk, xk = geo
        dlam1 = s1_u * t1
        dlam2 = s2_u * t2
        if abs(dlam1) <= abs(dlam2):
            lon_k = _add_lon_wrap180(lon1_w, dlam1 * RAD2DEG)
        else:
            lon_k = _add_lon_wrap180(lon2_w, dlam2 * RAD2DEG)

        s1_val = _compute_s_rhumb_well_conditioned(
            y1, x1, c2_1, xy1, s1_u, c1_u, yk, xk, dlam1, ell
        )
        s2_val = _compute_s_rhumb_well_conditioned(
            y2, x2, c2_2, xy2, s2_u, c2_u, yk, xk, dlam2, ell
        )
        collector.try_record(
            lat1,
            lon1_w,
            azi1,
            s1_u,
            c1_u,
            lat2,
            lon2_w,
            azi2,
            s2_u,
            c2_u,
            det,
            s1_val,
            s2_val,
            lat_k,
            lon_k,
            True,
            ell,
        )


def _py_rhumb_intersect_scalar(
    lat1: float,
    lon1: float,
    azi1: float,
    lat2: float,
    lon2: float,
    azi2: float,
    *,
    ellipsoid: Any = None,
) -> tuple[float, float, float, float]:
    if not (
        abs(lat1) <= 90.0
        and _isfinite(lon1)
        and _isfinite(azi1)
        and abs(lat2) <= 90.0
        and _isfinite(lon2)
        and _isfinite(azi2)
    ):
        return _NAN, _NAN, _NAN, _NAN
    ell = _resolve_ellipsoid(ellipsoid)
    collector = _Collector(is_segment=False)
    _solve_pair_core(lat1, lon1, azi1, lat2, lon2, azi2, ell, collector)
    return collector.finish_unbounded()


def _py_rhumb_segment_intersections_scalar(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    lat3: float,
    lon3: float,
    lat4: float,
    lon4: float,
    *,
    ellipsoid: Any = None,
) -> list[_RhumbHit]:
    if not (
        abs(lat1) <= 90.0
        and _isfinite(lon1)
        and abs(lat2) <= 90.0
        and _isfinite(lon2)
        and abs(lat3) <= 90.0
        and _isfinite(lon3)
        and abs(lat4) <= 90.0
        and _isfinite(lon4)
    ):
        return []
    ell = _resolve_ellipsoid(ellipsoid)
    azi1, len1 = _rhumb_segment_inverse_exact(lat1, lon1, lat2, lon2, ell)
    if not _isfinite(len1) or len1 <= 0.0 or not _isfinite(azi1):
        return []
    azi2, len2 = _rhumb_segment_inverse_exact(lat3, lon3, lat4, lon4, ell)
    if not _isfinite(len2) or len2 <= 0.0 or not _isfinite(azi2):
        return []

    lon1_anchor = (
        wrap_lon180_scalar(lon2)
        if abs(lat1) == 90.0 and abs(lat2) < 90.0
        else wrap_lon180_scalar(lon1)
    )
    lon3_anchor = (
        wrap_lon180_scalar(lon4)
        if abs(lat3) == 90.0 and abs(lat4) < 90.0
        else wrap_lon180_scalar(lon3)
    )
    collector = _Collector(is_segment=True, len1=len1, len2=len2)
    _solve_pair_core(lat1, lon1_anchor, azi1, lat3, lon3_anchor, azi2, ell, collector)
    return collector.finish_segment()


def _py_rhumb_segment_intersect_scalar(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    lat3: float,
    lon3: float,
    lat4: float,
    lon4: float,
    *,
    ellipsoid: Any = None,
) -> tuple[float, float, float, float]:
    hits = _py_rhumb_segment_intersections_scalar(
        lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4, ellipsoid=ellipsoid
    )
    if not hits:
        return _NAN, _NAN, _NAN, _NAN
    h = hits[0]
    return h.lat, h.lon, h.s1, h.s2


def _is_gil_enabled() -> bool:
    fn = getattr(sys, "_is_gil_enabled", None)
    return True if fn is None else bool(fn())


def _chunk_ranges(n: int, threads: int | None) -> list[tuple[int, int]]:
    if n < 2 * _THREAD_CHUNK or threads == 1 or _is_gil_enabled():
        return [(0, n)]
    workers = threads if threads is not None else min(os.cpu_count() or 1, 8)
    if workers <= 1:
        return [(0, n)]
    step = max(_THREAD_CHUNK, (n + workers - 1) // workers)
    return [(i, min(i + step, n)) for i in range(0, n, step)]


def _py_rhumb_intersect_batch(
    la1: FloatArray,
    lo1: FloatArray,
    az1: FloatArray,
    la2: FloatArray,
    lo2: FloatArray,
    az2: FloatArray,
    *,
    ellipsoid: Any = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    b1, b2, b3, b4, b5, b6 = np.broadcast_arrays(la1, lo1, az1, la2, lo2, az2)
    shape = b1.shape
    n = int(b1.size)
    out_lat = np.empty(shape, dtype=np.float64)
    out_lon = np.empty(shape, dtype=np.float64)
    out_s1 = np.empty(shape, dtype=np.float64)
    out_s2 = np.empty(shape, dtype=np.float64)
    if n == 0:
        return out_lat, out_lon, out_s1, out_s2

    ell = _resolve_ellipsoid(ellipsoid)
    f1 = np.ascontiguousarray(b1, dtype=np.float64).ravel()
    f2 = np.ascontiguousarray(b2, dtype=np.float64).ravel()
    f3 = np.ascontiguousarray(b3, dtype=np.float64).ravel()
    f4 = np.ascontiguousarray(b4, dtype=np.float64).ravel()
    f5 = np.ascontiguousarray(b5, dtype=np.float64).ravel()
    f6 = np.ascontiguousarray(b6, dtype=np.float64).ravel()
    ola = out_lat.ravel()
    olo = out_lon.ravel()
    os1 = out_s1.ravel()
    os2 = out_s2.ravel()

    def _work(rng: tuple[int, int]) -> None:
        start, stop = rng
        for i in range(start, stop):
            a1 = float(f1[i])
            o1 = float(f2[i])
            z1 = float(f3[i])
            a2 = float(f4[i])
            o2 = float(f5[i])
            z2 = float(f6[i])
            if not (
                abs(a1) <= 90.0
                and _isfinite(o1)
                and _isfinite(z1)
                and abs(a2) <= 90.0
                and _isfinite(o2)
                and _isfinite(z2)
            ):
                ola[i] = olo[i] = os1[i] = os2[i] = _NAN
                continue
            col = _Collector(is_segment=False)
            _solve_pair_core(a1, o1, z1, a2, o2, z2, ell, col)
            ola[i], olo[i], os1[i], os2[i] = col.finish_unbounded()

    chunks = _chunk_ranges(n, threads)
    if len(chunks) == 1:
        _work(chunks[0])
    else:
        run_in_pool(_work, chunks)
    return out_lat, out_lon, out_s1, out_s2


def _py_rhumb_segment_intersect_batch(
    la1: FloatArray,
    lo1: FloatArray,
    la2: FloatArray,
    lo2: FloatArray,
    la3: FloatArray,
    lo3: FloatArray,
    la4: FloatArray,
    lo4: FloatArray,
    *,
    ellipsoid: Any = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    b1, b2, b3, b4, b5, b6, b7, b8 = np.broadcast_arrays(la1, lo1, la2, lo2, la3, lo3, la4, lo4)
    shape = b1.shape
    n = int(b1.size)
    out_lat = np.empty(shape, dtype=np.float64)
    out_lon = np.empty(shape, dtype=np.float64)
    out_s1 = np.empty(shape, dtype=np.float64)
    out_s2 = np.empty(shape, dtype=np.float64)
    if n == 0:
        return out_lat, out_lon, out_s1, out_s2

    ell = _resolve_ellipsoid(ellipsoid)
    f1 = np.ascontiguousarray(b1, dtype=np.float64).ravel()
    f2 = np.ascontiguousarray(b2, dtype=np.float64).ravel()
    f3 = np.ascontiguousarray(b3, dtype=np.float64).ravel()
    f4 = np.ascontiguousarray(b4, dtype=np.float64).ravel()
    f5 = np.ascontiguousarray(b5, dtype=np.float64).ravel()
    f6 = np.ascontiguousarray(b6, dtype=np.float64).ravel()
    f7 = np.ascontiguousarray(b7, dtype=np.float64).ravel()
    f8 = np.ascontiguousarray(b8, dtype=np.float64).ravel()
    ola = out_lat.ravel()
    olo = out_lon.ravel()
    os1 = out_s1.ravel()
    os2 = out_s2.ravel()

    def _work(rng: tuple[int, int]) -> None:
        start, stop = rng
        for i in range(start, stop):
            a1 = float(f1[i])
            o1 = float(f2[i])
            a2 = float(f3[i])
            o2 = float(f4[i])
            a3 = float(f5[i])
            o3 = float(f6[i])
            a4 = float(f7[i])
            o4 = float(f8[i])
            if not (
                abs(a1) <= 90.0
                and _isfinite(o1)
                and abs(a2) <= 90.0
                and _isfinite(o2)
                and abs(a3) <= 90.0
                and _isfinite(o3)
                and abs(a4) <= 90.0
                and _isfinite(o4)
            ):
                ola[i] = olo[i] = os1[i] = os2[i] = _NAN
                continue
            azi1, len1 = _rhumb_segment_inverse_exact(a1, o1, a2, o2, ell)
            azi2, len2 = _rhumb_segment_inverse_exact(a3, o3, a4, o4, ell)
            if (
                not _isfinite(len1)
                or len1 <= 0.0
                or not _isfinite(azi1)
                or not _isfinite(len2)
                or len2 <= 0.0
                or not _isfinite(azi2)
            ):
                ola[i] = olo[i] = os1[i] = os2[i] = _NAN
                continue
            lo1_a = (
                wrap_lon180_scalar(o2)
                if abs(a1) == 90.0 and abs(a2) < 90.0
                else wrap_lon180_scalar(o1)
            )
            lo3_a = (
                wrap_lon180_scalar(o4)
                if abs(a3) == 90.0 and abs(a4) < 90.0
                else wrap_lon180_scalar(o3)
            )
            col = _Collector(is_segment=True, len1=len1, len2=len2)
            _solve_pair_core(a1, lo1_a, azi1, a3, lo3_a, azi2, ell, col)
            hits = col.finish_segment()
            if not hits:
                ola[i] = olo[i] = os1[i] = os2[i] = _NAN
            else:
                h = hits[0]
                ola[i], olo[i], os1[i], os2[i] = h.lat, h.lon, h.s1, h.s2

    chunks = _chunk_ranges(n, threads)
    if len(chunks) == 1:
        _work(chunks[0])
    else:
        run_in_pool(_work, chunks)
    return out_lat, out_lon, out_s1, out_s2


# ---------------------------------------------------------------------------
# Public API (Dispatched to Native Rust or Pure-Python/NumPy Backend)
# ---------------------------------------------------------------------------


def rhumb_intersect_scalar(
    lat1: float,
    lon1: float,
    azi1: float,
    lat2: float,
    lon2: float,
    azi2: float,
    *,
    ellipsoid: Ellipsoid | None = None,
) -> tuple[float, float, float, float]:
    """Find the primary ellipsoidal intersection of two unbounded rhumb lines.

    Solves in exact unwrapped ellipsoidal Mercator coordinates ``(Lambda, psi)`` and
    returns the crossing minimizing ``|s1| + |s2|`` across the infinite longitude-wrap
    sheet family ``k * 2*pi``.

    Parameters
    ----------
    lat1, lon1, azi1 : float
        First rhumb line origin latitude, longitude, and constant azimuth (degrees).
    lat2, lon2, azi2 : float
        Second rhumb line origin latitude, longitude, and constant azimuth (degrees).
    ellipsoid : Ellipsoid or None, optional
        Reference ellipsoid (defaults to WGS84).

    Returns
    -------
    lat, lon, s1, s2 : float
        Intersection latitude in ``[-90, 90]``, longitude in ``[-180, 180)``, and signed
        arc lengths ``s1`` and ``s2`` in meters. Returns ``(nan, nan, nan, nan)`` for
        parallel/coincident lines (except distinct non-opposite meridians, which meet at
        the closer pole) or domain-invalid inputs.

    Examples
    --------
    >>> import dromic
    >>> lat, lon, s1, s2 = dromic.rhumb_intersect_scalar(0.0, 0.0, 45.0, 0.0, 2.0, 315.0)
    >>> (round(lat, 3), round(lon, 3), s1 > 0.0, s2 > 0.0)
    (1.007, 1.0, True, True)
    """
    ell = _validate_ellipsoid(ellipsoid)
    a1, o1, z1 = float(lat1), float(lon1), float(azi1)
    a2, o2, z2 = float(lat2), float(lon2), float(azi2)
    rb = _active_bundle()
    if ell is not None:
        if rb.ell_intersect_scalar is not None:
            buf = ell._nb_buf
            if buf is None:
                buf = ell._get_nb_buf(rb.pack_ellipsoid_params)
            res_ers: tuple[float, float, float, float] = rb.ell_intersect_scalar(
                a1, o1, z1, a2, o2, z2, buf
            )
            return res_ers
        return _py_rhumb_intersect_scalar(a1, o1, z1, a2, o2, z2, ellipsoid=ell)
    if rb.intersect_scalar is not None:
        res_rs: tuple[float, float, float, float] = rb.intersect_scalar(a1, o1, z1, a2, o2, z2)
        return res_rs
    return _py_rhumb_intersect_scalar(a1, o1, z1, a2, o2, z2)


@overload
def rhumb_intersect(
    lat1: ScalarInput,
    lon1: ScalarInput,
    azi1: ScalarInput,
    lat2: ScalarInput,
    lon2: ScalarInput,
    azi2: ScalarInput,
    *,
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[float, float, float, float]: ...


@overload
def rhumb_intersect(
    lat1: ArrayInput,
    lon1: ArrayLike,
    azi1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    azi2: ArrayLike,
    *,
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def rhumb_intersect(
    lat1: ArrayLike,
    lon1: ArrayInput,
    azi1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    azi2: ArrayLike,
    *,
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def rhumb_intersect(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi1: ArrayInput,
    lat2: ArrayLike,
    lon2: ArrayLike,
    azi2: ArrayLike,
    *,
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def rhumb_intersect(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi1: ArrayLike,
    lat2: ArrayInput,
    lon2: ArrayLike,
    azi2: ArrayLike,
    *,
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def rhumb_intersect(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayInput,
    azi2: ArrayLike,
    *,
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def rhumb_intersect(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    azi2: ArrayInput,
    *,
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def rhumb_intersect(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    azi2: ArrayLike,
    *,
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


def rhumb_intersect(
    lat1: Any,
    lon1: Any,
    azi1: Any,
    lat2: Any,
    lon2: Any,
    azi2: Any,
    *,
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Find the primary ellipsoidal intersection of unbounded rhumb line pair(s).

    Solves scalar or NumPy-broadcasted rhumb-rhumb intersections minimizing
    ``|s1| + |s2|`` over the infinite longitude-wrap sheet family ``k * 2*pi`` using exact
    unwrapped Mercator coordinates with 106-bit compensated sheet arithmetic and
    sub-nanometer surface polish. Dispatches to native Rayon-parallel Rust in ``'rust'``
    mode and pure-Python/NumPy otherwise.

    Parameters
    ----------
    lat1, lon1, azi1 : float or array_like
        First rhumb line origin latitude, longitude, and constant azimuth (degrees).
    lat2, lon2, azi2 : float or array_like
        Second rhumb line origin latitude, longitude, and constant azimuth (degrees).
    ellipsoid : Ellipsoid or None, optional
        Reference ellipsoid (defaults to WGS84).
    threads : int or None, optional
        Optional worker thread count override (``>= 1``) for batched arrays.

    Returns
    -------
    lat, lon, s1, s2 : float or ndarray of float64
        Intersection coordinates (degrees) and signed arc lengths (meters), with ``NaN``
        for parallel/coincident or domain-invalid entries.

    Examples
    --------
    >>> import dromic
    >>> lat, lon, s1, s2 = dromic.rhumb_intersect(0.0, 0.0, 45.0, 0.0, 2.0, 315.0)
    >>> (round(lat, 3), round(lon, 3), s1 > 0.0, s2 > 0.0)
    (1.007, 1.0, True, True)
    """
    _check_rhumb_threads(threads)
    ell = _validate_ellipsoid(ellipsoid)
    if (
        type(lat1) is float
        and type(lon1) is float
        and type(azi1) is float
        and type(lat2) is float
        and type(lon2) is float
        and type(azi2) is float
    ):
        return rhumb_intersect_scalar(lat1, lon1, azi1, lat2, lon2, azi2, ellipsoid=ell)

    if (
        isinstance(lat1, _SCALAR_TYPES)
        and isinstance(lon1, _SCALAR_TYPES)
        and isinstance(azi1, _SCALAR_TYPES)
        and isinstance(lat2, _SCALAR_TYPES)
        and isinstance(lon2, _SCALAR_TYPES)
        and isinstance(azi2, _SCALAR_TYPES)
    ):
        return rhumb_intersect_scalar(
            float(lat1),
            float(lon1),
            float(azi1),
            float(lat2),
            float(lon2),
            float(azi2),
            ellipsoid=ell,
        )

    a1 = _as_float64_masked_safe(lat1)
    o1 = _as_float64_masked_safe(lon1)
    z1 = _as_float64_masked_safe(azi1)
    a2 = _as_float64_masked_safe(lat2)
    o2 = _as_float64_masked_safe(lon2)
    z2 = _as_float64_masked_safe(azi2)

    if (
        a1.ndim == 0
        and o1.ndim == 0
        and z1.ndim == 0
        and a2.ndim == 0
        and o2.ndim == 0
        and z2.ndim == 0
    ):
        return rhumb_intersect_scalar(
            float(a1.item()),
            float(o1.item()),
            float(z1.item()),
            float(a2.item()),
            float(o2.item()),
            float(z2.item()),
            ellipsoid=ell,
        )

    rb = _active_bundle()
    if ell is not None:
        if rb.ell_intersect_batch is not None:
            buf = ell._nb_buf
            if buf is None:
                buf = ell._get_nb_buf(rb.pack_ellipsoid_params)
            res_erb: tuple[FloatArray, FloatArray, FloatArray, FloatArray] = rb.ell_intersect_batch(
                a1,
                o1,
                z1,
                a2,
                o2,
                z2,
                buf,
                None if threads is None else int(threads),
                rb.parallel,
                rb.parallel_threshold,
            )
            return res_erb
        return _py_rhumb_intersect_batch(a1, o1, z1, a2, o2, z2, ellipsoid=ell, threads=threads)
    if rb.intersect_batch is not None:
        res_rb: tuple[FloatArray, FloatArray, FloatArray, FloatArray] = rb.intersect_batch(
            a1,
            o1,
            z1,
            a2,
            o2,
            z2,
            None if threads is None else int(threads),
            rb.parallel,
            rb.parallel_threshold,
        )
        return res_rb
    return _py_rhumb_intersect_batch(a1, o1, z1, a2, o2, z2, threads=threads)


def rhumb_segment_intersect_scalar(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    lat3: float,
    lon3: float,
    lat4: float,
    lon4: float,
    *,
    ellipsoid: Ellipsoid | None = None,
) -> tuple[float, float, float, float]:
    """Find the first intersection (smallest ``s1 >= 0``) of two finite rhumb segments.

    Parameters
    ----------
    lat1, lon1, lat2, lon2 : float
        Endpoints of the first finite shortest rhumb segment (degrees).
    lat3, lon3, lat4, lon4 : float
        Endpoints of the second finite shortest rhumb segment (degrees).
    ellipsoid : Ellipsoid or None, optional
        Reference ellipsoid (defaults to WGS84).

    Returns
    -------
    lat, lon, s1, s2 : float
        First intersection along segment 1 (smallest ``s1 >= 0``), or
        ``(nan, nan, nan, nan)`` when disjoint, parallel/collinear, degenerate, or invalid.

    Examples
    --------
    >>> import dromic
    >>> lat, lon, s1, s2 = dromic.rhumb_segment_intersect_scalar(
    ...     0.0, 0.0, 2.0, 2.0, 2.0, 0.0, 0.0, 2.0
    ... )
    >>> (round(lat, 3), round(lon, 3), s1 > 0.0, s2 > 0.0)
    (1.0, 1.0, True, True)
    """
    ell = _validate_ellipsoid(ellipsoid)
    a1, o1, a2, o2 = float(lat1), float(lon1), float(lat2), float(lon2)
    a3, o3, a4, o4 = float(lat3), float(lon3), float(lat4), float(lon4)
    rb = _active_bundle()
    if ell is not None:
        if rb.ell_seg_intersect_scalar is not None:
            buf = ell._nb_buf
            if buf is None:
                buf = ell._get_nb_buf(rb.pack_ellipsoid_params)
            res_ers: tuple[float, float, float, float] = rb.ell_seg_intersect_scalar(
                a1, o1, a2, o2, a3, o3, a4, o4, buf
            )
            return res_ers
        return _py_rhumb_segment_intersect_scalar(a1, o1, a2, o2, a3, o3, a4, o4, ellipsoid=ell)
    if rb.seg_intersect_scalar is not None:
        res_rs: tuple[float, float, float, float] = rb.seg_intersect_scalar(
            a1, o1, a2, o2, a3, o3, a4, o4
        )
        return res_rs
    return _py_rhumb_segment_intersect_scalar(a1, o1, a2, o2, a3, o3, a4, o4)


@overload
def rhumb_segment_intersect(
    lat1: ScalarInput,
    lon1: ScalarInput,
    lat2: ScalarInput,
    lon2: ScalarInput,
    lat3: ScalarInput,
    lon3: ScalarInput,
    lat4: ScalarInput,
    lon4: ScalarInput,
    *,
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[float, float, float, float]: ...


@overload
def rhumb_segment_intersect(
    lat1: ArrayInput,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    lat4: ArrayLike,
    lon4: ArrayLike,
    *,
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def rhumb_segment_intersect(
    lat1: ArrayLike,
    lon1: ArrayInput,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    lat4: ArrayLike,
    lon4: ArrayLike,
    *,
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def rhumb_segment_intersect(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayInput,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    lat4: ArrayLike,
    lon4: ArrayLike,
    *,
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def rhumb_segment_intersect(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayInput,
    lat3: ArrayLike,
    lon3: ArrayLike,
    lat4: ArrayLike,
    lon4: ArrayLike,
    *,
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def rhumb_segment_intersect(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayInput,
    lon3: ArrayLike,
    lat4: ArrayLike,
    lon4: ArrayLike,
    *,
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def rhumb_segment_intersect(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayInput,
    lat4: ArrayLike,
    lon4: ArrayLike,
    *,
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def rhumb_segment_intersect(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    lat4: ArrayInput,
    lon4: ArrayLike,
    *,
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def rhumb_segment_intersect(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    lat4: ArrayLike,
    lon4: ArrayInput,
    *,
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def rhumb_segment_intersect(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    lat4: ArrayLike,
    lon4: ArrayLike,
    *,
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


def rhumb_segment_intersect(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
    lat3: Any,
    lon3: Any,
    lat4: Any,
    lon4: Any,
    *,
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Find the first intersection of finite ellipsoidal rhumb segment pair(s).

    Returns the first crossing (smallest ``s1 >= 0``) for scalar or NumPy-broadcasted
    segment pairs. Use ``rhumb_segment_intersections`` to retrieve all ``0..2`` crossings
    for a single segment pair (such as opposing 180-degree legs or pole-to-pole meridians).

    Parameters
    ----------
    lat1, lon1, lat2, lon2 : float or array_like
        Endpoints of the first finite shortest rhumb segment(s) in degrees.
    lat3, lon3, lat4, lon4 : float or array_like
        Endpoints of the second finite shortest rhumb segment(s) in degrees.
    ellipsoid : Ellipsoid or None, optional
        Reference ellipsoid (defaults to WGS84).
    threads : int or None, optional
        Optional worker thread count override (``>= 1``) for batched arrays.

    Returns
    -------
    lat, lon, s1, s2 : float or ndarray of float64
        Intersection coordinates (degrees) and distances along each segment (meters),
        with ``NaN`` when disjoint, parallel/collinear, degenerate, or domain-invalid.

    Examples
    --------
    >>> import dromic
    >>> lat, lon, s1, s2 = dromic.rhumb_segment_intersect(
    ...     0.0, 0.0, 2.0, 2.0, 2.0, 0.0, 0.0, 2.0
    ... )
    >>> (round(lat, 3), round(lon, 3), s1 > 0.0, s2 > 0.0)
    (1.0, 1.0, True, True)
    """
    _check_rhumb_threads(threads)
    ell = _validate_ellipsoid(ellipsoid)
    if (
        type(lat1) is float
        and type(lon1) is float
        and type(lat2) is float
        and type(lon2) is float
        and type(lat3) is float
        and type(lon3) is float
        and type(lat4) is float
        and type(lon4) is float
    ):
        return rhumb_segment_intersect_scalar(
            lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4, ellipsoid=ell
        )

    if (
        isinstance(lat1, _SCALAR_TYPES)
        and isinstance(lon1, _SCALAR_TYPES)
        and isinstance(lat2, _SCALAR_TYPES)
        and isinstance(lon2, _SCALAR_TYPES)
        and isinstance(lat3, _SCALAR_TYPES)
        and isinstance(lon3, _SCALAR_TYPES)
        and isinstance(lat4, _SCALAR_TYPES)
        and isinstance(lon4, _SCALAR_TYPES)
    ):
        return rhumb_segment_intersect_scalar(
            float(lat1),
            float(lon1),
            float(lat2),
            float(lon2),
            float(lat3),
            float(lon3),
            float(lat4),
            float(lon4),
            ellipsoid=ell,
        )

    a1 = _as_float64_masked_safe(lat1)
    o1 = _as_float64_masked_safe(lon1)
    a2 = _as_float64_masked_safe(lat2)
    o2 = _as_float64_masked_safe(lon2)
    a3 = _as_float64_masked_safe(lat3)
    o3 = _as_float64_masked_safe(lon3)
    a4 = _as_float64_masked_safe(lat4)
    o4 = _as_float64_masked_safe(lon4)

    if (
        a1.ndim == 0
        and o1.ndim == 0
        and a2.ndim == 0
        and o2.ndim == 0
        and a3.ndim == 0
        and o3.ndim == 0
        and a4.ndim == 0
        and o4.ndim == 0
    ):
        return rhumb_segment_intersect_scalar(
            float(a1.item()),
            float(o1.item()),
            float(a2.item()),
            float(o2.item()),
            float(a3.item()),
            float(o3.item()),
            float(a4.item()),
            float(o4.item()),
            ellipsoid=ell,
        )

    rb = _active_bundle()
    if ell is not None:
        if rb.ell_seg_intersect_batch is not None:
            buf = ell._nb_buf
            if buf is None:
                buf = ell._get_nb_buf(rb.pack_ellipsoid_params)
            res_erb: tuple[FloatArray, FloatArray, FloatArray, FloatArray] = (
                rb.ell_seg_intersect_batch(
                    a1,
                    o1,
                    a2,
                    o2,
                    a3,
                    o3,
                    a4,
                    o4,
                    buf,
                    None if threads is None else int(threads),
                    rb.parallel,
                    rb.parallel_threshold,
                )
            )
            return res_erb
        return _py_rhumb_segment_intersect_batch(
            a1, o1, a2, o2, a3, o3, a4, o4, ellipsoid=ell, threads=threads
        )
    if rb.seg_intersect_batch is not None:
        res_rb: tuple[FloatArray, FloatArray, FloatArray, FloatArray] = rb.seg_intersect_batch(
            a1,
            o1,
            a2,
            o2,
            a3,
            o3,
            a4,
            o4,
            None if threads is None else int(threads),
            rb.parallel,
            rb.parallel_threshold,
        )
        return res_rb
    return _py_rhumb_segment_intersect_batch(a1, o1, a2, o2, a3, o3, a4, o4, threads=threads)


def rhumb_segment_intersections(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    lat3: float,
    lon3: float,
    lat4: float,
    lon4: float,
    *,
    ellipsoid: Ellipsoid | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return all ``0..N`` intersections of two finite ellipsoidal rhumb segments.

    Two finite shortest rhumb segments (each spanning ``|dlon| <= 180 deg``) can intersect
    0, 1, or 2 times (for example, opposing 180-degree eastward legs meeting at both
    endpoints across the antimeridian, or two pole-to-pole meridians meeting at both poles).
    Hits are returned sorted by ascending ``s1``.

    Parameters
    ----------
    lat1, lon1, lat2, lon2 : float
        Endpoints of the first finite shortest rhumb segment (degrees).
    lat3, lon3, lat4, lon4 : float
        Endpoints of the second finite shortest rhumb segment (degrees).
    ellipsoid : Ellipsoid or None, optional
        Reference ellipsoid (defaults to WGS84).

    Returns
    -------
    lats, lons, s1, s2 : ndarray of float64
        Four 1-D arrays of identical length ``N`` (``0`` if disjoint, parallel/collinear,
        degenerate, or invalid), sorted by ascending ``s1`` in meters.

    Examples
    --------
    >>> import dromic
    >>> lats, lons, s1, s2 = dromic.rhumb_segment_intersections(
    ...     0.0, 0.0, 20.0, 180.0, 20.0, -180.0, 0.0, 0.0
    ... )
    >>> (len(lats), bool(s1[0] < s1[1]))
    (2, True)
    """
    ell = _validate_ellipsoid(ellipsoid)
    a1, o1, a2, o2 = float(lat1), float(lon1), float(lat2), float(lon2)
    a3, o3, a4, o4 = float(lat3), float(lon3), float(lat4), float(lon4)
    rb = _active_bundle()
    if ell is not None:
        if rb.ell_seg_intersections_scalar is not None:
            buf = ell._nb_buf
            if buf is None:
                buf = ell._get_nb_buf(rb.pack_ellipsoid_params)
            res_ers: tuple[FloatArray, FloatArray, FloatArray, FloatArray] = (
                rb.ell_seg_intersections_scalar(a1, o1, a2, o2, a3, o3, a4, o4, buf)
            )
            return res_ers
        hits = _py_rhumb_segment_intersections_scalar(a1, o1, a2, o2, a3, o3, a4, o4, ellipsoid=ell)
    else:
        if rb.seg_intersections_scalar is not None:
            res_rs: tuple[FloatArray, FloatArray, FloatArray, FloatArray] = (
                rb.seg_intersections_scalar(a1, o1, a2, o2, a3, o3, a4, o4)
            )
            return res_rs
        hits = _py_rhumb_segment_intersections_scalar(a1, o1, a2, o2, a3, o3, a4, o4)
    k = len(hits)
    if k == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy(), empty.copy()
    return (
        np.fromiter((h.lat for h in hits), dtype=np.float64, count=k),
        np.fromiter((h.lon for h in hits), dtype=np.float64, count=k),
        np.fromiter((h.s1 for h in hits), dtype=np.float64, count=k),
        np.fromiter((h.s2 for h in hits), dtype=np.float64, count=k),
    )


__all__ = [
    "rhumb_intersect",
    "rhumb_intersect_scalar",
    "rhumb_segment_intersect",
    "rhumb_segment_intersect_scalar",
    "rhumb_segment_intersections",
]
