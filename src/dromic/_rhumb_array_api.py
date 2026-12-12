"""Zero-dependency Python Array API (`__array_namespace__`) functional rhumb kernels.

Pure functional (no `out=`, no in-place mutations, no boolean-mask setitem, no host
syncs / data-dependent Python branches) implementation of Karney's 6th-order auxiliary
latitude rhumb solver strictly targeting Array API 2023.12 primitives.

Enables zero-dependency execution on JAX (`jit` + `grad` autodiff), PyTorch (CPU/CUDA/MPS),
CuPy, Dask, and `array-api-strict` tensors while adding zero overhead to NumPy/Numba paths.

Precision notes:
- `float64` tensors achieve nanometer-level accuracy (`0 ULP` vs NumPy on IEEE-754 `float64`
  host math; `~15 nanometers` max diff under XLA `jax.jit`).
- `float32` tensors (default in PyTorch and JAX without `jax_enable_x64`) use a dtype-scaled
  zonal threshold (`smallest_normal * 1e4`) and achieve sub-meter to ~2 m precision due to
  24-bit significand resolution.
"""

from __future__ import annotations

import math
from typing import Any

from dromic._constants import (
    C_CHI_MU,
    C_CHI_PHI,
    C_MU_PHI,
    C_PHI_MU,
    WGS84_A,
    WGS84_E2,
    WGS84_RQ,
)

_PI: float = math.pi
_DEG2RAD: float = math.pi / 180.0
_RAD2DEG: float = 180.0 / math.pi

_WGS84_CP: tuple[float, float, float, float, float, float] = (
    float(C_CHI_PHI[0]),
    float(C_CHI_PHI[1]),
    float(C_CHI_PHI[2]),
    float(C_CHI_PHI[3]),
    float(C_CHI_PHI[4]),
    float(C_CHI_PHI[5]),
)
_WGS84_MP: tuple[float, float, float, float, float, float] = (
    float(C_MU_PHI[0]),
    float(C_MU_PHI[1]),
    float(C_MU_PHI[2]),
    float(C_MU_PHI[3]),
    float(C_MU_PHI[4]),
    float(C_MU_PHI[5]),
)
_WGS84_PM: tuple[float, float, float, float, float, float] = (
    float(C_PHI_MU[0]),
    float(C_PHI_MU[1]),
    float(C_PHI_MU[2]),
    float(C_PHI_MU[3]),
    float(C_PHI_MU[4]),
    float(C_PHI_MU[5]),
)
_WGS84_CM: tuple[float, float, float, float, float, float] = (
    float(C_CHI_MU[0]),
    float(C_CHI_MU[1]),
    float(C_CHI_MU[2]),
    float(C_CHI_MU[3]),
    float(C_CHI_MU[4]),
    float(C_CHI_MU[5]),
)


def _resolve_xp_and_promote(a: Any, b: Any, c: Any, d: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Discover Array API namespace from the first tensor arg and promote/broadcast all four."""
    xp: Any = None
    ref: Any = None
    for arg in (a, b, c, d):
        ns = getattr(arg, "__array_namespace__", None)
        if ns is not None and not isinstance(arg, (int, float)):
            # Prefer a non-NumPy namespace when mixed with Python/NumPy scalars
            if type(arg).__module__ != "numpy":
                xp = ns()
                ref = arg
                break
            if xp is None:
                xp = ns()
                ref = arg
    if xp is None or ref is None:
        raise TypeError("Expected at least one Array API object implementing __array_namespace__.")

    # Choose floating dtype: preserve tensor's floating dtype; promote integer tensors to float64
    dt = ref.dtype
    for arg in (a, b, c, d):
        if hasattr(arg, "__array_namespace__") and hasattr(arg, "dtype"):
            if xp.isdtype(arg.dtype, "real floating"):
                dt = arg.dtype
                if dt == xp.float64:
                    break
    if not xp.isdtype(dt, "real floating"):
        dt = xp.float64

    device = getattr(ref, "device", None)

    def _to_xp(val: Any) -> Any:
        if hasattr(val, "__array_namespace__") and type(val).__module__ == type(ref).__module__:
            return xp.astype(val, dt, copy=False)
        try:
            return xp.asarray(val, dtype=dt, device=device)
        except TypeError:
            return xp.asarray(val, dtype=dt)

    aa, bb, cc, dd = xp.broadcast_arrays(_to_xp(a), _to_xp(b), _to_xp(c), _to_xp(d))
    return xp, dt, aa, bb, cc, dd


def _sincosd_lat_xp(xp: Any, la: Any, zero: Any) -> tuple[Any, Any]:
    a = xp.abs(la)
    hi = a > 45.0
    ang = xp.where(hi, (90.0 - a) * _DEG2RAD, a * _DEG2RAD)
    sn = xp.sin(ang)
    cs = xp.cos(ang)
    s = xp.copysign(xp.where(hi, cs, sn), la)
    c = xp.where(hi, sn, cs)
    s = xp.where(s == 0.0, zero, s)
    c = xp.where(c == 0.0, zero, c)
    return s, c


def _rem360_xp(xp: Any, d: Any, zero: Any) -> Any:
    """Exact IEEE remainder in `[-180, 180]` across full float range using Array API ops."""
    big = xp.abs(d) > 1e12
    safe_small = xp.where(big, zero, d)
    rem_small = safe_small - 360.0 * xp.round(safe_small / 360.0)
    rem_big = xp.remainder(d, 360.0)
    rem_big = xp.where(
        rem_big > 180.0,
        rem_big - 360.0,
        xp.where((rem_big == 180.0) & (d < 0.0), -rem_big, rem_big),
    )
    return xp.where(big, rem_big, rem_small)


def _sincosd_xp(xp: Any, deg: Any, zero: Any) -> tuple[Any, Any]:
    r = _rem360_xp(xp, deg, zero)
    q = xp.round(r / 90.0)
    rem = (r - 90.0 * q) * _DEG2RAD
    sn = xp.sin(rem)
    cs = xp.cos(rem)
    qi = xp.remainder(q, 4.0)
    q0 = qi == 0.0
    q1 = qi == 1.0
    q2 = qi == 2.0
    s = xp.where(q0, sn, xp.where(q1, cs, xp.where(q2, -sn, -cs)))
    c = xp.where(q0, cs, xp.where(q1, -sn, xp.where(q2, -cs, sn)))
    s = xp.where(s == 0.0, zero, s)
    c = xp.where(c == 0.0, zero, c)
    return s, c


def _aux_convert_xp(
    c: tuple[float, float, float, float, float, float],
    y: Any,
    x: Any,
    c2: Any,
    s2: Any,
) -> tuple[Any, Any]:
    c1, c2_, c3, c4, c5, c6 = c
    u = 2.0 * c2
    b5 = u * c6 + c5
    b4 = u * b5 + (c4 - c6)
    b3 = u * b4 - b5 + c3
    b2 = u * b3 - b4 + c2_
    b1 = u * b2 - b3 + c1
    d = (2.0 * s2) * b1
    d2 = d * d
    s_d = d * (1.0 - d2 * (1.0 / 6.0 - d2 * (1.0 / 120.0)))
    c_d = 1.0 - d2 * (0.5 - d2 * (1.0 / 24.0))
    return y * c_d + x * s_d, x * c_d - y * s_d


def _aux_cos_xp(
    c: tuple[float, float, float, float, float, float],
    y: Any,
    x: Any,
    c2: Any,
    s2: Any,
) -> Any:
    c1, c2_, c3, c4, c5, c6 = c
    u = 2.0 * c2
    b5 = u * c6 + c5
    b4 = u * b5 + (c4 - c6)
    b3 = u * b4 - b5 + c3
    b2 = u * b3 - b4 + c2_
    b1 = u * b2 - b3 + c1
    d = (2.0 * s2) * b1
    d2 = d * d
    s_d = d * (1.0 - d2 * (1.0 / 6.0 - d2 * (1.0 / 120.0)))
    c_d = 1.0 - d2 * (0.5 - d2 * (1.0 / 24.0))
    return x * c_d - y * s_d


def _dclenshaw_xp(
    c: tuple[float, float, float, float, float, float],
    x_bar: Any,
    dx: Any,
    d2q_dx: Any,
    z_bar: Any,
    dz: Any,
) -> Any:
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


def _two_sum_xp(a: Any, b: Any) -> tuple[Any, Any]:
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


def _ang_diff_xp(xp: Any, lo1: Any, lo2: Any, a: Any, b: Any, zero: Any) -> Any:
    d_fast = a + b
    d, t = _two_sum_xp(a, b)
    big = xp.abs(d) > 180.0
    d2, t2 = _two_sum_xp(_rem360_xp(xp, d, zero), t)
    d = xp.where(big, d2, d)
    t = xp.where(big, t2, t)
    tie = (d == 0.0) | (xp.abs(d) == 180.0)
    sign_src = xp.where(t != 0.0, -t, lo2 - lo1)
    d = xp.where(tie, xp.copysign(d, sign_src), d)
    slow = d + t
    fast_ok = (d_fast > -180.0) & (d_fast < 180.0)
    return xp.where(fast_ok, xp.where(d_fast == 0.0, zero, d_fast), slow)


def _atan2d_wrap360_xp(xp: Any, y: Any, x: Any, zero: Any) -> Any:
    ay = xp.abs(y)
    ax = xp.abs(x)
    steep = ay > ax
    ang = xp.where(steep, xp.atan2(ax, ay), xp.atan2(ay, ax)) * _RAD2DEG
    neg_x = x < 0.0
    pos = xp.where(
        steep,
        xp.where(neg_x, 90.0 + ang, 90.0 - ang),
        xp.where(neg_x, 180.0 - ang, ang),
    )
    out_neg = 360.0 - pos
    out_neg = xp.where(out_neg >= 360.0, zero, out_neg)
    return xp.where(y < 0.0, out_neg, xp.where(pos == 0.0, zero, pos))


def _atan2d_lat_xp(xp: Any, y: Any, x: Any) -> Any:
    ay = xp.abs(y)
    steep = ay > x
    ang = xp.where(steep, 90.0 - xp.atan2(x, ay) * _RAD2DEG, xp.atan2(ay, x) * _RAD2DEG)
    return xp.copysign(ang, y)


def _wrap_lon180_xp(xp: Any, lo1: Any, dlon_deg: Any, zero: Any) -> Any:
    lo1_w = xp.where(xp.abs(lo1) <= 180.0, lo1, _rem360_xp(xp, lo1, zero))
    dl_w = xp.where(xp.abs(dlon_deg) <= 180.0, dlon_deg, _rem360_xp(xp, dlon_deg, zero))
    s = lo1_w + dl_w
    rem = xp.where((s >= -180.0) & (s < 180.0), s, _rem360_xp(xp, s, zero))
    c_neg180 = xp.full_like(zero, -180.0)
    rem = xp.where(rem >= 180.0, c_neg180, rem)
    return xp.where(rem == 0.0, zero, rem)


def _safe_sqrt_xp(xp: Any, v: Any, zero: Any, one: Any) -> Any:
    """Autodiff-safe sqrt: avoids `Inf -> NaN` reverse gradient at `v == 0`."""
    z = v <= 0.0
    return xp.where(z, zero, xp.sqrt(xp.where(z, one, v)))


def _inverse_core_xp(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
    *,
    need_azi: bool,
    need_dist: bool,
    a_rad: float = WGS84_A,
    e2: float = WGS84_E2,
    rq: float = WGS84_RQ,
    c_chi_phi: tuple[float, float, float, float, float, float] = _WGS84_CP,
    c_mu_phi: tuple[float, float, float, float, float, float] = _WGS84_MP,
    is_sphere: bool = False,
) -> tuple[Any, Any]:
    xp, dt, la1_in, lo1_in, la2_in, lo2_in = _resolve_xp_and_promote(lat1, lon1, lat2, lon2)
    finfo = xp.finfo(dt)
    zonal_tol = max(float(finfo.smallest_normal) * 1e4, 1e-100)

    zero = xp.zeros_like(la1_in)
    one = xp.ones_like(la1_in)
    c180 = xp.full_like(la1_in, 180.0)
    inf_arr = xp.full_like(la1_in, xp.inf)
    nan_arr = xp.full_like(la1_in, xp.nan)

    valid = (
        (xp.abs(la1_in) <= 90.0)
        & (xp.abs(la2_in) <= 90.0)
        & xp.isfinite(lo1_in)
        & xp.isfinite(lo2_in)
    )
    la1 = xp.where(valid, la1_in, zero)
    la2 = xp.where(valid, la2_in, zero)
    lo1 = xp.where(valid, lo1_in, zero)
    lo2 = xp.where(valid, lo2_in, zero)

    y1, x1 = _sincosd_lat_xp(xp, la1, zero)
    y2, x2 = _sincosd_lat_xp(xp, la2, zero)
    a_r = xp.where(xp.abs(lo1) <= 180.0, -lo1, _rem360_xp(xp, -lo1, zero))
    b_r = xp.where(xp.abs(lo2) <= 180.0, lo2, _rem360_xp(xp, lo2, zero))

    phi12 = (la2 - la1) * _DEG2RAD
    lam12 = xp.where(lo1 == lo2, zero, _ang_diff_xp(xp, lo1, lo2, a_r, b_r, zero) * _DEG2RAD)

    if is_sphere:
        xc1 = x1
        xc2 = x2
        mu12 = phi12
        chi12 = phi12
    else:
        c2_1 = (x1 - y1) * (x1 + y1)
        s2_1 = x1 * y1
        c2_2 = (x2 - y2) * (x2 + y2)
        s2_2 = x2 * y2
        xc1 = _aux_cos_xp(c_chi_phi, y1, x1, c2_1, s2_1)
        xc2 = _aux_cos_xp(c_chi_phi, y2, x2, c2_2, s2_2)
        d2 = phi12 * phi12
        small = xp.abs(phi12) < 0.05
        series = 1.0 - (d2 * (1.0 / 6.0)) * (1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0)))
        dsinc = xp.where(small, series, (y2 * x1 - y1 * x2) / xp.where(small, one, phi12))
        sin_sum = y1 * x2 + x1 * y2
        cos_sum = x1 * x2 - y1 * y2
        x_bar = c2_1 + c2_2
        dx = -4.0 * sin_sum * dsinc
        d2q_dx = (0.25 * d2) * dx
        z_bar = s2_1 + s2_2
        dz = 2.0 * cos_sum * dsinc
        chi12 = phi12 * (1.0 + _dclenshaw_xp(c_chi_phi, x_bar, dx, d2q_dx, z_bar, dz))
        mu12 = (
            phi12 * (1.0 + _dclenshaw_xp(c_mu_phi, x_bar, dx, d2q_dx, z_bar, dz))
            if need_dist
            else phi12
        )

    inv_xc1 = xp.where(xc1 == 0.0, zero, 1.0 / xp.where(xc1 == 0.0, one, xc1))
    inv_xc2 = xp.where(xc2 == 0.0, zero, 1.0 / xp.where(xc2 == 0.0, one, xc2))

    same_pole = (x1 == 0.0) & (la1 == la2)
    pole_any = (xc1 == 0.0) | (xc2 == 0.0)
    # Double-where guard on chi12 prevents tan(+-pi/2) -> sec^2 = Inf -> NaN reverse gradient
    safe_chi12 = xp.where(pole_any | same_pole, zero, chi12)
    psi_gen = xp.asinh((inv_xc1 + inv_xc2) * xp.tan(0.5 * safe_chi12))
    psi12 = xp.where(
        same_pole,
        zero,
        xp.where(pole_any, xp.copysign(inf_arr, phi12), psi_gen),
    )
    meridional = (~same_pole) & (~pole_any) & (lam12 == 0.0)
    both0 = meridional & (phi12 == 0.0)

    azi_out: Any = None
    if need_azi:
        azi_gen = xp.where(
            (psi12 == 0.0) & (lam12 == 0.0) & (~same_pole),
            zero,
            _atan2d_wrap360_xp(xp, lam12 + 0.0, psi12 + 0.0, zero),
        )
        azi = xp.where(meridional, xp.where(phi12 > 0.0, zero, c180), azi_gen)
        azi = xp.where(both0, zero, azi)
        azi_out = xp.where(valid, azi, nan_arr)

    s12_out: Any = None
    if need_dist:
        r_par = a_rad * x1 if is_sphere else a_rad * x1 / xp.sqrt(1.0 - e2 * y1 * y1)
        zonal = (xp.abs(phi12) < zonal_tol) | (psi12 == 0.0) | same_pole
        polar = xp.isinf(psi12)
        safe_psi = xp.where(zonal | polar, one, psi12)
        hyp = _safe_sqrt_xp(xp, lam12 * lam12 + safe_psi * safe_psi, zero, one)
        s_gen = rq * hyp * xp.abs(mu12 / safe_psi)
        s12 = xp.where(zonal, r_par * xp.abs(lam12), xp.where(polar, rq * xp.abs(mu12), s_gen))
        s12 = xp.where(meridional, rq * xp.abs(mu12), s12)
        s12 = xp.where(both0, zero, s12) + 0.0
        s12_out = xp.where(valid, s12, nan_arr)

    return azi_out, s12_out


def rhumb_inverse_array_api(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
    *,
    a_rad: float = WGS84_A,
    e2: float = WGS84_E2,
    rq: float = WGS84_RQ,
    c_chi_phi: tuple[float, float, float, float, float, float] = _WGS84_CP,
    c_mu_phi: tuple[float, float, float, float, float, float] = _WGS84_MP,
    is_sphere: bool = False,
) -> tuple[Any, Any]:
    """Array-API functional inverse rhumb `(azi, s12)`."""
    return _inverse_core_xp(
        lat1,
        lon1,
        lat2,
        lon2,
        need_azi=True,
        need_dist=True,
        a_rad=a_rad,
        e2=e2,
        rq=rq,
        c_chi_phi=c_chi_phi,
        c_mu_phi=c_mu_phi,
        is_sphere=is_sphere,
    )


def rhumb_distance_array_api(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
    *,
    a_rad: float = WGS84_A,
    e2: float = WGS84_E2,
    rq: float = WGS84_RQ,
    c_chi_phi: tuple[float, float, float, float, float, float] = _WGS84_CP,
    c_mu_phi: tuple[float, float, float, float, float, float] = _WGS84_MP,
    is_sphere: bool = False,
) -> Any:
    """Array-API functional distance-only rhumb `s12`."""
    _, s12 = _inverse_core_xp(
        lat1,
        lon1,
        lat2,
        lon2,
        need_azi=False,
        need_dist=True,
        a_rad=a_rad,
        e2=e2,
        rq=rq,
        c_chi_phi=c_chi_phi,
        c_mu_phi=c_mu_phi,
        is_sphere=is_sphere,
    )
    return s12


def rhumb_azimuth_array_api(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
    *,
    a_rad: float = WGS84_A,
    e2: float = WGS84_E2,
    rq: float = WGS84_RQ,
    c_chi_phi: tuple[float, float, float, float, float, float] = _WGS84_CP,
    c_mu_phi: tuple[float, float, float, float, float, float] = _WGS84_MP,
    is_sphere: bool = False,
) -> Any:
    """Array-API functional azimuth-only rhumb `azi`."""
    azi, _ = _inverse_core_xp(
        lat1,
        lon1,
        lat2,
        lon2,
        need_azi=True,
        need_dist=False,
        a_rad=a_rad,
        e2=e2,
        rq=rq,
        c_chi_phi=c_chi_phi,
        c_mu_phi=c_mu_phi,
        is_sphere=is_sphere,
    )
    return azi


def rhumb_direct_array_api(
    lat1: Any,
    lon1: Any,
    azi: Any,
    s12: Any,
    *,
    a_rad: float = WGS84_A,
    e2: float = WGS84_E2,
    rq: float = WGS84_RQ,
    c_mu_phi: tuple[float, float, float, float, float, float] = _WGS84_MP,
    c_phi_mu: tuple[float, float, float, float, float, float] = _WGS84_PM,
    c_chi_mu: tuple[float, float, float, float, float, float] = _WGS84_CM,
    is_sphere: bool = False,
) -> tuple[Any, Any]:
    """Array-API functional direct rhumb `(lat2, lon2)`."""
    xp, dt, la1_in, lo1_in, az_in, s_in = _resolve_xp_and_promote(lat1, lon1, azi, s12)
    finfo = xp.finfo(dt)
    pole_eps = 4.0 * float(finfo.eps)

    zero = xp.zeros_like(la1_in)
    one = xp.ones_like(la1_in)
    c90 = xp.full_like(la1_in, 90.0)
    c_neg90 = xp.full_like(la1_in, -90.0)
    nan_arr = xp.full_like(la1_in, xp.nan)

    valid = (xp.abs(la1_in) <= 90.0) & xp.isfinite(lo1_in) & xp.isfinite(az_in) & xp.isfinite(s_in)
    la1 = xp.where(valid, la1_in, zero)
    lo1 = xp.where(valid, lo1_in, zero)
    az = xp.where(valid, az_in, zero)
    dist = xp.where(valid, s_in, zero)

    s_azi, c_azi = _sincosd_xp(xp, az, zero)
    y_phi1, x_phi1 = _sincosd_lat_xp(xp, la1, zero)

    if is_sphere:
        y_mu1, x_mu1 = y_phi1, x_phi1
        xc1 = x_phi1
        c2_mu1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
        s2_mu1 = x_mu1 * y_mu1
    else:
        c2_p1 = (x_phi1 - y_phi1) * (x_phi1 + y_phi1)
        s2_p1 = x_phi1 * y_phi1
        y_mu1, x_mu1 = _aux_convert_xp(c_mu_phi, y_phi1, x_phi1, c2_p1, s2_p1)
        c2_mu1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
        s2_mu1 = x_mu1 * y_mu1
        xc1 = _aux_cos_xp(c_chi_mu, y_mu1, x_mu1, c2_mu1, s2_mu1)

    colat_mu = xp.atan2(x_mu1, xp.abs(y_mu1))
    dist_n = xp.where(y_mu1 >= 0.0, colat_mu, _PI - colat_mu)
    dist_s = xp.where(y_mu1 >= 0.0, _PI - colat_mu, colat_mu)

    mu12 = (dist * c_azi) / rq
    over_pole = (mu12 > dist_n + pole_eps) | (-mu12 > dist_s + pole_eps)
    safe_mu12 = xp.where(over_pole, zero, mu12)

    at_north = (~over_pole) & (safe_mu12 >= dist_n - pole_eps) & (safe_mu12 > 0.0)
    at_south = (~over_pole) & (-safe_mu12 >= dist_s - pole_eps) & (safe_mu12 < 0.0)

    s_dmu = xp.sin(safe_mu12)
    c_dmu = xp.cos(safe_mu12)
    y_mu2_raw = y_mu1 * c_dmu + x_mu1 * s_dmu
    x_mu2_raw = xp.maximum(x_mu1 * c_dmu - y_mu1 * s_dmu, zero)
    norm_fix = 1.5 - 0.5 * (x_mu2_raw * x_mu2_raw + y_mu2_raw * y_mu2_raw)
    y_mu2 = xp.where(at_north, one, xp.where(at_south, -one, y_mu2_raw * norm_fix))
    x_mu2 = xp.where(at_north | at_south, zero, x_mu2_raw * norm_fix)

    if is_sphere:
        y_phi2, x_phi2 = y_mu2, x_mu2
        xc2 = x_mu2
        chi12 = safe_mu12
    else:
        c2_mu2 = (x_mu2 - y_mu2) * (x_mu2 + y_mu2)
        s2_mu2 = x_mu2 * y_mu2
        y_phi2, x_phi2 = _aux_convert_xp(c_phi_mu, y_mu2, x_mu2, c2_mu2, s2_mu2)
        xc2 = _aux_cos_xp(c_chi_mu, y_mu2, x_mu2, c2_mu2, s2_mu2)
        d2 = safe_mu12 * safe_mu12
        small = xp.abs(safe_mu12) < 0.05
        series = 1.0 - (d2 * (1.0 / 6.0)) * (1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0)))
        dsinc = xp.where(
            small, series, (y_mu2 * x_mu1 - y_mu1 * x_mu2) / xp.where(small, one, safe_mu12)
        )
        sin_sum = y_mu1 * x_mu2 + x_mu1 * y_mu2
        cos_sum = x_mu1 * x_mu2 - y_mu1 * y_mu2
        x_bar = c2_mu1 + c2_mu2
        dx = -4.0 * sin_sum * dsinc
        d2q_dx = (0.25 * d2) * dx
        z_bar = s2_mu1 + s2_mu2
        dz = 2.0 * cos_sum * dsinc
        chi12 = safe_mu12 * (1.0 + _dclenshaw_xp(c_chi_mu, x_bar, dx, d2q_dx, z_bar, dz))

    lat2 = _atan2d_lat_xp(xp, y_phi2, x_phi2)
    lat2 = xp.where(
        safe_mu12 == 0.0, la1, xp.where(at_north, c90, xp.where(at_south, c_neg90, lat2))
    )
    lat2 = xp.where(lat2 == 0.0, zero, lat2)

    merid_or_zero = (s_azi == 0.0) | (dist == 0.0)
    polar_spiral = (~merid_or_zero) & ((xc1 == 0.0) | (xc2 == 0.0))
    zonal = (~merid_or_zero) & (~polar_spiral) & (safe_mu12 == 0.0)
    oblique = (~merid_or_zero) & (~polar_spiral) & (~zonal)

    safe_xc1 = xp.where(oblique, xc1, one)
    safe_xc2 = xp.where(oblique, xc2, one)
    safe_chi = xp.where(oblique, chi12, zero)
    safe_caz = xp.where(oblique, c_azi, one)
    psi12 = xp.asinh((1.0 / safe_xc1 + 1.0 / safe_xc2) * xp.tan(0.5 * safe_chi))
    dlon_oblique = (psi12 * (s_azi / safe_caz)) * _RAD2DEG

    r_par = a_rad * x_phi1 if is_sphere else a_rad * x_phi1 / xp.sqrt(1.0 - e2 * y_phi1 * y_phi1)
    safe_rpar = xp.where(r_par == 0.0, one, r_par)
    dlon_zonal = (dist * s_azi / safe_rpar) * _RAD2DEG

    dlon_deg = xp.where(merid_or_zero, zero, xp.where(zonal, dlon_zonal, dlon_oblique))
    lon2 = _wrap_lon180_xp(xp, lo1, dlon_deg, zero)
    lon2 = xp.where(polar_spiral, nan_arr, lon2)

    ok = valid & (~over_pole)
    return xp.where(ok, lat2, nan_arr), xp.where(ok, lon2, nan_arr)


__all__ = [
    "rhumb_azimuth_array_api",
    "rhumb_direct_array_api",
    "rhumb_distance_array_api",
    "rhumb_inverse_array_api",
]
