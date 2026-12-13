"""Zero-dependency Python Array API (`__array_namespace__`) functional rhumb kernels.

Pure functional (no `out=`, no in-place mutations, no boolean-mask setitem, no host
syncs / data-dependent Python branches) implementation of Karney's 6th-order auxiliary
latitude rhumb solver strictly targeting Array API 2023.12 primitives.

Enables zero-dependency execution on JAX (`jit` + `grad` autodiff), PyTorch (CPU/CUDA/MPS),
CuPy, Dask, and `array-api-strict` tensors while adding zero overhead to NumPy/Numba paths.

Key properties:
- Per-endpoint trigonometry, `rem360`, and auxiliary-latitude Clenshaw series are hoisted
  and evaluated at each input's native (unbroadcast) shape before pairwise broadcasting.
- Constant sentinels are 0-D scalar tensors rather than full-shape allocations.
- All singular operations (`sqrt`, `tan`, `atan2`, `/`) use double-`where` guards so
  reverse-mode autodiff (`jax.grad`, `torch.autograd`) never leaks `NaN` gradients on
  coincident, zonal, or polar pairs.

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

import numpy as np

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


def _resolve_xp_unbroadcast(*args: Any) -> tuple[Any, Any, Any, list[Any]]:
    """Discover Array API namespace and promote inputs without premature broadcasting."""
    xp: Any = None
    ref: Any = None
    for arg in args:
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
    for arg in args:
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

    return xp, dt, device, [_to_xp(a) for a in args]


def _scalar_xp(xp: Any, val: float, dt: Any, device: Any) -> Any:
    """Create a 0-D scalar tensor in `xp` on `(dt, device)`."""
    try:
        return xp.asarray(val, dtype=dt, device=device)
    except TypeError:
        return xp.asarray(val, dtype=dt)


def _empty_xp(xp: Any, shape: tuple[int, ...], dt: Any, device: Any) -> Any:
    """Create an empty tensor in `xp` on `(dt, device)`."""
    try:
        return xp.empty(shape, dtype=dt, device=device)
    except TypeError:
        return xp.empty(shape, dtype=dt)


def _asarray_idx_xp(xp: Any, obj: Any, device: Any) -> Any:
    """Create an integer index tensor in `xp` on `device`."""
    try:
        return xp.asarray(obj, device=device)
    except TypeError:
        return xp.asarray(obj)


def _linspace_xp(xp: Any, start: float, stop: float, num: int, dt: Any, device: Any) -> Any:
    """Create a 1-D linearly spaced tensor in `xp` on `(dt, device)`."""
    try:
        return xp.linspace(start, stop, num, dtype=dt, device=device)
    except TypeError:
        return xp.linspace(start, stop, num, dtype=dt)


def _arange_xp(xp: Any, stop: int, device: Any) -> Any:
    """Create an integer range `[0, stop)` tensor in `xp` on `device`."""
    idx_dt = getattr(xp, "int64", None)
    try:
        return xp.arange(0, stop, dtype=idx_dt, device=device)
    except TypeError:
        return xp.arange(0, stop, dtype=idx_dt)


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


def _prep_inv_endpoint_xp(
    xp: Any,
    la_in: Any,
    lo_in: Any,
    *,
    negate_lo: bool,
    zero: Any,
    one: Any,
    c_chi_phi: tuple[float, float, float, float, float, float],
    is_sphere: bool,
    need_rpar: bool,
    a_rad: float,
    e2: float,
) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, Any]:
    """Compute per-endpoint trig, Clenshaw, and `rem360` at native (unbroadcast) shape."""
    v_la = xp.abs(la_in) <= 90.0
    v_lo = xp.isfinite(lo_in)
    la = xp.where(v_la, la_in, zero)
    lo = xp.where(v_lo, lo_in, zero)
    y, x = _sincosd_lat_xp(xp, la, zero)
    lo_s = -lo if negate_lo else lo
    rem_lo = xp.where(xp.abs(lo_s) <= 180.0, lo_s, _rem360_xp(xp, lo_s, zero))
    if is_sphere:
        c2 = zero
        s2 = zero
        xc = x
    else:
        c2 = (x - y) * (x + y)
        s2 = x * y
        xc = _aux_cos_xp(c_chi_phi, y, x, c2, s2)
    inv_xc = xp.where(xc == 0.0, zero, 1.0 / xp.where(xc == 0.0, one, xc))
    if need_rpar:
        r_par = a_rad * x if is_sphere else a_rad * x / xp.sqrt(1.0 - e2 * y * y)
    else:
        r_par = zero
    return v_la, v_lo, la, lo, y, x, rem_lo, c2, s2, xc, inv_xc, r_par


def _inverse_pairwise_xp(
    xp: Any,
    *,
    valid: Any,
    la1: Any,
    lo1: Any,
    y1: Any,
    x1: Any,
    a_r: Any,
    c2_1: Any,
    s2_1: Any,
    xc1: Any,
    inv_xc1: Any,
    r_par: Any,
    la2: Any,
    lo2: Any,
    y2: Any,
    x2: Any,
    b_r: Any,
    c2_2: Any,
    s2_2: Any,
    xc2: Any,
    inv_xc2: Any,
    zero: Any,
    one: Any,
    c180: Any,
    inf_s: Any,
    nan_s: Any,
    zonal_tol: float,
    need_azi: bool,
    need_dist: bool,
    rq: float,
    c_chi_phi: tuple[float, float, float, float, float, float],
    c_mu_phi: tuple[float, float, float, float, float, float],
    is_sphere: bool,
) -> tuple[Any, Any]:
    """Pairwise rhumb inverse stage from precomputed per-endpoint state."""
    phi12 = (la2 - la1) * _DEG2RAD
    lam12 = xp.where(lo1 == lo2, zero, _ang_diff_xp(xp, lo1, lo2, a_r, b_r, zero) * _DEG2RAD)

    if is_sphere:
        mu12 = phi12
        chi12 = phi12
    else:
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

    same_pole = (x1 == 0.0) & (la1 == la2)
    pole_any = (xc1 == 0.0) | (xc2 == 0.0)
    # Double-where guard on chi12 prevents tan(+-pi/2) -> sec^2 = Inf -> NaN reverse gradient
    safe_chi12 = xp.where(pole_any | same_pole, zero, chi12)
    psi_gen = xp.asinh((inv_xc1 + inv_xc2) * xp.tan(0.5 * safe_chi12))
    psi12 = xp.where(
        same_pole,
        zero,
        xp.where(pole_any, xp.copysign(inf_s, phi12), psi_gen),
    )
    meridional = (~same_pole) & (~pole_any) & (lam12 == 0.0)
    both0 = meridional & (phi12 == 0.0)

    azi_out: Any = None
    if need_azi:
        # Double-where guard before atan2 avoids (0, 0) and (*, +-inf) NaN reverse gradients
        pole_diff = pole_any & (~same_pole)
        zero_vec = (psi12 == 0.0) & (lam12 == 0.0)
        azi_sing = pole_diff | zero_vec
        safe_lam_az = xp.where(azi_sing, zero, lam12 + 0.0)
        safe_psi_az = xp.where(azi_sing, one, psi12 + 0.0)
        azi_gen = _atan2d_wrap360_xp(xp, safe_lam_az, safe_psi_az, zero)
        azi = xp.where(meridional | pole_diff, xp.where(phi12 > 0.0, zero, c180), azi_gen)
        azi = xp.where(both0 | zero_vec, zero, azi)
        azi_out = xp.where(valid, azi, nan_s)

    s12_out: Any = None
    if need_dist:
        zonal = (xp.abs(phi12) < zonal_tol) | (psi12 == 0.0) | same_pole
        polar = xp.isinf(psi12)
        safe_psi = xp.where(zonal | polar, one, psi12)
        hyp = _safe_sqrt_xp(xp, lam12 * lam12 + safe_psi * safe_psi, zero, one)
        s_gen = rq * hyp * xp.abs(mu12 / safe_psi)
        s12 = xp.where(zonal, r_par * xp.abs(lam12), xp.where(polar, rq * xp.abs(mu12), s_gen))
        s12 = xp.where(meridional, rq * xp.abs(mu12), s12)
        s12 = xp.where(both0, zero, s12) + 0.0
        s12_out = xp.where(valid, s12, nan_s)

    return azi_out, s12_out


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
    xp, dt, device, (la1_in, lo1_in, la2_in, lo2_in) = _resolve_xp_unbroadcast(
        lat1, lon1, lat2, lon2
    )
    finfo = xp.finfo(dt)
    zonal_tol = max(float(finfo.smallest_normal) * 1e4, 1e-100)

    zero = _scalar_xp(xp, 0.0, dt, device)
    one = _scalar_xp(xp, 1.0, dt, device)
    c180 = _scalar_xp(xp, 180.0, dt, device)
    inf_s = _scalar_xp(xp, xp.inf, dt, device)
    nan_s = _scalar_xp(xp, xp.nan, dt, device)

    # Hoisted per-endpoint precomputation at native (unbroadcast) shapes
    v_la1, v_lo1, la1, lo1, y1, x1, a_r, c2_1, s2_1, xc1, inv_xc1, r_par = _prep_inv_endpoint_xp(
        xp,
        la1_in,
        lo1_in,
        negate_lo=True,
        zero=zero,
        one=one,
        c_chi_phi=c_chi_phi,
        is_sphere=is_sphere,
        need_rpar=need_dist,
        a_rad=a_rad,
        e2=e2,
    )
    v_la2, v_lo2, la2, lo2, y2, x2, b_r, c2_2, s2_2, xc2, inv_xc2, _ = _prep_inv_endpoint_xp(
        xp,
        la2_in,
        lo2_in,
        negate_lo=False,
        zero=zero,
        one=one,
        c_chi_phi=c_chi_phi,
        is_sphere=is_sphere,
        need_rpar=False,
        a_rad=a_rad,
        e2=e2,
    )

    # Combining all four validity masks also validates & establishes full broadcast shape
    valid = (v_la1 & v_lo1) & (v_la2 & v_lo2)

    return _inverse_pairwise_xp(
        xp,
        valid=valid,
        la1=la1,
        lo1=lo1,
        y1=y1,
        x1=x1,
        a_r=a_r,
        c2_1=c2_1,
        s2_1=s2_1,
        xc1=xc1,
        inv_xc1=inv_xc1,
        r_par=r_par,
        la2=la2,
        lo2=lo2,
        y2=y2,
        x2=x2,
        b_r=b_r,
        c2_2=c2_2,
        s2_2=s2_2,
        xc2=xc2,
        inv_xc2=inv_xc2,
        zero=zero,
        one=one,
        c180=c180,
        inf_s=inf_s,
        nan_s=nan_s,
        zonal_tol=zonal_tol,
        need_azi=need_azi,
        need_dist=need_dist,
        rq=rq,
        c_chi_phi=c_chi_phi,
        c_mu_phi=c_mu_phi,
        is_sphere=is_sphere,
    )


def _eval_indexed_pairs_xp(
    xp: Any,
    dt: Any,
    device: Any,
    la_in: Any,
    lo_in: Any,
    iu: Any,
    iv: Any,
    *,
    a_rad: float = WGS84_A,
    e2: float = WGS84_E2,
    rq: float = WGS84_RQ,
    c_chi_phi: tuple[float, float, float, float, float, float] = _WGS84_CP,
    c_mu_phi: tuple[float, float, float, float, float, float] = _WGS84_MP,
    is_sphere: bool = False,
) -> Any:
    """Single-pass O(M) vertex precompute + indexed pair distance evaluation."""
    finfo = xp.finfo(dt)
    zonal_tol = max(float(finfo.smallest_normal) * 1e4, 1e-100)

    zero = _scalar_xp(xp, 0.0, dt, device)
    one = _scalar_xp(xp, 1.0, dt, device)
    c180 = _scalar_xp(xp, 180.0, dt, device)
    inf_s = _scalar_xp(xp, xp.inf, dt, device)
    nan_s = _scalar_xp(xp, xp.nan, dt, device)

    v_la, v_lo, la, lo, y, x, b_r, c2, s2, xc, inv_xc, r_par = _prep_inv_endpoint_xp(
        xp,
        la_in,
        lo_in,
        negate_lo=False,
        zero=zero,
        one=one,
        c_chi_phi=c_chi_phi,
        is_sphere=is_sphere,
        need_rpar=True,
        a_rad=a_rad,
        e2=e2,
    )
    v_pt = v_la & v_lo
    a_r_all = xp.where(xp.abs(lo) <= 180.0, -lo, _rem360_xp(xp, -lo, zero))

    c2_1 = zero if is_sphere else c2[iu]
    s2_1 = zero if is_sphere else s2[iu]
    c2_2 = zero if is_sphere else c2[iv]
    s2_2 = zero if is_sphere else s2[iv]

    _, s12 = _inverse_pairwise_xp(
        xp,
        valid=v_pt[iu] & v_pt[iv],
        la1=la[iu],
        lo1=lo[iu],
        y1=y[iu],
        x1=x[iu],
        a_r=a_r_all[iu],
        c2_1=c2_1,
        s2_1=s2_1,
        xc1=xc[iu],
        inv_xc1=inv_xc[iu],
        r_par=r_par[iu],
        la2=la[iv],
        lo2=lo[iv],
        y2=y[iv],
        x2=x[iv],
        b_r=b_r[iv],
        c2_2=c2_2,
        s2_2=s2_2,
        xc2=xc[iv],
        inv_xc2=inv_xc[iv],
        zero=zero,
        one=one,
        c180=c180,
        inf_s=inf_s,
        nan_s=nan_s,
        zonal_tol=zonal_tol,
        need_azi=False,
        need_dist=True,
        rq=rq,
        c_chi_phi=c_chi_phi,
        c_mu_phi=c_mu_phi,
        is_sphere=is_sphere,
    )
    return s12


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
    """Array-API functional direct rhumb `(lat2, lon2)` with hoisted origin & azimuth setup."""
    xp, dt, device, (la1_in, lo1_in, az_in, s_in) = _resolve_xp_unbroadcast(lat1, lon1, azi, s12)
    finfo = xp.finfo(dt)
    pole_eps = 4.0 * float(finfo.eps)

    zero = _scalar_xp(xp, 0.0, dt, device)
    one = _scalar_xp(xp, 1.0, dt, device)
    c90 = _scalar_xp(xp, 90.0, dt, device)
    c_neg90 = _scalar_xp(xp, -90.0, dt, device)
    nan_s = _scalar_xp(xp, xp.nan, dt, device)

    # Hoisted per-input sanitization & trig at native (unbroadcast) shapes
    v_la1 = xp.abs(la1_in) <= 90.0
    v_lo1 = xp.isfinite(lo1_in)
    v_az = xp.isfinite(az_in)
    v_s = xp.isfinite(s_in)
    valid = (v_la1 & v_lo1) & (v_az & v_s)

    la1 = xp.where(v_la1, la1_in, zero)
    lo1 = xp.where(v_lo1, lo1_in, zero)
    az = xp.where(v_az, az_in, zero)
    dist = xp.where(v_s, s_in, zero)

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
    r_par = a_rad * x_phi1 if is_sphere else a_rad * x_phi1 / xp.sqrt(1.0 - e2 * y_phi1 * y_phi1)
    safe_rpar = xp.where(r_par == 0.0, one, r_par)

    # Broadcast stage starts here (depends on dist * c_azi)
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
    dlon_zonal = (dist * s_azi / safe_rpar) * _RAD2DEG

    dlon_deg = xp.where(merid_or_zero, zero, xp.where(zonal, dlon_zonal, dlon_oblique))
    lon2 = _wrap_lon180_xp(xp, lo1, dlon_deg, zero)
    lon2 = xp.where(polar_spiral, nan_s, lon2)

    ok = valid & (~over_pole)
    return xp.where(ok, lat2, nan_s), xp.where(ok, lon2, nan_s)


def rhumb_cdist_array_api(
    pts1: Any,
    pts2: Any,
    *,
    a_rad: float = WGS84_A,
    e2: float = WGS84_E2,
    rq: float = WGS84_RQ,
    c_chi_phi: tuple[float, float, float, float, float, float] = _WGS84_CP,
    c_mu_phi: tuple[float, float, float, float, float, float] = _WGS84_MP,
    is_sphere: bool = False,
) -> Any:
    """Array-API `(M, N)` pairwise rhumb distance matrix with O(M + N) vertex hoisting."""
    xp, dt, device, (p1, p2) = _resolve_xp_unbroadcast(pts1, pts2)
    if p1.ndim != 2 or p1.shape[1] != 2:
        raise ValueError(f"pts1 must have shape (N, 2) of (lat, lon) pairs, got {p1.shape}.")
    if p2.ndim != 2 or p2.shape[1] != 2:
        raise ValueError(f"pts2 must have shape (N, 2) of (lat, lon) pairs, got {p2.shape}.")
    if p1.shape[0] == 0 or p2.shape[0] == 0:
        return _empty_xp(xp, (p1.shape[0], p2.shape[0]), dt, device)
    _, s12 = _inverse_core_xp(
        p1[:, 0:1],
        p1[:, 1:2],
        p2[:, 0][None, :],
        p2[:, 1][None, :],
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


def rhumb_pdist_array_api(
    pts: Any,
    *,
    condensed: bool = False,
    a_rad: float = WGS84_A,
    e2: float = WGS84_E2,
    rq: float = WGS84_RQ,
    c_chi_phi: tuple[float, float, float, float, float, float] = _WGS84_CP,
    c_mu_phi: tuple[float, float, float, float, float, float] = _WGS84_MP,
    is_sphere: bool = False,
) -> Any:
    """Array-API symmetric pairwise rhumb distances with O(M) vertex hoisting."""
    xp, dt, device, (p,) = _resolve_xp_unbroadcast(pts)
    if p.ndim != 2 or p.shape[1] != 2:
        raise ValueError(f"pts must have shape (N, 2) of (lat, lon) pairs, got {p.shape}.")
    m = p.shape[0]
    if condensed:
        if m <= 1:
            return _empty_xp(xp, (0,), dt, device)
        iu_np, iv_np = np.triu_indices(m, k=1)
        iu = _asarray_idx_xp(xp, iu_np, device)
        iv = _asarray_idx_xp(xp, iv_np, device)
        return _eval_indexed_pairs_xp(
            xp,
            dt,
            device,
            p[:, 0],
            p[:, 1],
            iu,
            iv,
            a_rad=a_rad,
            e2=e2,
            rq=rq,
            c_chi_phi=c_chi_phi,
            c_mu_phi=c_mu_phi,
            is_sphere=is_sphere,
        )
    if m == 0:
        return _empty_xp(xp, (0, 0), dt, device)
    _, mat = _inverse_core_xp(
        p[:, 0:1],
        p[:, 1:2],
        p[:, 0][None, :],
        p[:, 1][None, :],
        need_azi=False,
        need_dist=True,
        a_rad=a_rad,
        e2=e2,
        rq=rq,
        c_chi_phi=c_chi_phi,
        c_mu_phi=c_mu_phi,
        is_sphere=is_sphere,
    )
    return mat


def rhumb_leg_lengths_array_api(
    lats: Any,
    lons: Any,
    *,
    a_rad: float = WGS84_A,
    e2: float = WGS84_E2,
    rq: float = WGS84_RQ,
    c_chi_phi: tuple[float, float, float, float, float, float] = _WGS84_CP,
    c_mu_phi: tuple[float, float, float, float, float, float] = _WGS84_MP,
    is_sphere: bool = False,
) -> Any:
    """Array-API vertex-hoisted rhumb leg lengths of a 1-D polyline."""
    xp, dt, device, (la, lo) = _resolve_xp_unbroadcast(lats, lons)
    if la.ndim != 1 or lo.ndim != 1 or la.shape != lo.shape:
        raise ValueError(
            f"lats and lons must be 1-D arrays of equal length, got shapes {la.shape} and "
            f"{lo.shape}."
        )
    m = la.shape[0]
    if m <= 1:
        return _empty_xp(xp, (0,), dt, device)
    return _eval_indexed_pairs_xp(
        xp,
        dt,
        device,
        la,
        lo,
        slice(0, m - 1),
        slice(1, m),
        a_rad=a_rad,
        e2=e2,
        rq=rq,
        c_chi_phi=c_chi_phi,
        c_mu_phi=c_mu_phi,
        is_sphere=is_sphere,
    )


def rhumb_path_length_array_api(
    lats: Any,
    lons: Any,
    *,
    a_rad: float = WGS84_A,
    e2: float = WGS84_E2,
    rq: float = WGS84_RQ,
    c_chi_phi: tuple[float, float, float, float, float, float] = _WGS84_CP,
    c_mu_phi: tuple[float, float, float, float, float, float] = _WGS84_MP,
    is_sphere: bool = False,
) -> Any:
    """Array-API total rhumb path length as a 0-D tensor (no GPU/JIT host sync)."""
    xp, dt, device, (la, lo) = _resolve_xp_unbroadcast(lats, lons)
    if la.ndim != 1 or lo.ndim != 1 or la.shape != lo.shape:
        raise ValueError(
            f"lats and lons must be 1-D arrays of equal length, got shapes {la.shape} and "
            f"{lo.shape}."
        )
    if la.shape[0] <= 1:
        return _scalar_xp(xp, 0.0, dt, device)
    legs = _eval_indexed_pairs_xp(
        xp,
        dt,
        device,
        la,
        lo,
        slice(0, la.shape[0] - 1),
        slice(1, la.shape[0]),
        a_rad=a_rad,
        e2=e2,
        rq=rq,
        c_chi_phi=c_chi_phi,
        c_mu_phi=c_mu_phi,
        is_sphere=is_sphere,
    )
    return xp.sum(legs)


def rhumb_intermediate_array_api(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
    *,
    n_points: int,
    include_start: bool = True,
    include_end: bool = True,
    a_rad: float = WGS84_A,
    e2: float = WGS84_E2,
    rq: float = WGS84_RQ,
    c_chi_phi: tuple[float, float, float, float, float, float] = _WGS84_CP,
    c_mu_phi: tuple[float, float, float, float, float, float] = _WGS84_MP,
    c_phi_mu: tuple[float, float, float, float, float, float] = _WGS84_PM,
    c_chi_mu: tuple[float, float, float, float, float, float] = _WGS84_CM,
    is_sphere: bool = False,
) -> tuple[Any, Any]:
    """Array-API fixed-`n_points` rhumb sampling (JIT-traceable; `max_del_s` is NumPy-only)."""
    if isinstance(n_points, bool) or not isinstance(n_points, (int, np.integer)):
        raise ValueError(f"n_points must be an int >= 0, got {n_points!r}.")
    npts = int(n_points)
    if npts < 0:
        raise ValueError(f"n_points must be >= 0, got {n_points!r}.")
    if npts == 1 and include_start and include_end:
        raise ValueError("n_points must be >= 2 when both include_start and include_end are True.")

    xp, dt, device, (la1, lo1, la2, lo2) = _resolve_xp_unbroadcast(lat1, lon1, lat2, lon2)
    if la1.ndim != 0 or lo1.ndim != 0 or la2.ndim != 0 or lo2.ndim != 0:
        raise ValueError(
            "rhumb_intermediate expects 0-D scalar endpoints for lat1, lon1, lat2, lon2."
        )
    if npts == 0:
        return _empty_xp(xp, (0,), dt, device), _empty_xp(xp, (0,), dt, device)

    azi, s12 = _inverse_core_xp(
        la1,
        lo1,
        la2,
        lo2,
        need_azi=True,
        need_dist=True,
        a_rad=a_rad,
        e2=e2,
        rq=rq,
        c_chi_phi=c_chi_phi,
        c_mu_phi=c_mu_phi,
        is_sphere=is_sphere,
    )
    i0 = 0 if include_start else 1
    i1 = 0 if include_end else 1
    n_seg = npts + i0 + i1 - 1
    frac = _linspace_xp(xp, i0 / n_seg, (n_seg - i1) / n_seg, npts, dt, device)

    # Origin & azimuth are 0-D -> hoisted setup runs once, only distance vector fans out
    lats, lons = rhumb_direct_array_api(
        la1,
        lo1,
        azi,
        s12 * frac,
        a_rad=a_rad,
        e2=e2,
        rq=rq,
        c_mu_phi=c_mu_phi,
        c_phi_mu=c_phi_mu,
        c_chi_mu=c_chi_mu,
        is_sphere=is_sphere,
    )
    if include_start or include_end:
        zero = _scalar_xp(xp, 0.0, dt, device)
        nan_s = _scalar_xp(xp, xp.nan, dt, device)
        valid_both = (
            (xp.abs(la1) <= 90.0) & (xp.abs(la2) <= 90.0) & xp.isfinite(lo1) & xp.isfinite(lo2)
        )
        idx = _arange_xp(xp, npts, device)
        if include_start:
            la1_s = xp.where(valid_both, la1, zero)
            lo1_s = xp.where(valid_both, lo1, zero)
            la1_c = xp.where(la1_s == 0.0, zero, la1_s)
            lo1_w = _wrap_lon180_xp(xp, lo1_s, zero, zero)
            is0 = idx == 0
            lats = xp.where(is0, xp.where(valid_both, la1_c, nan_s), lats)
            lons = xp.where(is0, xp.where(valid_both, lo1_w, nan_s), lons)
        if include_end:
            la2_s = xp.where(valid_both, la2, zero)
            lo2_s = xp.where(valid_both, lo2, zero)
            la2_c = xp.where(la2_s == 0.0, zero, la2_s)
            lo2_w = _wrap_lon180_xp(xp, lo2_s, zero, zero)
            is_end = idx == (npts - 1)
            lats = xp.where(is_end, xp.where(valid_both, la2_c, nan_s), lats)
            lons = xp.where(is_end, xp.where(valid_both, lo2_w, nan_s), lons)
    return lats, lons


__all__ = [
    "rhumb_azimuth_array_api",
    "rhumb_cdist_array_api",
    "rhumb_direct_array_api",
    "rhumb_distance_array_api",
    "rhumb_intermediate_array_api",
    "rhumb_inverse_array_api",
    "rhumb_leg_lengths_array_api",
    "rhumb_path_length_array_api",
    "rhumb_pdist_array_api",
]
