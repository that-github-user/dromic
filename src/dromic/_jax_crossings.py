"""Lazy zero-dependency JAX custom_vjp bindings for crossings and cross-track geometry.

This module never imports JAX unless a JAX array is passed by the caller. Primal values are
computed via ``jax.pure_callback`` using the exact NumPy/Rust engine (supporting ``jax.jit``
and ``jax.vmap``), while backward passes run purely in XLA via ``jax.vjp`` over ``dromic``'s
Array API geodesic/rhumb end-point maps.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from dromic._arrays import latitude_sine_cosine, sine_cosine
from dromic._geodesic_array_api import _ends as _geodesic_ends
from dromic._geodesic_array_api import geodesic_azimuth_array_api, geodesic_distance_array_api
from dromic._geodesic_numpy import _AT_POLE, make_geodesic_ellipsoid_params
from dromic._rhumb_array_api import (
    WGS84,
    _numbers,
    rhumb_azimuth_array_api,
    rhumb_distance_array_api,
)
from dromic._rhumb_array_api import _ends as _rhumb_ends


def is_jax_array(*values: Any) -> bool:
    """Return True if any value is a JAX Array/Tracer without ever importing JAX."""
    for v in values:
        mod = type(v).__module__
        if mod.startswith("jax.") or mod == "jaxlib.xla_extension":
            return True
    return False


def _reduce_to_shape(jnp: Any, grad: Any, target_shape: tuple[int, ...]) -> Any:
    while grad.ndim > len(target_shape):
        grad = jnp.sum(grad, axis=0)
    for axis, size in enumerate(target_shape):
        if size == 1 and grad.shape[axis] > 1:
            grad = jnp.sum(grad, axis=axis, keepdims=True)
    return grad


def _pulled_crossing_jax(
    jax: Any,
    jnp: Any,
    ellipsoid: Any,
    kind: tuple[str, str],
    saved: Sequence[Any],
    grads: Sequence[Any],
) -> tuple[Any, ...]:
    lat1, lon1, azi1, lat2, lon2, azi2, s1, s2 = saved
    b_la1, b_lo1, b_az1, b_la2, b_lo2, b_az2, b_s1, b_s2 = jnp.broadcast_arrays(
        lat1, lon1, azi1, lat2, lon2, azi2, s1, s2
    )
    m = _numbers(jnp, jnp.float64, None)
    zero, one = m.zero, m.one
    body = WGS84 if ellipsoid is None else ellipsoid._body()
    geod = make_geodesic_ellipsoid_params(body.a, body.f)
    known = jnp.isfinite(b_s1) & jnp.isfinite(b_s2)
    s1_s = jnp.where(known, b_s1, zero)
    s2_s = jnp.where(known, b_s2, zero)

    if kind[0] == "geodesic":
        (lat, _, az1_x), pull1 = jax.vjp(
            lambda la, lo, az: _geodesic_ends(m, la, lo, az, s1_s, geod), b_la1, b_lo1, b_az1
        )
        l1_azi = True
    else:
        (lat, _), pull1 = jax.vjp(
            lambda la, lo, az: _rhumb_ends(m, la, lo, az, s1_s, body), b_la1, b_lo1, b_az1
        )
        az1_x = b_az1
        l1_azi = False

    if kind[1] == "geodesic":
        (_, _, az2_x), pull2 = jax.vjp(
            lambda la, lo, az: _geodesic_ends(m, la, lo, az, s2_s, geod), b_la2, b_lo2, b_az2
        )
        l2_azi = True
    else:
        _, pull2 = jax.vjp(
            lambda la, lo, az: _rhumb_ends(m, la, lo, az, s2_s, body), b_la2, b_lo2, b_az2
        )
        az2_x = b_az2
        l2_azi = False

    y, x = latitude_sine_cosine(jnp, jnp.where(known, lat, zero))
    sin1, cos1 = sine_cosine(jnp, jnp.where(known & jnp.isfinite(az1_x), az1_x, zero), zero)
    sin2, cos2 = sine_cosine(jnp, jnp.where(known & jnp.isfinite(az2_x), az2_x, zero), zero)
    sin_th = sin2 * cos1 - cos2 * sin1
    apart = known & (sin_th != 0.0) & (x >= _AT_POLE)
    inverse = jnp.where(apart, one / jnp.where(apart, sin_th, one), zero)
    w = one / jnp.sqrt(1.0 - body.e2 * y * y)
    degree = body.a * math.pi / 180.0
    meridian = degree * (1.0 - body.e2) * w * w * w
    parallel = degree * w * jnp.where(apart, x, one)

    lat_, lon_, way1, way2 = (jnp.where(apart, g, zero) for g in grads)
    along = way1 + lat_ * cos1 / meridian + lon_ * sin1 / parallel
    north = -(along * sin2 + way2 * sin1) * inverse * meridian
    east = (way2 * cos1 + along * cos2) * inverse * parallel
    zeros = jnp.zeros_like(b_s1)
    g1 = pull1((lat_ + north, lon_ + east, zeros)) if l1_azi else pull1((lat_ + north, lon_ + east))
    g2 = pull2((-north, -east, zeros)) if l2_azi else pull2((-north, -east))
    orig_shapes = (lat1.shape, lon1.shape, azi1.shape, lat2.shape, lon2.shape, azi2.shape)
    return tuple(
        _reduce_to_shape(jnp, g, sh) for g, sh in zip((*g1, *g2), orig_shapes, strict=True)
    )


def jax_crossings(
    solve: Callable[..., Any],
    values: Sequence[Any],
    ellipsoid: Any,
    *,
    ends: bool = False,
    single: bool = True,
    kind: tuple[str, str] = ("geodesic", "rhumb"),
) -> tuple[Any, Any, Any, Any]:
    """Differentiable JAX wrapper (`custom_vjp`, `jit`, `vmap`, `grad`) for crossing solvers."""
    jax = sys.modules["jax"]
    jnp = jax.numpy

    in_dtypes = [v.dtype for v in values if hasattr(v, "dtype")]
    out_dtype = jnp.float64 if any(dt == jnp.float64 for dt in in_dtypes) else jnp.float32
    x = [jnp.asarray(v, dtype=jnp.float64) for v in values]

    if not single:
        if any(v.ndim > 0 for v in x):
            raise ValueError("All crossings of two lines need single numbers, not arrays.")
        # Eager primal evaluation determines hit count N; custom_vjp gives exact (N,) Jacobian.
        primal_np = solve(*(np.asarray(jax.lax.stop_gradient(v), dtype=np.float64) for v in x))
        n_hits = int(np.asarray(primal_np[0]).shape[0])

        def _multi_cb(*args: Any) -> tuple[Any, Any, Any, Any]:
            res = solve(*(np.asarray(a, dtype=np.float64) for a in args))
            return (
                np.asarray(res[0], dtype=np.float64),
                np.asarray(res[1], dtype=np.float64),
                np.asarray(res[2], dtype=np.float64),
                np.asarray(res[3], dtype=np.float64),
            )

        spec = tuple(jax.ShapeDtypeStruct((n_hits,), jnp.float64) for _ in range(4))
        n_others = len(x) - 6

        if ends:
            la1, lo1, la2, lo2, la3, lo3, la4, lo4 = x
            az1 = (
                geodesic_azimuth_array_api(la1, lo1, la2, lo2)
                if kind[0] == "geodesic"
                else rhumb_azimuth_array_api(la1, lo1, la2, lo2)
            )
            az2 = (
                geodesic_azimuth_array_api(la3, lo3, la4, lo4)
                if kind[1] == "geodesic"
                else rhumb_azimuth_array_api(la3, lo3, la4, lo4)
            )

            @jax.custom_vjp  # type: ignore[untyped-decorator]
            def _multi_ends_fn(
                a1: Any,
                o1: Any,
                z1: Any,
                a3: Any,
                o3: Any,
                z2: Any,
                e2a: Any,
                e2o: Any,
                e4a: Any,
                e4o: Any,
            ) -> tuple[Any, Any, Any, Any]:
                out_cb = jax.pure_callback(
                    lambda la1_, lo1_, _z1, la3_, lo3_, _z2, la2_, lo2_, la4_, lo4_: _multi_cb(
                        la1_, lo1_, la2_, lo2_, la3_, lo3_, la4_, lo4_
                    ),
                    spec,
                    a1,
                    o1,
                    z1,
                    a3,
                    o3,
                    z2,
                    e2a,
                    e2o,
                    e4a,
                    e4o,
                )
                return out_cb[0], out_cb[1], out_cb[2], out_cb[3]

            def _mfwd(*args: Any) -> tuple[Any, Any]:
                out = _multi_ends_fn(*args)
                return out, (*args[:6], out[2], out[3])

            def _mbwd(res: Any, g: Any) -> tuple[Any, ...]:
                grads6 = _pulled_crossing_jax(jax, jnp, ellipsoid, kind, res, g)
                return (*grads6, *(jnp.zeros_like(res[0]) for _ in range(4)))

            _multi_ends_fn.defvjp(_mfwd, _mbwd)
            out = _multi_ends_fn(
                la1,
                lo1,
                az1,
                la3,
                lo3,
                az2,
                jax.lax.stop_gradient(la2),
                jax.lax.stop_gradient(lo2),
                jax.lax.stop_gradient(la4),
                jax.lax.stop_gradient(lo4),
            )
            return tuple(v.astype(out_dtype) for v in out)

        @jax.custom_vjp  # type: ignore[untyped-decorator]
        def _multi_fn(*args: Any) -> tuple[Any, Any, Any, Any]:
            out_cb = jax.pure_callback(_multi_cb, spec, *args)
            return out_cb[0], out_cb[1], out_cb[2], out_cb[3]

        def _mfwd2(*args: Any) -> tuple[Any, Any]:
            out = _multi_fn(*args)
            return out, (*args[:6], out[2], out[3])

        def _mbwd2(res: Any, g: Any) -> tuple[Any, ...]:
            grads6 = _pulled_crossing_jax(jax, jnp, ellipsoid, kind, res, g)
            return (*grads6, *(jnp.zeros_like(res[0]) for _ in range(n_others)))

        _multi_fn.defvjp(_mfwd2, _mbwd2)
        out = _multi_fn(*x)
        return tuple(v.astype(out_dtype) for v in out)

    # Single-hit fixed-shape case (supports jit, vmap, grad, jacrev!)
    if ends:
        la1, lo1, la2, lo2, la3, lo3, la4, lo4 = x
        az1 = (
            geodesic_azimuth_array_api(la1, lo1, la2, lo2)
            if kind[0] == "geodesic"
            else rhumb_azimuth_array_api(la1, lo1, la2, lo2)
        )
        az2 = (
            geodesic_azimuth_array_api(la3, lo3, la4, lo4)
            if kind[1] == "geodesic"
            else rhumb_azimuth_array_api(la3, lo3, la4, lo4)
        )
        given = solve

        def solve_wrapped(
            a1: Any, o1: Any, _: Any, a3: Any, o3: Any, __: Any, a2: Any, o2: Any, a4: Any, o4: Any
        ) -> Any:
            return given(a1, o1, a2, o2, a3, o3, a4, o4)

        args_all = (
            la1,
            lo1,
            az1,
            la3,
            lo3,
            az2,
            jax.lax.stop_gradient(la2),
            jax.lax.stop_gradient(lo2),
            jax.lax.stop_gradient(la4),
            jax.lax.stop_gradient(lo4),
        )
        solve_use = solve_wrapped
    else:
        args_all = tuple(x)
        solve_use = solve

    n_others = len(args_all) - 6

    def _single_cb(*cb_args: Any) -> tuple[Any, Any, Any, Any]:
        np_args = [np.asarray(a, dtype=np.float64) for a in cb_args]
        res = solve_use(*np_args)
        b_shape = np.broadcast_shapes(*(a.shape for a in np_args))
        return (
            np.broadcast_to(np.asarray(res[0], dtype=np.float64), b_shape).copy(),
            np.broadcast_to(np.asarray(res[1], dtype=np.float64), b_shape).copy(),
            np.broadcast_to(np.asarray(res[2], dtype=np.float64), b_shape).copy(),
            np.broadcast_to(np.asarray(res[3], dtype=np.float64), b_shape).copy(),
        )

    @jax.custom_vjp  # type: ignore[untyped-decorator]
    def _single_fn(*args: Any) -> tuple[Any, Any, Any, Any]:
        b_shape = jnp.broadcast_shapes(*(a.shape for a in args))
        spec = tuple(jax.ShapeDtypeStruct(b_shape, jnp.float64) for _ in range(4))
        out_cb = jax.pure_callback(_single_cb, spec, *args, vmap_method="broadcast_all")
        return out_cb[0], out_cb[1], out_cb[2], out_cb[3]

    def _sfwd(*args: Any) -> tuple[Any, Any]:
        out = _single_fn(*args)
        return out, (*args[:6], out[2], out[3], tuple(a.shape for a in args[6:]))

    def _sbwd(res: Any, g: Any) -> tuple[Any, ...]:
        other_shapes = res[-1]
        grads6 = _pulled_crossing_jax(jax, jnp, ellipsoid, kind, res[:-1], g)
        zeros_other = tuple(jnp.zeros(sh, dtype=jnp.float64) for sh in other_shapes)
        return (*grads6, *zeros_other)

    _single_fn.defvjp(_sfwd, _sbwd)
    out = _single_fn(*args_all)
    return tuple(v.astype(out_dtype) for v in out)


def _pulled_cross_track_jax(
    jax: Any,
    jnp: Any,
    kind: str,
    clamp: bool,
    saved: Sequence[Any],
    grads: Sequence[Any],
) -> tuple[Any, ...]:
    la1, lo1, la2, lo2, la3, lo3, xtd, atd = saved
    b_la1, b_lo1, b_la2, b_lo2, b_la3, b_lo3 = jnp.broadcast_arrays(la1, lo1, la2, lo2, la3, lo3)
    m = _numbers(jnp, jnp.float64, None)
    zero, one = m.zero, m.one
    body = WGS84
    geod = make_geodesic_ellipsoid_params(body.a, body.f)

    known = jnp.isfinite(xtd) & jnp.isfinite(atd)
    gx_in = jnp.where(known, grads[0], zero)
    ga_in = jnp.where(known, grads[1], zero)
    xtd_s = jnp.where(known, xtd, zero)
    atd_s = jnp.where(known, atd, zero)

    if clamp:
        seg_len = (
            geodesic_distance_array_api(b_la1, b_lo1, b_la2, b_lo2)
            if kind == "geodesic"
            else rhumb_distance_array_api(b_la1, b_lo1, b_la2, b_lo2)
        )
        at_start = known & (atd == 0.0) & (jnp.abs(xtd) > 0.0)
        at_end = (
            known
            & (~at_start)
            & (jnp.abs(atd - seg_len) <= 1e-9 * jnp.maximum(one, seg_len))
            & (jnp.abs(xtd) > 0.0)
        )
        interior = known & (~at_start) & (~at_end)
    else:
        at_start = jnp.zeros_like(known)
        at_end = jnp.zeros_like(known)
        interior = known

    out_grads = [jnp.zeros_like(b_la1) for _ in range(6)]

    def forward_p3(
        p_la1: Any, p_lo1: Any, p_la2: Any, p_lo2: Any, s_v: Any, x_v: Any
    ) -> tuple[Any, Any]:
        azi1 = (
            geodesic_azimuth_array_api(p_la1, p_lo1, p_la2, p_lo2)
            if kind == "geodesic"
            else rhumb_azimuth_array_api(p_la1, p_lo1, p_la2, p_lo2)
        )
        if kind == "geodesic":
            lat_f, lon_f, azi_f = _geodesic_ends(m, p_la1, p_lo1, azi1, s_v, geod)
        else:
            lat_f, lon_f = _rhumb_ends(m, p_la1, p_lo1, azi1, s_v, body)
            azi_f = azi1
        lat_p3, lon_p3, _ = _geodesic_ends(m, lat_f, lon_f, azi_f + 90.0, x_v, geod)
        return lat_p3, lon_p3

    sla1 = jnp.where(interior, b_la1, zero)
    slo1 = jnp.where(interior, b_lo1, zero)
    sla2 = jnp.where(interior, b_la2, zero)
    slo2 = jnp.where(interior, b_lo2, one)
    s_safe = jnp.where(interior, atd_s, zero)
    x_safe = jnp.where(interior, xtd_s, zero)

    (p3_lat, _), vjp_fn = jax.vjp(forward_p3, sla1, slo1, sla2, slo2, s_safe, x_safe)
    _, _, _, _, j00, j01 = vjp_fn((one, zero))
    _, _, _, _, j10, j11 = vjp_fn((zero, one))
    det = j00 * j11 - j01 * j10
    _, cos_p3 = latitude_sine_cosine(jnp, jnp.where(interior, p3_lat, zero))
    ok = interior & (jnp.abs(det) > 1e-30) & (cos_p3 >= _AT_POLE) & jnp.isfinite(det)
    inv_det = jnp.where(ok, one / jnp.where(ok, det, one), zero)
    ga_i = jnp.where(ok, ga_in, zero)
    gx_i = jnp.where(ok, gx_in, zero)
    v_lat = (j11 * ga_i - j10 * gx_i) * inv_det
    v_lon = (-j01 * ga_i + j00 * gx_i) * inv_det
    g_la1, g_lo1, g_la2, g_lo2, _, _ = vjp_fn((-v_lat, -v_lon))
    for idx, g_val in enumerate((g_la1, g_lo1, g_la2, g_lo2, v_lat, v_lon)):
        out_grads[idx] = out_grads[idx] + jnp.where(ok, g_val, zero)

    if clamp:
        sgn = jnp.where(xtd_s >= 0.0, one, -one)
        _, vjp_start = jax.vjp(
            geodesic_distance_array_api,
            jnp.where(at_start, b_la1, zero),
            jnp.where(at_start, b_lo1, zero),
            jnp.where(at_start, b_la3, zero),
            jnp.where(at_start, b_lo3, one),
        )
        gs = vjp_start(jnp.where(at_start, gx_in * sgn, zero))
        out_grads[0] = out_grads[0] + jnp.where(at_start, gs[0], zero)
        out_grads[1] = out_grads[1] + jnp.where(at_start, gs[1], zero)
        out_grads[4] = out_grads[4] + jnp.where(at_start, gs[2], zero)
        out_grads[5] = out_grads[5] + jnp.where(at_start, gs[3], zero)

        _, vjp_end_x = jax.vjp(
            geodesic_distance_array_api,
            jnp.where(at_end, b_la2, zero),
            jnp.where(at_end, b_lo2, zero),
            jnp.where(at_end, b_la3, zero),
            jnp.where(at_end, b_lo3, one),
        )
        ge_x = vjp_end_x(jnp.where(at_end, gx_in * sgn, zero))
        out_grads[2] = out_grads[2] + jnp.where(at_end, ge_x[0], zero)
        out_grads[3] = out_grads[3] + jnp.where(at_end, ge_x[1], zero)
        out_grads[4] = out_grads[4] + jnp.where(at_end, ge_x[2], zero)
        out_grads[5] = out_grads[5] + jnp.where(at_end, ge_x[3], zero)

        seg_fn = geodesic_distance_array_api if kind == "geodesic" else rhumb_distance_array_api
        _, vjp_end_a = jax.vjp(
            seg_fn,
            jnp.where(at_end, b_la1, zero),
            jnp.where(at_end, b_lo1, zero),
            jnp.where(at_end, b_la2, zero),
            jnp.where(at_end, b_lo2, one),
        )
        ge_a = vjp_end_a(jnp.where(at_end, ga_in, zero))
        for idx in range(4):
            out_grads[idx] = out_grads[idx] + jnp.where(at_end, ge_a[idx], zero)

    orig_shapes = (la1.shape, lo1.shape, la2.shape, lo2.shape, la3.shape, lo3.shape)
    return tuple(_reduce_to_shape(jnp, g, sh) for g, sh in zip(out_grads, orig_shapes, strict=True))


def jax_cross_track(
    solve: Callable[..., Any],
    values: Sequence[Any],
    *,
    kind: str,
    clamp: bool,
) -> tuple[Any, Any]:
    """Differentiable JAX wrapper (`custom_vjp`, `jit`, `vmap`, `grad`) for cross-track solvers."""
    jax = sys.modules["jax"]
    jnp = jax.numpy

    in_dtypes = [v.dtype for v in values if hasattr(v, "dtype")]
    out_dtype = jnp.float64 if any(dt == jnp.float64 for dt in in_dtypes) else jnp.float32
    x = [jnp.asarray(v, dtype=jnp.float64) for v in values]

    def _ct_cb(*cb_args: Any) -> tuple[Any, Any]:
        np_args = [np.asarray(a, dtype=np.float64) for a in cb_args]
        res = solve(*np_args)
        b_shape = np.broadcast_shapes(*(a.shape for a in np_args))
        return (
            np.broadcast_to(np.asarray(res[0], dtype=np.float64), b_shape).copy(),
            np.broadcast_to(np.asarray(res[1], dtype=np.float64), b_shape).copy(),
        )

    @jax.custom_vjp  # type: ignore[untyped-decorator]
    def _ct_fn(a1: Any, o1: Any, a2: Any, o2: Any, a3: Any, o3: Any) -> tuple[Any, Any]:
        b_shape = jnp.broadcast_shapes(a1.shape, o1.shape, a2.shape, o2.shape, a3.shape, o3.shape)
        spec = (
            jax.ShapeDtypeStruct(b_shape, jnp.float64),
            jax.ShapeDtypeStruct(b_shape, jnp.float64),
        )
        out_cb = jax.pure_callback(
            _ct_cb, spec, a1, o1, a2, o2, a3, o3, vmap_method="broadcast_all"
        )
        return out_cb[0], out_cb[1]

    def _fwd(a1: Any, o1: Any, a2: Any, o2: Any, a3: Any, o3: Any) -> tuple[Any, Any]:
        out = _ct_fn(a1, o1, a2, o2, a3, o3)
        return out, (a1, o1, a2, o2, a3, o3, out[0], out[1])

    def _bwd(res: Any, g: Any) -> tuple[Any, ...]:
        return _pulled_cross_track_jax(jax, jnp, kind, clamp, res, g)

    _ct_fn.defvjp(_fwd, _bwd)
    out = _ct_fn(*x)
    return out[0].astype(out_dtype), out[1].astype(out_dtype)
