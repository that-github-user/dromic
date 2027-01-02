"""Crossings and cross-track geometry for PyTorch tensors, with exact closed-form gradients.

Supports:
- Geodesic-rhumb crossings (`geodesic_rhumb_*`)
- Two-geodesic crossings (`geodesic_intersect`, `geodesic_segment_intersect`,
  `geodesic_intersections_within`)
- Rhumb-rhumb crossings (`rhumb_intersect`, `rhumb_segment_intersect`,
  `rhumb_segment_intersections`)
- Geodesic and rhumb cross-track / along-track (`geodesic_cross_track`, `rhumb_cross_track`, both
  `clamp=False` and `clamp=True`)

The NumPy/Rust engine computes primal values (also for GPU tensors), while gradients use exact
closed-form crossing slopes (first-order CPU backward/JVP) or pure-PyTorch implicit-function
pullbacks (GPU, higher-order derivatives, and `torch.func` transforms). Slopes that do not exist
are zero, and so are those of missing crossings.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from functools import lru_cache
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
from dromic._torch import Namespace, _array, _precision, _tensors, gradient

_PLACES: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 1, 4),
    (5, 6, 7, 8, 20, 9),
    (10, 11, 12, 13, 11, 14),
    (15, 16, 17, 18, 16, 19),
)
"""For the latitude, the longitude, and both lengths, the places of the slopes for ``lat_1``,
``lon_1``, ``azi_1``, ``lat_2``, ``lon_2``, and ``azi_2``."""
_SIGNS: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, -1.0, 1.0)


class _Problem:
    """A crossing solver of the engine for PyTorch tensors."""

    def __init__(
        self,
        solve: Callable[..., Any],
        ellipsoid: Any,
        single: bool,
        kind: tuple[str, str] = ("geodesic", "rhumb"),
    ) -> None:
        self.solve = solve
        self.ellipsoid = ellipsoid
        self.single = single
        self.kind = kind

    def slopes(self, torch: Any, saved: Sequence[Any]) -> list[Any] | None:
        """The 21 closed-form slopes from the engine, or None if PyTorch must trace operations."""
        arrays = [_array(torch, v) for v in saved]
        if any(v is None for v in arrays):
            return None
        lat1, _, azi1, lat2, _, azi2, s1, s2 = arrays
        lines = (lat1, azi1, s1, lat2, azi2, s2)
        if self.kind == ("geodesic", "rhumb"):
            from dromic._geodesic import geodesic_rhumb_slopes

            found = geodesic_rhumb_slopes(*lines, ellipsoid=self.ellipsoid)
        elif self.kind == ("geodesic", "geodesic"):
            from dromic._crossing_slopes import geodesic_geodesic_slopes_numpy

            body = WGS84 if self.ellipsoid is None else self.ellipsoid._body()
            found = geodesic_geodesic_slopes_numpy(*lines, ell=body)
        else:
            from dromic._crossing_slopes import rhumb_rhumb_slopes_numpy

            body = WGS84 if self.ellipsoid is None else self.ellipsoid._body()
            found = rhumb_rhumb_slopes_numpy(*lines, ell=body)
        return [torch.from_numpy(v) for v in found]


def _pulled(
    torch: Any,
    ellipsoid: Any,
    saved: Sequence[Any],
    grads: Sequence[Any],
    kind: tuple[str, str] = ("geodesic", "rhumb"),
) -> list[Any]:
    """Pull back crossing gradients to both curves via pure PyTorch operations.

    Supports ``("geodesic", "rhumb")``, ``("geodesic", "geodesic")``, and ``("rhumb", "rhumb")``
    curves, including higher-order derivatives and ``torch.func`` transformations.
    """
    lat1, lon1, azi1, lat2, lon2, azi2, s1, s2 = saved
    m = _numbers(Namespace(torch), torch.float64, s1.device)
    xp, zero, one = m.xp, m.zero, m.one
    body = WGS84 if ellipsoid is None else ellipsoid._body()
    geod = make_geodesic_ellipsoid_params(body.a, body.f)
    known = torch.isfinite(s1) & torch.isfinite(s2)
    s1_s, s2_s = torch.where(known, s1, zero), torch.where(known, s2, zero)

    if kind[0] == "geodesic":
        (lat, _, az1_x), pull1 = torch.func.vjp(
            lambda la, lo, az: _geodesic_ends(m, la, lo, az, s1_s, geod), lat1, lon1, azi1
        )
        line1_has_azi = True
    else:
        (lat, _), pull1 = torch.func.vjp(
            lambda la, lo, az: _rhumb_ends(m, la, lo, az, s1_s, body), lat1, lon1, azi1
        )
        az1_x = azi1
        line1_has_azi = False

    if kind[1] == "geodesic":
        (_, _, az2_x), pull2 = torch.func.vjp(
            lambda la, lo, az: _geodesic_ends(m, la, lo, az, s2_s, geod), lat2, lon2, azi2
        )
        line2_has_azi = True
    else:
        _, pull2 = torch.func.vjp(
            lambda la, lo, az: _rhumb_ends(m, la, lo, az, s2_s, body), lat2, lon2, azi2
        )
        az2_x = azi2
        line2_has_azi = False

    y, x = latitude_sine_cosine(xp, torch.where(known, lat, zero))
    sin1, cos1 = sine_cosine(xp, torch.where(known & torch.isfinite(az1_x), az1_x, zero), zero)
    sin2, cos2 = sine_cosine(xp, torch.where(known & torch.isfinite(az2_x), az2_x, zero), zero)
    sin_th = sin2 * cos1 - cos2 * sin1
    apart = known & (sin_th != 0.0) & (x >= _AT_POLE)
    inverse = torch.where(apart, one / torch.where(apart, sin_th, one), zero)
    # Meters per degree along the meridian and along the parallel at the crossing
    w = one / torch.sqrt(1.0 - body.e2 * y * y)
    degree = body.a * np.pi / 180.0
    meridian = degree * (1.0 - body.e2) * w * w * w
    parallel = degree * w * torch.where(apart, x, one)

    lat_, lon_, way1, way2 = (
        torch.zeros_like(s1) if v is None else torch.where(apart, v, zero) for v in grads
    )
    along = way1 + lat_ * cos1 / meridian + lon_ * sin1 / parallel
    north = -(along * sin2 + way2 * sin1) * inverse * meridian
    east = (way2 * cos1 + along * cos2) * inverse * parallel
    zeros = torch.zeros_like(s1)
    g1 = (
        pull1((lat_ + north, lon_ + east, zeros))
        if line1_has_azi
        else pull1((lat_ + north, lon_ + east))
    )
    g2 = pull2((-north, -east, zeros)) if line2_has_azi else pull2((-north, -east))
    return [*g1, *g2]


@lru_cache(maxsize=1)
def _crossed(torch: Any) -> Any:
    """A differentiable function for crossings of two geodesics, two rhumb lines, or one of each."""

    class Crossed(torch.autograd.Function):  # type: ignore[misc]
        @staticmethod
        def forward(problem: _Problem, *x: Any) -> Any:
            return _tensors(torch, problem.solve(*(v.detach().numpy() for v in x)), torch.float64)

        @staticmethod
        def setup_context(ctx: Any, inputs: Any, outputs: Any) -> None:
            ctx.problem, ctx.others = inputs[0], len(inputs) - 7
            saved = *inputs[1:7], *outputs[2:]
            ctx.save_for_backward(*saved)
            ctx.save_for_forward(*saved)
            ctx.set_materialize_grads(False)

        @staticmethod
        def backward(ctx: Any, *grads: Any) -> Any:
            saved, found = ctx.saved_tensors, [None] * 6
            if any(grad is not None for grad in grads):
                slopes = None if torch.is_grad_enabled() else ctx.problem.slopes(torch, saved)
                if slopes is None:
                    found = _pulled(torch, ctx.problem.ellipsoid, saved, grads, ctx.problem.kind)
                else:
                    for k, need in enumerate(ctx.needs_input_grad[1:7]):
                        if need:
                            pairs = zip(grads, _PLACES, strict=True)
                            terms = [(v, slopes[at[k]]) for v, at in pairs if v is not None]
                            found[k] = gradient(torch, saved[k], terms, _SIGNS[k])
            return None, *found, *(None,) * ctx.others

        @staticmethod
        def jvp(ctx: Any, _: Any, *tangents: Any) -> Any:
            saved = ctx.saved_tensors
            slopes = ctx.problem.slopes(torch, saved)
            if slopes is None:

                def pulled(*grads: Any) -> tuple[Any, ...]:
                    return tuple(
                        _pulled(torch, ctx.problem.ellipsoid, saved, grads, ctx.problem.kind)
                    )

                _, pushed = torch.func.vjp(pulled, *(torch.zeros_like(saved[6]) for _ in range(4)))
                pairs = zip(saved, tangents[:6], strict=False)
                return pushed(tuple(torch.zeros_like(x) if v is None else v for x, v in pairs))
            found = []
            for places in _PLACES:
                terms = zip(tangents, places, _SIGNS, strict=False)
                whole = torch.zeros_like(saved[6])
                for v, place, sign in terms:
                    whole = whole if v is None else whole + sign * slopes[place] * v
                found.append(whole)
            return tuple(found)

        @staticmethod
        def vmap(info: Any, in_dims: Any, problem: _Problem, *x: Any) -> Any:
            if not problem.single:
                raise NotImplementedError(
                    "torch.func.vmap needs results with a fixed shape, but the number of crossings "
                    "differs from pair to pair."
                )
            dims = in_dims[1:]
            rank = max(v.ndim - (dim is not None) for v, dim in zip(x, dims, strict=True))
            lines = []
            for v, dim in zip(x, dims, strict=True):
                if dim is not None:
                    v = v.movedim(dim, 0)
                    v = v.reshape(v.shape[0], *(1,) * (rank + 1 - v.ndim), *v.shape[1:])
                lines.append(v)
            return Crossed.apply(problem, *lines), (0, 0, 0, 0)

    return Crossed


def _crossings(
    solve: Callable[..., Any],
    values: Sequence[Any],
    ellipsoid: Any,
    *,
    ends: bool = False,
    single: bool = True,
    kind: tuple[str, str] = ("geodesic", "rhumb"),
) -> Any:
    """Crossings for PyTorch tensors."""
    torch = sys.modules["torch"]
    tensors = [value for value in values if isinstance(value, torch.Tensor)]
    device = next((x.device for x in tensors if x.device.type != "cpu"), tensors[0].device)
    dtype = _precision(torch, values, device)
    x = [
        value.to("cpu", torch.float64).resolve_neg()
        if isinstance(value, torch.Tensor)
        else torch.from_numpy(np.array(value, dtype=np.float64))
        for value in values
    ]
    arrays = [_array(torch, v) for v in x]
    if not single and any(v.ndim > 0 for v in x):
        raise ValueError("All crossings of two lines need single numbers, not lists of them.")
    plain = all(v is not None for v in arrays)
    if plain and not (torch.is_grad_enabled() and any(v.requires_grad for v in x)):
        found = _tensors(torch, solve(*arrays), dtype)
        return found if device.type == "cpu" else tuple(v.to(device) for v in found)
    if ends:
        from dromic._geodesic import _get_wgs84

        body = _get_wgs84() if ellipsoid is None else ellipsoid
        la1, lo1, la2, lo2, la3, lo3, la4, lo4 = x
        az1 = body.geodesic_azimuth(*x[:4]) if kind[0] == "geodesic" else body.rhumb_azimuth(*x[:4])
        az2 = body.geodesic_azimuth(*x[4:]) if kind[1] == "geodesic" else body.rhumb_azimuth(*x[4:])
        lines = (la1, lo1, az1, la3, lo3, az2)
        given = solve

        def solve(la1: Any, lo1: Any, _: Any, la3: Any, lo3: Any, __: Any, *others: Any) -> Any:
            la2_, lo2_, la4_, lo4_ = others
            return given(la1, lo1, la2_, lo2_, la3, lo3, la4_, lo4_)

        x = [*lines, *(v.detach() for v in (la2, lo2, la4, lo4))]
    found = _crossed(torch).apply(_Problem(solve, ellipsoid, single, kind), *x)
    return tuple(v.to(device, dtype) for v in found)


# ---------------------------------------------------------------------------
# Cross-Track / Along-Track Exact Implicit Differentiation (PyTorch)
# ---------------------------------------------------------------------------


class _CrossTrackProblem:
    def __init__(self, solve: Callable[..., Any], kind: str, clamp: bool) -> None:
        self.solve = solve
        self.kind = kind
        self.clamp = clamp


def _reduce_grad_to_shape(torch: Any, grad: Any, target: Any) -> Any:
    """Sum broadcasted gradient axes back to ``target.shape``."""
    while grad.ndim > target.ndim:
        grad = grad.sum(dim=0)
    for axis, size in enumerate(target.shape):
        if size == 1 and grad.shape[axis] > 1:
            grad = grad.sum(dim=axis, keepdim=True)
    return grad


def _pulled_cross_track(
    torch: Any,
    kind: str,
    clamp: bool,
    saved: Sequence[Any],
    grads: Sequence[Any],
) -> list[Any]:
    """Exact implicit-function VJP for geodesic & rhumb cross-track (`clamp=False` or `True`)."""
    la1, lo1, la2, lo2, la3, lo3, xtd, atd = saved
    b_la1, b_lo1, b_la2, b_lo2, b_la3, b_lo3 = torch.broadcast_tensors(la1, lo1, la2, lo2, la3, lo3)
    m = _numbers(Namespace(torch), torch.float64, xtd.device)
    xp, zero, one = m.xp, m.zero, m.one
    body = WGS84
    geod = make_geodesic_ellipsoid_params(body.a, body.f)

    known = torch.isfinite(xtd) & torch.isfinite(atd)
    gx_in = torch.zeros_like(xtd) if grads[0] is None else torch.where(known, grads[0], zero)
    ga_in = torch.zeros_like(atd) if grads[1] is None else torch.where(known, grads[1], zero)
    xtd_s = torch.where(known, xtd, zero)
    atd_s = torch.where(known, atd, zero)

    if clamp:
        seg_len = (
            geodesic_distance_array_api(b_la1, b_lo1, b_la2, b_lo2)
            if kind == "geodesic"
            else rhumb_distance_array_api(b_la1, b_lo1, b_la2, b_lo2)
        )
        at_start = known & (atd == 0.0) & (torch.abs(xtd) > 0.0)
        at_end = (
            known
            & (~at_start)
            & (torch.abs(atd - seg_len) <= 1e-9 * torch.maximum(one, seg_len))
            & (torch.abs(xtd) > 0.0)
        )
        interior = known & (~at_start) & (~at_end)
    else:
        at_start = torch.zeros_like(known)
        at_end = torch.zeros_like(known)
        interior = known

    out_grads = [torch.zeros_like(b_la1) for _ in range(6)]

    # 1. Interior foot: F(la1, lo1, la2, lo2, s, x) = (lat3, lon3)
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

    # Guard degenerate inputs on non-interior lanes so vjp never sees NaN
    sla1 = torch.where(interior, b_la1, zero)
    slo1 = torch.where(interior, b_lo1, zero)
    sla2 = torch.where(interior, b_la2, zero)
    slo2 = torch.where(interior, b_lo2, one)
    s_safe = torch.where(interior, atd_s, zero)
    x_safe = torch.where(interior, xtd_s, zero)

    (p3_lat, _), vjp_fn = torch.func.vjp(forward_p3, sla1, slo1, sla2, slo2, s_safe, x_safe)
    # Two rows of J = d(lat3, lon3)/d(s, x)
    _, _, _, _, j00, j01 = vjp_fn((one, zero))
    _, _, _, _, j10, j11 = vjp_fn((zero, one))
    det = j00 * j11 - j01 * j10
    _, cos_p3 = latitude_sine_cosine(xp, torch.where(interior, p3_lat, zero))
    ok = interior & (torch.abs(det) > 1e-30) & (cos_p3 >= _AT_POLE) & torch.isfinite(det)
    inv_det = torch.where(ok, one / torch.where(ok, det, one), zero)
    ga_i = torch.where(ok, ga_in, zero)
    gx_i = torch.where(ok, gx_in, zero)
    v_lat = (j11 * ga_i - j10 * gx_i) * inv_det
    v_lon = (-j01 * ga_i + j00 * gx_i) * inv_det
    g_la1, g_lo1, g_la2, g_lo2, _, _ = vjp_fn((-v_lat, -v_lon))
    for idx, g_val in enumerate((g_la1, g_lo1, g_la2, g_lo2, v_lat, v_lon)):
        out_grads[idx] = out_grads[idx] + torch.where(ok, g_val, zero)

    # 2. Clamped at start P1: xtd = sign(xtd) * geodesic_distance(P1, P3), atd = 0
    if clamp:
        sgn = torch.where(xtd_s >= 0.0, one, -one)
        _, vjp_start = torch.func.vjp(
            geodesic_distance_array_api,
            torch.where(at_start, b_la1, zero),
            torch.where(at_start, b_lo1, zero),
            torch.where(at_start, b_la3, zero),
            torch.where(at_start, b_lo3, one),
        )
        gs = vjp_start(torch.where(at_start, gx_in * sgn, zero))
        out_grads[0] = out_grads[0] + torch.where(at_start, gs[0], zero)
        out_grads[1] = out_grads[1] + torch.where(at_start, gs[1], zero)
        out_grads[4] = out_grads[4] + torch.where(at_start, gs[2], zero)
        out_grads[5] = out_grads[5] + torch.where(at_start, gs[3], zero)

        # 3. Clamped at end P2: xtd = sign(xtd) * geodesic_distance(P2, P3), atd = seg_len(P1, P2)
        _, vjp_end_x = torch.func.vjp(
            geodesic_distance_array_api,
            torch.where(at_end, b_la2, zero),
            torch.where(at_end, b_lo2, zero),
            torch.where(at_end, b_la3, zero),
            torch.where(at_end, b_lo3, one),
        )
        ge_x = vjp_end_x(torch.where(at_end, gx_in * sgn, zero))
        out_grads[2] = out_grads[2] + torch.where(at_end, ge_x[0], zero)
        out_grads[3] = out_grads[3] + torch.where(at_end, ge_x[1], zero)
        out_grads[4] = out_grads[4] + torch.where(at_end, ge_x[2], zero)
        out_grads[5] = out_grads[5] + torch.where(at_end, ge_x[3], zero)

        seg_fn = geodesic_distance_array_api if kind == "geodesic" else rhumb_distance_array_api
        _, vjp_end_a = torch.func.vjp(
            seg_fn,
            torch.where(at_end, b_la1, zero),
            torch.where(at_end, b_lo1, zero),
            torch.where(at_end, b_la2, zero),
            torch.where(at_end, b_lo2, one),
        )
        ge_a = vjp_end_a(torch.where(at_end, ga_in, zero))
        for idx in range(4):
            out_grads[idx] = out_grads[idx] + torch.where(at_end, ge_a[idx], zero)

    orig = (la1, lo1, la2, lo2, la3, lo3)
    return [_reduce_grad_to_shape(torch, g, t) for g, t in zip(out_grads, orig, strict=True)]


@lru_cache(maxsize=1)
def _cross_track_fn(torch: Any) -> Any:
    class CrossTrackFn(torch.autograd.Function):  # type: ignore[misc]
        @staticmethod
        def forward(problem: _CrossTrackProblem, *x: Any) -> Any:
            return _tensors(torch, problem.solve(*(v.detach().numpy() for v in x)), torch.float64)

        @staticmethod
        def setup_context(ctx: Any, inputs: Any, outputs: Any) -> None:
            ctx.problem = inputs[0]
            saved = (*inputs[1:7], outputs[0], outputs[1])
            ctx.save_for_backward(*saved)
            ctx.save_for_forward(*saved)
            ctx.set_materialize_grads(False)

        @staticmethod
        def backward(ctx: Any, *grads: Any) -> Any:
            if not any(g is not None for g in grads):
                return (None,) * 7
            found = _pulled_cross_track(
                torch, ctx.problem.kind, ctx.problem.clamp, ctx.saved_tensors, grads
            )
            return None, *(
                g if need else None
                for g, need in zip(found, ctx.needs_input_grad[1:7], strict=True)
            )

        @staticmethod
        def jvp(ctx: Any, _: Any, *tangents: Any) -> Any:
            saved = ctx.saved_tensors

            def pulled(*grads: Any) -> tuple[Any, ...]:
                return tuple(
                    _pulled_cross_track(torch, ctx.problem.kind, ctx.problem.clamp, saved, grads)
                )

            _, pushed = torch.func.vjp(
                pulled, torch.zeros_like(saved[6]), torch.zeros_like(saved[7])
            )
            t_in = tuple(
                torch.zeros_like(s) if t is None else t
                for s, t in zip(saved[:6], tangents[:6], strict=True)
            )
            return pushed(t_in)

        @staticmethod
        def vmap(info: Any, in_dims: Any, problem: _CrossTrackProblem, *x: Any) -> Any:
            dims = in_dims[1:]
            rank = max(v.ndim - (dim is not None) for v, dim in zip(x, dims, strict=True))
            lines = []
            for v, dim in zip(x, dims, strict=True):
                if dim is not None:
                    v = v.movedim(dim, 0)
                    v = v.reshape(v.shape[0], *(1,) * (rank + 1 - v.ndim), *v.shape[1:])
                lines.append(v)
            return CrossTrackFn.apply(problem, *lines), (0, 0)

    return CrossTrackFn


def _cross_track_torch(
    solve: Callable[..., Any],
    values: Sequence[Any],
    *,
    kind: str,
    clamp: bool,
) -> Any:
    torch = sys.modules["torch"]
    tensors = [value for value in values if isinstance(value, torch.Tensor)]
    device = next((x.device for x in tensors if x.device.type != "cpu"), tensors[0].device)
    dtype = _precision(torch, values, device)
    x = [
        value.to("cpu", torch.float64).resolve_neg()
        if isinstance(value, torch.Tensor)
        else torch.from_numpy(np.array(value, dtype=np.float64))
        for value in values
    ]
    arrays = [_array(torch, v) for v in x]
    plain = all(v is not None for v in arrays)
    if plain and not (torch.is_grad_enabled() and any(v.requires_grad for v in x)):
        found = _tensors(torch, solve(*arrays), dtype)
        return found if device.type == "cpu" else tuple(v.to(device) for v in found)
    found = _cross_track_fn(torch).apply(_CrossTrackProblem(solve, kind, clamp), *x)
    return tuple(v.to(device, dtype) for v in found)


crossings: Any = _crossings
cross_track_torch: Any = _cross_track_torch
if "torch" in sys.modules:
    crossings = sys.modules["torch"].compiler.disable(_crossings)
    cross_track_torch = sys.modules["torch"].compiler.disable(_cross_track_torch)
