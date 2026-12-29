"""Crossings of geodesics and rhumb lines for PyTorch tensors.

The engine for NumPy arrays computes the crossings, also for tensors on a GPU. The derivatives need
no other way to a crossing. They are closed formulas of the crossing itself, and come in two forms:

- **In the backward pass and in forward mode**, the engine computes the slopes
  (:mod:`dromic._crossing_slopes`).
- **For derivatives of gradients and for the transformations of** ``torch.func``, operations of
  PyTorch combine the derivatives of the end points of both lines (:func:`_pulled`).

Slopes that do not exist are zero, and so are those of missing crossings.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

import numpy as np

from dromic._arrays import latitude_sine_cosine, sine_cosine
from dromic._geodesic_array_api import _ends as _geodesic_ends
from dromic._geodesic_numpy import _AT_POLE, make_geodesic_ellipsoid_params
from dromic._rhumb_array_api import WGS84, _numbers
from dromic._rhumb_array_api import _ends as _rhumb_ends
from dromic._torch import Namespace, _array, _precision, _tensors, gradient

_PLACES: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 1, 4),
    (5, 6, 7, 8, 20, 9),
    (10, 11, 12, 13, 11, 14),
    (15, 16, 17, 18, 16, 19),
)
"""For the latitude, the longitude, and both lengths, the places of the slopes for ``lat_g``,
``lon_g``, ``azi_g``, ``lat_r``, ``lon_r``, and ``azi_r``."""
_SIGNS: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, -1.0, 1.0)


class _Problem:
    """A function of the engine for crossings.

    ``solve`` takes the latitude, the longitude, and the azimuth at the start of the geodesic, those
    of the rhumb line, and then arguments without slopes. ``single`` tells whether each pair of
    lines has one result.
    """

    def __init__(self, solve: Callable[..., Any], ellipsoid: Any, single: bool) -> None:
        self.solve, self.ellipsoid, self.single = solve, ellipsoid, single

    def slopes(self, torch: Any, saved: Sequence[Any]) -> list[Any] | None:
        """The slopes from the engine, or None if PyTorch has to see the operations."""
        from dromic._geodesic import geodesic_rhumb_slopes

        arrays = [_array(torch, v) for v in saved]
        if any(v is None for v in arrays):
            return None
        lat_g, _, azi_g, lat_r, _, azi_r, s_g, s_r = arrays
        lines = lat_g, azi_g, s_g, lat_r, azi_r, s_r
        found = geodesic_rhumb_slopes(*lines, ellipsoid=self.ellipsoid)
        return [torch.from_numpy(v) for v in found]


def _pulled(torch: Any, ellipsoid: Any, saved: Sequence[Any], grads: Sequence[Any]) -> list[Any]:
    """The gradients of both lines from those of the crossings, by operations of PyTorch.

    The end points of both lines are functions of the lines and of their lengths up to the crossing.
    A small change of the lines moves these points apart, and small changes of the lengths bring
    them together again. For gradients, this means: a pair ``(north, east)`` is added at the end of
    the geodesic and taken away at the end of the rhumb line. The lengths then have no gradient.
    """
    lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_g, s_r = saved
    m = _numbers(Namespace(torch), torch.float64, s_g.device)
    xp, zero, one = m.xp, m.zero, m.one
    body = WGS84 if ellipsoid is None else ellipsoid._body()
    geod = make_geodesic_ellipsoid_params(body.a, body.f)
    known = torch.isfinite(s_g) & torch.isfinite(s_r)
    s_g, s_r = torch.where(known, s_g, zero), torch.where(known, s_r, zero)
    (lat, _, azi), geodesic = torch.func.vjp(
        lambda la, lo, az: _geodesic_ends(m, la, lo, az, s_g, geod), lat_g, lon_g, azi_g
    )
    _, rhumb = torch.func.vjp(
        lambda la, lo, az: _rhumb_ends(m, la, lo, az, s_r, body), lat_r, lon_r, azi_r
    )

    y, x = latitude_sine_cosine(xp, torch.where(known, lat, zero))
    sin_g, cos_g = sine_cosine(xp, torch.where(known, azi, zero), zero)
    sin_r, cos_r = sine_cosine(xp, torch.where(torch.isfinite(azi_r), azi_r, zero), zero)
    sin = sin_r * cos_g - cos_r * sin_g
    apart = known & (sin != 0.0) & (x >= _AT_POLE)
    inverse = torch.where(apart, one / torch.where(apart, sin, one), zero)
    # Meters per degree along the meridian and along the parallel
    w = one / torch.sqrt(1.0 - body.e2 * y * y)
    degree = body.a * np.pi / 180.0
    meridian, parallel = (
        degree * (1.0 - body.e2) * w * w * w,
        degree * w * torch.where(apart, x, one),
    )

    lat_, lon_, way_g, way_r = (
        torch.zeros_like(s_g) if v is None else torch.where(apart, v, zero) for v in grads
    )
    along = way_g + lat_ * cos_g / meridian + lon_ * sin_g / parallel
    north = -(along * sin_r + way_r * sin_g) * inverse * meridian
    east = (way_r * cos_g + along * cos_r) * inverse * parallel
    return [
        *geodesic((lat_ + north, lon_ + east, torch.zeros_like(s_g))),
        *rhumb((-north, -east)),
    ]


@lru_cache(maxsize=1)
def _crossed(torch: Any) -> Any:
    """A differentiable function for crossings."""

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
                    found = _pulled(torch, ctx.problem.ellipsoid, saved, grads)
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
                # The transpose of the gradients
                def pulled(*grads: Any) -> tuple[Any, ...]:
                    return tuple(_pulled(torch, ctx.problem.ellipsoid, saved, grads))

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
) -> Any:
    """Crossings for tensors.

    ``values`` are the arguments of ``solve``, a function for NumPy arrays. The first six are the
    starts and the azimuths of both lines. With ``ends``, the arguments are the end points of a
    geodesic and those of a rhumb line instead. Without ``single``, all results are lists of the
    crossings of one pair of lines.
    """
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
        # The end points act on the crossing through the azimuths at the first ones
        from dromic._geodesic import _get_wgs84

        body = _get_wgs84() if ellipsoid is None else ellipsoid
        la1, lo1, la2, lo2, la3, lo3, la4, lo4 = x
        lines = la1, lo1, body.geodesic_azimuth(*x[:4]), la3, lo3, body.rhumb_azimuth(*x[4:])
        given = solve

        def solve(la1: Any, lo1: Any, _: Any, la3: Any, lo3: Any, __: Any, *others: Any) -> Any:
            la2, lo2, la4, lo4 = others
            return given(la1, lo1, la2, lo2, la3, lo3, la4, lo4)

        x = [*lines, *(v.detach() for v in (la2, lo2, la4, lo4))]
    found = _crossed(torch).apply(_Problem(solve, ellipsoid, single), *x)
    return tuple(v.to(device, dtype) for v in found)


crossings: Any = _crossings
if "torch" in sys.modules:
    # Compiled functions leave their graph for the engine, whose work they cannot record
    crossings = sys.modules["torch"].compiler.disable(_crossings)
