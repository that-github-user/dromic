"""Ellipsoidal rhumb-rhumb (loxodrome-loxodrome) intersection solvers.

Completes ``dromic``'s curve-intersection triad alongside ``geodesic_intersect``
(geodesic-geodesic) and ``geodesic_rhumb_intersect`` (geodesic-rhumb), providing:

- ``rhumb_intersect`` / ``rhumb_intersect_scalar``: Primary crossing minimizing
  ``|s1| + |s2|`` over any number of revolutions about the axis.
- ``rhumb_segment_intersect`` / ``rhumb_segment_intersect_scalar``: First crossing
  (smallest ``s1 >= 0``) between two finite shortest rhumb segments.
- ``rhumb_segment_intersections``: All crossings (``0``, ``1``, or ``2``) between two
  finite shortest rhumb segments, sorted by ascending ``s1``.

In the Mercator plane rhumb lines are straight, so that their crossing has a closed form there.
Two finite sums lead back to the ellipsoid (see ``_rhumb_lines.py``). There is no iteration and no
convergence criterion.

Supports WGS84 and arbitrary oblate (``f > 0``), spherical (``f == 0``), and prolate
(``f < 0``) ellipsoids with ``|f| <= 0.01`` in both native Rust (Rayon-parallel,
``0-ULP`` ``1T == MT``) and pure-Python/NumPy backends (zero ``pyproj`` import).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple, overload

import numpy as np

from dromic._constants import WGS84_A, WGS84_F
from dromic._geodesic import _validate_ellipsoid, get_geodesic_threads
from dromic._math import _as_float64_masked_safe
from dromic._pool import run_in_ranges
from dromic._rhumb_lines import (
    Spheroid,
    all_crossings,
    nearest_crossing,
    nearest_crossings,
    segment_crossing,
    segment_crossings,
    spheroid,
)
from dromic._rhumb_numpy import _check_rhumb_threads
from dromic._types import ArrayInput, ArrayLike, FloatArray, ScalarInput

if TYPE_CHECKING:
    from dromic._ellipsoid import Ellipsoid

_F_MAX: float = 0.01
_PARALLEL_FROM: int = 2_048
_SCALAR_TYPES = (int, float, np.floating, np.integer)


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
# Pure-Python/NumPy Backend
# ---------------------------------------------------------------------------


def _body(ellipsoid: Any) -> Spheroid:
    if ellipsoid is None:
        return spheroid(WGS84_A, WGS84_F)
    a, f = float(ellipsoid.a), float(ellipsoid.f)
    if not (math.isfinite(a) and a > 0.0):
        raise ValueError(f"Equatorial radius a must be finite and > 0, got {a!r}.")
    if not abs(f) <= _F_MAX:
        raise ValueError(f"Flattening f must satisfy |f| <= {_F_MAX} (1/100), got {f!r}.")
    return spheroid(a, f)


def _workers(threads: int | None, n: int) -> int:
    if threads is not None:
        return int(threads) if n >= _PARALLEL_FROM else 1
    workers, threshold = get_geodesic_threads()
    return workers if n >= max(_PARALLEL_FROM, threshold // 4) else 1


def _batch(
    solve: Callable[[Sequence[FloatArray], Sequence[FloatArray], Spheroid], None],
    columns: Sequence[FloatArray],
    ellipsoid: Any,
    threads: int | None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """The four results of ``solve`` for arrays that are broadcast against each other."""
    arrays = np.broadcast_arrays(*columns)
    shape, n = arrays[0].shape, int(arrays[0].size)
    lat, lon, s1, s2 = (np.empty(shape, dtype=np.float64) for _ in range(4))
    if n == 0:
        return lat, lon, s1, s2
    body = _body(ellipsoid)
    x = [np.ascontiguousarray(v, dtype=np.float64).reshape(-1) for v in arrays]
    y = [v.reshape(-1) for v in (lat, lon, s1, s2)]
    run_in_ranges(
        lambda part: solve([v[part] for v in x], [v[part] for v in y], body),
        n,
        _workers(threads, n),
    )
    return lat, lon, s1, s2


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

    Rhumb lines are straight in the Mercator plane, so that the crossing has a closed form.
    Among the crossings for all numbers of revolutions about the axis, the one with the
    smallest ``|s1| + |s2|`` is returned.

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
        return nearest_crossing(a1, o1, z1, a2, o2, z2, _body(ell))
    if rb.intersect_scalar is not None:
        res_rs: tuple[float, float, float, float] = rb.intersect_scalar(a1, o1, z1, a2, o2, z2)
        return res_rs
    return nearest_crossing(a1, o1, z1, a2, o2, z2, _body(None))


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

    Solves scalar or NumPy-broadcasted problems. Rhumb lines are straight in the Mercator
    plane, so that the crossing has a closed form, and two finite sums lead back to the
    ellipsoid. Among the crossings for all numbers of revolutions about the axis, the one with
    the smallest ``|s1| + |s2|`` is returned. Dispatches to native Rayon-parallel Rust in
    ``'rust'`` mode and pure-Python/NumPy otherwise.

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

    lines_rr = (lat1, lon1, azi1, lat2, lon2, azi2)
    from dromic._geodesic import _is_jax_array, _tensor_crossings
    from dromic._torch import is_tensor as _is_tensor_rr

    if _is_tensor_rr(*lines_rr) or _is_jax_array(*lines_rr):
        from functools import partial as _partial

        return _tensor_crossings(
            _partial(rhumb_intersect, ellipsoid=ell, threads=threads),
            lines_rr,
            ell,
            kind=("rhumb", "rhumb"),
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
        return _batch(nearest_crossings, (a1, o1, z1, a2, o2, z2), ell, threads)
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
    return _batch(nearest_crossings, (a1, o1, z1, a2, o2, z2), None, threads)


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
        return segment_crossing(a1, o1, a2, o2, a3, o3, a4, o4, body=_body(ell))
    if rb.seg_intersect_scalar is not None:
        res_rs: tuple[float, float, float, float] = rb.seg_intersect_scalar(
            a1, o1, a2, o2, a3, o3, a4, o4
        )
        return res_rs
    return segment_crossing(a1, o1, a2, o2, a3, o3, a4, o4, body=_body(None))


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

    ends_rr = (lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4)
    from dromic._geodesic import _is_jax_array, _tensor_crossings
    from dromic._torch import is_tensor as _is_tensor_rrs

    if _is_tensor_rrs(*ends_rr) or _is_jax_array(*ends_rr):
        from functools import partial as _partial

        return _tensor_crossings(
            _partial(rhumb_segment_intersect, ellipsoid=ell, threads=threads),
            ends_rr,
            ell,
            ends=True,
            kind=("rhumb", "rhumb"),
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
        return _batch(segment_crossings, (a1, o1, a2, o2, a3, o3, a4, o4), ell, threads)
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
    return _batch(segment_crossings, (a1, o1, a2, o2, a3, o3, a4, o4), None, threads)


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
    ends_rra = (lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4)
    from dromic._geodesic import _is_jax_array, _tensor_crossings
    from dromic._torch import is_tensor as _is_tensor_rra

    if _is_tensor_rra(*ends_rra) or _is_jax_array(*ends_rra):
        from functools import partial as _partial

        return _tensor_crossings(
            _partial(rhumb_segment_intersections, ellipsoid=ell),
            ends_rra,
            ell,
            ends=True,
            single=False,
            kind=("rhumb", "rhumb"),
        )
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
        hits = all_crossings(a1, o1, a2, o2, a3, o3, a4, o4, body=_body(ell))
    else:
        if rb.seg_intersections_scalar is not None:
            res_rs: tuple[FloatArray, FloatArray, FloatArray, FloatArray] = (
                rb.seg_intersections_scalar(a1, o1, a2, o2, a3, o3, a4, o4)
            )
            return res_rs
        hits = all_crossings(a1, o1, a2, o2, a3, o3, a4, o4, body=_body(None))
    lat, lon, s1, s2 = (np.array([hit[i] for hit in hits], dtype=np.float64) for i in range(4))
    return lat, lon, s1, s2


__all__ = [
    "rhumb_intersect",
    "rhumb_intersect_scalar",
    "rhumb_segment_intersect",
    "rhumb_segment_intersect_scalar",
    "rhumb_segment_intersections",
]
