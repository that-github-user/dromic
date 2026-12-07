"""Fast, accurate, vectorized WGS84 rhumb line and geodesic calculations."""

from __future__ import annotations

import contextlib
import contextvars
import math
import threading
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from typing import Any, Literal, NamedTuple, Protocol, overload

import numpy as np
from numpy.typing import NDArray

from dromic._geodesic import (
    _check_intermediate_args,
    _check_intermediate_endpoints,
    geodesic_azimuth,
    geodesic_azimuth_scalar,
    geodesic_cross_track,
    geodesic_cross_track_scalar,
    geodesic_direct,
    geodesic_direct_scalar,
    geodesic_distance,
    geodesic_distance_scalar,
    geodesic_intermediate,
    geodesic_inverse,
    geodesic_inverse_scalar,
    geodesic_leg_lengths,
    geodesic_path_length,
    geodesic_polygon_area_perimeter,
    get_geodesic_threads,
    set_geodesic_threads,
)
from dromic._lines import (
    GeodesicLine,
    RhumbLine,
    RhumbPoint,
    _set_lines_context_getter,
    _set_lines_numba_kernels,
)
from dromic._math import wrap_lon180_scalar
from dromic._rhumb_numpy import (
    rhumb_azimuth_numpy,
    rhumb_direct_numpy,
    rhumb_distance_numpy,
    rhumb_inverse_numpy,
    rhumb_leg_lengths_numpy,
)
from dromic._rhumb_scalar import (
    rhumb_azimuth_scalar_math,
    rhumb_azimuth_tiny_1d,
    rhumb_direct_scalar_math,
    rhumb_direct_tiny_1_to_k,
    rhumb_direct_tiny_1d,
    rhumb_distance_scalar_math,
    rhumb_distance_tiny_1d,
    rhumb_inverse_scalar_math,
    rhumb_inverse_tiny_1_to_k,
    rhumb_inverse_tiny_1d,
    rhumb_inverse_tiny_k_to_1,
    rhumb_leg_lengths_scalar,
)
from dromic._types import ArrayInput, ArrayLike, FloatArray, ScalarInput

__version__ = "0.2.0"

RhumbBackend = Literal["numpy", "numba"]
_RhumbScalarKernel = Callable[[float, float, float, float], tuple[float, float]]
_RhumbScalarReduceKernel = Callable[[float, float, float, float], float]
_RhumbNumbaPathKernel = Callable[[NDArray[Any], NDArray[Any]], float]


class _RhumbNumbaKernel(Protocol):
    def __call__(
        self,
        a: NDArray[Any],
        b: NDArray[Any],
        c: NDArray[Any],
        d: NDArray[Any],
        /,
        *,
        out: tuple[FloatArray, FloatArray] | None = ...,
        parallel: bool = ...,
        parallel_threshold: int = ...,
    ) -> tuple[FloatArray, FloatArray]: ...


class _RhumbNumbaReduceKernel(Protocol):
    def __call__(
        self,
        a: NDArray[Any],
        b: NDArray[Any],
        c: NDArray[Any],
        d: NDArray[Any],
        /,
        *,
        out: FloatArray | None = ...,
        parallel: bool = ...,
        parallel_threshold: int = ...,
    ) -> FloatArray: ...


class _RhumbNumbaLegKernel(Protocol):
    def __call__(
        self,
        lats: NDArray[Any],
        lons: NDArray[Any],
        /,
        *,
        parallel: bool = ...,
        parallel_threshold: int = ...,
    ) -> FloatArray: ...


class _NumbaKernels(NamedTuple):
    inv_scalar: _RhumbScalarKernel
    dir_scalar: _RhumbScalarKernel
    dist_scalar: _RhumbScalarReduceKernel
    azi_scalar: _RhumbScalarReduceKernel
    inv_numba: _RhumbNumbaKernel
    dir_numba: _RhumbNumbaKernel
    dist_numba: _RhumbNumbaReduceKernel
    azi_numba: _RhumbNumbaReduceKernel
    leg_numba: _RhumbNumbaLegKernel
    path_numba: _RhumbNumbaPathKernel
    line_pos_scalar: Any
    line_pos_array: Any
    point_inv: Any
    point_dist: Any


class _BackendBundle(NamedTuple):
    """Immutable snapshot of the rhumb backend configuration (swapped atomically)."""

    name: RhumbBackend
    inv_scalar: _RhumbScalarKernel
    dir_scalar: _RhumbScalarKernel
    dist_scalar: _RhumbScalarReduceKernel
    azi_scalar: _RhumbScalarReduceKernel
    inv_numba: _RhumbNumbaKernel | None
    dir_numba: _RhumbNumbaKernel | None
    dist_numba: _RhumbNumbaReduceKernel | None
    azi_numba: _RhumbNumbaReduceKernel | None
    leg_numba: _RhumbNumbaLegKernel | None
    path_numba: _RhumbNumbaPathKernel | None
    line_pos_scalar: Any
    line_pos_array: Any
    point_inv: Any
    point_dist: Any
    parallel: bool
    parallel_threshold: int


_F64_DTYPE: np.dtype[np.float64] = np.dtype(np.float64)
_F32_DTYPE: np.dtype[np.float32] = np.dtype(np.float32)
_NDARRAY = np.ndarray
_SCALAR_TYPES = (int, float, np.floating, np.integer)
_TINY_1D_THRESHOLD: int = 40
_TINY_1_TO_K_THRESHOLD: int = 48
_TINY_LEGS_THRESHOLD: int = 48
_DEFAULT_NUMBA_PARALLEL_THRESHOLD: int = 512
_SCALAR_OUT_MSG = "out= is not supported for scalar or 0-D inputs."


def _make_bundle(
    name: RhumbBackend, kern: _NumbaKernels | None, parallel: bool, parallel_threshold: int
) -> _BackendBundle:
    if kern is None:
        return _BackendBundle(
            name=name,
            inv_scalar=rhumb_inverse_scalar_math,
            dir_scalar=rhumb_direct_scalar_math,
            dist_scalar=rhumb_distance_scalar_math,
            azi_scalar=rhumb_azimuth_scalar_math,
            inv_numba=None,
            dir_numba=None,
            dist_numba=None,
            azi_numba=None,
            leg_numba=None,
            path_numba=None,
            line_pos_scalar=None,
            line_pos_array=None,
            point_inv=None,
            point_dist=None,
            parallel=parallel,
            parallel_threshold=parallel_threshold,
        )
    return _BackendBundle(
        name=name,
        inv_scalar=kern.inv_scalar,
        dir_scalar=kern.dir_scalar,
        dist_scalar=kern.dist_scalar,
        azi_scalar=kern.azi_scalar,
        inv_numba=kern.inv_numba,
        dir_numba=kern.dir_numba,
        dist_numba=kern.dist_numba,
        azi_numba=kern.azi_numba,
        leg_numba=kern.leg_numba,
        path_numba=kern.path_numba,
        line_pos_scalar=kern.line_pos_scalar,
        line_pos_array=kern.line_pos_array,
        point_inv=kern.point_inv,
        point_dist=kern.point_dist,
        parallel=parallel,
        parallel_threshold=parallel_threshold,
    )


def _numba_kernels() -> _NumbaKernels:
    """Lazily import the optional Numba backend (strictly `fastmath=False`)."""
    try:
        from dromic._rhumb_numba import (
            rhumb_azimuth_numba,
            rhumb_azimuth_scalar_numba,
            rhumb_direct_numba,
            rhumb_direct_scalar_numba,
            rhumb_distance_numba,
            rhumb_distance_scalar_numba,
            rhumb_inverse_numba,
            rhumb_inverse_scalar_numba,
            rhumb_leg_lengths_numba,
            rhumb_line_pos_array_packed_numba,
            rhumb_line_pos_packed_numba,
            rhumb_path_length_numba,
            rhumb_point_distance_packed_numba,
            rhumb_point_inverse_packed_numba,
        )
    except ImportError as exc:
        raise ImportError(
            "The 'numba' backend requires the optional 'numba' extra: pip install dromic[numba]"
        ) from exc
    return _NumbaKernels(
        inv_scalar=rhumb_inverse_scalar_numba,
        dir_scalar=rhumb_direct_scalar_numba,
        dist_scalar=rhumb_distance_scalar_numba,
        azi_scalar=rhumb_azimuth_scalar_numba,
        inv_numba=rhumb_inverse_numba,
        dir_numba=rhumb_direct_numba,
        dist_numba=rhumb_distance_numba,
        azi_numba=rhumb_azimuth_numba,
        leg_numba=rhumb_leg_lengths_numba,
        path_numba=rhumb_path_length_numba,
        line_pos_scalar=rhumb_line_pos_packed_numba,
        line_pos_array=rhumb_line_pos_array_packed_numba,
        point_inv=rhumb_point_inverse_packed_numba,
        point_dist=rhumb_point_distance_packed_numba,
    )


def _validate_backend_args(backend: Any, parallel_threshold: int | None) -> None:
    if parallel_threshold is not None and parallel_threshold < 1:
        raise ValueError(f"parallel_threshold must be >= 1, got {parallel_threshold!r}.")
    if backend not in ("numpy", "numba"):
        raise ValueError(f"Unsupported rhumb backend {backend!r}; expected 'numpy' or 'numba'.")


# Process-wide default backend (set_rhumb_backend / set_numba_parallel), swapped under lock.
_BACKEND_LOCK = threading.Lock()
_CURRENT_BUNDLE: _BackendBundle = _make_bundle(
    "numpy", None, True, _DEFAULT_NUMBA_PARALLEL_THRESHOLD
)

# Scoped `with rhumb_backend(...)` overrides (per thread / asyncio task via contextvars).
_CTX_BUNDLE: contextvars.ContextVar[_BackendBundle | None] = contextvars.ContextVar(
    "dromic_rhumb_backend", default=None
)
_ACTIVE_CTX_COUNT: int = 0

# Direct scalar kernel pointers: the backend's own kernels while no scope is active
# (zero dispatch overhead); thin contextvar dispatchers while any scope is active.
_RHUMB_INV_SCALAR_IMPL: _RhumbScalarKernel = rhumb_inverse_scalar_math
_RHUMB_DIR_SCALAR_IMPL: _RhumbScalarKernel = rhumb_direct_scalar_math
_RHUMB_DIST_SCALAR_IMPL: _RhumbScalarReduceKernel = rhumb_distance_scalar_math
_RHUMB_AZI_SCALAR_IMPL: _RhumbScalarReduceKernel = rhumb_azimuth_scalar_math


def _active_bundle() -> _BackendBundle:
    """Return the innermost scoped bundle for this context, else the process-wide default."""
    b = _CTX_BUNDLE.get()
    return _CURRENT_BUNDLE if b is None else b


def _ctx_inv_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> tuple[float, float]:
    b = _CTX_BUNDLE.get()
    return (_CURRENT_BUNDLE if b is None else b).inv_scalar(lat1, lon1, lat2, lon2)


def _ctx_dir_scalar(lat1: float, lon1: float, azi: float, s12: float) -> tuple[float, float]:
    b = _CTX_BUNDLE.get()
    return (_CURRENT_BUNDLE if b is None else b).dir_scalar(lat1, lon1, azi, s12)


def _ctx_dist_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    b = _CTX_BUNDLE.get()
    return (_CURRENT_BUNDLE if b is None else b).dist_scalar(lat1, lon1, lat2, lon2)


def _ctx_azi_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    b = _CTX_BUNDLE.get()
    return (_CURRENT_BUNDLE if b is None else b).azi_scalar(lat1, lon1, lat2, lon2)


def _lines_ctx_getter() -> tuple[Any, Any, Any, Any, bool, int]:
    b = _active_bundle()
    return (
        b.line_pos_scalar,
        b.line_pos_array,
        b.point_inv,
        b.point_dist,
        b.parallel,
        b.parallel_threshold,
    )


def _install_direct_scalar_locked(b: _BackendBundle) -> None:
    global _RHUMB_INV_SCALAR_IMPL, _RHUMB_DIR_SCALAR_IMPL
    global _RHUMB_DIST_SCALAR_IMPL, _RHUMB_AZI_SCALAR_IMPL
    _RHUMB_INV_SCALAR_IMPL = b.inv_scalar
    _RHUMB_DIR_SCALAR_IMPL = b.dir_scalar
    _RHUMB_DIST_SCALAR_IMPL = b.dist_scalar
    _RHUMB_AZI_SCALAR_IMPL = b.azi_scalar


def _apply_global_bundle_locked(b: _BackendBundle) -> None:
    """Publish a new process-wide bundle (caller holds `_BACKEND_LOCK`)."""
    global _CURRENT_BUNDLE
    _CURRENT_BUNDLE = b
    _set_lines_numba_kernels(
        b.line_pos_scalar,
        b.line_pos_array,
        b.point_inv,
        b.point_dist,
        parallel=b.parallel,
        parallel_threshold=b.parallel_threshold,
    )
    if _ACTIVE_CTX_COUNT == 0:
        _install_direct_scalar_locked(b)


def _ctx_enter() -> None:
    global _ACTIVE_CTX_COUNT
    global _RHUMB_INV_SCALAR_IMPL, _RHUMB_DIR_SCALAR_IMPL
    global _RHUMB_DIST_SCALAR_IMPL, _RHUMB_AZI_SCALAR_IMPL
    with _BACKEND_LOCK:
        _ACTIVE_CTX_COUNT += 1
        if _ACTIVE_CTX_COUNT == 1:
            _RHUMB_INV_SCALAR_IMPL = _ctx_inv_scalar
            _RHUMB_DIR_SCALAR_IMPL = _ctx_dir_scalar
            _RHUMB_DIST_SCALAR_IMPL = _ctx_dist_scalar
            _RHUMB_AZI_SCALAR_IMPL = _ctx_azi_scalar
            _set_lines_context_getter(_lines_ctx_getter)


def _ctx_exit() -> None:
    global _ACTIVE_CTX_COUNT
    with _BACKEND_LOCK:
        _ACTIVE_CTX_COUNT -= 1
        if _ACTIVE_CTX_COUNT == 0:
            _install_direct_scalar_locked(_CURRENT_BUNDLE)
            _set_lines_context_getter(None)


@contextlib.contextmanager
def _rhumb_backend_scope(bundle: _BackendBundle) -> Iterator[None]:
    _ctx_enter()
    try:
        token = _CTX_BUNDLE.set(bundle)
        try:
            yield
        finally:
            _CTX_BUNDLE.reset(token)
    finally:
        _ctx_exit()


def get_rhumb_backend() -> RhumbBackend:
    """Return the active rhumb line backend (`'numpy'` or `'numba'`).

    Inside a `with rhumb_backend(...):` scope this reports the scoped backend.
    """
    return (_active_bundle() if _ACTIVE_CTX_COUNT else _CURRENT_BUNDLE).name


def get_numba_parallel() -> tuple[bool, int]:
    """Return the active `(enabled, threshold)` for multi-core Numba `prange` execution."""
    bundle = _active_bundle() if _ACTIVE_CTX_COUNT else _CURRENT_BUNDLE
    return bundle.parallel, bundle.parallel_threshold


def set_numba_parallel(enabled: bool, *, threshold: int = 512) -> None:
    """Configure process-wide multi-core Numba `prange` execution and its element threshold.

    Active `with rhumb_backend(...):` scopes keep their own (immutable) settings.
    """
    if threshold < 1:
        raise ValueError(f"threshold must be >= 1, got {threshold!r}.")
    new_parallel = bool(enabled)
    new_threshold = int(threshold)
    with _BACKEND_LOCK:
        _apply_global_bundle_locked(
            _CURRENT_BUNDLE._replace(parallel=new_parallel, parallel_threshold=new_threshold)
        )


def set_rhumb_backend(
    backend: RhumbBackend,
    *,
    parallel: bool | None = None,
    parallel_threshold: int | None = None,
) -> None:
    """Select the process-wide rhumb line backend (`'numpy'` default, or `'numba'`).

    The `'numba'` backend is imported lazily and strictly enforces `fastmath=False`.
    Optional `parallel` and `parallel_threshold` configure multi-core `numba.prange`
    dispatch for large batches. Active `with rhumb_backend(...):` scopes take
    precedence within their own thread / asyncio task until they exit.
    """
    _validate_backend_args(backend, parallel_threshold)
    kern = _numba_kernels() if backend == "numba" else None
    with _BACKEND_LOCK:
        cur = _CURRENT_BUNDLE
        _apply_global_bundle_locked(
            _make_bundle(
                backend,
                kern,
                cur.parallel if parallel is None else bool(parallel),
                cur.parallel_threshold if parallel_threshold is None else int(parallel_threshold),
            )
        )


def rhumb_backend(
    backend: RhumbBackend,
    *,
    parallel: bool | None = None,
    parallel_threshold: int | None = None,
) -> AbstractContextManager[None]:
    """Temporarily select a rhumb backend for the current thread / asyncio task.

    Example::

        with dromic.rhumb_backend("numba", parallel=False):
            azi, s12 = dromic.rhumb_inverse(lat1, lon1, lat2, lon2)

    Scopes are isolated per `contextvars` context (threads, asyncio tasks), nest
    cleanly, and are restored on exceptions. Unspecified `parallel` /
    `parallel_threshold` inherit from the currently active configuration. While no
    scope is active anywhere, scalar fast paths carry zero extra dispatch overhead.

    Examples
    --------
    >>> import dromic
    >>> with dromic.rhumb_backend("numpy"):
    ...     dromic.get_rhumb_backend()
    'numpy'
    """
    _validate_backend_args(backend, parallel_threshold)
    kern = _numba_kernels() if backend == "numba" else None
    base = _active_bundle() if _ACTIVE_CTX_COUNT else _CURRENT_BUNDLE
    bundle = _make_bundle(
        backend,
        kern,
        base.parallel if parallel is None else bool(parallel),
        base.parallel_threshold if parallel_threshold is None else int(parallel_threshold),
    )
    return _rhumb_backend_scope(bundle)


def _promote(x: Any) -> NDArray[Any]:
    """float64/float32 ndarrays pass through zero-copy; everything else -> float64."""
    if type(x) is _NDARRAY and (x.dtype == _F64_DTYPE or x.dtype == _F32_DTYPE):
        res: NDArray[Any] = x
        return res
    return np.asarray(x, dtype=np.float64)


def _is_tiny_matched_1d(a: NDArray[Any], b: NDArray[Any], c: NDArray[Any], d: NDArray[Any]) -> bool:
    return (
        a.ndim == 1
        and b.ndim == 1
        and c.ndim == 1
        and d.ndim == 1
        and a.shape == b.shape == c.shape == d.shape
        and 1 <= a.shape[0] <= _TINY_1D_THRESHOLD
        and a.flags.c_contiguous
        and b.flags.c_contiguous
        and c.flags.c_contiguous
        and d.flags.c_contiguous
    )


def _is_tiny_fan(s1: NDArray[Any], s2: NDArray[Any], v1: NDArray[Any], v2: NDArray[Any]) -> bool:
    """True when `(s1, s2)` are 0-D and `(v1, v2)` are matched tiny C-contiguous 1-D."""
    return (
        s1.ndim == 0
        and s2.ndim == 0
        and v1.ndim == 1
        and v2.ndim == 1
        and v1.shape == v2.shape
        and 1 <= v1.shape[0] <= _TINY_1_TO_K_THRESHOLD
        and v1.flags.c_contiguous
        and v2.flags.c_contiguous
    )


def rhumb_inverse_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> tuple[float, float]:
    """Solve a single WGS84 inverse rhumb leg with zero array/broadcast overhead.

    Dispatches to the pure-Python `math` kernel in `'numpy'` mode or the direct
    `@numba.njit(fastmath=False)` scalar kernel in `'numba'` mode, returning native
    Python `float`s `(azi, s12)`.
    """
    if type(lat1) is float and type(lon1) is float and type(lat2) is float and type(lon2) is float:
        return _RHUMB_INV_SCALAR_IMPL(lat1, lon1, lat2, lon2)
    return _RHUMB_INV_SCALAR_IMPL(float(lat1), float(lon1), float(lat2), float(lon2))


def rhumb_direct_scalar(lat1: float, lon1: float, azi: float, s12: float) -> tuple[float, float]:
    """Solve a single WGS84 direct rhumb leg with zero array/broadcast overhead.

    Dispatches to the pure-Python `math` kernel in `'numpy'` mode or the direct
    `@numba.njit(fastmath=False)` scalar kernel in `'numba'` mode, returning native
    Python `float`s `(lat2, lon2)`.
    """
    if type(lat1) is float and type(lon1) is float and type(azi) is float and type(s12) is float:
        return _RHUMB_DIR_SCALAR_IMPL(lat1, lon1, azi, s12)
    return _RHUMB_DIR_SCALAR_IMPL(float(lat1), float(lon1), float(azi), float(s12))


def rhumb_distance_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Solve a single WGS84 inverse rhumb distance `s12` (meters) as a native float.

    Skips the azimuth (`atan2d`/`wrap360`) and, on meridional/polar legs, the
    isometric-latitude series.
    """
    if type(lat1) is float and type(lon1) is float and type(lat2) is float and type(lon2) is float:
        return _RHUMB_DIST_SCALAR_IMPL(lat1, lon1, lat2, lon2)
    return _RHUMB_DIST_SCALAR_IMPL(float(lat1), float(lon1), float(lat2), float(lon2))


def rhumb_azimuth_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Solve a single WGS84 inverse rhumb azimuth (degrees in `[0, 360)`) as a native float.

    Skips the rectifying-latitude series and distance computation.
    """
    if type(lat1) is float and type(lon1) is float and type(lat2) is float and type(lon2) is float:
        return _RHUMB_AZI_SCALAR_IMPL(lat1, lon1, lat2, lon2)
    return _RHUMB_AZI_SCALAR_IMPL(float(lat1), float(lon1), float(lat2), float(lon2))


@overload
def rhumb_inverse(
    lat1: ScalarInput,
    lon1: ScalarInput,
    lat2: ScalarInput,
    lon2: ScalarInput,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
) -> tuple[float, float]: ...


@overload
def rhumb_inverse(
    lat1: ArrayInput,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def rhumb_inverse(
    lat1: ArrayLike,
    lon1: ArrayInput,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def rhumb_inverse(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayInput,
    lon2: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def rhumb_inverse(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayInput,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def rhumb_inverse(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
) -> tuple[float, float] | tuple[FloatArray, FloatArray]: ...


def rhumb_inverse(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
) -> tuple[float, float] | tuple[FloatArray, FloatArray]:
    """Solve the WGS84 inverse rhumb line (loxodrome) problem.

    Parameters
    ----------
    lat1, lon1 : float or array_like
        Start point latitude and longitude in degrees.
    lat2, lon2 : float or array_like
        End point latitude and longitude in degrees.
    out : tuple of 2 ndarray of float64, optional
        Preallocated C-contiguous writeable `(azi, s12)` buffers of the broadcast shape,
        filled in-place and returned (array inputs only).

    Returns
    -------
    azi, s12 : float or ndarray of float64
        Constant rhumb azimuth in degrees clockwise from true North in `[0, 360)`
        and rhumb distance `s12` in meters. Scalar/0-D inputs return native Python
        `float`s; array inputs return `float64` `ndarray`s.

    Examples
    --------
    >>> import dromic
    >>> azi, s12 = dromic.rhumb_inverse(0.0, 0.0, 0.0, 1.0)
    >>> (round(azi, 6), round(s12, 2))
    (90.0, 111319.49)
    """
    # Tier 1: exact Python float fast path
    if type(lat1) is float and type(lon1) is float and type(lat2) is float and type(lon2) is float:
        if out is not None:
            raise ValueError(_SCALAR_OUT_MSG)
        return _RHUMB_INV_SCALAR_IMPL(lat1, lon1, lat2, lon2)

    # Tier 2: numeric scalars (int, np.floating, np.integer) unboxed to native float
    if (
        isinstance(lat1, _SCALAR_TYPES)
        and isinstance(lon1, _SCALAR_TYPES)
        and isinstance(lat2, _SCALAR_TYPES)
        and isinstance(lon2, _SCALAR_TYPES)
    ):
        if out is not None:
            raise ValueError(_SCALAR_OUT_MSG)
        return _RHUMB_INV_SCALAR_IMPL(float(lat1), float(lon1), float(lat2), float(lon2))

    # Promote without pre-broadcasting (and keep float32 zero-copy) so shapes remain hoistable
    la1 = _promote(lat1)
    lo1 = _promote(lon1)
    la2 = _promote(lat2)
    lo2 = _promote(lon2)

    # Tier 3: all 0-D ndarrays (or mixed scalar + 0-D ndarray)
    if la1.ndim == 0 and lo1.ndim == 0 and la2.ndim == 0 and lo2.ndim == 0:
        if out is not None:
            raise ValueError(_SCALAR_OUT_MSG)
        return _RHUMB_INV_SCALAR_IMPL(
            float(la1.item()), float(lo1.item()), float(la2.item()), float(lo2.item())
        )

    bundle = _active_bundle() if _ACTIVE_CTX_COUNT else _CURRENT_BUNDLE
    if bundle.inv_numba is not None:
        return bundle.inv_numba(
            la1,
            lo1,
            la2,
            lo2,
            out=out,
            parallel=bundle.parallel,
            parallel_threshold=bundle.parallel_threshold,
        )
    if out is not None:
        return rhumb_inverse_numpy(la1, lo1, la2, lo2, out=out)
    if _is_tiny_matched_1d(la1, lo1, la2, lo2):
        return rhumb_inverse_tiny_1d(la1, lo1, la2, lo2)
    if _is_tiny_fan(la1, lo1, la2, lo2):
        return rhumb_inverse_tiny_1_to_k(float(la1.item()), float(lo1.item()), la2, lo2)
    if _is_tiny_fan(la2, lo2, la1, lo1):
        return rhumb_inverse_tiny_k_to_1(la1, lo1, float(la2.item()), float(lo2.item()))
    return rhumb_inverse_numpy(la1, lo1, la2, lo2)


@overload
def rhumb_direct(
    lat1: ScalarInput,
    lon1: ScalarInput,
    azi: ScalarInput,
    s12: ScalarInput,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
) -> tuple[float, float]: ...


@overload
def rhumb_direct(
    lat1: ArrayInput,
    lon1: ArrayLike,
    azi: ArrayLike,
    s12: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def rhumb_direct(
    lat1: ArrayLike,
    lon1: ArrayInput,
    azi: ArrayLike,
    s12: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def rhumb_direct(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi: ArrayInput,
    s12: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def rhumb_direct(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi: ArrayLike,
    s12: ArrayInput,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def rhumb_direct(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi: ArrayLike,
    s12: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
) -> tuple[float, float] | tuple[FloatArray, FloatArray]: ...


def rhumb_direct(
    lat1: Any,
    lon1: Any,
    azi: Any,
    s12: Any,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
) -> tuple[float, float] | tuple[FloatArray, FloatArray]:
    """Solve the WGS84 direct rhumb line (loxodrome) problem.

    Parameters
    ----------
    lat1, lon1 : float or array_like
        Start point latitude and longitude in degrees.
    azi : float or array_like
        Constant rhumb azimuth in degrees clockwise from true North.
    s12 : float or array_like
        Signed rhumb distance in meters.
    out : tuple of 2 ndarray of float64, optional
        Preallocated C-contiguous writeable `(lat2, lon2)` buffers of the broadcast
        shape, filled in-place and returned (array inputs only).

    Returns
    -------
    lat2, lon2 : float or ndarray of float64
        Destination latitude in `[-90, 90]` and longitude in `[-180, 180)`.
        Paths that pass beyond a pole return `(NaN, NaN)`. Scalar/0-D inputs return
        native Python `float`s; array inputs return `float64` `ndarray`s.

    Examples
    --------
    >>> import dromic
    >>> lat2, lon2 = dromic.rhumb_direct(0.0, 0.0, 90.0, 111319.49079327357)
    >>> (round(lat2, 6), round(lon2, 6))
    (0.0, 1.0)
    """
    # Tier 1: exact Python float fast path
    if type(lat1) is float and type(lon1) is float and type(azi) is float and type(s12) is float:
        if out is not None:
            raise ValueError(_SCALAR_OUT_MSG)
        return _RHUMB_DIR_SCALAR_IMPL(lat1, lon1, azi, s12)

    # Tier 2: numeric scalars (int, np.floating, np.integer) unboxed to native float
    if (
        isinstance(lat1, _SCALAR_TYPES)
        and isinstance(lon1, _SCALAR_TYPES)
        and isinstance(azi, _SCALAR_TYPES)
        and isinstance(s12, _SCALAR_TYPES)
    ):
        if out is not None:
            raise ValueError(_SCALAR_OUT_MSG)
        return _RHUMB_DIR_SCALAR_IMPL(float(lat1), float(lon1), float(azi), float(s12))

    # Promote without pre-broadcasting (and keep float32 zero-copy) so shapes remain hoistable
    la1 = _promote(lat1)
    lo1 = _promote(lon1)
    az = _promote(azi)
    dist = _promote(s12)

    # Tier 3: all 0-D ndarrays (or mixed scalar + 0-D ndarray)
    if la1.ndim == 0 and lo1.ndim == 0 and az.ndim == 0 and dist.ndim == 0:
        if out is not None:
            raise ValueError(_SCALAR_OUT_MSG)
        return _RHUMB_DIR_SCALAR_IMPL(
            float(la1.item()), float(lo1.item()), float(az.item()), float(dist.item())
        )

    bundle = _active_bundle() if _ACTIVE_CTX_COUNT else _CURRENT_BUNDLE
    if bundle.dir_numba is not None:
        return bundle.dir_numba(
            la1,
            lo1,
            az,
            dist,
            out=out,
            parallel=bundle.parallel,
            parallel_threshold=bundle.parallel_threshold,
        )
    if out is not None:
        return rhumb_direct_numpy(la1, lo1, az, dist, out=out)
    if _is_tiny_matched_1d(la1, lo1, az, dist):
        return rhumb_direct_tiny_1d(la1, lo1, az, dist)

    if la1.ndim == 0 and lo1.ndim == 0:
        if _is_tiny_fan(la1, lo1, az, dist):
            return rhumb_direct_tiny_1_to_k(float(la1.item()), float(lo1.item()), az, dist)
        if (
            az.ndim == 0
            and dist.ndim == 1
            and 1 <= dist.shape[0] <= _TINY_1_TO_K_THRESHOLD
            and dist.flags.c_contiguous
        ):
            return rhumb_direct_tiny_1_to_k(
                float(la1.item()), float(lo1.item()), float(az.item()), dist
            )
        if (
            az.ndim == 1
            and dist.ndim == 0
            and 1 <= az.shape[0] <= _TINY_1_TO_K_THRESHOLD
            and az.flags.c_contiguous
        ):
            return rhumb_direct_tiny_1_to_k(
                float(la1.item()), float(lo1.item()), az, float(dist.item())
            )

    return rhumb_direct_numpy(la1, lo1, az, dist)


@overload
def rhumb_distance(
    lat1: ScalarInput,
    lon1: ScalarInput,
    lat2: ScalarInput,
    lon2: ScalarInput,
    *,
    out: FloatArray | None = None,
) -> float: ...


@overload
def rhumb_distance(
    lat1: ArrayInput,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: FloatArray | None = None,
) -> FloatArray: ...


@overload
def rhumb_distance(
    lat1: ArrayLike,
    lon1: ArrayInput,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: FloatArray | None = None,
) -> FloatArray: ...


@overload
def rhumb_distance(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayInput,
    lon2: ArrayLike,
    *,
    out: FloatArray | None = None,
) -> FloatArray: ...


@overload
def rhumb_distance(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayInput,
    *,
    out: FloatArray | None = None,
) -> FloatArray: ...


@overload
def rhumb_distance(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: FloatArray | None = None,
) -> float | FloatArray: ...


def rhumb_distance(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
    *,
    out: FloatArray | None = None,
) -> float | FloatArray:
    """Solve the WGS84 inverse rhumb problem returning only the distance `s12` (meters).

    Skips the azimuth and halves output memory versus `rhumb_inverse`. Accepts the same
    broadcasting inputs as `rhumb_inverse`; `out` (array inputs only) must be a
    C-contiguous writeable float64 array of the broadcast shape.

    Examples
    --------
    >>> import dromic
    >>> round(dromic.rhumb_distance(0.0, 0.0, 0.0, 1.0), 2)
    111319.49
    """
    if type(lat1) is float and type(lon1) is float and type(lat2) is float and type(lon2) is float:
        if out is not None:
            raise ValueError(_SCALAR_OUT_MSG)
        return _RHUMB_DIST_SCALAR_IMPL(lat1, lon1, lat2, lon2)
    if (
        isinstance(lat1, _SCALAR_TYPES)
        and isinstance(lon1, _SCALAR_TYPES)
        and isinstance(lat2, _SCALAR_TYPES)
        and isinstance(lon2, _SCALAR_TYPES)
    ):
        if out is not None:
            raise ValueError(_SCALAR_OUT_MSG)
        return _RHUMB_DIST_SCALAR_IMPL(float(lat1), float(lon1), float(lat2), float(lon2))

    la1 = _promote(lat1)
    lo1 = _promote(lon1)
    la2 = _promote(lat2)
    lo2 = _promote(lon2)
    if la1.ndim == 0 and lo1.ndim == 0 and la2.ndim == 0 and lo2.ndim == 0:
        if out is not None:
            raise ValueError(_SCALAR_OUT_MSG)
        return _RHUMB_DIST_SCALAR_IMPL(
            float(la1.item()), float(lo1.item()), float(la2.item()), float(lo2.item())
        )

    bundle = _active_bundle() if _ACTIVE_CTX_COUNT else _CURRENT_BUNDLE
    if bundle.dist_numba is not None:
        return bundle.dist_numba(
            la1,
            lo1,
            la2,
            lo2,
            out=out,
            parallel=bundle.parallel,
            parallel_threshold=bundle.parallel_threshold,
        )
    if out is None:
        if _is_tiny_matched_1d(la1, lo1, la2, lo2):
            return rhumb_distance_tiny_1d(la1, lo1, la2, lo2)
        if _is_tiny_fan(la1, lo1, la2, lo2):
            return rhumb_inverse_tiny_1_to_k(float(la1.item()), float(lo1.item()), la2, lo2)[1]
        if _is_tiny_fan(la2, lo2, la1, lo1):
            return rhumb_inverse_tiny_k_to_1(la1, lo1, float(la2.item()), float(lo2.item()))[1]
    return rhumb_distance_numpy(la1, lo1, la2, lo2, out=out)


@overload
def rhumb_azimuth(
    lat1: ScalarInput,
    lon1: ScalarInput,
    lat2: ScalarInput,
    lon2: ScalarInput,
    *,
    out: FloatArray | None = None,
) -> float: ...


@overload
def rhumb_azimuth(
    lat1: ArrayInput,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: FloatArray | None = None,
) -> FloatArray: ...


@overload
def rhumb_azimuth(
    lat1: ArrayLike,
    lon1: ArrayInput,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: FloatArray | None = None,
) -> FloatArray: ...


@overload
def rhumb_azimuth(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayInput,
    lon2: ArrayLike,
    *,
    out: FloatArray | None = None,
) -> FloatArray: ...


@overload
def rhumb_azimuth(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayInput,
    *,
    out: FloatArray | None = None,
) -> FloatArray: ...


@overload
def rhumb_azimuth(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: FloatArray | None = None,
) -> float | FloatArray: ...


def rhumb_azimuth(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
    *,
    out: FloatArray | None = None,
) -> float | FloatArray:
    """Solve the WGS84 inverse rhumb problem returning only the azimuth (degrees, `[0, 360)`).

    Skips the rectifying-latitude series and distance. Accepts the same broadcasting
    inputs as `rhumb_inverse`; `out` (array inputs only) must be a C-contiguous
    writeable float64 array of the broadcast shape.

    Examples
    --------
    >>> import dromic
    >>> round(dromic.rhumb_azimuth(0.0, 0.0, 1.0, 0.0), 6)
    0.0
    """
    if type(lat1) is float and type(lon1) is float and type(lat2) is float and type(lon2) is float:
        if out is not None:
            raise ValueError(_SCALAR_OUT_MSG)
        return _RHUMB_AZI_SCALAR_IMPL(lat1, lon1, lat2, lon2)
    if (
        isinstance(lat1, _SCALAR_TYPES)
        and isinstance(lon1, _SCALAR_TYPES)
        and isinstance(lat2, _SCALAR_TYPES)
        and isinstance(lon2, _SCALAR_TYPES)
    ):
        if out is not None:
            raise ValueError(_SCALAR_OUT_MSG)
        return _RHUMB_AZI_SCALAR_IMPL(float(lat1), float(lon1), float(lat2), float(lon2))

    la1 = _promote(lat1)
    lo1 = _promote(lon1)
    la2 = _promote(lat2)
    lo2 = _promote(lon2)
    if la1.ndim == 0 and lo1.ndim == 0 and la2.ndim == 0 and lo2.ndim == 0:
        if out is not None:
            raise ValueError(_SCALAR_OUT_MSG)
        return _RHUMB_AZI_SCALAR_IMPL(
            float(la1.item()), float(lo1.item()), float(la2.item()), float(lo2.item())
        )

    bundle = _active_bundle() if _ACTIVE_CTX_COUNT else _CURRENT_BUNDLE
    if bundle.azi_numba is not None:
        return bundle.azi_numba(
            la1,
            lo1,
            la2,
            lo2,
            out=out,
            parallel=bundle.parallel,
            parallel_threshold=bundle.parallel_threshold,
        )
    if out is None:
        if _is_tiny_matched_1d(la1, lo1, la2, lo2):
            return rhumb_azimuth_tiny_1d(la1, lo1, la2, lo2)
        if _is_tiny_fan(la1, lo1, la2, lo2):
            return rhumb_inverse_tiny_1_to_k(float(la1.item()), float(lo1.item()), la2, lo2)[0]
        if _is_tiny_fan(la2, lo2, la1, lo1):
            return rhumb_inverse_tiny_k_to_1(la1, lo1, float(la2.item()), float(lo2.item()))[0]
    return rhumb_azimuth_numpy(la1, lo1, la2, lo2, out=out)


def _as_rhumb_vertices(lats: ArrayLike, lons: ArrayLike) -> tuple[NDArray[Any], NDArray[Any]]:
    la = _promote(lats)
    lo = _promote(lons)
    if la.ndim != 1 or lo.ndim != 1 or la.shape != lo.shape:
        raise ValueError(
            f"lats and lons must be 1-D arrays of equal length, got shapes {la.shape} and "
            f"{lo.shape}."
        )
    return la, lo


def rhumb_leg_lengths(lats: ArrayLike, lons: ArrayLike) -> FloatArray:
    """Return the WGS84 rhumb length (meters) of each leg of a polyline.

    Vertex-hoisted: per-vertex trigonometry and isometric/rectifying latitude series
    are evaluated once per vertex rather than twice per leg. Returns shape
    `(max(0, M - 1),)`; legs touching a domain-invalid vertex are `NaN`.

    Examples
    --------
    >>> import dromic
    >>> [round(float(x), 2) for x in dromic.rhumb_leg_lengths([0.0, 0.0, 0.0], [0.0, 1.0, 2.0])]
    [111319.49, 111319.49]
    """
    la, lo = _as_rhumb_vertices(lats, lons)
    m = la.shape[0]
    if m <= 1:
        return np.empty(0, dtype=np.float64)
    bundle = _active_bundle() if _ACTIVE_CTX_COUNT else _CURRENT_BUNDLE
    if bundle.leg_numba is not None:
        return bundle.leg_numba(
            la, lo, parallel=bundle.parallel, parallel_threshold=bundle.parallel_threshold
        )
    if m <= _TINY_LEGS_THRESHOLD:
        return rhumb_leg_lengths_scalar(la, lo)
    return rhumb_leg_lengths_numpy(la, lo)


def rhumb_path_length(lats: ArrayLike, lons: ArrayLike) -> float:
    """Return the total WGS84 rhumb length (meters) of a polyline.

    `M <= 1` returns `0.0`; any domain-invalid vertex returns `NaN`.

    Examples
    --------
    >>> import dromic
    >>> round(dromic.rhumb_path_length([0.0, 0.0, 0.0], [0.0, 1.0, 2.0]), 2)
    222638.98
    """
    la, lo = _as_rhumb_vertices(lats, lons)
    m = la.shape[0]
    if m <= 1:
        return 0.0
    bundle = _active_bundle() if _ACTIVE_CTX_COUNT else _CURRENT_BUNDLE
    total: float
    if bundle.path_numba is not None:
        total = float(bundle.path_numba(la, lo))
    else:
        legs = (
            rhumb_leg_lengths_scalar(la, lo)
            if m <= _TINY_LEGS_THRESHOLD
            else rhumb_leg_lengths_numpy(la, lo)
        )
        total = float(np.sum(legs))
    return 0.0 if total == 0.0 else total


def rhumb_intermediate(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    *,
    n_points: int | None = None,
    max_del_s: float | None = None,
    include_start: bool = True,
    include_end: bool = True,
) -> tuple[FloatArray, FloatArray]:
    """Sample equally spaced points along the WGS84 rhumb line between two points.

    Parameters
    ----------
    lat1, lon1, lat2, lon2 : float
        Start and end point latitude/longitude in degrees.
    n_points : int, optional
        Total number of returned points (including any requested endpoints).
    max_del_s : float, optional
        Maximum spacing in meters; the leg is split into `ceil(s12 / max_del_s)`
        equal segments. Exactly one of `n_points` or `max_del_s` must be given.
    include_start, include_end : bool, default True
        Whether to include the start / end point in the output.

    Returns
    -------
    lats, lons : ndarray of float64
        Sampled latitudes in `[-90, 90]` and longitudes in `[-180, 180)`. Included
        endpoints are pinned exactly to `(lat1, lon1)` / `(lat2, lon2)` (longitudes
        wrapped). Domain-invalid inputs return `NaN` arrays of length `n_points`
        (or 1 for `max_del_s`).

    Examples
    --------
    >>> import dromic
    >>> lats, lons = dromic.rhumb_intermediate(0.0, 0.0, 0.0, 2.0, n_points=3)
    >>> ([round(float(x), 6) for x in lats], [round(float(x), 6) for x in lons])
    ([0.0, 0.0, 0.0], [0.0, 1.0, 2.0])
    """
    _check_intermediate_args(n_points, max_del_s)
    _check_intermediate_endpoints(n_points, include_start, include_end)
    if n_points == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    la1, lo1, la2, lo2 = float(lat1), float(lon1), float(lat2), float(lon2)
    if not (
        -90.0 <= la1 <= 90.0 and -90.0 <= la2 <= 90.0 and math.isfinite(lo1) and math.isfinite(lo2)
    ):
        k = 1 if n_points is None else int(n_points)
        return np.full(k, math.nan, dtype=np.float64), np.full(k, math.nan, dtype=np.float64)

    line, s12 = RhumbLine.from_inverse(la1, lo1, la2, lo2)
    initial_idx = 0 if include_start else 1
    terminus_idx = 0 if include_end else 1
    if n_points is not None:
        npts = int(n_points)
        n_seg = npts + initial_idx + terminus_idx - 1
    else:
        n_seg = max(1, math.ceil(s12 / float(max_del_s)))  # type: ignore[arg-type]
        npts = n_seg + 1 - initial_idx - terminus_idx
        if npts == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    lats, lons = line.sample_uniform(npts, s12 / n_seg, include_start=include_start)
    if include_start:
        lats[0] = 0.0 if la1 == 0.0 else la1
        lons[0] = wrap_lon180_scalar(lo1)
    if include_end:
        lats[-1] = 0.0 if la2 == 0.0 else la2
        lons[-1] = wrap_lon180_scalar(lo2)
    return lats, lons


__all__ = [
    "GeodesicLine",
    "RhumbBackend",
    "RhumbLine",
    "RhumbPoint",
    "__version__",
    "geodesic_azimuth",
    "geodesic_azimuth_scalar",
    "geodesic_cross_track",
    "geodesic_cross_track_scalar",
    "geodesic_direct",
    "geodesic_direct_scalar",
    "geodesic_distance",
    "geodesic_distance_scalar",
    "geodesic_intermediate",
    "geodesic_inverse",
    "geodesic_inverse_scalar",
    "geodesic_leg_lengths",
    "geodesic_path_length",
    "geodesic_polygon_area_perimeter",
    "get_geodesic_threads",
    "get_numba_parallel",
    "get_rhumb_backend",
    "rhumb_azimuth",
    "rhumb_azimuth_scalar",
    "rhumb_backend",
    "rhumb_direct",
    "rhumb_direct_scalar",
    "rhumb_distance",
    "rhumb_distance_scalar",
    "rhumb_intermediate",
    "rhumb_inverse",
    "rhumb_inverse_scalar",
    "rhumb_leg_lengths",
    "rhumb_path_length",
    "set_geodesic_threads",
    "set_numba_parallel",
    "set_rhumb_backend",
]
