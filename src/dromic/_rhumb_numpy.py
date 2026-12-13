"""Pure-NumPy vectorized WGS84 rhumb line (loxodrome) inverse and direct kernels.

Ported from GeographicLib v2.4 (MIT License, Copyright (c) 2008-2024 Charles Karney):
- `src/Rhumb.cpp`: `Rhumb::GenInverse` and `RhumbLine::GenPosition`.
- `src/AuxLatitude.cpp`, `src/DAuxLatitude.cpp`: 6th-order auxiliary latitude series
  and divided-difference Clenshaw summation.

Large batches (> 16,384 pairs) are tiled in L2-cache-friendly 16K chunks with a single
preallocated, cache-line-padded scratch workspace so intermediate arrays stay resident
and avoid OS large-block allocator churn. Broadcast fan-out (`1 -> K`) and pairwise
matrices (`(M, 1) x (1, K)`) hoist invariant trig and auxiliary-latitude conversions
outside the inner batch loop.

References:
- C. F. F. Karney, "On auxiliary latitudes," Survey Review 56(395), 165-180 (2024).
- C. F. F. Karney, "The area of rhumb polygons," Stud. Geophys. Geod. 68, 99-120 (2024).
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from dromic._auxlat import (
    _convert_aux_cos_from_cs_inplace,
    _convert_aux_from_cs_inplace,
    _dclenshaw_eval6_inplace,
    _dclenshaw_setup_from_cs_inplace,
)
from dromic._constants import (
    C_CHI_MU,
    C_CHI_PHI,
    C_MU_PHI,
    C_PHI_MU,
    WGS84_A,
    WGS84_E2,
    WGS84_RQ,
)
from dromic._math import _atan2d_noerr, _rem360_ieee_noerr, _sincosd_lat_noerr
from dromic._pool import run_in_pool
from dromic._types import FloatArray

_BoolArray = NDArray[np.bool_]
_Coeff6 = tuple[float, float, float, float, float, float]

_DEG2RAD: float = math.pi / 180.0
_RAD2DEG: float = 180.0 / math.pi
_PI: float = math.pi
# ~8.88e-16 rad (~5.65 nanometers on Earth): distinguishes exact pole landing from overshoot
_POLE_EPS: float = 4.0 * float(np.finfo(np.float64).eps)
# L2-cache tile size: 16,384 float64 elements = 128 KB per working array (~3.5 MB TLS pool)
_CHUNK_SIZE: int = 16_384
# Minimum elements per worker thread (1 tile = 16,384) using persistent reusable pool
_MIN_THREAD_WORK_ITEMS: int = 16_384
_DEFAULT_RHUMB_THREAD_THRESHOLD: int = 32_768
_FLOAT64_DTYPE: np.dtype[np.float64] = np.dtype(np.float64)
_POOL_TLS = threading.local()
_MAX_POOL_FLOATS: int = 26
_MAX_POOL_BOOLS: int = 7
_POOL_WIDTH: int = _CHUNK_SIZE
_POOL_STRIDE: int = _POOL_WIDTH + 8
_RHUMB_THREADS_LOCK = threading.Lock()
_RHUMB_THREADS_CONFIG: tuple[int, int] = (1, _DEFAULT_RHUMB_THREAD_THRESHOLD)
_um_min: Callable[..., Any] = np.minimum.reduce
_um_max: Callable[..., Any] = np.maximum.reduce


def get_rhumb_threads() -> tuple[int, int]:
    """Return `(workers, threshold)` for multi-threaded pure-NumPy rhumb batch execution."""
    return _RHUMB_THREADS_CONFIG


def set_rhumb_threads(workers: int, *, threshold: int = 32_768) -> None:
    """Configure multi-threaded pure-NumPy rhumb batch execution.

    Parameters
    ----------
    workers : int
        Number of worker threads (`>= 1`). `1` (default) disables pure-NumPy threading.
    threshold : int, default 32_768
        Minimum element count (`>= 1`) required to dispatch across worker threads.
    """
    global _RHUMB_THREADS_CONFIG
    if isinstance(workers, bool) or not isinstance(workers, (int, np.integer)) or int(workers) < 1:
        raise ValueError(f"workers must be an integer >= 1, got {workers!r}.")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, np.integer))
        or int(threshold) < 1
    ):
        raise ValueError(f"threshold must be an integer >= 1, got {threshold!r}.")
    with _RHUMB_THREADS_LOCK:
        _RHUMB_THREADS_CONFIG = (int(workers), int(threshold))


def _check_rhumb_threads(threads: int | None) -> None:
    if threads is not None and (
        isinstance(threads, bool) or not isinstance(threads, (int, np.integer)) or int(threads) < 1
    ):
        raise ValueError(f"threads must be an integer >= 1, got {threads!r}.")


def _effective_rhumb_workers(threads: int | None, n: int) -> int:
    cfg_workers, threshold = _RHUMB_THREADS_CONFIG
    eff = cfg_workers if threads is None else int(threads)
    if eff <= 1 or n < threshold or n < 2:
        return 1
    min_per = (
        _MIN_THREAD_WORK_ITEMS if threshold >= _MIN_THREAD_WORK_ITEMS else max(1, threshold // eff)
    )
    actual = min(eff, 8, n // max(1, min_per))
    return actual if actual > 1 else 1


def _tile_aligned_ranges(total: int, workers: int, step: int) -> list[tuple[int, int]]:
    """Partition `[0, total)` across workers strictly on multiples of `step` for 0-ULP parity."""
    n_tiles = (total + step - 1) // step
    w = min(workers, n_tiles)
    ranges: list[tuple[int, int]] = []
    for i in range(w):
        t0 = (i * n_tiles) // w
        t1 = ((i + 1) * n_tiles) // w
        if t0 < t1:
            ranges.append((t0 * step, min(total, t1 * step)))
    return ranges


_C_CHI_PHI: tuple[float, float, float, float, float, float] = (
    float(C_CHI_PHI[0]),
    float(C_CHI_PHI[1]),
    float(C_CHI_PHI[2]),
    float(C_CHI_PHI[3]),
    float(C_CHI_PHI[4]),
    float(C_CHI_PHI[5]),
)
_C_MU_PHI: tuple[float, float, float, float, float, float] = (
    float(C_MU_PHI[0]),
    float(C_MU_PHI[1]),
    float(C_MU_PHI[2]),
    float(C_MU_PHI[3]),
    float(C_MU_PHI[4]),
    float(C_MU_PHI[5]),
)
_C_PHI_MU: tuple[float, float, float, float, float, float] = (
    float(C_PHI_MU[0]),
    float(C_PHI_MU[1]),
    float(C_PHI_MU[2]),
    float(C_PHI_MU[3]),
    float(C_PHI_MU[4]),
    float(C_PHI_MU[5]),
)
_C_CHI_MU: tuple[float, float, float, float, float, float] = (
    float(C_CHI_MU[0]),
    float(C_CHI_MU[1]),
    float(C_CHI_MU[2]),
    float(C_CHI_MU[3]),
    float(C_CHI_MU[4]),
    float(C_CHI_MU[5]),
)


def _alloc_aligned_f64_2d(rows: int, cols: int) -> FloatArray:
    """Allocate a 64-byte cache-line-aligned 2-D float64 array for cross-thread SIMD parity."""
    nbytes = rows * cols * 8
    raw: NDArray[np.uint8] = np.empty(nbytes + 64, dtype=np.uint8)
    off = (-int(raw.ctypes.data)) & 63
    arr: FloatArray = raw[off : off + nbytes].view(np.float64).reshape((rows, cols))
    return arr


def _alloc_aligned_bool_2d(rows: int, cols: int) -> _BoolArray:
    """Allocate a 64-byte cache-line-aligned 2-D bool array."""
    nbytes = rows * cols
    raw: NDArray[np.uint8] = np.empty(nbytes + 64, dtype=np.uint8)
    off = (-int(raw.ctypes.data)) & 63
    arr: _BoolArray = raw[off : off + nbytes].view(np.bool_).reshape((rows, cols))
    return arr


def _alloc_workspace(n_float: int, n_bool: int, width: int) -> tuple[FloatArray, _BoolArray]:
    """Allocate a 64-byte-aligned cache-line-padded 2-D float64 scratch pool and a bool pool."""
    stride = width + 8 if width >= 512 else width
    fpool = _alloc_aligned_f64_2d(n_float, stride)
    bpool = _alloc_aligned_bool_2d(n_bool, width)
    return fpool, bpool


class _WorkspaceLease:
    """Zero-generator 64-byte-aligned TLS 16K scratch pool lease with re-entrancy fallback."""

    __slots__ = ("_n_bool", "_n_float", "_owned", "_width")

    def __init__(self, n_float: int, n_bool: int, width: int) -> None:
        self._n_float = n_float
        self._n_bool = n_bool
        self._width = width
        self._owned = False

    def __enter__(self) -> tuple[FloatArray, _BoolArray]:
        width = self._width
        n_float = self._n_float
        n_bool = self._n_bool
        if (
            n_float <= _MAX_POOL_FLOATS
            and n_bool <= _MAX_POOL_BOOLS
            and width <= _POOL_WIDTH
            and not getattr(_POOL_TLS, "in_use", False)
        ):
            fpool: FloatArray | None = getattr(_POOL_TLS, "fpool", None)
            bpool: _BoolArray | None = getattr(_POOL_TLS, "bpool", None)
            if fpool is None or bpool is None:
                fpool = _alloc_aligned_f64_2d(_MAX_POOL_FLOATS, _POOL_STRIDE)
                bpool = _alloc_aligned_bool_2d(_MAX_POOL_BOOLS, _POOL_WIDTH)
                _POOL_TLS.fpool = fpool
                _POOL_TLS.bpool = bpool
            _POOL_TLS.in_use = True
            self._owned = True
            return fpool[:n_float], bpool[:n_bool]
        return _alloc_workspace(n_float, n_bool, width)

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        if self._owned:
            _POOL_TLS.in_use = False
            self._owned = False


_checkout_workspace = _WorkspaceLease


def _is_constant_array(arr: NDArray[Any]) -> bool:
    """Return True if array is 0-D, size-1, or a stride-0 broadcast constant."""
    return arr.size == 1 or (arr.size > 0 and all(s == 0 for s in arr.strides))


def _extract_axis0_1d(arr: NDArray[Any], m: int) -> NDArray[Any] | None:
    """Return a read-only 1-D length-M view if `arr` varies only along axis 0 of (M, K)."""
    if arr.ndim == 2 and arr.shape[0] == m and (arr.shape[1] == 1 or arr.strides[1] == 0):
        view: NDArray[Any] = arr[:, 0]
        view.flags.writeable = False
        return view
    return None


def _extract_axis1_1d(arr: NDArray[Any], k: int) -> NDArray[Any] | None:
    """Return a read-only 1-D length-K view if `arr` varies only along axis 1 of (M, K)."""
    if arr.ndim == 1 and arr.shape[0] == k:
        view: NDArray[Any] = arr.view()
        view.flags.writeable = False
        return view
    if arr.ndim == 2 and arr.shape[1] == k and (arr.shape[0] == 1 or arr.strides[0] == 0):
        view = arr[0, :]
        view.flags.writeable = False
        return view
    return None


def _extract_axis0_or_const(arr: NDArray[Any], m: int) -> NDArray[Any] | None:
    res = _extract_axis0_1d(arr, m)
    if res is not None:
        return res
    if _is_constant_array(arr):
        return np.broadcast_to(np.float64(arr.flat[0]), (m,))
    return None


def _extract_axis1_or_const(arr: NDArray[Any], k: int) -> NDArray[Any] | None:
    res = _extract_axis1_1d(arr, k)
    if res is not None:
        return res
    if _is_constant_array(arr):
        return np.broadcast_to(np.float64(arr.flat[0]), (k,))
    return None


def _to_2d_readonly_np(arr_nd: NDArray[Any], b_len: int, last_dim: int) -> NDArray[Any]:
    if arr_nd.ndim == 2:
        view: NDArray[Any] = arr_nd.view()
        view.flags.writeable = False
        return view
    view = arr_nd.reshape((b_len, last_dim))
    if view is arr_nd:
        view = arr_nd.view()
    view.flags.writeable = False
    return view


def _extract_batch_axis_m(
    arr: NDArray[Any], b_shape: tuple[int, ...], b_len: int, m_dim: int
) -> NDArray[Any] | None:
    """Return read-only `(b_len, m_dim)` if `arr` is constant along axis `-1`."""
    if arr.ndim == 0:
        return np.broadcast_to(np.float64(arr.flat[0]), (b_len, m_dim))
    if not (arr.shape[-1] == 1 or arr.strides[-1] == 0):
        return None
    sliced = arr[..., 0]
    target = (*b_shape, m_dim)
    if sliced.shape != target:
        sliced = np.broadcast_to(sliced, target)
    return _to_2d_readonly_np(sliced, b_len, m_dim)


def _extract_batch_axis_k(
    arr: NDArray[Any], b_shape: tuple[int, ...], b_len: int, k_dim: int
) -> NDArray[Any] | None:
    """Return read-only `(b_len, k_dim)` if `arr` is constant along axis `-2`."""
    if arr.ndim == 0:
        return np.broadcast_to(np.float64(arr.flat[0]), (b_len, k_dim))
    if arr.ndim == 1:
        sliced: NDArray[Any] = arr
    else:
        if not (arr.shape[-2] == 1 or arr.strides[-2] == 0):
            return None
        sliced = arr[..., 0, :]
    target = (*b_shape, k_dim)
    if sliced.shape != target:
        sliced = np.broadcast_to(sliced, target)
    return _to_2d_readonly_np(sliced, b_len, k_dim)


def _as_1d_f64_small(arr: NDArray[Any]) -> FloatArray:
    """Promote a small 1-D O(M)/O(K) view to C-contiguous float64."""
    if arr.dtype == _FLOAT64_DTYPE and arr.flags.c_contiguous and arr.ndim == 1:
        return arr
    return np.ascontiguousarray(arr, dtype=np.float64).reshape(-1)


def _prepare_1d_source(arr: NDArray[Any]) -> tuple[NDArray[Any], bool, bool]:
    """Return `(source, is_direct_f64_1d, is_1d_view)` without upfront full-array copies."""
    if arr.ndim == 1:
        is_direct = arr.dtype == _FLOAT64_DTYPE and arr.flags.c_contiguous
        return arr, is_direct, True
    if arr.flags.c_contiguous:
        v = arr.reshape(-1)
        return v, v.dtype == _FLOAT64_DTYPE, True
    return arr, False, False


def _stage_chunk_f64(
    src: NDArray[Any],
    is_direct: bool,
    is_1d: bool,
    start: int,
    stop: int,
    stage_row: FloatArray,
) -> FloatArray:
    if is_direct:
        out_direct: FloatArray = src[start:stop]
        return out_direct
    buf: FloatArray = stage_row[: stop - start]
    if is_1d:
        np.copyto(buf, src[start:stop])
    else:
        np.copyto(buf, src.flat[start:stop])
    return buf


def _flatten_view(arr: FloatArray) -> FloatArray:
    return arr.reshape(-1) if arr.flags.c_contiguous else np.ravel(arr)


def _validate_out1(out: FloatArray, expected_shape: tuple[int, ...]) -> FloatArray:
    if not isinstance(out, np.ndarray):
        raise TypeError(f"out must be a numpy.ndarray, got {type(out).__name__}.")
    if out.dtype != _FLOAT64_DTYPE:
        raise ValueError(f"out must have dtype float64, got {out.dtype}.")
    if not out.flags.c_contiguous:
        raise ValueError("out must be C-contiguous.")
    if not out.flags.writeable:
        raise ValueError("out must be writeable.")
    if out.shape != expected_shape:
        raise ValueError(f"out shape {out.shape} does not match expected shape {expected_shape}.")
    return out


def _validate_out2(
    out: tuple[FloatArray, FloatArray], expected_shape: tuple[int, ...]
) -> tuple[FloatArray, FloatArray]:
    if not isinstance(out, tuple) or len(out) != 2:
        raise TypeError("out must be a 2-tuple of float64 ndarrays.")
    out0 = _validate_out1(out[0], expected_shape)
    out1 = _validate_out1(out[1], expected_shape)
    if out0 is out1 or np.may_share_memory(out0, out1):
        raise ValueError("out buffers must not share memory with each other.")
    return out0, out1


def _guard_alias4(
    a: NDArray[Any],
    b: NDArray[Any],
    c: NDArray[Any],
    d: NDArray[Any],
    outs: tuple[FloatArray, ...],
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any]]:
    if any(np.may_share_memory(a, o) for o in outs):
        a = a.copy()
    if any(np.may_share_memory(b, o) for o in outs):
        b = b.copy()
    if any(np.may_share_memory(c, o) for o in outs):
        c = c.copy()
    if any(np.may_share_memory(d, o) for o in outs):
        d = d.copy()
    return a, b, c, d


# ---------------------------------------------------------------------------
# Scalar helpers for broadcast-hoisted start points
# ---------------------------------------------------------------------------


def _scalar_sincosd_lat(lat_deg: float) -> tuple[float, float]:
    abs_lat = abs(lat_deg)
    if abs_lat > 45.0:
        ang = (90.0 - abs_lat) * _DEG2RAD
        s_abs = math.cos(ang)
        c_val = math.sin(ang)
    else:
        ang = abs_lat * _DEG2RAD
        s_abs = math.sin(ang)
        c_val = math.cos(ang)
    s_val = math.copysign(s_abs, lat_deg)
    if s_val == 0.0:
        s_val = 0.0
    if c_val == 0.0:
        c_val = 0.0
    return s_val, c_val


def _scalar_sincosd(deg: float) -> tuple[float, float]:
    r = deg if abs(deg) <= 360.0 else math.fmod(deg, 360.0)
    q = float(round(r / 90.0))
    d = (r - 90.0 * q) * _DEG2RAD
    s0 = math.sin(d)
    c0 = math.cos(d)
    qi = int(q) & 3
    if qi == 0:
        sv, cv = s0, c0
    elif qi == 1:
        sv, cv = c0, -s0
    elif qi == 2:
        sv, cv = -s0, -c0
    else:
        sv, cv = -c0, s0
    if sv == 0.0:
        sv = 0.0
    if cv == 0.0:
        cv = 0.0
    return sv, cv


def _scalar_convert_aux(
    coeffs: tuple[float, float, float, float, float, float], y: float, x: float
) -> tuple[float, float]:
    c1, c2, c3, c4, c5, c6 = coeffs
    u = 2.0 * (x - y) * (x + y)
    b5 = u * c6 + c5
    b4 = u * b5 + (c4 - c6)
    b3 = u * b4 - b5 + c3
    b2 = u * b3 - b4 + c2
    b1 = u * b2 - b3 + c1
    d_eta = (2.0 * x * y) * b1
    d2 = d_eta * d_eta
    s_d = d_eta * (1.0 - d2 * (1.0 / 6.0 - d2 * (1.0 / 120.0)))
    c_d = 1.0 - d2 * (0.5 - d2 * (1.0 / 24.0))
    return y * c_d + x * s_d, x * c_d - y * s_d


def _scalar_convert_aux_cos(
    coeffs: tuple[float, float, float, float, float, float], y: float, x: float
) -> float:
    c1, c2, c3, c4, c5, c6 = coeffs
    u = 2.0 * (x - y) * (x + y)
    b5 = u * c6 + c5
    b4 = u * b5 + (c4 - c6)
    b3 = u * b4 - b5 + c3
    b2 = u * b3 - b4 + c2
    b1 = u * b2 - b3 + c1
    d_eta = (2.0 * x * y) * b1
    d2 = d_eta * d_eta
    s_d = d_eta * (1.0 - d2 * (1.0 / 6.0 - d2 * (1.0 / 120.0)))
    c_d = 1.0 - d2 * (0.5 - d2 * (1.0 / 24.0))
    return x * c_d - y * s_d


# ---------------------------------------------------------------------------
# In-place scratch-buffer math kernels (called inside top-level np.errstate)
# ---------------------------------------------------------------------------


def _sincosd_lat_inplace(
    lat_deg: FloatArray,
    abs_lat: FloatArray,
    y_out: FloatArray,
    x_out: FloatArray,
    t0: FloatArray,
    t1: FloatArray,
    b0: _BoolArray,
) -> None:
    """In-place exact (sin, cos) for validated latitudes in [-90, 90] reusing `abs_lat`."""
    np.greater(abs_lat, 45.0, out=b0)
    np.subtract(90.0, abs_lat, out=t0)
    np.minimum(t0, abs_lat, out=t0)
    t0 *= _DEG2RAD
    np.sin(t0, out=t1)
    np.cos(t0, out=t0)
    if not bool(b0.any()):
        np.copysign(t1, lat_deg, out=y_out)
        y_out += 0.0
        np.copyto(x_out, t0)
    elif bool(b0.all()):
        np.copysign(t0, lat_deg, out=y_out)
        y_out += 0.0
        np.copyto(x_out, t1)
    else:
        y_out[:] = np.where(b0, t0, t1)
        np.copysign(y_out, lat_deg, out=y_out)
        y_out += 0.0
        x_out[:] = np.where(b0, t1, t0)


def _sincosd_inplace(
    deg: FloatArray,
    az_abs_max: float,
    s_out: FloatArray,
    c_out: FloatArray,
    t0: FloatArray,
    t1: FloatArray,
    t2: FloatArray,
    b0: _BoolArray,
    b1: _BoolArray,
) -> None:
    """In-place exact quadrant-reduced (sin, cos) for finite angles in degrees."""
    if az_abs_max <= 360.0:
        r = deg
    elif az_abs_max <= 1e12:
        np.divide(deg, 360.0, out=t0)
        np.rint(t0, out=t0)
        t0 *= 360.0
        np.subtract(deg, t0, out=t2)
        r = t2
    else:
        np.fmod(deg, 360.0, out=t2)
        r = t2

    np.divide(r, 90.0, out=t0)
    np.rint(t0, out=t0)
    qi = t0.astype(np.int8)
    qi &= 3

    t0 *= 90.0
    np.subtract(r, t0, out=t0)
    t0 *= _DEG2RAD
    np.sin(t0, out=t1)
    np.cos(t0, out=t0)

    np.equal(qi, 1, out=b0)
    np.equal(qi, 3, out=b1)
    b0 |= b1
    s_out[:] = np.where(b0, t0, t1)
    np.negative(t1, out=t2)
    c_out[:] = np.where(b0, t2, t0)

    np.greater_equal(qi, 2, out=b1)
    np.negative(s_out, out=s_out, where=b1)
    np.negative(c_out, out=c_out, where=b1)
    s_out += 0.0
    c_out += 0.0


def _ang_diff_inplace(
    lon1: FloatArray,
    lon2: FloatArray,
    lo1_in180: bool,
    lo2_in180: bool,
    lo1_in1e12: bool,
    lo2_in1e12: bool,
    out: FloatArray,
    t0: FloatArray,
    t1: FloatArray,
    t2: FloatArray,
    t3: FloatArray,
    t4: FloatArray,
    b0: _BoolArray,
    b1: _BoolArray,
) -> None:
    """In-place GeographicLib AngDiff with TwoSum precision (exact up to ±DBL_MAX)."""
    if lo1_in180 and lo2_in180:
        np.subtract(lon2, lon1, out=out)
        if float(_um_min(out)) > -180.0 and float(_um_max(out)) < 180.0:
            out += 0.0
            return
        np.negative(lon1, out=t0)
        b_arr = lon2
    else:
        np.negative(lon1, out=t0)
        if not lo1_in180:
            if lo1_in1e12:
                np.divide(t0, 360.0, out=t1)
                np.rint(t1, out=t1)
                t1 *= 360.0
                t0 -= t1
            else:
                t0[:] = _rem360_ieee_noerr(t0)

        if lo2_in180:
            b_arr = lon2
        elif lo2_in1e12:
            np.divide(lon2, 360.0, out=t1)
            np.rint(t1, out=t1)
            t1 *= 360.0
            np.subtract(lon2, t1, out=t1)
            b_arr = t1
        else:
            t1[:] = _rem360_ieee_noerr(lon2)
            b_arr = t1

        np.add(t0, b_arr, out=out)

    np.subtract(out, t0, out=t3)
    np.subtract(out, t3, out=t4)
    np.subtract(t0, t4, out=t2)
    np.subtract(b_arr, t3, out=t4)
    t2 += t4

    if float(_um_min(out)) < -180.0 or float(_um_max(out)) > 180.0:
        np.divide(out, 360.0, out=t0)
        np.rint(t0, out=t0)
        t0 *= 360.0
        np.subtract(out, t0, out=t0)
        np.add(t0, t2, out=out)
        np.subtract(out, t0, out=t3)
        np.subtract(out, t3, out=t4)
        np.subtract(t0, t4, out=t1)
        np.subtract(t2, t3, out=t4)
        t1 += t4
        t_cur = t1
    else:
        t_cur = t2

    np.equal(out, 0.0, out=b0)
    np.abs(out, out=t3)
    np.equal(t3, 180.0, out=b1)
    b0 |= b1
    if bool(b0.any()):
        t_b = t_cur[b0]
        sign_src = np.where(t_b != 0.0, -t_b, lon2[b0] - lon1[b0])
        out[b0] = np.copysign(out[b0], sign_src)

    out += t_cur


def _ang_diff_1tok_inplace(
    lo1_scalar: float,
    rem_neg_lo1: float,
    lon2: FloatArray,
    lo2_in180: bool,
    lo2_in1e12: bool,
    out: FloatArray,
    t0: FloatArray,
    t1: FloatArray,
    t2: FloatArray,
    t3: FloatArray,
    t4: FloatArray,
    b0: _BoolArray,
    b1: _BoolArray,
) -> None:
    """In-place AngDiff with scalar start longitude hoisted."""
    if lo2_in180:
        np.add(rem_neg_lo1, lon2, out=out)
        if float(_um_min(out)) > -180.0 and float(_um_max(out)) < 180.0:
            out += 0.0
            return
        b_arr = lon2
    elif lo2_in1e12:
        np.divide(lon2, 360.0, out=t1)
        np.rint(t1, out=t1)
        t1 *= 360.0
        np.subtract(lon2, t1, out=t1)
        b_arr = t1
        np.add(rem_neg_lo1, b_arr, out=out)
    else:
        t1[:] = _rem360_ieee_noerr(lon2)
        b_arr = t1
        np.add(rem_neg_lo1, b_arr, out=out)

    np.subtract(out, rem_neg_lo1, out=t3)
    np.subtract(out, t3, out=t4)
    np.subtract(rem_neg_lo1, t4, out=t2)
    np.subtract(b_arr, t3, out=t4)
    t2 += t4

    if float(_um_min(out)) < -180.0 or float(_um_max(out)) > 180.0:
        np.divide(out, 360.0, out=t0)
        np.rint(t0, out=t0)
        t0 *= 360.0
        np.subtract(out, t0, out=t0)
        np.add(t0, t2, out=out)
        np.subtract(out, t0, out=t3)
        np.subtract(out, t3, out=t4)
        np.subtract(t0, t4, out=t1)
        np.subtract(t2, t3, out=t4)
        t1 += t4
        t_cur = t1
    else:
        t_cur = t2

    np.equal(out, 0.0, out=b0)
    np.abs(out, out=t3)
    np.equal(t3, 180.0, out=b1)
    b0 |= b1
    if bool(b0.any()):
        t_b = t_cur[b0]
        sign_src = np.where(t_b != 0.0, -t_b, lon2[b0] - lo1_scalar)
        out[b0] = np.copysign(out[b0], sign_src)

    out += t_cur


def _ang_diff_kto1_inplace(
    lon1: FloatArray,
    lo1_in180: bool,
    lo1_in1e12: bool,
    lo2_scalar: float,
    rem_lo2: float,
    out: FloatArray,
    t0: FloatArray,
    t1: FloatArray,
    t2: FloatArray,
    t3: FloatArray,
    t4: FloatArray,
    b0: _BoolArray,
    b1: _BoolArray,
) -> None:
    """In-place AngDiff with scalar destination longitude hoisted (`K -> 1`)."""
    if lo1_in180:
        np.subtract(rem_lo2, lon1, out=out)
        if float(_um_min(out)) > -180.0 and float(_um_max(out)) < 180.0:
            out += 0.0
            return
        np.negative(lon1, out=t0)
    else:
        np.negative(lon1, out=t0)
        if lo1_in1e12:
            np.divide(t0, 360.0, out=t1)
            np.rint(t1, out=t1)
            t1 *= 360.0
            t0 -= t1
        else:
            t0[:] = _rem360_ieee_noerr(t0)
        np.add(t0, rem_lo2, out=out)

    np.subtract(out, t0, out=t3)
    np.subtract(out, t3, out=t4)
    np.subtract(t0, t4, out=t2)
    np.subtract(rem_lo2, t3, out=t4)
    t2 += t4

    if float(_um_min(out)) < -180.0 or float(_um_max(out)) > 180.0:
        np.divide(out, 360.0, out=t0)
        np.rint(t0, out=t0)
        t0 *= 360.0
        np.subtract(out, t0, out=t0)
        np.add(t0, t2, out=out)
        np.subtract(out, t0, out=t3)
        np.subtract(out, t3, out=t4)
        np.subtract(t0, t4, out=t1)
        np.subtract(t2, t3, out=t4)
        t1 += t4
        t_cur = t1
    else:
        t_cur = t2

    np.equal(out, 0.0, out=b0)
    np.abs(out, out=t3)
    np.equal(t3, 180.0, out=b1)
    b0 |= b1
    if bool(b0.any()):
        t_b = t_cur[b0]
        sign_src = np.where(t_b != 0.0, -t_b, lo2_scalar - lon1[b0])
        out[b0] = np.copysign(out[b0], sign_src)

    out += t_cur


def _atan2d_wrap360_inplace(
    y: FloatArray,
    x: FloatArray,
    out: FloatArray,
    t0: FloatArray,
    t1: FloatArray,
    t2: FloatArray,
    t3: FloatArray,
    b0: _BoolArray,
    b1: _BoolArray,
) -> None:
    """Fused wrap360(atan2d(y, x)) for non-NaN inputs, eliminating `np.mod(..., 360.0)`."""
    np.abs(y, out=t0)
    np.abs(x, out=t1)
    np.greater(t0, t1, out=b0)
    np.minimum(t0, t1, out=t2)
    np.maximum(t0, t1, out=t3)
    np.arctan2(t2, t3, out=t0)
    t0 *= _RAD2DEG

    np.less(x, 0.0, out=b1)
    np.subtract(90.0, t0, out=t1)
    np.add(90.0, t0, out=t2)
    t3[:] = np.where(b1, t2, t1)
    np.subtract(180.0, t0, out=t1)
    t2[:] = np.where(b1, t1, t0)
    out[:] = np.where(b0, t3, t2)

    np.less(y, 0.0, out=b0)
    if bool(b0.any()):
        np.subtract(360.0, out, out=t1)
        out[:] = np.where(b0, t1, out)
        np.greater_equal(out, 360.0, out=b1)
        if bool(b1.any()):
            out[b1] = 0.0
    out += 0.0


def _atan2d_lat_inplace(
    y: FloatArray,
    x: FloatArray,
    out: FloatArray,
    t0: FloatArray,
    t1: FloatArray,
    t2: FloatArray,
    b0: _BoolArray,
) -> None:
    """Fast 2-octant atan2d for latitudes (`x = cos(phi) >= 0`), with safe fallback."""
    if float(_um_min(x, None)) < 0.0:
        out[:] = _atan2d_noerr(y, x)
        return
    np.abs(y, out=t0)
    np.greater(t0, x, out=b0)
    np.minimum(t0, x, out=t1)
    np.maximum(t0, x, out=t2)
    np.arctan2(t1, t2, out=t0)
    t0 *= _RAD2DEG
    np.subtract(90.0, t0, out=t1)
    out[:] = np.where(b0, t1, t0)
    np.copysign(out, y, out=out)


def _scalar_wrap_lon180(deg: float) -> float:
    """Wrap scalar longitude in degrees into [-180, 180) up to ±DBL_MAX."""
    if -180.0 <= deg < 180.0:
        return 0.0 if deg == 0.0 else deg
    if not math.isfinite(deg):
        return math.nan
    r = math.remainder(deg, 360.0)
    if r >= 180.0:
        return -180.0
    return 0.0 if r == 0.0 else r


def _wrap_lon180_arr(deg: FloatArray) -> FloatArray:
    """Exact vectorized wrap to [-180, 180) up to ±DBL_MAX (called inside `np.errstate`)."""
    if deg.size == 0:
        return deg.copy()
    in_range = (deg >= -180.0) & (deg < 180.0)
    if bool(in_range.all()):
        return deg + 0.0
    r = _rem360_ieee_noerr(deg)
    r = np.where(r >= 180.0, -180.0, r)
    out_w: FloatArray = np.where(in_range, deg, r) + 0.0
    return out_w


def _wrap_lon180_inplace(
    lo1: FloatArray | float,
    dlon_deg: FloatArray,
    out: FloatArray,
    t0: FloatArray,
    b0: _BoolArray,
) -> None:
    """In-place exact `wrap_lon180(lo1 + dlon_deg)` up to ±DBL_MAX (inside `np.errstate`).

    Pre-wraps `lo1` into `[-180, 180)` when needed and reduces `|dlon_deg| >= 180` via
    IEEE 754 remainder before adding `base_lon + dlon_deg`, avoiding Greenwich
    `+180 % 360 - 180` mantissa loss and absorption at large `|lon1|` or `|dlon_deg|`.
    """
    if isinstance(lo1, float):
        base_lo1: FloatArray | float = (
            (0.0 if lo1 == 0.0 else lo1) if -180.0 <= lo1 < 180.0 else _scalar_wrap_lon180(lo1)
        )
    else:
        lo1_min = float(_um_min(lo1, None))
        lo1_max = float(_um_max(lo1, None))
        base_lo1 = lo1 if (lo1_min >= -180.0 and lo1_max < 180.0) else _wrap_lon180_arr(lo1)

    dl_min = float(_um_min(dlon_deg, None))
    dl_max = float(_um_max(dlon_deg, None))
    if dl_min > -180.0 and dl_max < 180.0:
        dl = dlon_deg
    else:
        np.abs(dlon_deg, out=t0)
        np.greater_equal(t0, 180.0, out=b0)
        if bool(b0.any()):
            t0[:] = dlon_deg
            t0[b0] = _rem360_ieee_noerr(dlon_deg[b0])
            dl = t0
        else:
            dl = dlon_deg

    np.add(base_lo1, dl, out=out)
    # base_lo1 in [-180, 180) and dl in [-180, 180] => finite out in [-360, 360]
    np.greater_equal(out, 180.0, out=b0)
    if bool(b0.any()):
        out[b0] -= 360.0
    np.less(out, -180.0, out=b0)
    if bool(b0.any()):
        out[b0] += 360.0
    out += 0.0


# ---------------------------------------------------------------------------
# Inverse chunk & broadcast-hoisted kernels
# ---------------------------------------------------------------------------


def _rhumb_inverse_chunk(
    lat1: FloatArray,
    lon1: FloatArray,
    lat2: FloatArray,
    lon2: FloatArray,
    out_azi: FloatArray,
    out_s12: FloatArray,
    fpool: FloatArray,
    bpool: _BoolArray,
    *,
    a_rad: float = WGS84_A,
    e2: float = WGS84_E2,
    rq: float = WGS84_RQ,
    c_chi_phi: _Coeff6 = _C_CHI_PHI,
    c_mu_phi: _Coeff6 = _C_MU_PHI,
) -> None:
    """In-place scratch-reusing inverse chunk kernel (called inside top-level `np.errstate`)."""
    m = lat1.size
    abs_la1 = fpool[0, :m]
    abs_la2 = fpool[1, :m]
    phi12 = fpool[2, :m]
    lam12 = fpool[3, :m]
    y1 = fpool[4, :m]
    x1 = fpool[5, :m]
    y2 = fpool[6, :m]
    x2 = fpool[7, :m]
    xc1 = fpool[8, :m]
    c2_2 = fpool[9, :m]
    s2_2 = fpool[10, :m]
    xc2 = fpool[11, :m]
    dx = fpool[12, :m]
    chi12 = fpool[13, :m]
    mu12 = fpool[14, :m]
    t0 = fpool[15, :m]
    t1 = fpool[16, :m]
    t2 = fpool[17, :m]

    b0 = bpool[0, :m]
    b1 = bpool[1, :m]
    valid = bpool[2, :m]
    b3 = bpool[3, :m]

    # Overflow-safe domain & finiteness check up to +-DBL_MAX (never lon1 + lon2!)
    np.abs(lat1, out=abs_la1)
    np.abs(lat2, out=abs_la2)
    lo1_min = float(_um_min(lon1))
    lo1_max = float(_um_max(lon1))
    lo2_min = float(_um_min(lon2))
    lo2_max = float(_um_max(lon2))
    all_valid = (
        float(_um_max(abs_la1)) <= 90.0
        and float(_um_max(abs_la2)) <= 90.0
        and math.isfinite(lo1_min)
        and math.isfinite(lo1_max)
        and math.isfinite(lo2_min)
        and math.isfinite(lo2_max)
    )
    if all_valid:
        la1, lo1, la2, lo2 = lat1, lon1, lat2, lon2
        lo1_in180 = lo1_min >= -180.0 and lo1_max <= 180.0
        lo2_in180 = lo2_min >= -180.0 and lo2_max <= 180.0
        lo1_in1e12 = lo1_min >= -1e12 and lo1_max <= 1e12
        lo2_in1e12 = lo2_min >= -1e12 and lo2_max <= 1e12
    else:
        np.less_equal(abs_la1, 90.0, out=valid)
        np.less_equal(abs_la2, 90.0, out=b0)
        valid &= b0
        # (x - x) == 0.0 is True for all finite floats up to +-DBL_MAX and False for NaN/Inf
        np.subtract(lon1, lon1, out=t0)
        np.equal(t0, 0.0, out=b0)
        valid &= b0
        np.subtract(lon2, lon2, out=t0)
        np.equal(t0, 0.0, out=b0)
        valid &= b0
        la1 = np.where(valid, lat1, 0.0)
        lo1 = np.where(valid, lon1, 0.0)
        la2 = np.where(valid, lat2, 0.0)
        lo2 = np.where(valid, lon2, 0.0)
        np.abs(la1, out=abs_la1)
        np.abs(la2, out=abs_la2)
        lo1_in180 = False
        lo2_in180 = False
        lo1_in1e12 = float(_um_min(lo1)) >= -1e12 and float(_um_max(lo1)) <= 1e12
        lo2_in1e12 = float(_um_min(lo2)) >= -1e12 and float(_um_max(lo2)) <= 1e12

    np.subtract(la2, la1, out=phi12)
    phi12 *= _DEG2RAD
    _ang_diff_inplace(
        lo1,
        lo2,
        lo1_in180,
        lo2_in180,
        lo1_in1e12,
        lo2_in1e12,
        lam12,
        t0,
        t1,
        t2,
        chi12,
        mu12,
        b0,
        b1,
    )
    lam12 *= _DEG2RAD

    _sincosd_lat_inplace(la1, abs_la1, y1, x1, t0, t1, b0)
    _sincosd_lat_inplace(la2, abs_la2, y2, x2, t0, t1, b0)

    c2_1 = abs_la1
    s2_1 = abs_la2
    np.subtract(x1, y1, out=c2_1)
    np.add(x1, y1, out=t0)
    c2_1 *= t0
    np.multiply(x1, y1, out=s2_1)
    _convert_aux_cos_from_cs_inplace(c_chi_phi, y1, x1, c2_1, s2_1, xc1, t0, t1, t2, dx)

    np.subtract(x2, y2, out=c2_2)
    np.add(x2, y2, out=t0)
    c2_2 *= t0
    np.multiply(x2, y2, out=s2_2)
    _convert_aux_cos_from_cs_inplace(c_chi_phi, y2, x2, c2_2, s2_2, xc2, t0, t1, t2, dx)

    x_bar = c2_1
    z_bar = s2_1
    d2q_dx = c2_2
    dz = s2_2
    _dclenshaw_setup_from_cs_inplace(
        y1,
        x1,
        y2,
        x2,
        c2_1,
        s2_1,
        c2_2,
        s2_2,
        phi12,
        x_bar,
        dx,
        d2q_dx,
        z_bar,
        dz,
        t0,
        t1,
        t2,
        b0,
    )
    _dclenshaw_eval6_inplace(
        c_chi_phi, x_bar, dx, d2q_dx, z_bar, dz, chi12, y2, x2, mu12, t0, t1, t2
    )
    chi12 += 1.0
    chi12 *= phi12

    _dclenshaw_eval6_inplace(
        c_mu_phi, x_bar, dx, d2q_dx, z_bar, dz, mu12, y2, x2, out_s12, t0, t1, t2
    )
    mu12 += 1.0
    mu12 *= phi12

    psi12 = fpool[0, :m]
    np.reciprocal(xc1, out=t0)
    np.reciprocal(xc2, out=t1)
    t0 += t1
    np.multiply(chi12, 0.5, out=t1)
    np.tan(t1, out=t1)
    t0 *= t1
    np.arcsinh(t0, out=psi12)

    has_same_pole = False
    if float(_um_min(x1)) == 0.0:
        np.equal(x1, 0.0, out=b3)
        np.equal(la1, la2, out=b0)
        b3 &= b0
        has_same_pole = bool(b3.any())
        if has_same_pole:
            psi12[b3] = 0.0

    lam12 += 0.0
    psi12 += 0.0
    _atan2d_wrap360_inplace(lam12, psi12, out_azi, t0, t1, t2, y2, b0, b1)

    np.equal(psi12, 0.0, out=b0)
    has_zero_psi = bool(b0.any())
    if has_zero_psi:
        np.equal(lam12, 0.0, out=b1)
        b1 &= b0
        if has_same_pole:
            b1 &= ~b3
        if bool(b1.any()):
            out_azi[b1] = 0.0

    np.abs(phi12, out=t0)
    has_zonal = (float(_um_min(t0)) < 1e-100) or has_zero_psi or has_same_pole
    has_polar = math.isinf(float(_um_max(psi12))) or math.isinf(float(_um_min(psi12)))

    if not has_zonal and not has_polar:
        # |lam12| <= pi and 0.99e-100 <= |psi12| < 1e100: sqrt is overflow/underflow-safe
        np.multiply(lam12, lam12, out=out_s12)
        np.multiply(psi12, psi12, out=t0)
        out_s12 += t0
        np.sqrt(out_s12, out=out_s12)
        out_s12 *= rq
        np.divide(mu12, psi12, out=t0)
        np.abs(t0, out=t0)
        out_s12 *= t0
        out_s12 += 0.0
    else:
        zonal = (t0 < 1e-100) | b0
        if has_same_pole:
            zonal |= b3
        polar = np.isinf(psi12)
        safe_psi = np.where(zonal | polar, 1.0, psi12)
        np.hypot(lam12, safe_psi, out=out_s12)
        out_s12 *= rq
        np.divide(mu12, safe_psi, out=t1)
        np.abs(t1, out=t1)
        out_s12 *= t1
        if has_zonal:
            r_par = a_rad * x1 / np.sqrt(1.0 - e2 * y1 * y1)
            out_s12[zonal] = r_par[zonal] * np.abs(lam12[zonal])
        if has_polar:
            out_s12[polar] = rq * np.abs(mu12[polar])
        out_s12 += 0.0

    if not all_valid:
        out_azi[~valid] = np.nan
        out_s12[~valid] = np.nan


def _rhumb_inverse_1tok_chunk(
    la1: float,
    lo1: float,
    rem_neg_lo1: float,
    y1: float,
    x1: float,
    c2_1: float,
    s2_1: float,
    inv_xc1: float,
    r_par1: float,
    at_pole1: bool,
    lat2: FloatArray,
    lon2: FloatArray,
    out_azi: FloatArray,
    out_s12: FloatArray,
    fpool: FloatArray,
    bpool: _BoolArray,
    *,
    rq: float = WGS84_RQ,
    c_chi_phi: _Coeff6 = _C_CHI_PHI,
    c_mu_phi: _Coeff6 = _C_MU_PHI,
) -> None:
    """Inverse chunk kernel with start-point `(lat1, lon1)` hoisted to Python scalars."""
    m = lat2.size
    abs_la2 = fpool[0, :m]
    phi12 = fpool[1, :m]
    lam12 = fpool[2, :m]
    y2 = fpool[3, :m]
    x2 = fpool[4, :m]
    c2_2 = fpool[5, :m]
    s2_2 = fpool[6, :m]
    xc2 = fpool[7, :m]
    dx = fpool[8, :m]
    chi12 = fpool[9, :m]
    mu12 = fpool[10, :m]
    x_bar = fpool[11, :m]
    z_bar = fpool[12, :m]
    t0 = fpool[13, :m]
    t1 = fpool[14, :m]
    t2 = fpool[15, :m]

    b0 = bpool[0, :m]
    b1 = bpool[1, :m]
    valid = bpool[2, :m]
    b3 = bpool[3, :m]

    np.abs(lat2, out=abs_la2)
    lo2_min = float(_um_min(lon2))
    lo2_max = float(_um_max(lon2))
    all_valid = (
        float(_um_max(abs_la2)) <= 90.0 and math.isfinite(lo2_min) and math.isfinite(lo2_max)
    )
    if all_valid:
        la2, lo2 = lat2, lon2
        lo2_in180 = lo2_min >= -180.0 and lo2_max <= 180.0
        lo2_in1e12 = lo2_min >= -1e12 and lo2_max <= 1e12
    else:
        np.less_equal(abs_la2, 90.0, out=valid)
        np.subtract(lon2, lon2, out=t0)
        np.equal(t0, 0.0, out=b0)
        valid &= b0
        la2 = np.where(valid, lat2, 0.0)
        lo2 = np.where(valid, lon2, 0.0)
        np.abs(la2, out=abs_la2)
        lo2_in180 = False
        lo2_in1e12 = float(_um_min(lo2)) >= -1e12 and float(_um_max(lo2)) <= 1e12

    np.subtract(la2, la1, out=phi12)
    phi12 *= _DEG2RAD
    _ang_diff_1tok_inplace(
        lo1, rem_neg_lo1, lo2, lo2_in180, lo2_in1e12, lam12, t0, t1, t2, chi12, mu12, b0, b1
    )
    lam12 *= _DEG2RAD

    _sincosd_lat_inplace(la2, abs_la2, y2, x2, t0, t1, b0)

    np.subtract(x2, y2, out=c2_2)
    np.add(x2, y2, out=t0)
    c2_2 *= t0
    np.multiply(x2, y2, out=s2_2)
    _convert_aux_cos_from_cs_inplace(c_chi_phi, y2, x2, c2_2, s2_2, xc2, t0, t1, t2, dx)

    d2q_dx = c2_2
    dz = s2_2
    _dclenshaw_setup_from_cs_inplace(
        y1,
        x1,
        y2,
        x2,
        c2_1,
        s2_1,
        c2_2,
        s2_2,
        phi12,
        x_bar,
        dx,
        d2q_dx,
        z_bar,
        dz,
        t0,
        t1,
        t2,
        b0,
    )
    _dclenshaw_eval6_inplace(
        c_chi_phi, x_bar, dx, d2q_dx, z_bar, dz, chi12, y2, x2, mu12, t0, t1, t2
    )
    chi12 += 1.0
    chi12 *= phi12

    _dclenshaw_eval6_inplace(
        c_mu_phi, x_bar, dx, d2q_dx, z_bar, dz, mu12, y2, x2, out_s12, t0, t1, t2
    )
    mu12 += 1.0
    mu12 *= phi12

    psi12 = fpool[0, :m]
    has_same_pole = False
    if at_pole1:
        np.equal(la2, la1, out=b3)
        has_same_pole = bool(b3.any())
        np.copysign(np.inf, chi12, out=psi12)
        if has_same_pole:
            psi12[b3] = 0.0
    else:
        np.reciprocal(xc2, out=t0)
        t0 += inv_xc1
        np.multiply(chi12, 0.5, out=t1)
        np.tan(t1, out=t1)
        t0 *= t1
        np.arcsinh(t0, out=psi12)

    lam12 += 0.0
    psi12 += 0.0
    _atan2d_wrap360_inplace(lam12, psi12, out_azi, t0, t1, t2, y2, b0, b1)

    np.equal(psi12, 0.0, out=b0)
    has_zero_psi = bool(b0.any())
    if has_zero_psi:
        np.equal(lam12, 0.0, out=b1)
        b1 &= b0
        if has_same_pole:
            b1 &= ~b3
        if bool(b1.any()):
            out_azi[b1] = 0.0

    np.abs(phi12, out=t0)
    has_zonal = (float(_um_min(t0)) < 1e-100) or has_zero_psi or has_same_pole
    has_polar = math.isinf(float(_um_max(psi12))) or math.isinf(float(_um_min(psi12)))

    if not has_zonal and not has_polar:
        np.multiply(lam12, lam12, out=out_s12)
        np.multiply(psi12, psi12, out=t0)
        out_s12 += t0
        np.sqrt(out_s12, out=out_s12)
        out_s12 *= rq
        np.divide(mu12, psi12, out=t0)
        np.abs(t0, out=t0)
        out_s12 *= t0
        out_s12 += 0.0
    else:
        zonal = (t0 < 1e-100) | b0
        if has_same_pole:
            zonal |= b3
        polar = np.isinf(psi12)
        safe_psi = np.where(zonal | polar, 1.0, psi12)
        np.hypot(lam12, safe_psi, out=out_s12)
        out_s12 *= rq
        np.divide(mu12, safe_psi, out=t1)
        np.abs(t1, out=t1)
        out_s12 *= t1
        if has_zonal:
            out_s12[zonal] = r_par1 * np.abs(lam12[zonal])
        if has_polar:
            out_s12[polar] = rq * np.abs(mu12[polar])
        out_s12 += 0.0

    if not all_valid:
        out_azi[~valid] = np.nan
        out_s12[~valid] = np.nan


def _rhumb_inverse_kto1_chunk(
    lat1: FloatArray,
    lon1: FloatArray,
    la2: float,
    lo2: float,
    rem_lo2: float,
    y2: float,
    x2: float,
    c2_2: float,
    s2_2: float,
    inv_xc2: float,
    r_par2: float,
    at_pole2: bool,
    out_azi: FloatArray,
    out_s12: FloatArray,
    fpool: FloatArray,
    bpool: _BoolArray,
    *,
    rq: float = WGS84_RQ,
    c_chi_phi: _Coeff6 = _C_CHI_PHI,
    c_mu_phi: _Coeff6 = _C_MU_PHI,
) -> None:
    """Inverse chunk kernel with destination `(lat2, lon2)` hoisted to Python scalars (`K -> 1`)."""
    m = lat1.size
    abs_la1 = fpool[0, :m]
    phi12 = fpool[1, :m]
    lam12 = fpool[2, :m]
    y1 = fpool[3, :m]
    x1 = fpool[4, :m]
    c2_1 = fpool[5, :m]
    s2_1 = fpool[6, :m]
    xc1 = fpool[7, :m]
    dx = fpool[8, :m]
    chi12 = fpool[9, :m]
    mu12 = fpool[10, :m]
    x_bar = fpool[11, :m]
    z_bar = fpool[12, :m]
    t0 = fpool[13, :m]
    t1 = fpool[14, :m]
    t2 = fpool[15, :m]

    b0 = bpool[0, :m]
    b1 = bpool[1, :m]
    valid = bpool[2, :m]
    b3 = bpool[3, :m]

    np.abs(lat1, out=abs_la1)
    lo1_min = float(_um_min(lon1))
    lo1_max = float(_um_max(lon1))
    all_valid = (
        float(_um_max(abs_la1)) <= 90.0 and math.isfinite(lo1_min) and math.isfinite(lo1_max)
    )
    if all_valid:
        la1, lo1 = lat1, lon1
        lo1_in180 = lo1_min >= -180.0 and lo1_max <= 180.0
        lo1_in1e12 = lo1_min >= -1e12 and lo1_max <= 1e12
    else:
        np.less_equal(abs_la1, 90.0, out=valid)
        np.subtract(lon1, lon1, out=t0)
        np.equal(t0, 0.0, out=b0)
        valid &= b0
        la1 = np.where(valid, lat1, 0.0)
        lo1 = np.where(valid, lon1, 0.0)
        np.abs(la1, out=abs_la1)
        lo1_in180 = False
        lo1_in1e12 = float(_um_min(lo1)) >= -1e12 and float(_um_max(lo1)) <= 1e12

    np.subtract(la2, la1, out=phi12)
    phi12 *= _DEG2RAD
    _ang_diff_kto1_inplace(
        lo1, lo1_in180, lo1_in1e12, lo2, rem_lo2, lam12, t0, t1, t2, chi12, mu12, b0, b1
    )
    lam12 *= _DEG2RAD

    _sincosd_lat_inplace(la1, abs_la1, y1, x1, t0, t1, b0)

    np.subtract(x1, y1, out=c2_1)
    np.add(x1, y1, out=t0)
    c2_1 *= t0
    np.multiply(x1, y1, out=s2_1)
    _convert_aux_cos_from_cs_inplace(c_chi_phi, y1, x1, c2_1, s2_1, xc1, t0, t1, t2, dx)

    d2q_dx = c2_1
    dz = s2_1
    np.negative(phi12, out=mu12)
    _dclenshaw_setup_from_cs_inplace(
        y2,
        x2,
        y1,
        x1,
        c2_2,
        s2_2,
        c2_1,
        s2_1,
        mu12,
        x_bar,
        dx,
        d2q_dx,
        z_bar,
        dz,
        t0,
        t1,
        t2,
        b0,
    )
    _dclenshaw_eval6_inplace(
        c_chi_phi, x_bar, dx, d2q_dx, z_bar, dz, chi12, y1, x1, mu12, t0, t1, t2
    )
    chi12 += 1.0
    chi12 *= phi12

    _dclenshaw_eval6_inplace(
        c_mu_phi, x_bar, dx, d2q_dx, z_bar, dz, mu12, y1, x1, out_s12, t0, t1, t2
    )
    mu12 += 1.0
    mu12 *= phi12

    psi12 = fpool[0, :m]
    has_same_pole = False
    if at_pole2:
        np.equal(la1, la2, out=b3)
        has_same_pole = bool(b3.any())
        np.copysign(np.inf, chi12, out=psi12)
        if has_same_pole:
            psi12[b3] = 0.0
    else:
        np.reciprocal(xc1, out=t0)
        t0 += inv_xc2
        np.multiply(chi12, 0.5, out=t1)
        np.tan(t1, out=t1)
        t0 *= t1
        np.arcsinh(t0, out=psi12)

    lam12 += 0.0
    psi12 += 0.0
    _atan2d_wrap360_inplace(lam12, psi12, out_azi, t0, t1, t2, y1, b0, b1)

    np.equal(psi12, 0.0, out=b0)
    has_zero_psi = bool(b0.any())
    if has_zero_psi:
        np.equal(lam12, 0.0, out=b1)
        b1 &= b0
        if has_same_pole:
            b1 &= ~b3
        if bool(b1.any()):
            out_azi[b1] = 0.0

    np.abs(phi12, out=t0)
    has_zonal = (float(_um_min(t0)) < 1e-100) or has_zero_psi or has_same_pole
    has_polar = math.isinf(float(_um_max(psi12))) or math.isinf(float(_um_min(psi12)))

    if not has_zonal and not has_polar:
        np.multiply(lam12, lam12, out=out_s12)
        np.multiply(psi12, psi12, out=t0)
        out_s12 += t0
        np.sqrt(out_s12, out=out_s12)
        out_s12 *= rq
        np.divide(mu12, psi12, out=t0)
        np.abs(t0, out=t0)
        out_s12 *= t0
        out_s12 += 0.0
    else:
        zonal = (t0 < 1e-100) | b0
        if has_same_pole:
            zonal |= b3
        polar = np.isinf(psi12)
        safe_psi = np.where(zonal | polar, 1.0, psi12)
        np.hypot(lam12, safe_psi, out=out_s12)
        out_s12 *= rq
        np.divide(mu12, safe_psi, out=t1)
        np.abs(t1, out=t1)
        out_s12 *= t1
        if has_zonal:
            out_s12[zonal] = r_par2 * np.abs(lam12[zonal])
        if has_polar:
            out_s12[polar] = rq * np.abs(mu12[polar])
        out_s12 += 0.0

    if not all_valid:
        out_azi[~valid] = np.nan
        out_s12[~valid] = np.nan


def _rhumb_inverse_mxk_numpy(
    la1_raw: NDArray[Any],
    lo1_raw: NDArray[Any],
    la2_raw: NDArray[Any],
    lo2_raw: NDArray[Any],
    *,
    out_azi: FloatArray | None = None,
    out_s12: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Pairwise `(M, 1) x (1, K)` inverse kernel hoisting all `M` starts and `K` ends."""
    la1_1d = _as_1d_f64_small(la1_raw)
    lo1_1d = _as_1d_f64_small(lo1_raw)
    la2_1d = _as_1d_f64_small(la2_raw)
    lo2_1d = _as_1d_f64_small(lo2_raw)
    m_len = la1_1d.size
    k_len = la2_1d.size
    if out_azi is None:
        out_azi = np.empty((m_len, k_len), dtype=np.float64)
    if out_s12 is None:
        out_s12 = np.empty((m_len, k_len), dtype=np.float64)

    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        val1 = (np.abs(la1_1d) <= 90.0) & ((lo1_1d - lo1_1d) == 0.0)
        all_val1 = bool(val1.all())
        la1_s = la1_1d if all_val1 else np.where(val1, la1_1d, 0.0)
        lo1_s = lo1_1d if all_val1 else np.where(val1, lo1_1d, 0.0)
        y1, x1 = _sincosd_lat_noerr(la1_s)
        c2_1 = (x1 - y1) * (x1 + y1)
        s2_1 = x1 * y1
        xc1: FloatArray = np.empty(m_len, dtype=np.float64)
        with _checkout_workspace(4, 1, m_len) as (fp1, _):
            _convert_aux_cos_from_cs_inplace(
                _C_CHI_PHI,
                y1,
                x1,
                c2_1,
                s2_1,
                xc1,
                fp1[0, :m_len],
                fp1[1, :m_len],
                fp1[2, :m_len],
                fp1[3, :m_len],
            )
        inv_xc1 = 1.0 / xc1
        rem_neg_lo1 = _rem360_ieee_noerr(-lo1_s)
        r_par1 = WGS84_A * x1 / np.sqrt(1.0 - WGS84_E2 * y1 * y1)
        has_pole1 = float(_um_min(x1)) == 0.0

        val2 = (np.abs(la2_1d) <= 90.0) & ((lo2_1d - lo2_1d) == 0.0)
        all_val2 = bool(val2.all())
        la2_s = la2_1d if all_val2 else np.where(val2, la2_1d, 0.0)
        lo2_s = lo2_1d if all_val2 else np.where(val2, lo2_1d, 0.0)
        y2, x2 = _sincosd_lat_noerr(la2_s)
        c2_2 = (x2 - y2) * (x2 + y2)
        s2_2 = x2 * y2
        xc2: FloatArray = np.empty(k_len, dtype=np.float64)
        with _checkout_workspace(4, 1, k_len) as (fp2, _):
            _convert_aux_cos_from_cs_inplace(
                _C_CHI_PHI,
                y2,
                x2,
                c2_2,
                s2_2,
                xc2,
                fp2[0, :k_len],
                fp2[1, :k_len],
                fp2[2, :k_len],
                fp2[3, :k_len],
            )
        inv_xc2 = 1.0 / xc2
        rem_lo2 = _rem360_ieee_noerr(lo2_s)

        k_blk = min(k_len, _CHUNK_SIZE)
        m_blk = max(1, min(m_len, _CHUNK_SIZE // k_blk))
        with _checkout_workspace(14, 4, m_blk * k_blk) as (fpool, bpool):
            for i0 in range(0, m_len, m_blk):
                i1 = min(i0 + m_blk, m_len)
                mb = i1 - i0
                for j0 in range(0, k_len, k_blk):
                    j1 = min(j0 + k_blk, k_len)
                    kb = j1 - j0
                    sz = mb * kb

                    phi12 = fpool[0, :sz].reshape(mb, kb)
                    lam12 = fpool[1, :sz].reshape(mb, kb)
                    x_bar = fpool[2, :sz].reshape(mb, kb)
                    dx = fpool[3, :sz].reshape(mb, kb)
                    d2q_dx = fpool[4, :sz].reshape(mb, kb)
                    z_bar = fpool[5, :sz].reshape(mb, kb)
                    dz = fpool[6, :sz].reshape(mb, kb)
                    chi12 = fpool[7, :sz].reshape(mb, kb)
                    mu12 = fpool[8, :sz].reshape(mb, kb)
                    t0 = fpool[9, :sz].reshape(mb, kb)
                    t1 = fpool[10, :sz].reshape(mb, kb)
                    t2 = fpool[11, :sz].reshape(mb, kb)
                    t3 = fpool[12, :sz].reshape(mb, kb)
                    t4 = fpool[13, :sz].reshape(mb, kb)

                    b0 = bpool[0, :sz].reshape(mb, kb)
                    b1 = bpool[1, :sz].reshape(mb, kb)
                    b3 = bpool[3, :sz].reshape(mb, kb)

                    la1_c = la1_s[i0:i1, None]
                    lo1_c = lo1_s[i0:i1, None]
                    y1_c = y1[i0:i1, None]
                    x1_c = x1[i0:i1, None]
                    c2_1c = c2_1[i0:i1, None]
                    s2_1c = s2_1[i0:i1, None]
                    ixc1_c = inv_xc1[i0:i1, None]
                    rnl1_c = rem_neg_lo1[i0:i1, None]

                    la2_r = la2_s[None, j0:j1]
                    lo2_r = lo2_s[None, j0:j1]
                    y2_r = y2[None, j0:j1]
                    x2_r = x2[None, j0:j1]
                    c2_2r = c2_2[None, j0:j1]
                    s2_2r = s2_2[None, j0:j1]
                    ixc2_r = inv_xc2[None, j0:j1]
                    rl2_r = rem_lo2[None, j0:j1]

                    np.subtract(la2_r, la1_c, out=phi12)
                    phi12 *= _DEG2RAD

                    np.add(rnl1_c, rl2_r, out=lam12)
                    np.subtract(lam12, rnl1_c, out=t3)
                    np.subtract(lam12, t3, out=t4)
                    np.subtract(rnl1_c, t4, out=t2)
                    np.subtract(rl2_r, t3, out=t4)
                    t2 += t4
                    if float(_um_min(lam12, None)) < -180.0 or float(_um_max(lam12, None)) > 180.0:
                        np.divide(lam12, 360.0, out=t0)
                        np.rint(t0, out=t0)
                        t0 *= 360.0
                        np.subtract(lam12, t0, out=t0)
                        np.add(t0, t2, out=lam12)
                        np.subtract(lam12, t0, out=t3)
                        np.subtract(lam12, t3, out=t4)
                        np.subtract(t0, t4, out=t1)
                        np.subtract(t2, t3, out=t4)
                        t1 += t4
                        t_cur = t1
                    else:
                        t_cur = t2
                    np.equal(lam12, 0.0, out=b0)
                    np.abs(lam12, out=t3)
                    np.equal(t3, 180.0, out=b1)
                    b0 |= b1
                    if bool(b0.any()):
                        diff_lo = np.broadcast_to(lo2_r - lo1_c, (mb, kb))
                        t_b = t_cur[b0]
                        lam12[b0] = np.copysign(lam12[b0], np.where(t_b != 0.0, -t_b, diff_lo[b0]))
                    lam12 += t_cur
                    lam12 *= _DEG2RAD

                    _dclenshaw_setup_from_cs_inplace(
                        y1_c,
                        x1_c,
                        y2_r,
                        x2_r,
                        c2_1c,
                        s2_1c,
                        c2_2r,
                        s2_2r,
                        phi12,
                        x_bar,
                        dx,
                        d2q_dx,
                        z_bar,
                        dz,
                        t0,
                        t1,
                        t2,
                        b0,
                    )
                    az_blk = out_azi[i0:i1, j0:j1]
                    s_blk = out_s12[i0:i1, j0:j1]

                    _dclenshaw_eval6_inplace(
                        _C_CHI_PHI,
                        x_bar,
                        dx,
                        d2q_dx,
                        z_bar,
                        dz,
                        chi12,
                        t3,
                        t4,
                        mu12,
                        az_blk,
                        t0,
                        t1,
                    )
                    chi12 += 1.0
                    chi12 *= phi12
                    _dclenshaw_eval6_inplace(
                        _C_MU_PHI,
                        x_bar,
                        dx,
                        d2q_dx,
                        z_bar,
                        dz,
                        mu12,
                        t3,
                        t4,
                        s_blk,
                        az_blk,
                        t0,
                        t1,
                    )
                    mu12 += 1.0
                    mu12 *= phi12

                    psi12 = x_bar
                    np.add(ixc1_c, ixc2_r, out=t0)
                    np.multiply(chi12, 0.5, out=t1)
                    np.tan(t1, out=t1)
                    t0 *= t1
                    np.arcsinh(t0, out=psi12)

                    has_same_pole = False
                    if has_pole1 and float(_um_min(x1_c, None)) == 0.0:
                        np.equal(x1_c, 0.0, out=b3)
                        np.equal(la1_c, la2_r, out=b0)
                        b3 &= b0
                        has_same_pole = bool(b3.any())
                        if has_same_pole:
                            psi12[b3] = 0.0

                    lam12 += 0.0
                    psi12 += 0.0
                    _atan2d_wrap360_inplace(lam12, psi12, az_blk, t0, t1, t2, t3, b0, b1)

                    np.equal(psi12, 0.0, out=b0)
                    has_zero_psi = bool(b0.any())
                    if has_zero_psi:
                        np.equal(lam12, 0.0, out=b1)
                        b1 &= b0
                        if has_same_pole:
                            b1 &= ~b3
                        if bool(b1.any()):
                            az_blk[b1] = 0.0

                    np.abs(phi12, out=t0)
                    has_zonal = (float(_um_min(t0, None)) < 1e-100) or has_zero_psi or has_same_pole
                    has_polar = math.isinf(float(_um_max(psi12, None))) or math.isinf(
                        float(_um_min(psi12, None))
                    )
                    if not has_zonal and not has_polar:
                        np.multiply(lam12, lam12, out=s_blk)
                        np.multiply(psi12, psi12, out=t0)
                        s_blk += t0
                        np.sqrt(s_blk, out=s_blk)
                        s_blk *= WGS84_RQ
                        np.divide(mu12, psi12, out=t0)
                        np.abs(t0, out=t0)
                        s_blk *= t0
                        s_blk += 0.0
                    else:
                        zonal = (t0 < 1e-100) | b0
                        if has_same_pole:
                            zonal |= b3
                        polar = np.isinf(psi12)
                        safe_psi = np.where(zonal | polar, 1.0, psi12)
                        np.hypot(lam12, safe_psi, out=s_blk)
                        s_blk *= WGS84_RQ
                        np.divide(mu12, safe_psi, out=t1)
                        np.abs(t1, out=t1)
                        s_blk *= t1
                        if has_zonal:
                            rp_b = np.broadcast_to(r_par1[i0:i1, None], (mb, kb))
                            s_blk[zonal] = rp_b[zonal] * np.abs(lam12[zonal])
                        if has_polar:
                            s_blk[polar] = WGS84_RQ * np.abs(mu12[polar])
                        s_blk += 0.0

                    if not all_val1 or not all_val2:
                        v_blk = val1[i0:i1, None] & val2[None, j0:j1]
                        if not bool(v_blk.all()):
                            az_blk[~v_blk] = np.nan
                            s_blk[~v_blk] = np.nan

    return out_azi, out_s12


def rhumb_inverse_numpy(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Vectorized WGS84 inverse rhumb kernel accepting float64 or float32 arrays."""
    _check_rhumb_threads(threads)
    s1 = lat1.shape
    same_shape = s1 == lon1.shape == lat2.shape == lon2.shape
    out_shape = s1 if same_shape else np.broadcast_shapes(s1, lon1.shape, lat2.shape, lon2.shape)
    n = lat1.size if same_shape else math.prod(out_shape)
    out_pair: tuple[FloatArray, FloatArray] | None = None
    if out is not None:
        out_pair = _validate_out2(out, out_shape)
        lat1, lon1, lat2, lon2 = _guard_alias4(lat1, lon1, lat2, lon2, out_pair)
    if n == 0:
        if out_pair is not None:
            return out_pair
        empty: FloatArray = np.empty(out_shape, dtype=np.float64)
        return empty, empty.copy()

    # 1 -> K start-point fan-out hoisting (un-broadcast 0-D/(1,) or stride-0 broadcast views)
    if n > 1 and _is_constant_array(lat1) and _is_constant_array(lon1):
        la1_s = float(lat1.flat[0])
        lo1_s = float(lon1.flat[0])
        if not (abs(la1_s) <= 90.0 and math.isfinite(lo1_s)):
            if out_pair is not None:
                out_pair[0].fill(np.nan)
                out_pair[1].fill(np.nan)
                return out_pair
            nan_arr: FloatArray = np.full(out_shape, np.nan, dtype=np.float64)
            return nan_arr, nan_arr.copy()

        y1, x1 = _scalar_sincosd_lat(la1_s)
        c2_1 = (x1 - y1) * (x1 + y1)
        s2_1 = x1 * y1
        xc1 = _scalar_convert_aux_cos(_C_CHI_PHI, y1, x1)
        at_pole1 = x1 == 0.0
        inv_xc1 = 0.0 if at_pole1 else 1.0 / xc1
        rem_neg_lo1 = math.remainder(-lo1_s, 360.0)
        r_par1 = WGS84_A * x1 / math.sqrt(1.0 - WGS84_E2 * y1 * y1)

        ba2 = lat2 if lat2.shape == out_shape else np.broadcast_to(lat2, out_shape)
        bo2 = lon2 if lon2.shape == out_shape else np.broadcast_to(lon2, out_shape)
        out_azi: FloatArray = (
            out_pair[0].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
        )
        out_s12: FloatArray = (
            out_pair[1].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
        )
        width = min(n, _CHUNK_SIZE)
        src_la2, dir_la2, is1d_la2 = _prepare_1d_source(ba2)
        src_lo2, dir_lo2, is1d_lo2 = _prepare_1d_source(bo2)

        with (
            _checkout_workspace(18, 4, width) as (fpool, bpool),
            np.errstate(invalid="ignore", divide="ignore", over="ignore"),
        ):
            for start in range(0, n, _CHUNK_SIZE):
                stop = min(start + _CHUNK_SIZE, n)
                c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[16])
                c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[17])
                _rhumb_inverse_1tok_chunk(
                    la1_s,
                    lo1_s,
                    rem_neg_lo1,
                    y1,
                    x1,
                    c2_1,
                    s2_1,
                    inv_xc1,
                    r_par1,
                    at_pole1,
                    c_la2,
                    c_lo2,
                    out_azi[start:stop],
                    out_s12[start:stop],
                    fpool,
                    bpool,
                )
        if out_pair is not None:
            return out_pair
        return out_azi.reshape(out_shape), out_s12.reshape(out_shape)

    # K -> 1 destination-point fan-in hoisting
    if n > 1 and _is_constant_array(lat2) and _is_constant_array(lon2):
        la2_s = float(lat2.flat[0])
        lo2_s = float(lon2.flat[0])
        if not (abs(la2_s) <= 90.0 and math.isfinite(lo2_s)):
            if out_pair is not None:
                out_pair[0].fill(np.nan)
                out_pair[1].fill(np.nan)
                return out_pair
            nan_arr = np.full(out_shape, np.nan, dtype=np.float64)
            return nan_arr, nan_arr.copy()

        y2, x2 = _scalar_sincosd_lat(la2_s)
        c2_2 = (x2 - y2) * (x2 + y2)
        s2_2 = x2 * y2
        xc2 = _scalar_convert_aux_cos(_C_CHI_PHI, y2, x2)
        at_pole2 = x2 == 0.0
        inv_xc2 = 0.0 if at_pole2 else 1.0 / xc2
        rem_lo2 = math.remainder(lo2_s, 360.0)
        r_par2 = WGS84_A * x2 / math.sqrt(1.0 - WGS84_E2 * y2 * y2)

        ba1 = lat1 if lat1.shape == out_shape else np.broadcast_to(lat1, out_shape)
        bo1 = lon1 if lon1.shape == out_shape else np.broadcast_to(lon1, out_shape)
        out_azi = out_pair[0].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
        out_s12 = out_pair[1].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
        width = min(n, _CHUNK_SIZE)
        src_la1, dir_la1, is1d_la1 = _prepare_1d_source(ba1)
        src_lo1, dir_lo1, is1d_lo1 = _prepare_1d_source(bo1)

        with (
            _checkout_workspace(18, 4, width) as (fpool, bpool),
            np.errstate(invalid="ignore", divide="ignore", over="ignore"),
        ):
            for start in range(0, n, _CHUNK_SIZE):
                stop = min(start + _CHUNK_SIZE, n)
                c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[16])
                c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[17])
                _rhumb_inverse_kto1_chunk(
                    c_la1,
                    c_lo1,
                    la2_s,
                    lo2_s,
                    rem_lo2,
                    y2,
                    x2,
                    c2_2,
                    s2_2,
                    inv_xc2,
                    r_par2,
                    at_pole2,
                    out_azi[start:stop],
                    out_s12[start:stop],
                    fpool,
                    bpool,
                )
        if out_pair is not None:
            return out_pair
        return out_azi.reshape(out_shape), out_s12.reshape(out_shape)

    # 2-D pairwise distance matrices: (M, 1) x (1, K) (`ij`) and (1, K) x (M, 1) (`xy`)
    if len(out_shape) == 2 and out_shape[0] >= 2 and out_shape[1] >= 2:
        m_dim, k_dim = out_shape
        la1_1d = _extract_axis0_1d(lat1, m_dim)
        lo1_1d = _extract_axis0_1d(lon1, m_dim)
        la2_1d = _extract_axis1_1d(lat2, k_dim)
        lo2_1d = _extract_axis1_1d(lon2, k_dim)
        if la1_1d is not None and lo1_1d is not None and la2_1d is not None and lo2_1d is not None:
            return _rhumb_inverse_mxk_numpy(
                la1_1d,
                lo1_1d,
                la2_1d,
                lo2_1d,
                out_azi=out_pair[0] if out_pair is not None else None,
                out_s12=out_pair[1] if out_pair is not None else None,
            )

        la1_k = _extract_axis1_1d(lat1, k_dim)
        lo1_k = _extract_axis1_1d(lon1, k_dim)
        la2_m = _extract_axis0_1d(lat2, m_dim)
        lo2_m = _extract_axis0_1d(lon2, m_dim)
        if la1_k is not None and lo1_k is not None and la2_m is not None and lo2_m is not None:
            az_km, s_km = _rhumb_inverse_mxk_numpy(la1_k, lo1_k, la2_m, lo2_m)
            if out_pair is not None:
                out_pair[0][:] = az_km.T
                out_pair[1][:] = s_km.T
                return out_pair
            return np.ascontiguousarray(az_km.T), np.ascontiguousarray(s_km.T)

    # Batched N-D pairwise matrices: (..., M, 1) x (..., 1, K) and (..., 1, K) x (..., M, 1)
    if len(out_shape) >= 3 and out_shape[-2] >= 2 and out_shape[-1] >= 2:
        b_shape = out_shape[:-2]
        b_len = math.prod(b_shape)
        m_dim, k_dim = out_shape[-2], out_shape[-1]
        la1_bm = _extract_batch_axis_m(lat1, b_shape, b_len, m_dim)
        lo1_bm = _extract_batch_axis_m(lon1, b_shape, b_len, m_dim)
        la2_bk = _extract_batch_axis_k(lat2, b_shape, b_len, k_dim)
        lo2_bk = _extract_batch_axis_k(lon2, b_shape, b_len, k_dim)
        if la1_bm is not None and lo1_bm is not None and la2_bk is not None and lo2_bk is not None:
            out_az_3d: FloatArray = (
                out_pair[0].reshape((b_len, m_dim, k_dim))
                if out_pair is not None
                else np.empty((b_len, m_dim, k_dim), dtype=np.float64)
            )
            out_s_3d: FloatArray = (
                out_pair[1].reshape((b_len, m_dim, k_dim))
                if out_pair is not None
                else np.empty((b_len, m_dim, k_dim), dtype=np.float64)
            )
            for b in range(b_len):
                _rhumb_inverse_mxk_numpy(
                    la1_bm[b],
                    lo1_bm[b],
                    la2_bk[b],
                    lo2_bk[b],
                    out_azi=out_az_3d[b],
                    out_s12=out_s_3d[b],
                )
            if out_pair is not None:
                return out_pair
            return out_az_3d.reshape(out_shape), out_s_3d.reshape(out_shape)

        la1_bk = _extract_batch_axis_k(lat1, b_shape, b_len, k_dim)
        lo1_bk = _extract_batch_axis_k(lon1, b_shape, b_len, k_dim)
        la2_bm = _extract_batch_axis_m(lat2, b_shape, b_len, m_dim)
        lo2_bm = _extract_batch_axis_m(lon2, b_shape, b_len, m_dim)
        if la1_bk is not None and lo1_bk is not None and la2_bm is not None and lo2_bm is not None:
            out_az_3d = (
                out_pair[0].reshape((b_len, m_dim, k_dim))
                if out_pair is not None
                else np.empty((b_len, m_dim, k_dim), dtype=np.float64)
            )
            out_s_3d = (
                out_pair[1].reshape((b_len, m_dim, k_dim))
                if out_pair is not None
                else np.empty((b_len, m_dim, k_dim), dtype=np.float64)
            )
            for b in range(b_len):
                az_km, s_km = _rhumb_inverse_mxk_numpy(la1_bk[b], lo1_bk[b], la2_bm[b], lo2_bm[b])
                out_az_3d[b] = az_km.T
                out_s_3d[b] = s_km.T
            if out_pair is not None:
                return out_pair
            return out_az_3d.reshape(out_shape), out_s_3d.reshape(out_shape)

    # General matching / arbitrary broadcast shapes (chunk-staged for float32/strided)
    if same_shape:
        ba1, bo1, ba2, bo2 = lat1, lon1, lat2, lon2
    else:
        ba1, bo1, ba2, bo2 = np.broadcast_arrays(lat1, lon1, lat2, lon2)

    out_azi = out_pair[0].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
    out_s12 = out_pair[1].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
    src_la1, dir_la1, is1d_la1 = _prepare_1d_source(ba1)
    src_lo1, dir_lo1, is1d_lo1 = _prepare_1d_source(bo1)
    src_la2, dir_la2, is1d_la2 = _prepare_1d_source(ba2)
    src_lo2, dir_lo2, is1d_lo2 = _prepare_1d_source(bo2)

    workers = _effective_rhumb_workers(threads, n)
    ranges = _tile_aligned_ranges(n, workers, _CHUNK_SIZE) if workers > 1 else []
    if len(ranges) > 1:

        def _inv_slice(bounds: tuple[int, int]) -> None:
            lo, hi = bounds
            ch = min(hi - lo, _CHUNK_SIZE)
            with (
                _checkout_workspace(23, 4, ch) as (fpool, bpool),
                np.errstate(invalid="ignore", divide="ignore", over="ignore"),
            ):
                for start in range(lo, hi, _CHUNK_SIZE):
                    stop = min(start + _CHUNK_SIZE, hi)
                    c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[18])
                    c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[19])
                    c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[20])
                    c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[21])
                    _rhumb_inverse_chunk(
                        c_la1,
                        c_lo1,
                        c_la2,
                        c_lo2,
                        out_azi[start:stop],
                        out_s12[start:stop],
                        fpool,
                        bpool,
                    )

        run_in_pool(_inv_slice, ranges)
    else:
        width = min(n, _CHUNK_SIZE)
        with (
            _checkout_workspace(23, 4, width) as (fpool, bpool),
            np.errstate(invalid="ignore", divide="ignore", over="ignore"),
        ):
            for start in range(0, n, _CHUNK_SIZE):
                stop = min(start + _CHUNK_SIZE, n)
                c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[18])
                c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[19])
                c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[20])
                c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[21])
                _rhumb_inverse_chunk(
                    c_la1,
                    c_lo1,
                    c_la2,
                    c_lo2,
                    out_azi[start:stop],
                    out_s12[start:stop],
                    fpool,
                    bpool,
                )

    if out_pair is not None:
        return out_pair
    return out_azi.reshape(out_shape), out_s12.reshape(out_shape)


# ---------------------------------------------------------------------------
# Direct chunk & broadcast-hoisted kernels
# ---------------------------------------------------------------------------


def _rhumb_direct_chunk(
    lat1: FloatArray,
    lon1: FloatArray,
    azi: FloatArray,
    s12: FloatArray,
    out_lat2: FloatArray,
    out_lon2: FloatArray,
    fpool: FloatArray,
    bpool: _BoolArray,
    *,
    a_rad: float = WGS84_A,
    e2: float = WGS84_E2,
    rq: float = WGS84_RQ,
    c_mu_phi: _Coeff6 = _C_MU_PHI,
    c_phi_mu: _Coeff6 = _C_PHI_MU,
    c_chi_mu: _Coeff6 = _C_CHI_MU,
) -> None:
    """In-place scratch-reusing direct chunk kernel (called inside top-level `np.errstate`)."""
    m = lat1.size
    abs_la1 = fpool[0, :m]
    s_azi = fpool[1, :m]
    c_azi = fpool[2, :m]
    y_phi1 = fpool[3, :m]
    x_phi1 = fpool[4, :m]
    y_mu1 = fpool[5, :m]
    x_mu1 = fpool[6, :m]
    mu12 = fpool[7, :m]
    y_mu2 = fpool[8, :m]
    x_mu2 = fpool[9, :m]
    c2_mu2 = fpool[10, :m]
    s2_mu2 = fpool[11, :m]
    y_phi2 = fpool[12, :m]
    x_phi2 = fpool[13, :m]
    xc1 = fpool[14, :m]
    xc2 = fpool[15, :m]
    t0 = fpool[16, :m]
    t1 = fpool[17, :m]
    t2 = fpool[18, :m]
    t3 = fpool[19, :m]
    t4 = fpool[20, :m]
    t5 = fpool[21, :m]

    b0 = bpool[0, :m]
    b1 = bpool[1, :m]
    valid = bpool[2, :m]
    over_pole = bpool[3, :m]
    at_north = bpool[4, :m]
    at_south = bpool[5, :m]
    zero_mu = bpool[6, :m]

    np.abs(lat1, out=abs_la1)
    lo1_min = float(_um_min(lon1))
    lo1_max = float(_um_max(lon1))
    az_min = float(_um_min(azi))
    az_max = float(_um_max(azi))
    s_min = float(_um_min(s12))
    s_max = float(_um_max(s12))
    all_valid = (
        float(_um_max(abs_la1)) <= 90.0
        and math.isfinite(lo1_min)
        and math.isfinite(lo1_max)
        and math.isfinite(az_min)
        and math.isfinite(az_max)
        and math.isfinite(s_min)
        and math.isfinite(s_max)
    )
    if all_valid:
        la1, lo1, az, dist = lat1, lon1, azi, s12
        az_abs_max = max(abs(az_min), abs(az_max))
    else:
        np.less_equal(abs_la1, 90.0, out=valid)
        np.subtract(lon1, lon1, out=t0)
        np.equal(t0, 0.0, out=b0)
        valid &= b0
        np.subtract(azi, azi, out=t0)
        np.equal(t0, 0.0, out=b0)
        valid &= b0
        np.subtract(s12, s12, out=t0)
        np.equal(t0, 0.0, out=b0)
        valid &= b0
        la1 = np.where(valid, lat1, 0.0)
        lo1 = np.where(valid, lon1, 0.0)
        az = np.where(valid, azi, 0.0)
        dist = np.where(valid, s12, 0.0)
        np.abs(la1, out=abs_la1)
        az_abs_max = max(abs(float(_um_min(az))), abs(float(_um_max(az))))

    _sincosd_inplace(az, az_abs_max, s_azi, c_azi, t0, t1, t2, b0, b1)
    _sincosd_lat_inplace(la1, abs_la1, y_phi1, x_phi1, t0, t1, b0)

    np.subtract(x_phi1, y_phi1, out=t3)
    np.add(x_phi1, y_phi1, out=t0)
    t3 *= t0
    np.multiply(x_phi1, y_phi1, out=t4)
    _convert_aux_from_cs_inplace(c_mu_phi, y_phi1, x_phi1, t3, t4, y_mu1, x_mu1, t0, t1, t2, t5)

    np.multiply(dist, c_azi, out=mu12)
    mu12 /= rq

    mu_min = float(_um_min(mu12))
    mu_max = float(_um_max(mu12))
    abs_mu12_max = -mu_min if -mu_min > mu_max else mu_max
    if abs_mu12_max < float(_um_min(x_mu1)) - 1e-9:
        has_over = False
        safe_mu12 = mu12
        has_north = False
        has_south = False
        has_pole_end = False
        has_pole_start = False
    else:
        np.abs(y_mu1, out=t0)
        np.arctan2(x_mu1, t0, out=t0)
        np.greater_equal(y_mu1, 0.0, out=b0)
        np.subtract(_PI, t0, out=t1)
        dist_n = t2
        dist_s = t3
        dist_n[:] = np.where(b0, t0, t1)
        dist_s[:] = np.where(b0, t1, t0)

        np.add(dist_n, _POLE_EPS, out=t4)
        np.greater(mu12, t4, out=over_pole)
        np.negative(mu12, out=t5)
        np.add(dist_s, _POLE_EPS, out=t4)
        np.greater(t5, t4, out=b1)
        over_pole |= b1
        has_over = bool(over_pole.any())
        if has_over:
            safe_mu12 = t4
            safe_mu12[:] = np.where(over_pole, 0.0, mu12)
        else:
            safe_mu12 = mu12

        np.subtract(dist_n, _POLE_EPS, out=t0)
        np.greater_equal(mu12, t0, out=at_north)
        if bool(at_north.any()):
            if has_over:
                at_north &= ~over_pole
            np.not_equal(mu12, 0.0, out=b0)
            np.equal(la1, 90.0, out=b1)
            b0 |= b1
            at_north &= b0
            has_north = bool(at_north.any())
        else:
            has_north = False

        np.subtract(dist_s, _POLE_EPS, out=t0)
        np.greater_equal(t5, t0, out=at_south)
        if bool(at_south.any()):
            if has_over:
                at_south &= ~over_pole
            np.not_equal(mu12, 0.0, out=b0)
            np.equal(la1, -90.0, out=b1)
            b0 |= b1
            at_south &= b0
            has_south = bool(at_south.any())
        else:
            has_south = False

        has_pole_end = has_north or has_south
        has_pole_start = float(_um_min(x_phi1)) == 0.0

    np.sin(safe_mu12, out=t0)
    np.cos(safe_mu12, out=t1)
    np.multiply(y_mu1, t1, out=y_mu2)
    np.multiply(x_mu1, t0, out=t2)
    y_mu2 += t2
    np.multiply(x_mu1, t1, out=x_mu2)
    np.multiply(y_mu1, t0, out=t2)
    x_mu2 -= t2
    np.maximum(x_mu2, 0.0, out=x_mu2)
    np.multiply(x_mu2, x_mu2, out=t0)
    np.multiply(y_mu2, y_mu2, out=t1)
    t0 += t1
    t0 *= 0.5
    np.subtract(1.5, t0, out=t0)
    y_mu2 *= t0
    x_mu2 *= t0

    if has_pole_end:
        if has_north:
            y_mu2[at_north] = 1.0
            x_mu2[at_north] = 0.0
        if has_south:
            y_mu2[at_south] = -1.0
            x_mu2[at_south] = 0.0

    np.subtract(x_mu2, y_mu2, out=c2_mu2)
    np.add(x_mu2, y_mu2, out=t0)
    c2_mu2 *= t0
    np.multiply(x_mu2, y_mu2, out=s2_mu2)
    _convert_aux_from_cs_inplace(
        c_phi_mu, y_mu2, x_mu2, c2_mu2, s2_mu2, y_phi2, x_phi2, t0, t1, t2, t3
    )

    _atan2d_lat_inplace(y_phi2, x_phi2, out_lat2, t0, t1, t2, b0)
    if not has_over and (mu_min > 0.0 or mu_max < 0.0):
        has_zero_mu = False
    else:
        np.equal(safe_mu12, 0.0, out=zero_mu)
        has_zero_mu = bool(zero_mu.any())
        if has_zero_mu:
            out_lat2[zero_mu] = la1[zero_mu]
    if has_pole_end:
        if has_north:
            out_lat2[at_north] = 90.0
        if has_south:
            out_lat2[at_south] = -90.0
    out_lat2 += 0.0

    c2_mu1 = y_phi2
    s2_mu1 = x_phi2
    np.subtract(x_mu1, y_mu1, out=c2_mu1)
    np.add(x_mu1, y_mu1, out=t0)
    c2_mu1 *= t0
    np.multiply(x_mu1, y_mu1, out=s2_mu1)

    _convert_aux_cos_from_cs_inplace(c_chi_mu, y_mu1, x_mu1, c2_mu1, s2_mu1, xc1, t0, t1, t2, t3)
    _convert_aux_cos_from_cs_inplace(c_chi_mu, y_mu2, x_mu2, c2_mu2, s2_mu2, xc2, t0, t1, t2, t3)

    x_bar = c2_mu1
    z_bar = s2_mu1
    d2q_dx = c2_mu2
    dz = s2_mu2
    dx = abs_la1
    _dclenshaw_setup_from_cs_inplace(
        y_mu1,
        x_mu1,
        y_mu2,
        x_mu2,
        c2_mu1,
        s2_mu1,
        c2_mu2,
        s2_mu2,
        safe_mu12,
        x_bar,
        dx,
        d2q_dx,
        z_bar,
        dz,
        t0,
        t1,
        t2,
        b0,
    )
    d_mc = t5
    _dclenshaw_eval6_inplace(
        c_chi_mu, x_bar, dx, d2q_dx, z_bar, dz, d_mc, y_mu1, x_mu1, y_mu2, x_mu2, t0, t1
    )
    d_mc += 1.0
    d_mc *= safe_mu12

    psi12 = t3
    np.reciprocal(xc1, out=t0)
    np.reciprocal(xc2, out=t1)
    t0 += t1
    np.multiply(d_mc, 0.5, out=t1)
    np.tan(t1, out=t1)
    t0 *= t1
    np.arcsinh(t0, out=psi12)

    dlon_deg = t2
    has_polar_spiral = False
    polar_spiral: _BoolArray | None = None
    if not has_zero_mu:
        np.divide(s_azi, c_azi, out=t0)
        np.multiply(psi12, t0, out=dlon_deg)
        dlon_deg *= _RAD2DEG
        np.equal(s_azi, 0.0, out=b0)
        if bool(b0.any()):
            dlon_deg[b0] = 0.0
        if has_pole_start or has_pole_end:
            polar_spiral = ~b0
            if has_pole_start and has_pole_end:
                polar_spiral &= (x_phi1 == 0.0) | at_north | at_south
            elif has_pole_start:
                polar_spiral &= x_phi1 == 0.0
            else:
                polar_spiral &= at_north | at_south
            has_polar_spiral = bool(polar_spiral.any())
    else:
        np.equal(c_azi, 0.0, out=b1)
        safe_c = np.where(b1, 1.0, c_azi) if bool(b1.any()) else c_azi
        np.divide(s_azi, safe_c, out=t0)
        np.multiply(psi12, t0, out=dlon_deg)
        dlon_deg *= _RAD2DEG

        np.equal(dist, 0.0, out=b0)
        np.equal(s_azi, 0.0, out=b1)
        b0 |= b1
        has_no_lon = bool(b0.any())

        if has_pole_start or has_pole_end:
            polar_spiral = ~b0
            if has_pole_start and has_pole_end:
                polar_spiral &= (x_phi1 == 0.0) | at_north | at_south
            elif has_pole_start:
                polar_spiral &= x_phi1 == 0.0
            else:
                polar_spiral &= at_north | at_south
            has_polar_spiral = bool(polar_spiral.any())
            zonal = (~b0) & (~polar_spiral) & zero_mu
        else:
            zonal = (~b0) & zero_mu

        if bool(zonal.any()):
            r_par = a_rad * x_phi1[zonal] / np.sqrt(1.0 - e2 * y_phi1[zonal] * y_phi1[zonal])
            dlon_deg[zonal] = (
                dist[zonal] * s_azi[zonal] / np.where(r_par == 0.0, 1.0, r_par)
            ) * _RAD2DEG
        if has_no_lon:
            dlon_deg[b0] = 0.0

    _wrap_lon180_inplace(lo1, dlon_deg, out_lon2, t0, b0)
    if has_polar_spiral and polar_spiral is not None:
        out_lon2[polar_spiral] = np.nan
    if not all_valid or has_over:
        if not all_valid and has_over:
            invalid_out = (~valid) | over_pole
        elif not all_valid:
            invalid_out = ~valid
        else:
            invalid_out = over_pole
        out_lat2[invalid_out] = np.nan
        out_lon2[invalid_out] = np.nan


def _rhumb_direct_1tok_chunk(
    la1: float,
    lo1: float,
    y_mu1: float,
    x_mu1: float,
    dist_n: float,
    dist_s: float,
    inv_xc1: float,
    c2_mu1: float,
    s2_mu1: float,
    r_par1: float,
    at_pole_start: bool,
    azi: FloatArray,
    s12: FloatArray,
    out_lat2: FloatArray,
    out_lon2: FloatArray,
    fpool: FloatArray,
    bpool: _BoolArray,
    scalar_azi: tuple[float, float] | None = None,
    *,
    rq: float = WGS84_RQ,
    c_phi_mu: _Coeff6 = _C_PHI_MU,
    c_chi_mu: _Coeff6 = _C_CHI_MU,
) -> None:
    """Direct chunk kernel with start-point `(lat1, lon1)` (and optionally `azi`) hoisted."""
    m = s12.size
    s_azi_buf = fpool[0, :m]
    c_azi_buf = fpool[1, :m]
    mu12 = fpool[2, :m]
    y_mu2 = fpool[3, :m]
    x_mu2 = fpool[4, :m]
    c2_mu2 = fpool[5, :m]
    s2_mu2 = fpool[6, :m]
    y_phi2 = fpool[7, :m]
    x_phi2 = fpool[8, :m]
    xc2 = fpool[9, :m]
    t0 = fpool[10, :m]
    t1 = fpool[11, :m]
    t2 = fpool[12, :m]
    t3 = fpool[13, :m]
    t4 = fpool[14, :m]
    t5 = fpool[15, :m]

    b0 = bpool[0, :m]
    b1 = bpool[1, :m]
    valid = bpool[2, :m]
    over_pole = bpool[3, :m]
    at_north = bpool[4, :m]
    at_south = bpool[5, :m]
    zero_mu = bpool[6, :m]

    s_min = float(_um_min(s12))
    s_max = float(_um_max(s12))
    if scalar_azi is not None:
        all_valid = math.isfinite(s_min) and math.isfinite(s_max)
        if all_valid:
            dist = s12
        else:
            np.subtract(s12, s12, out=t0)
            np.equal(t0, 0.0, out=valid)
            dist = np.where(valid, s12, 0.0)
        s_az_s, c_az_s = scalar_azi
        np.multiply(dist, c_az_s, out=mu12)
        mu12 /= rq
    else:
        az_min = float(_um_min(azi))
        az_max = float(_um_max(azi))
        all_valid = (
            math.isfinite(az_min)
            and math.isfinite(az_max)
            and math.isfinite(s_min)
            and math.isfinite(s_max)
        )
        if all_valid:
            az, dist = azi, s12
            az_abs_max = max(abs(az_min), abs(az_max))
        else:
            np.subtract(azi, azi, out=t0)
            np.equal(t0, 0.0, out=valid)
            np.subtract(s12, s12, out=t0)
            np.equal(t0, 0.0, out=b0)
            valid &= b0
            az = np.where(valid, azi, 0.0)
            dist = np.where(valid, s12, 0.0)
            az_abs_max = max(abs(float(_um_min(az))), abs(float(_um_max(az))))
        _sincosd_inplace(az, az_abs_max, s_azi_buf, c_azi_buf, t0, t1, t2, b0, b1)
        np.multiply(dist, c_azi_buf, out=mu12)
        mu12 /= rq

    mu_min = float(_um_min(mu12))
    mu_max = float(_um_max(mu12))
    if mu_max < dist_n - _POLE_EPS and -mu_min < dist_s - _POLE_EPS:
        has_over = False
        safe_mu12 = mu12
        has_north = False
        has_south = False
        has_pole_end = False
    else:
        np.greater(mu12, dist_n + _POLE_EPS, out=over_pole)
        np.less(mu12, -(dist_s + _POLE_EPS), out=b1)
        over_pole |= b1
        has_over = bool(over_pole.any())
        if has_over:
            safe_mu12 = t4
            safe_mu12[:] = np.where(over_pole, 0.0, mu12)
        else:
            safe_mu12 = mu12

        has_north = False
        if mu_max >= dist_n - _POLE_EPS:
            np.greater_equal(mu12, dist_n - _POLE_EPS, out=at_north)
            if has_over:
                at_north &= ~over_pole
            if la1 != 90.0:
                np.not_equal(mu12, 0.0, out=b0)
                at_north &= b0
            has_north = bool(at_north.any())

        has_south = False
        if -mu_min >= dist_s - _POLE_EPS:
            np.less_equal(mu12, -(dist_s - _POLE_EPS), out=at_south)
            if has_over:
                at_south &= ~over_pole
            if la1 != -90.0:
                np.not_equal(mu12, 0.0, out=b0)
                at_south &= b0
            has_south = bool(at_south.any())
        has_pole_end = has_north or has_south

    np.sin(safe_mu12, out=t0)
    np.cos(safe_mu12, out=t1)
    np.multiply(t1, y_mu1, out=y_mu2)
    np.multiply(t0, x_mu1, out=t2)
    y_mu2 += t2
    np.multiply(t1, x_mu1, out=x_mu2)
    np.multiply(t0, y_mu1, out=t2)
    x_mu2 -= t2
    np.maximum(x_mu2, 0.0, out=x_mu2)
    np.multiply(x_mu2, x_mu2, out=t0)
    np.multiply(y_mu2, y_mu2, out=t1)
    t0 += t1
    t0 *= 0.5
    np.subtract(1.5, t0, out=t0)
    y_mu2 *= t0
    x_mu2 *= t0

    if has_pole_end:
        if has_north:
            y_mu2[at_north] = 1.0
            x_mu2[at_north] = 0.0
        if has_south:
            y_mu2[at_south] = -1.0
            x_mu2[at_south] = 0.0

    np.subtract(x_mu2, y_mu2, out=c2_mu2)
    np.add(x_mu2, y_mu2, out=t0)
    c2_mu2 *= t0
    np.multiply(x_mu2, y_mu2, out=s2_mu2)
    _convert_aux_from_cs_inplace(
        c_phi_mu, y_mu2, x_mu2, c2_mu2, s2_mu2, y_phi2, x_phi2, t0, t1, t2, t3
    )

    _atan2d_lat_inplace(y_phi2, x_phi2, out_lat2, t0, t1, t2, b0)
    if not has_over and (mu_min > 0.0 or mu_max < 0.0):
        has_zero_mu = False
    else:
        np.equal(safe_mu12, 0.0, out=zero_mu)
        has_zero_mu = bool(zero_mu.any())
        if has_zero_mu:
            out_lat2[zero_mu] = la1
    if has_pole_end:
        if has_north:
            out_lat2[at_north] = 90.0
        if has_south:
            out_lat2[at_south] = -90.0
    out_lat2 += 0.0

    _convert_aux_cos_from_cs_inplace(c_chi_mu, y_mu2, x_mu2, c2_mu2, s2_mu2, xc2, t0, t1, t2, t3)
    x_bar = y_phi2
    z_bar = x_phi2
    d2q_dx = c2_mu2
    dz = s2_mu2
    dx = t5
    _dclenshaw_setup_from_cs_inplace(
        y_mu1,
        x_mu1,
        y_mu2,
        x_mu2,
        c2_mu1,
        s2_mu1,
        c2_mu2,
        s2_mu2,
        safe_mu12,
        x_bar,
        dx,
        d2q_dx,
        z_bar,
        dz,
        t0,
        t1,
        t2,
        b0,
    )
    d_mc = t3
    _dclenshaw_eval6_inplace(
        c_chi_mu, x_bar, dx, d2q_dx, z_bar, dz, d_mc, y_mu2, x_mu2, t2, out_lon2, t0, t1
    )
    d_mc += 1.0
    d_mc *= safe_mu12

    psi12 = y_mu2
    if at_pole_start:
        psi12.fill(0.0)
    else:
        np.reciprocal(xc2, out=t0)
        t0 += inv_xc1
        np.multiply(d_mc, 0.5, out=t1)
        np.tan(t1, out=t1)
        t0 *= t1
        np.arcsinh(t0, out=psi12)

    dlon_deg = t2
    has_polar_spiral = False
    polar_spiral: _BoolArray | None = None
    if scalar_azi is not None:
        s_az_s, c_az_s = scalar_azi
        if c_az_s != 0.0:
            np.multiply(psi12, s_az_s / c_az_s, out=dlon_deg)
            dlon_deg *= _RAD2DEG
        else:
            dlon_deg.fill(0.0)
        if s_az_s == 0.0:
            b0.fill(True)
        else:
            np.equal(dist, 0.0, out=b0)
        has_no_lon = bool(b0.any())
        if at_pole_start:
            polar_spiral = ~b0
            has_polar_spiral = bool(polar_spiral.any())
        elif has_pole_end:
            polar_spiral = (~b0) & (at_north | at_south)
            has_polar_spiral = bool(polar_spiral.any())
        if has_zero_mu and s_az_s != 0.0 and not at_pole_start:
            zonal = (~b0) & zero_mu
            if has_pole_end:
                zonal &= ~(at_north | at_south)
            if bool(zonal.any()):
                dlon_deg[zonal] = (
                    dist[zonal] * s_az_s / (1.0 if r_par1 == 0.0 else r_par1)
                ) * _RAD2DEG
        if has_no_lon:
            dlon_deg[b0] = 0.0
    else:
        if not has_zero_mu:
            np.divide(s_azi_buf, c_azi_buf, out=t0)
            np.multiply(psi12, t0, out=dlon_deg)
            dlon_deg *= _RAD2DEG
            np.equal(s_azi_buf, 0.0, out=b0)
            if bool(b0.any()):
                dlon_deg[b0] = 0.0
            if at_pole_start:
                polar_spiral = ~b0
                has_polar_spiral = bool(polar_spiral.any())
            elif has_pole_end:
                polar_spiral = (~b0) & (at_north | at_south)
                has_polar_spiral = bool(polar_spiral.any())
        else:
            np.equal(c_azi_buf, 0.0, out=b1)
            safe_c = np.where(b1, 1.0, c_azi_buf) if bool(b1.any()) else c_azi_buf
            np.divide(s_azi_buf, safe_c, out=t0)
            np.multiply(psi12, t0, out=dlon_deg)
            dlon_deg *= _RAD2DEG
            np.equal(dist, 0.0, out=b0)
            np.equal(s_azi_buf, 0.0, out=b1)
            b0 |= b1
            has_no_lon = bool(b0.any())
            if at_pole_start:
                polar_spiral = ~b0
                has_polar_spiral = bool(polar_spiral.any())
                zonal = np.zeros(m, dtype=np.bool_)
            elif has_pole_end:
                polar_spiral = (~b0) & (at_north | at_south)
                has_polar_spiral = bool(polar_spiral.any())
                zonal = (~b0) & (~polar_spiral) & zero_mu
            else:
                zonal = (~b0) & zero_mu
            if bool(zonal.any()):
                dlon_deg[zonal] = (
                    dist[zonal] * s_azi_buf[zonal] / (1.0 if r_par1 == 0.0 else r_par1)
                ) * _RAD2DEG
            if has_no_lon:
                dlon_deg[b0] = 0.0

    _wrap_lon180_inplace(lo1, dlon_deg, out_lon2, t0, b0)
    if has_polar_spiral and polar_spiral is not None:
        out_lon2[polar_spiral] = np.nan
    if not all_valid or has_over:
        if not all_valid and has_over:
            invalid_out = (~valid) | over_pole
        elif not all_valid:
            invalid_out = ~valid
        else:
            invalid_out = over_pole
        out_lat2[invalid_out] = np.nan
        out_lon2[invalid_out] = np.nan


def _rhumb_direct_mxk_numpy(
    la1_raw: NDArray[Any],
    lo1_raw: NDArray[Any],
    azi_in: NDArray[Any],
    s12_in: NDArray[Any],
    k_len: int,
    *,
    out_lat2: FloatArray | None = None,
    out_lon2: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray]:
    """`(M, 1) x (1, K)/(M, K)` direct kernel hoisting start-point trig/auxlat O(M)."""
    la1_1d = _as_1d_f64_small(la1_raw)
    lo1_1d = _as_1d_f64_small(lo1_raw)
    m_len = la1_1d.size
    if out_lat2 is None:
        out_lat2 = np.empty((m_len, k_len), dtype=np.float64)
    if out_lon2 is None:
        out_lon2 = np.empty((m_len, k_len), dtype=np.float64)

    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        val1 = (np.abs(la1_1d) <= 90.0) & ((lo1_1d - lo1_1d) == 0.0)
        all_val1 = bool(val1.all())
        la1_s = la1_1d if all_val1 else np.where(val1, la1_1d, 0.0)
        lo1_c0 = lo1_1d if all_val1 else np.where(val1, lo1_1d, 0.0)
        lo1_s = _wrap_lon180_arr(lo1_c0)
        y_phi1, x_phi1 = _sincosd_lat_noerr(la1_s)
        c2_p1 = (x_phi1 - y_phi1) * (x_phi1 + y_phi1)
        s2_p1 = x_phi1 * y_phi1
        y_mu1: FloatArray = np.empty(m_len, dtype=np.float64)
        x_mu1: FloatArray = np.empty(m_len, dtype=np.float64)
        xc1: FloatArray = np.empty(m_len, dtype=np.float64)
        with _checkout_workspace(4, 1, m_len) as (fp1, _):
            _convert_aux_from_cs_inplace(
                _C_MU_PHI,
                y_phi1,
                x_phi1,
                c2_p1,
                s2_p1,
                y_mu1,
                x_mu1,
                fp1[0, :m_len],
                fp1[1, :m_len],
                fp1[2, :m_len],
                fp1[3, :m_len],
            )
            c2_mu1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
            s2_mu1 = x_mu1 * y_mu1
            _convert_aux_cos_from_cs_inplace(
                _C_CHI_MU,
                y_mu1,
                x_mu1,
                c2_mu1,
                s2_mu1,
                xc1,
                fp1[0, :m_len],
                fp1[1, :m_len],
                fp1[2, :m_len],
                fp1[3, :m_len],
            )
        colat_mu = np.arctan2(x_mu1, np.abs(y_mu1))
        north_hemi = y_mu1 >= 0.0
        dist_n = np.where(north_hemi, colat_mu, _PI - colat_mu)
        dist_s = np.where(north_hemi, _PI - colat_mu, colat_mu)
        inv_xc1 = 1.0 / xc1
        r_par1 = WGS84_A * x_phi1 / np.sqrt(1.0 - WGS84_E2 * y_phi1 * y_phi1)

        az_1d_raw = _extract_axis1_or_const(azi_in, k_len)
        az_hoisted: tuple[FloatArray, FloatArray, _BoolArray, bool] | None = None
        b_az: NDArray[Any] = np.broadcast_to(azi_in, (m_len, k_len))
        if az_1d_raw is not None:
            az_1d = _as_1d_f64_small(az_1d_raw)
            val_az = (az_1d - az_1d) == 0.0
            all_val_az = bool(val_az.all())
            az_s = az_1d if all_val_az else np.where(val_az, az_1d, 0.0)
            s_az_k: FloatArray = np.empty(k_len, dtype=np.float64)
            c_az_k: FloatArray = np.empty(k_len, dtype=np.float64)
            with _checkout_workspace(3, 2, k_len) as (fpk, bpk):
                az_abs_max = max(abs(float(_um_min(az_s))), abs(float(_um_max(az_s))))
                _sincosd_inplace(
                    az_s,
                    az_abs_max,
                    s_az_k,
                    c_az_k,
                    fpk[0, :k_len],
                    fpk[1, :k_len],
                    fpk[2, :k_len],
                    bpk[0, :k_len],
                    bpk[1, :k_len],
                )
            az_hoisted = (s_az_k, c_az_k, val_az, all_val_az)

        b_s12: NDArray[Any] = np.broadcast_to(s12_in, (m_len, k_len))

        k_blk = min(k_len, _CHUNK_SIZE)
        m_blk = max(1, min(m_len, _CHUNK_SIZE // k_blk))
        with _checkout_workspace(16, 7, m_blk * k_blk) as (fpool, bpool):
            for i0 in range(0, m_len, m_blk):
                i1 = min(i0 + m_blk, m_len)
                mb = i1 - i0
                for j0 in range(0, k_len, k_blk):
                    j1 = min(j0 + k_blk, k_len)
                    kb = j1 - j0
                    sz = mb * kb

                    mu12 = fpool[0, :sz].reshape(mb, kb)
                    y_mu2 = fpool[1, :sz].reshape(mb, kb)
                    x_mu2 = fpool[2, :sz].reshape(mb, kb)
                    c2_mu2 = fpool[3, :sz].reshape(mb, kb)
                    s2_mu2 = fpool[4, :sz].reshape(mb, kb)
                    y_phi2 = fpool[5, :sz].reshape(mb, kb)
                    x_phi2 = fpool[6, :sz].reshape(mb, kb)
                    xc2 = fpool[7, :sz].reshape(mb, kb)
                    t0 = fpool[8, :sz].reshape(mb, kb)
                    t1 = fpool[9, :sz].reshape(mb, kb)
                    t2 = fpool[10, :sz].reshape(mb, kb)
                    t3 = fpool[11, :sz].reshape(mb, kb)
                    t4 = fpool[12, :sz].reshape(mb, kb)
                    t5 = fpool[13, :sz].reshape(mb, kb)
                    s_az_t = fpool[14, :sz].reshape(mb, kb)
                    c_az_t = fpool[15, :sz].reshape(mb, kb)

                    b0 = bpool[0, :sz].reshape(mb, kb)
                    b1 = bpool[1, :sz].reshape(mb, kb)
                    over_pole = bpool[2, :sz].reshape(mb, kb)
                    at_north = bpool[3, :sz].reshape(mb, kb)
                    at_south = bpool[4, :sz].reshape(mb, kb)
                    zero_mu = bpool[5, :sz].reshape(mb, kb)
                    valid_tile = bpool[6, :sz].reshape(mb, kb)

                    dist_slice = b_s12[i0:i1, j0:j1]
                    dist_raw: FloatArray = (
                        dist_slice
                        if dist_slice.dtype == _FLOAT64_DTYPE
                        else np.asarray(dist_slice, dtype=np.float64)
                    )
                    val_s_all = math.isfinite(float(_um_min(dist_raw, None))) and math.isfinite(
                        float(_um_max(dist_raw, None))
                    )
                    az_raw: FloatArray | None = None
                    if az_hoisted is not None:
                        s_az_k_h, c_az_k_h, val_az_h, all_val_az_h = az_hoisted
                        s_az = s_az_k_h[None, j0:j1]
                        c_az = c_az_k_h[None, j0:j1]
                        val_az_all = all_val_az_h or bool(val_az_h[j0:j1].all())
                    else:
                        az_slice = b_az[i0:i1, j0:j1]
                        az_raw = (
                            az_slice
                            if az_slice.dtype == _FLOAT64_DTYPE
                            else np.asarray(az_slice, dtype=np.float64)
                        )
                        val_az_all = math.isfinite(float(_um_min(az_raw, None))) and math.isfinite(
                            float(_um_max(az_raw, None))
                        )
                        az_clean = (
                            az_raw
                            if val_az_all
                            else np.where((az_raw - az_raw) == 0.0, az_raw, 0.0)
                        )
                        _sincosd_inplace(
                            _flatten_view(az_clean),
                            max(
                                abs(float(_um_min(az_clean, None))),
                                abs(float(_um_max(az_clean, None))),
                            ),
                            s_az_t.reshape(-1),
                            c_az_t.reshape(-1),
                            t0.reshape(-1),
                            t1.reshape(-1),
                            t2.reshape(-1),
                            b0.reshape(-1),
                            b1.reshape(-1),
                        )
                        s_az = s_az_t
                        c_az = c_az_t

                    all_v_tile = (all_val1 or bool(val1[i0:i1].all())) and val_az_all and val_s_all
                    if all_v_tile:
                        dist = dist_raw
                    else:
                        valid_tile[:] = val1[i0:i1, None] & ((dist_raw - dist_raw) == 0.0)
                        if az_hoisted is not None:
                            valid_tile &= az_hoisted[2][None, j0:j1]
                        elif az_raw is not None:
                            valid_tile &= (az_raw - az_raw) == 0.0
                        dist = np.where(valid_tile, dist_raw, 0.0)

                    la1_c = la1_s[i0:i1, None]
                    lo1_c = lo1_s[i0:i1, None]
                    x_phi1_c = x_phi1[i0:i1, None]
                    y_mu1_c = y_mu1[i0:i1, None]
                    x_mu1_c = x_mu1[i0:i1, None]
                    dn_c = dist_n[i0:i1, None]
                    ds_c = dist_s[i0:i1, None]
                    c2_mu1_c = c2_mu1[i0:i1, None]
                    s2_mu1_c = s2_mu1[i0:i1, None]
                    ixc1_c = inv_xc1[i0:i1, None]
                    rp1_c = r_par1[i0:i1, None]

                    np.multiply(dist, c_az, out=mu12)
                    mu12 /= WGS84_RQ

                    np.greater(mu12, dn_c + _POLE_EPS, out=over_pole)
                    np.negative(mu12, out=t5)
                    np.greater(t5, ds_c + _POLE_EPS, out=b1)
                    over_pole |= b1
                    has_over = bool(over_pole.any())
                    if has_over:
                        safe_mu12 = t4
                        safe_mu12[:] = np.where(over_pole, 0.0, mu12)
                    else:
                        safe_mu12 = mu12

                    np.greater_equal(mu12, dn_c - _POLE_EPS, out=at_north)
                    if bool(at_north.any()):
                        if has_over:
                            at_north &= ~over_pole
                        at_north &= (mu12 != 0.0) | (la1_c == 90.0)
                        has_north = bool(at_north.any())
                    else:
                        has_north = False

                    np.greater_equal(t5, ds_c - _POLE_EPS, out=at_south)
                    if bool(at_south.any()):
                        if has_over:
                            at_south &= ~over_pole
                        at_south &= (mu12 != 0.0) | (la1_c == -90.0)
                        has_south = bool(at_south.any())
                    else:
                        has_south = False
                    has_pole_end = has_north or has_south
                    has_pole_start = float(_um_min(x_phi1_c, None)) == 0.0

                    np.sin(safe_mu12, out=t0)
                    np.cos(safe_mu12, out=t1)
                    np.multiply(y_mu1_c, t1, out=y_mu2)
                    np.multiply(x_mu1_c, t0, out=t2)
                    y_mu2 += t2
                    np.multiply(x_mu1_c, t1, out=x_mu2)
                    np.multiply(y_mu1_c, t0, out=t2)
                    x_mu2 -= t2
                    np.maximum(x_mu2, 0.0, out=x_mu2)
                    np.multiply(x_mu2, x_mu2, out=t0)
                    np.multiply(y_mu2, y_mu2, out=t1)
                    t0 += t1
                    t0 *= 0.5
                    np.subtract(1.5, t0, out=t0)
                    y_mu2 *= t0
                    x_mu2 *= t0
                    if has_pole_end:
                        if has_north:
                            y_mu2[at_north] = 1.0
                            x_mu2[at_north] = 0.0
                        if has_south:
                            y_mu2[at_south] = -1.0
                            x_mu2[at_south] = 0.0

                    np.subtract(x_mu2, y_mu2, out=c2_mu2)
                    np.add(x_mu2, y_mu2, out=t0)
                    c2_mu2 *= t0
                    np.multiply(x_mu2, y_mu2, out=s2_mu2)
                    _convert_aux_from_cs_inplace(
                        _C_PHI_MU, y_mu2, x_mu2, c2_mu2, s2_mu2, y_phi2, x_phi2, t0, t1, t2, t3
                    )
                    la2_blk = out_lat2[i0:i1, j0:j1]
                    lo2_blk = out_lon2[i0:i1, j0:j1]
                    _atan2d_lat_inplace(y_phi2, x_phi2, la2_blk, t0, t1, t2, b0)
                    np.equal(safe_mu12, 0.0, out=zero_mu)
                    has_zero_mu = bool(zero_mu.any())
                    if has_zero_mu:
                        la2_blk[zero_mu] = np.broadcast_to(la1_c, (mb, kb))[zero_mu]
                    if has_pole_end:
                        if has_north:
                            la2_blk[at_north] = 90.0
                        if has_south:
                            la2_blk[at_south] = -90.0
                    la2_blk += 0.0

                    _convert_aux_cos_from_cs_inplace(
                        _C_CHI_MU, y_mu2, x_mu2, c2_mu2, s2_mu2, xc2, t0, t1, t2, t3
                    )
                    x_bar = y_phi2
                    z_bar = x_phi2
                    d2q_dx = c2_mu2
                    dz = s2_mu2
                    dx = t5
                    _dclenshaw_setup_from_cs_inplace(
                        y_mu1_c,
                        x_mu1_c,
                        y_mu2,
                        x_mu2,
                        c2_mu1_c,
                        s2_mu1_c,
                        c2_mu2,
                        s2_mu2,
                        safe_mu12,
                        x_bar,
                        dx,
                        d2q_dx,
                        z_bar,
                        dz,
                        t0,
                        t1,
                        t2,
                        b0,
                    )
                    d_mc = t3
                    _dclenshaw_eval6_inplace(
                        _C_CHI_MU,
                        x_bar,
                        dx,
                        d2q_dx,
                        z_bar,
                        dz,
                        d_mc,
                        y_mu2,
                        x_mu2,
                        t2,
                        lo2_blk,
                        t0,
                        t1,
                    )
                    d_mc += 1.0
                    d_mc *= safe_mu12

                    psi12 = y_mu2
                    np.reciprocal(xc2, out=t0)
                    t0 += ixc1_c
                    np.multiply(d_mc, 0.5, out=t1)
                    np.tan(t1, out=t1)
                    t0 *= t1
                    np.arcsinh(t0, out=psi12)

                    dlon_deg = t2
                    s_az_b = np.broadcast_to(s_az, (mb, kb))
                    c_az_b = np.broadcast_to(c_az, (mb, kb))
                    has_polar_spiral = False
                    polar_spiral: _BoolArray | None = None
                    if not has_zero_mu:
                        np.divide(s_az_b, c_az_b, out=t0)
                        np.multiply(psi12, t0, out=dlon_deg)
                        dlon_deg *= _RAD2DEG
                        np.equal(s_az_b, 0.0, out=b0)
                        if bool(b0.any()):
                            dlon_deg[b0] = 0.0
                        if has_pole_start or has_pole_end:
                            polar_spiral = ~b0
                            if has_pole_start and has_pole_end:
                                polar_spiral &= (x_phi1_c == 0.0) | at_north | at_south
                            elif has_pole_start:
                                polar_spiral &= x_phi1_c == 0.0
                            else:
                                polar_spiral &= at_north | at_south
                            has_polar_spiral = bool(polar_spiral.any())
                    else:
                        safe_c = np.where(c_az_b == 0.0, 1.0, c_az_b)
                        np.divide(s_az_b, safe_c, out=t0)
                        np.multiply(psi12, t0, out=dlon_deg)
                        dlon_deg *= _RAD2DEG
                        np.equal(dist, 0.0, out=b0)
                        np.equal(s_az_b, 0.0, out=b1)
                        b0 |= b1
                        if has_pole_start or has_pole_end:
                            polar_spiral = ~b0
                            if has_pole_start and has_pole_end:
                                polar_spiral &= (x_phi1_c == 0.0) | at_north | at_south
                            elif has_pole_start:
                                polar_spiral &= x_phi1_c == 0.0
                            else:
                                polar_spiral &= at_north | at_south
                            has_polar_spiral = bool(polar_spiral.any())
                            zonal = (~b0) & (~polar_spiral) & zero_mu
                        else:
                            zonal = (~b0) & zero_mu
                        if bool(zonal.any()):
                            rp_b = np.broadcast_to(rp1_c, (mb, kb))
                            rp_z = rp_b[zonal]
                            dlon_deg[zonal] = (
                                dist[zonal] * s_az_b[zonal] / np.where(rp_z == 0.0, 1.0, rp_z)
                            ) * _RAD2DEG
                        if bool(b0.any()):
                            dlon_deg[b0] = 0.0

                    _wrap_lon180_inplace(lo1_c, dlon_deg, lo2_blk, t0, b0)
                    if has_polar_spiral and polar_spiral is not None:
                        lo2_blk[polar_spiral] = np.nan
                    if not all_v_tile or has_over:
                        if not all_v_tile and has_over:
                            inv_t = (~valid_tile) | over_pole
                        elif not all_v_tile:
                            inv_t = ~valid_tile
                        else:
                            inv_t = over_pole
                        la2_blk[inv_t] = np.nan
                        lo2_blk[inv_t] = np.nan

    return out_lat2, out_lon2


def rhumb_direct_numpy(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    azi: NDArray[Any],
    s12: NDArray[Any],
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Vectorized WGS84 direct rhumb kernel accepting float64 or float32 arrays."""
    _check_rhumb_threads(threads)
    s1 = lat1.shape
    same_shape = s1 == lon1.shape == azi.shape == s12.shape
    out_shape = s1 if same_shape else np.broadcast_shapes(s1, lon1.shape, azi.shape, s12.shape)
    n = lat1.size if same_shape else math.prod(out_shape)
    out_pair: tuple[FloatArray, FloatArray] | None = None
    if out is not None:
        out_pair = _validate_out2(out, out_shape)
        lat1, lon1, azi, s12 = _guard_alias4(lat1, lon1, azi, s12, out_pair)
    if n == 0:
        if out_pair is not None:
            return out_pair
        empty: FloatArray = np.empty(out_shape, dtype=np.float64)
        return empty, empty.copy()

    # 1 -> K start-point fan-out hoisting (plus optional scalar-azi hoisting)
    if n > 1 and _is_constant_array(lat1) and _is_constant_array(lon1):
        la1_s = float(lat1.flat[0])
        lo1_s = float(lon1.flat[0])
        if not (abs(la1_s) <= 90.0 and math.isfinite(lo1_s)):
            if out_pair is not None:
                out_pair[0].fill(np.nan)
                out_pair[1].fill(np.nan)
                return out_pair
            nan_arr: FloatArray = np.full(out_shape, np.nan, dtype=np.float64)
            return nan_arr, nan_arr.copy()
        lo1_s = _scalar_wrap_lon180(lo1_s)

        y_phi1, x_phi1 = _scalar_sincosd_lat(la1_s)
        y_mu1, x_mu1 = _scalar_convert_aux(_C_MU_PHI, y_phi1, x_phi1)
        colat_mu = math.atan2(x_mu1, abs(y_mu1))
        if y_mu1 >= 0.0:
            dist_n, dist_s = colat_mu, _PI - colat_mu
        else:
            dist_n, dist_s = _PI - colat_mu, colat_mu
        at_pole_start = x_phi1 == 0.0
        xc1 = _scalar_convert_aux_cos(_C_CHI_MU, y_mu1, x_mu1)
        inv_xc1 = 0.0 if at_pole_start else 1.0 / xc1
        c2_mu1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
        s2_mu1 = x_mu1 * y_mu1
        r_par1 = WGS84_A * x_phi1 / math.sqrt(1.0 - WGS84_E2 * y_phi1 * y_phi1)

        scalar_azi: tuple[float, float] | None = None
        if _is_constant_array(azi):
            az_s = float(azi.flat[0])
            if not math.isfinite(az_s):
                if out_pair is not None:
                    out_pair[0].fill(np.nan)
                    out_pair[1].fill(np.nan)
                    return out_pair
                nan_arr = np.full(out_shape, np.nan, dtype=np.float64)
                return nan_arr, nan_arr.copy()
            scalar_azi = _scalar_sincosd(az_s)
            b_az: NDArray[Any] = azi
            b_dist = s12 if s12.shape == out_shape else np.broadcast_to(s12, out_shape)
        else:
            b_az = azi if azi.shape == out_shape else np.broadcast_to(azi, out_shape)
            b_dist = s12 if s12.shape == out_shape else np.broadcast_to(s12, out_shape)

        out_lat2: FloatArray = (
            out_pair[0].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
        )
        out_lon2: FloatArray = (
            out_pair[1].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
        )
        width = min(n, _CHUNK_SIZE)
        src_dist, dir_dist, is1d_dist = _prepare_1d_source(b_dist)
        if scalar_azi is None:
            src_az, dir_az, is1d_az = _prepare_1d_source(b_az)
        else:
            src_az, dir_az, is1d_az = b_az, True, True
        empty_az: FloatArray = np.empty(0, dtype=np.float64)

        with (
            _checkout_workspace(18, 7, width) as (fpool, bpool),
            np.errstate(invalid="ignore", divide="ignore", over="ignore"),
        ):
            for start in range(0, n, _CHUNK_SIZE):
                stop = min(start + _CHUNK_SIZE, n)
                c_dist = _stage_chunk_f64(src_dist, dir_dist, is1d_dist, start, stop, fpool[16])
                c_az = (
                    empty_az
                    if scalar_azi is not None
                    else _stage_chunk_f64(src_az, dir_az, is1d_az, start, stop, fpool[17])
                )
                _rhumb_direct_1tok_chunk(
                    la1_s,
                    lo1_s,
                    y_mu1,
                    x_mu1,
                    dist_n,
                    dist_s,
                    inv_xc1,
                    c2_mu1,
                    s2_mu1,
                    r_par1,
                    at_pole_start,
                    c_az,
                    c_dist,
                    out_lat2[start:stop],
                    out_lon2[start:stop],
                    fpool,
                    bpool,
                    scalar_azi=scalar_azi,
                )
        if out_pair is not None:
            return out_pair
        return out_lat2.reshape(out_shape), out_lon2.reshape(out_shape)

    # 2-D matrix hoisting: (M, 1) x (1, K)/(M, K)/scalar (`ij`) and (1, K) x (M, 1)/scalar (`xy`)
    if len(out_shape) == 2 and out_shape[0] >= 2 and out_shape[1] >= 2:
        m_dim, k_dim = out_shape
        la1_1d = _extract_axis0_1d(lat1, m_dim)
        lo1_1d = _extract_axis0_1d(lon1, m_dim)
        if la1_1d is not None and lo1_1d is not None:
            return _rhumb_direct_mxk_numpy(
                la1_1d,
                lo1_1d,
                azi,
                s12,
                k_dim,
                out_lat2=out_pair[0] if out_pair is not None else None,
                out_lon2=out_pair[1] if out_pair is not None else None,
            )

        la1_k = _extract_axis1_1d(lat1, k_dim)
        lo1_k = _extract_axis1_1d(lon1, k_dim)
        az_m = _extract_axis0_or_const(azi, m_dim)
        s_m = _extract_axis0_or_const(s12, m_dim)
        if la1_k is not None and lo1_k is not None and az_m is not None and s_m is not None:
            la_km, lo_km = _rhumb_direct_mxk_numpy(la1_k, lo1_k, az_m[None, :], s_m[None, :], m_dim)
            if out_pair is not None:
                out_pair[0][:] = la_km.T
                out_pair[1][:] = lo_km.T
                return out_pair
            return np.ascontiguousarray(la_km.T), np.ascontiguousarray(lo_km.T)

    # Batched N-D matrix hoisting: (..., M, 1) x (..., 1, K)/scalar and (..., 1, K) x (..., M, 1)
    if len(out_shape) >= 3 and out_shape[-2] >= 2 and out_shape[-1] >= 2:
        b_shape = out_shape[:-2]
        b_len = math.prod(b_shape)
        m_dim, k_dim = out_shape[-2], out_shape[-1]
        la1_bm = _extract_batch_axis_m(lat1, b_shape, b_len, m_dim)
        lo1_bm = _extract_batch_axis_m(lon1, b_shape, b_len, m_dim)
        az_bk = _extract_batch_axis_k(azi, b_shape, b_len, k_dim)
        s_bk = _extract_batch_axis_k(s12, b_shape, b_len, k_dim)
        if la1_bm is not None and lo1_bm is not None and az_bk is not None and s_bk is not None:
            out_la_3d: FloatArray = (
                out_pair[0].reshape((b_len, m_dim, k_dim))
                if out_pair is not None
                else np.empty((b_len, m_dim, k_dim), dtype=np.float64)
            )
            out_lo_3d: FloatArray = (
                out_pair[1].reshape((b_len, m_dim, k_dim))
                if out_pair is not None
                else np.empty((b_len, m_dim, k_dim), dtype=np.float64)
            )
            for b in range(b_len):
                _rhumb_direct_mxk_numpy(
                    la1_bm[b],
                    lo1_bm[b],
                    az_bk[b][None, :],
                    s_bk[b][None, :],
                    k_dim,
                    out_lat2=out_la_3d[b],
                    out_lon2=out_lo_3d[b],
                )
            if out_pair is not None:
                return out_pair
            return out_la_3d.reshape(out_shape), out_lo_3d.reshape(out_shape)

        la1_bk = _extract_batch_axis_k(lat1, b_shape, b_len, k_dim)
        lo1_bk = _extract_batch_axis_k(lon1, b_shape, b_len, k_dim)
        az_bm = _extract_batch_axis_m(azi, b_shape, b_len, m_dim)
        s_bm = _extract_batch_axis_m(s12, b_shape, b_len, m_dim)
        if la1_bk is not None and lo1_bk is not None and az_bm is not None and s_bm is not None:
            out_la_3d = (
                out_pair[0].reshape((b_len, m_dim, k_dim))
                if out_pair is not None
                else np.empty((b_len, m_dim, k_dim), dtype=np.float64)
            )
            out_lo_3d = (
                out_pair[1].reshape((b_len, m_dim, k_dim))
                if out_pair is not None
                else np.empty((b_len, m_dim, k_dim), dtype=np.float64)
            )
            for b in range(b_len):
                la_km, lo_km = _rhumb_direct_mxk_numpy(
                    la1_bk[b], lo1_bk[b], az_bm[b][None, :], s_bm[b][None, :], m_dim
                )
                out_la_3d[b] = la_km.T
                out_lo_3d[b] = lo_km.T
            if out_pair is not None:
                return out_pair
            return out_la_3d.reshape(out_shape), out_lo_3d.reshape(out_shape)

    if same_shape:
        ba1, bo1, baz, bdist = lat1, lon1, azi, s12
    else:
        ba1, bo1, baz, bdist = np.broadcast_arrays(lat1, lon1, azi, s12)

    out_lat2 = out_pair[0].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
    out_lon2 = out_pair[1].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
    src_la1, dir_la1, is1d_la1 = _prepare_1d_source(ba1)
    src_lo1, dir_lo1, is1d_lo1 = _prepare_1d_source(bo1)
    src_az, dir_az, is1d_az = _prepare_1d_source(baz)
    src_dist, dir_dist, is1d_dist = _prepare_1d_source(bdist)

    workers = _effective_rhumb_workers(threads, n)
    ranges = _tile_aligned_ranges(n, workers, _CHUNK_SIZE) if workers > 1 else []
    if len(ranges) > 1:

        def _dir_slice(bounds: tuple[int, int]) -> None:
            lo, hi = bounds
            ch = min(hi - lo, _CHUNK_SIZE)
            with (
                _checkout_workspace(26, 7, ch) as (fpool, bpool),
                np.errstate(invalid="ignore", divide="ignore", over="ignore"),
            ):
                for start in range(lo, hi, _CHUNK_SIZE):
                    stop = min(start + _CHUNK_SIZE, hi)
                    c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[22])
                    c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[23])
                    c_az = _stage_chunk_f64(src_az, dir_az, is1d_az, start, stop, fpool[24])
                    c_dist = _stage_chunk_f64(src_dist, dir_dist, is1d_dist, start, stop, fpool[25])
                    _rhumb_direct_chunk(
                        c_la1,
                        c_lo1,
                        c_az,
                        c_dist,
                        out_lat2[start:stop],
                        out_lon2[start:stop],
                        fpool,
                        bpool,
                    )

        run_in_pool(_dir_slice, ranges)
    else:
        width = min(n, _CHUNK_SIZE)
        with (
            _checkout_workspace(26, 7, width) as (fpool, bpool),
            np.errstate(invalid="ignore", divide="ignore", over="ignore"),
        ):
            for start in range(0, n, _CHUNK_SIZE):
                stop = min(start + _CHUNK_SIZE, n)
                c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[22])
                c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[23])
                c_az = _stage_chunk_f64(src_az, dir_az, is1d_az, start, stop, fpool[24])
                c_dist = _stage_chunk_f64(src_dist, dir_dist, is1d_dist, start, stop, fpool[25])
                _rhumb_direct_chunk(
                    c_la1,
                    c_lo1,
                    c_az,
                    c_dist,
                    out_lat2[start:stop],
                    out_lon2[start:stop],
                    fpool,
                    bpool,
                )

    if out_pair is not None:
        return out_pair
    return out_lat2.reshape(out_shape), out_lon2.reshape(out_shape)


# ---------------------------------------------------------------------------
# Dedicated Distance-Only, Azimuth-Only, and Vertex-Hoisted Polyline Kernels
# ---------------------------------------------------------------------------


def _rhumb_distance_chunk(
    lat1: FloatArray,
    lon1: FloatArray,
    lat2: FloatArray,
    lon2: FloatArray,
    out_s12: FloatArray,
    fpool: FloatArray,
    bpool: _BoolArray,
    *,
    a_rad: float = WGS84_A,
    e2: float = WGS84_E2,
    rq: float = WGS84_RQ,
    c_chi_phi: _Coeff6 = _C_CHI_PHI,
    c_mu_phi: _Coeff6 = _C_MU_PHI,
) -> None:
    """Distance-only chunk kernel skipping azimuth `atan2d`/`wrap360` and `out_azi`."""
    m = lat1.size
    abs_la1 = fpool[0, :m]
    abs_la2 = fpool[1, :m]
    phi12 = fpool[2, :m]
    lam12 = fpool[3, :m]
    y1 = fpool[4, :m]
    x1 = fpool[5, :m]
    y2 = fpool[6, :m]
    x2 = fpool[7, :m]
    xc1 = fpool[8, :m]
    c2_2 = fpool[9, :m]
    s2_2 = fpool[10, :m]
    xc2 = fpool[11, :m]
    dx = fpool[12, :m]
    chi12 = fpool[13, :m]
    mu12 = fpool[14, :m]
    t0 = fpool[15, :m]
    t1 = fpool[16, :m]
    t2 = fpool[17, :m]

    b0 = bpool[0, :m]
    b1 = bpool[1, :m]
    valid = bpool[2, :m]
    b3 = bpool[3, :m]

    np.abs(lat1, out=abs_la1)
    np.abs(lat2, out=abs_la2)
    lo1_min = float(_um_min(lon1))
    lo1_max = float(_um_max(lon1))
    lo2_min = float(_um_min(lon2))
    lo2_max = float(_um_max(lon2))
    all_valid = (
        float(_um_max(abs_la1)) <= 90.0
        and float(_um_max(abs_la2)) <= 90.0
        and math.isfinite(lo1_min)
        and math.isfinite(lo1_max)
        and math.isfinite(lo2_min)
        and math.isfinite(lo2_max)
    )
    if all_valid:
        la1, lo1, la2, lo2 = lat1, lon1, lat2, lon2
        lo1_in180 = lo1_min >= -180.0 and lo1_max <= 180.0
        lo2_in180 = lo2_min >= -180.0 and lo2_max <= 180.0
        lo1_in1e12 = lo1_min >= -1e12 and lo1_max <= 1e12
        lo2_in1e12 = lo2_min >= -1e12 and lo2_max <= 1e12
    else:
        np.less_equal(abs_la1, 90.0, out=valid)
        np.less_equal(abs_la2, 90.0, out=b0)
        valid &= b0
        np.subtract(lon1, lon1, out=t0)
        np.equal(t0, 0.0, out=b0)
        valid &= b0
        np.subtract(lon2, lon2, out=t0)
        np.equal(t0, 0.0, out=b0)
        valid &= b0
        la1 = np.where(valid, lat1, 0.0)
        lo1 = np.where(valid, lon1, 0.0)
        la2 = np.where(valid, lat2, 0.0)
        lo2 = np.where(valid, lon2, 0.0)
        np.abs(la1, out=abs_la1)
        np.abs(la2, out=abs_la2)
        lo1_in180 = lo2_in180 = False
        lo1_in1e12 = float(_um_min(lo1)) >= -1e12 and float(_um_max(lo1)) <= 1e12
        lo2_in1e12 = float(_um_min(lo2)) >= -1e12 and float(_um_max(lo2)) <= 1e12

    np.subtract(la2, la1, out=phi12)
    phi12 *= _DEG2RAD
    _ang_diff_inplace(
        lo1,
        lo2,
        lo1_in180,
        lo2_in180,
        lo1_in1e12,
        lo2_in1e12,
        lam12,
        t0,
        t1,
        t2,
        chi12,
        mu12,
        b0,
        b1,
    )
    lam12 *= _DEG2RAD

    _sincosd_lat_inplace(la1, abs_la1, y1, x1, t0, t1, b0)
    _sincosd_lat_inplace(la2, abs_la2, y2, x2, t0, t1, b0)

    c2_1 = abs_la1
    s2_1 = abs_la2
    np.subtract(x1, y1, out=c2_1)
    np.add(x1, y1, out=t0)
    c2_1 *= t0
    np.multiply(x1, y1, out=s2_1)

    np.subtract(x2, y2, out=c2_2)
    np.add(x2, y2, out=t0)
    c2_2 *= t0
    np.multiply(x2, y2, out=s2_2)

    _convert_aux_cos_from_cs_inplace(c_chi_phi, y1, x1, c2_1, s2_1, xc1, t0, t1, t2, dx)
    _convert_aux_cos_from_cs_inplace(c_chi_phi, y2, x2, c2_2, s2_2, xc2, t0, t1, t2, dx)

    x_bar = c2_1
    z_bar = s2_1
    d2q_dx = c2_2
    dz = s2_2
    _dclenshaw_setup_from_cs_inplace(
        y1, x1, y2, x2, c2_1, s2_1, c2_2, s2_2, phi12, x_bar, dx, d2q_dx, z_bar, dz, t0, t1, t2, b0
    )

    _dclenshaw_eval6_inplace(
        c_chi_phi, x_bar, dx, d2q_dx, z_bar, dz, chi12, y2, x2, mu12, t0, t1, t2
    )
    chi12 += 1.0
    chi12 *= phi12

    _dclenshaw_eval6_inplace(
        c_mu_phi, x_bar, dx, d2q_dx, z_bar, dz, mu12, y2, x2, out_s12, t0, t1, t2
    )
    mu12 += 1.0
    mu12 *= phi12

    psi12 = y2
    np.reciprocal(xc1, out=t0)
    np.reciprocal(xc2, out=t1)
    t0 += t1
    np.multiply(chi12, 0.5, out=t1)
    np.tan(t1, out=t1)
    t0 *= t1
    np.arcsinh(t0, out=psi12)

    has_same_pole = False
    if float(_um_min(x1)) == 0.0:
        np.equal(x1, 0.0, out=b3)
        np.equal(la1, la2, out=b0)
        b3 &= b0
        has_same_pole = bool(b3.any())
        if has_same_pole:
            psi12[b3] = 0.0

    np.equal(psi12, 0.0, out=b0)
    has_zero_psi = bool(b0.any())
    np.abs(phi12, out=t0)
    has_zonal = (float(_um_min(t0)) < 1e-100) or has_zero_psi or has_same_pole
    has_polar = math.isinf(float(_um_max(psi12))) or math.isinf(float(_um_min(psi12)))

    if not has_zonal and not has_polar:
        np.multiply(lam12, lam12, out=out_s12)
        np.multiply(psi12, psi12, out=t0)
        out_s12 += t0
        np.sqrt(out_s12, out=out_s12)
        out_s12 *= rq
        np.divide(mu12, psi12, out=t0)
        np.abs(t0, out=t0)
        out_s12 *= t0
        out_s12 += 0.0
    else:
        zonal = (t0 < 1e-100) | b0
        if has_same_pole:
            zonal |= b3
        polar = np.isinf(psi12)
        safe_psi = np.where(zonal | polar, 1.0, psi12)
        np.hypot(lam12, safe_psi, out=out_s12)
        out_s12 *= rq
        np.divide(mu12, safe_psi, out=t1)
        np.abs(t1, out=t1)
        out_s12 *= t1
        if has_zonal:
            r_par = a_rad * x1 / np.sqrt(1.0 - e2 * y1 * y1)
            out_s12[zonal] = r_par[zonal] * np.abs(lam12[zonal])
        if has_polar:
            out_s12[polar] = rq * np.abs(mu12[polar])
        out_s12 += 0.0

    if not all_valid:
        out_s12[~valid] = np.nan


def _rhumb_azimuth_chunk(
    lat1: FloatArray,
    lon1: FloatArray,
    lat2: FloatArray,
    lon2: FloatArray,
    out_azi: FloatArray,
    fpool: FloatArray,
    bpool: _BoolArray,
    *,
    c_chi_phi: _Coeff6 = _C_CHI_PHI,
) -> None:
    """Azimuth-only chunk kernel skipping `C_MU_PHI`, `sqrt`/`hypot`, and `out_s12`."""
    m = lat1.size
    abs_la1 = fpool[0, :m]
    abs_la2 = fpool[1, :m]
    phi12 = fpool[2, :m]
    lam12 = fpool[3, :m]
    y1 = fpool[4, :m]
    x1 = fpool[5, :m]
    y2 = fpool[6, :m]
    x2 = fpool[7, :m]
    xc1 = fpool[8, :m]
    c2_2 = fpool[9, :m]
    s2_2 = fpool[10, :m]
    xc2 = fpool[11, :m]
    dx = fpool[12, :m]
    chi12 = fpool[13, :m]
    scratch = fpool[14, :m]
    t0 = fpool[15, :m]
    t1 = fpool[16, :m]
    t2 = fpool[17, :m]

    b0 = bpool[0, :m]
    b1 = bpool[1, :m]
    valid = bpool[2, :m]
    b3 = bpool[3, :m]

    np.abs(lat1, out=abs_la1)
    np.abs(lat2, out=abs_la2)
    lo1_min = float(_um_min(lon1))
    lo1_max = float(_um_max(lon1))
    lo2_min = float(_um_min(lon2))
    lo2_max = float(_um_max(lon2))
    all_valid = (
        float(_um_max(abs_la1)) <= 90.0
        and float(_um_max(abs_la2)) <= 90.0
        and math.isfinite(lo1_min)
        and math.isfinite(lo1_max)
        and math.isfinite(lo2_min)
        and math.isfinite(lo2_max)
    )
    if all_valid:
        la1, lo1, la2, lo2 = lat1, lon1, lat2, lon2
        lo1_in180 = lo1_min >= -180.0 and lo1_max <= 180.0
        lo2_in180 = lo2_min >= -180.0 and lo2_max <= 180.0
        lo1_in1e12 = lo1_min >= -1e12 and lo1_max <= 1e12
        lo2_in1e12 = lo2_min >= -1e12 and lo2_max <= 1e12
    else:
        np.less_equal(abs_la1, 90.0, out=valid)
        np.less_equal(abs_la2, 90.0, out=b0)
        valid &= b0
        np.subtract(lon1, lon1, out=t0)
        np.equal(t0, 0.0, out=b0)
        valid &= b0
        np.subtract(lon2, lon2, out=t0)
        np.equal(t0, 0.0, out=b0)
        valid &= b0
        la1 = np.where(valid, lat1, 0.0)
        lo1 = np.where(valid, lon1, 0.0)
        la2 = np.where(valid, lat2, 0.0)
        lo2 = np.where(valid, lon2, 0.0)
        np.abs(la1, out=abs_la1)
        np.abs(la2, out=abs_la2)
        lo1_in180 = lo2_in180 = False
        lo1_in1e12 = float(_um_min(lo1)) >= -1e12 and float(_um_max(lo1)) <= 1e12
        lo2_in1e12 = float(_um_min(lo2)) >= -1e12 and float(_um_max(lo2)) <= 1e12

    np.subtract(la2, la1, out=phi12)
    phi12 *= _DEG2RAD
    _ang_diff_inplace(
        lo1,
        lo2,
        lo1_in180,
        lo2_in180,
        lo1_in1e12,
        lo2_in1e12,
        lam12,
        t0,
        t1,
        t2,
        chi12,
        scratch,
        b0,
        b1,
    )
    lam12 *= _DEG2RAD

    _sincosd_lat_inplace(la1, abs_la1, y1, x1, t0, t1, b0)
    _sincosd_lat_inplace(la2, abs_la2, y2, x2, t0, t1, b0)

    c2_1 = abs_la1
    s2_1 = abs_la2
    np.subtract(x1, y1, out=c2_1)
    np.add(x1, y1, out=t0)
    c2_1 *= t0
    np.multiply(x1, y1, out=s2_1)

    np.subtract(x2, y2, out=c2_2)
    np.add(x2, y2, out=t0)
    c2_2 *= t0
    np.multiply(x2, y2, out=s2_2)

    _convert_aux_cos_from_cs_inplace(c_chi_phi, y1, x1, c2_1, s2_1, xc1, t0, t1, t2, dx)
    _convert_aux_cos_from_cs_inplace(c_chi_phi, y2, x2, c2_2, s2_2, xc2, t0, t1, t2, dx)

    x_bar = c2_1
    z_bar = s2_1
    d2q_dx = c2_2
    dz = s2_2
    _dclenshaw_setup_from_cs_inplace(
        y1, x1, y2, x2, c2_1, s2_1, c2_2, s2_2, phi12, x_bar, dx, d2q_dx, z_bar, dz, t0, t1, t2, b0
    )

    _dclenshaw_eval6_inplace(
        c_chi_phi, x_bar, dx, d2q_dx, z_bar, dz, chi12, y2, x2, scratch, t0, t1, t2
    )
    chi12 += 1.0
    chi12 *= phi12

    psi12 = scratch
    np.reciprocal(xc1, out=t0)
    np.reciprocal(xc2, out=t1)
    t0 += t1
    np.multiply(chi12, 0.5, out=t1)
    np.tan(t1, out=t1)
    t0 *= t1
    np.arcsinh(t0, out=psi12)

    has_same_pole = False
    if float(_um_min(x1)) == 0.0:
        np.equal(x1, 0.0, out=b3)
        np.equal(la1, la2, out=b0)
        b3 &= b0
        has_same_pole = bool(b3.any())
        if has_same_pole:
            psi12[b3] = 0.0

    lam12 += 0.0
    psi12 += 0.0
    _atan2d_wrap360_inplace(lam12, psi12, out_azi, t0, t1, t2, y2, b0, b1)

    np.equal(psi12, 0.0, out=b0)
    if bool(b0.any()):
        np.equal(lam12, 0.0, out=b1)
        b1 &= b0
        if has_same_pole:
            b1 &= ~b3
        if bool(b1.any()):
            out_azi[b1] = 0.0

    if not all_valid:
        out_azi[~valid] = np.nan


def _precompute_rhumb_vertices_numpy(
    la_raw: NDArray[Any], lo_raw: NDArray[Any]
) -> tuple[
    _BoolArray,
    bool,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    bool,
]:
    """Precompute per-vertex trig & auxiliary-latitude terms once for `M` points."""
    la_1d = _as_1d_f64_small(la_raw)
    lo_1d = _as_1d_f64_small(lo_raw)
    m_len = la_1d.size
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        val: _BoolArray = (np.abs(la_1d) <= 90.0) & ((lo_1d - lo_1d) == 0.0)
        all_val = bool(val.all())
        la_s = la_1d if all_val else np.where(val, la_1d, 0.0)
        lo_s = lo_1d if all_val else np.where(val, lo_1d, 0.0)
        y, x = _sincosd_lat_noerr(la_s)
        c2 = (x - y) * (x + y)
        s2 = x * y
        xc: FloatArray = np.empty(m_len, dtype=np.float64)
        if m_len > 0:
            with _checkout_workspace(4, 1, m_len) as (fp, _):
                _convert_aux_cos_from_cs_inplace(
                    _C_CHI_PHI,
                    y,
                    x,
                    c2,
                    s2,
                    xc,
                    fp[0, :m_len],
                    fp[1, :m_len],
                    fp[2, :m_len],
                    fp[3, :m_len],
                )
        inv_xc: FloatArray = 1.0 / xc
        rem_neg_lo = _rem360_ieee_noerr(-lo_s)
        rem_lo = _rem360_ieee_noerr(lo_s)
        r_par: FloatArray = WGS84_A * x / np.sqrt(1.0 - WGS84_E2 * y * y)
        has_pole = (m_len > 0) and (float(_um_min(x)) == 0.0)
    return val, all_val, la_s, lo_s, y, x, c2, s2, inv_xc, rem_neg_lo, rem_lo, r_par, has_pole


def _rhumb_distance_1tok_chunk(
    la1: float,
    lo1: float,
    rem_neg_lo1: float,
    y1: float,
    x1: float,
    c2_1: float,
    s2_1: float,
    inv_xc1: float,
    r_par1: float,
    at_pole1: bool,
    lat2: FloatArray,
    lon2: FloatArray,
    out_s12: FloatArray,
    fpool: FloatArray,
    bpool: _BoolArray,
    *,
    rq: float = WGS84_RQ,
    c_chi_phi: _Coeff6 = _C_CHI_PHI,
    c_mu_phi: _Coeff6 = _C_MU_PHI,
) -> None:
    """Distance-only `1 -> K` chunk kernel with start point hoisted to Python scalars."""
    m = lat2.size
    abs_la2 = fpool[0, :m]
    phi12 = fpool[1, :m]
    lam12 = fpool[2, :m]
    y2 = fpool[3, :m]
    x2 = fpool[4, :m]
    c2_2 = fpool[5, :m]
    s2_2 = fpool[6, :m]
    xc2 = fpool[7, :m]
    dx = fpool[8, :m]
    chi12 = fpool[9, :m]
    mu12 = fpool[10, :m]
    x_bar = fpool[11, :m]
    z_bar = fpool[12, :m]
    t0 = fpool[13, :m]
    t1 = fpool[14, :m]
    t2 = fpool[15, :m]

    b0 = bpool[0, :m]
    b1 = bpool[1, :m]
    valid = bpool[2, :m]
    b3 = bpool[3, :m]

    np.abs(lat2, out=abs_la2)
    lo2_min = float(_um_min(lon2))
    lo2_max = float(_um_max(lon2))
    all_valid = (
        float(_um_max(abs_la2)) <= 90.0 and math.isfinite(lo2_min) and math.isfinite(lo2_max)
    )
    if all_valid:
        la2, lo2 = lat2, lon2
        lo2_in180 = lo2_min >= -180.0 and lo2_max <= 180.0
        lo2_in1e12 = lo2_min >= -1e12 and lo2_max <= 1e12
    else:
        np.less_equal(abs_la2, 90.0, out=valid)
        np.subtract(lon2, lon2, out=t0)
        np.equal(t0, 0.0, out=b0)
        valid &= b0
        la2 = np.where(valid, lat2, 0.0)
        lo2 = np.where(valid, lon2, 0.0)
        np.abs(la2, out=abs_la2)
        lo2_in180 = False
        lo2_in1e12 = float(_um_min(lo2)) >= -1e12 and float(_um_max(lo2)) <= 1e12

    np.subtract(la2, la1, out=phi12)
    phi12 *= _DEG2RAD
    _ang_diff_1tok_inplace(
        lo1, rem_neg_lo1, lo2, lo2_in180, lo2_in1e12, lam12, t0, t1, t2, chi12, mu12, b0, b1
    )
    lam12 *= _DEG2RAD

    _sincosd_lat_inplace(la2, abs_la2, y2, x2, t0, t1, b0)

    np.subtract(x2, y2, out=c2_2)
    np.add(x2, y2, out=t0)
    c2_2 *= t0
    np.multiply(x2, y2, out=s2_2)
    _convert_aux_cos_from_cs_inplace(c_chi_phi, y2, x2, c2_2, s2_2, xc2, t0, t1, t2, dx)

    d2q_dx = c2_2
    dz = s2_2
    _dclenshaw_setup_from_cs_inplace(
        y1,
        x1,
        y2,
        x2,
        c2_1,
        s2_1,
        c2_2,
        s2_2,
        phi12,
        x_bar,
        dx,
        d2q_dx,
        z_bar,
        dz,
        t0,
        t1,
        t2,
        b0,
    )
    _dclenshaw_eval6_inplace(
        c_chi_phi, x_bar, dx, d2q_dx, z_bar, dz, chi12, y2, x2, mu12, t0, t1, t2
    )
    chi12 += 1.0
    chi12 *= phi12
    _dclenshaw_eval6_inplace(
        c_mu_phi, x_bar, dx, d2q_dx, z_bar, dz, mu12, y2, x2, out_s12, t0, t1, t2
    )
    mu12 += 1.0
    mu12 *= phi12

    psi12 = x_bar
    if at_pole1:
        np.copysign(np.inf, phi12, out=psi12)
        np.equal(la2, la1, out=b3)
        has_same_pole = bool(b3.any())
        if has_same_pole:
            psi12[b3] = 0.0
    else:
        np.divide(1.0, xc2, out=t0)
        t0 += inv_xc1
        np.multiply(chi12, 0.5, out=t1)
        np.tan(t1, out=t1)
        t0 *= t1
        np.arcsinh(t0, out=psi12)
        has_same_pole = False

    np.equal(psi12, 0.0, out=b0)
    has_zero_psi = bool(b0.any())
    np.abs(phi12, out=t0)
    has_zonal = (float(_um_min(t0)) < 1e-100) or has_zero_psi or has_same_pole
    has_polar = at_pole1 or math.isinf(float(_um_max(psi12))) or math.isinf(float(_um_min(psi12)))

    if not has_zonal and not has_polar:
        np.multiply(lam12, lam12, out=out_s12)
        np.multiply(psi12, psi12, out=t0)
        out_s12 += t0
        np.sqrt(out_s12, out=out_s12)
        out_s12 *= rq
        np.divide(mu12, psi12, out=t0)
        np.abs(t0, out=t0)
        out_s12 *= t0
        out_s12 += 0.0
    else:
        zonal = (t0 < 1e-100) | b0
        if has_same_pole:
            zonal |= b3
        polar = np.isinf(psi12)
        safe_psi = np.where(zonal | polar, 1.0, psi12)
        np.hypot(lam12, safe_psi, out=out_s12)
        out_s12 *= rq
        np.divide(mu12, safe_psi, out=t1)
        np.abs(t1, out=t1)
        out_s12 *= t1
        if has_zonal:
            out_s12[zonal] = r_par1 * np.abs(lam12[zonal])
        if has_polar:
            out_s12[polar] = rq * np.abs(mu12[polar])
        out_s12 += 0.0

    if not all_valid:
        out_s12[~valid] = np.nan


def _rhumb_distance_kto1_chunk(
    lat1: FloatArray,
    lon1: FloatArray,
    la2: float,
    lo2: float,
    rem_lo2: float,
    y2: float,
    x2: float,
    c2_2: float,
    s2_2: float,
    inv_xc2: float,
    r_par2: float,
    at_pole2: bool,
    out_s12: FloatArray,
    fpool: FloatArray,
    bpool: _BoolArray,
    *,
    rq: float = WGS84_RQ,
    c_chi_phi: _Coeff6 = _C_CHI_PHI,
    c_mu_phi: _Coeff6 = _C_MU_PHI,
) -> None:
    """Distance-only `K -> 1` chunk kernel with destination point hoisted to scalars."""
    m = lat1.size
    abs_la1 = fpool[0, :m]
    phi12 = fpool[1, :m]
    lam12 = fpool[2, :m]
    y1 = fpool[3, :m]
    x1 = fpool[4, :m]
    c2_1 = fpool[5, :m]
    s2_1 = fpool[6, :m]
    xc1 = fpool[7, :m]
    dx = fpool[8, :m]
    chi12 = fpool[9, :m]
    mu12 = fpool[10, :m]
    x_bar = fpool[11, :m]
    z_bar = fpool[12, :m]
    t0 = fpool[13, :m]
    t1 = fpool[14, :m]
    t2 = fpool[15, :m]

    b0 = bpool[0, :m]
    b1 = bpool[1, :m]
    valid = bpool[2, :m]
    b3 = bpool[3, :m]

    np.abs(lat1, out=abs_la1)
    lo1_min = float(_um_min(lon1))
    lo1_max = float(_um_max(lon1))
    all_valid = (
        float(_um_max(abs_la1)) <= 90.0 and math.isfinite(lo1_min) and math.isfinite(lo1_max)
    )
    if all_valid:
        la1, lo1 = lat1, lon1
        lo1_in180 = lo1_min >= -180.0 and lo1_max <= 180.0
        lo1_in1e12 = lo1_min >= -1e12 and lo1_max <= 1e12
    else:
        np.less_equal(abs_la1, 90.0, out=valid)
        np.subtract(lon1, lon1, out=t0)
        np.equal(t0, 0.0, out=b0)
        valid &= b0
        la1 = np.where(valid, lat1, 0.0)
        lo1 = np.where(valid, lon1, 0.0)
        np.abs(la1, out=abs_la1)
        lo1_in180 = False
        lo1_in1e12 = float(_um_min(lo1)) >= -1e12 and float(_um_max(lo1)) <= 1e12

    np.subtract(la2, la1, out=phi12)
    phi12 *= _DEG2RAD
    _ang_diff_kto1_inplace(
        lo1, lo1_in180, lo1_in1e12, lo2, rem_lo2, lam12, t0, t1, t2, chi12, mu12, b0, b1
    )
    lam12 *= _DEG2RAD

    _sincosd_lat_inplace(la1, abs_la1, y1, x1, t0, t1, b0)

    np.subtract(x1, y1, out=c2_1)
    np.add(x1, y1, out=t0)
    c2_1 *= t0
    np.multiply(x1, y1, out=s2_1)
    _convert_aux_cos_from_cs_inplace(c_chi_phi, y1, x1, c2_1, s2_1, xc1, t0, t1, t2, dx)

    d2q_dx = c2_1
    dz = s2_1
    _dclenshaw_setup_from_cs_inplace(
        y1,
        x1,
        y2,
        x2,
        c2_1,
        s2_1,
        c2_2,
        s2_2,
        phi12,
        x_bar,
        dx,
        d2q_dx,
        z_bar,
        dz,
        t0,
        t1,
        t2,
        b0,
    )
    _dclenshaw_eval6_inplace(
        c_chi_phi, x_bar, dx, d2q_dx, z_bar, dz, chi12, y1, x1, mu12, t0, t1, t2
    )
    chi12 += 1.0
    chi12 *= phi12
    _dclenshaw_eval6_inplace(
        c_mu_phi, x_bar, dx, d2q_dx, z_bar, dz, mu12, y1, x1, out_s12, t0, t1, t2
    )
    mu12 += 1.0
    mu12 *= phi12

    psi12 = x_bar
    if at_pole2:
        np.copysign(np.inf, phi12, out=psi12)
        np.equal(la1, la2, out=b3)
        has_same_pole = bool(b3.any())
        if has_same_pole:
            psi12[b3] = 0.0
    else:
        np.divide(1.0, xc1, out=t0)
        t0 += inv_xc2
        np.multiply(chi12, 0.5, out=t1)
        np.tan(t1, out=t1)
        t0 *= t1
        np.arcsinh(t0, out=psi12)
        has_same_pole = False

    np.equal(psi12, 0.0, out=b0)
    has_zero_psi = bool(b0.any())
    np.abs(phi12, out=t0)
    has_zonal = (float(_um_min(t0)) < 1e-100) or has_zero_psi or has_same_pole
    has_polar = at_pole2 or math.isinf(float(_um_max(psi12))) or math.isinf(float(_um_min(psi12)))

    if not has_zonal and not has_polar:
        np.multiply(lam12, lam12, out=out_s12)
        np.multiply(psi12, psi12, out=t0)
        out_s12 += t0
        np.sqrt(out_s12, out=out_s12)
        out_s12 *= rq
        np.divide(mu12, psi12, out=t0)
        np.abs(t0, out=t0)
        out_s12 *= t0
        out_s12 += 0.0
    else:
        zonal = (t0 < 1e-100) | b0
        if has_same_pole:
            zonal |= b3
        polar = np.isinf(psi12)
        safe_psi = np.where(zonal | polar, 1.0, psi12)
        np.hypot(lam12, safe_psi, out=out_s12)
        out_s12 *= rq
        np.divide(mu12, safe_psi, out=t1)
        np.abs(t1, out=t1)
        out_s12 *= t1
        if has_zonal:
            out_s12[zonal] = r_par2 * np.abs(lam12[zonal])
        if has_polar:
            out_s12[polar] = rq * np.abs(mu12[polar])
        out_s12 += 0.0

    if not all_valid:
        out_s12[~valid] = np.nan


def _rhumb_azimuth_1tok_chunk(
    la1: float,
    lo1: float,
    rem_neg_lo1: float,
    y1: float,
    x1: float,
    c2_1: float,
    s2_1: float,
    inv_xc1: float,
    at_pole1: bool,
    lat2: FloatArray,
    lon2: FloatArray,
    out_azi: FloatArray,
    fpool: FloatArray,
    bpool: _BoolArray,
    *,
    c_chi_phi: _Coeff6 = _C_CHI_PHI,
) -> None:
    """Azimuth-only `1 -> K` chunk kernel skipping `C_MU_PHI` and distance."""
    m = lat2.size
    abs_la2 = fpool[0, :m]
    phi12 = fpool[1, :m]
    lam12 = fpool[2, :m]
    y2 = fpool[3, :m]
    x2 = fpool[4, :m]
    c2_2 = fpool[5, :m]
    s2_2 = fpool[6, :m]
    xc2 = fpool[7, :m]
    dx = fpool[8, :m]
    chi12 = fpool[9, :m]
    t3 = fpool[10, :m]
    x_bar = fpool[11, :m]
    z_bar = fpool[12, :m]
    t0 = fpool[13, :m]
    t1 = fpool[14, :m]
    t2 = fpool[15, :m]

    b0 = bpool[0, :m]
    b1 = bpool[1, :m]
    valid = bpool[2, :m]
    b3 = bpool[3, :m]

    np.abs(lat2, out=abs_la2)
    lo2_min = float(_um_min(lon2))
    lo2_max = float(_um_max(lon2))
    all_valid = (
        float(_um_max(abs_la2)) <= 90.0 and math.isfinite(lo2_min) and math.isfinite(lo2_max)
    )
    if all_valid:
        la2, lo2 = lat2, lon2
        lo2_in180 = lo2_min >= -180.0 and lo2_max <= 180.0
        lo2_in1e12 = lo2_min >= -1e12 and lo2_max <= 1e12
    else:
        np.less_equal(abs_la2, 90.0, out=valid)
        np.subtract(lon2, lon2, out=t0)
        np.equal(t0, 0.0, out=b0)
        valid &= b0
        la2 = np.where(valid, lat2, 0.0)
        lo2 = np.where(valid, lon2, 0.0)
        np.abs(la2, out=abs_la2)
        lo2_in180 = False
        lo2_in1e12 = float(_um_min(lo2)) >= -1e12 and float(_um_max(lo2)) <= 1e12

    np.subtract(la2, la1, out=phi12)
    phi12 *= _DEG2RAD
    _ang_diff_1tok_inplace(
        lo1, rem_neg_lo1, lo2, lo2_in180, lo2_in1e12, lam12, t0, t1, t2, chi12, t3, b0, b1
    )
    lam12 *= _DEG2RAD

    _sincosd_lat_inplace(la2, abs_la2, y2, x2, t0, t1, b0)

    np.subtract(x2, y2, out=c2_2)
    np.add(x2, y2, out=t0)
    c2_2 *= t0
    np.multiply(x2, y2, out=s2_2)
    _convert_aux_cos_from_cs_inplace(c_chi_phi, y2, x2, c2_2, s2_2, xc2, t0, t1, t2, dx)

    d2q_dx = c2_2
    dz = s2_2
    _dclenshaw_setup_from_cs_inplace(
        y1,
        x1,
        y2,
        x2,
        c2_1,
        s2_1,
        c2_2,
        s2_2,
        phi12,
        x_bar,
        dx,
        d2q_dx,
        z_bar,
        dz,
        t0,
        t1,
        t2,
        b0,
    )
    _dclenshaw_eval6_inplace(c_chi_phi, x_bar, dx, d2q_dx, z_bar, dz, chi12, y2, x2, t3, t0, t1, t2)
    chi12 += 1.0
    chi12 *= phi12

    psi12 = x_bar
    if at_pole1:
        np.copysign(np.inf, phi12, out=psi12)
        np.equal(la2, la1, out=b3)
        has_same_pole = bool(b3.any())
        if has_same_pole:
            psi12[b3] = 0.0
    else:
        np.divide(1.0, xc2, out=t0)
        t0 += inv_xc1
        np.multiply(chi12, 0.5, out=t1)
        np.tan(t1, out=t1)
        t0 *= t1
        np.arcsinh(t0, out=psi12)
        has_same_pole = False

    lam12 += 0.0
    psi12 += 0.0
    _atan2d_wrap360_inplace(lam12, psi12, out_azi, t0, t1, t2, t3, b0, b1)
    np.equal(psi12, 0.0, out=b0)
    if bool(b0.any()):
        np.equal(lam12, 0.0, out=b1)
        b1 &= b0
        if has_same_pole:
            b1 &= ~b3
        if bool(b1.any()):
            out_azi[b1] = 0.0

    if not all_valid:
        out_azi[~valid] = np.nan


def _rhumb_azimuth_kto1_chunk(
    lat1: FloatArray,
    lon1: FloatArray,
    la2: float,
    lo2: float,
    rem_lo2: float,
    y2: float,
    x2: float,
    c2_2: float,
    s2_2: float,
    inv_xc2: float,
    at_pole2: bool,
    out_azi: FloatArray,
    fpool: FloatArray,
    bpool: _BoolArray,
    *,
    c_chi_phi: _Coeff6 = _C_CHI_PHI,
) -> None:
    """Azimuth-only `K -> 1` chunk kernel skipping `C_MU_PHI` and distance."""
    m = lat1.size
    abs_la1 = fpool[0, :m]
    phi12 = fpool[1, :m]
    lam12 = fpool[2, :m]
    y1 = fpool[3, :m]
    x1 = fpool[4, :m]
    c2_1 = fpool[5, :m]
    s2_1 = fpool[6, :m]
    xc1 = fpool[7, :m]
    dx = fpool[8, :m]
    chi12 = fpool[9, :m]
    t3 = fpool[10, :m]
    x_bar = fpool[11, :m]
    z_bar = fpool[12, :m]
    t0 = fpool[13, :m]
    t1 = fpool[14, :m]
    t2 = fpool[15, :m]

    b0 = bpool[0, :m]
    b1 = bpool[1, :m]
    valid = bpool[2, :m]
    b3 = bpool[3, :m]

    np.abs(lat1, out=abs_la1)
    lo1_min = float(_um_min(lon1))
    lo1_max = float(_um_max(lon1))
    all_valid = (
        float(_um_max(abs_la1)) <= 90.0 and math.isfinite(lo1_min) and math.isfinite(lo1_max)
    )
    if all_valid:
        la1, lo1 = lat1, lon1
        lo1_in180 = lo1_min >= -180.0 and lo1_max <= 180.0
        lo1_in1e12 = lo1_min >= -1e12 and lo1_max <= 1e12
    else:
        np.less_equal(abs_la1, 90.0, out=valid)
        np.subtract(lon1, lon1, out=t0)
        np.equal(t0, 0.0, out=b0)
        valid &= b0
        la1 = np.where(valid, lat1, 0.0)
        lo1 = np.where(valid, lon1, 0.0)
        np.abs(la1, out=abs_la1)
        lo1_in180 = False
        lo1_in1e12 = float(_um_min(lo1)) >= -1e12 and float(_um_max(lo1)) <= 1e12

    np.subtract(la2, la1, out=phi12)
    phi12 *= _DEG2RAD
    _ang_diff_kto1_inplace(
        lo1, lo1_in180, lo1_in1e12, lo2, rem_lo2, lam12, t0, t1, t2, chi12, t3, b0, b1
    )
    lam12 *= _DEG2RAD

    _sincosd_lat_inplace(la1, abs_la1, y1, x1, t0, t1, b0)

    np.subtract(x1, y1, out=c2_1)
    np.add(x1, y1, out=t0)
    c2_1 *= t0
    np.multiply(x1, y1, out=s2_1)
    _convert_aux_cos_from_cs_inplace(c_chi_phi, y1, x1, c2_1, s2_1, xc1, t0, t1, t2, dx)

    d2q_dx = c2_1
    dz = s2_1
    _dclenshaw_setup_from_cs_inplace(
        y1,
        x1,
        y2,
        x2,
        c2_1,
        s2_1,
        c2_2,
        s2_2,
        phi12,
        x_bar,
        dx,
        d2q_dx,
        z_bar,
        dz,
        t0,
        t1,
        t2,
        b0,
    )
    _dclenshaw_eval6_inplace(c_chi_phi, x_bar, dx, d2q_dx, z_bar, dz, chi12, y1, x1, t3, t0, t1, t2)
    chi12 += 1.0
    chi12 *= phi12

    psi12 = x_bar
    if at_pole2:
        np.copysign(np.inf, phi12, out=psi12)
        np.equal(la1, la2, out=b3)
        has_same_pole = bool(b3.any())
        if has_same_pole:
            psi12[b3] = 0.0
    else:
        np.divide(1.0, xc1, out=t0)
        t0 += inv_xc2
        np.multiply(chi12, 0.5, out=t1)
        np.tan(t1, out=t1)
        t0 *= t1
        np.arcsinh(t0, out=psi12)
        has_same_pole = False

    lam12 += 0.0
    psi12 += 0.0
    _atan2d_wrap360_inplace(lam12, psi12, out_azi, t0, t1, t2, t3, b0, b1)
    np.equal(psi12, 0.0, out=b0)
    if bool(b0.any()):
        np.equal(lam12, 0.0, out=b1)
        b1 &= b0
        if has_same_pole:
            b1 &= ~b3
        if bool(b1.any()):
            out_azi[b1] = 0.0

    if not all_valid:
        out_azi[~valid] = np.nan


def _rhumb_distance_mxk_numpy(
    la1_raw: NDArray[Any],
    lo1_raw: NDArray[Any],
    la2_raw: NDArray[Any],
    lo2_raw: NDArray[Any],
    *,
    out_s12: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray:
    """Pairwise `(M, 1) x (1, K)` distance-only kernel hoisting all `M` starts and `K` ends."""
    val1, all_val1, la1_s, lo1_s, y1, x1, c2_1, s2_1, inv_xc1, rem_neg_lo1, _, r_par1, has_pole1 = (
        _precompute_rhumb_vertices_numpy(la1_raw, lo1_raw)
    )
    val2, all_val2, la2_s, lo2_s, y2, x2, c2_2, s2_2, inv_xc2, _, rem_lo2, _, _ = (
        _precompute_rhumb_vertices_numpy(la2_raw, lo2_raw)
    )
    m_len = la1_s.size
    k_len = la2_s.size
    if out_s12 is None:
        out_s12 = np.empty((m_len, k_len), dtype=np.float64)
    if m_len == 0 or k_len == 0:
        return out_s12

    def _eval_rows(row_lo: int, row_hi: int, tile_size: int) -> None:
        k_blk = min(k_len, tile_size)
        m_blk = max(1, min(row_hi - row_lo, tile_size // k_blk))
        with (
            _checkout_workspace(15, 4, m_blk * k_blk) as (fpool, bpool),
            np.errstate(invalid="ignore", divide="ignore", over="ignore"),
        ):
            for i0 in range(row_lo, row_hi, m_blk):
                i1 = min(i0 + m_blk, row_hi)
                mb = i1 - i0
                for j0 in range(0, k_len, k_blk):
                    j1 = min(j0 + k_blk, k_len)
                    kb = j1 - j0
                    sz = mb * kb

                    phi12 = fpool[0, :sz].reshape(mb, kb)
                    lam12 = fpool[1, :sz].reshape(mb, kb)
                    x_bar = fpool[2, :sz].reshape(mb, kb)
                    dx = fpool[3, :sz].reshape(mb, kb)
                    d2q_dx = fpool[4, :sz].reshape(mb, kb)
                    z_bar = fpool[5, :sz].reshape(mb, kb)
                    dz = fpool[6, :sz].reshape(mb, kb)
                    chi12 = fpool[7, :sz].reshape(mb, kb)
                    mu12 = fpool[8, :sz].reshape(mb, kb)
                    t0 = fpool[9, :sz].reshape(mb, kb)
                    t1 = fpool[10, :sz].reshape(mb, kb)
                    t2 = fpool[11, :sz].reshape(mb, kb)
                    t3 = fpool[12, :sz].reshape(mb, kb)
                    t4 = fpool[13, :sz].reshape(mb, kb)
                    t5 = fpool[14, :sz].reshape(mb, kb)

                    b0 = bpool[0, :sz].reshape(mb, kb)
                    b1 = bpool[1, :sz].reshape(mb, kb)
                    b3 = bpool[3, :sz].reshape(mb, kb)

                    la1_c = la1_s[i0:i1, None]
                    lo1_c = lo1_s[i0:i1, None]
                    y1_c = y1[i0:i1, None]
                    x1_c = x1[i0:i1, None]
                    c2_1c = c2_1[i0:i1, None]
                    s2_1c = s2_1[i0:i1, None]
                    ixc1_c = inv_xc1[i0:i1, None]
                    rnl1_c = rem_neg_lo1[i0:i1, None]

                    la2_r = la2_s[None, j0:j1]
                    lo2_r = lo2_s[None, j0:j1]
                    y2_r = y2[None, j0:j1]
                    x2_r = x2[None, j0:j1]
                    c2_2r = c2_2[None, j0:j1]
                    s2_2r = s2_2[None, j0:j1]
                    ixc2_r = inv_xc2[None, j0:j1]
                    rl2_r = rem_lo2[None, j0:j1]

                    np.subtract(la2_r, la1_c, out=phi12)
                    phi12 *= _DEG2RAD

                    np.add(rnl1_c, rl2_r, out=lam12)
                    np.subtract(lam12, rnl1_c, out=t3)
                    np.subtract(lam12, t3, out=t4)
                    np.subtract(rnl1_c, t4, out=t2)
                    np.subtract(rl2_r, t3, out=t4)
                    t2 += t4
                    if float(_um_min(lam12, None)) < -180.0 or float(_um_max(lam12, None)) > 180.0:
                        np.divide(lam12, 360.0, out=t0)
                        np.rint(t0, out=t0)
                        t0 *= 360.0
                        np.subtract(lam12, t0, out=t0)
                        np.add(t0, t2, out=lam12)
                        np.subtract(lam12, t0, out=t3)
                        np.subtract(lam12, t3, out=t4)
                        np.subtract(t0, t4, out=t1)
                        np.subtract(t2, t3, out=t4)
                        t1 += t4
                        t_cur = t1
                    else:
                        t_cur = t2
                    np.equal(lam12, 0.0, out=b0)
                    np.abs(lam12, out=t3)
                    np.equal(t3, 180.0, out=b1)
                    b0 |= b1
                    if bool(b0.any()):
                        diff_lo = np.broadcast_to(lo2_r - lo1_c, (mb, kb))
                        t_b = t_cur[b0]
                        lam12[b0] = np.copysign(lam12[b0], np.where(t_b != 0.0, -t_b, diff_lo[b0]))
                    lam12 += t_cur
                    lam12 *= _DEG2RAD

                    _dclenshaw_setup_from_cs_inplace(
                        y1_c,
                        x1_c,
                        y2_r,
                        x2_r,
                        c2_1c,
                        s2_1c,
                        c2_2r,
                        s2_2r,
                        phi12,
                        x_bar,
                        dx,
                        d2q_dx,
                        z_bar,
                        dz,
                        t0,
                        t1,
                        t2,
                        b0,
                    )
                    s_blk = out_s12[i0:i1, j0:j1]

                    _dclenshaw_eval6_inplace(
                        _C_CHI_PHI, x_bar, dx, d2q_dx, z_bar, dz, chi12, t3, t4, mu12, t5, t0, t1
                    )
                    chi12 += 1.0
                    chi12 *= phi12
                    _dclenshaw_eval6_inplace(
                        _C_MU_PHI, x_bar, dx, d2q_dx, z_bar, dz, mu12, t3, t4, s_blk, t5, t0, t1
                    )
                    mu12 += 1.0
                    mu12 *= phi12

                    psi12 = x_bar
                    np.add(ixc1_c, ixc2_r, out=t0)
                    np.multiply(chi12, 0.5, out=t1)
                    np.tan(t1, out=t1)
                    t0 *= t1
                    np.arcsinh(t0, out=psi12)

                    has_same_pole = False
                    if has_pole1 and float(_um_min(x1_c, None)) == 0.0:
                        np.equal(x1_c, 0.0, out=b3)
                        np.equal(la1_c, la2_r, out=b0)
                        b3 &= b0
                        has_same_pole = bool(b3.any())
                        if has_same_pole:
                            psi12[b3] = 0.0

                    np.equal(psi12, 0.0, out=b0)
                    has_zero_psi = bool(b0.any())
                    np.abs(phi12, out=t0)
                    has_zonal = (float(_um_min(t0, None)) < 1e-100) or has_zero_psi or has_same_pole
                    has_polar = math.isinf(float(_um_max(psi12, None))) or math.isinf(
                        float(_um_min(psi12, None))
                    )
                    if not has_zonal and not has_polar:
                        np.multiply(lam12, lam12, out=s_blk)
                        np.multiply(psi12, psi12, out=t0)
                        s_blk += t0
                        np.sqrt(s_blk, out=s_blk)
                        s_blk *= WGS84_RQ
                        np.divide(mu12, psi12, out=t0)
                        np.abs(t0, out=t0)
                        s_blk *= t0
                        s_blk += 0.0
                    else:
                        zonal = (t0 < 1e-100) | b0
                        if has_same_pole:
                            zonal |= b3
                        polar = np.isinf(psi12)
                        safe_psi = np.where(zonal | polar, 1.0, psi12)
                        np.hypot(lam12, safe_psi, out=s_blk)
                        s_blk *= WGS84_RQ
                        np.divide(mu12, safe_psi, out=t1)
                        np.abs(t1, out=t1)
                        s_blk *= t1
                        if has_zonal:
                            rp_b = np.broadcast_to(r_par1[i0:i1, None], (mb, kb))
                            s_blk[zonal] = rp_b[zonal] * np.abs(lam12[zonal])
                        if has_polar:
                            s_blk[polar] = WGS84_RQ * np.abs(mu12[polar])
                        s_blk += 0.0

                    if not all_val1 or not all_val2:
                        v_blk = val1[i0:i1, None] & val2[None, j0:j1]
                        if not bool(v_blk.all()):
                            s_blk[~v_blk] = np.nan

    workers = _effective_rhumb_workers(threads, m_len * k_len)
    k_blk0 = min(k_len, _CHUNK_SIZE)
    m_blk0 = max(1, min(m_len, _CHUNK_SIZE // k_blk0))
    row_ranges = _tile_aligned_ranges(m_len, workers, m_blk0) if workers > 1 else []
    if len(row_ranges) > 1:

        def _eval_rows_task(bounds: tuple[int, int]) -> None:
            _eval_rows(bounds[0], bounds[1], _CHUNK_SIZE)

        run_in_pool(_eval_rows_task, row_ranges)
    else:
        _eval_rows(0, m_len, _CHUNK_SIZE)
    return out_s12


def _rhumb_azimuth_mxk_numpy(
    la1_raw: NDArray[Any],
    lo1_raw: NDArray[Any],
    la2_raw: NDArray[Any],
    lo2_raw: NDArray[Any],
    *,
    out_azi: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray:
    """Pairwise `(M, 1) x (1, K)` azimuth-only kernel hoisting all `M` starts and `K` ends."""
    val1, all_val1, la1_s, lo1_s, y1, x1, c2_1, s2_1, inv_xc1, rem_neg_lo1, _, _, has_pole1 = (
        _precompute_rhumb_vertices_numpy(la1_raw, lo1_raw)
    )
    val2, all_val2, la2_s, lo2_s, y2, x2, c2_2, s2_2, inv_xc2, _, rem_lo2, _, _ = (
        _precompute_rhumb_vertices_numpy(la2_raw, lo2_raw)
    )
    m_len = la1_s.size
    k_len = la2_s.size
    if out_azi is None:
        out_azi = np.empty((m_len, k_len), dtype=np.float64)
    if m_len == 0 or k_len == 0:
        return out_azi

    def _eval_rows(row_lo: int, row_hi: int, tile_size: int) -> None:
        k_blk = min(k_len, tile_size)
        m_blk = max(1, min(row_hi - row_lo, tile_size // k_blk))
        with (
            _checkout_workspace(14, 4, m_blk * k_blk) as (fpool, bpool),
            np.errstate(invalid="ignore", divide="ignore", over="ignore"),
        ):
            for i0 in range(row_lo, row_hi, m_blk):
                i1 = min(i0 + m_blk, row_hi)
                mb = i1 - i0
                for j0 in range(0, k_len, k_blk):
                    j1 = min(j0 + k_blk, k_len)
                    kb = j1 - j0
                    sz = mb * kb

                    phi12 = fpool[0, :sz].reshape(mb, kb)
                    lam12 = fpool[1, :sz].reshape(mb, kb)
                    x_bar = fpool[2, :sz].reshape(mb, kb)
                    dx = fpool[3, :sz].reshape(mb, kb)
                    d2q_dx = fpool[4, :sz].reshape(mb, kb)
                    z_bar = fpool[5, :sz].reshape(mb, kb)
                    dz = fpool[6, :sz].reshape(mb, kb)
                    chi12 = fpool[7, :sz].reshape(mb, kb)
                    t5 = fpool[8, :sz].reshape(mb, kb)
                    t0 = fpool[9, :sz].reshape(mb, kb)
                    t1 = fpool[10, :sz].reshape(mb, kb)
                    t2 = fpool[11, :sz].reshape(mb, kb)
                    t3 = fpool[12, :sz].reshape(mb, kb)
                    t4 = fpool[13, :sz].reshape(mb, kb)

                    b0 = bpool[0, :sz].reshape(mb, kb)
                    b1 = bpool[1, :sz].reshape(mb, kb)
                    b3 = bpool[3, :sz].reshape(mb, kb)

                    la1_c = la1_s[i0:i1, None]
                    lo1_c = lo1_s[i0:i1, None]
                    y1_c = y1[i0:i1, None]
                    x1_c = x1[i0:i1, None]
                    c2_1c = c2_1[i0:i1, None]
                    s2_1c = s2_1[i0:i1, None]
                    ixc1_c = inv_xc1[i0:i1, None]
                    rnl1_c = rem_neg_lo1[i0:i1, None]

                    la2_r = la2_s[None, j0:j1]
                    lo2_r = lo2_s[None, j0:j1]
                    y2_r = y2[None, j0:j1]
                    x2_r = x2[None, j0:j1]
                    c2_2r = c2_2[None, j0:j1]
                    s2_2r = s2_2[None, j0:j1]
                    ixc2_r = inv_xc2[None, j0:j1]
                    rl2_r = rem_lo2[None, j0:j1]

                    np.subtract(la2_r, la1_c, out=phi12)
                    phi12 *= _DEG2RAD

                    np.add(rnl1_c, rl2_r, out=lam12)
                    np.subtract(lam12, rnl1_c, out=t3)
                    np.subtract(lam12, t3, out=t4)
                    np.subtract(rnl1_c, t4, out=t2)
                    np.subtract(rl2_r, t3, out=t4)
                    t2 += t4
                    if float(_um_min(lam12, None)) < -180.0 or float(_um_max(lam12, None)) > 180.0:
                        np.divide(lam12, 360.0, out=t0)
                        np.rint(t0, out=t0)
                        t0 *= 360.0
                        np.subtract(lam12, t0, out=t0)
                        np.add(t0, t2, out=lam12)
                        np.subtract(lam12, t0, out=t3)
                        np.subtract(lam12, t3, out=t4)
                        np.subtract(t0, t4, out=t1)
                        np.subtract(t2, t3, out=t4)
                        t1 += t4
                        t_cur = t1
                    else:
                        t_cur = t2
                    np.equal(lam12, 0.0, out=b0)
                    np.abs(lam12, out=t3)
                    np.equal(t3, 180.0, out=b1)
                    b0 |= b1
                    if bool(b0.any()):
                        diff_lo = np.broadcast_to(lo2_r - lo1_c, (mb, kb))
                        t_b = t_cur[b0]
                        lam12[b0] = np.copysign(lam12[b0], np.where(t_b != 0.0, -t_b, diff_lo[b0]))
                    lam12 += t_cur
                    lam12 *= _DEG2RAD

                    _dclenshaw_setup_from_cs_inplace(
                        y1_c,
                        x1_c,
                        y2_r,
                        x2_r,
                        c2_1c,
                        s2_1c,
                        c2_2r,
                        s2_2r,
                        phi12,
                        x_bar,
                        dx,
                        d2q_dx,
                        z_bar,
                        dz,
                        t0,
                        t1,
                        t2,
                        b0,
                    )
                    az_blk = out_azi[i0:i1, j0:j1]
                    _dclenshaw_eval6_inplace(
                        _C_CHI_PHI, x_bar, dx, d2q_dx, z_bar, dz, chi12, t3, t4, t5, az_blk, t0, t1
                    )
                    chi12 += 1.0
                    chi12 *= phi12

                    psi12 = x_bar
                    np.add(ixc1_c, ixc2_r, out=t0)
                    np.multiply(chi12, 0.5, out=t1)
                    np.tan(t1, out=t1)
                    t0 *= t1
                    np.arcsinh(t0, out=psi12)

                    has_same_pole = False
                    if has_pole1 and float(_um_min(x1_c, None)) == 0.0:
                        np.equal(x1_c, 0.0, out=b3)
                        np.equal(la1_c, la2_r, out=b0)
                        b3 &= b0
                        has_same_pole = bool(b3.any())
                        if has_same_pole:
                            psi12[b3] = 0.0

                    lam12 += 0.0
                    psi12 += 0.0
                    _atan2d_wrap360_inplace(lam12, psi12, az_blk, t0, t1, t2, t3, b0, b1)
                    np.equal(psi12, 0.0, out=b0)
                    if bool(b0.any()):
                        np.equal(lam12, 0.0, out=b1)
                        b1 &= b0
                        if has_same_pole:
                            b1 &= ~b3
                        if bool(b1.any()):
                            az_blk[b1] = 0.0

                    if not all_val1 or not all_val2:
                        v_blk = val1[i0:i1, None] & val2[None, j0:j1]
                        if not bool(v_blk.all()):
                            az_blk[~v_blk] = np.nan

    workers = _effective_rhumb_workers(threads, m_len * k_len)
    k_blk0 = min(k_len, _CHUNK_SIZE)
    m_blk0 = max(1, min(m_len, _CHUNK_SIZE // k_blk0))
    row_ranges = _tile_aligned_ranges(m_len, workers, m_blk0) if workers > 1 else []
    if len(row_ranges) > 1:

        def _eval_rows_task(bounds: tuple[int, int]) -> None:
            _eval_rows(bounds[0], bounds[1], _CHUNK_SIZE)

        run_in_pool(_eval_rows_task, row_ranges)
    else:
        _eval_rows(0, m_len, _CHUNK_SIZE)
    return out_azi


def rhumb_distance_numpy(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray:
    """Vectorized distance-only WGS84 rhumb kernel (`float64`/`float32`, hoisting, `out`)."""
    _check_rhumb_threads(threads)
    s1 = lat1.shape
    same_shape = s1 == lon1.shape == lat2.shape == lon2.shape
    out_shape = s1 if same_shape else np.broadcast_shapes(s1, lon1.shape, lat2.shape, lon2.shape)
    n = lat1.size if same_shape else math.prod(out_shape)
    out_arr: FloatArray | None = None
    if out is not None:
        out_arr = _validate_out1(out, out_shape)
        lat1, lon1, lat2, lon2 = _guard_alias4(lat1, lon1, lat2, lon2, (out_arr,))
    if n == 0:
        return out_arr if out_arr is not None else np.empty(out_shape, dtype=np.float64)

    # 1 -> K start-point fan-out hoisting
    if n > 1 and _is_constant_array(lat1) and _is_constant_array(lon1):
        la1_s = float(lat1.flat[0])
        lo1_s = float(lon1.flat[0])
        if not (abs(la1_s) <= 90.0 and math.isfinite(lo1_s)):
            if out_arr is not None:
                out_arr.fill(np.nan)
                return out_arr
            return np.full(out_shape, np.nan, dtype=np.float64)
        y1, x1 = _scalar_sincosd_lat(la1_s)
        c2_1 = (x1 - y1) * (x1 + y1)
        s2_1 = x1 * y1
        xc1 = _scalar_convert_aux_cos(_C_CHI_PHI, y1, x1)
        at_pole1 = x1 == 0.0
        inv_xc1 = 0.0 if at_pole1 else 1.0 / xc1
        rem_neg_lo1 = math.remainder(-lo1_s, 360.0)
        r_par1 = WGS84_A * x1 / math.sqrt(1.0 - WGS84_E2 * y1 * y1)
        ba2 = lat2 if lat2.shape == out_shape else np.broadcast_to(lat2, out_shape)
        bo2 = lon2 if lon2.shape == out_shape else np.broadcast_to(lon2, out_shape)
        out_s12 = out_arr.reshape(-1) if out_arr is not None else np.empty(n, dtype=np.float64)
        src_la2, dir_la2, is1d_la2 = _prepare_1d_source(ba2)
        src_lo2, dir_lo2, is1d_lo2 = _prepare_1d_source(bo2)
        workers = _effective_rhumb_workers(threads, n)
        ranges = _tile_aligned_ranges(n, workers, _CHUNK_SIZE) if workers > 1 else []
        if len(ranges) > 1:

            def _d1tok_slice(bounds: tuple[int, int]) -> None:
                lo, hi = bounds
                ch = min(hi - lo, _CHUNK_SIZE)
                with (
                    _checkout_workspace(18, 4, ch) as (fpool, bpool),
                    np.errstate(invalid="ignore", divide="ignore", over="ignore"),
                ):
                    for start in range(lo, hi, _CHUNK_SIZE):
                        stop = min(start + _CHUNK_SIZE, hi)
                        c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[16])
                        c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[17])
                        _rhumb_distance_1tok_chunk(
                            la1_s,
                            lo1_s,
                            rem_neg_lo1,
                            y1,
                            x1,
                            c2_1,
                            s2_1,
                            inv_xc1,
                            r_par1,
                            at_pole1,
                            c_la2,
                            c_lo2,
                            out_s12[start:stop],
                            fpool,
                            bpool,
                        )

            run_in_pool(_d1tok_slice, ranges)
        else:
            width = min(n, _CHUNK_SIZE)
            with (
                _checkout_workspace(18, 4, width) as (fpool, bpool),
                np.errstate(invalid="ignore", divide="ignore", over="ignore"),
            ):
                for start in range(0, n, _CHUNK_SIZE):
                    stop = min(start + _CHUNK_SIZE, n)
                    c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[16])
                    c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[17])
                    _rhumb_distance_1tok_chunk(
                        la1_s,
                        lo1_s,
                        rem_neg_lo1,
                        y1,
                        x1,
                        c2_1,
                        s2_1,
                        inv_xc1,
                        r_par1,
                        at_pole1,
                        c_la2,
                        c_lo2,
                        out_s12[start:stop],
                        fpool,
                        bpool,
                    )
        return out_arr if out_arr is not None else out_s12.reshape(out_shape)

    # K -> 1 destination-point fan-in hoisting
    if n > 1 and _is_constant_array(lat2) and _is_constant_array(lon2):
        la2_s = float(lat2.flat[0])
        lo2_s = float(lon2.flat[0])
        if not (abs(la2_s) <= 90.0 and math.isfinite(lo2_s)):
            if out_arr is not None:
                out_arr.fill(np.nan)
                return out_arr
            return np.full(out_shape, np.nan, dtype=np.float64)
        y2, x2 = _scalar_sincosd_lat(la2_s)
        c2_2 = (x2 - y2) * (x2 + y2)
        s2_2 = x2 * y2
        xc2 = _scalar_convert_aux_cos(_C_CHI_PHI, y2, x2)
        at_pole2 = x2 == 0.0
        inv_xc2 = 0.0 if at_pole2 else 1.0 / xc2
        rem_lo2 = math.remainder(lo2_s, 360.0)
        r_par2 = WGS84_A * x2 / math.sqrt(1.0 - WGS84_E2 * y2 * y2)
        ba1 = lat1 if lat1.shape == out_shape else np.broadcast_to(lat1, out_shape)
        bo1 = lon1 if lon1.shape == out_shape else np.broadcast_to(lon1, out_shape)
        out_s12 = out_arr.reshape(-1) if out_arr is not None else np.empty(n, dtype=np.float64)
        src_la1, dir_la1, is1d_la1 = _prepare_1d_source(ba1)
        src_lo1, dir_lo1, is1d_lo1 = _prepare_1d_source(bo1)
        workers = _effective_rhumb_workers(threads, n)
        ranges = _tile_aligned_ranges(n, workers, _CHUNK_SIZE) if workers > 1 else []
        if len(ranges) > 1:

            def _dkto1_slice(bounds: tuple[int, int]) -> None:
                lo, hi = bounds
                ch = min(hi - lo, _CHUNK_SIZE)
                with (
                    _checkout_workspace(18, 4, ch) as (fpool, bpool),
                    np.errstate(invalid="ignore", divide="ignore", over="ignore"),
                ):
                    for start in range(lo, hi, _CHUNK_SIZE):
                        stop = min(start + _CHUNK_SIZE, hi)
                        c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[16])
                        c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[17])
                        _rhumb_distance_kto1_chunk(
                            c_la1,
                            c_lo1,
                            la2_s,
                            lo2_s,
                            rem_lo2,
                            y2,
                            x2,
                            c2_2,
                            s2_2,
                            inv_xc2,
                            r_par2,
                            at_pole2,
                            out_s12[start:stop],
                            fpool,
                            bpool,
                        )

            run_in_pool(_dkto1_slice, ranges)
        else:
            width = min(n, _CHUNK_SIZE)
            with (
                _checkout_workspace(18, 4, width) as (fpool, bpool),
                np.errstate(invalid="ignore", divide="ignore", over="ignore"),
            ):
                for start in range(0, n, _CHUNK_SIZE):
                    stop = min(start + _CHUNK_SIZE, n)
                    c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[16])
                    c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[17])
                    _rhumb_distance_kto1_chunk(
                        c_la1,
                        c_lo1,
                        la2_s,
                        lo2_s,
                        rem_lo2,
                        y2,
                        x2,
                        c2_2,
                        s2_2,
                        inv_xc2,
                        r_par2,
                        at_pole2,
                        out_s12[start:stop],
                        fpool,
                        bpool,
                    )
        return out_arr if out_arr is not None else out_s12.reshape(out_shape)

    # 2-D pairwise distance matrices: (M, 1) x (1, K) (`ij`) and (1, K) x (M, 1) (`xy`)
    if len(out_shape) == 2 and out_shape[0] >= 2 and out_shape[1] >= 2:
        m_dim, k_dim = out_shape
        la1_1d = _extract_axis0_1d(lat1, m_dim)
        lo1_1d = _extract_axis0_1d(lon1, m_dim)
        la2_1d = _extract_axis1_1d(lat2, k_dim)
        lo2_1d = _extract_axis1_1d(lon2, k_dim)
        if la1_1d is not None and lo1_1d is not None and la2_1d is not None and lo2_1d is not None:
            return _rhumb_distance_mxk_numpy(
                la1_1d, lo1_1d, la2_1d, lo2_1d, out_s12=out_arr, threads=threads
            )

        la1_k = _extract_axis1_1d(lat1, k_dim)
        lo1_k = _extract_axis1_1d(lon1, k_dim)
        la2_m = _extract_axis0_1d(lat2, m_dim)
        lo2_m = _extract_axis0_1d(lon2, m_dim)
        if la1_k is not None and lo1_k is not None and la2_m is not None and lo2_m is not None:
            s_km = _rhumb_distance_mxk_numpy(la1_k, lo1_k, la2_m, lo2_m, threads=threads)
            if out_arr is not None:
                out_arr[:] = s_km.T
                return out_arr
            return np.ascontiguousarray(s_km.T)

    # Batched N-D pairwise matrices: (..., M, 1) x (..., 1, K) and (..., 1, K) x (..., M, 1)
    if len(out_shape) >= 3 and out_shape[-2] >= 2 and out_shape[-1] >= 2:
        b_shape = out_shape[:-2]
        b_len = math.prod(b_shape)
        m_dim, k_dim = out_shape[-2], out_shape[-1]
        la1_bm = _extract_batch_axis_m(lat1, b_shape, b_len, m_dim)
        lo1_bm = _extract_batch_axis_m(lon1, b_shape, b_len, m_dim)
        la2_bk = _extract_batch_axis_k(lat2, b_shape, b_len, k_dim)
        lo2_bk = _extract_batch_axis_k(lon2, b_shape, b_len, k_dim)
        if la1_bm is not None and lo1_bm is not None and la2_bk is not None and lo2_bk is not None:
            out_s_3d: FloatArray = (
                out_arr.reshape((b_len, m_dim, k_dim))
                if out_arr is not None
                else np.empty((b_len, m_dim, k_dim), dtype=np.float64)
            )
            for b in range(b_len):
                _rhumb_distance_mxk_numpy(
                    la1_bm[b], lo1_bm[b], la2_bk[b], lo2_bk[b], out_s12=out_s_3d[b], threads=threads
                )
            return out_arr if out_arr is not None else out_s_3d.reshape(out_shape)

        la1_bk = _extract_batch_axis_k(lat1, b_shape, b_len, k_dim)
        lo1_bk = _extract_batch_axis_k(lon1, b_shape, b_len, k_dim)
        la2_bm = _extract_batch_axis_m(lat2, b_shape, b_len, m_dim)
        lo2_bm = _extract_batch_axis_m(lon2, b_shape, b_len, m_dim)
        if la1_bk is not None and lo1_bk is not None and la2_bm is not None and lo2_bm is not None:
            out_s_3d = (
                out_arr.reshape((b_len, m_dim, k_dim))
                if out_arr is not None
                else np.empty((b_len, m_dim, k_dim), dtype=np.float64)
            )
            for b in range(b_len):
                s_km = _rhumb_distance_mxk_numpy(
                    la1_bk[b], lo1_bk[b], la2_bm[b], lo2_bm[b], threads=threads
                )
                out_s_3d[b] = s_km.T
            return out_arr if out_arr is not None else out_s_3d.reshape(out_shape)

    if same_shape:
        ba1, bo1, ba2, bo2 = lat1, lon1, lat2, lon2
    else:
        ba1, bo1, ba2, bo2 = np.broadcast_arrays(lat1, lon1, lat2, lon2)

    out_s12 = out_arr.reshape(-1) if out_arr is not None else np.empty(n, dtype=np.float64)
    src_la1, dir_la1, is1d_la1 = _prepare_1d_source(ba1)
    src_lo1, dir_lo1, is1d_lo1 = _prepare_1d_source(bo1)
    src_la2, dir_la2, is1d_la2 = _prepare_1d_source(ba2)
    src_lo2, dir_lo2, is1d_lo2 = _prepare_1d_source(bo2)

    workers = _effective_rhumb_workers(threads, n)
    ranges = _tile_aligned_ranges(n, workers, _CHUNK_SIZE) if workers > 1 else []
    if len(ranges) > 1:

        def _dist_slice(bounds: tuple[int, int]) -> None:
            lo, hi = bounds
            ch = min(hi - lo, _CHUNK_SIZE)
            with (
                _checkout_workspace(23, 4, ch) as (fpool, bpool),
                np.errstate(invalid="ignore", divide="ignore", over="ignore"),
            ):
                for start in range(lo, hi, _CHUNK_SIZE):
                    stop = min(start + _CHUNK_SIZE, hi)
                    c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[18])
                    c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[19])
                    c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[20])
                    c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[21])
                    _rhumb_distance_chunk(
                        c_la1, c_lo1, c_la2, c_lo2, out_s12[start:stop], fpool, bpool
                    )

        run_in_pool(_dist_slice, ranges)
    else:
        width = min(n, _CHUNK_SIZE)
        with (
            _checkout_workspace(23, 4, width) as (fpool, bpool),
            np.errstate(invalid="ignore", divide="ignore", over="ignore"),
        ):
            for start in range(0, n, _CHUNK_SIZE):
                stop = min(start + _CHUNK_SIZE, n)
                c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[18])
                c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[19])
                c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[20])
                c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[21])
                _rhumb_distance_chunk(c_la1, c_lo1, c_la2, c_lo2, out_s12[start:stop], fpool, bpool)

    return out_arr if out_arr is not None else out_s12.reshape(out_shape)


def rhumb_azimuth_numpy(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray:
    """Vectorized azimuth-only WGS84 rhumb kernel (`float64`/`float32`, hoisting, `out`)."""
    _check_rhumb_threads(threads)
    s1 = lat1.shape
    same_shape = s1 == lon1.shape == lat2.shape == lon2.shape
    out_shape = s1 if same_shape else np.broadcast_shapes(s1, lon1.shape, lat2.shape, lon2.shape)
    n = lat1.size if same_shape else math.prod(out_shape)
    out_arr: FloatArray | None = None
    if out is not None:
        out_arr = _validate_out1(out, out_shape)
        lat1, lon1, lat2, lon2 = _guard_alias4(lat1, lon1, lat2, lon2, (out_arr,))
    if n == 0:
        return out_arr if out_arr is not None else np.empty(out_shape, dtype=np.float64)

    # 1 -> K start-point fan-out hoisting
    if n > 1 and _is_constant_array(lat1) and _is_constant_array(lon1):
        la1_s = float(lat1.flat[0])
        lo1_s = float(lon1.flat[0])
        if not (abs(la1_s) <= 90.0 and math.isfinite(lo1_s)):
            if out_arr is not None:
                out_arr.fill(np.nan)
                return out_arr
            return np.full(out_shape, np.nan, dtype=np.float64)
        y1, x1 = _scalar_sincosd_lat(la1_s)
        c2_1 = (x1 - y1) * (x1 + y1)
        s2_1 = x1 * y1
        xc1 = _scalar_convert_aux_cos(_C_CHI_PHI, y1, x1)
        at_pole1 = x1 == 0.0
        inv_xc1 = 0.0 if at_pole1 else 1.0 / xc1
        rem_neg_lo1 = math.remainder(-lo1_s, 360.0)
        ba2 = lat2 if lat2.shape == out_shape else np.broadcast_to(lat2, out_shape)
        bo2 = lon2 if lon2.shape == out_shape else np.broadcast_to(lon2, out_shape)
        out_azi = out_arr.reshape(-1) if out_arr is not None else np.empty(n, dtype=np.float64)
        src_la2, dir_la2, is1d_la2 = _prepare_1d_source(ba2)
        src_lo2, dir_lo2, is1d_lo2 = _prepare_1d_source(bo2)
        width = min(n, _CHUNK_SIZE)
        with (
            _checkout_workspace(18, 4, width) as (fpool, bpool),
            np.errstate(invalid="ignore", divide="ignore", over="ignore"),
        ):
            for start in range(0, n, _CHUNK_SIZE):
                stop = min(start + _CHUNK_SIZE, n)
                c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[16])
                c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[17])
                _rhumb_azimuth_1tok_chunk(
                    la1_s,
                    lo1_s,
                    rem_neg_lo1,
                    y1,
                    x1,
                    c2_1,
                    s2_1,
                    inv_xc1,
                    at_pole1,
                    c_la2,
                    c_lo2,
                    out_azi[start:stop],
                    fpool,
                    bpool,
                )
        return out_arr if out_arr is not None else out_azi.reshape(out_shape)

    # K -> 1 destination-point fan-in hoisting
    if n > 1 and _is_constant_array(lat2) and _is_constant_array(lon2):
        la2_s = float(lat2.flat[0])
        lo2_s = float(lon2.flat[0])
        if not (abs(la2_s) <= 90.0 and math.isfinite(lo2_s)):
            if out_arr is not None:
                out_arr.fill(np.nan)
                return out_arr
            return np.full(out_shape, np.nan, dtype=np.float64)
        y2, x2 = _scalar_sincosd_lat(la2_s)
        c2_2 = (x2 - y2) * (x2 + y2)
        s2_2 = x2 * y2
        xc2 = _scalar_convert_aux_cos(_C_CHI_PHI, y2, x2)
        at_pole2 = x2 == 0.0
        inv_xc2 = 0.0 if at_pole2 else 1.0 / xc2
        rem_lo2 = math.remainder(lo2_s, 360.0)
        ba1 = lat1 if lat1.shape == out_shape else np.broadcast_to(lat1, out_shape)
        bo1 = lon1 if lon1.shape == out_shape else np.broadcast_to(lon1, out_shape)
        out_azi = out_arr.reshape(-1) if out_arr is not None else np.empty(n, dtype=np.float64)
        src_la1, dir_la1, is1d_la1 = _prepare_1d_source(ba1)
        src_lo1, dir_lo1, is1d_lo1 = _prepare_1d_source(bo1)
        width = min(n, _CHUNK_SIZE)
        with (
            _checkout_workspace(18, 4, width) as (fpool, bpool),
            np.errstate(invalid="ignore", divide="ignore", over="ignore"),
        ):
            for start in range(0, n, _CHUNK_SIZE):
                stop = min(start + _CHUNK_SIZE, n)
                c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[16])
                c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[17])
                _rhumb_azimuth_kto1_chunk(
                    c_la1,
                    c_lo1,
                    la2_s,
                    lo2_s,
                    rem_lo2,
                    y2,
                    x2,
                    c2_2,
                    s2_2,
                    inv_xc2,
                    at_pole2,
                    out_azi[start:stop],
                    fpool,
                    bpool,
                )
        return out_arr if out_arr is not None else out_azi.reshape(out_shape)

    # 2-D pairwise matrices: (M, 1) x (1, K) (`ij`) and (1, K) x (M, 1) (`xy`)
    if len(out_shape) == 2 and out_shape[0] >= 2 and out_shape[1] >= 2:
        m_dim, k_dim = out_shape
        la1_1d = _extract_axis0_1d(lat1, m_dim)
        lo1_1d = _extract_axis0_1d(lon1, m_dim)
        la2_1d = _extract_axis1_1d(lat2, k_dim)
        lo2_1d = _extract_axis1_1d(lon2, k_dim)
        if la1_1d is not None and lo1_1d is not None and la2_1d is not None and lo2_1d is not None:
            return _rhumb_azimuth_mxk_numpy(
                la1_1d, lo1_1d, la2_1d, lo2_1d, out_azi=out_arr, threads=threads
            )

        la1_k = _extract_axis1_1d(lat1, k_dim)
        lo1_k = _extract_axis1_1d(lon1, k_dim)
        la2_m = _extract_axis0_1d(lat2, m_dim)
        lo2_m = _extract_axis0_1d(lon2, m_dim)
        if la1_k is not None and lo1_k is not None and la2_m is not None and lo2_m is not None:
            az_km = _rhumb_azimuth_mxk_numpy(la1_k, lo1_k, la2_m, lo2_m, threads=threads)
            if out_arr is not None:
                out_arr[:] = az_km.T
                return out_arr
            return np.ascontiguousarray(az_km.T)

    # Batched N-D pairwise matrices
    if len(out_shape) >= 3 and out_shape[-2] >= 2 and out_shape[-1] >= 2:
        b_shape = out_shape[:-2]
        b_len = math.prod(b_shape)
        m_dim, k_dim = out_shape[-2], out_shape[-1]
        la1_bm = _extract_batch_axis_m(lat1, b_shape, b_len, m_dim)
        lo1_bm = _extract_batch_axis_m(lon1, b_shape, b_len, m_dim)
        la2_bk = _extract_batch_axis_k(lat2, b_shape, b_len, k_dim)
        lo2_bk = _extract_batch_axis_k(lon2, b_shape, b_len, k_dim)
        if la1_bm is not None and lo1_bm is not None and la2_bk is not None and lo2_bk is not None:
            out_az_3d: FloatArray = (
                out_arr.reshape((b_len, m_dim, k_dim))
                if out_arr is not None
                else np.empty((b_len, m_dim, k_dim), dtype=np.float64)
            )
            for b in range(b_len):
                _rhumb_azimuth_mxk_numpy(
                    la1_bm[b],
                    lo1_bm[b],
                    la2_bk[b],
                    lo2_bk[b],
                    out_azi=out_az_3d[b],
                    threads=threads,
                )
            return out_arr if out_arr is not None else out_az_3d.reshape(out_shape)

        la1_bk = _extract_batch_axis_k(lat1, b_shape, b_len, k_dim)
        lo1_bk = _extract_batch_axis_k(lon1, b_shape, b_len, k_dim)
        la2_bm = _extract_batch_axis_m(lat2, b_shape, b_len, m_dim)
        lo2_bm = _extract_batch_axis_m(lon2, b_shape, b_len, m_dim)
        if la1_bk is not None and lo1_bk is not None and la2_bm is not None and lo2_bm is not None:
            out_az_3d = (
                out_arr.reshape((b_len, m_dim, k_dim))
                if out_arr is not None
                else np.empty((b_len, m_dim, k_dim), dtype=np.float64)
            )
            for b in range(b_len):
                az_km = _rhumb_azimuth_mxk_numpy(
                    la1_bk[b], lo1_bk[b], la2_bm[b], lo2_bm[b], threads=threads
                )
                out_az_3d[b] = az_km.T
            return out_arr if out_arr is not None else out_az_3d.reshape(out_shape)

    if same_shape:
        ba1, bo1, ba2, bo2 = lat1, lon1, lat2, lon2
    else:
        ba1, bo1, ba2, bo2 = np.broadcast_arrays(lat1, lon1, lat2, lon2)

    out_azi = out_arr.reshape(-1) if out_arr is not None else np.empty(n, dtype=np.float64)
    src_la1, dir_la1, is1d_la1 = _prepare_1d_source(ba1)
    src_lo1, dir_lo1, is1d_lo1 = _prepare_1d_source(bo1)
    src_la2, dir_la2, is1d_la2 = _prepare_1d_source(ba2)
    src_lo2, dir_lo2, is1d_lo2 = _prepare_1d_source(bo2)

    workers = _effective_rhumb_workers(threads, n)
    ranges = _tile_aligned_ranges(n, workers, _CHUNK_SIZE) if workers > 1 else []
    if len(ranges) > 1:

        def _azi_slice(bounds: tuple[int, int]) -> None:
            lo, hi = bounds
            ch = min(hi - lo, _CHUNK_SIZE)
            with (
                _checkout_workspace(23, 4, ch) as (fpool, bpool),
                np.errstate(invalid="ignore", divide="ignore", over="ignore"),
            ):
                for start in range(lo, hi, _CHUNK_SIZE):
                    stop = min(start + _CHUNK_SIZE, hi)
                    c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[18])
                    c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[19])
                    c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[20])
                    c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[21])
                    _rhumb_azimuth_chunk(
                        c_la1, c_lo1, c_la2, c_lo2, out_azi[start:stop], fpool, bpool
                    )

        run_in_pool(_azi_slice, ranges)
    else:
        width = min(n, _CHUNK_SIZE)
        with (
            _checkout_workspace(23, 4, width) as (fpool, bpool),
            np.errstate(invalid="ignore", divide="ignore", over="ignore"),
        ):
            for start in range(0, n, _CHUNK_SIZE):
                stop = min(start + _CHUNK_SIZE, n)
                c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[18])
                c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[19])
                c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[20])
                c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[21])
                _rhumb_azimuth_chunk(c_la1, c_lo1, c_la2, c_lo2, out_azi[start:stop], fpool, bpool)

    return out_arr if out_arr is not None else out_azi.reshape(out_shape)


def rhumb_cdist_numpy(
    pts1: FloatArray,
    pts2: FloatArray,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray:
    """Pairwise `(M, N)` WGS84 rhumb distance matrix in pure NumPy."""
    _check_rhumb_threads(threads)
    m, n = pts1.shape[0], pts2.shape[0]
    out_arr: FloatArray | None = None
    if out is not None:
        out_arr = _validate_out1(out, (m, n))
        if np.may_share_memory(pts1, out_arr):
            pts1 = np.array(pts1, dtype=np.float64, order="C", copy=True)
        if np.may_share_memory(pts2, out_arr):
            pts2 = np.array(pts2, dtype=np.float64, order="C", copy=True)
    if m == 0 or n == 0:
        return out_arr if out_arr is not None else np.empty((m, n), dtype=np.float64)
    return _rhumb_distance_mxk_numpy(
        pts1[:, 0], pts1[:, 1], pts2[:, 0], pts2[:, 1], out_s12=out_arr, threads=threads
    )


def rhumb_pdist_numpy(
    pts: FloatArray,
    *,
    condensed: bool = False,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray:
    """Symmetric upper-triangle WGS84 rhumb pairwise distances in pure NumPy."""
    _check_rhumb_threads(threads)
    m = pts.shape[0]
    k_pairs = (m * (m - 1)) // 2
    expected_shape: tuple[int, ...] = (k_pairs,) if condensed else (m, m)
    out_arr: FloatArray | None = None
    if out is not None:
        out_arr = _validate_out1(out, expected_shape)
        if np.may_share_memory(pts, out_arr):
            pts = np.array(pts, dtype=np.float64, order="C", copy=True)

    if condensed:
        cond = out_arr if out_arr is not None else np.empty(k_pairs, dtype=np.float64)
        if k_pairs == 0:
            return cond
        mat_out: FloatArray | None = None
    else:
        mat_out = out_arr if out_arr is not None else np.empty((m, m), dtype=np.float64)
        if m == 0:
            return mat_out
        cond = np.empty(0, dtype=np.float64)

    val, all_val, la_s, lo_s, y, x, c2, s2, inv_xc, rem_neg_lo, rem_lo, r_par, has_pole = (
        _precompute_rhumb_vertices_numpy(pts[:, 0], pts[:, 1])
    )
    if mat_out is not None:
        np.fill_diagonal(mat_out, np.where(val, 0.0, np.nan))
        if k_pairs == 0:
            return mat_out

    def _eval_row(
        i: int,
        fpool: FloatArray,
        bpool: _BoolArray,
    ) -> None:
        k = m - 1 - i
        if k <= 0:
            return
        j0 = i + 1
        out_row = (
            cond[i * m - (i * (i + 1)) // 2 : i * m - (i * (i + 1)) // 2 + k]
            if condensed
            else mat_out[i, j0:]  # type: ignore[index]
        )
        if not val[i]:
            out_row.fill(np.nan)
            if not condensed and mat_out is not None:
                mat_out[j0:, i] = np.nan
            return

        la1_i = float(la_s[i])
        lo1_i = float(lo_s[i])
        y1_i = float(y[i])
        x1_i = float(x[i])
        c2_1i = float(c2[i])
        s2_1i = float(s2[i])
        ixc1_i = float(inv_xc[i])
        rnl1_i = float(rem_neg_lo[i])
        rp1_i = float(r_par[i])
        at_p1 = x1_i == 0.0

        for off in range(0, k, _CHUNK_SIZE):
            c_stop = min(off + _CHUNK_SIZE, k)
            kb = c_stop - off
            ja = j0 + off
            jb = j0 + c_stop

            phi12 = fpool[0, :kb]
            lam12 = fpool[1, :kb]
            x_bar = fpool[2, :kb]
            dx = fpool[3, :kb]
            d2q_dx = fpool[4, :kb]
            z_bar = fpool[5, :kb]
            dz = fpool[6, :kb]
            chi12 = fpool[7, :kb]
            mu12 = fpool[8, :kb]
            t0 = fpool[9, :kb]
            t1 = fpool[10, :kb]
            t2 = fpool[11, :kb]
            t3 = fpool[12, :kb]
            t4 = fpool[13, :kb]
            t5 = fpool[14, :kb]
            b0 = bpool[0, :kb]
            b1 = bpool[1, :kb]
            b3 = bpool[3, :kb]

            la2_r = la_s[ja:jb]
            lo2_r = lo_s[ja:jb]
            y2_r = y[ja:jb]
            x2_r = x[ja:jb]
            c2_2r = c2[ja:jb]
            s2_2r = s2[ja:jb]
            ixc2_r = inv_xc[ja:jb]
            rl2_r = rem_lo[ja:jb]
            s_blk = out_row[off:c_stop]

            np.subtract(la2_r, la1_i, out=phi12)
            phi12 *= _DEG2RAD

            np.add(rnl1_i, rl2_r, out=lam12)
            np.subtract(lam12, rnl1_i, out=t3)
            np.subtract(lam12, t3, out=t4)
            np.subtract(rnl1_i, t4, out=t2)
            np.subtract(rl2_r, t3, out=t4)
            t2 += t4
            if float(_um_min(lam12)) < -180.0 or float(_um_max(lam12)) > 180.0:
                np.divide(lam12, 360.0, out=t0)
                np.rint(t0, out=t0)
                t0 *= 360.0
                np.subtract(lam12, t0, out=t0)
                np.add(t0, t2, out=lam12)
                np.subtract(lam12, t0, out=t3)
                np.subtract(lam12, t3, out=t4)
                np.subtract(t0, t4, out=t1)
                np.subtract(t2, t3, out=t4)
                t1 += t4
                t_cur = t1
            else:
                t_cur = t2
            np.equal(lam12, 0.0, out=b0)
            np.abs(lam12, out=t3)
            np.equal(t3, 180.0, out=b1)
            b0 |= b1
            if bool(b0.any()):
                diff_lo = lo2_r - lo1_i
                t_b = t_cur[b0]
                lam12[b0] = np.copysign(lam12[b0], np.where(t_b != 0.0, -t_b, diff_lo[b0]))
            lam12 += t_cur
            lam12 *= _DEG2RAD

            _dclenshaw_setup_from_cs_inplace(
                y1_i,
                x1_i,
                y2_r,
                x2_r,
                c2_1i,
                s2_1i,
                c2_2r,
                s2_2r,
                phi12,
                x_bar,
                dx,
                d2q_dx,
                z_bar,
                dz,
                t0,
                t1,
                t2,
                b0,
            )
            _dclenshaw_eval6_inplace(
                _C_CHI_PHI, x_bar, dx, d2q_dx, z_bar, dz, chi12, t3, t4, mu12, t5, t0, t1
            )
            chi12 += 1.0
            chi12 *= phi12
            _dclenshaw_eval6_inplace(
                _C_MU_PHI, x_bar, dx, d2q_dx, z_bar, dz, mu12, t3, t4, s_blk, t5, t0, t1
            )
            mu12 += 1.0
            mu12 *= phi12

            psi12 = x_bar
            if at_p1:
                np.copysign(np.inf, phi12, out=psi12)
                np.equal(la2_r, la1_i, out=b3)
                has_same_pole = bool(b3.any())
                if has_same_pole:
                    psi12[b3] = 0.0
            else:
                np.add(ixc1_i, ixc2_r, out=t0)
                np.multiply(chi12, 0.5, out=t1)
                np.tan(t1, out=t1)
                t0 *= t1
                np.arcsinh(t0, out=psi12)
                has_same_pole = False

            np.equal(psi12, 0.0, out=b0)
            has_zero_psi = bool(b0.any())
            np.abs(phi12, out=t0)
            has_zonal = (float(_um_min(t0)) < 1e-100) or has_zero_psi or has_same_pole
            has_polar = (
                at_p1
                or (has_pole and math.isinf(float(_um_max(psi12))))
                or (has_pole and math.isinf(float(_um_min(psi12))))
            )
            if not has_zonal and not has_polar:
                np.multiply(lam12, lam12, out=s_blk)
                np.multiply(psi12, psi12, out=t0)
                s_blk += t0
                np.sqrt(s_blk, out=s_blk)
                s_blk *= WGS84_RQ
                np.divide(mu12, psi12, out=t0)
                np.abs(t0, out=t0)
                s_blk *= t0
                s_blk += 0.0
            else:
                zonal = (t0 < 1e-100) | b0
                if has_same_pole:
                    zonal |= b3
                polar = np.isinf(psi12)
                safe_psi = np.where(zonal | polar, 1.0, psi12)
                np.hypot(lam12, safe_psi, out=s_blk)
                s_blk *= WGS84_RQ
                np.divide(mu12, safe_psi, out=t1)
                np.abs(t1, out=t1)
                s_blk *= t1
                if has_zonal:
                    s_blk[zonal] = rp1_i * np.abs(lam12[zonal])
                if has_polar:
                    s_blk[polar] = WGS84_RQ * np.abs(mu12[polar])
                s_blk += 0.0

            if not all_val:
                v2_r = val[ja:jb]
                if not bool(v2_r.all()):
                    s_blk[~v2_r] = np.nan

        if not condensed and mat_out is not None:
            mat_out[j0:, i] = out_row

    # Load-balanced row pairs `(idx, m - 1 - idx)` + explicit odd-`m` middle row `m // 2`
    n_pairs = m // 2
    workers = _effective_rhumb_workers(threads, k_pairs)
    if workers > 1 and n_pairs >= workers:

        def _row_pair_worker(spec: tuple[int, int, bool]) -> None:
            p_lo, p_hi, do_mid = spec
            w = min(m, _CHUNK_SIZE)
            with (
                _checkout_workspace(15, 4, w) as (fpool, bpool),
                np.errstate(invalid="ignore", divide="ignore", over="ignore"),
            ):
                for idx in range(p_lo, p_hi):
                    _eval_row(idx, fpool, bpool)
                    _eval_row(m - 1 - idx, fpool, bpool)
                if do_mid:
                    _eval_row(n_pairs, fpool, bpool)

        tasks = [
            (
                (w_i * n_pairs) // workers,
                ((w_i + 1) * n_pairs) // workers,
                (w_i == 0 and (m & 1) == 1),
            )
            for w_i in range(workers)
        ]
        run_in_pool(_row_pair_worker, tasks)
    else:
        w = min(m, _CHUNK_SIZE)
        with (
            _checkout_workspace(15, 4, w) as (fpool, bpool),
            np.errstate(invalid="ignore", divide="ignore", over="ignore"),
        ):
            for i in range(m - 1):
                _eval_row(i, fpool, bpool)

    return cond if condensed else mat_out  # type: ignore[return-value]


def rhumb_leg_lengths_numpy(lats: NDArray[Any], lons: NDArray[Any]) -> FloatArray:
    """Vertex-hoisted pure-NumPy polyline leg lengths (shape `(max(0, M - 1),)`)."""
    if lats.ndim != 1 or lons.ndim != 1 or lats.shape[0] != lons.shape[0]:
        raise ValueError(
            f"lats and lons must be 1-D arrays of equal length, got {lats.shape} and {lons.shape}."
        )
    m = lats.shape[0]
    if m <= 1:
        return np.empty(0, dtype=np.float64)

    n_legs = m - 1
    out_s12: FloatArray = np.empty(n_legs, dtype=np.float64)
    # Vertex tile has up to tile_legs + 1 vertices <= _CHUNK_SIZE so pool stays bounded
    tile_legs = _CHUNK_SIZE - 1
    width = min(m, _CHUNK_SIZE)
    src_la, dir_la, is1d_la = _prepare_1d_source(lats)
    src_lo, dir_lo, is1d_lo = _prepare_1d_source(lons)

    with (
        _checkout_workspace(23, 4, width) as (fpool, bpool),
        np.errstate(invalid="ignore", divide="ignore", over="ignore"),
    ):
        for start in range(0, n_legs, tile_legs):
            stop = min(start + tile_legs, n_legs)
            k = stop - start
            nv = k + 1

            la_v = _stage_chunk_f64(src_la, dir_la, is1d_la, start, stop + 1, fpool[20])
            lo_v = _stage_chunk_f64(src_lo, dir_lo, is1d_lo, start, stop + 1, fpool[21])

            abs_la = fpool[0, :nv]
            y_v = fpool[1, :nv]
            x_v = fpool[2, :nv]
            c2_v = fpool[3, :nv]
            s2_v = fpool[4, :nv]
            xc_v = fpool[5, :nv]
            inv_xc_v = fpool[6, :nv]
            t0_v = fpool[15, :nv]
            t1_v = fpool[16, :nv]
            t2_v = fpool[17, :nv]
            b0_v = bpool[0, :nv]
            valid_v = bpool[2, :nv]

            np.abs(la_v, out=abs_la)
            lo_min = float(_um_min(lo_v))
            lo_max = float(_um_max(lo_v))
            all_v = (
                float(_um_max(abs_la)) <= 90.0 and math.isfinite(lo_min) and math.isfinite(lo_max)
            )
            if all_v:
                la_s, lo_s = la_v, lo_v
                lo_in180 = lo_min >= -180.0 and lo_max <= 180.0
                lo_in1e12 = lo_min >= -1e12 and lo_max <= 1e12
            else:
                np.less_equal(abs_la, 90.0, out=valid_v)
                np.subtract(lo_v, lo_v, out=t0_v)
                np.equal(t0_v, 0.0, out=b0_v)
                valid_v &= b0_v
                la_s = np.where(valid_v, la_v, 0.0)
                lo_s = np.where(valid_v, lo_v, 0.0)
                np.abs(la_s, out=abs_la)
                lo_in180 = False
                lo_in1e12 = float(_um_min(lo_s)) >= -1e12 and float(_um_max(lo_s)) <= 1e12

            # Compute per-vertex trig & C_CHI_PHI once per vertex (2x fewer than naive pairs)
            _sincosd_lat_inplace(la_s, abs_la, y_v, x_v, t0_v, t1_v, b0_v)
            np.subtract(x_v, y_v, out=c2_v)
            np.add(x_v, y_v, out=t0_v)
            c2_v *= t0_v
            np.multiply(x_v, y_v, out=s2_v)
            _convert_aux_cos_from_cs_inplace(
                _C_CHI_PHI, y_v, x_v, c2_v, s2_v, xc_v, t0_v, t1_v, t2_v, fpool[18, :nv]
            )
            np.reciprocal(xc_v, out=inv_xc_v)

            # Adjacent leg views (length k)
            la1, la2 = la_s[:-1], la_s[1:]
            lo1, lo2 = lo_s[:-1], lo_s[1:]
            y1, y2 = y_v[:-1], y_v[1:]
            x1, x2 = x_v[:-1], x_v[1:]
            c2_1, c2_2 = c2_v[:-1], c2_v[1:]
            s2_1, s2_2 = s2_v[:-1], s2_v[1:]
            ixc1, ixc2 = inv_xc_v[:-1], inv_xc_v[1:]

            phi12 = fpool[7, :k]
            lam12 = fpool[8, :k]
            x_bar = fpool[9, :k]
            dx = fpool[10, :k]
            d2q_dx = fpool[11, :k]
            z_bar = fpool[12, :k]
            dz = fpool[13, :k]
            chi12 = fpool[14, :k]
            t0 = fpool[15, :k]
            t1 = fpool[16, :k]
            t2 = fpool[17, :k]
            mu12 = fpool[18, :k]
            psi12 = fpool[19, :k]
            b0 = bpool[0, :k]
            b1 = bpool[1, :k]
            b3 = bpool[3, :k]

            np.subtract(la2, la1, out=phi12)
            phi12 *= _DEG2RAD
            _ang_diff_inplace(
                lo1,
                lo2,
                lo_in180,
                lo_in180,
                lo_in1e12,
                lo_in1e12,
                lam12,
                t0,
                t1,
                t2,
                chi12,
                mu12,
                b0,
                b1,
            )
            lam12 *= _DEG2RAD

            _dclenshaw_setup_from_cs_inplace(
                y1,
                x1,
                y2,
                x2,
                c2_1,
                s2_1,
                c2_2,
                s2_2,
                phi12,
                x_bar,
                dx,
                d2q_dx,
                z_bar,
                dz,
                t0,
                t1,
                t2,
                b0,
            )
            out_blk = out_s12[start:stop]
            t3 = fpool[22, :k]
            _dclenshaw_eval6_inplace(
                _C_CHI_PHI, x_bar, dx, d2q_dx, z_bar, dz, chi12, psi12, mu12, out_blk, t3, t0, t1
            )
            chi12 += 1.0
            chi12 *= phi12
            _dclenshaw_eval6_inplace(
                _C_MU_PHI, x_bar, dx, d2q_dx, z_bar, dz, mu12, psi12, out_blk, t2, t3, t0, t1
            )
            mu12 += 1.0
            mu12 *= phi12

            np.add(ixc1, ixc2, out=t0)
            np.multiply(chi12, 0.5, out=t1)
            np.tan(t1, out=t1)
            t0 *= t1
            np.arcsinh(t0, out=psi12)

            has_same_pole = False
            if float(_um_min(x1)) == 0.0:
                np.equal(x1, 0.0, out=b3)
                np.equal(la1, la2, out=b0)
                b3 &= b0
                has_same_pole = bool(b3.any())
                if has_same_pole:
                    psi12[b3] = 0.0

            np.equal(psi12, 0.0, out=b0)
            has_zero_psi = bool(b0.any())
            np.abs(phi12, out=t0)
            has_zonal = (float(_um_min(t0)) < 1e-100) or has_zero_psi or has_same_pole
            has_polar = math.isinf(float(_um_max(psi12))) or math.isinf(float(_um_min(psi12)))

            if not has_zonal and not has_polar:
                np.multiply(lam12, lam12, out=out_blk)
                np.multiply(psi12, psi12, out=t0)
                out_blk += t0
                np.sqrt(out_blk, out=out_blk)
                out_blk *= WGS84_RQ
                np.divide(mu12, psi12, out=t0)
                np.abs(t0, out=t0)
                out_blk *= t0
                out_blk += 0.0
            else:
                zonal = (t0 < 1e-100) | b0
                if has_same_pole:
                    zonal |= b3
                polar = np.isinf(psi12)
                safe_psi = np.where(zonal | polar, 1.0, psi12)
                np.hypot(lam12, safe_psi, out=out_blk)
                out_blk *= WGS84_RQ
                np.divide(mu12, safe_psi, out=t1)
                np.abs(t1, out=t1)
                out_blk *= t1
                if has_zonal:
                    r_par = WGS84_A * x1 / np.sqrt(1.0 - WGS84_E2 * y1 * y1)
                    out_blk[zonal] = r_par[zonal] * np.abs(lam12[zonal])
                if has_polar:
                    out_blk[polar] = WGS84_RQ * np.abs(mu12[polar])
                out_blk += 0.0

            if not all_v:
                leg_valid = valid_v[:-1] & valid_v[1:]
                if not bool(leg_valid.all()):
                    out_blk[~leg_valid] = np.nan

    return out_s12


# ---------------------------------------------------------------------------
# Exact f == 0 Spherical 16K-Tiled Chunk Kernels & Custom-Ellipsoid Dispatch
# ---------------------------------------------------------------------------


def _rhumb_inverse_sphere_chunk(
    lat1: FloatArray,
    lon1: FloatArray,
    lat2: FloatArray,
    lon2: FloatArray,
    out_azi: FloatArray,
    out_s12: FloatArray,
    fpool: FloatArray,
    bpool: _BoolArray,
    *,
    a_rad: float,
    rq: float,
) -> None:
    """Exact Clenshaw-free spherical (`f == 0`) 16K-tiled inverse rhumb chunk kernel."""
    m = lat1.size
    abs_la1 = fpool[0, :m]
    abs_la2 = fpool[1, :m]
    phi12 = fpool[2, :m]
    lam12 = fpool[3, :m]
    y1 = fpool[4, :m]
    x1 = fpool[5, :m]
    y2 = fpool[6, :m]
    x2 = fpool[7, :m]
    t0 = fpool[8, :m]
    t1 = fpool[9, :m]
    t2 = fpool[10, :m]
    t3 = fpool[11, :m]
    t4 = fpool[12, :m]

    b0 = bpool[0, :m]
    b1 = bpool[1, :m]
    valid = bpool[2, :m]
    b3 = bpool[3, :m]

    np.abs(lat1, out=abs_la1)
    np.abs(lat2, out=abs_la2)
    lo1_min = float(_um_min(lon1))
    lo1_max = float(_um_max(lon1))
    lo2_min = float(_um_min(lon2))
    lo2_max = float(_um_max(lon2))
    all_valid = (
        float(_um_max(abs_la1)) <= 90.0
        and float(_um_max(abs_la2)) <= 90.0
        and math.isfinite(lo1_min)
        and math.isfinite(lo1_max)
        and math.isfinite(lo2_min)
        and math.isfinite(lo2_max)
    )
    if all_valid:
        la1, lo1, la2, lo2 = lat1, lon1, lat2, lon2
        lo1_in180 = lo1_min >= -180.0 and lo1_max <= 180.0
        lo2_in180 = lo2_min >= -180.0 and lo2_max <= 180.0
        lo1_in1e12 = lo1_min >= -1e12 and lo1_max <= 1e12
        lo2_in1e12 = lo2_min >= -1e12 and lo2_max <= 1e12
    else:
        np.less_equal(abs_la1, 90.0, out=valid)
        np.less_equal(abs_la2, 90.0, out=b0)
        valid &= b0
        np.subtract(lon1, lon1, out=t0)
        np.equal(t0, 0.0, out=b0)
        valid &= b0
        np.subtract(lon2, lon2, out=t0)
        np.equal(t0, 0.0, out=b0)
        valid &= b0
        la1 = np.where(valid, lat1, 0.0)
        lo1 = np.where(valid, lon1, 0.0)
        la2 = np.where(valid, lat2, 0.0)
        lo2 = np.where(valid, lon2, 0.0)
        np.abs(la1, out=abs_la1)
        np.abs(la2, out=abs_la2)
        lo1_in180 = False
        lo2_in180 = False
        lo1_in1e12 = float(_um_min(lo1)) >= -1e12 and float(_um_max(lo1)) <= 1e12
        lo2_in1e12 = float(_um_min(lo2)) >= -1e12 and float(_um_max(lo2)) <= 1e12

    np.subtract(la2, la1, out=phi12)
    phi12 *= _DEG2RAD
    _ang_diff_inplace(
        lo1,
        lo2,
        lo1_in180,
        lo2_in180,
        lo1_in1e12,
        lo2_in1e12,
        lam12,
        t0,
        t1,
        t2,
        t3,
        t4,
        b0,
        b1,
    )
    lam12 *= _DEG2RAD

    _sincosd_lat_inplace(la1, abs_la1, y1, x1, t0, t1, b0)
    _sincosd_lat_inplace(la2, abs_la2, y2, x2, t0, t1, b0)

    psi12 = fpool[0, :m]
    np.reciprocal(x1, out=t0)
    np.reciprocal(x2, out=t1)
    t0 += t1
    np.multiply(phi12, 0.5, out=t1)
    np.tan(t1, out=t1)
    t0 *= t1
    np.arcsinh(t0, out=psi12)

    has_same_pole = False
    if float(_um_min(x1)) == 0.0:
        np.equal(x1, 0.0, out=b3)
        np.equal(la1, la2, out=b0)
        b3 &= b0
        has_same_pole = bool(b3.any())
        if has_same_pole:
            psi12[b3] = 0.0

    lam12 += 0.0
    psi12 += 0.0
    _atan2d_wrap360_inplace(lam12, psi12, out_azi, t0, t1, t2, t3, b0, b1)

    np.equal(psi12, 0.0, out=b0)
    has_zero_psi = bool(b0.any())
    if has_zero_psi:
        np.equal(lam12, 0.0, out=b1)
        b1 &= b0
        if has_same_pole:
            b1 &= ~b3
        if bool(b1.any()):
            out_azi[b1] = 0.0

    np.abs(phi12, out=t0)
    has_zonal = (float(_um_min(t0)) < 1e-100) or has_zero_psi or has_same_pole
    has_polar = math.isinf(float(_um_max(psi12))) or math.isinf(float(_um_min(psi12)))

    if not has_zonal and not has_polar:
        np.multiply(lam12, lam12, out=out_s12)
        np.multiply(psi12, psi12, out=t0)
        out_s12 += t0
        np.sqrt(out_s12, out=out_s12)
        out_s12 *= rq
        np.divide(phi12, psi12, out=t0)
        np.abs(t0, out=t0)
        out_s12 *= t0
        out_s12 += 0.0
    else:
        zonal = (t0 < 1e-100) | b0
        if has_same_pole:
            zonal |= b3
        polar = np.isinf(psi12)
        safe_psi = np.where(zonal | polar, 1.0, psi12)
        np.hypot(lam12, safe_psi, out=out_s12)
        out_s12 *= rq
        np.divide(phi12, safe_psi, out=t1)
        np.abs(t1, out=t1)
        out_s12 *= t1
        if has_zonal:
            out_s12[zonal] = (a_rad * x1[zonal]) * np.abs(lam12[zonal])
        if has_polar:
            out_s12[polar] = rq * np.abs(phi12[polar])
        out_s12 += 0.0

    if not all_valid:
        out_azi[~valid] = np.nan
        out_s12[~valid] = np.nan


def _rhumb_distance_sphere_chunk(
    lat1: FloatArray,
    lon1: FloatArray,
    lat2: FloatArray,
    lon2: FloatArray,
    out_s12: FloatArray,
    fpool: FloatArray,
    bpool: _BoolArray,
    *,
    a_rad: float,
    rq: float,
) -> None:
    """Exact Clenshaw-free spherical (`f == 0`) 16K-tiled distance-only rhumb chunk kernel."""
    m = lat1.size
    abs_la1 = fpool[0, :m]
    abs_la2 = fpool[1, :m]
    phi12 = fpool[2, :m]
    lam12 = fpool[3, :m]
    y1 = fpool[4, :m]
    x1 = fpool[5, :m]
    y2 = fpool[6, :m]
    x2 = fpool[7, :m]
    t0 = fpool[8, :m]
    t1 = fpool[9, :m]
    t2 = fpool[10, :m]
    t3 = fpool[11, :m]
    t4 = fpool[12, :m]

    b0 = bpool[0, :m]
    b1 = bpool[1, :m]
    valid = bpool[2, :m]
    b3 = bpool[3, :m]

    np.abs(lat1, out=abs_la1)
    np.abs(lat2, out=abs_la2)
    lo1_min = float(_um_min(lon1))
    lo1_max = float(_um_max(lon1))
    lo2_min = float(_um_min(lon2))
    lo2_max = float(_um_max(lon2))
    all_valid = (
        float(_um_max(abs_la1)) <= 90.0
        and float(_um_max(abs_la2)) <= 90.0
        and math.isfinite(lo1_min)
        and math.isfinite(lo1_max)
        and math.isfinite(lo2_min)
        and math.isfinite(lo2_max)
    )
    if all_valid:
        la1, lo1, la2, lo2 = lat1, lon1, lat2, lon2
        lo1_in180 = lo1_min >= -180.0 and lo1_max <= 180.0
        lo2_in180 = lo2_min >= -180.0 and lo2_max <= 180.0
        lo1_in1e12 = lo1_min >= -1e12 and lo1_max <= 1e12
        lo2_in1e12 = lo2_min >= -1e12 and lo2_max <= 1e12
    else:
        np.less_equal(abs_la1, 90.0, out=valid)
        np.less_equal(abs_la2, 90.0, out=b0)
        valid &= b0
        np.subtract(lon1, lon1, out=t0)
        np.equal(t0, 0.0, out=b0)
        valid &= b0
        np.subtract(lon2, lon2, out=t0)
        np.equal(t0, 0.0, out=b0)
        valid &= b0
        la1 = np.where(valid, lat1, 0.0)
        lo1 = np.where(valid, lon1, 0.0)
        la2 = np.where(valid, lat2, 0.0)
        lo2 = np.where(valid, lon2, 0.0)
        np.abs(la1, out=abs_la1)
        np.abs(la2, out=abs_la2)
        lo1_in180 = False
        lo2_in180 = False
        lo1_in1e12 = float(_um_min(lo1)) >= -1e12 and float(_um_max(lo1)) <= 1e12
        lo2_in1e12 = float(_um_min(lo2)) >= -1e12 and float(_um_max(lo2)) <= 1e12

    np.subtract(la2, la1, out=phi12)
    phi12 *= _DEG2RAD
    _ang_diff_inplace(
        lo1,
        lo2,
        lo1_in180,
        lo2_in180,
        lo1_in1e12,
        lo2_in1e12,
        lam12,
        t0,
        t1,
        t2,
        t3,
        t4,
        b0,
        b1,
    )
    lam12 *= _DEG2RAD

    _sincosd_lat_inplace(la1, abs_la1, y1, x1, t0, t1, b0)
    _sincosd_lat_inplace(la2, abs_la2, y2, x2, t0, t1, b0)

    psi12 = fpool[0, :m]
    np.reciprocal(x1, out=t0)
    np.reciprocal(x2, out=t1)
    t0 += t1
    np.multiply(phi12, 0.5, out=t1)
    np.tan(t1, out=t1)
    t0 *= t1
    np.arcsinh(t0, out=psi12)

    has_same_pole = False
    if float(_um_min(x1)) == 0.0:
        np.equal(x1, 0.0, out=b3)
        np.equal(la1, la2, out=b0)
        b3 &= b0
        has_same_pole = bool(b3.any())
        if has_same_pole:
            psi12[b3] = 0.0

    np.equal(psi12, 0.0, out=b0)
    has_zero_psi = bool(b0.any())
    np.abs(phi12, out=t0)
    has_zonal = (float(_um_min(t0)) < 1e-100) or has_zero_psi or has_same_pole
    has_polar = math.isinf(float(_um_max(psi12))) or math.isinf(float(_um_min(psi12)))

    if not has_zonal and not has_polar:
        np.multiply(lam12, lam12, out=out_s12)
        np.multiply(psi12, psi12, out=t0)
        out_s12 += t0
        np.sqrt(out_s12, out=out_s12)
        out_s12 *= rq
        np.divide(phi12, psi12, out=t0)
        np.abs(t0, out=t0)
        out_s12 *= t0
        out_s12 += 0.0
    else:
        zonal = (t0 < 1e-100) | b0
        if has_same_pole:
            zonal |= b3
        polar = np.isinf(psi12)
        safe_psi = np.where(zonal | polar, 1.0, psi12)
        np.hypot(lam12, safe_psi, out=out_s12)
        out_s12 *= rq
        np.divide(phi12, safe_psi, out=t1)
        np.abs(t1, out=t1)
        out_s12 *= t1
        if has_zonal:
            out_s12[zonal] = (a_rad * x1[zonal]) * np.abs(lam12[zonal])
        if has_polar:
            out_s12[polar] = rq * np.abs(phi12[polar])
        out_s12 += 0.0

    if not all_valid:
        out_s12[~valid] = np.nan


def _rhumb_azimuth_sphere_chunk(
    lat1: FloatArray,
    lon1: FloatArray,
    lat2: FloatArray,
    lon2: FloatArray,
    out_azi: FloatArray,
    fpool: FloatArray,
    bpool: _BoolArray,
) -> None:
    """Exact Clenshaw-free spherical (`f == 0`) 16K-tiled azimuth-only rhumb chunk kernel."""
    m = lat1.size
    abs_la1 = fpool[0, :m]
    abs_la2 = fpool[1, :m]
    phi12 = fpool[2, :m]
    lam12 = fpool[3, :m]
    y1 = fpool[4, :m]
    x1 = fpool[5, :m]
    y2 = fpool[6, :m]
    x2 = fpool[7, :m]
    t0 = fpool[8, :m]
    t1 = fpool[9, :m]
    t2 = fpool[10, :m]
    t3 = fpool[11, :m]
    t4 = fpool[12, :m]

    b0 = bpool[0, :m]
    b1 = bpool[1, :m]
    valid = bpool[2, :m]
    b3 = bpool[3, :m]

    np.abs(lat1, out=abs_la1)
    np.abs(lat2, out=abs_la2)
    lo1_min = float(_um_min(lon1))
    lo1_max = float(_um_max(lon1))
    lo2_min = float(_um_min(lon2))
    lo2_max = float(_um_max(lon2))
    all_valid = (
        float(_um_max(abs_la1)) <= 90.0
        and float(_um_max(abs_la2)) <= 90.0
        and math.isfinite(lo1_min)
        and math.isfinite(lo1_max)
        and math.isfinite(lo2_min)
        and math.isfinite(lo2_max)
    )
    if all_valid:
        la1, lo1, la2, lo2 = lat1, lon1, lat2, lon2
        lo1_in180 = lo1_min >= -180.0 and lo1_max <= 180.0
        lo2_in180 = lo2_min >= -180.0 and lo2_max <= 180.0
        lo1_in1e12 = lo1_min >= -1e12 and lo1_max <= 1e12
        lo2_in1e12 = lo2_min >= -1e12 and lo2_max <= 1e12
    else:
        np.less_equal(abs_la1, 90.0, out=valid)
        np.less_equal(abs_la2, 90.0, out=b0)
        valid &= b0
        np.subtract(lon1, lon1, out=t0)
        np.equal(t0, 0.0, out=b0)
        valid &= b0
        np.subtract(lon2, lon2, out=t0)
        np.equal(t0, 0.0, out=b0)
        valid &= b0
        la1 = np.where(valid, lat1, 0.0)
        lo1 = np.where(valid, lon1, 0.0)
        la2 = np.where(valid, lat2, 0.0)
        lo2 = np.where(valid, lon2, 0.0)
        np.abs(la1, out=abs_la1)
        np.abs(la2, out=abs_la2)
        lo1_in180 = False
        lo2_in180 = False
        lo1_in1e12 = float(_um_min(lo1)) >= -1e12 and float(_um_max(lo1)) <= 1e12
        lo2_in1e12 = float(_um_min(lo2)) >= -1e12 and float(_um_max(lo2)) <= 1e12

    np.subtract(la2, la1, out=phi12)
    phi12 *= _DEG2RAD
    _ang_diff_inplace(
        lo1,
        lo2,
        lo1_in180,
        lo2_in180,
        lo1_in1e12,
        lo2_in1e12,
        lam12,
        t0,
        t1,
        t2,
        t3,
        t4,
        b0,
        b1,
    )
    lam12 *= _DEG2RAD

    _sincosd_lat_inplace(la1, abs_la1, y1, x1, t0, t1, b0)
    _sincosd_lat_inplace(la2, abs_la2, y2, x2, t0, t1, b0)

    psi12 = fpool[0, :m]
    np.reciprocal(x1, out=t0)
    np.reciprocal(x2, out=t1)
    t0 += t1
    np.multiply(phi12, 0.5, out=t1)
    np.tan(t1, out=t1)
    t0 *= t1
    np.arcsinh(t0, out=psi12)

    has_same_pole = False
    if float(_um_min(x1)) == 0.0:
        np.equal(x1, 0.0, out=b3)
        np.equal(la1, la2, out=b0)
        b3 &= b0
        has_same_pole = bool(b3.any())
        if has_same_pole:
            psi12[b3] = 0.0

    lam12 += 0.0
    psi12 += 0.0
    _atan2d_wrap360_inplace(lam12, psi12, out_azi, t0, t1, t2, t3, b0, b1)

    np.equal(psi12, 0.0, out=b0)
    if bool(b0.any()):
        np.equal(lam12, 0.0, out=b1)
        b1 &= b0
        if has_same_pole:
            b1 &= ~b3
        if bool(b1.any()):
            out_azi[b1] = 0.0

    if not all_valid:
        out_azi[~valid] = np.nan


def _rhumb_direct_sphere_chunk(
    lat1: FloatArray,
    lon1: FloatArray,
    azi: FloatArray,
    s12: FloatArray,
    out_lat2: FloatArray,
    out_lon2: FloatArray,
    fpool: FloatArray,
    bpool: _BoolArray,
    *,
    a_rad: float,
    rq: float,
) -> None:
    """Exact Clenshaw-free spherical (`f == 0`) 16K-tiled direct rhumb chunk kernel."""
    m = lat1.size
    abs_la1 = fpool[0, :m]
    s_azi = fpool[1, :m]
    c_azi = fpool[2, :m]
    y_phi1 = fpool[3, :m]
    x_phi1 = fpool[4, :m]
    mu12 = fpool[5, :m]
    y_phi2 = fpool[6, :m]
    x_phi2 = fpool[7, :m]
    t0 = fpool[8, :m]
    t1 = fpool[9, :m]
    t2 = fpool[10, :m]
    t3 = fpool[11, :m]
    t4 = fpool[12, :m]
    t5 = fpool[13, :m]

    b0 = bpool[0, :m]
    b1 = bpool[1, :m]
    valid = bpool[2, :m]
    over_pole = bpool[3, :m]
    at_north = bpool[4, :m]
    at_south = bpool[5, :m]
    zero_mu = bpool[6, :m]

    np.abs(lat1, out=abs_la1)
    lo1_min = float(_um_min(lon1))
    lo1_max = float(_um_max(lon1))
    az_min = float(_um_min(azi))
    az_max = float(_um_max(azi))
    s_min = float(_um_min(s12))
    s_max = float(_um_max(s12))
    all_valid = (
        float(_um_max(abs_la1)) <= 90.0
        and math.isfinite(lo1_min)
        and math.isfinite(lo1_max)
        and math.isfinite(az_min)
        and math.isfinite(az_max)
        and math.isfinite(s_min)
        and math.isfinite(s_max)
    )
    if all_valid:
        la1, lo1, az, dist = lat1, lon1, azi, s12
        az_abs_max = max(abs(az_min), abs(az_max))
    else:
        np.less_equal(abs_la1, 90.0, out=valid)
        np.subtract(lon1, lon1, out=t0)
        np.equal(t0, 0.0, out=b0)
        valid &= b0
        np.subtract(azi, azi, out=t0)
        np.equal(t0, 0.0, out=b0)
        valid &= b0
        np.subtract(s12, s12, out=t0)
        np.equal(t0, 0.0, out=b0)
        valid &= b0
        la1 = np.where(valid, lat1, 0.0)
        lo1 = np.where(valid, lon1, 0.0)
        az = np.where(valid, azi, 0.0)
        dist = np.where(valid, s12, 0.0)
        np.abs(la1, out=abs_la1)
        az_abs_max = max(abs(float(_um_min(az))), abs(float(_um_max(az))))

    _sincosd_inplace(az, az_abs_max, s_azi, c_azi, t0, t1, t2, b0, b1)
    _sincosd_lat_inplace(la1, abs_la1, y_phi1, x_phi1, t0, t1, b0)

    np.multiply(dist, c_azi, out=mu12)
    mu12 /= rq

    mu_min = float(_um_min(mu12))
    mu_max = float(_um_max(mu12))
    abs_mu12_max = -mu_min if -mu_min > mu_max else mu_max
    if abs_mu12_max < float(_um_min(x_phi1)) - 1e-9:
        has_over = False
        safe_mu12 = mu12
        has_north = False
        has_south = False
        has_pole_end = False
        has_pole_start = False
    else:
        np.abs(y_phi1, out=t0)
        np.arctan2(x_phi1, t0, out=t0)
        np.greater_equal(y_phi1, 0.0, out=b0)
        np.subtract(_PI, t0, out=t1)
        dist_n = t2
        dist_s = t3
        dist_n[:] = np.where(b0, t0, t1)
        dist_s[:] = np.where(b0, t1, t0)

        np.add(dist_n, _POLE_EPS, out=t4)
        np.greater(mu12, t4, out=over_pole)
        np.negative(mu12, out=t5)
        np.add(dist_s, _POLE_EPS, out=t4)
        np.greater(t5, t4, out=b1)
        over_pole |= b1
        has_over = bool(over_pole.any())
        if has_over:
            safe_mu12 = t4
            safe_mu12[:] = np.where(over_pole, 0.0, mu12)
        else:
            safe_mu12 = mu12

        np.subtract(dist_n, _POLE_EPS, out=t0)
        np.greater_equal(mu12, t0, out=at_north)
        if bool(at_north.any()):
            if has_over:
                at_north &= ~over_pole
            np.not_equal(mu12, 0.0, out=b0)
            np.equal(la1, 90.0, out=b1)
            b0 |= b1
            at_north &= b0
            has_north = bool(at_north.any())
        else:
            has_north = False

        np.subtract(dist_s, _POLE_EPS, out=t0)
        np.greater_equal(t5, t0, out=at_south)
        if bool(at_south.any()):
            if has_over:
                at_south &= ~over_pole
            np.not_equal(mu12, 0.0, out=b0)
            np.equal(la1, -90.0, out=b1)
            b0 |= b1
            at_south &= b0
            has_south = bool(at_south.any())
        else:
            has_south = False

        has_pole_end = has_north or has_south
        has_pole_start = float(_um_min(x_phi1)) == 0.0

    np.sin(safe_mu12, out=t0)
    np.cos(safe_mu12, out=t1)
    np.multiply(y_phi1, t1, out=y_phi2)
    np.multiply(x_phi1, t0, out=t2)
    y_phi2 += t2
    np.multiply(x_phi1, t1, out=x_phi2)
    np.multiply(y_phi1, t0, out=t2)
    x_phi2 -= t2
    np.maximum(x_phi2, 0.0, out=x_phi2)
    np.multiply(x_phi2, x_phi2, out=t0)
    np.multiply(y_phi2, y_phi2, out=t1)
    t0 += t1
    t0 *= 0.5
    np.subtract(1.5, t0, out=t0)
    y_phi2 *= t0
    x_phi2 *= t0

    if has_pole_end:
        if has_north:
            y_phi2[at_north] = 1.0
            x_phi2[at_north] = 0.0
        if has_south:
            y_phi2[at_south] = -1.0
            x_phi2[at_south] = 0.0

    _atan2d_lat_inplace(y_phi2, x_phi2, out_lat2, t0, t1, t2, b0)
    if not has_over and (mu_min > 0.0 or mu_max < 0.0):
        has_zero_mu = False
    else:
        np.equal(safe_mu12, 0.0, out=zero_mu)
        has_zero_mu = bool(zero_mu.any())
        if has_zero_mu:
            out_lat2[zero_mu] = la1[zero_mu]
    if has_pole_end:
        if has_north:
            out_lat2[at_north] = 90.0
        if has_south:
            out_lat2[at_south] = -90.0
    out_lat2 += 0.0

    psi12 = t3
    np.reciprocal(x_phi1, out=t0)
    np.reciprocal(x_phi2, out=t1)
    t0 += t1
    np.multiply(safe_mu12, 0.5, out=t1)
    np.tan(t1, out=t1)
    t0 *= t1
    np.arcsinh(t0, out=psi12)

    dlon_deg = t2
    has_polar_spiral = False
    polar_spiral: _BoolArray | None = None
    if not has_zero_mu:
        np.divide(s_azi, c_azi, out=t0)
        np.multiply(psi12, t0, out=dlon_deg)
        dlon_deg *= _RAD2DEG
        np.equal(s_azi, 0.0, out=b0)
        if bool(b0.any()):
            dlon_deg[b0] = 0.0
        if has_pole_start or has_pole_end:
            polar_spiral = ~b0
            if has_pole_start and has_pole_end:
                polar_spiral &= (x_phi1 == 0.0) | at_north | at_south
            elif has_pole_start:
                polar_spiral &= x_phi1 == 0.0
            else:
                polar_spiral &= at_north | at_south
            has_polar_spiral = bool(polar_spiral.any())
    else:
        np.equal(c_azi, 0.0, out=b1)
        safe_c = np.where(b1, 1.0, c_azi) if bool(b1.any()) else c_azi
        np.divide(s_azi, safe_c, out=t0)
        np.multiply(psi12, t0, out=dlon_deg)
        dlon_deg *= _RAD2DEG

        np.equal(dist, 0.0, out=b0)
        np.equal(s_azi, 0.0, out=b1)
        b0 |= b1
        has_no_lon = bool(b0.any())

        if has_pole_start or has_pole_end:
            polar_spiral = ~b0
            if has_pole_start and has_pole_end:
                polar_spiral &= (x_phi1 == 0.0) | at_north | at_south
            elif has_pole_start:
                polar_spiral &= x_phi1 == 0.0
            else:
                polar_spiral &= at_north | at_south
            has_polar_spiral = bool(polar_spiral.any())
            zonal = (~b0) & (~polar_spiral) & zero_mu
        else:
            zonal = (~b0) & zero_mu

        if bool(zonal.any()):
            r_par = a_rad * x_phi1[zonal]
            dlon_deg[zonal] = (
                dist[zonal] * s_azi[zonal] / np.where(r_par == 0.0, 1.0, r_par)
            ) * _RAD2DEG
        if has_no_lon:
            dlon_deg[b0] = 0.0

    # Two-stage wrap reduces |dlon_deg| >= 180 before adding lo1 (exact at s12 = 1e300)
    _wrap_lon180_inplace(lo1, dlon_deg, out_lon2, t0, b0)
    if has_polar_spiral and polar_spiral is not None:
        out_lon2[polar_spiral] = np.nan
    if not all_valid or has_over:
        if not all_valid and has_over:
            invalid_out = (~valid) | over_pole
        elif not all_valid:
            invalid_out = ~valid
        else:
            invalid_out = over_pole
        out_lat2[invalid_out] = np.nan
        out_lon2[invalid_out] = np.nan


def rhumb_inverse_ellipsoid_numpy(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    *,
    a_rad: float,
    e2: float,
    rq: float,
    c_chi_phi: _Coeff6,
    c_mu_phi: _Coeff6,
    is_sphere: bool = False,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Vectorized 16K-tiled custom-ellipsoid inverse rhumb kernel (`float64`/`float32`, `out`)."""
    _check_rhumb_threads(threads)
    s1 = lat1.shape
    same_shape = s1 == lon1.shape == lat2.shape == lon2.shape
    out_shape = s1 if same_shape else np.broadcast_shapes(s1, lon1.shape, lat2.shape, lon2.shape)
    n = lat1.size if same_shape else math.prod(out_shape)
    out_pair: tuple[FloatArray, FloatArray] | None = None
    if out is not None:
        out_pair = _validate_out2(out, out_shape)
        lat1, lon1, lat2, lon2 = _guard_alias4(lat1, lon1, lat2, lon2, out_pair)
    if n == 0:
        if out_pair is not None:
            return out_pair
        empty: FloatArray = np.empty(out_shape, dtype=np.float64)
        return empty, empty.copy()

    # 1 -> K start-point fan-out hoisting for non-sphere ellipsoids
    if not is_sphere and n > 1 and _is_constant_array(lat1) and _is_constant_array(lon1):
        la1_s = float(lat1.flat[0])
        lo1_s = float(lon1.flat[0])
        if not (abs(la1_s) <= 90.0 and math.isfinite(lo1_s)):
            if out_pair is not None:
                out_pair[0].fill(np.nan)
                out_pair[1].fill(np.nan)
                return out_pair
            nan_arr: FloatArray = np.full(out_shape, np.nan, dtype=np.float64)
            return nan_arr, nan_arr.copy()

        y1, x1 = _scalar_sincosd_lat(la1_s)
        c2_1 = (x1 - y1) * (x1 + y1)
        s2_1 = x1 * y1
        xc1 = _scalar_convert_aux_cos(c_chi_phi, y1, x1)
        at_pole1 = x1 == 0.0
        inv_xc1 = 0.0 if at_pole1 else 1.0 / xc1
        rem_neg_lo1 = math.remainder(-lo1_s, 360.0)
        r_par1 = a_rad * x1 / math.sqrt(1.0 - e2 * y1 * y1)

        ba2 = lat2 if lat2.shape == out_shape else np.broadcast_to(lat2, out_shape)
        bo2 = lon2 if lon2.shape == out_shape else np.broadcast_to(lon2, out_shape)
        out_azi: FloatArray = (
            out_pair[0].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
        )
        out_s12: FloatArray = (
            out_pair[1].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
        )
        src_la2, dir_la2, is1d_la2 = _prepare_1d_source(ba2)
        src_lo2, dir_lo2, is1d_lo2 = _prepare_1d_source(bo2)

        workers = _effective_rhumb_workers(threads, n)
        ranges = _tile_aligned_ranges(n, workers, _CHUNK_SIZE) if workers > 1 else []
        if len(ranges) > 1:

            def _inv_1tok_slice(bounds: tuple[int, int]) -> None:
                lo, hi = bounds
                ch = min(hi - lo, _CHUNK_SIZE)
                with (
                    _checkout_workspace(18, 4, ch) as (fpool, bpool),
                    np.errstate(invalid="ignore", divide="ignore", over="ignore"),
                ):
                    for start in range(lo, hi, _CHUNK_SIZE):
                        stop = min(start + _CHUNK_SIZE, hi)
                        c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[16])
                        c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[17])
                        _rhumb_inverse_1tok_chunk(
                            la1_s,
                            lo1_s,
                            rem_neg_lo1,
                            y1,
                            x1,
                            c2_1,
                            s2_1,
                            inv_xc1,
                            r_par1,
                            at_pole1,
                            c_la2,
                            c_lo2,
                            out_azi[start:stop],
                            out_s12[start:stop],
                            fpool,
                            bpool,
                            rq=rq,
                            c_chi_phi=c_chi_phi,
                            c_mu_phi=c_mu_phi,
                        )

            run_in_pool(_inv_1tok_slice, ranges)
        else:
            width = min(n, _CHUNK_SIZE)
            with (
                _checkout_workspace(18, 4, width) as (fpool, bpool),
                np.errstate(invalid="ignore", divide="ignore", over="ignore"),
            ):
                for start in range(0, n, _CHUNK_SIZE):
                    stop = min(start + _CHUNK_SIZE, n)
                    c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[16])
                    c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[17])
                    _rhumb_inverse_1tok_chunk(
                        la1_s,
                        lo1_s,
                        rem_neg_lo1,
                        y1,
                        x1,
                        c2_1,
                        s2_1,
                        inv_xc1,
                        r_par1,
                        at_pole1,
                        c_la2,
                        c_lo2,
                        out_azi[start:stop],
                        out_s12[start:stop],
                        fpool,
                        bpool,
                        rq=rq,
                        c_chi_phi=c_chi_phi,
                        c_mu_phi=c_mu_phi,
                    )
        if out_pair is not None:
            return out_pair
        return out_azi.reshape(out_shape), out_s12.reshape(out_shape)

    # K -> 1 destination-point fan-in hoisting for non-sphere ellipsoids
    if not is_sphere and n > 1 and _is_constant_array(lat2) and _is_constant_array(lon2):
        la2_s = float(lat2.flat[0])
        lo2_s = float(lon2.flat[0])
        if not (abs(la2_s) <= 90.0 and math.isfinite(lo2_s)):
            if out_pair is not None:
                out_pair[0].fill(np.nan)
                out_pair[1].fill(np.nan)
                return out_pair
            nan_arr = np.full(out_shape, np.nan, dtype=np.float64)
            return nan_arr, nan_arr.copy()

        y2, x2 = _scalar_sincosd_lat(la2_s)
        c2_2 = (x2 - y2) * (x2 + y2)
        s2_2 = x2 * y2
        xc2 = _scalar_convert_aux_cos(c_chi_phi, y2, x2)
        at_pole2 = x2 == 0.0
        inv_xc2 = 0.0 if at_pole2 else 1.0 / xc2
        rem_lo2 = math.remainder(lo2_s, 360.0)
        r_par2 = a_rad * x2 / math.sqrt(1.0 - e2 * y2 * y2)

        ba1 = lat1 if lat1.shape == out_shape else np.broadcast_to(lat1, out_shape)
        bo1 = lon1 if lon1.shape == out_shape else np.broadcast_to(lon1, out_shape)
        out_azi = out_pair[0].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
        out_s12 = out_pair[1].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
        src_la1, dir_la1, is1d_la1 = _prepare_1d_source(ba1)
        src_lo1, dir_lo1, is1d_lo1 = _prepare_1d_source(bo1)

        workers = _effective_rhumb_workers(threads, n)
        ranges = _tile_aligned_ranges(n, workers, _CHUNK_SIZE) if workers > 1 else []
        if len(ranges) > 1:

            def _inv_kto1_slice(bounds: tuple[int, int]) -> None:
                lo, hi = bounds
                ch = min(hi - lo, _CHUNK_SIZE)
                with (
                    _checkout_workspace(18, 4, ch) as (fpool, bpool),
                    np.errstate(invalid="ignore", divide="ignore", over="ignore"),
                ):
                    for start in range(lo, hi, _CHUNK_SIZE):
                        stop = min(start + _CHUNK_SIZE, hi)
                        c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[16])
                        c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[17])
                        _rhumb_inverse_kto1_chunk(
                            c_la1,
                            c_lo1,
                            la2_s,
                            lo2_s,
                            rem_lo2,
                            y2,
                            x2,
                            c2_2,
                            s2_2,
                            inv_xc2,
                            r_par2,
                            at_pole2,
                            out_azi[start:stop],
                            out_s12[start:stop],
                            fpool,
                            bpool,
                            rq=rq,
                            c_chi_phi=c_chi_phi,
                            c_mu_phi=c_mu_phi,
                        )

            run_in_pool(_inv_kto1_slice, ranges)
        else:
            width = min(n, _CHUNK_SIZE)
            with (
                _checkout_workspace(18, 4, width) as (fpool, bpool),
                np.errstate(invalid="ignore", divide="ignore", over="ignore"),
            ):
                for start in range(0, n, _CHUNK_SIZE):
                    stop = min(start + _CHUNK_SIZE, n)
                    c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[16])
                    c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[17])
                    _rhumb_inverse_kto1_chunk(
                        c_la1,
                        c_lo1,
                        la2_s,
                        lo2_s,
                        rem_lo2,
                        y2,
                        x2,
                        c2_2,
                        s2_2,
                        inv_xc2,
                        r_par2,
                        at_pole2,
                        out_azi[start:stop],
                        out_s12[start:stop],
                        fpool,
                        bpool,
                        rq=rq,
                        c_chi_phi=c_chi_phi,
                        c_mu_phi=c_mu_phi,
                    )
        if out_pair is not None:
            return out_pair
        return out_azi.reshape(out_shape), out_s12.reshape(out_shape)

    if same_shape:
        ba1, bo1, ba2, bo2 = lat1, lon1, lat2, lon2
    else:
        ba1, bo1, ba2, bo2 = np.broadcast_arrays(lat1, lon1, lat2, lon2)

    out_azi = out_pair[0].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
    out_s12 = out_pair[1].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
    src_la1, dir_la1, is1d_la1 = _prepare_1d_source(ba1)
    src_lo1, dir_lo1, is1d_lo1 = _prepare_1d_source(bo1)
    src_la2, dir_la2, is1d_la2 = _prepare_1d_source(ba2)
    src_lo2, dir_lo2, is1d_lo2 = _prepare_1d_source(bo2)

    workers = _effective_rhumb_workers(threads, n)
    ranges = _tile_aligned_ranges(n, workers, _CHUNK_SIZE) if workers > 1 else []

    if is_sphere:
        if len(ranges) > 1:

            def _inv_sph_slice(bounds: tuple[int, int]) -> None:
                lo, hi = bounds
                ch = min(hi - lo, _CHUNK_SIZE)
                with (
                    _checkout_workspace(17, 4, ch) as (fpool, bpool),
                    np.errstate(invalid="ignore", divide="ignore", over="ignore"),
                ):
                    for start in range(lo, hi, _CHUNK_SIZE):
                        stop = min(start + _CHUNK_SIZE, hi)
                        c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[13])
                        c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[14])
                        c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[15])
                        c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[16])
                        _rhumb_inverse_sphere_chunk(
                            c_la1,
                            c_lo1,
                            c_la2,
                            c_lo2,
                            out_azi[start:stop],
                            out_s12[start:stop],
                            fpool,
                            bpool,
                            a_rad=a_rad,
                            rq=rq,
                        )

            run_in_pool(_inv_sph_slice, ranges)
        else:
            width = min(n, _CHUNK_SIZE)
            with (
                _checkout_workspace(17, 4, width) as (fpool, bpool),
                np.errstate(invalid="ignore", divide="ignore", over="ignore"),
            ):
                for start in range(0, n, _CHUNK_SIZE):
                    stop = min(start + _CHUNK_SIZE, n)
                    c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[13])
                    c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[14])
                    c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[15])
                    c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[16])
                    _rhumb_inverse_sphere_chunk(
                        c_la1,
                        c_lo1,
                        c_la2,
                        c_lo2,
                        out_azi[start:stop],
                        out_s12[start:stop],
                        fpool,
                        bpool,
                        a_rad=a_rad,
                        rq=rq,
                    )
    elif len(ranges) > 1:

        def _inv_ell_slice(bounds: tuple[int, int]) -> None:
            lo, hi = bounds
            ch = min(hi - lo, _CHUNK_SIZE)
            with (
                _checkout_workspace(23, 4, ch) as (fpool, bpool),
                np.errstate(invalid="ignore", divide="ignore", over="ignore"),
            ):
                for start in range(lo, hi, _CHUNK_SIZE):
                    stop = min(start + _CHUNK_SIZE, hi)
                    c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[18])
                    c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[19])
                    c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[20])
                    c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[21])
                    _rhumb_inverse_chunk(
                        c_la1,
                        c_lo1,
                        c_la2,
                        c_lo2,
                        out_azi[start:stop],
                        out_s12[start:stop],
                        fpool,
                        bpool,
                        a_rad=a_rad,
                        e2=e2,
                        rq=rq,
                        c_chi_phi=c_chi_phi,
                        c_mu_phi=c_mu_phi,
                    )

        run_in_pool(_inv_ell_slice, ranges)
    else:
        width = min(n, _CHUNK_SIZE)
        with (
            _checkout_workspace(23, 4, width) as (fpool, bpool),
            np.errstate(invalid="ignore", divide="ignore", over="ignore"),
        ):
            for start in range(0, n, _CHUNK_SIZE):
                stop = min(start + _CHUNK_SIZE, n)
                c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[18])
                c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[19])
                c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[20])
                c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[21])
                _rhumb_inverse_chunk(
                    c_la1,
                    c_lo1,
                    c_la2,
                    c_lo2,
                    out_azi[start:stop],
                    out_s12[start:stop],
                    fpool,
                    bpool,
                    a_rad=a_rad,
                    e2=e2,
                    rq=rq,
                    c_chi_phi=c_chi_phi,
                    c_mu_phi=c_mu_phi,
                )

    if out_pair is not None:
        return out_pair
    return out_azi.reshape(out_shape), out_s12.reshape(out_shape)


def rhumb_direct_ellipsoid_numpy(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    azi: NDArray[Any],
    s12: NDArray[Any],
    *,
    a_rad: float,
    e2: float,
    rq: float,
    c_mu_phi: _Coeff6,
    c_phi_mu: _Coeff6,
    c_chi_mu: _Coeff6,
    is_sphere: bool = False,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Vectorized 16K-tiled custom-ellipsoid direct rhumb kernel (`float64`/`float32`, `out`)."""
    _check_rhumb_threads(threads)
    s1 = lat1.shape
    same_shape = s1 == lon1.shape == azi.shape == s12.shape
    out_shape = s1 if same_shape else np.broadcast_shapes(s1, lon1.shape, azi.shape, s12.shape)
    n = lat1.size if same_shape else math.prod(out_shape)
    out_pair: tuple[FloatArray, FloatArray] | None = None
    if out is not None:
        out_pair = _validate_out2(out, out_shape)
        lat1, lon1, azi, s12 = _guard_alias4(lat1, lon1, azi, s12, out_pair)
    if n == 0:
        if out_pair is not None:
            return out_pair
        empty: FloatArray = np.empty(out_shape, dtype=np.float64)
        return empty, empty.copy()

    # 1 -> K start-point fan-out hoisting (plus optional scalar-azi hoisting)
    if not is_sphere and n > 1 and _is_constant_array(lat1) and _is_constant_array(lon1):
        la1_s = float(lat1.flat[0])
        lo1_s = float(lon1.flat[0])
        if not (abs(la1_s) <= 90.0 and math.isfinite(lo1_s)):
            if out_pair is not None:
                out_pair[0].fill(np.nan)
                out_pair[1].fill(np.nan)
                return out_pair
            nan_arr: FloatArray = np.full(out_shape, np.nan, dtype=np.float64)
            return nan_arr, nan_arr.copy()
        lo1_s = _scalar_wrap_lon180(lo1_s)

        y_phi1, x_phi1 = _scalar_sincosd_lat(la1_s)
        y_mu1, x_mu1 = _scalar_convert_aux(c_mu_phi, y_phi1, x_phi1)
        colat_mu = math.atan2(x_mu1, abs(y_mu1))
        if y_mu1 >= 0.0:
            dist_n, dist_s = colat_mu, _PI - colat_mu
        else:
            dist_n, dist_s = _PI - colat_mu, colat_mu
        at_pole_start = x_phi1 == 0.0
        xc1 = _scalar_convert_aux_cos(c_chi_mu, y_mu1, x_mu1)
        inv_xc1 = 0.0 if at_pole_start else 1.0 / xc1
        c2_mu1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
        s2_mu1 = x_mu1 * y_mu1
        r_par1 = a_rad * x_phi1 / math.sqrt(1.0 - e2 * y_phi1 * y_phi1)

        scalar_azi: tuple[float, float] | None = None
        if _is_constant_array(azi):
            az_s = float(azi.flat[0])
            if not math.isfinite(az_s):
                if out_pair is not None:
                    out_pair[0].fill(np.nan)
                    out_pair[1].fill(np.nan)
                    return out_pair
                nan_arr = np.full(out_shape, np.nan, dtype=np.float64)
                return nan_arr, nan_arr.copy()
            scalar_azi = _scalar_sincosd(az_s)
            b_az: NDArray[Any] = azi
            b_dist = s12 if s12.shape == out_shape else np.broadcast_to(s12, out_shape)
        else:
            b_az = azi if azi.shape == out_shape else np.broadcast_to(azi, out_shape)
            b_dist = s12 if s12.shape == out_shape else np.broadcast_to(s12, out_shape)

        out_lat2: FloatArray = (
            out_pair[0].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
        )
        out_lon2: FloatArray = (
            out_pair[1].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
        )
        src_dist, dir_dist, is1d_dist = _prepare_1d_source(b_dist)
        if scalar_azi is None:
            src_az, dir_az, is1d_az = _prepare_1d_source(b_az)
        else:
            src_az, dir_az, is1d_az = b_az, True, True
        empty_az: FloatArray = np.empty(0, dtype=np.float64)

        workers = _effective_rhumb_workers(threads, n)
        ranges = _tile_aligned_ranges(n, workers, _CHUNK_SIZE) if workers > 1 else []
        if len(ranges) > 1:

            def _dir_1tok_slice(bounds: tuple[int, int]) -> None:
                lo, hi = bounds
                ch = min(hi - lo, _CHUNK_SIZE)
                with (
                    _checkout_workspace(18, 7, ch) as (fpool, bpool),
                    np.errstate(invalid="ignore", divide="ignore", over="ignore"),
                ):
                    for start in range(lo, hi, _CHUNK_SIZE):
                        stop = min(start + _CHUNK_SIZE, hi)
                        c_dist = _stage_chunk_f64(
                            src_dist, dir_dist, is1d_dist, start, stop, fpool[16]
                        )
                        c_az = (
                            empty_az
                            if scalar_azi is not None
                            else _stage_chunk_f64(src_az, dir_az, is1d_az, start, stop, fpool[17])
                        )
                        _rhumb_direct_1tok_chunk(
                            la1_s,
                            lo1_s,
                            y_mu1,
                            x_mu1,
                            dist_n,
                            dist_s,
                            inv_xc1,
                            c2_mu1,
                            s2_mu1,
                            r_par1,
                            at_pole_start,
                            c_az,
                            c_dist,
                            out_lat2[start:stop],
                            out_lon2[start:stop],
                            fpool,
                            bpool,
                            scalar_azi=scalar_azi,
                            rq=rq,
                            c_phi_mu=c_phi_mu,
                            c_chi_mu=c_chi_mu,
                        )

            run_in_pool(_dir_1tok_slice, ranges)
        else:
            width = min(n, _CHUNK_SIZE)
            with (
                _checkout_workspace(18, 7, width) as (fpool, bpool),
                np.errstate(invalid="ignore", divide="ignore", over="ignore"),
            ):
                for start in range(0, n, _CHUNK_SIZE):
                    stop = min(start + _CHUNK_SIZE, n)
                    c_dist = _stage_chunk_f64(src_dist, dir_dist, is1d_dist, start, stop, fpool[16])
                    c_az = (
                        empty_az
                        if scalar_azi is not None
                        else _stage_chunk_f64(src_az, dir_az, is1d_az, start, stop, fpool[17])
                    )
                    _rhumb_direct_1tok_chunk(
                        la1_s,
                        lo1_s,
                        y_mu1,
                        x_mu1,
                        dist_n,
                        dist_s,
                        inv_xc1,
                        c2_mu1,
                        s2_mu1,
                        r_par1,
                        at_pole_start,
                        c_az,
                        c_dist,
                        out_lat2[start:stop],
                        out_lon2[start:stop],
                        fpool,
                        bpool,
                        scalar_azi=scalar_azi,
                        rq=rq,
                        c_phi_mu=c_phi_mu,
                        c_chi_mu=c_chi_mu,
                    )
        if out_pair is not None:
            return out_pair
        return out_lat2.reshape(out_shape), out_lon2.reshape(out_shape)

    if same_shape:
        ba1, bo1, baz, bdist = lat1, lon1, azi, s12
    else:
        ba1, bo1, baz, bdist = np.broadcast_arrays(lat1, lon1, azi, s12)

    out_lat2 = out_pair[0].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
    out_lon2 = out_pair[1].reshape(-1) if out_pair is not None else np.empty(n, dtype=np.float64)
    src_la1, dir_la1, is1d_la1 = _prepare_1d_source(ba1)
    src_lo1, dir_lo1, is1d_lo1 = _prepare_1d_source(bo1)
    src_az, dir_az, is1d_az = _prepare_1d_source(baz)
    src_dist, dir_dist, is1d_dist = _prepare_1d_source(bdist)

    workers = _effective_rhumb_workers(threads, n)
    ranges = _tile_aligned_ranges(n, workers, _CHUNK_SIZE) if workers > 1 else []

    if is_sphere:
        if len(ranges) > 1:

            def _dir_sph_slice(bounds: tuple[int, int]) -> None:
                lo, hi = bounds
                ch = min(hi - lo, _CHUNK_SIZE)
                with (
                    _checkout_workspace(18, 7, ch) as (fpool, bpool),
                    np.errstate(invalid="ignore", divide="ignore", over="ignore"),
                ):
                    for start in range(lo, hi, _CHUNK_SIZE):
                        stop = min(start + _CHUNK_SIZE, hi)
                        c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[14])
                        c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[15])
                        c_az = _stage_chunk_f64(src_az, dir_az, is1d_az, start, stop, fpool[16])
                        c_dist = _stage_chunk_f64(
                            src_dist, dir_dist, is1d_dist, start, stop, fpool[17]
                        )
                        _rhumb_direct_sphere_chunk(
                            c_la1,
                            c_lo1,
                            c_az,
                            c_dist,
                            out_lat2[start:stop],
                            out_lon2[start:stop],
                            fpool,
                            bpool,
                            a_rad=a_rad,
                            rq=rq,
                        )

            run_in_pool(_dir_sph_slice, ranges)
        else:
            width = min(n, _CHUNK_SIZE)
            with (
                _checkout_workspace(18, 7, width) as (fpool, bpool),
                np.errstate(invalid="ignore", divide="ignore", over="ignore"),
            ):
                for start in range(0, n, _CHUNK_SIZE):
                    stop = min(start + _CHUNK_SIZE, n)
                    c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[14])
                    c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[15])
                    c_az = _stage_chunk_f64(src_az, dir_az, is1d_az, start, stop, fpool[16])
                    c_dist = _stage_chunk_f64(src_dist, dir_dist, is1d_dist, start, stop, fpool[17])
                    _rhumb_direct_sphere_chunk(
                        c_la1,
                        c_lo1,
                        c_az,
                        c_dist,
                        out_lat2[start:stop],
                        out_lon2[start:stop],
                        fpool,
                        bpool,
                        a_rad=a_rad,
                        rq=rq,
                    )
    elif len(ranges) > 1:

        def _dir_ell_slice(bounds: tuple[int, int]) -> None:
            lo, hi = bounds
            ch = min(hi - lo, _CHUNK_SIZE)
            with (
                _checkout_workspace(26, 7, ch) as (fpool, bpool),
                np.errstate(invalid="ignore", divide="ignore", over="ignore"),
            ):
                for start in range(lo, hi, _CHUNK_SIZE):
                    stop = min(start + _CHUNK_SIZE, hi)
                    c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[22])
                    c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[23])
                    c_az = _stage_chunk_f64(src_az, dir_az, is1d_az, start, stop, fpool[24])
                    c_dist = _stage_chunk_f64(src_dist, dir_dist, is1d_dist, start, stop, fpool[25])
                    _rhumb_direct_chunk(
                        c_la1,
                        c_lo1,
                        c_az,
                        c_dist,
                        out_lat2[start:stop],
                        out_lon2[start:stop],
                        fpool,
                        bpool,
                        a_rad=a_rad,
                        e2=e2,
                        rq=rq,
                        c_mu_phi=c_mu_phi,
                        c_phi_mu=c_phi_mu,
                        c_chi_mu=c_chi_mu,
                    )

        run_in_pool(_dir_ell_slice, ranges)
    else:
        width = min(n, _CHUNK_SIZE)
        with (
            _checkout_workspace(26, 7, width) as (fpool, bpool),
            np.errstate(invalid="ignore", divide="ignore", over="ignore"),
        ):
            for start in range(0, n, _CHUNK_SIZE):
                stop = min(start + _CHUNK_SIZE, n)
                c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[22])
                c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[23])
                c_az = _stage_chunk_f64(src_az, dir_az, is1d_az, start, stop, fpool[24])
                c_dist = _stage_chunk_f64(src_dist, dir_dist, is1d_dist, start, stop, fpool[25])
                _rhumb_direct_chunk(
                    c_la1,
                    c_lo1,
                    c_az,
                    c_dist,
                    out_lat2[start:stop],
                    out_lon2[start:stop],
                    fpool,
                    bpool,
                    a_rad=a_rad,
                    e2=e2,
                    rq=rq,
                    c_mu_phi=c_mu_phi,
                    c_phi_mu=c_phi_mu,
                    c_chi_mu=c_chi_mu,
                )

    if out_pair is not None:
        return out_pair
    return out_lat2.reshape(out_shape), out_lon2.reshape(out_shape)


def rhumb_distance_ellipsoid_numpy(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    *,
    a_rad: float,
    e2: float,
    rq: float,
    c_chi_phi: _Coeff6,
    c_mu_phi: _Coeff6,
    is_sphere: bool = False,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray:
    """Vectorized 16K-tiled custom-ellipsoid distance-only rhumb kernel (`float64`/`float32`)."""
    _check_rhumb_threads(threads)
    s1 = lat1.shape
    same_shape = s1 == lon1.shape == lat2.shape == lon2.shape
    out_shape = s1 if same_shape else np.broadcast_shapes(s1, lon1.shape, lat2.shape, lon2.shape)
    n = lat1.size if same_shape else math.prod(out_shape)
    out_arr: FloatArray | None = None
    if out is not None:
        out_arr = _validate_out1(out, out_shape)
        lat1, lon1, lat2, lon2 = _guard_alias4(lat1, lon1, lat2, lon2, (out_arr,))
    if n == 0:
        return out_arr if out_arr is not None else np.empty(out_shape, dtype=np.float64)

    # 1 -> K start-point fan-out hoisting for non-sphere ellipsoids
    if not is_sphere and n > 1 and _is_constant_array(lat1) and _is_constant_array(lon1):
        la1_s = float(lat1.flat[0])
        lo1_s = float(lon1.flat[0])
        if not (abs(la1_s) <= 90.0 and math.isfinite(lo1_s)):
            if out_arr is not None:
                out_arr.fill(np.nan)
                return out_arr
            return np.full(out_shape, np.nan, dtype=np.float64)
        y1, x1 = _scalar_sincosd_lat(la1_s)
        c2_1 = (x1 - y1) * (x1 + y1)
        s2_1 = x1 * y1
        xc1 = _scalar_convert_aux_cos(c_chi_phi, y1, x1)
        at_pole1 = x1 == 0.0
        inv_xc1 = 0.0 if at_pole1 else 1.0 / xc1
        rem_neg_lo1 = math.remainder(-lo1_s, 360.0)
        r_par1 = a_rad * x1 / math.sqrt(1.0 - e2 * y1 * y1)
        ba2 = lat2 if lat2.shape == out_shape else np.broadcast_to(lat2, out_shape)
        bo2 = lon2 if lon2.shape == out_shape else np.broadcast_to(lon2, out_shape)
        out_s12 = out_arr.reshape(-1) if out_arr is not None else np.empty(n, dtype=np.float64)
        src_la2, dir_la2, is1d_la2 = _prepare_1d_source(ba2)
        src_lo2, dir_lo2, is1d_lo2 = _prepare_1d_source(bo2)
        workers = _effective_rhumb_workers(threads, n)
        ranges = _tile_aligned_ranges(n, workers, _CHUNK_SIZE) if workers > 1 else []
        if len(ranges) > 1:

            def _d1tok_ell_slice(bounds: tuple[int, int]) -> None:
                lo, hi = bounds
                ch = min(hi - lo, _CHUNK_SIZE)
                with (
                    _checkout_workspace(18, 4, ch) as (fpool, bpool),
                    np.errstate(invalid="ignore", divide="ignore", over="ignore"),
                ):
                    for start in range(lo, hi, _CHUNK_SIZE):
                        stop = min(start + _CHUNK_SIZE, hi)
                        c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[16])
                        c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[17])
                        _rhumb_distance_1tok_chunk(
                            la1_s,
                            lo1_s,
                            rem_neg_lo1,
                            y1,
                            x1,
                            c2_1,
                            s2_1,
                            inv_xc1,
                            r_par1,
                            at_pole1,
                            c_la2,
                            c_lo2,
                            out_s12[start:stop],
                            fpool,
                            bpool,
                            rq=rq,
                            c_chi_phi=c_chi_phi,
                            c_mu_phi=c_mu_phi,
                        )

            run_in_pool(_d1tok_ell_slice, ranges)
        else:
            width = min(n, _CHUNK_SIZE)
            with (
                _checkout_workspace(18, 4, width) as (fpool, bpool),
                np.errstate(invalid="ignore", divide="ignore", over="ignore"),
            ):
                for start in range(0, n, _CHUNK_SIZE):
                    stop = min(start + _CHUNK_SIZE, n)
                    c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[16])
                    c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[17])
                    _rhumb_distance_1tok_chunk(
                        la1_s,
                        lo1_s,
                        rem_neg_lo1,
                        y1,
                        x1,
                        c2_1,
                        s2_1,
                        inv_xc1,
                        r_par1,
                        at_pole1,
                        c_la2,
                        c_lo2,
                        out_s12[start:stop],
                        fpool,
                        bpool,
                        rq=rq,
                        c_chi_phi=c_chi_phi,
                        c_mu_phi=c_mu_phi,
                    )
        return out_arr if out_arr is not None else out_s12.reshape(out_shape)

    # K -> 1 destination-point fan-in hoisting for non-sphere ellipsoids
    if not is_sphere and n > 1 and _is_constant_array(lat2) and _is_constant_array(lon2):
        la2_s = float(lat2.flat[0])
        lo2_s = float(lon2.flat[0])
        if not (abs(la2_s) <= 90.0 and math.isfinite(lo2_s)):
            if out_arr is not None:
                out_arr.fill(np.nan)
                return out_arr
            return np.full(out_shape, np.nan, dtype=np.float64)
        y2, x2 = _scalar_sincosd_lat(la2_s)
        c2_2 = (x2 - y2) * (x2 + y2)
        s2_2 = x2 * y2
        xc2 = _scalar_convert_aux_cos(c_chi_phi, y2, x2)
        at_pole2 = x2 == 0.0
        inv_xc2 = 0.0 if at_pole2 else 1.0 / xc2
        rem_lo2 = math.remainder(lo2_s, 360.0)
        r_par2 = a_rad * x2 / math.sqrt(1.0 - e2 * y2 * y2)
        ba1 = lat1 if lat1.shape == out_shape else np.broadcast_to(lat1, out_shape)
        bo1 = lon1 if lon1.shape == out_shape else np.broadcast_to(lon1, out_shape)
        out_s12 = out_arr.reshape(-1) if out_arr is not None else np.empty(n, dtype=np.float64)
        src_la1, dir_la1, is1d_la1 = _prepare_1d_source(ba1)
        src_lo1, dir_lo1, is1d_lo1 = _prepare_1d_source(bo1)
        workers = _effective_rhumb_workers(threads, n)
        ranges = _tile_aligned_ranges(n, workers, _CHUNK_SIZE) if workers > 1 else []
        if len(ranges) > 1:

            def _dkto1_ell_slice(bounds: tuple[int, int]) -> None:
                lo, hi = bounds
                ch = min(hi - lo, _CHUNK_SIZE)
                with (
                    _checkout_workspace(18, 4, ch) as (fpool, bpool),
                    np.errstate(invalid="ignore", divide="ignore", over="ignore"),
                ):
                    for start in range(lo, hi, _CHUNK_SIZE):
                        stop = min(start + _CHUNK_SIZE, hi)
                        c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[16])
                        c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[17])
                        _rhumb_distance_kto1_chunk(
                            c_la1,
                            c_lo1,
                            la2_s,
                            lo2_s,
                            rem_lo2,
                            y2,
                            x2,
                            c2_2,
                            s2_2,
                            inv_xc2,
                            r_par2,
                            at_pole2,
                            out_s12[start:stop],
                            fpool,
                            bpool,
                            rq=rq,
                            c_chi_phi=c_chi_phi,
                            c_mu_phi=c_mu_phi,
                        )

            run_in_pool(_dkto1_ell_slice, ranges)
        else:
            width = min(n, _CHUNK_SIZE)
            with (
                _checkout_workspace(18, 4, width) as (fpool, bpool),
                np.errstate(invalid="ignore", divide="ignore", over="ignore"),
            ):
                for start in range(0, n, _CHUNK_SIZE):
                    stop = min(start + _CHUNK_SIZE, n)
                    c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[16])
                    c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[17])
                    _rhumb_distance_kto1_chunk(
                        c_la1,
                        c_lo1,
                        la2_s,
                        lo2_s,
                        rem_lo2,
                        y2,
                        x2,
                        c2_2,
                        s2_2,
                        inv_xc2,
                        r_par2,
                        at_pole2,
                        out_s12[start:stop],
                        fpool,
                        bpool,
                        rq=rq,
                        c_chi_phi=c_chi_phi,
                        c_mu_phi=c_mu_phi,
                    )
        return out_arr if out_arr is not None else out_s12.reshape(out_shape)

    if same_shape:
        ba1, bo1, ba2, bo2 = lat1, lon1, lat2, lon2
    else:
        ba1, bo1, ba2, bo2 = np.broadcast_arrays(lat1, lon1, lat2, lon2)

    out_s12 = out_arr.reshape(-1) if out_arr is not None else np.empty(n, dtype=np.float64)
    src_la1, dir_la1, is1d_la1 = _prepare_1d_source(ba1)
    src_lo1, dir_lo1, is1d_lo1 = _prepare_1d_source(bo1)
    src_la2, dir_la2, is1d_la2 = _prepare_1d_source(ba2)
    src_lo2, dir_lo2, is1d_lo2 = _prepare_1d_source(bo2)

    workers = _effective_rhumb_workers(threads, n)
    ranges = _tile_aligned_ranges(n, workers, _CHUNK_SIZE) if workers > 1 else []

    if is_sphere:
        if len(ranges) > 1:

            def _dist_sph_slice(bounds: tuple[int, int]) -> None:
                lo, hi = bounds
                ch = min(hi - lo, _CHUNK_SIZE)
                with (
                    _checkout_workspace(17, 4, ch) as (fpool, bpool),
                    np.errstate(invalid="ignore", divide="ignore", over="ignore"),
                ):
                    for start in range(lo, hi, _CHUNK_SIZE):
                        stop = min(start + _CHUNK_SIZE, hi)
                        c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[13])
                        c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[14])
                        c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[15])
                        c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[16])
                        _rhumb_distance_sphere_chunk(
                            c_la1,
                            c_lo1,
                            c_la2,
                            c_lo2,
                            out_s12[start:stop],
                            fpool,
                            bpool,
                            a_rad=a_rad,
                            rq=rq,
                        )

            run_in_pool(_dist_sph_slice, ranges)
        else:
            width = min(n, _CHUNK_SIZE)
            with (
                _checkout_workspace(17, 4, width) as (fpool, bpool),
                np.errstate(invalid="ignore", divide="ignore", over="ignore"),
            ):
                for start in range(0, n, _CHUNK_SIZE):
                    stop = min(start + _CHUNK_SIZE, n)
                    c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[13])
                    c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[14])
                    c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[15])
                    c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[16])
                    _rhumb_distance_sphere_chunk(
                        c_la1,
                        c_lo1,
                        c_la2,
                        c_lo2,
                        out_s12[start:stop],
                        fpool,
                        bpool,
                        a_rad=a_rad,
                        rq=rq,
                    )
    elif len(ranges) > 1:

        def _dist_ell_slice(bounds: tuple[int, int]) -> None:
            lo, hi = bounds
            ch = min(hi - lo, _CHUNK_SIZE)
            with (
                _checkout_workspace(23, 4, ch) as (fpool, bpool),
                np.errstate(invalid="ignore", divide="ignore", over="ignore"),
            ):
                for start in range(lo, hi, _CHUNK_SIZE):
                    stop = min(start + _CHUNK_SIZE, hi)
                    c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[18])
                    c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[19])
                    c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[20])
                    c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[21])
                    _rhumb_distance_chunk(
                        c_la1,
                        c_lo1,
                        c_la2,
                        c_lo2,
                        out_s12[start:stop],
                        fpool,
                        bpool,
                        a_rad=a_rad,
                        e2=e2,
                        rq=rq,
                        c_chi_phi=c_chi_phi,
                        c_mu_phi=c_mu_phi,
                    )

        run_in_pool(_dist_ell_slice, ranges)
    else:
        width = min(n, _CHUNK_SIZE)
        with (
            _checkout_workspace(23, 4, width) as (fpool, bpool),
            np.errstate(invalid="ignore", divide="ignore", over="ignore"),
        ):
            for start in range(0, n, _CHUNK_SIZE):
                stop = min(start + _CHUNK_SIZE, n)
                c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[18])
                c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[19])
                c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[20])
                c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[21])
                _rhumb_distance_chunk(
                    c_la1,
                    c_lo1,
                    c_la2,
                    c_lo2,
                    out_s12[start:stop],
                    fpool,
                    bpool,
                    a_rad=a_rad,
                    e2=e2,
                    rq=rq,
                    c_chi_phi=c_chi_phi,
                    c_mu_phi=c_mu_phi,
                )

    return out_arr if out_arr is not None else out_s12.reshape(out_shape)


def rhumb_azimuth_ellipsoid_numpy(
    lat1: NDArray[Any],
    lon1: NDArray[Any],
    lat2: NDArray[Any],
    lon2: NDArray[Any],
    *,
    c_chi_phi: _Coeff6,
    is_sphere: bool = False,
    a_rad: float = WGS84_A,
    e2: float = WGS84_E2,
    rq: float = WGS84_RQ,
    c_mu_phi: _Coeff6 = _C_MU_PHI,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray:
    """Vectorized 16K-tiled custom-ellipsoid azimuth-only rhumb kernel (`float64`/`float32`)."""
    del a_rad, e2, rq, c_mu_phi
    _check_rhumb_threads(threads)
    s1 = lat1.shape
    same_shape = s1 == lon1.shape == lat2.shape == lon2.shape
    out_shape = s1 if same_shape else np.broadcast_shapes(s1, lon1.shape, lat2.shape, lon2.shape)
    n = lat1.size if same_shape else math.prod(out_shape)
    out_arr: FloatArray | None = None
    if out is not None:
        out_arr = _validate_out1(out, out_shape)
        lat1, lon1, lat2, lon2 = _guard_alias4(lat1, lon1, lat2, lon2, (out_arr,))
    if n == 0:
        return out_arr if out_arr is not None else np.empty(out_shape, dtype=np.float64)

    # 1 -> K start-point fan-out hoisting for non-sphere ellipsoids
    if not is_sphere and n > 1 and _is_constant_array(lat1) and _is_constant_array(lon1):
        la1_s = float(lat1.flat[0])
        lo1_s = float(lon1.flat[0])
        if not (abs(la1_s) <= 90.0 and math.isfinite(lo1_s)):
            if out_arr is not None:
                out_arr.fill(np.nan)
                return out_arr
            return np.full(out_shape, np.nan, dtype=np.float64)
        y1, x1 = _scalar_sincosd_lat(la1_s)
        c2_1 = (x1 - y1) * (x1 + y1)
        s2_1 = x1 * y1
        xc1 = _scalar_convert_aux_cos(c_chi_phi, y1, x1)
        at_pole1 = x1 == 0.0
        inv_xc1 = 0.0 if at_pole1 else 1.0 / xc1
        rem_neg_lo1 = math.remainder(-lo1_s, 360.0)
        ba2 = lat2 if lat2.shape == out_shape else np.broadcast_to(lat2, out_shape)
        bo2 = lon2 if lon2.shape == out_shape else np.broadcast_to(lon2, out_shape)
        out_azi = out_arr.reshape(-1) if out_arr is not None else np.empty(n, dtype=np.float64)
        src_la2, dir_la2, is1d_la2 = _prepare_1d_source(ba2)
        src_lo2, dir_lo2, is1d_lo2 = _prepare_1d_source(bo2)
        workers = _effective_rhumb_workers(threads, n)
        ranges = _tile_aligned_ranges(n, workers, _CHUNK_SIZE) if workers > 1 else []
        if len(ranges) > 1:

            def _a1tok_ell_slice(bounds: tuple[int, int]) -> None:
                lo, hi = bounds
                ch = min(hi - lo, _CHUNK_SIZE)
                with (
                    _checkout_workspace(18, 4, ch) as (fpool, bpool),
                    np.errstate(invalid="ignore", divide="ignore", over="ignore"),
                ):
                    for start in range(lo, hi, _CHUNK_SIZE):
                        stop = min(start + _CHUNK_SIZE, hi)
                        c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[16])
                        c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[17])
                        _rhumb_azimuth_1tok_chunk(
                            la1_s,
                            lo1_s,
                            rem_neg_lo1,
                            y1,
                            x1,
                            c2_1,
                            s2_1,
                            inv_xc1,
                            at_pole1,
                            c_la2,
                            c_lo2,
                            out_azi[start:stop],
                            fpool,
                            bpool,
                            c_chi_phi=c_chi_phi,
                        )

            run_in_pool(_a1tok_ell_slice, ranges)
        else:
            width = min(n, _CHUNK_SIZE)
            with (
                _checkout_workspace(18, 4, width) as (fpool, bpool),
                np.errstate(invalid="ignore", divide="ignore", over="ignore"),
            ):
                for start in range(0, n, _CHUNK_SIZE):
                    stop = min(start + _CHUNK_SIZE, n)
                    c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[16])
                    c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[17])
                    _rhumb_azimuth_1tok_chunk(
                        la1_s,
                        lo1_s,
                        rem_neg_lo1,
                        y1,
                        x1,
                        c2_1,
                        s2_1,
                        inv_xc1,
                        at_pole1,
                        c_la2,
                        c_lo2,
                        out_azi[start:stop],
                        fpool,
                        bpool,
                        c_chi_phi=c_chi_phi,
                    )
        return out_arr if out_arr is not None else out_azi.reshape(out_shape)

    # K -> 1 destination-point fan-in hoisting for non-sphere ellipsoids
    if not is_sphere and n > 1 and _is_constant_array(lat2) and _is_constant_array(lon2):
        la2_s = float(lat2.flat[0])
        lo2_s = float(lon2.flat[0])
        if not (abs(la2_s) <= 90.0 and math.isfinite(lo2_s)):
            if out_arr is not None:
                out_arr.fill(np.nan)
                return out_arr
            return np.full(out_shape, np.nan, dtype=np.float64)
        y2, x2 = _scalar_sincosd_lat(la2_s)
        c2_2 = (x2 - y2) * (x2 + y2)
        s2_2 = x2 * y2
        xc2 = _scalar_convert_aux_cos(c_chi_phi, y2, x2)
        at_pole2 = x2 == 0.0
        inv_xc2 = 0.0 if at_pole2 else 1.0 / xc2
        rem_lo2 = math.remainder(lo2_s, 360.0)
        ba1 = lat1 if lat1.shape == out_shape else np.broadcast_to(lat1, out_shape)
        bo1 = lon1 if lon1.shape == out_shape else np.broadcast_to(lon1, out_shape)
        out_azi = out_arr.reshape(-1) if out_arr is not None else np.empty(n, dtype=np.float64)
        src_la1, dir_la1, is1d_la1 = _prepare_1d_source(ba1)
        src_lo1, dir_lo1, is1d_lo1 = _prepare_1d_source(bo1)
        workers = _effective_rhumb_workers(threads, n)
        ranges = _tile_aligned_ranges(n, workers, _CHUNK_SIZE) if workers > 1 else []
        if len(ranges) > 1:

            def _akto1_ell_slice(bounds: tuple[int, int]) -> None:
                lo, hi = bounds
                ch = min(hi - lo, _CHUNK_SIZE)
                with (
                    _checkout_workspace(18, 4, ch) as (fpool, bpool),
                    np.errstate(invalid="ignore", divide="ignore", over="ignore"),
                ):
                    for start in range(lo, hi, _CHUNK_SIZE):
                        stop = min(start + _CHUNK_SIZE, hi)
                        c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[16])
                        c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[17])
                        _rhumb_azimuth_kto1_chunk(
                            c_la1,
                            c_lo1,
                            la2_s,
                            lo2_s,
                            rem_lo2,
                            y2,
                            x2,
                            c2_2,
                            s2_2,
                            inv_xc2,
                            at_pole2,
                            out_azi[start:stop],
                            fpool,
                            bpool,
                            c_chi_phi=c_chi_phi,
                        )

            run_in_pool(_akto1_ell_slice, ranges)
        else:
            width = min(n, _CHUNK_SIZE)
            with (
                _checkout_workspace(18, 4, width) as (fpool, bpool),
                np.errstate(invalid="ignore", divide="ignore", over="ignore"),
            ):
                for start in range(0, n, _CHUNK_SIZE):
                    stop = min(start + _CHUNK_SIZE, n)
                    c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[16])
                    c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[17])
                    _rhumb_azimuth_kto1_chunk(
                        c_la1,
                        c_lo1,
                        la2_s,
                        lo2_s,
                        rem_lo2,
                        y2,
                        x2,
                        c2_2,
                        s2_2,
                        inv_xc2,
                        at_pole2,
                        out_azi[start:stop],
                        fpool,
                        bpool,
                        c_chi_phi=c_chi_phi,
                    )
        return out_arr if out_arr is not None else out_azi.reshape(out_shape)

    if same_shape:
        ba1, bo1, ba2, bo2 = lat1, lon1, lat2, lon2
    else:
        ba1, bo1, ba2, bo2 = np.broadcast_arrays(lat1, lon1, lat2, lon2)

    out_azi = out_arr.reshape(-1) if out_arr is not None else np.empty(n, dtype=np.float64)
    src_la1, dir_la1, is1d_la1 = _prepare_1d_source(ba1)
    src_lo1, dir_lo1, is1d_lo1 = _prepare_1d_source(bo1)
    src_la2, dir_la2, is1d_la2 = _prepare_1d_source(ba2)
    src_lo2, dir_lo2, is1d_lo2 = _prepare_1d_source(bo2)

    workers = _effective_rhumb_workers(threads, n)
    ranges = _tile_aligned_ranges(n, workers, _CHUNK_SIZE) if workers > 1 else []

    if is_sphere:
        if len(ranges) > 1:

            def _azi_sph_slice(bounds: tuple[int, int]) -> None:
                lo, hi = bounds
                ch = min(hi - lo, _CHUNK_SIZE)
                with (
                    _checkout_workspace(17, 4, ch) as (fpool, bpool),
                    np.errstate(invalid="ignore", divide="ignore", over="ignore"),
                ):
                    for start in range(lo, hi, _CHUNK_SIZE):
                        stop = min(start + _CHUNK_SIZE, hi)
                        c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[13])
                        c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[14])
                        c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[15])
                        c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[16])
                        _rhumb_azimuth_sphere_chunk(
                            c_la1,
                            c_lo1,
                            c_la2,
                            c_lo2,
                            out_azi[start:stop],
                            fpool,
                            bpool,
                        )

            run_in_pool(_azi_sph_slice, ranges)
        else:
            width = min(n, _CHUNK_SIZE)
            with (
                _checkout_workspace(17, 4, width) as (fpool, bpool),
                np.errstate(invalid="ignore", divide="ignore", over="ignore"),
            ):
                for start in range(0, n, _CHUNK_SIZE):
                    stop = min(start + _CHUNK_SIZE, n)
                    c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[13])
                    c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[14])
                    c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[15])
                    c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[16])
                    _rhumb_azimuth_sphere_chunk(
                        c_la1,
                        c_lo1,
                        c_la2,
                        c_lo2,
                        out_azi[start:stop],
                        fpool,
                        bpool,
                    )
    elif len(ranges) > 1:

        def _azi_ell_slice(bounds: tuple[int, int]) -> None:
            lo, hi = bounds
            ch = min(hi - lo, _CHUNK_SIZE)
            with (
                _checkout_workspace(23, 4, ch) as (fpool, bpool),
                np.errstate(invalid="ignore", divide="ignore", over="ignore"),
            ):
                for start in range(lo, hi, _CHUNK_SIZE):
                    stop = min(start + _CHUNK_SIZE, hi)
                    c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[18])
                    c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[19])
                    c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[20])
                    c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[21])
                    _rhumb_azimuth_chunk(
                        c_la1,
                        c_lo1,
                        c_la2,
                        c_lo2,
                        out_azi[start:stop],
                        fpool,
                        bpool,
                        c_chi_phi=c_chi_phi,
                    )

        run_in_pool(_azi_ell_slice, ranges)
    else:
        width = min(n, _CHUNK_SIZE)
        with (
            _checkout_workspace(23, 4, width) as (fpool, bpool),
            np.errstate(invalid="ignore", divide="ignore", over="ignore"),
        ):
            for start in range(0, n, _CHUNK_SIZE):
                stop = min(start + _CHUNK_SIZE, n)
                c_la1 = _stage_chunk_f64(src_la1, dir_la1, is1d_la1, start, stop, fpool[18])
                c_lo1 = _stage_chunk_f64(src_lo1, dir_lo1, is1d_lo1, start, stop, fpool[19])
                c_la2 = _stage_chunk_f64(src_la2, dir_la2, is1d_la2, start, stop, fpool[20])
                c_lo2 = _stage_chunk_f64(src_lo2, dir_lo2, is1d_lo2, start, stop, fpool[21])
                _rhumb_azimuth_chunk(
                    c_la1,
                    c_lo1,
                    c_la2,
                    c_lo2,
                    out_azi[start:stop],
                    fpool,
                    bpool,
                    c_chi_phi=c_chi_phi,
                )

    return out_arr if out_arr is not None else out_azi.reshape(out_shape)
