"""WGS84 geodesic solver & fused geometry over NumPy, `pyproj.Geod`, or native Rust (`dromic-rs`).

Conventions:
- Latitude first in all signatures (swapped internally to pyproj's lon-first order when
  `geodesic_backend='pyproj'`, or dispatched directly to pure-NumPy Karney (2013) kernels
  when `geodesic_backend='numpy'` or native Rust Karney SIMD/Rayon kernels when
  `geodesic_backend='rust'`, both with zero `pyproj` import).
- Degrees in, degrees out; meters for distance.
- Forward azimuths in [0, 360) clockwise from true North (`return_back_azimuth=False`).
- Output longitudes normalized to [-180, 180).
- Invalid domain inputs (`|lat| > 90`, `NaN`, `±Inf`) return `NaN` without raising.
- Scalar inputs return native Python `float`s; array inputs return `float64` ndarrays.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import threading
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, overload

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from dromic._ellipsoid import Ellipsoid

from dromic._constants import WGS84_A, WGS84_B, WGS84_E2
from dromic._geodesic_array_api import (
    geodesic_azimuth_array_api,
    geodesic_cdist_array_api,
    geodesic_direct_array_api,
    geodesic_distance_array_api,
    geodesic_intermediate_array_api,
    geodesic_inverse_array_api,
    geodesic_leg_lengths_array_api,
    geodesic_path_length_array_api,
    geodesic_pdist_array_api,
)
from dromic._geodesic_numpy import (
    geodesic_azimuth_ellipsoid_numpy as _np_geod_azi_ell_batch,
)
from dromic._geodesic_numpy import (
    geodesic_azimuth_ellipsoid_scalar_math as _np_geod_azi_ell_scalar,
)
from dromic._geodesic_numpy import (
    geodesic_azimuth_numpy as _np_geod_azi_batch,
)
from dromic._geodesic_numpy import (
    geodesic_azimuth_scalar_math as _np_geod_azi_scalar,
)
from dromic._geodesic_numpy import (
    geodesic_cdist_numpy as _np_geod_cdist,
)
from dromic._geodesic_numpy import (
    geodesic_direct_ellipsoid_numpy as _np_geod_dir_ell_batch,
)
from dromic._geodesic_numpy import (
    geodesic_direct_ellipsoid_scalar_math as _np_geod_dir_ell_scalar,
)
from dromic._geodesic_numpy import (
    geodesic_direct_numpy as _np_geod_dir_batch,
)
from dromic._geodesic_numpy import (
    geodesic_direct_scalar_math as _np_geod_dir_scalar,
)
from dromic._geodesic_numpy import (
    geodesic_distance_ellipsoid_numpy as _np_geod_dist_ell_batch,
)
from dromic._geodesic_numpy import (
    geodesic_distance_ellipsoid_scalar_math as _np_geod_dist_ell_scalar,
)
from dromic._geodesic_numpy import (
    geodesic_distance_numpy as _np_geod_dist_batch,
)
from dromic._geodesic_numpy import (
    geodesic_distance_scalar_math as _np_geod_dist_scalar,
)
from dromic._geodesic_numpy import (
    geodesic_intermediate_numpy as _np_geod_intermediate,
)
from dromic._geodesic_numpy import (
    geodesic_inverse_ellipsoid_numpy as _np_geod_inv_ell_batch,
)
from dromic._geodesic_numpy import (
    geodesic_inverse_ellipsoid_scalar_math as _np_geod_inv_ell_scalar,
)
from dromic._geodesic_numpy import (
    geodesic_inverse_full_ellipsoid_numpy as _np_geod_inv_full_ell_batch,
)
from dromic._geodesic_numpy import (
    geodesic_inverse_full_ellipsoid_scalar_math as _np_geod_inv_full_ell_scalar,
)
from dromic._geodesic_numpy import (
    geodesic_inverse_full_numpy as _np_geod_inv_full_batch,
)
from dromic._geodesic_numpy import (
    geodesic_inverse_full_scalar_math as _np_geod_inv_full_scalar,
)
from dromic._geodesic_numpy import (
    geodesic_inverse_numpy as _np_geod_inv_batch,
)
from dromic._geodesic_numpy import (
    geodesic_inverse_scalar_math as _np_geod_inv_scalar,
)
from dromic._geodesic_numpy import (
    geodesic_leg_lengths_numpy as _np_geod_leg_lengths,
)
from dromic._geodesic_numpy import (
    geodesic_line_pos_array_numpy as _np_geod_line_pos_array,
)
from dromic._geodesic_numpy import (
    geodesic_line_pos_scalar_math as _np_geod_line_pos_scalar,
)
from dromic._geodesic_numpy import (
    geodesic_line_sample_uniform_numpy as _np_geod_line_sample_uniform,
)
from dromic._geodesic_numpy import (
    geodesic_path_length_numpy as _np_geod_path_length,
)
from dromic._geodesic_numpy import (
    geodesic_pdist_numpy as _np_geod_pdist,
)
from dromic._geodesic_numpy import (
    geodesic_polygon_area_perimeter_ellipsoid_numpy as _np_geod_polygon_ell,
)
from dromic._geodesic_numpy import (
    geodesic_polygon_area_perimeter_numpy as _np_geod_polygon,
)
from dromic._geodesic_numpy import (
    make_geodesic_ellipsoid_params as _np_make_geod_ell_params,
)
from dromic._geodesic_numpy import (
    pack_geodesic_line_from_inverse_full_numpy as _np_pack_geod_line_from_inv_full,
)
from dromic._geodesic_numpy import (
    pack_geodesic_line_numpy as _np_pack_geod_line,
)
from dromic._interop import (
    CoordOrder,
    _combine_polygon_with_holes,
    _from_arrow_1d_float64,
    _swap_xp_2d,
    _unpack_polygon_and_holes,
    _unpack_polyline_coords,
    _validate_coord_order,
)
from dromic._math import (
    _as_float64_masked_safe,
    broadcast_float64,
    rem360_ieee,
    wrap_lon180,
    wrap_lon180_scalar,
)
from dromic._pool import run_in_pool
from dromic._rhumb_geodesic_intersect import (
    geodesic_rhumb_intersect as _py_geod_rhumb_intersect,
)
from dromic._rhumb_geodesic_intersect import (
    geodesic_rhumb_intersect_next as _py_geod_rhumb_intersect_next,
)
from dromic._rhumb_geodesic_intersect import (
    geodesic_rhumb_intersect_next_scalar as _py_geod_rhumb_intersect_next_scalar,
)
from dromic._rhumb_geodesic_intersect import (
    geodesic_rhumb_intersect_scalar as _py_geod_rhumb_intersect_scalar,
)
from dromic._rhumb_geodesic_intersect import (
    geodesic_rhumb_intersections_within_scalar as _py_geod_rhumb_intersections_within_scalar,
)
from dromic._rhumb_geodesic_intersect import (
    geodesic_rhumb_segment_intersect as _py_geod_rhumb_seg_intersect,
)
from dromic._rhumb_geodesic_intersect import (
    geodesic_rhumb_segment_intersect_scalar as _py_geod_rhumb_seg_intersect_scalar,
)
from dromic._rhumb_geodesic_intersect import (
    geodesic_rhumb_segment_intersections_scalar as _py_geod_rhumb_seg_intersections_scalar,
)
from dromic._types import ArrayInput, ArrayLike, FloatArray, ScalarInput

GeodesicBackend = Literal["numpy", "pyproj", "rust"]

_PYPROJ_MISSING_MSG: str = (
    'The "pyproj" geodesic backend requires the optional "pyproj" extra: '
    'pip install "dromic[pyproj]"'
)


def _has_pyproj() -> bool:
    """Return True if `pyproj` is available without eagerly importing it."""
    if "pyproj" in sys.modules:
        return sys.modules["pyproj"] is not None
    try:
        return importlib.util.find_spec("pyproj") is not None
    except (ImportError, ValueError):
        return False


def _is_foreign_xp(x: Any) -> bool:
    """Return True if `x` is a non-NumPy Python Array API tensor."""
    if type(x) is _NDARRAY or isinstance(x, _SCALAR_TYPES):
        return False
    return getattr(x, "__array_namespace__", None) is not None and not isinstance(x, _NDARRAY)


_ELLIPSOID_CLS: type[Any] | None = None
_WGS84_INSTANCE: Any = None


def _set_ellipsoid_cls(cls: type[Any], wgs84: Any = None) -> None:
    """Bind `Ellipsoid` class and `WGS84` singleton once at `_ellipsoid` import time."""
    global _ELLIPSOID_CLS, _WGS84_INSTANCE
    _ELLIPSOID_CLS = cls
    if wgs84 is not None:
        _WGS84_INSTANCE = wgs84


def _get_wgs84() -> Any:
    """Return the cached `WGS84` `Ellipsoid` singleton with zero per-call import overhead."""
    w = _WGS84_INSTANCE
    if w is not None:
        return w
    from dromic._ellipsoid import WGS84

    return WGS84


def _validate_ellipsoid(ellipsoid: Any) -> Any:
    """Validate optional `ellipsoid` arg; return `None` for WGS84/None else custom `Ellipsoid`."""
    if ellipsoid is None:
        return None
    cls = _ELLIPSOID_CLS
    if cls is None:
        from dromic._ellipsoid import Ellipsoid as _Ell

        cls = _Ell
    if not isinstance(ellipsoid, cls):
        raise TypeError(
            f"ellipsoid must be a dromic.Ellipsoid or None, got {type(ellipsoid).__name__}."
        )
    return None if ellipsoid._is_wgs84 else ellipsoid


class _GeodesicBundle(NamedTuple):
    """Atomic immutable snapshot of the active geodesic & fused-geometry backend."""

    name: GeodesicBackend
    inv_scalar: Any = None
    dir_scalar: Any = None
    dist_scalar: Any = None
    azi_scalar: Any = None
    inv_fast: Any = None
    dir_fast: Any = None
    dist_fast: Any = None
    azi_fast: Any = None
    inv_batch: Any = None
    dir_batch: Any = None
    dist_batch: Any = None
    azi_batch: Any = None
    inv_full_scalar: Any = None
    inv_full_batch: Any = None
    cdist: Any = None
    pdist: Any = None
    leg_lengths: Any = None
    path_length: Any = None
    intermediate: Any = None
    polygon_area_perimeter: Any = None
    pack_line: Any = None
    pack_line_from_inverse: Any = None
    line_pos_scalar: Any = None
    line_pos_array: Any = None
    line_sample_uniform: Any = None
    pack_ellipsoid_params: Any = None
    ell_inv_scalar: Any = None
    ell_dir_scalar: Any = None
    ell_dist_scalar: Any = None
    ell_azi_scalar: Any = None
    ell_inv_batch: Any = None
    ell_dir_batch: Any = None
    ell_dist_batch: Any = None
    ell_azi_batch: Any = None
    ell_inv_full_scalar: Any = None
    ell_inv_full_batch: Any = None
    ell_cdist: Any = None
    ell_pdist: Any = None
    ell_leg_lengths: Any = None
    ell_path_length: Any = None
    ell_intermediate: Any = None
    ell_pack_line: Any = None
    ell_pack_line_from_inverse: Any = None
    ell_polygon: Any = None
    intersect_scalar: Any = None
    intersect_batch: Any = None
    segment_intersect_scalar: Any = None
    segment_intersect_batch: Any = None
    geod_xtd_scalar: Any = None
    geod_xtd_batch: Any = None
    rhumb_xtd_scalar: Any = None
    rhumb_xtd_batch: Any = None
    geod_nearest_on_path_scalar: Any = None
    geod_nearest_on_path: Any = None
    rhumb_nearest_on_path_full_scalar: Any = None
    rhumb_nearest_on_path_full: Any = None
    table_within_radius_geodesic: Any = None
    table_nearest_k_geodesic: Any = None
    geod_rhumb_intersect_scalar: Any = None
    geod_rhumb_intersect_batch: Any = None
    geod_rhumb_intersect_next_scalar: Any = None
    geod_rhumb_intersect_next_batch: Any = None
    geod_rhumb_intersections_within_scalar: Any = None
    geod_rhumb_seg_intersect_scalar: Any = None
    geod_rhumb_seg_intersect_batch: Any = None
    geod_rhumb_seg_intersections_scalar: Any = None
    ell_geod_rhumb_intersect_scalar: Any = None
    ell_geod_rhumb_intersect_batch: Any = None
    ell_geod_rhumb_intersect_next_scalar: Any = None
    ell_geod_rhumb_intersect_next_batch: Any = None
    ell_geod_rhumb_intersections_within_scalar: Any = None
    ell_geod_rhumb_seg_intersect_scalar: Any = None
    ell_geod_rhumb_seg_intersect_batch: Any = None
    ell_geod_rhumb_seg_intersections_scalar: Any = None
    parallel: bool = True
    parallel_threshold: int = 1024


def _np_pack_ellipsoid_params(
    a: float,
    f: float,
    e2: float,
    rq: float,
    is_sphere: bool,
    c_mu_phi: tuple[float, ...],
    c_chi_phi: tuple[float, ...],
    c_phi_mu: tuple[float, ...],
    c_chi_mu: tuple[float, ...],
) -> FloatArray:
    """Pack ellipsoid fields into the canonical read-only 29-float64 ABI buffer."""
    arr: FloatArray = np.array(
        (
            float(a),
            float(f),
            float(e2),
            float(rq),
            1.0 if is_sphere else 0.0,
            *c_mu_phi,
            *c_chi_phi,
            *c_phi_mu,
            *c_chi_mu,
        ),
        dtype=np.float64,
    )
    arr.flags.writeable = False
    return arr


def _np_inv_batch_wrap(
    la1: Any,
    lo1: Any,
    la2: Any,
    lo2: Any,
    out: Any,
    threads: int | None,
    _parallel: bool,
    _threshold: int,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    return _np_geod_inv_batch(la1, lo1, la2, lo2, out=out, threads=threads)


def _np_dir_batch_wrap(
    la1: Any,
    lo1: Any,
    az1: Any,
    s12: Any,
    out: Any,
    threads: int | None,
    _parallel: bool,
    _threshold: int,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    return _np_geod_dir_batch(la1, lo1, az1, s12, out=out, threads=threads)


def _np_dist_batch_wrap(
    la1: Any,
    lo1: Any,
    la2: Any,
    lo2: Any,
    out: Any,
    threads: int | None,
    _parallel: bool,
    _threshold: int,
) -> FloatArray:
    return _np_geod_dist_batch(la1, lo1, la2, lo2, out=out, threads=threads)


def _np_azi_batch_wrap(
    la1: Any,
    lo1: Any,
    la2: Any,
    lo2: Any,
    out: Any,
    threads: int | None,
    _parallel: bool,
    _threshold: int,
) -> FloatArray:
    return _np_geod_azi_batch(la1, lo1, la2, lo2, out=out, threads=threads)


def _np_cdist_wrap(
    p1: Any,
    p2: Any,
    out: Any,
    _use_par: bool,
    _threshold: int,
    threads: int | None,
) -> FloatArray:
    return _np_geod_cdist(p1, p2, out=out, threads=threads)


def _np_pdist_wrap(
    p: Any,
    condensed: bool,
    out: Any,
    _use_par: bool,
    _threshold: int,
    threads: int | None,
) -> FloatArray:
    return _np_geod_pdist(p, condensed=condensed, out=out, threads=threads)


def _np_leg_lengths_wrap(
    la: Any,
    lo: Any,
    _parallel: bool,
    _threshold: int,
    threads: int | None,
) -> FloatArray:
    return _np_geod_leg_lengths(la, lo, threads=threads)


def _np_path_length_wrap(
    la: Any,
    lo: Any,
    _parallel: bool,
    _threshold: int,
    threads: int | None,
) -> float:
    return _np_geod_path_length(la, lo, threads=threads)


def _np_intermediate_wrap(
    la1: float,
    lo1: float,
    la2: float,
    lo2: float,
    n_points: int | None,
    max_del_s: float | None,
    include_start: bool,
    include_end: bool,
) -> tuple[FloatArray, FloatArray]:
    return _np_geod_intermediate(
        la1,
        lo1,
        la2,
        lo2,
        n_points=n_points,
        max_del_s=max_del_s,
        include_start=include_start,
        include_end=include_end,
    )


def _np_line_pos_array_wrap(
    s12: Any,
    state: FloatArray,
    _parallel: bool,
    _threshold: int,
    threads: int | None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    return _np_geod_line_pos_array(s12, state, threads=threads)


def _np_line_sample_uniform_wrap(
    state: FloatArray,
    n_pts: int,
    step_m: float,
    include_start: bool,
    _parallel: bool,
    _threshold: int,
    threads: int | None,
) -> tuple[FloatArray, FloatArray]:
    return _np_geod_line_sample_uniform(
        state, n_pts, step_m, include_start=include_start, threads=threads
    )


def _np_ell_inv_scalar_wrap(
    la1: float, lo1: float, la2: float, lo2: float, buf: FloatArray
) -> tuple[float, float, float]:
    return _np_geod_inv_ell_scalar(la1, lo1, la2, lo2, a=float(buf[0]), f=float(buf[1]))


def _np_ell_dir_scalar_wrap(
    la1: float, lo1: float, az1: float, dist: float, buf: FloatArray
) -> tuple[float, float, float]:
    return _np_geod_dir_ell_scalar(la1, lo1, az1, dist, a=float(buf[0]), f=float(buf[1]))


def _np_ell_dist_scalar_wrap(
    la1: float, lo1: float, la2: float, lo2: float, buf: FloatArray
) -> float:
    return _np_geod_dist_ell_scalar(la1, lo1, la2, lo2, a=float(buf[0]), f=float(buf[1]))


def _np_ell_azi_scalar_wrap(
    la1: float, lo1: float, la2: float, lo2: float, buf: FloatArray
) -> float:
    return _np_geod_azi_ell_scalar(la1, lo1, la2, lo2, a=float(buf[0]), f=float(buf[1]))


def _np_ell_inv_batch_wrap(
    la1: Any,
    lo1: Any,
    la2: Any,
    lo2: Any,
    buf: FloatArray,
    out: Any,
    threads: int | None,
    _parallel: bool,
    _threshold: int,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    return _np_geod_inv_ell_batch(
        la1, lo1, la2, lo2, a=float(buf[0]), f=float(buf[1]), out=out, threads=threads
    )


def _np_ell_dir_batch_wrap(
    la1: Any,
    lo1: Any,
    az1: Any,
    s12: Any,
    buf: FloatArray,
    out: Any,
    threads: int | None,
    _parallel: bool,
    _threshold: int,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    return _np_geod_dir_ell_batch(
        la1, lo1, az1, s12, a=float(buf[0]), f=float(buf[1]), out=out, threads=threads
    )


def _np_ell_dist_batch_wrap(
    la1: Any,
    lo1: Any,
    la2: Any,
    lo2: Any,
    buf: FloatArray,
    out: Any,
    threads: int | None,
    _parallel: bool,
    _threshold: int,
) -> FloatArray:
    return _np_geod_dist_ell_batch(
        la1, lo1, la2, lo2, a=float(buf[0]), f=float(buf[1]), out=out, threads=threads
    )


def _np_ell_azi_batch_wrap(
    la1: Any,
    lo1: Any,
    la2: Any,
    lo2: Any,
    buf: FloatArray,
    out: Any,
    threads: int | None,
    _parallel: bool,
    _threshold: int,
) -> FloatArray:
    return _np_geod_azi_ell_batch(
        la1, lo1, la2, lo2, a=float(buf[0]), f=float(buf[1]), out=out, threads=threads
    )


def _np_inv_full_batch_wrap(
    la1: Any,
    lo1: Any,
    la2: Any,
    lo2: Any,
    threads: int | None,
    _parallel: bool,
    _threshold: int,
) -> tuple[
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
]:
    return _np_geod_inv_full_batch(la1, lo1, la2, lo2, threads=threads)


def _np_ell_inv_full_scalar_wrap(
    la1: float, lo1: float, la2: float, lo2: float, buf: FloatArray
) -> tuple[float, float, float, float, float, float, float, float]:
    return _np_geod_inv_full_ell_scalar(la1, lo1, la2, lo2, a=float(buf[0]), f=float(buf[1]))


def _np_ell_inv_full_batch_wrap(
    la1: Any,
    lo1: Any,
    la2: Any,
    lo2: Any,
    buf: FloatArray,
    threads: int | None,
    _parallel: bool,
    _threshold: int,
) -> tuple[
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
]:
    return _np_geod_inv_full_ell_batch(
        la1, lo1, la2, lo2, a=float(buf[0]), f=float(buf[1]), threads=threads
    )


def _np_ell_cdist_wrap(
    p1: Any,
    p2: Any,
    buf: FloatArray,
    out: Any,
    _use_par: bool,
    _threshold: int,
    threads: int | None,
) -> FloatArray:
    ell = _np_make_geod_ell_params(float(buf[0]), float(buf[1]))
    return _np_geod_cdist(p1, p2, out=out, threads=threads, ell=ell)


def _np_ell_pdist_wrap(
    p: Any,
    buf: FloatArray,
    condensed: bool,
    out: Any,
    _use_par: bool,
    _threshold: int,
    threads: int | None,
) -> FloatArray:
    ell = _np_make_geod_ell_params(float(buf[0]), float(buf[1]))
    return _np_geod_pdist(p, condensed=condensed, out=out, threads=threads, ell=ell)


def _np_ell_leg_lengths_wrap(
    la: Any,
    lo: Any,
    buf: FloatArray,
    _parallel: bool,
    _threshold: int,
    threads: int | None,
) -> FloatArray:
    ell = _np_make_geod_ell_params(float(buf[0]), float(buf[1]))
    return _np_geod_leg_lengths(la, lo, threads=threads, ell=ell)


def _np_ell_path_length_wrap(
    la: Any,
    lo: Any,
    buf: FloatArray,
    _parallel: bool,
    _threshold: int,
    threads: int | None,
) -> float:
    ell = _np_make_geod_ell_params(float(buf[0]), float(buf[1]))
    return _np_geod_path_length(la, lo, threads=threads, ell=ell)


def _np_ell_intermediate_wrap(
    la1: float,
    lo1: float,
    la2: float,
    lo2: float,
    buf: FloatArray,
    n_points: int | None,
    max_del_s: float | None,
    include_start: bool,
    include_end: bool,
) -> tuple[FloatArray, FloatArray]:
    ell = _np_make_geod_ell_params(float(buf[0]), float(buf[1]))
    return _np_geod_intermediate(
        la1,
        lo1,
        la2,
        lo2,
        n_points=n_points,
        max_del_s=max_del_s,
        include_start=include_start,
        include_end=include_end,
        ell=ell,
    )


def _np_pack_line_from_inv_wrap(
    la1: float, lo1: float, la2: float, lo2: float
) -> tuple[FloatArray, float, float, float]:
    return _np_pack_geod_line_from_inv_full(la1, lo1, la2, lo2)


def _np_ell_pack_line_wrap(la1: float, lo1: float, az1: float, buf: FloatArray) -> FloatArray:
    ell = _np_make_geod_ell_params(float(buf[0]), float(buf[1]))
    return _np_pack_geod_line(la1, lo1, az1, ell=ell)


def _np_ell_pack_line_from_inv_wrap(
    la1: float, lo1: float, la2: float, lo2: float, buf: FloatArray
) -> tuple[FloatArray, float, float, float]:
    ell = _np_make_geod_ell_params(float(buf[0]), float(buf[1]))
    return _np_pack_geod_line_from_inv_full(la1, lo1, la2, lo2, ell=ell)


def _np_polygon_wrap(la: FloatArray, lo: FloatArray, polyline: bool = False) -> tuple[float, float]:
    return _np_geod_polygon(la, lo, polyline=polyline)


def _np_ell_polygon_wrap(
    la: FloatArray, lo: FloatArray, buf: FloatArray, polyline: bool = False
) -> tuple[float, float]:
    return _np_geod_polygon_ell(la, lo, a=float(buf[0]), f=float(buf[1]), polyline=polyline)


_NUMPY_GEODESIC_BUNDLE: _GeodesicBundle = _GeodesicBundle(
    name="numpy",
    inv_scalar=_np_geod_inv_scalar,
    dir_scalar=_np_geod_dir_scalar,
    dist_scalar=_np_geod_dist_scalar,
    azi_scalar=_np_geod_azi_scalar,
    inv_batch=_np_inv_batch_wrap,
    dir_batch=_np_dir_batch_wrap,
    dist_batch=_np_dist_batch_wrap,
    azi_batch=_np_azi_batch_wrap,
    inv_full_scalar=_np_geod_inv_full_scalar,
    inv_full_batch=_np_inv_full_batch_wrap,
    cdist=_np_cdist_wrap,
    pdist=_np_pdist_wrap,
    leg_lengths=_np_leg_lengths_wrap,
    path_length=_np_path_length_wrap,
    intermediate=_np_intermediate_wrap,
    polygon_area_perimeter=_np_polygon_wrap,
    pack_line=_np_pack_geod_line,
    pack_line_from_inverse=_np_pack_line_from_inv_wrap,
    line_pos_scalar=_np_geod_line_pos_scalar,
    line_pos_array=_np_line_pos_array_wrap,
    line_sample_uniform=_np_line_sample_uniform_wrap,
    pack_ellipsoid_params=_np_pack_ellipsoid_params,
    ell_inv_scalar=_np_ell_inv_scalar_wrap,
    ell_dir_scalar=_np_ell_dir_scalar_wrap,
    ell_dist_scalar=_np_ell_dist_scalar_wrap,
    ell_azi_scalar=_np_ell_azi_scalar_wrap,
    ell_inv_batch=_np_ell_inv_batch_wrap,
    ell_dir_batch=_np_ell_dir_batch_wrap,
    ell_dist_batch=_np_ell_dist_batch_wrap,
    ell_azi_batch=_np_ell_azi_batch_wrap,
    ell_inv_full_scalar=_np_ell_inv_full_scalar_wrap,
    ell_inv_full_batch=_np_ell_inv_full_batch_wrap,
    ell_cdist=_np_ell_cdist_wrap,
    ell_pdist=_np_ell_pdist_wrap,
    ell_leg_lengths=_np_ell_leg_lengths_wrap,
    ell_path_length=_np_ell_path_length_wrap,
    ell_intermediate=_np_ell_intermediate_wrap,
    ell_pack_line=_np_ell_pack_line_wrap,
    ell_pack_line_from_inverse=_np_ell_pack_line_from_inv_wrap,
    ell_polygon=_np_ell_polygon_wrap,
)
_PYPROJ_GEODESIC_BUNDLE: _GeodesicBundle = _GeodesicBundle(name="pyproj")
_GeodCtxGetter = Callable[[], _GeodesicBundle | None]


class _GeodesicDispatch(NamedTuple):
    """Immutable snapshot of process-wide geodesic dispatch pointers (swapped atomically)."""

    bundle: _GeodesicBundle
    ctx_getter: _GeodCtxGetter | None
    inv_scalar: Any
    dir_scalar: Any
    dist_scalar: Any
    azi_scalar: Any
    inv_fast: Any
    dir_fast: Any
    dist_fast: Any
    azi_fast: Any


def _make_geod_dispatch(
    bundle: _GeodesicBundle, ctx_getter: _GeodCtxGetter | None
) -> _GeodesicDispatch:
    if ctx_getter is not None:
        return _GeodesicDispatch(
            bundle=bundle,
            ctx_getter=ctx_getter,
            inv_scalar=None,
            dir_scalar=None,
            dist_scalar=None,
            azi_scalar=None,
            inv_fast=None,
            dir_fast=None,
            dist_fast=None,
            azi_fast=None,
        )
    return _GeodesicDispatch(
        bundle=bundle,
        ctx_getter=None,
        inv_scalar=bundle.inv_scalar,
        dir_scalar=bundle.dir_scalar,
        dist_scalar=bundle.dist_scalar,
        azi_scalar=bundle.azi_scalar,
        inv_fast=bundle.inv_fast,
        dir_fast=bundle.dir_fast,
        dist_fast=bundle.dist_fast,
        azi_fast=bundle.azi_fast,
    )


_GEOD_DISPATCH_LOCK = threading.Lock()
_GEOD_DISPATCH: _GeodesicDispatch = _make_geod_dispatch(_NUMPY_GEODESIC_BUNDLE, None)


def _set_geodesic_bundle(bundle: _GeodesicBundle) -> None:
    """Atomically swap the process-wide geodesic backend snapshot."""
    global _GEOD_DISPATCH
    with _GEOD_DISPATCH_LOCK:
        _GEOD_DISPATCH = _make_geod_dispatch(bundle, _GEOD_DISPATCH.ctx_getter)


def _set_geodesic_context_getter(getter: _GeodCtxGetter | None) -> None:
    """Install (or clear with `None`) the active-context `_GeodesicBundle` getter atomically."""
    global _GEOD_DISPATCH
    with _GEOD_DISPATCH_LOCK:
        _GEOD_DISPATCH = _make_geod_dispatch(_GEOD_DISPATCH.bundle, getter)


def _active_geodesic_bundle() -> _GeodesicBundle:
    """Return the innermost scoped `_GeodesicBundle`, else the process-wide default."""
    d = _GEOD_DISPATCH
    getter = d.ctx_getter
    if getter is not None:
        b = getter()
        if b is not None:
            return b
    return d.bundle


class _PyprojState(NamedTuple):
    """Atomic immutable snapshot of lazily initialized `pyproj.Geod` bindings."""

    geod: Any
    inv: Callable[..., Any]
    fwd: Callable[..., Any]
    intermediate_ceil_flags: Any
    intermediate_default_flags: Any


_GEOD_INIT_LOCK = threading.Lock()
_PYPROJ_STATE: _PyprojState | None = None


def _make_coincident_safe_inv(raw_inv: Callable[..., Any]) -> Callable[..., Any]:
    """Clamp coincident-point distance to exact `0.0` on platforms where PROJ FMA drifts."""

    def _coincident_mask(
        lon1: FloatArray, lat1: FloatArray, lon2: FloatArray, lat2: FloatArray
    ) -> _BoolArray | None:
        with np.errstate(invalid="ignore", over="ignore"):
            same_lat: _BoolArray = (lat1 == lat2) & (lat1 >= -90.0) & (lat1 <= 90.0)
            if not bool(same_lat.any()):
                return None
            fin_lon: _BoolArray = np.isfinite(lon1) & np.isfinite(lon2)
            r1 = rem360_ieee(np.where(fin_lon, lon1, 0.0))
            r2 = rem360_ieee(np.where(fin_lon, lon2, 0.0))
            same_lon: _BoolArray = (
                (lon1 == lon2) | (np.abs(lat1) == 90.0) | (rem360_ieee(r2 - r1) == 0.0)
            )
            coinc: _BoolArray = same_lat & fin_lon & same_lon
            return coinc if bool(coinc.any()) else None

    def _safe_inv(
        lon1: Any,
        lat1: Any,
        lon2: Any,
        lat2: Any,
        radians: bool = False,
        inplace: bool = False,
        return_back_azimuth: bool = True,
    ) -> Any:
        if (
            type(lon1) is float
            and type(lat1) is float
            and type(lon2) is float
            and type(lat2) is float
        ):
            az1, az2, dist = raw_inv(lon1, lat1, lon2, lat2, radians, inplace, return_back_azimuth)
            if (
                not radians
                and dist != 0.0
                and lat1 == lat2
                and -90.0 <= lat1 <= 90.0
                and _isfinite(lon1)
                and _isfinite(lon2)
                and (
                    lon1 == lon2
                    or abs(lat1) == 90.0
                    or math.remainder(
                        math.remainder(lon2, 360.0) - math.remainder(lon1, 360.0), 360.0
                    )
                    == 0.0
                )
            ):
                dist = 0.0
            return az1, az2, dist

        if (
            not radians
            and isinstance(lon1, _NDARRAY)
            and isinstance(lat1, _NDARRAY)
            and isinstance(lon2, _NDARRAY)
            and isinstance(lat2, _NDARRAY)
        ):
            coinc = _coincident_mask(lon1, lat1, lon2, lat2) if inplace else None
            az1_a, az2_a, dist_a = raw_inv(
                lon1, lat1, lon2, lat2, radians, inplace, return_back_azimuth
            )
            if not inplace:
                coinc = _coincident_mask(lon1, lat1, lon2, lat2)
            if coinc is not None:
                dist_a[coinc & np.isfinite(dist_a)] = 0.0
            return az1_a, az2_a, dist_a

        return raw_inv(lon1, lat1, lon2, lat2, radians, inplace, return_back_azimuth)

    return _safe_inv


def _ensure_pyproj_state() -> _PyprojState:
    """Lazily import `pyproj` and atomically publish WGS84 `Geod` bindings."""
    global _PYPROJ_STATE
    st = _PYPROJ_STATE
    if st is not None:
        return st
    with _GEOD_INIT_LOCK:
        st = _PYPROJ_STATE
        if st is None:
            try:
                import pyproj
                from pyproj.enums import GeodIntermediateFlag
            except ImportError as exc:
                raise ImportError(_PYPROJ_MISSING_MSG) from exc

            geod = pyproj.Geod(ellps="WGS84")
            raw_inv = geod.inv
            geod_inv = (
                _make_coincident_safe_inv(raw_inv)
                if raw_inv(-120.0, 35.0, -120.0, 35.0, False, False, False)[2] != 0.0
                else raw_inv
            )
            st = _PyprojState(
                geod=geod,
                inv=geod_inv,
                fwd=geod.fwd,
                intermediate_ceil_flags=GeodIntermediateFlag.NPTS_CEIL,
                intermediate_default_flags=GeodIntermediateFlag.DEFAULT,
            )
            _PYPROJ_STATE = st
    return st


def _ensure_pyproj() -> Any:
    """Lazily import `pyproj` and return the WGS84 `pyproj.Geod` singleton."""
    return _ensure_pyproj_state().geod


def _get_geod_inv() -> Callable[..., Any]:
    st = _PYPROJ_STATE
    return st.inv if st is not None else _ensure_pyproj_state().inv


def _get_geod_fwd() -> Callable[..., Any]:
    st = _PYPROJ_STATE
    return st.fwd if st is not None else _ensure_pyproj_state().fwd


def _np_geod_inv(
    lon1: Any,
    lat1: Any,
    lon2: Any,
    lat2: Any,
    radians: bool = False,
    inplace: bool = False,
    return_back_azimuth: bool = False,
) -> Any:
    """Drop-in `pyproj.Geod.inv` adapter backed by pure-NumPy Karney (zero `pyproj` import)."""
    if type(lon1) is float and type(lat1) is float and type(lon2) is float and type(lat2) is float:
        return _np_geod_inv_scalar(lat1, lon1, lat2, lon2)
    if (
        isinstance(lon1, _SCALAR_TYPES)
        and isinstance(lat1, _SCALAR_TYPES)
        and isinstance(lon2, _SCALAR_TYPES)
        and isinstance(lat2, _SCALAR_TYPES)
    ):
        return _np_geod_inv_scalar(float(lat1), float(lon1), float(lat2), float(lon2))
    if inplace:
        return _np_geod_inv_batch(lat1, lon1, lat2, lon2, out=(lon1, lat1, lon2))
    return _np_geod_inv_batch(lat1, lon1, lat2, lon2)


def _np_geod_fwd(
    lon1: Any,
    lat1: Any,
    az1: Any,
    s12: Any,
    radians: bool = False,
    inplace: bool = False,
    return_back_azimuth: bool = False,
) -> Any:
    """Drop-in `pyproj.Geod.fwd` adapter backed by pure-NumPy Karney (zero `pyproj` import)."""
    if type(lon1) is float and type(lat1) is float and type(az1) is float and type(s12) is float:
        la2, lo2, az2 = _np_geod_dir_scalar(lat1, lon1, az1, s12)
        return lo2, la2, az2
    if (
        isinstance(lon1, _SCALAR_TYPES)
        and isinstance(lat1, _SCALAR_TYPES)
        and isinstance(az1, _SCALAR_TYPES)
        and isinstance(s12, _SCALAR_TYPES)
    ):
        la2, lo2, az2 = _np_geod_dir_scalar(float(lat1), float(lon1), float(az1), float(s12))
        return lo2, la2, az2
    if inplace:
        _np_geod_dir_batch(lat1, lon1, az1, s12, out=(lat1, lon1, az1))
        return lon1, lat1, az1
    la2_a, lo2_a, az2_a = _np_geod_dir_batch(lat1, lon1, az1, s12)
    return lo2_a, la2_a, az2_a


def _active_geod_inv_fwd() -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Return `(inv_fn, fwd_fn)` for geometry solvers without importing `pyproj` in `'numpy'`."""
    gb = _active_geodesic_bundle()
    if gb.name == "numpy":
        return _np_geod_inv, _np_geod_fwd
    st = _ensure_pyproj_state()
    return st.inv, st.fwd


_isfinite = math.isfinite
_NAN: float = math.nan
_F64_DTYPE = np.dtype(np.float64)
_F32_DTYPE = np.dtype(np.float32)
_NDARRAY = np.ndarray
_SCALAR_TYPES = (int, float, np.floating, np.integer)


def _promote_geod(x: Any) -> NDArray[Any]:
    """float64/float32 ndarrays pass through zero-copy; MaskedArray & Arrow nulls fill with NaN."""
    if type(x) is _NDARRAY and (x.dtype == _F64_DTYPE or x.dtype == _F32_DTYPE):
        res: NDArray[Any] = x
        return res
    if isinstance(x, np.ma.MaskedArray):
        return np.asarray(np.ma.filled(x.astype(np.float64), np.nan), dtype=np.float64)
    if not isinstance(x, (_NDARRAY, list, tuple)):
        arrow_arr = _from_arrow_1d_float64(x)
        if arrow_arr is not None:
            return arrow_arr
    return np.asarray(x, dtype=np.float64)


_TINY_1D_GEOD_THRESHOLD: int = 12
_TINY_1D_GEOD_DIR_THRESHOLD: int = 10
_XTD_BATCH_THRESHOLD: int = 8
_INTERSECT_BATCH_THRESHOLD: int = 8
_DEFAULT_GEOD_THREAD_THRESHOLD: int = 16_384
_DIST_TILE: int = 32_768
_PDIST_STREAM_THRESHOLD: int = 256
_um_min: Callable[..., Any] = np.minimum.reduce
_um_max: Callable[..., Any] = np.maximum.reduce
_R_MEAN: float = 6_371_008.7714150598
_DEG2RAD: float = math.pi / 180.0
_ECEF_ONE_M_E2: float = 1.0 - WGS84_E2
_SCHUR_R_MIN: float = (WGS84_B * WGS84_B) / WGS84_A
_SCHUR_TWO_R_MIN: float = 2.0 * _SCHUR_R_MIN
_SCHUR_CHORD_CUTOFF: float = 12_500_000.0
_PREFILTER_SLACK_M: float = 1e-5
_SEG_TOL_M: float = 1e-6
_SEG_AMBIG_DIST: float = 0.45 * math.pi * _R_MEAN
_XTD_SCAN_POINTS: tuple[float, ...] = (
    -20_000_000.0,
    -15_000_000.0,
    -10_000_000.0,
    -5_000_000.0,
    5_000_000.0,
    10_000_000.0,
    15_000_000.0,
    20_000_000.0,
)

_BoolArray = np.ndarray[Any, np.dtype[np.bool_]]

_GEOD_THREADS_LOCK = threading.Lock()
_GEOD_THREADS_CONFIG: tuple[int, int] = (1, _DEFAULT_GEOD_THREAD_THRESHOLD)


def get_geodesic_threads() -> tuple[int, int]:
    """Return `(workers, threshold)` for multi-threaded geodesic batch execution (`pyproj`)."""
    return _GEOD_THREADS_CONFIG


def set_geodesic_threads(workers: int, *, threshold: int = 16_384) -> None:
    """Configure GIL-free multi-threaded geodesic batch execution in `'pyproj'` mode.

    When `geodesic_backend='rust'` is active, batch parallelism is governed by Rayon via
    `set_geodesic_backend('rust', parallel=..., parallel_threshold=...)` or per-call `threads=`.

    Parameters
    ----------
    workers : int
        Number of worker threads (`>= 1`). `1` (default) disables threading.
    threshold : int, default 16_384
        Minimum element count (`>= 1`) required to dispatch across worker threads.
    """
    global _GEOD_THREADS_CONFIG
    if isinstance(workers, bool) or workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers!r}.")
    if isinstance(threshold, bool) or threshold < 1:
        raise ValueError(f"threshold must be >= 1, got {threshold!r}.")
    with _GEOD_THREADS_LOCK:
        _GEOD_THREADS_CONFIG = (int(workers), int(threshold))


def _wrap360_geod_inplace(arr: FloatArray, mask: np.ndarray[Any, np.dtype[np.bool_]]) -> None:
    """In-place `[0, 360)` wrap for Karney C azimuth outputs in `[-180, 180]`."""
    np.less(arr, 0.0, out=mask)
    np.add(arr, 360.0, out=arr, where=mask)
    np.greater_equal(arr, 360.0, out=mask)
    np.copyto(arr, 0.0, where=mask)
    np.add(arr, 0.0, out=arr)


def _wrap_lon180_geod_inplace(arr: FloatArray, mask: np.ndarray[Any, np.dtype[np.bool_]]) -> None:
    """In-place `[-180, 180)` wrap for Karney C longitude outputs in `[-180, 180]`."""
    np.greater_equal(arr, 180.0, out=mask)
    np.copyto(arr, -180.0, where=mask)
    np.add(arr, 0.0, out=arr)


def _can_reuse_owned_f64(buf: FloatArray, orig: Any, *others: FloatArray) -> bool:
    """Return True if `buf` is a freshly promoted owned float64 buffer safe to mutate in-place."""
    if (
        buf is orig
        or not buf.flags.owndata
        or not buf.flags.c_contiguous
        or not buf.flags.aligned
        or not buf.flags.writeable
    ):
        return False
    return all(buf is not o and not np.may_share_memory(buf, o) for o in others)


def _geodesic_inverse_tiny_1d(
    lat1: FloatArray, lon1: FloatArray, lat2: FloatArray, lon2: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Scalar `memoryview` loop avoiding NumPy ufunc dispatch overhead for `1 <= N <= 12`."""
    n = lat1.shape[0]
    out_az1 = np.empty(n, dtype=np.float64)
    out_az2 = np.empty(n, dtype=np.float64)
    out_s12 = np.empty(n, dtype=np.float64)
    b_la1: Any = lat1
    b_lo1: Any = lon1
    b_la2: Any = lat2
    b_lo2: Any = lon2
    b_az1: Any = out_az1
    b_az2: Any = out_az2
    b_s12: Any = out_s12
    mv_la1: Any = memoryview(b_la1)
    mv_lo1: Any = memoryview(b_lo1)
    mv_la2: Any = memoryview(b_la2)
    mv_lo2: Any = memoryview(b_lo2)
    mv_az1: Any = memoryview(b_az1)
    mv_az2: Any = memoryview(b_az2)
    mv_s12: Any = memoryview(b_s12)
    geod_inv = _get_geod_inv()
    isfinite = _isfinite
    nan = _NAN
    for i in range(n):
        la1: float = mv_la1[i]
        lo1: float = mv_lo1[i]
        la2: float = mv_la2[i]
        lo2: float = mv_lo2[i]
        if not (-90.0 <= la1 <= 90.0 and -90.0 <= la2 <= 90.0 and isfinite(lo1) and isfinite(lo2)):
            mv_az1[i] = nan
            mv_az2[i] = nan
            mv_s12[i] = nan
            continue
        az1: float
        az2: float
        dist: float
        az1, az2, dist = geod_inv(lo1, la1, lo2, la2, False, False, False)
        if az1 < 0.0:
            az1 += 360.0
            if az1 >= 360.0:
                az1 = 0.0
        elif az1 == 0.0:
            az1 = 0.0
        if az2 < 0.0:
            az2 += 360.0
            if az2 >= 360.0:
                az2 = 0.0
        elif az2 == 0.0:
            az2 = 0.0
        if dist == 0.0:
            dist = 0.0
        mv_az1[i] = az1
        mv_az2[i] = az2
        mv_s12[i] = dist
    return out_az1, out_az2, out_s12


def _geodesic_direct_tiny_1d(
    lat1: FloatArray, lon1: FloatArray, azi1: FloatArray, s12: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Scalar `memoryview` loop avoiding NumPy ufunc dispatch overhead for `1 <= N <= 10`."""
    n = lat1.shape[0]
    out_lat2 = np.empty(n, dtype=np.float64)
    out_lon2 = np.empty(n, dtype=np.float64)
    out_az2 = np.empty(n, dtype=np.float64)
    b_la1: Any = lat1
    b_lo1: Any = lon1
    b_az1: Any = azi1
    b_s12: Any = s12
    b_la2: Any = out_lat2
    b_lo2: Any = out_lon2
    b_az2: Any = out_az2
    mv_la1: Any = memoryview(b_la1)
    mv_lo1: Any = memoryview(b_lo1)
    mv_az1: Any = memoryview(b_az1)
    mv_s12: Any = memoryview(b_s12)
    mv_la2: Any = memoryview(b_la2)
    mv_lo2: Any = memoryview(b_lo2)
    mv_az2: Any = memoryview(b_az2)
    geod_fwd = _get_geod_fwd()
    isfinite = _isfinite
    nan = _NAN
    for i in range(n):
        la1: float = mv_la1[i]
        lo1: float = mv_lo1[i]
        az1: float = mv_az1[i]
        dist: float = mv_s12[i]
        if not (-90.0 <= la1 <= 90.0 and isfinite(lo1) and isfinite(az1) and isfinite(dist)):
            mv_la2[i] = nan
            mv_lo2[i] = nan
            mv_az2[i] = nan
            continue
        lo2: float
        la2: float
        az2: float
        lo2, la2, az2 = geod_fwd(lo1, la1, az1, dist, False, False, False)
        if la2 == 0.0:
            la2 = 0.0
        if lo2 >= 180.0:
            lo2 = -180.0
        elif lo2 == 0.0:
            lo2 = 0.0
        if az2 < 0.0:
            az2 += 360.0
            if az2 >= 360.0:
                az2 = 0.0
        elif az2 == 0.0:
            az2 = 0.0
        mv_la2[i] = la2
        mv_lo2[i] = lo2
        mv_az2[i] = az2
    return out_lat2, out_lon2, out_az2


def _inv_geod_chunk(
    az1: FloatArray,
    az2: FloatArray,
    s12: FloatArray,
    lat2: FloatArray,
    mask: np.ndarray[Any, np.dtype[np.bool_]],
) -> None:
    _get_geod_inv()(az1, az2, s12, lat2, False, True, False)
    _wrap360_geod_inplace(az1, mask)
    _wrap360_geod_inplace(az2, mask)
    np.add(s12, 0.0, out=s12)


def _dir_geod_chunk(
    lon2: FloatArray,
    lat2: FloatArray,
    az2: FloatArray,
    s12: FloatArray,
    mask: np.ndarray[Any, np.dtype[np.bool_]],
) -> None:
    _get_geod_fwd()(lon2, lat2, az2, s12, False, True, False)
    np.add(lat2, 0.0, out=lat2)
    _wrap_lon180_geod_inplace(lon2, mask)
    _wrap360_geod_inplace(az2, mask)


def _run_geod_inv_parallel(
    out_az1: FloatArray,
    out_az2: FloatArray,
    out_s12: FloatArray,
    s_lat2: FloatArray,
    m2: np.ndarray[Any, np.dtype[np.bool_]],
    workers: int,
) -> None:
    _ensure_pyproj()
    n = out_az1.size
    actual_workers = min(workers, n)
    v_az1 = out_az1.ravel()
    v_az2 = out_az2.ravel()
    v_s12 = out_s12.ravel()
    v_lat2 = s_lat2.ravel()
    v_m2 = m2.ravel()
    ranges = [
        ((i * n) // actual_workers, ((i + 1) * n) // actual_workers) for i in range(actual_workers)
    ]

    def _run(bounds: tuple[int, int]) -> None:
        lo, hi = bounds
        _inv_geod_chunk(v_az1[lo:hi], v_az2[lo:hi], v_s12[lo:hi], v_lat2[lo:hi], v_m2[lo:hi])

    run_in_pool(_run, ranges)


def _run_geod_dir_parallel(
    out_lon2: FloatArray,
    out_lat2: FloatArray,
    out_az2: FloatArray,
    s_s12: FloatArray,
    m2: np.ndarray[Any, np.dtype[np.bool_]],
    workers: int,
) -> None:
    _ensure_pyproj()
    n = out_lon2.size
    actual_workers = min(workers, n)
    v_lon2 = out_lon2.ravel()
    v_lat2 = out_lat2.ravel()
    v_az2 = out_az2.ravel()
    v_s12 = s_s12.ravel()
    v_m2 = m2.ravel()
    ranges = [
        ((i * n) // actual_workers, ((i + 1) * n) // actual_workers) for i in range(actual_workers)
    ]

    def _run(bounds: tuple[int, int]) -> None:
        lo, hi = bounds
        _dir_geod_chunk(v_lon2[lo:hi], v_lat2[lo:hi], v_az2[lo:hi], v_s12[lo:hi], v_m2[lo:hi])

    run_in_pool(_run, ranges)


def _fast_broadcast_batch(
    a: ArrayLike, b: ArrayLike, c: ArrayLike, d: ArrayLike
) -> tuple[bool, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Bypass `broadcast_float64` when all four inputs are matched-shape float64 ndarrays."""
    if (
        type(a) is _NDARRAY
        and type(b) is _NDARRAY
        and type(c) is _NDARRAY
        and type(d) is _NDARRAY
        and a.dtype == _F64_DTYPE
        and b.dtype == _F64_DTYPE
        and c.dtype == _F64_DTYPE
        and d.dtype == _F64_DTYPE
        and a.shape == b.shape == c.shape == d.shape
    ):
        return a.ndim == 0, a, b, c, d
    return broadcast_float64(a, b, c, d)


def _valid_inv_inplace(
    la1: FloatArray,
    lo1: FloatArray,
    la2: FloatArray,
    lo2: FloatArray,
    m1: np.ndarray[Any, np.dtype[np.bool_]],
    m2: np.ndarray[Any, np.dtype[np.bool_]],
) -> bool:
    """Zero-float64-temp, overflow-safe domain mask into `m1`; returns `all_valid`."""
    np.greater_equal(la1, -90.0, out=m1)
    np.less_equal(la1, 90.0, out=m2)
    np.logical_and(m1, m2, out=m1)
    np.greater_equal(la2, -90.0, out=m2)
    np.logical_and(m1, m2, out=m1)
    np.less_equal(la2, 90.0, out=m2)
    np.logical_and(m1, m2, out=m1)
    np.isfinite(lo1, out=m2)
    np.logical_and(m1, m2, out=m1)
    np.isfinite(lo2, out=m2)
    np.logical_and(m1, m2, out=m1)
    return bool(m1.all())


def _valid_dir_inplace(
    la1: FloatArray,
    lo1: FloatArray,
    az: FloatArray,
    s12: FloatArray,
    m1: np.ndarray[Any, np.dtype[np.bool_]],
    m2: np.ndarray[Any, np.dtype[np.bool_]],
) -> bool:
    """Zero-float64-temp, overflow-safe domain mask into `m1`; returns `all_valid`."""
    np.greater_equal(la1, -90.0, out=m1)
    np.less_equal(la1, 90.0, out=m2)
    np.logical_and(m1, m2, out=m1)
    np.isfinite(lo1, out=m2)
    np.logical_and(m1, m2, out=m1)
    np.isfinite(az, out=m2)
    np.logical_and(m1, m2, out=m1)
    np.isfinite(s12, out=m2)
    np.logical_and(m1, m2, out=m1)
    return bool(m1.all())


def _check_out_array(buf: Any, shape: tuple[int, ...], name: str) -> FloatArray:
    """Validate a caller-provided `out` buffer (float64, C-contiguous, writeable, exact shape)."""
    if not isinstance(buf, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(buf).__name__}.")
    if buf.dtype != _F64_DTYPE:
        raise TypeError(f"{name} must have dtype float64, got {buf.dtype}.")
    if buf.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {buf.shape}.")
    if not buf.flags.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous.")
    if not buf.flags.writeable:
        raise ValueError(f"{name} must be writeable.")
    res: FloatArray = buf
    return res


def _check_out_tuple(out: Any, shape: tuple[int, ...], k: int) -> tuple[FloatArray, ...]:
    """Validate a `k`-tuple of non-overlapping `out` buffers."""
    if not isinstance(out, (tuple, list)):
        raise TypeError(f"out must be a tuple of {k} numpy.ndarrays, got {type(out).__name__}.")
    if len(out) != k:
        raise ValueError(f"out must contain exactly {k} arrays, got {len(out)}.")
    bufs = tuple(_check_out_array(b, shape, f"out[{i}]") for i, b in enumerate(out))
    for i in range(k):
        for j in range(i + 1, k):
            if np.may_share_memory(bufs[i], bufs[j]):
                raise ValueError(f"out[{i}] and out[{j}] must not share memory.")
    return bufs


def _dealias_inputs(
    inputs: tuple[FloatArray, ...], outs: tuple[FloatArray, ...]
) -> tuple[FloatArray, ...]:
    """Copy any input that shares memory with an `out` buffer before outputs are written."""
    res: list[FloatArray] = []
    for a in inputs:
        if any(np.may_share_memory(a, o) for o in outs):
            a = np.array(a, dtype=np.float64, order="C", copy=True)
        res.append(a)
    return tuple(res)


def _effective_workers(threads: int | None, n: int) -> int:
    cfg_workers, threshold = _GEOD_THREADS_CONFIG
    eff_workers = cfg_workers if threads is None else int(threads)
    return eff_workers if (eff_workers > 1 and n >= threshold) else 1


def _check_threads(threads: int | None) -> None:
    if threads is not None and (isinstance(threads, bool) or threads < 1):
        raise ValueError(f"threads must be >= 1, got {threads!r}.")


def _geodesic_inverse_out(
    lat1: Any, lon1: Any, lat2: Any, lon2: Any, out: Any, threads: int | None
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Batch inverse geodesic writing into caller-provided `out=(azi1, azi2, s12)` buffers."""
    is_scalar, la1, lo1, la2, lo2 = broadcast_float64(lat1, lon1, lat2, lon2)
    if is_scalar:
        raise ValueError("out= is not supported for scalar or 0-D inputs.")
    shape = la1.shape
    o1, o2, o3 = _check_out_tuple(out, shape, 3)
    la1, lo1, la2, lo2 = _dealias_inputs((la1, lo1, la2, lo2), (o1, o2, o3))
    n = la1.size
    if n == 0:
        return o1, o2, o3

    m1 = np.empty(shape, dtype=np.bool_)
    m2 = np.empty(shape, dtype=np.bool_)
    all_valid = _valid_inv_inplace(la1, lo1, la2, lo2, m1, m2)
    np.copyto(o1, lo1)
    np.copyto(o2, la1)
    np.copyto(o3, lo2)
    if all_valid and la2.flags.c_contiguous and la2.flags.aligned and la2.flags.writeable:
        s_lat2 = la2
    else:
        s_lat2 = np.array(la2, dtype=np.float64, order="C", copy=True)
    if not all_valid:
        np.logical_not(m1, out=m2)
        np.copyto(o1, 0.0, where=m2)
        np.copyto(o2, 0.0, where=m2)
        np.copyto(o3, 0.0, where=m2)
        np.copyto(s_lat2, 0.0, where=m2)

    workers = _effective_workers(threads, n)
    if workers > 1:
        _run_geod_inv_parallel(o1, o2, o3, s_lat2, m2, workers)
    else:
        _inv_geod_chunk(o1, o2, o3, s_lat2, m2)

    if not all_valid:
        np.logical_not(m1, out=m2)
        np.copyto(o1, _NAN, where=m2)
        np.copyto(o2, _NAN, where=m2)
        np.copyto(o3, _NAN, where=m2)
    return o1, o2, o3


def _geodesic_direct_out(
    lat1: Any, lon1: Any, azi1: Any, s12: Any, out: Any, threads: int | None
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Batch direct geodesic writing into caller-provided `out=(lat2, lon2, azi2)` buffers."""
    is_scalar, la1, lo1, az1, ds = broadcast_float64(lat1, lon1, azi1, s12)
    if is_scalar:
        raise ValueError("out= is not supported for scalar or 0-D inputs.")
    shape = la1.shape
    o_lat, o_lon, o_az = _check_out_tuple(out, shape, 3)
    la1, lo1, az1, ds = _dealias_inputs((la1, lo1, az1, ds), (o_lat, o_lon, o_az))
    n = la1.size
    if n == 0:
        return o_lat, o_lon, o_az

    m1 = np.empty(shape, dtype=np.bool_)
    m2 = np.empty(shape, dtype=np.bool_)
    all_valid = _valid_dir_inplace(la1, lo1, az1, ds, m1, m2)
    np.copyto(o_lon, lo1)
    np.copyto(o_lat, la1)
    np.copyto(o_az, az1)
    if all_valid and ds.flags.c_contiguous and ds.flags.aligned and ds.flags.writeable:
        s_s12 = ds
    else:
        s_s12 = np.array(ds, dtype=np.float64, order="C", copy=True)
    if not all_valid:
        np.logical_not(m1, out=m2)
        np.copyto(o_lon, 0.0, where=m2)
        np.copyto(o_lat, 0.0, where=m2)
        np.copyto(o_az, 0.0, where=m2)
        np.copyto(s_s12, 0.0, where=m2)

    workers = _effective_workers(threads, n)
    if workers > 1:
        _run_geod_dir_parallel(o_lon, o_lat, o_az, s_s12, m2, workers)
    else:
        _dir_geod_chunk(o_lon, o_lat, o_az, s_s12, m2)

    if not all_valid:
        np.logical_not(m1, out=m2)
        np.copyto(o_lat, _NAN, where=m2)
        np.copyto(o_lon, _NAN, where=m2)
        np.copyto(o_az, _NAN, where=m2)
    return o_lat, o_lon, o_az


def _flat_slice(src: FloatArray, flat_view: FloatArray | None, lo: int, hi: int) -> FloatArray:
    """Return elements `[lo, hi)` of `src` in C order (zero-copy view when contiguous)."""
    if flat_view is not None:
        return flat_view[lo:hi]
    res: FloatArray = src.flat[lo:hi]
    return res


def _distance_range(
    srcs: tuple[FloatArray, FloatArray, FloatArray, FloatArray],
    views: tuple[FloatArray | None, FloatArray | None, FloatArray | None, FloatArray | None],
    o_flat: FloatArray,
    lo: int,
    hi: int,
) -> None:
    """Distance-only inverse over flat range `[lo, hi)` using reusable 32K scratch tiles."""
    tile = min(_DIST_TILE, hi - lo)
    sa = np.empty(tile, dtype=np.float64)
    sb = np.empty(tile, dtype=np.float64)
    sc = np.empty(tile, dtype=np.float64)
    k1: _BoolArray = np.empty(tile, dtype=np.bool_)
    k2: _BoolArray = np.empty(tile, dtype=np.bool_)
    la1, lo1, la2, lo2 = srcs
    v_la1, v_lo1, v_la2, v_lo2 = views
    for t0 in range(lo, hi, tile):
        t1 = min(t0 + tile, hi)
        m = t1 - t0
        a = sa[:m]
        b = sb[:m]
        c = sc[:m]
        o = o_flat[t0:t1]
        m1 = k1[:m]
        m2 = k2[:m]
        np.copyto(a, _flat_slice(lo1, v_lo1, t0, t1))
        np.copyto(b, _flat_slice(la1, v_la1, t0, t1))
        np.copyto(c, _flat_slice(la2, v_la2, t0, t1))
        np.copyto(o, _flat_slice(lo2, v_lo2, t0, t1))
        all_valid = _valid_inv_inplace(b, a, c, o, m1, m2)
        if not all_valid:
            np.logical_not(m1, out=m2)
            np.copyto(a, 0.0, where=m2)
            np.copyto(b, 0.0, where=m2)
            np.copyto(c, 0.0, where=m2)
            np.copyto(o, 0.0, where=m2)
        _get_geod_inv()(a, b, o, c, False, True, False)
        np.add(o, 0.0, out=o)
        if not all_valid:
            np.copyto(o, _NAN, where=m2)


def _azimuth_range(
    srcs: tuple[FloatArray, FloatArray, FloatArray, FloatArray],
    views: tuple[FloatArray | None, FloatArray | None, FloatArray | None, FloatArray | None],
    o_flat: FloatArray,
    lo: int,
    hi: int,
) -> None:
    """Azimuth-only inverse over flat range `[lo, hi)` using reusable 32K scratch tiles."""
    tile = min(_DIST_TILE, hi - lo)
    sa = np.empty(tile, dtype=np.float64)
    sb = np.empty(tile, dtype=np.float64)
    sc = np.empty(tile, dtype=np.float64)
    k1: _BoolArray = np.empty(tile, dtype=np.bool_)
    k2: _BoolArray = np.empty(tile, dtype=np.bool_)
    la1, lo1, la2, lo2 = srcs
    v_la1, v_lo1, v_la2, v_lo2 = views
    for t0 in range(lo, hi, tile):
        t1 = min(t0 + tile, hi)
        m = t1 - t0
        a = sa[:m]
        b = sb[:m]
        c = sc[:m]
        o = o_flat[t0:t1]
        m1 = k1[:m]
        m2 = k2[:m]
        np.copyto(o, _flat_slice(lo1, v_lo1, t0, t1))
        np.copyto(a, _flat_slice(la1, v_la1, t0, t1))
        np.copyto(b, _flat_slice(lo2, v_lo2, t0, t1))
        np.copyto(c, _flat_slice(la2, v_la2, t0, t1))
        all_valid = _valid_inv_inplace(a, o, c, b, m1, m2)
        if not all_valid:
            np.logical_not(m1, out=m2)
            np.copyto(o, 0.0, where=m2)
            np.copyto(a, 0.0, where=m2)
            np.copyto(b, 0.0, where=m2)
            np.copyto(c, 0.0, where=m2)
        _get_geod_inv()(o, a, b, c, False, True, False)
        _wrap360_geod_inplace(o, m2)
        if not all_valid:
            np.logical_not(m1, out=m2)
            np.copyto(o, _NAN, where=m2)


def geodesic_inverse_scalar(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> tuple[float, float, float]:
    """Solve the scalar WGS84 inverse geodesic problem, returning native Python floats."""
    d = _GEOD_DISPATCH
    if (
        (rs_fn := d.inv_scalar) is not None
        and type(lat1) is float
        and type(lon1) is float
        and type(lat2) is float
        and type(lon2) is float
    ):
        res_rs: tuple[float, float, float] = rs_fn(lat1, lon1, lat2, lon2)
        return res_rs

    if (
        type(lat1) is not float
        or type(lon1) is not float
        or type(lat2) is not float
        or type(lon2) is not float
    ):
        lat1, lon1, lat2, lon2 = float(lat1), float(lon1), float(lat2), float(lon2)

    gb = d.bundle if d.ctx_getter is None else _active_geodesic_bundle()
    if gb.inv_scalar is not None:
        res_g: tuple[float, float, float] = gb.inv_scalar(lat1, lon1, lat2, lon2)
        return res_g

    if not (
        -90.0 <= lat1 <= 90.0 and -90.0 <= lat2 <= 90.0 and _isfinite(lon1) and _isfinite(lon2)
    ):
        return _NAN, _NAN, _NAN

    az1: float
    az2: float
    dist: float
    az1, az2, dist = _get_geod_inv()(lon1, lat1, lon2, lat2, False, False, False)

    if az1 < 0.0:
        az1 += 360.0
        if az1 >= 360.0:
            az1 = 0.0
    elif az1 == 0.0:
        az1 = 0.0

    if az2 < 0.0:
        az2 += 360.0
        if az2 >= 360.0:
            az2 = 0.0
    elif az2 == 0.0:
        az2 = 0.0

    if dist == 0.0:
        dist = 0.0

    return az1, az2, dist


def geodesic_direct_scalar(
    lat1: float, lon1: float, azi1: float, s12: float
) -> tuple[float, float, float]:
    """Solve the scalar WGS84 direct geodesic problem, returning native Python floats."""
    d = _GEOD_DISPATCH
    if (
        (rs_fn := d.dir_scalar) is not None
        and type(lat1) is float
        and type(lon1) is float
        and type(azi1) is float
        and type(s12) is float
    ):
        res_rs: tuple[float, float, float] = rs_fn(lat1, lon1, azi1, s12)
        return res_rs

    if (
        type(lat1) is not float
        or type(lon1) is not float
        or type(azi1) is not float
        or type(s12) is not float
    ):
        lat1, lon1, azi1, s12 = float(lat1), float(lon1), float(azi1), float(s12)

    gb = d.bundle if d.ctx_getter is None else _active_geodesic_bundle()
    if gb.dir_scalar is not None:
        res_g: tuple[float, float, float] = gb.dir_scalar(lat1, lon1, azi1, s12)
        return res_g

    if not (-90.0 <= lat1 <= 90.0 and _isfinite(lon1) and _isfinite(azi1) and _isfinite(s12)):
        return _NAN, _NAN, _NAN

    lon2: float
    lat2: float
    az2: float
    lon2, lat2, az2 = _get_geod_fwd()(lon1, lat1, azi1, s12, False, False, False)

    if lat2 == 0.0:
        lat2 = 0.0

    if lon2 >= 180.0:
        lon2 = -180.0
    elif lon2 == 0.0:
        lon2 = 0.0

    if az2 < 0.0:
        az2 += 360.0
        if az2 >= 360.0:
            az2 = 0.0
    elif az2 == 0.0:
        az2 = 0.0

    return lat2, lon2, az2


def geodesic_distance_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Solve the scalar WGS84 inverse geodesic distance `s12` (meters) as a native float."""
    d = _GEOD_DISPATCH
    if (
        (rs_fn := d.dist_scalar) is not None
        and type(lat1) is float
        and type(lon1) is float
        and type(lat2) is float
        and type(lon2) is float
    ):
        res_rs: float = rs_fn(lat1, lon1, lat2, lon2)
        return res_rs

    if (
        type(lat1) is not float
        or type(lon1) is not float
        or type(lat2) is not float
        or type(lon2) is not float
    ):
        lat1, lon1, lat2, lon2 = float(lat1), float(lon1), float(lat2), float(lon2)

    gb = d.bundle if d.ctx_getter is None else _active_geodesic_bundle()
    if gb.dist_scalar is not None:
        res_g: float = gb.dist_scalar(lat1, lon1, lat2, lon2)
        return res_g

    if not (
        -90.0 <= lat1 <= 90.0 and -90.0 <= lat2 <= 90.0 and _isfinite(lon1) and _isfinite(lon2)
    ):
        return _NAN

    dist: float = _get_geod_inv()(lon1, lat1, lon2, lat2, False, False, False)[2]
    return 0.0 if dist == 0.0 else dist


def geodesic_azimuth_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Solve the scalar WGS84 initial geodesic azimuth (degrees in `[0, 360)`) as a native float."""
    d = _GEOD_DISPATCH
    if (
        (rs_fn := d.azi_scalar) is not None
        and type(lat1) is float
        and type(lon1) is float
        and type(lat2) is float
        and type(lon2) is float
    ):
        res_rs: float = rs_fn(lat1, lon1, lat2, lon2)
        return res_rs

    if (
        type(lat1) is not float
        or type(lon1) is not float
        or type(lat2) is not float
        or type(lon2) is not float
    ):
        lat1, lon1, lat2, lon2 = float(lat1), float(lon1), float(lat2), float(lon2)

    gb = d.bundle if d.ctx_getter is None else _active_geodesic_bundle()
    if gb.azi_scalar is not None:
        res_g: float = gb.azi_scalar(lat1, lon1, lat2, lon2)
        return res_g

    if not (
        -90.0 <= lat1 <= 90.0 and -90.0 <= lat2 <= 90.0 and _isfinite(lon1) and _isfinite(lon2)
    ):
        return _NAN

    az1: float = _get_geod_inv()(lon1, lat1, lon2, lat2, False, False, False)[0]
    if az1 < 0.0:
        az1 += 360.0
        if az1 >= 360.0:
            az1 = 0.0
    elif az1 == 0.0:
        az1 = 0.0
    return az1


def geodesic_inverse_full_scalar(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> tuple[float, float, float, float, float, float, float, float]:
    """Solve the scalar WGS84 Karney differential inverse geodesic problem.

    Returns native Python floats ``(azi1, azi2, s12, a12, m12, M12, M21, S12)`` where:
    - ``azi1``, ``azi2``: forward azimuths at endpoints in ``[0, 360)`` degrees,
    - ``s12``: geodesic distance in meters,
    - ``a12``: spherical arc length on the auxiliary sphere in degrees,
    - ``m12``: reduced length in meters,
    - ``M12``, ``M21``: dimensionless geodesic scales,
    - ``S12``: signed area under the geodesic segment in square meters.
    """
    la1 = lat1 if type(lat1) is float else float(lat1)
    lo1 = lon1 if type(lon1) is float else float(lon1)
    la2 = lat2 if type(lat2) is float else float(lat2)
    lo2 = lon2 if type(lon2) is float else float(lon2)
    gb = _active_geodesic_bundle()
    if gb.inv_full_scalar is not None:
        res: tuple[float, float, float, float, float, float, float, float] = gb.inv_full_scalar(
            la1, lo1, la2, lo2
        )
        return res
    return _np_geod_inv_full_scalar(la1, lo1, la2, lo2)


@overload
def geodesic_inverse_full(
    lat1: ScalarInput,
    lon1: ScalarInput,
    lat2: ScalarInput,
    lon2: ScalarInput,
    *,
    threads: int | None = None,
) -> tuple[float, float, float, float, float, float, float, float]: ...


@overload
def geodesic_inverse_full(
    lat1: ArrayInput,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    threads: int | None = None,
) -> tuple[
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
]: ...


@overload
def geodesic_inverse_full(
    lat1: ArrayLike,
    lon1: ArrayInput,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    threads: int | None = None,
) -> tuple[
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
]: ...


@overload
def geodesic_inverse_full(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayInput,
    lon2: ArrayLike,
    *,
    threads: int | None = None,
) -> tuple[
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
]: ...


@overload
def geodesic_inverse_full(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayInput,
    *,
    threads: int | None = None,
) -> tuple[
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
]: ...


@overload
def geodesic_inverse_full(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    threads: int | None = None,
) -> (
    tuple[float, float, float, float, float, float, float, float]
    | tuple[
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
    ]
): ...


def geodesic_inverse_full(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
    *,
    threads: int | None = None,
) -> Any:
    """Solve the WGS84 Karney differential inverse geodesic problem for scalars or arrays.

    Returns ``(azi1, azi2, s12, a12, m12, M12, M21, S12)`` — forward azimuths in ``[0, 360)``,
    distance ``s12`` (m), spherical arc length ``a12`` (deg), reduced length ``m12`` (m),
    geodesic scales ``M12`` and ``M21``, and area under geodesic ``S12`` (m^2).
    """
    _check_threads(threads)
    if type(lat1) is float and type(lon1) is float and type(lat2) is float and type(lon2) is float:
        return geodesic_inverse_full_scalar(lat1, lon1, lat2, lon2)
    if (
        isinstance(lat1, _SCALAR_TYPES)
        and isinstance(lon1, _SCALAR_TYPES)
        and isinstance(lat2, _SCALAR_TYPES)
        and isinstance(lon2, _SCALAR_TYPES)
    ):
        return geodesic_inverse_full_scalar(float(lat1), float(lon1), float(lat2), float(lon2))

    la1 = _promote_geod(lat1)
    lo1 = _promote_geod(lon1)
    la2 = _promote_geod(lat2)
    lo2 = _promote_geod(lon2)
    if la1.ndim == 0 and lo1.ndim == 0 and la2.ndim == 0 and lo2.ndim == 0:
        return geodesic_inverse_full_scalar(
            float(la1.item()), float(lo1.item()), float(la2.item()), float(lo2.item())
        )
    gb = _active_geodesic_bundle()
    if gb.inv_full_batch is not None:
        return gb.inv_full_batch(
            la1,
            lo1,
            la2,
            lo2,
            None if threads is None else int(threads),
            gb.parallel,
            gb.parallel_threshold,
        )
    return _np_geod_inv_full_batch(la1, lo1, la2, lo2, threads=threads)


@overload
def geodesic_inverse(
    lat1: ScalarInput,
    lon1: ScalarInput,
    lat2: ScalarInput,
    lon2: ScalarInput,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[float, float, float]: ...


@overload
def geodesic_inverse(
    lat1: ArrayInput,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_inverse(
    lat1: ArrayLike,
    lon1: ArrayInput,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_inverse(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayInput,
    lon2: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_inverse(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayInput,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_inverse(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[float, float, float] | tuple[FloatArray, FloatArray, FloatArray]: ...


def geodesic_inverse(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> Any:
    """Solve the WGS84 inverse geodesic problem.

    Parameters
    ----------
    lat1, lon1 : float or array_like
        Start point latitude and longitude in degrees (supports NumPy arrays and
        Python Array API tensors such as JAX, PyTorch, CuPy, and Dask).
    lat2, lon2 : float or array_like
        End point latitude and longitude in degrees.
    out : tuple of 3 ndarray of float64, optional
        Preallocated C-contiguous writeable output buffers of the broadcast shape (in
        return order), filled in-place and returned (NumPy array inputs only).
    threads : int or None, optional
        Override worker thread count (`>= 1`) for GIL-free batch execution when
        array size meets the configured threshold. Defaults to `get_geodesic_threads()`.

    Returns
    -------
    azi1, azi2, s12 : float or ndarray of float64
        Forward azimuth at start (`azi1`), forward azimuth at end (`azi2`) in
        degrees clockwise from true North in `[0, 360)`, and geodesic distance
        `s12` in meters.

    Examples
    --------
    >>> import dromic
    >>> az1, az2, s12 = dromic.geodesic_inverse(0.0, 0.0, 0.0, 1.0)
    >>> (round(az1, 6), round(az2, 6), round(s12, 2))
    (90.0, 90.0, 111319.49)
    """
    d = _GEOD_DISPATCH
    # Fast 4-arg matched Rust ndarray path (zero dispatch tax when no scope is active)
    if (
        out is None
        and threads is None
        and type(lat1) is _NDARRAY
        and type(lon1) is _NDARRAY
        and type(lat2) is _NDARRAY
        and type(lon2) is _NDARRAY
        and (rs_fast := d.inv_fast) is not None
    ):
        return rs_fast(lat1, lon1, lat2, lon2)

    # Tier 1: exact Python float fast path (inlined to avoid extra call frame)
    if type(lat1) is float and type(lon1) is float and type(lat2) is float and type(lon2) is float:
        if threads is not None and (isinstance(threads, bool) or threads < 1):
            raise ValueError(f"threads must be >= 1, got {threads!r}.")
        if out is not None:
            raise ValueError("out= is not supported for scalar or 0-D inputs.")
        if (rs_s := d.inv_scalar) is not None:
            res_s: tuple[float, float, float] = rs_s(lat1, lon1, lat2, lon2)
            return res_s
        if d.ctx_getter is not None:
            return geodesic_inverse_scalar(lat1, lon1, lat2, lon2)
        if not (
            -90.0 <= lat1 <= 90.0 and -90.0 <= lat2 <= 90.0 and _isfinite(lon1) and _isfinite(lon2)
        ):
            return _NAN, _NAN, _NAN
        az1: float
        az2: float
        dist: float
        az1, az2, dist = _get_geod_inv()(lon1, lat1, lon2, lat2, False, False, False)
        if az1 < 0.0:
            az1 += 360.0
            if az1 >= 360.0:
                az1 = 0.0
        elif az1 == 0.0:
            az1 = 0.0
        if az2 < 0.0:
            az2 += 360.0
            if az2 >= 360.0:
                az2 = 0.0
        elif az2 == 0.0:
            az2 = 0.0
        if dist == 0.0:
            dist = 0.0
        return az1, az2, dist

    if _is_foreign_xp(lat1) or _is_foreign_xp(lon1) or _is_foreign_xp(lat2) or _is_foreign_xp(lon2):
        if out is not None:
            raise ValueError("out= is only supported for NumPy ndarray inputs.")
        if threads is not None:
            raise ValueError("threads= is only supported for NumPy ndarray inputs.")
        return geodesic_inverse_array_api(lat1, lon1, lat2, lon2)

    if threads is not None and (isinstance(threads, bool) or threads < 1):
        raise ValueError(f"threads must be >= 1, got {threads!r}.")

    gb = d.bundle if d.ctx_getter is None else _active_geodesic_bundle()
    if gb.inv_batch is not None:
        if (
            isinstance(lat1, _SCALAR_TYPES)
            and isinstance(lon1, _SCALAR_TYPES)
            and isinstance(lat2, _SCALAR_TYPES)
            and isinstance(lon2, _SCALAR_TYPES)
        ):
            if out is not None:
                raise ValueError("out= is not supported for scalar or 0-D inputs.")
            res_sc: tuple[float, float, float] = gb.inv_scalar(
                float(lat1), float(lon1), float(lat2), float(lon2)
            )
            return res_sc
        la1_r = _promote_geod(lat1)
        lo1_r = _promote_geod(lon1)
        la2_r = _promote_geod(lat2)
        lo2_r = _promote_geod(lon2)
        if la1_r.ndim == 0 and lo1_r.ndim == 0 and la2_r.ndim == 0 and lo2_r.ndim == 0:
            if out is not None:
                raise ValueError("out= is not supported for scalar or 0-D inputs.")
            res_0d: tuple[float, float, float] = gb.inv_scalar(
                float(la1_r.item()), float(lo1_r.item()), float(la2_r.item()), float(lo2_r.item())
            )
            return res_0d
        res_rb: tuple[FloatArray, FloatArray, FloatArray] = gb.inv_batch(
            la1_r,
            lo1_r,
            la2_r,
            lo2_r,
            out,
            None if threads is None else int(threads),
            gb.parallel,
            gb.parallel_threshold,
        )
        return res_rb

    if out is not None:
        return _geodesic_inverse_out(lat1, lon1, lat2, lon2, out, threads)

    # Tier 2: numeric scalars (int, float, np.floating, np.integer)
    if (
        isinstance(lat1, _SCALAR_TYPES)
        and isinstance(lon1, _SCALAR_TYPES)
        and isinstance(lat2, _SCALAR_TYPES)
        and isinstance(lon2, _SCALAR_TYPES)
    ):
        return geodesic_inverse_scalar(float(lat1), float(lon1), float(lat2), float(lon2))

    # Tier 3: mixed scalars / 0-D ndarrays
    if (
        (isinstance(lat1, _SCALAR_TYPES) or (isinstance(lat1, _NDARRAY) and lat1.ndim == 0))
        and (isinstance(lon1, _SCALAR_TYPES) or (isinstance(lon1, _NDARRAY) and lon1.ndim == 0))
        and (isinstance(lat2, _SCALAR_TYPES) or (isinstance(lat2, _NDARRAY) and lat2.ndim == 0))
        and (isinstance(lon2, _SCALAR_TYPES) or (isinstance(lon2, _NDARRAY) and lon2.ndim == 0))
    ):
        return geodesic_inverse_scalar(
            float(lat1.item()) if isinstance(lat1, _NDARRAY) else float(lat1),
            float(lon1.item()) if isinstance(lon1, _NDARRAY) else float(lon1),
            float(lat2.item()) if isinstance(lat2, _NDARRAY) else float(lat2),
            float(lon2.item()) if isinstance(lon2, _NDARRAY) else float(lon2),
        )

    is_scalar, lat1_b, lon1_b, lat2_b, lon2_b = _fast_broadcast_batch(lat1, lon1, lat2, lon2)
    if is_scalar:
        return geodesic_inverse_scalar(
            float(lat1_b[()]), float(lon1_b[()]), float(lat2_b[()]), float(lon2_b[()])
        )

    orig_shape = lat1_b.shape
    n = lat1_b.size
    if n == 0:
        empty = np.empty(orig_shape, dtype=np.float64)
        return empty, empty.copy(), empty.copy()

    if (
        lat1_b.ndim == 1
        and n <= _TINY_1D_GEOD_THRESHOLD
        and lat1_b.flags.c_contiguous
        and lon1_b.flags.c_contiguous
        and lat2_b.flags.c_contiguous
        and lon2_b.flags.c_contiguous
        and lat1_b.flags.aligned
        and lon1_b.flags.aligned
        and lat2_b.flags.aligned
        and lon2_b.flags.aligned
        and lat1_b.dtype.isnative
        and lon1_b.dtype.isnative
        and lat2_b.dtype.isnative
        and lon2_b.dtype.isnative
    ):
        return _geodesic_inverse_tiny_1d(lat1_b, lon1_b, lat2_b, lon2_b)

    cfg_workers, threshold = _GEOD_THREADS_CONFIG
    eff_workers = cfg_workers if threads is None else int(threads)
    if eff_workers <= 1 or n < threshold:
        out_az1, out_az2, out_s12 = _get_geod_inv()(
            lon1_b, lat1_b, lon2_b, lat2_b, False, False, False
        )
        s_max = float(_um_max(out_s12, None))
        az1_min = float(_um_min(out_az1, None))
        az2_min = float(_um_min(out_az2, None))
        has_nan = math.isnan(s_max) or math.isnan(az1_min) or math.isnan(az2_min)
        mask: _BoolArray | None = None
        if has_nan or az1_min < 0.0:
            mask = np.empty(orig_shape, dtype=np.bool_)
            _wrap360_geod_inplace(out_az1, mask)
        else:
            np.add(out_az1, 0.0, out=out_az1)
        if has_nan or az2_min < 0.0:
            if mask is None:
                mask = np.empty(orig_shape, dtype=np.bool_)
            _wrap360_geod_inplace(out_az2, mask)
        else:
            np.add(out_az2, 0.0, out=out_az2)
        np.add(out_s12, 0.0, out=out_s12)
        if has_nan:
            if mask is None:
                mask = np.empty(orig_shape, dtype=np.bool_)
            np.isnan(out_s12, out=mask)
            np.copyto(out_az1, _NAN, where=mask)
            np.copyto(out_az2, _NAN, where=mask)
        return out_az1, out_az2, out_s12

    m1 = np.empty(orig_shape, dtype=np.bool_)
    m2 = np.empty(orig_shape, dtype=np.bool_)
    all_valid = _valid_inv_inplace(lat1_b, lon1_b, lat2_b, lon2_b, m1, m2)

    if all_valid:
        out_az1 = (
            lon1_b
            if _can_reuse_owned_f64(lon1_b, lon1, lat1_b, lon2_b, lat2_b)
            else np.array(lon1_b, dtype=np.float64, order="C", copy=True)
        )
        out_az2 = (
            lat1_b
            if _can_reuse_owned_f64(lat1_b, lat1, out_az1, lon2_b, lat2_b)
            else np.array(lat1_b, dtype=np.float64, order="C", copy=True)
        )
        out_s12 = (
            lon2_b
            if _can_reuse_owned_f64(lon2_b, lon2, out_az1, out_az2, lat2_b)
            else np.array(lon2_b, dtype=np.float64, order="C", copy=True)
        )
        # pyproj's PyBuffWriteManager requires writeable C-contiguous even for read-only lat2
        if (
            lat2_b.flags.c_contiguous
            and lat2_b.flags.aligned
            and lat2_b.flags.writeable
            and lat2_b is not out_az1
            and lat2_b is not out_az2
            and lat2_b is not out_s12
            and not np.may_share_memory(lat2_b, out_az1)
            and not np.may_share_memory(lat2_b, out_az2)
            and not np.may_share_memory(lat2_b, out_s12)
        ):
            s_lat2 = lat2_b
        else:
            s_lat2 = np.array(lat2_b, dtype=np.float64, order="C", copy=True)
    else:
        out_az1 = np.where(m1, lon1_b, 0.0)
        out_az2 = np.where(m1, lat1_b, 0.0)
        out_s12 = np.where(m1, lon2_b, 0.0)
        s_lat2 = np.where(m1, lat2_b, 0.0)

    _run_geod_inv_parallel(out_az1, out_az2, out_s12, s_lat2, m2, eff_workers)

    if not all_valid:
        np.logical_not(m1, out=m2)
        np.copyto(out_az1, _NAN, where=m2)
        np.copyto(out_az2, _NAN, where=m2)
        np.copyto(out_s12, _NAN, where=m2)

    return out_az1, out_az2, out_s12


@overload
def geodesic_direct(
    lat1: ScalarInput,
    lon1: ScalarInput,
    azi1: ScalarInput,
    s12: ScalarInput,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[float, float, float]: ...


@overload
def geodesic_direct(
    lat1: ArrayInput,
    lon1: ArrayLike,
    azi1: ArrayLike,
    s12: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_direct(
    lat1: ArrayLike,
    lon1: ArrayInput,
    azi1: ArrayLike,
    s12: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_direct(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi1: ArrayInput,
    s12: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_direct(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi1: ArrayLike,
    s12: ArrayInput,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_direct(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi1: ArrayLike,
    s12: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[float, float, float] | tuple[FloatArray, FloatArray, FloatArray]: ...


def geodesic_direct(
    lat1: Any,
    lon1: Any,
    azi1: Any,
    s12: Any,
    *,
    out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> Any:
    """Solve the WGS84 direct geodesic problem.

    Parameters
    ----------
    lat1, lon1 : float or array_like
        Start point latitude and longitude in degrees (supports NumPy arrays and
        Python Array API tensors such as JAX, PyTorch, CuPy, and Dask).
    azi1 : float or array_like
        Initial forward azimuth in degrees clockwise from true North.
    s12 : float or array_like
        Signed geodesic distance in meters.
    out : tuple of 3 ndarray of float64, optional
        Preallocated C-contiguous writeable output buffers of the broadcast shape (in
        return order), filled in-place and returned (NumPy array inputs only).
    threads : int or None, optional
        Override worker thread count (`>= 1`) for GIL-free batch execution when
        array size meets the configured threshold. Defaults to `get_geodesic_threads()`.

    Returns
    -------
    lat2, lon2, azi2 : float or ndarray of float64
        Destination latitude in `[-90, 90]`, longitude in `[-180, 180)`, and
        forward azimuth at destination (`azi2`) in `[0, 360)`.

    Examples
    --------
    >>> import dromic
    >>> lat2, lon2, az2 = dromic.geodesic_direct(0.0, 0.0, 90.0, 111319.49079327357)
    >>> (round(lat2, 6), round(lon2, 6), round(az2, 6))
    (0.0, 1.0, 90.0)
    """
    d = _GEOD_DISPATCH
    # Fast 4-arg matched Rust ndarray path (zero dispatch tax when no scope is active)
    if (
        out is None
        and threads is None
        and type(lat1) is _NDARRAY
        and type(lon1) is _NDARRAY
        and type(azi1) is _NDARRAY
        and type(s12) is _NDARRAY
        and (rs_fast := d.dir_fast) is not None
    ):
        return rs_fast(lat1, lon1, azi1, s12)

    # Tier 1: exact Python float fast path (inlined to avoid extra call frame)
    if type(lat1) is float and type(lon1) is float and type(azi1) is float and type(s12) is float:
        if threads is not None and (isinstance(threads, bool) or threads < 1):
            raise ValueError(f"threads must be >= 1, got {threads!r}.")
        if out is not None:
            raise ValueError("out= is not supported for scalar or 0-D inputs.")
        if (rs_s := d.dir_scalar) is not None:
            res_s: tuple[float, float, float] = rs_s(lat1, lon1, azi1, s12)
            return res_s
        if d.ctx_getter is not None:
            return geodesic_direct_scalar(lat1, lon1, azi1, s12)
        if not (-90.0 <= lat1 <= 90.0 and _isfinite(lon1) and _isfinite(azi1) and _isfinite(s12)):
            return _NAN, _NAN, _NAN
        lon2: float
        lat2: float
        az2: float
        lon2, lat2, az2 = _get_geod_fwd()(lon1, lat1, azi1, s12, False, False, False)
        if lat2 == 0.0:
            lat2 = 0.0
        if lon2 >= 180.0:
            lon2 = -180.0
        elif lon2 == 0.0:
            lon2 = 0.0
        if az2 < 0.0:
            az2 += 360.0
            if az2 >= 360.0:
                az2 = 0.0
        elif az2 == 0.0:
            az2 = 0.0
        return lat2, lon2, az2

    if _is_foreign_xp(lat1) or _is_foreign_xp(lon1) or _is_foreign_xp(azi1) or _is_foreign_xp(s12):
        if out is not None:
            raise ValueError("out= is only supported for NumPy ndarray inputs.")
        if threads is not None:
            raise ValueError("threads= is only supported for NumPy ndarray inputs.")
        return geodesic_direct_array_api(lat1, lon1, azi1, s12)

    if threads is not None and (isinstance(threads, bool) or threads < 1):
        raise ValueError(f"threads must be >= 1, got {threads!r}.")

    gb = d.bundle if d.ctx_getter is None else _active_geodesic_bundle()
    if gb.dir_batch is not None:
        if (
            isinstance(lat1, _SCALAR_TYPES)
            and isinstance(lon1, _SCALAR_TYPES)
            and isinstance(azi1, _SCALAR_TYPES)
            and isinstance(s12, _SCALAR_TYPES)
        ):
            if out is not None:
                raise ValueError("out= is not supported for scalar or 0-D inputs.")
            res_sc: tuple[float, float, float] = gb.dir_scalar(
                float(lat1), float(lon1), float(azi1), float(s12)
            )
            return res_sc
        la1_r = _promote_geod(lat1)
        lo1_r = _promote_geod(lon1)
        az1_r = _promote_geod(azi1)
        s12_r = _promote_geod(s12)
        if la1_r.ndim == 0 and lo1_r.ndim == 0 and az1_r.ndim == 0 and s12_r.ndim == 0:
            if out is not None:
                raise ValueError("out= is not supported for scalar or 0-D inputs.")
            res_0d: tuple[float, float, float] = gb.dir_scalar(
                float(la1_r.item()), float(lo1_r.item()), float(az1_r.item()), float(s12_r.item())
            )
            return res_0d
        res_rb: tuple[FloatArray, FloatArray, FloatArray] = gb.dir_batch(
            la1_r,
            lo1_r,
            az1_r,
            s12_r,
            out,
            None if threads is None else int(threads),
            gb.parallel,
            gb.parallel_threshold,
        )
        return res_rb

    if out is not None:
        return _geodesic_direct_out(lat1, lon1, azi1, s12, out, threads)

    # Tier 2: numeric scalars (int, float, np.floating, np.integer)
    if (
        isinstance(lat1, _SCALAR_TYPES)
        and isinstance(lon1, _SCALAR_TYPES)
        and isinstance(azi1, _SCALAR_TYPES)
        and isinstance(s12, _SCALAR_TYPES)
    ):
        return geodesic_direct_scalar(float(lat1), float(lon1), float(azi1), float(s12))

    # Tier 3: mixed scalars / 0-D ndarrays
    if (
        (isinstance(lat1, _SCALAR_TYPES) or (isinstance(lat1, _NDARRAY) and lat1.ndim == 0))
        and (isinstance(lon1, _SCALAR_TYPES) or (isinstance(lon1, _NDARRAY) and lon1.ndim == 0))
        and (isinstance(azi1, _SCALAR_TYPES) or (isinstance(azi1, _NDARRAY) and azi1.ndim == 0))
        and (isinstance(s12, _SCALAR_TYPES) or (isinstance(s12, _NDARRAY) and s12.ndim == 0))
    ):
        return geodesic_direct_scalar(
            float(lat1.item()) if isinstance(lat1, _NDARRAY) else float(lat1),
            float(lon1.item()) if isinstance(lon1, _NDARRAY) else float(lon1),
            float(azi1.item()) if isinstance(azi1, _NDARRAY) else float(azi1),
            float(s12.item()) if isinstance(s12, _NDARRAY) else float(s12),
        )

    is_scalar, lat1_b, lon1_b, azi1_b, s12_b = _fast_broadcast_batch(lat1, lon1, azi1, s12)
    if is_scalar:
        return geodesic_direct_scalar(
            float(lat1_b[()]), float(lon1_b[()]), float(azi1_b[()]), float(s12_b[()])
        )

    orig_shape = lat1_b.shape
    n = lat1_b.size
    if n == 0:
        empty = np.empty(orig_shape, dtype=np.float64)
        return empty, empty.copy(), empty.copy()

    if (
        lat1_b.ndim == 1
        and n <= _TINY_1D_GEOD_DIR_THRESHOLD
        and lat1_b.flags.c_contiguous
        and lon1_b.flags.c_contiguous
        and azi1_b.flags.c_contiguous
        and s12_b.flags.c_contiguous
        and lat1_b.flags.aligned
        and lon1_b.flags.aligned
        and azi1_b.flags.aligned
        and s12_b.flags.aligned
        and lat1_b.dtype.isnative
        and lon1_b.dtype.isnative
        and azi1_b.dtype.isnative
        and s12_b.dtype.isnative
    ):
        return _geodesic_direct_tiny_1d(lat1_b, lon1_b, azi1_b, s12_b)

    cfg_workers, threshold = _GEOD_THREADS_CONFIG
    eff_workers = cfg_workers if threads is None else int(threads)
    if eff_workers <= 1 or n < threshold:
        out_lon2, out_lat2, out_az2 = _get_geod_fwd()(
            lon1_b, lat1_b, azi1_b, s12_b, False, False, False
        )
        lo_max = float(_um_max(out_lon2, None))
        az2_min = float(_um_min(out_az2, None))
        has_nan = math.isnan(lo_max) or math.isnan(az2_min)
        mask: _BoolArray | None = None
        np.add(out_lat2, 0.0, out=out_lat2)
        if has_nan or lo_max >= 180.0:
            mask = np.empty(orig_shape, dtype=np.bool_)
            _wrap_lon180_geod_inplace(out_lon2, mask)
        else:
            np.add(out_lon2, 0.0, out=out_lon2)
        if has_nan or az2_min < 0.0:
            if mask is None:
                mask = np.empty(orig_shape, dtype=np.bool_)
            _wrap360_geod_inplace(out_az2, mask)
        else:
            np.add(out_az2, 0.0, out=out_az2)
        if has_nan:
            if mask is None:
                mask = np.empty(orig_shape, dtype=np.bool_)
            np.isnan(out_lon2, out=mask)
            np.copyto(out_lat2, _NAN, where=mask)
            np.copyto(out_az2, _NAN, where=mask)
        return out_lat2, out_lon2, out_az2

    m1 = np.empty(orig_shape, dtype=np.bool_)
    m2 = np.empty(orig_shape, dtype=np.bool_)
    all_valid = _valid_dir_inplace(lat1_b, lon1_b, azi1_b, s12_b, m1, m2)

    if all_valid:
        out_lon2 = (
            lon1_b
            if _can_reuse_owned_f64(lon1_b, lon1, lat1_b, azi1_b, s12_b)
            else np.array(lon1_b, dtype=np.float64, order="C", copy=True)
        )
        out_lat2 = (
            lat1_b
            if _can_reuse_owned_f64(lat1_b, lat1, out_lon2, azi1_b, s12_b)
            else np.array(lat1_b, dtype=np.float64, order="C", copy=True)
        )
        out_az2 = (
            azi1_b
            if _can_reuse_owned_f64(azi1_b, azi1, out_lon2, out_lat2, s12_b)
            else np.array(azi1_b, dtype=np.float64, order="C", copy=True)
        )
        if (
            s12_b.flags.c_contiguous
            and s12_b.flags.aligned
            and s12_b.flags.writeable
            and s12_b is not out_lon2
            and s12_b is not out_lat2
            and s12_b is not out_az2
            and not np.may_share_memory(s12_b, out_lon2)
            and not np.may_share_memory(s12_b, out_lat2)
            and not np.may_share_memory(s12_b, out_az2)
        ):
            s_s12 = s12_b
        else:
            s_s12 = np.array(s12_b, dtype=np.float64, order="C", copy=True)
    else:
        out_lon2 = np.where(m1, lon1_b, 0.0)
        out_lat2 = np.where(m1, lat1_b, 0.0)
        out_az2 = np.where(m1, azi1_b, 0.0)
        s_s12 = np.where(m1, s12_b, 0.0)

    _run_geod_dir_parallel(out_lon2, out_lat2, out_az2, s_s12, m2, eff_workers)

    if not all_valid:
        np.logical_not(m1, out=m2)
        np.copyto(out_lat2, _NAN, where=m2)
        np.copyto(out_lon2, _NAN, where=m2)
        np.copyto(out_az2, _NAN, where=m2)

    return out_lat2, out_lon2, out_az2


@overload
def geodesic_distance(
    lat1: ScalarInput,
    lon1: ScalarInput,
    lat2: ScalarInput,
    lon2: ScalarInput,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> float: ...


@overload
def geodesic_distance(
    lat1: ArrayInput,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray: ...


@overload
def geodesic_distance(
    lat1: ArrayLike,
    lon1: ArrayInput,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray: ...


@overload
def geodesic_distance(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayInput,
    lon2: ArrayLike,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray: ...


@overload
def geodesic_distance(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayInput,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray: ...


@overload
def geodesic_distance(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> float | FloatArray: ...


def geodesic_distance(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> Any:
    """Solve the WGS84 inverse geodesic problem returning only the distance `s12` (meters).

    Bit-identical to `geodesic_inverse(...)[2]`, but large batches discard the azimuths
    into reusable 32K-element scratch tiles, cutting output memory by ~67%.

    Parameters
    ----------
    lat1, lon1, lat2, lon2 : float or array_like
        Start and end point latitudes/longitudes in degrees (supports NumPy arrays and
        Python Array API tensors such as JAX, PyTorch, CuPy, and Dask).
    out : ndarray of float64, optional
        Preallocated C-contiguous writeable output of the broadcast shape (NumPy inputs only).
    threads : int or None, optional
        Override worker thread count (`>= 1`) for GIL-free batch execution.

    Returns
    -------
    s12 : float or ndarray of float64
        Geodesic distance in meters (`NaN` for invalid domain inputs).

    Examples
    --------
    >>> import dromic
    >>> round(dromic.geodesic_distance(0.0, 0.0, 0.0, 1.0), 2)
    111319.49
    """
    d = _GEOD_DISPATCH
    # Tier 1: exact Python float fast path (inlined to avoid extra call frame)
    if (
        threads is None
        and out is None
        and type(lat1) is float
        and type(lon1) is float
        and type(lat2) is float
        and type(lon2) is float
    ):
        if (rs_s := d.dist_scalar) is not None:
            res_s: float = rs_s(lat1, lon1, lat2, lon2)
            return res_s
        if d.ctx_getter is not None:
            return geodesic_distance_scalar(lat1, lon1, lat2, lon2)
        if not (
            -90.0 <= lat1 <= 90.0 and -90.0 <= lat2 <= 90.0 and _isfinite(lon1) and _isfinite(lon2)
        ):
            return _NAN
        dist: float = _get_geod_inv()(lon1, lat1, lon2, lat2, False, False, False)[2]
        return 0.0 if dist == 0.0 else dist

    if (
        out is None
        and threads is None
        and type(lat1) is _NDARRAY
        and type(lon1) is _NDARRAY
        and type(lat2) is _NDARRAY
        and type(lon2) is _NDARRAY
        and (rs_fast := d.dist_fast) is not None
    ):
        return rs_fast(lat1, lon1, lat2, lon2)

    if _is_foreign_xp(lat1) or _is_foreign_xp(lon1) or _is_foreign_xp(lat2) or _is_foreign_xp(lon2):
        if out is not None:
            raise ValueError("out= is only supported for NumPy ndarray inputs.")
        if threads is not None:
            raise ValueError("threads= is only supported for NumPy ndarray inputs.")
        return geodesic_distance_array_api(lat1, lon1, lat2, lon2)

    _check_threads(threads)

    if type(lat1) is float and type(lon1) is float and type(lat2) is float and type(lon2) is float:
        if out is not None:
            raise ValueError("out= is not supported for scalar or 0-D inputs.")
        return geodesic_distance_scalar(lat1, lon1, lat2, lon2)

    gb = d.bundle if d.ctx_getter is None else _active_geodesic_bundle()
    if gb.dist_batch is not None:
        if (
            isinstance(lat1, _SCALAR_TYPES)
            and isinstance(lon1, _SCALAR_TYPES)
            and isinstance(lat2, _SCALAR_TYPES)
            and isinstance(lon2, _SCALAR_TYPES)
        ):
            if out is not None:
                raise ValueError("out= is not supported for scalar or 0-D inputs.")
            res_sc: float = gb.dist_scalar(float(lat1), float(lon1), float(lat2), float(lon2))
            return res_sc
        la1_r = _promote_geod(lat1)
        lo1_r = _promote_geod(lon1)
        la2_r = _promote_geod(lat2)
        lo2_r = _promote_geod(lon2)
        if la1_r.ndim == 0 and lo1_r.ndim == 0 and la2_r.ndim == 0 and lo2_r.ndim == 0:
            if out is not None:
                raise ValueError("out= is not supported for scalar or 0-D inputs.")
            res_0d: float = gb.dist_scalar(
                float(la1_r.item()), float(lo1_r.item()), float(la2_r.item()), float(lo2_r.item())
            )
            return res_0d
        res_rb: FloatArray = gb.dist_batch(
            la1_r,
            lo1_r,
            la2_r,
            lo2_r,
            out,
            None if threads is None else int(threads),
            gb.parallel,
            gb.parallel_threshold,
        )
        return res_rb

    is_scalar, la1, lo1, la2, lo2 = _fast_broadcast_batch(lat1, lon1, lat2, lon2)
    if is_scalar:
        if out is not None:
            raise ValueError("out= is not supported for scalar or 0-D inputs.")
        return geodesic_distance_scalar(
            float(la1[()]), float(lo1[()]), float(la2[()]), float(lo2[()])
        )

    shape = la1.shape
    n = la1.size
    if out is not None:
        o = _check_out_array(out, shape, "out")
        la1, lo1, la2, lo2 = _dealias_inputs((la1, lo1, la2, lo2), (o,))
        if n == 0:
            return o
    else:
        if n == 0:
            return np.empty(shape, dtype=np.float64)
        if (
            la1.ndim == 1
            and n <= _TINY_1D_GEOD_THRESHOLD
            and la1.flags.c_contiguous
            and lo1.flags.c_contiguous
            and la2.flags.c_contiguous
            and lo2.flags.c_contiguous
            and la1.flags.aligned
            and lo1.flags.aligned
            and la2.flags.aligned
            and lo2.flags.aligned
            and la1.dtype.isnative
            and lo1.dtype.isnative
            and la2.dtype.isnative
            and lo2.dtype.isnative
        ):
            return _geodesic_inverse_tiny_1d(la1, lo1, la2, lo2)[2]
        workers_fast = min(_effective_workers(threads, n), n)
        if workers_fast <= 1 and n <= _DIST_TILE:
            out_s12: FloatArray
            _, _, out_s12 = _get_geod_inv()(lo1, la1, lo2, la2, False, False, False)
            np.add(out_s12, 0.0, out=out_s12)
            return out_s12
        o = np.empty(shape, dtype=np.float64)

    o_flat = o.reshape(-1)
    srcs = (la1, lo1, la2, lo2)
    views = (
        la1.reshape(-1) if la1.flags.c_contiguous else None,
        lo1.reshape(-1) if lo1.flags.c_contiguous else None,
        la2.reshape(-1) if la2.flags.c_contiguous else None,
        lo2.reshape(-1) if lo2.flags.c_contiguous else None,
    )
    workers = min(_effective_workers(threads, n), n)
    if workers > 1:
        _ensure_pyproj()
        ranges = [((i * n) // workers, ((i + 1) * n) // workers) for i in range(workers)]
        run_in_pool(lambda r: _distance_range(srcs, views, o_flat, r[0], r[1]), ranges)
    else:
        _distance_range(srcs, views, o_flat, 0, n)
    return o


@overload
def geodesic_azimuth(
    lat1: ScalarInput,
    lon1: ScalarInput,
    lat2: ScalarInput,
    lon2: ScalarInput,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> float: ...


@overload
def geodesic_azimuth(
    lat1: ArrayInput,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray: ...


@overload
def geodesic_azimuth(
    lat1: ArrayLike,
    lon1: ArrayInput,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray: ...


@overload
def geodesic_azimuth(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayInput,
    lon2: ArrayLike,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray: ...


@overload
def geodesic_azimuth(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayInput,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray: ...


@overload
def geodesic_azimuth(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> float | FloatArray: ...


def geodesic_azimuth(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> Any:
    """Solve the WGS84 inverse geodesic problem returning only the initial azimuth `azi1`.

    Bit-identical to `geodesic_inverse(...)[0]`, but large batches discard `azi2` and
    `s12` into reusable 32K-element scratch tiles, cutting output memory by ~67%.

    Parameters
    ----------
    lat1, lon1, lat2, lon2 : float or array_like
        Start and end point latitudes/longitudes in degrees (supports NumPy arrays and
        Python Array API tensors such as JAX, PyTorch, CuPy, and Dask).
    out : ndarray of float64, optional
        Preallocated C-contiguous writeable output of the broadcast shape (NumPy inputs only).
    threads : int or None, optional
        Override worker thread count (`>= 1`) for GIL-free batch execution.

    Returns
    -------
    azi1 : float or ndarray of float64
        Initial forward geodesic azimuth in degrees clockwise from true North in `[0, 360)`
        (`NaN` for invalid domain inputs).

    Examples
    --------
    >>> import dromic
    >>> round(dromic.geodesic_azimuth(0.0, 0.0, 0.0, 1.0), 6)
    90.0
    """
    d = _GEOD_DISPATCH
    # Tier 1: exact Python float fast path (inlined to avoid extra call frame)
    if (
        threads is None
        and out is None
        and type(lat1) is float
        and type(lon1) is float
        and type(lat2) is float
        and type(lon2) is float
    ):
        if (rs_s := d.azi_scalar) is not None:
            res_s: float = rs_s(lat1, lon1, lat2, lon2)
            return res_s
        if d.ctx_getter is not None:
            return geodesic_azimuth_scalar(lat1, lon1, lat2, lon2)
        if not (
            -90.0 <= lat1 <= 90.0 and -90.0 <= lat2 <= 90.0 and _isfinite(lon1) and _isfinite(lon2)
        ):
            return _NAN
        az1: float = _get_geod_inv()(lon1, lat1, lon2, lat2, False, False, False)[0]
        if az1 < 0.0:
            az1 += 360.0
            if az1 >= 360.0:
                az1 = 0.0
        elif az1 == 0.0:
            az1 = 0.0
        return az1

    if (
        out is None
        and threads is None
        and type(lat1) is _NDARRAY
        and type(lon1) is _NDARRAY
        and type(lat2) is _NDARRAY
        and type(lon2) is _NDARRAY
        and (rs_fast := d.azi_fast) is not None
    ):
        return rs_fast(lat1, lon1, lat2, lon2)

    if _is_foreign_xp(lat1) or _is_foreign_xp(lon1) or _is_foreign_xp(lat2) or _is_foreign_xp(lon2):
        if out is not None:
            raise ValueError("out= is only supported for NumPy ndarray inputs.")
        if threads is not None:
            raise ValueError("threads= is only supported for NumPy ndarray inputs.")
        return geodesic_azimuth_array_api(lat1, lon1, lat2, lon2)

    _check_threads(threads)

    if type(lat1) is float and type(lon1) is float and type(lat2) is float and type(lon2) is float:
        if out is not None:
            raise ValueError("out= is not supported for scalar or 0-D inputs.")
        return geodesic_azimuth_scalar(lat1, lon1, lat2, lon2)

    gb = d.bundle if d.ctx_getter is None else _active_geodesic_bundle()
    if gb.azi_batch is not None:
        if (
            isinstance(lat1, _SCALAR_TYPES)
            and isinstance(lon1, _SCALAR_TYPES)
            and isinstance(lat2, _SCALAR_TYPES)
            and isinstance(lon2, _SCALAR_TYPES)
        ):
            if out is not None:
                raise ValueError("out= is not supported for scalar or 0-D inputs.")
            res_sc: float = gb.azi_scalar(float(lat1), float(lon1), float(lat2), float(lon2))
            return res_sc
        la1_r = _promote_geod(lat1)
        lo1_r = _promote_geod(lon1)
        la2_r = _promote_geod(lat2)
        lo2_r = _promote_geod(lon2)
        if la1_r.ndim == 0 and lo1_r.ndim == 0 and la2_r.ndim == 0 and lo2_r.ndim == 0:
            if out is not None:
                raise ValueError("out= is not supported for scalar or 0-D inputs.")
            res_0d: float = gb.azi_scalar(
                float(la1_r.item()), float(lo1_r.item()), float(la2_r.item()), float(lo2_r.item())
            )
            return res_0d
        res_rb: FloatArray = gb.azi_batch(
            la1_r,
            lo1_r,
            la2_r,
            lo2_r,
            out,
            None if threads is None else int(threads),
            gb.parallel,
            gb.parallel_threshold,
        )
        return res_rb

    is_scalar, la1, lo1, la2, lo2 = _fast_broadcast_batch(lat1, lon1, lat2, lon2)
    if is_scalar:
        if out is not None:
            raise ValueError("out= is not supported for scalar or 0-D inputs.")
        return geodesic_azimuth_scalar(
            float(la1[()]), float(lo1[()]), float(la2[()]), float(lo2[()])
        )

    shape = la1.shape
    n = la1.size
    if out is not None:
        o = _check_out_array(out, shape, "out")
        la1, lo1, la2, lo2 = _dealias_inputs((la1, lo1, la2, lo2), (o,))
        if n == 0:
            return o
    else:
        if n == 0:
            return np.empty(shape, dtype=np.float64)
        if (
            la1.ndim == 1
            and n <= _TINY_1D_GEOD_THRESHOLD
            and la1.flags.c_contiguous
            and lo1.flags.c_contiguous
            and la2.flags.c_contiguous
            and lo2.flags.c_contiguous
            and la1.flags.aligned
            and lo1.flags.aligned
            and la2.flags.aligned
            and lo2.flags.aligned
            and la1.dtype.isnative
            and lo1.dtype.isnative
            and la2.dtype.isnative
            and lo2.dtype.isnative
        ):
            return _geodesic_inverse_tiny_1d(la1, lo1, la2, lo2)[0]
        workers_fast = min(_effective_workers(threads, n), n)
        if workers_fast <= 1 and n <= _DIST_TILE:
            out_az1: FloatArray
            out_az1, _, _ = _get_geod_inv()(lo1, la1, lo2, la2, False, False, False)
            az1_min = float(_um_min(out_az1, None))
            if math.isnan(az1_min) or az1_min < 0.0:
                _wrap360_geod_inplace(out_az1, np.empty(shape, dtype=np.bool_))
            else:
                np.add(out_az1, 0.0, out=out_az1)
            return out_az1
        o = np.empty(shape, dtype=np.float64)

    o_flat = o.reshape(-1)
    srcs = (la1, lo1, la2, lo2)
    views = (
        la1.reshape(-1) if la1.flags.c_contiguous else None,
        lo1.reshape(-1) if lo1.flags.c_contiguous else None,
        la2.reshape(-1) if la2.flags.c_contiguous else None,
        lo2.reshape(-1) if lo2.flags.c_contiguous else None,
    )
    workers = min(_effective_workers(threads, n), n)
    if workers > 1:
        _ensure_pyproj()
        ranges = [((i * n) // workers, ((i + 1) * n) // workers) for i in range(workers)]
        run_in_pool(lambda r: _azimuth_range(srcs, views, o_flat, r[0], r[1]), ranges)
    else:
        _azimuth_range(srcs, views, o_flat, 0, n)
    return o


def _check_intermediate_args(n_points: Any, max_del_s: Any) -> None:
    """Validate the shared `n_points` / `max_del_s` contract of `*_intermediate`."""
    if (n_points is None) == (max_del_s is None):
        raise ValueError("Exactly one of n_points or max_del_s must be given.")
    if n_points is not None:
        if isinstance(n_points, bool) or not isinstance(n_points, (int, np.integer)):
            raise ValueError(f"n_points must be an int >= 0, got {n_points!r}.")
        if n_points < 0:
            raise ValueError(f"n_points must be >= 0, got {n_points!r}.")
    else:
        if isinstance(max_del_s, bool) or not isinstance(
            max_del_s, (int, float, np.integer, np.floating)
        ):
            raise ValueError(f"max_del_s must be a finite float > 0, got {max_del_s!r}.")
        if not (_isfinite(float(max_del_s)) and float(max_del_s) > 0.0):
            raise ValueError(f"max_del_s must be a finite float > 0, got {max_del_s!r}.")


def _check_intermediate_endpoints(
    n_points: int | None, include_start: bool, include_end: bool
) -> None:
    if n_points == 1 and include_start and include_end:
        raise ValueError("n_points must be >= 2 when both include_start and include_end are True.")


def _snap_intermediate_endpoints(
    lats: FloatArray,
    lons: FloatArray,
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    include_start: bool,
    include_end: bool,
) -> None:
    """Pin included endpoints exactly to the canonical input coordinates."""
    if lats.shape[0] == 0:
        return
    if include_start:
        lats[0] = 0.0 if lat1 == 0.0 else lat1
        lons[0] = wrap_lon180_scalar(lon1)
    if include_end:
        lats[-1] = 0.0 if lat2 == 0.0 else lat2
        lons[-1] = wrap_lon180_scalar(lon2)


@overload
def geodesic_intermediate(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    *,
    n_points: int | None = None,
    max_del_s: float | None = None,
    include_start: bool = True,
    include_end: bool = True,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def geodesic_intermediate(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
    *,
    n_points: int | None = None,
    max_del_s: float | None = None,
    include_start: bool = True,
    include_end: bool = True,
) -> tuple[Any, Any]: ...


def geodesic_intermediate(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
    *,
    n_points: int | None = None,
    max_del_s: float | None = None,
    include_start: bool = True,
    include_end: bool = True,
) -> tuple[Any, Any]:
    """Sample equally spaced points along the WGS84 geodesic between two points.

    Uses native Rust Karney `GeodLineState` in `'rust'` mode, pure-NumPy Karney
    in `'numpy'` mode (zero `pyproj` import), public `pyproj.Geod.inv_intermediate`
    in `'pyproj'` mode, or functional Array API kernels for 0-D Array API tensors.

    Parameters
    ----------
    lat1, lon1, lat2, lon2 : float or 0-D Array API tensor
        Start and end point latitude/longitude in degrees.
    n_points : int, optional
        Total number of returned points (including any requested endpoints).
    max_del_s : float, optional
        Maximum spacing in meters; the leg is split into `ceil(s12 / max_del_s)`
        equal segments. Exactly one of `n_points` or `max_del_s` must be given
        (not supported for Array API tensors because output length is data-dependent).
    include_start, include_end : bool, default True
        Whether to include the start / end point in the output.

    Returns
    -------
    lats, lons : ndarray of float64 or Array API tensors
        Sampled latitudes in `[-90, 90]` and longitudes in `[-180, 180)`. Included
        endpoints are pinned exactly to `(lat1, lon1)` / `(lat2, lon2)` (longitudes
        wrapped). Domain-invalid inputs return `NaN` arrays of length `n_points`
        (or 1 for `max_del_s`).

    Examples
    --------
    >>> import dromic
    >>> lats, lons = dromic.geodesic_intermediate(0.0, 0.0, 0.0, 2.0, n_points=3)
    >>> ([round(float(x), 6) for x in lats], [round(float(x), 6) for x in lons])
    ([0.0, 0.0, 0.0], [0.0, 1.0, 2.0])
    """
    if _is_foreign_xp(lat1) or _is_foreign_xp(lon1) or _is_foreign_xp(lat2) or _is_foreign_xp(lon2):
        if max_del_s is not None:
            raise TypeError(
                "max_del_s= is not supported for Array API tensor inputs; pass n_points=."
            )
        if n_points is None:
            _check_intermediate_args(None, None)
            raise ValueError("n_points must be specified for Array API tensor inputs.")
        _check_intermediate_args(n_points, None)
        _check_intermediate_endpoints(n_points, include_start, include_end)
        return geodesic_intermediate_array_api(
            lat1,
            lon1,
            lat2,
            lon2,
            n_points=n_points,
            include_start=include_start,
            include_end=include_end,
        )

    _check_intermediate_args(n_points, max_del_s)
    _check_intermediate_endpoints(n_points, include_start, include_end)
    if n_points == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    la1, lo1, la2, lo2 = float(lat1), float(lon1), float(lat2), float(lon2)
    if not (-90.0 <= la1 <= 90.0 and -90.0 <= la2 <= 90.0 and _isfinite(lo1) and _isfinite(lo2)):
        k = 1 if n_points is None else int(n_points)
        return np.full(k, _NAN, dtype=np.float64), np.full(k, _NAN, dtype=np.float64)

    gb = _active_geodesic_bundle()
    if gb.intermediate is not None:
        res_int: tuple[FloatArray, FloatArray] = gb.intermediate(
            la1,
            lo1,
            la2,
            lo2,
            None if n_points is None else int(n_points),
            None if max_del_s is None else float(max_del_s),
            bool(include_start),
            bool(include_end),
        )
        return res_int

    initial_idx = 0 if include_start else 1
    terminus_idx = 0 if include_end else 1

    pstate = _ensure_pyproj_state()
    geod = pstate.geod
    npts: int
    if n_points is not None:
        npts = int(n_points)
    else:
        try:
            res = geod.inv_intermediate(
                lo1,
                la1,
                lo2,
                la2,
                npts=0,
                del_s=float(max_del_s),  # type: ignore[arg-type]
                initial_idx=initial_idx,
                terminus_idx=terminus_idx,
                flags=pstate.intermediate_ceil_flags,
                return_back_azimuth=False,
            )
        except ZeroDivisionError:
            # Coincident endpoints (s12 == 0): a single zero-length segment.
            npts = 2 - initial_idx - terminus_idx
        else:
            lons_d = np.array(res.lons, dtype=np.float64)
            lats_d = np.array(res.lats, dtype=np.float64)
            mask_d: _BoolArray = np.empty(lons_d.shape, dtype=np.bool_)
            _wrap_lon180_geod_inplace(lons_d, mask_d)
            np.add(lats_d, 0.0, out=lats_d)
            _snap_intermediate_endpoints(
                lats_d, lons_d, la1, lo1, la2, lo2, include_start, include_end
            )
            return lats_d, lons_d
        if npts == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    lons = np.empty(npts, dtype=np.float64)
    lats = np.empty(npts, dtype=np.float64)
    geod.inv_intermediate(
        lo1,
        la1,
        lo2,
        la2,
        npts=npts,
        del_s=0.0,
        initial_idx=initial_idx,
        terminus_idx=terminus_idx,
        flags=pstate.intermediate_default_flags,
        out_lons=lons,
        out_lats=lats,
        return_back_azimuth=False,
    )
    mask: _BoolArray = np.empty(npts, dtype=np.bool_)
    _wrap_lon180_geod_inplace(lons, mask)
    np.add(lats, 0.0, out=lats)
    _snap_intermediate_endpoints(lats, lons, la1, lo1, la2, lo2, include_start, include_end)
    return lats, lons


def _as_vertex_arrays(lats: ArrayLike, lons: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Promote polyline/polygon vertices to equal-length 1-D float64 arrays."""
    la = _as_float64_masked_safe(lats)
    lo = _as_float64_masked_safe(lons)
    if la.ndim != 1 or lo.ndim != 1 or la.shape != lo.shape:
        raise ValueError(
            f"lats and lons must be 1-D arrays of equal length, got shapes {la.shape} and "
            f"{lo.shape}."
        )
    return la, lo


def _vertex_valid(la: FloatArray, lo: FloatArray) -> _BoolArray:
    valid: _BoolArray = (la >= -90.0) & (la <= 90.0) & np.isfinite(lo)
    return valid


@overload
def geodesic_leg_lengths(
    lats: ArrayInput,
    lons: ArrayInput | None = None,
    *,
    order: CoordOrder = "latlon",
    threads: int | None = None,
) -> FloatArray: ...


@overload
def geodesic_leg_lengths(
    lats: Any,
    lons: Any = None,
    *,
    order: CoordOrder = "latlon",
    threads: int | None = None,
) -> Any: ...


def geodesic_leg_lengths(
    lats: Any,
    lons: Any = None,
    *,
    order: CoordOrder = "latlon",
    threads: int | None = None,
) -> Any:
    """Return the WGS84 geodesic length (meters) of each leg of a polyline.

    Accepts either separate 1-D `(lats, lons)` arrays or a single `(N, 2)` coordinate array
    (pass `order='lonlat'` for GIS `(lon, lat)` order). Dispatches to native Karney Rust
    (`'rust'`), pure-NumPy Karney (`'numpy'`), `pyproj.Geod.line_lengths` (`'pyproj'`), or
    functional Array API kernels for non-NumPy tensors. Returns shape `(max(0, M - 1),)`;
    legs touching a domain-invalid vertex are `NaN`.

    Examples
    --------
    >>> import dromic
    >>> [round(float(x), 2) for x in dromic.geodesic_leg_lengths([0.0, 0.0, 0.0], [0.0, 1.0, 2.0])]
    [111319.49, 111319.49]
    """
    lats, lons = _unpack_polyline_coords(lats, lons, order=order)
    if _is_foreign_xp(lats) or _is_foreign_xp(lons):
        if threads is not None:
            raise ValueError("threads= is only supported for NumPy ndarray inputs.")
        return geodesic_leg_lengths_array_api(lats, lons)
    _check_threads(threads)
    gb = _active_geodesic_bundle()
    if gb.leg_lengths is not None:
        la_r = _promote_geod(lats)
        lo_r = _promote_geod(lons)
        if la_r.ndim != 1 or lo_r.ndim != 1 or la_r.shape != lo_r.shape:
            raise ValueError(
                f"lats and lons must be 1-D arrays of equal length, got shapes {la_r.shape} and "
                f"{lo_r.shape}."
            )
        if la_r.shape[0] <= 1:
            return np.empty(0, dtype=np.float64)
        res_ll: FloatArray = gb.leg_lengths(
            la_r,
            lo_r,
            gb.parallel,
            gb.parallel_threshold,
            None if threads is None else int(threads),
        )
        return res_ll
    la, lo = _as_vertex_arrays(lats, lons)
    m = la.shape[0]
    if m <= 1:
        return np.empty(0, dtype=np.float64)
    geod = _ensure_pyproj()
    valid = _vertex_valid(la, lo)
    if bool(valid.all()):
        res = np.asarray(geod.line_lengths(lo, la), dtype=np.float64)
        out: FloatArray = res + 0.0
        return out
    la_s = np.where(valid, la, 0.0)
    lo_s = np.where(valid, lo, 0.0)
    res_s = np.asarray(geod.line_lengths(lo_s, la_s), dtype=np.float64) + 0.0
    bad = ~(valid[:-1] & valid[1:])
    res_s[bad] = _NAN
    out_s: FloatArray = res_s
    return out_s


@overload
def geodesic_path_length(
    lats: ArrayInput,
    lons: ArrayInput | None = None,
    *,
    order: CoordOrder = "latlon",
    threads: int | None = None,
) -> float: ...


@overload
def geodesic_path_length(
    lats: Any,
    lons: Any = None,
    *,
    order: CoordOrder = "latlon",
    threads: int | None = None,
) -> Any: ...


def geodesic_path_length(
    lats: Any,
    lons: Any = None,
    *,
    order: CoordOrder = "latlon",
    threads: int | None = None,
) -> Any:
    """Return the total WGS84 geodesic length (meters) of a polyline.

    Accepts either separate 1-D `(lats, lons)` arrays or a single `(N, 2)` coordinate array
    (pass `order='lonlat'` for GIS `(lon, lat)` order). Dispatches to native Karney Rust
    (`'rust'`), pure-NumPy Karney (`'numpy'`), `pyproj.Geod.line_length` (`'pyproj'`), or
    functional Array API kernels (returning a 0-D tensor without host sync). `M <= 1` returns
    `0.0`; any domain-invalid vertex returns `NaN`.

    Examples
    --------
    >>> import dromic
    >>> round(dromic.geodesic_path_length([0.0, 0.0, 0.0], [0.0, 1.0, 2.0]), 2)
    222638.98
    """
    lats, lons = _unpack_polyline_coords(lats, lons, order=order)
    if _is_foreign_xp(lats) or _is_foreign_xp(lons):
        if threads is not None:
            raise ValueError("threads= is only supported for NumPy ndarray inputs.")
        return geodesic_path_length_array_api(lats, lons)
    _check_threads(threads)
    gb = _active_geodesic_bundle()
    if gb.path_length is not None:
        la_r = _promote_geod(lats)
        lo_r = _promote_geod(lons)
        if la_r.ndim != 1 or lo_r.ndim != 1 or la_r.shape != lo_r.shape:
            raise ValueError(
                f"lats and lons must be 1-D arrays of equal length, got shapes {la_r.shape} and "
                f"{lo_r.shape}."
            )
        if la_r.shape[0] <= 1:
            return 0.0
        total_r = float(
            gb.path_length(
                la_r,
                lo_r,
                gb.parallel,
                gb.parallel_threshold,
                None if threads is None else int(threads),
            )
        )
        return 0.0 if total_r == 0.0 else total_r
    la, lo = _as_vertex_arrays(lats, lons)
    if la.shape[0] <= 1:
        return 0.0
    if not bool(_vertex_valid(la, lo).all()):
        return _NAN
    geod = _ensure_pyproj()
    total = float(geod.line_length(lo, la))
    return 0.0 if total == 0.0 else total


def _geodesic_polygon_single(
    lats: ArrayLike, lons: ArrayLike, *, is_poly: bool
) -> tuple[float, float]:
    la, lo = _as_vertex_arrays(lats, lons)
    if la.shape[0] <= 1:
        return 0.0, 0.0
    gb = _active_geodesic_bundle()
    if gb.polygon_area_perimeter is not None:
        area_r, perim_r = gb.polygon_area_perimeter(la, lo, is_poly)
        af = float(area_r)
        pf = float(perim_r)
        return (0.0 if af == 0.0 else af), (0.0 if pf == 0.0 else pf)
    if not bool(_vertex_valid(la, lo).all()):
        return _NAN, _NAN
    geod = _ensure_pyproj()
    if is_poly:
        perim_p = float(geod.line_length(lo, la))
        return 0.0, (0.0 if perim_p == 0.0 else perim_p)
    area, perim = geod.polygon_area_perimeter(lo, la)
    area_f = float(area)
    perim_f = float(perim)
    return (0.0 if area_f == 0.0 else area_f), (0.0 if perim_f == 0.0 else perim_f)


def geodesic_polygon_area_perimeter(
    lats: Any,
    lons: Any = None,
    *,
    polyline: bool = False,
    order: CoordOrder = "latlon",
    holes: Sequence[Any] | None = None,
) -> tuple[float, float]:
    """Return signed WGS84 geodesic polygon `(area_m2, perimeter_m)`.

    Accepts separate 1-D `(lats, lons)` arrays, a single `(N, 2)` coordinate array, or a
    `PolygonCoords` object (pass `order='lonlat'` for GIS `(lon, lat)` order). Interior
    hole rings may be passed via `holes=` or inside `PolygonCoords`; hole areas are
    subtracted from the exterior area regardless of hole winding, and all ring perimeters
    are summed. Wraps native Karney Rust (`'rust'`), pure-NumPy Karney (`'numpy'`), or
    public `pyproj.Geod.polygon_area_perimeter` (`'pyproj'`). Area is positive for
    counter-clockwise vertex order. The polygon is closed implicitly unless
    `polyline=True`, in which case `(0.0, path_length_m)` is returned without closing
    the final edge. `M <= 1` returns `(0.0, 0.0)`; any domain-invalid vertex returns
    `(NaN, NaN)`.

    Examples
    --------
    >>> import dromic
    >>> area, perim = dromic.geodesic_polygon_area_perimeter(
    ...     [0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 0.0]
    ... )
    >>> (round(area / 1e9, 3), round(perim, 1))
    (12.309, 443770.9)
    """
    is_poly = bool(polyline)
    ext_la, ext_lo, hole_pairs = _unpack_polygon_and_holes(
        lats, lons, order=order, holes=holes, polyline=is_poly
    )
    return _combine_polygon_with_holes(
        ext_la,
        ext_lo,
        hole_pairs,
        lambda a, b: _geodesic_polygon_single(a, b, is_poly=is_poly),
    )


def _cross_track_eval(
    lon1: float,
    lat1: float,
    az1: float,
    s: float,
    lon3: float,
    lat3: float,
    geod_inv: Callable[..., Any],
    geod_fwd: Callable[..., Any],
) -> tuple[float, float, float]:
    """Evaluate `(r, d_az_deg, cos_d_az)` at arc length `s` along `(lat1, lon1, az1)`."""
    plon: float
    plat: float
    az_line: float
    plon, plat, az_line = geod_fwd(lon1, lat1, az1, s, False, False, False)
    az_p3: float
    r: float
    az_p3, _, r = geod_inv(plon, plat, lon3, lat3, False, False, False)
    if r == 0.0:
        return 0.0, 0.0, 0.0
    d_az = az_p3 - az_line
    if d_az > 180.0:
        d_az -= 360.0
    elif d_az < -180.0:
        d_az += 360.0
    return r, d_az, math.cos(d_az * _DEG2RAD)


def _cross_track_from_leg(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    az1: float,
    s12: float,
    lat3: float,
    lon3: float,
    *,
    clamp: bool = False,
    geod_inv: Callable[..., Any] | None = None,
    geod_fwd: Callable[..., Any] | None = None,
) -> tuple[float, float]:
    """Solve `(xtd, atd)` for a valid pre-solved reference leg `(lat1, lon1, az1, s12)`."""
    if not (-90.0 <= lat3 <= 90.0 and _isfinite(lon3)):
        return _NAN, _NAN

    if geod_inv is None or geod_fwd is None:
        geod_inv, geod_fwd = _active_geod_inv_fwd()

    az13: float
    s13: float
    az13, _, s13 = geod_inv(lon1, lat1, lon3, lat3, False, False, False)
    if s13 == 0.0:
        return 0.0, 0.0
    if lat3 == lat2 and (abs(lat2) == 90.0 or math.remainder(lon3 - lon2, 360.0) == 0.0):
        return 0.0, s12

    d_az0 = math.remainder(az13 - az1, 360.0)
    cos0 = math.cos(d_az0 * _DEG2RAD)
    sig13 = s13 / _R_MEAN
    s_sph = _R_MEAN * math.atan2(math.sin(sig13) * cos0, math.cos(sig13))

    if s13 < 5_000_000.0:
        s = s_sph
        r, d_az, f = _cross_track_eval(lon1, lat1, az1, s, lon3, lat3, geod_inv, geod_fwd)
        if r > s13 + 1e-9:
            best_s, best_r, best_daz, best_f = 0.0, s13, d_az0, cos0
            for sc in _XTD_SCAN_POINTS:
                rc, dazc, fc = _cross_track_eval(
                    lon1, lat1, az1, sc, lon3, lat3, geod_inv, geod_fwd
                )
                if rc < best_r:
                    best_s, best_r, best_daz, best_f = sc, rc, dazc, fc
            s, r, d_az, f = best_s, best_r, best_daz, best_f
    else:
        best_r, best_daz, best_f = _cross_track_eval(
            lon1, lat1, az1, s_sph, lon3, lat3, geod_inv, geod_fwd
        )
        best_s = s_sph
        if s13 < best_r:
            best_s, best_r, best_daz, best_f = 0.0, s13, d_az0, cos0
        for sc in _XTD_SCAN_POINTS:
            rc, dazc, fc = _cross_track_eval(lon1, lat1, az1, sc, lon3, lat3, geod_inv, geod_fwd)
            if rc < best_r:
                best_s, best_r, best_daz, best_f = sc, rc, dazc, fc
        s, r, d_az, f = best_s, best_r, best_daz, best_f

    if r == 0.0:
        if not clamp or 0.0 <= s <= s12:
            return 0.0, 0.0 if s == 0.0 else s
        _, _, d2_on = geod_inv(lon2, lat2, lon3, lat3, False, False, False)
        if s13 <= d2_on:
            return (0.0 if s13 == 0.0 else s13), 0.0
        return (0.0 if d2_on == 0.0 else d2_on), s12

    # Safeguarded spherical Newton + secant/bisection on f(s) = cos(d_az) = -dr/ds.
    # Across a local minimum of r(s), f(s) crosses from + (s_pos) to - (s_neg).
    s_pos = s if f > 0.0 else _NAN
    s_neg = s if f < 0.0 else _NAN
    prev_s = _NAN
    prev_f = _NAN

    for _ in range(32):
        if r == 0.0 or abs(f) <= 1e-15 or (r < 5_000_000.0 and abs(r * f) <= 1e-10):
            break

        step = _NAN
        if _isfinite(prev_s) and prev_f != f and s != prev_s:
            slope = (f - prev_f) / (s - prev_s)
            if slope < -1e-15:
                step = -f / slope

        if not _isfinite(step):
            sig = r / _R_MEAN
            c_sig = math.cos(sig)
            if c_sig > 0.1:
                step = _R_MEAN * math.atan2(math.sin(sig) * f, c_sig)
            else:
                step = r * f

        if step > 5_000_000.0:
            step = 5_000_000.0
        elif step < -5_000_000.0:
            step = -5_000_000.0

        s_new = s + step
        if _isfinite(s_pos) and _isfinite(s_neg) and s_pos < s_neg and not (s_pos < s_new < s_neg):
            s_new = 0.5 * (s_pos + s_neg)
            step = s_new - s

        if abs(step) <= 1e-10:
            break

        r_new, daz_new, f_new = _cross_track_eval(
            lon1, lat1, az1, s_new, lon3, lat3, geod_inv, geod_fwd
        )

        if f_new > 0.0 and (
            not _isfinite(s_pos) or (s_new > s_pos and (not _isfinite(s_neg) or s_new < s_neg))
        ):
            s_pos = s_new
        elif f_new < 0.0 and (
            not _isfinite(s_neg) or (s_new < s_neg and (not _isfinite(s_pos) or s_new > s_pos))
        ):
            s_neg = s_new

        if r_new < r or (r_new <= r + 1e-9 * max(1.0, r) and abs(f_new) < abs(f)):
            prev_s, prev_f = s, f
            s, r, d_az, f = s_new, r_new, daz_new, f_new
        else:
            if _isfinite(s_pos) and _isfinite(s_neg) and s_pos < s_neg:
                s_try = 0.5 * (s_pos + s_neg)
            else:
                s_try = s + 0.5 * step
            if abs(s_try - s) <= 1e-10:
                break
            r_try, daz_try, f_try = _cross_track_eval(
                lon1, lat1, az1, s_try, lon3, lat3, geod_inv, geod_fwd
            )
            if f_try > 0.0 and (
                not _isfinite(s_pos) or (s_try > s_pos and (not _isfinite(s_neg) or s_try < s_neg))
            ):
                s_pos = s_try
            elif f_try < 0.0 and (
                not _isfinite(s_neg) or (s_try < s_neg and (not _isfinite(s_pos) or s_try > s_pos))
            ):
                s_neg = s_try
            if r_try < r or (r_try <= r + 1e-9 * max(1.0, r) and abs(f_try) < abs(f)):
                prev_s, prev_f = s, f
                s, r, d_az, f = s_try, r_try, daz_try, f_try
            else:
                prev_s, prev_f = s_try, f_try

    if r == 0.0:
        xtd = 0.0
    else:
        xtd = r if d_az >= 0.0 else -r
        if xtd == 0.0:
            xtd = 0.0
    atd = 0.0 if s == 0.0 else s

    if clamp and (atd < 0.0 or atd > s12):
        # Always compare BOTH endpoints: on trans-oceanic legs `atd < 0` can still be
        # closer to P2 around the far side of the globe.
        _, _, d2 = geod_inv(lon2, lat2, lon3, lat3, False, False, False)
        if s13 <= d2:
            d_min, atd_c = s13, 0.0
        else:
            d_min, atd_c = d2, s12
        if d_min == 0.0:
            return 0.0, atd_c
        xtd_c = math.copysign(d_min, xtd) if xtd != 0.0 else d_min
        return (0.0 if xtd_c == 0.0 else xtd_c), atd_c

    return xtd, atd


def geodesic_cross_track_scalar(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    lat3: float,
    lon3: float,
    *,
    clamp: bool = False,
) -> tuple[float, float]:
    """Compute scalar signed WGS84 geodesic cross-track and along-track distance `(xtd, atd)`.

    `xtd` (meters) is signed geodesic distance from the geodesic line through
    `(lat1, lon1) -> (lat2, lon2)` to `(lat3, lon3)` (**positive to starboard/right**,
    **negative to port/left**, `+0.0` canonical). `atd` (meters) is signed along-track
    distance from `(lat1, lon1)` to the closest intercept point. When `clamp=True`,
    intercepts outside `[0, s12]` clamp to the nearer segment endpoint (`min(d1, d2)`),
    returning signed endpoint distance and `atd` in `{0.0, s12}`. Invalid domain inputs
    or zero-length reference legs return `(nan, nan)`.
    """
    if (
        type(lat1) is not float
        or type(lon1) is not float
        or type(lat2) is not float
        or type(lon2) is not float
        or type(lat3) is not float
        or type(lon3) is not float
    ):
        lat1, lon1 = float(lat1), float(lon1)
        lat2, lon2 = float(lat2), float(lon2)
        lat3, lon3 = float(lat3), float(lon3)

    gb = _active_geodesic_bundle()
    if gb.geod_xtd_scalar is not None:
        res_x: tuple[float, float] = gb.geod_xtd_scalar(
            lat1, lon1, lat2, lon2, lat3, lon3, bool(clamp)
        )
        return res_x

    if not (
        -90.0 <= lat1 <= 90.0
        and -90.0 <= lat2 <= 90.0
        and -90.0 <= lat3 <= 90.0
        and _isfinite(lon1)
        and _isfinite(lon2)
        and _isfinite(lon3)
    ):
        return _NAN, _NAN

    geod_inv, geod_fwd = _active_geod_inv_fwd()
    az1: float
    s12: float
    az1, _, s12 = geod_inv(lon1, lat1, lon2, lat2, False, False, False)
    if s12 == 0.0 or not _isfinite(s12) or not _isfinite(az1):
        return _NAN, _NAN

    return _cross_track_from_leg(
        lat1,
        lon1,
        lat2,
        lon2,
        az1,
        s12,
        lat3,
        lon3,
        clamp=clamp,
        geod_inv=geod_inv,
        geod_fwd=geod_fwd,
    )


def _cross_track_batch_newton(
    la1_f: FloatArray,
    lo1_f: FloatArray,
    la2_f: FloatArray,
    lo2_f: FloatArray,
    az1_f: FloatArray,
    s12_f: FloatArray,
    valid_leg: _BoolArray | None,
    la3_f: FloatArray,
    lo3_f: FloatArray,
    fx: FloatArray,
    fa: FloatArray,
    *,
    clamp: bool = False,
    geod_inv: Callable[..., Any] | None = None,
    geod_fwd: Callable[..., Any] | None = None,
) -> None:
    """Vectorized spherical-Newton + secant batch cross-track with scalar fallback."""
    if geod_inv is None or geod_fwd is None:
        geod_inv, geod_fwd = _active_geod_inv_fwd()
    n = la3_f.shape[0]
    valid_p3: _BoolArray = (la3_f >= -90.0) & (la3_f <= 90.0) & np.isfinite(lo3_f)
    valid: _BoolArray = valid_p3 if valid_leg is None else (valid_leg & valid_p3)
    all_valid = bool(valid.all())

    if all_valid:
        la1_s, lo1_s, la2_s, lo2_s = la1_f, lo1_f, la2_f, lo2_f
        az1_s, s12_s, la3_s, lo3_s = az1_f, s12_f, la3_f, lo3_f
    else:
        if valid_leg is None:
            la1_s, lo1_s, la2_s, lo2_s, az1_s, s12_s = la1_f, lo1_f, la2_f, lo2_f, az1_f, s12_f
        else:
            la1_s = np.where(valid, la1_f, 0.0)
            lo1_s = np.where(valid, lo1_f, 0.0)
            la2_s = np.where(valid, la2_f, 0.0)
            lo2_s = np.where(valid, lo2_f, 0.0)
            az1_s = np.where(valid, az1_f, 0.0)
            s12_s = np.where(valid, s12_f, 0.0)
        la3_s = np.where(valid, la3_f, 0.0)
        lo3_s = np.where(valid, lo3_f, 0.0)

    az13: FloatArray
    s13: FloatArray
    az13, _, s13 = geod_inv(lo1_s, la1_s, lo3_s, la3_s, False, False, False)

    at_start: _BoolArray = valid & (s13 == 0.0)
    at_end: _BoolArray = (
        valid
        & (~at_start)
        & (la3_s == la2_s)
        & ((np.abs(la2_s) == 90.0) | ((lo3_s - lo2_s) % 360.0 == 0.0))
    )
    fallback: _BoolArray = (
        valid
        & (~at_start)
        & (~at_end)
        & (
            (s13 >= 4_500_000.0)
            | (np.abs(la1_s) > 88.0)
            | (np.abs(la2_s) > 88.0)
            | (np.abs(la3_s) > 88.0)
        )
    )
    active: _BoolArray = valid & (~at_start) & (~at_end) & (~fallback)

    if bool(active.any()):
        d_az0 = az13 - az1_s
        d_az0 = np.where(
            d_az0 > 180.0, d_az0 - 360.0, np.where(d_az0 < -180.0, d_az0 + 360.0, d_az0)
        )
        sig13 = s13 / _R_MEAN
        s: FloatArray = _R_MEAN * np.arctan2(
            np.sin(sig13) * np.cos(d_az0 * _DEG2RAD), np.cos(sig13)
        )
        if not bool(active.all()):
            s = np.where(active, s, 0.0)

        plon, plat, az_line = geod_fwd(lo1_s, la1_s, az1_s, s, False, False, False)
        az_p3, _, r = geod_inv(plon, plat, lo3_s, la3_s, False, False, False)
        d_az = az_p3 - az_line
        d_az = np.where(d_az > 180.0, d_az - 360.0, np.where(d_az < -180.0, d_az + 360.0, d_az))
        f = np.where(r == 0.0, 0.0, np.cos(d_az * _DEG2RAD))

        bad_init = active & (r > s13 + 1e-7)
        if bool(bad_init.any()):
            fallback |= bad_init
            active &= ~bad_init

        prev_s: FloatArray = np.full(n, _NAN, dtype=np.float64)
        prev_f: FloatArray = np.full(n, _NAN, dtype=np.float64)

        for _ in range(5):
            conv = active & (
                (r == 0.0) | (np.abs(f) <= 1e-15) | ((r < 4_500_000.0) & (np.abs(r * f) <= 1e-10))
            )
            active &= ~conv
            if not bool(active.any()):
                break
            idx = np.flatnonzero(active)
            s_i = s[idx]
            r_i = r[idx]
            f_i = f[idx]
            ps_i = prev_s[idx]
            pf_i = prev_f[idx]

            sig_i = r_i / _R_MEAN
            c_sig = np.cos(sig_i)
            step_sph = np.where(
                c_sig > 0.1, _R_MEAN * np.arctan2(np.sin(sig_i) * f_i, c_sig), r_i * f_i
            )
            with np.errstate(invalid="ignore", divide="ignore"):
                denom = s_i - ps_i
                slope = np.where(denom != 0.0, (f_i - pf_i) / denom, 0.0)
                use_sec = np.isfinite(ps_i) & (pf_i != f_i) & (slope < -1e-15)
                step = np.where(use_sec, -f_i / np.where(use_sec, slope, -1.0), step_sph)
            step = np.clip(step, -5_000_000.0, 5_000_000.0)

            tiny = np.abs(step) <= 1e-10
            if bool(tiny.any()):
                active[idx[tiny]] = False
                keep = ~tiny
                if not bool(keep.any()):
                    break
                idx = idx[keep]
                s_i = s_i[keep]
                r_i = r_i[keep]
                f_i = f_i[keep]
                step = step[keep]

            s_new = s_i + step
            pl_n, pa_n, azl_n = geod_fwd(
                lo1_s[idx], la1_s[idx], az1_s[idx], s_new, False, False, False
            )
            azp_n, _, r_n = geod_inv(pl_n, pa_n, lo3_s[idx], la3_s[idx], False, False, False)
            daz_n = azp_n - azl_n
            daz_n = np.where(
                daz_n > 180.0, daz_n - 360.0, np.where(daz_n < -180.0, daz_n + 360.0, daz_n)
            )
            f_n = np.where(r_n == 0.0, 0.0, np.cos(daz_n * _DEG2RAD))

            accept = (r_n < r_i) | (
                (r_n <= r_i + 1e-9 * np.maximum(1.0, r_i)) & (np.abs(f_n) < np.abs(f_i))
            )
            if bool(accept.any()):
                ok = idx[accept]
                prev_s[ok] = s[ok]
                prev_f[ok] = f[ok]
                s[ok] = s_new[accept]
                r[ok] = r_n[accept]
                d_az[ok] = daz_n[accept]
                f[ok] = f_n[accept]
            if not bool(accept.all()):
                rej = idx[~accept]
                fallback[rej] = True
                active[rej] = False

        if bool(active.any()):
            fallback |= active

        np.copyto(fx, np.where(r == 0.0, 0.0, np.where(d_az >= 0.0, r, -r)) + 0.0)
        np.copyto(fa, s + 0.0)
    else:
        fx.fill(0.0)
        fa.fill(0.0)

    if bool(at_start.any()):
        fx[at_start] = 0.0
        fa[at_start] = 0.0
    if bool(at_end.any()):
        fx[at_end] = 0.0
        fa[at_end] = s12_s[at_end] + 0.0
    if not all_valid:
        inv_m = ~valid
        fx[inv_m] = _NAN
        fa[inv_m] = _NAN

    if bool(fallback.any()):
        for i_np in np.flatnonzero(fallback):
            i = int(i_np)
            fx[i], fa[i] = _cross_track_from_leg(
                float(la1_f[i]),
                float(lo1_f[i]),
                float(la2_f[i]),
                float(lo2_f[i]),
                float(az1_f[i]),
                float(s12_f[i]),
                float(la3_f[i]),
                float(lo3_f[i]),
                clamp=False,
                geod_inv=geod_inv,
                geod_fwd=geod_fwd,
            )

    if clamp:
        out_seg = valid & ((fa < 0.0) | (fa > s12_s))
        if bool(out_seg.any()):
            idx_c = np.flatnonzero(out_seg)
            d1_c = s13[idx_c]
            _, _, d2_c = geod_inv(
                lo2_s[idx_c], la2_s[idx_c], lo3_s[idx_c], la3_s[idx_c], False, False, False
            )
            use_p1 = d1_c <= d2_c
            d_min = np.where(use_p1, d1_c, d2_c)
            fa[idx_c] = np.where(use_p1, 0.0, s12_s[idx_c]) + 0.0
            x_old = fx[idx_c]
            fx[idx_c] = np.where(d_min == 0.0, 0.0, np.where(x_old < 0.0, -d_min, d_min)) + 0.0


@overload
def geodesic_cross_track(
    lat1: ScalarInput,
    lon1: ScalarInput,
    lat2: ScalarInput,
    lon2: ScalarInput,
    lat3: ScalarInput,
    lon3: ScalarInput,
    *,
    clamp: bool = False,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[float, float]: ...


@overload
def geodesic_cross_track(
    lat1: ArrayInput,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    *,
    clamp: bool = False,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def geodesic_cross_track(
    lat1: ArrayLike,
    lon1: ArrayInput,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    *,
    clamp: bool = False,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def geodesic_cross_track(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayInput,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    *,
    clamp: bool = False,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def geodesic_cross_track(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayInput,
    lat3: ArrayLike,
    lon3: ArrayLike,
    *,
    clamp: bool = False,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def geodesic_cross_track(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayInput,
    lon3: ArrayLike,
    *,
    clamp: bool = False,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def geodesic_cross_track(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayInput,
    *,
    clamp: bool = False,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def geodesic_cross_track(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    *,
    clamp: bool = False,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[float, float] | tuple[FloatArray, FloatArray]: ...


def geodesic_cross_track(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
    lat3: Any,
    lon3: Any,
    *,
    clamp: bool = False,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[float, float] | tuple[FloatArray, FloatArray]:
    """Compute signed WGS84 geodesic cross-track and along-track distance `(xtd, atd)`.

    Parameters
    ----------
    lat1, lon1, lat2, lon2 : float or array_like
        Start and end points defining the reference geodesic line `1 -> 2`.
    lat3, lon3 : float or array_like
        Query point(s) in degrees (standard NumPy broadcasting across all 6 inputs).
    clamp : bool, default False
        When `False`, projects onto the infinite geodesic extension. When `True`,
        clamps intercepts outside `[0, s12]` to the nearer segment endpoint (`min(d1, d2)`),
        so `abs(xtd)` is the exact point-to-segment distance and `atd` is in `[0, s12]`.
    out : tuple of 2 ndarray of float64, optional
        Preallocated C-contiguous writeable `(xtd, atd)` buffers of the broadcast
        shape, filled in-place and returned (array inputs only).
    threads : int or None, optional
        Optional worker thread count override (`>= 1`) for batch inputs.

    Returns
    -------
    xtd, atd : float or ndarray of float64
        Signed cross-track distance `xtd` in meters (**positive to starboard/right**,
        **negative to port/left**) and signed along-track distance `atd` in meters
        from `(lat1, lon1)` to the closest intercept point.

    Examples
    --------
    >>> import dromic
    >>> xtd, atd = dromic.geodesic_cross_track(0.0, 0.0, 0.0, 10.0, -1.0, 5.0)
    >>> (round(xtd, 2), round(atd, 2))
    (110574.39, 556597.45)
    """
    _check_threads(threads)
    if (
        type(lat1) is float
        and type(lon1) is float
        and type(lat2) is float
        and type(lon2) is float
        and type(lat3) is float
        and type(lon3) is float
    ):
        if out is not None:
            raise ValueError("out= is not supported for scalar or 0-D inputs.")
        return geodesic_cross_track_scalar(lat1, lon1, lat2, lon2, lat3, lon3, clamp=clamp)

    if (
        isinstance(lat1, _SCALAR_TYPES)
        and isinstance(lon1, _SCALAR_TYPES)
        and isinstance(lat2, _SCALAR_TYPES)
        and isinstance(lon2, _SCALAR_TYPES)
        and isinstance(lat3, _SCALAR_TYPES)
        and isinstance(lon3, _SCALAR_TYPES)
    ):
        if out is not None:
            raise ValueError("out= is not supported for scalar or 0-D inputs.")
        return geodesic_cross_track_scalar(
            float(lat1),
            float(lon1),
            float(lat2),
            float(lon2),
            float(lat3),
            float(lon3),
            clamp=clamp,
        )

    la1 = _as_float64_masked_safe(lat1)
    lo1 = _as_float64_masked_safe(lon1)
    la2 = _as_float64_masked_safe(lat2)
    lo2 = _as_float64_masked_safe(lon2)
    la3 = _as_float64_masked_safe(lat3)
    lo3 = _as_float64_masked_safe(lon3)

    if (
        la1.ndim == 0
        and lo1.ndim == 0
        and la2.ndim == 0
        and lo2.ndim == 0
        and la3.ndim == 0
        and lo3.ndim == 0
    ):
        if out is not None:
            raise ValueError("out= is not supported for scalar or 0-D inputs.")
        return geodesic_cross_track_scalar(
            float(la1.item()),
            float(lo1.item()),
            float(la2.item()),
            float(lo2.item()),
            float(la3.item()),
            float(lo3.item()),
            clamp=clamp,
        )

    gb = _active_geodesic_bundle()
    if gb.geod_xtd_batch is not None:
        res_xb: tuple[FloatArray, FloatArray] = gb.geod_xtd_batch(
            la1,
            lo1,
            la2,
            lo2,
            la3,
            lo3,
            bool(clamp),
            out,
            None if threads is None else int(threads),
            gb.parallel,
            gb.parallel_threshold,
        )
        return res_xb

    hoisted_leg = la1.ndim == 0 and lo1.ndim == 0 and la2.ndim == 0 and lo2.ndim == 0
    if hoisted_leg:
        la3_b, lo3_b = (la3, lo3) if la3.shape == lo3.shape else np.broadcast_arrays(la3, lo3)
        shape = la3_b.shape
        if out is not None:
            o_xtd, o_atd = _check_out_tuple(out, shape, 2)
            la3_b, lo3_b = _dealias_inputs((la3_b, lo3_b), (o_xtd, o_atd))
        else:
            o_xtd = np.empty(shape, dtype=np.float64)
            o_atd = np.empty(shape, dtype=np.float64)
        n = la3_b.size
        if n == 0:
            return o_xtd, o_atd

        s_la1 = float(la1.item())
        s_lo1 = float(lo1.item())
        s_la2 = float(la2.item())
        s_lo2 = float(lo2.item())
        if not (
            -90.0 <= s_la1 <= 90.0
            and -90.0 <= s_la2 <= 90.0
            and _isfinite(s_lo1)
            and _isfinite(s_lo2)
        ):
            o_xtd.fill(_NAN)
            o_atd.fill(_NAN)
            return o_xtd, o_atd
        geod_inv, geod_fwd = _active_geod_inv_fwd()
        az1_h: float
        s12_h: float
        az1_h, _, s12_h = geod_inv(s_lo1, s_la1, s_lo2, s_la2, False, False, False)
        if s12_h == 0.0 or not _isfinite(s12_h) or not _isfinite(az1_h):
            o_xtd.fill(_NAN)
            o_atd.fill(_NAN)
            return o_xtd, o_atd

        fx = o_xtd.reshape(-1)
        fa = o_atd.reshape(-1)
        if n >= _XTD_BATCH_THRESHOLD:
            la3_f = np.ascontiguousarray(la3_b, dtype=np.float64).reshape(-1)
            lo3_f = np.ascontiguousarray(lo3_b, dtype=np.float64).reshape(-1)
            workers = _effective_intersect_workers(threads, n)
            if workers <= 1:
                _cross_track_batch_newton(
                    np.broadcast_to(np.float64(s_la1), (n,)),
                    np.broadcast_to(np.float64(s_lo1), (n,)),
                    np.broadcast_to(np.float64(s_la2), (n,)),
                    np.broadcast_to(np.float64(s_lo2), (n,)),
                    np.broadcast_to(np.float64(az1_h), (n,)),
                    np.broadcast_to(np.float64(s12_h), (n,)),
                    None,
                    la3_f,
                    lo3_f,
                    fx,
                    fa,
                    clamp=clamp,
                    geod_inv=geod_inv,
                    geod_fwd=geod_fwd,
                )
            else:
                ranges = [((i * n) // workers, ((i + 1) * n) // workers) for i in range(workers)]

                def _run_hoisted_chunk(r: tuple[int, int]) -> None:
                    lo, hi = r
                    m = hi - lo
                    _cross_track_batch_newton(
                        np.broadcast_to(np.float64(s_la1), (m,)),
                        np.broadcast_to(np.float64(s_lo1), (m,)),
                        np.broadcast_to(np.float64(s_la2), (m,)),
                        np.broadcast_to(np.float64(s_lo2), (m,)),
                        np.broadcast_to(np.float64(az1_h), (m,)),
                        np.broadcast_to(np.float64(s12_h), (m,)),
                        None,
                        la3_f[lo:hi],
                        lo3_f[lo:hi],
                        fx[lo:hi],
                        fa[lo:hi],
                        clamp=clamp,
                        geod_inv=geod_inv,
                        geod_fwd=geod_fwd,
                    )

                run_in_pool(_run_hoisted_chunk, ranges)
            return o_xtd, o_atd
        f_la3 = la3_b.flat
        f_lo3 = lo3_b.flat
        for i in range(n):
            fx[i], fa[i] = _cross_track_from_leg(
                s_la1,
                s_lo1,
                s_la2,
                s_lo2,
                az1_h,
                s12_h,
                float(f_la3[i]),
                float(f_lo3[i]),
                clamp=clamp,
                geod_inv=geod_inv,
                geod_fwd=geod_fwd,
            )
        return o_xtd, o_atd

    if la1.shape == lo1.shape == la2.shape == lo2.shape == la3.shape == lo3.shape:
        la1_b, lo1_b, la2_b, lo2_b, la3_b, lo3_b = la1, lo1, la2, lo2, la3, lo3
    else:
        la1_b, lo1_b, la2_b, lo2_b, la3_b, lo3_b = np.broadcast_arrays(la1, lo1, la2, lo2, la3, lo3)
    shape = la1_b.shape
    if out is not None:
        o_xtd, o_atd = _check_out_tuple(out, shape, 2)
        la1_b, lo1_b, la2_b, lo2_b, la3_b, lo3_b = _dealias_inputs(
            (la1_b, lo1_b, la2_b, lo2_b, la3_b, lo3_b), (o_xtd, o_atd)
        )
    else:
        o_xtd = np.empty(shape, dtype=np.float64)
        o_atd = np.empty(shape, dtype=np.float64)

    n = la1_b.size
    if n == 0:
        return o_xtd, o_atd

    fx = o_xtd.reshape(-1)
    fa = o_atd.reshape(-1)
    if n >= _XTD_BATCH_THRESHOLD:
        geod_inv_g, geod_fwd_g = _active_geod_inv_fwd()
        la1_f = np.ascontiguousarray(la1_b, dtype=np.float64).reshape(-1)
        lo1_f = np.ascontiguousarray(lo1_b, dtype=np.float64).reshape(-1)
        la2_f = np.ascontiguousarray(la2_b, dtype=np.float64).reshape(-1)
        lo2_f = np.ascontiguousarray(lo2_b, dtype=np.float64).reshape(-1)
        la3_f = np.ascontiguousarray(la3_b, dtype=np.float64).reshape(-1)
        lo3_f = np.ascontiguousarray(lo3_b, dtype=np.float64).reshape(-1)

        def _run_general_chunk(r: tuple[int, int]) -> None:
            lo, hi = r
            c_la1 = la1_f[lo:hi]
            c_lo1 = lo1_f[lo:hi]
            c_la2 = la2_f[lo:hi]
            c_lo2 = lo2_f[lo:hi]
            valid_leg: _BoolArray = (
                (c_la1 >= -90.0)
                & (c_la1 <= 90.0)
                & (c_la2 >= -90.0)
                & (c_la2 <= 90.0)
                & np.isfinite(c_lo1)
                & np.isfinite(c_lo2)
            )
            if bool(valid_leg.all()):
                az1_f, _, s12_f = geod_inv_g(c_lo1, c_la1, c_lo2, c_la2, False, False, False)
            else:
                az1_f, _, s12_f = geod_inv_g(
                    np.where(valid_leg, c_lo1, 0.0),
                    np.where(valid_leg, c_la1, 0.0),
                    np.where(valid_leg, c_lo2, 0.0),
                    np.where(valid_leg, c_la2, 0.0),
                    False,
                    False,
                    False,
                )
            valid_leg &= (s12_f > 0.0) & np.isfinite(s12_f) & np.isfinite(az1_f)
            _cross_track_batch_newton(
                c_la1,
                c_lo1,
                c_la2,
                c_lo2,
                az1_f,
                s12_f,
                valid_leg,
                la3_f[lo:hi],
                lo3_f[lo:hi],
                fx[lo:hi],
                fa[lo:hi],
                clamp=clamp,
                geod_inv=geod_inv_g,
                geod_fwd=geod_fwd_g,
            )

        workers = _effective_intersect_workers(threads, n)
        if workers <= 1:
            _run_general_chunk((0, n))
        else:
            ranges = [((i * n) // workers, ((i + 1) * n) // workers) for i in range(workers)]
            run_in_pool(_run_general_chunk, ranges)
        return o_xtd, o_atd
    f_la1 = la1_b.flat
    f_lo1 = lo1_b.flat
    f_la2 = la2_b.flat
    f_lo2 = lo2_b.flat
    f_la3 = la3_b.flat
    f_lo3 = lo3_b.flat
    for i in range(n):
        fx[i], fa[i] = geodesic_cross_track_scalar(
            float(f_la1[i]),
            float(f_lo1[i]),
            float(f_la2[i]),
            float(f_lo2[i]),
            float(f_la3[i]),
            float(f_lo3[i]),
            clamp=clamp,
        )
    return o_xtd, o_atd


def _latlon_to_ecef(lats: FloatArray, lons: FloatArray) -> FloatArray:
    """Exact WGS84 geodetic `(lat, lon)` degrees -> `(N, 3)` ECEF coordinates (meters).

    Reduces longitudes via `wrap_lon180` before radian conversion so extreme valid
    longitudes (e.g. `3.6e18` deg) retain full trig precision without false chord error.
    """
    p = lats * _DEG2RAD
    lam = wrap_lon180(lons) * _DEG2RAD
    sp = np.sin(p)
    cp = np.where(np.abs(lats) == 90.0, 0.0, np.cos(p))
    n_rad = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sp * sp)
    out = np.empty((lats.shape[0], 3), dtype=np.float64)
    out[:, 0] = n_rad * cp * np.cos(lam)
    out[:, 1] = n_rad * cp * np.sin(lam)
    out[:, 2] = (n_rad * _ECEF_ONE_M_E2) * sp
    return out


def _polyline_ecef_sagitta_bounds(
    lats: FloatArray,
    lons: FloatArray,
    *,
    leg_lengths: FloatArray | None = None,
) -> tuple[_BoolArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Precompute ECEF leg geometry and provable Prolate-Spheroid sagitta bounds.

    For any rectifiable curve of length `L` joining ECEF endpoints `a` and `b` with
    chord `c = ||b - a||_2`, every point `p` on the curve satisfies
    `dist_R3(p, segment(a, b)) <= delta(L, c) = 0.5 * sqrt(max(0, L^2 - c^2))`, giving
    the exact lower bound `min_{P in leg} d_geod(P, Q) >= dist_R3(q, chord) - delta`.

    When `leg_lengths is None` (WGS84 geodesic legs), applies Schur's Bow Lemma using
    minimum WGS84 radius of curvature `R_min = b^2 / a` (`L <= 2*R_min*arcsin(c/(2*R_min))`
    for `c <= 12.5 Mm`, zero `_GEOD_INV` calls; `delta = +inf` above `12.5 Mm` so
    trans-hemispheric legs are never pruned). When `leg_lengths` is supplied (e.g. exact
    `rhumb_leg_lengths`), uses `L = leg_lengths` directly. Invalid legs receive
    `delta = 0.0` so `inf - delta` never triggers `inf - inf` warnings.
    """
    v_valid = _vertex_valid(lats, lons)
    leg_valid: _BoolArray = v_valid[:-1] & v_valid[1:]
    all_valid = bool(v_valid.all())
    la_s = lats if all_valid else np.where(v_valid, lats, 0.0)
    lo_s = lons if all_valid else np.where(v_valid, lons, 0.0)
    v_xyz = _latlon_to_ecef(la_s, lo_s)
    a_xyz = v_xyz[:-1]
    u_xyz = v_xyz[1:] - a_xyz
    c2: FloatArray = np.einsum("ij,ij->i", u_xyz, u_xyz)

    if leg_lengths is None:
        c = np.sqrt(c2)
        safe = leg_valid & (c <= _SCHUR_CHORD_CUTOFF)
        c_s = np.where(safe, c, 0.0)
        l_up = _SCHUR_TWO_R_MIN * np.arcsin(np.minimum(1.0, c_s / _SCHUR_TWO_R_MIN))
        delta_valid = np.where(
            safe, 0.5 * np.sqrt(np.maximum(0.0, l_up * l_up - c_s * c_s)), np.inf
        )
        delta: FloatArray = np.where(leg_valid, delta_valid, 0.0)
    else:
        fin_l = np.isfinite(leg_lengths)
        l_s = np.where(fin_l, leg_lengths, 0.0)
        delta_valid = np.where(fin_l, 0.5 * np.sqrt(np.maximum(0.0, l_s * l_s - c2)), np.inf)
        delta = np.where(leg_valid, delta_valid, 0.0)
    return leg_valid, a_xyz, u_xyz, c2, delta


def _point_to_chord_dists(
    q_xyz: FloatArray,
    a_xyz: FloatArray,
    u_xyz: FloatArray,
    c2: FloatArray,
    *,
    au: FloatArray | None = None,
) -> FloatArray:
    """Compute exact `(B, L)` 3-D Euclidean distances from `B` queries to `L` ECEF chords."""
    au_vec = np.einsum("ij,ij->i", a_xyz, u_xyz) if au is None else au
    qu = q_xyz @ u_xyz.T
    safe_c2 = np.where(c2 > 0.0, c2, 1.0)
    t = np.clip((qu - au_vec[None, :]) / safe_c2[None, :], 0.0, 1.0)
    t = np.where(c2[None, :] > 0.0, t, 0.0)
    diff = q_xyz[:, None, :] - (a_xyz[None, :, :] + t[:, :, None] * u_xyz[None, :, :])
    dists: FloatArray = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
    return dists


def _nearest_on_path_geodesic_batch(
    la: FloatArray,
    lo: FloatArray,
    qla: FloatArray,
    qlo: FloatArray,
    *,
    threads: int | None = None,
) -> tuple[NDArray[np.intp], FloatArray, FloatArray]:
    """Chord-prefiltered (or direct for `M <= 5`) nearest-leg solver for `Q` flat queries."""
    gb = _active_geodesic_bundle()
    if gb.geod_nearest_on_path is not None:
        res_np: tuple[NDArray[np.intp], FloatArray, FloatArray] = gb.geod_nearest_on_path(
            la,
            lo,
            qla,
            qlo,
            gb.parallel,
            gb.parallel_threshold,
            None if threads is None else int(threads),
        )
        return res_np
    q_n = qla.shape[0]
    m_legs = la.shape[0] - 1
    out_idx: NDArray[np.intp] = np.full(q_n, -1, dtype=np.intp)
    out_xtd: FloatArray = np.full(q_n, _NAN, dtype=np.float64)
    out_atd: FloatArray = np.full(q_n, _NAN, dtype=np.float64)
    if q_n == 0:
        return out_idx, out_xtd, out_atd

    q_valid = _vertex_valid(qla, qlo)
    if not bool(q_valid.any()):
        return out_idx, out_xtd, out_atd

    a1, o1, a2, o2 = la[:-1], lo[:-1], la[1:], lo[1:]

    # Direct exhaustive path for tiny polylines (`M <= 5` vertices) to avoid ECEF overhead.
    if m_legs <= 4:
        v_valid = _vertex_valid(la, lo)
        leg_valid = v_valid[:-1] & v_valid[1:]
        if not bool(leg_valid.any()):
            return out_idx, out_xtd, out_atd
        valid_q = np.flatnonzero(q_valid)
        x_mat, a_mat = geodesic_cross_track(
            a1[:, None],
            o1[:, None],
            a2[:, None],
            o2[:, None],
            qla[valid_q][None, :],
            qlo[valid_q][None, :],
            clamp=True,
            threads=threads,
        )
        zero_mask = leg_valid[:, None] & np.isnan(x_mat)
        if bool(zero_mask.any()):
            lz, qz = np.nonzero(zero_mask)
            q_abs_z = valid_q[qz]
            x_mat[lz, qz] = geodesic_distance(
                a1[lz], o1[lz], qla[q_abs_z], qlo[q_abs_z], threads=threads
            )
            a_mat[lz, qz] = 0.0
        abs_mat = np.where(leg_valid[:, None], np.abs(x_mat), np.inf)
        best_k = np.argmin(abs_mat, axis=0)
        cols = np.arange(valid_q.shape[0])
        out_idx[valid_q] = best_k
        out_xtd[valid_q] = x_mat[best_k, cols]
        out_atd[valid_q] = a_mat[best_k, cols]
        return out_idx, out_xtd, out_atd

    leg_valid, a_xyz, u_xyz, c2, delta = _polyline_ecef_sagitta_bounds(la, lo)
    if not bool(leg_valid.any()):
        return out_idx, out_xtd, out_atd

    au = np.einsum("ij,ij->i", a_xyz, u_xyz)
    valid_q = np.flatnonzero(q_valid)
    q_xyz_all = _latlon_to_ecef(qla[valid_q], qlo[valid_q])
    query_tile = max(1, min(64, 500_000 // max(1, m_legs)))

    for b0 in range(0, valid_q.shape[0], query_tile):
        b1 = min(b0 + query_tile, valid_q.shape[0])
        q_idx_batch = valid_q[b0:b1]
        qb = q_idx_batch.shape[0]
        q_xyz = q_xyz_all[b0:b1]

        d_chord = _point_to_chord_dists(q_xyz, a_xyz, u_xyz, c2, au=au)
        d_chord_masked = np.where(leg_valid[None, :], d_chord, np.inf)
        k0 = np.argmin(d_chord_masked, axis=1)

        q_la_b = qla[q_idx_batch]
        q_lo_b = qlo[q_idx_batch]
        x0, a0 = geodesic_cross_track(
            a1[k0], o1[k0], a2[k0], o2[k0], q_la_b, q_lo_b, clamp=True, threads=threads
        )
        # Substitute exact vertex distance for any degenerate/zero-length valid seed leg
        # (including wrap-equivalent endpoints like (30, 0) -> (30, 360)).
        nan0 = np.isnan(x0)
        if bool(nan0.any()):
            k0_n = k0[nan0]
            x0[nan0] = geodesic_distance(
                a1[k0_n], o1[k0_n], q_la_b[nan0], q_lo_b[nan0], threads=threads
            )
            a0[nan0] = 0.0
        d_upper = np.abs(x0)
        d_upper = np.where(np.isfinite(d_upper), d_upper, np.inf)

        d_lower = d_chord_masked - delta[None, :]
        survive = leg_valid[None, :] & (d_lower <= (d_upper[:, None] + _PREFILTER_SLACK_M))
        survive[np.arange(qb), k0] = False

        out_idx[q_idx_batch] = k0
        out_xtd[q_idx_batch] = x0
        out_atd[q_idx_batch] = a0

        qi_rel, leg_k = np.nonzero(survive)
        if qi_rel.shape[0] > 0:
            q_abs = q_idx_batch[qi_rel]
            xc, ac = geodesic_cross_track(
                a1[leg_k],
                o1[leg_k],
                a2[leg_k],
                o2[leg_k],
                qla[q_abs],
                qlo[q_abs],
                clamp=True,
                threads=threads,
            )
            nanc = np.isnan(xc)
            if bool(nanc.any()):
                lk_n = leg_k[nanc]
                qa_n = q_abs[nanc]
                xc[nanc] = geodesic_distance(
                    a1[lk_n], o1[lk_n], qla[qa_n], qlo[qa_n], threads=threads
                )
                ac[nanc] = 0.0
            abs_xc = np.abs(xc)
            for t_i in range(qi_rel.shape[0]):
                qa = int(q_abs[t_i])
                dk = float(abs_xc[t_i])
                if not _isfinite(dk):
                    continue
                cur_d = abs(float(out_xtd[qa]))
                lk = int(leg_k[t_i])
                if not _isfinite(cur_d) or dk < cur_d or (dk == cur_d and lk < int(out_idx[qa])):
                    out_idx[qa] = lk
                    out_xtd[qa] = float(xc[t_i])
                    out_atd[qa] = float(ac[t_i])

    return out_idx, out_xtd, out_atd


@overload
def geodesic_nearest_on_path(
    lats: ArrayLike,
    lons: ArrayLike,
    lat3: ScalarInput,
    lon3: ScalarInput,
    *,
    threads: int | None = None,
) -> tuple[int, float, float]: ...


@overload
def geodesic_nearest_on_path(
    lats: ArrayLike,
    lons: ArrayLike,
    lat3: ArrayInput,
    lon3: ArrayLike,
    *,
    threads: int | None = None,
) -> tuple[NDArray[np.intp], FloatArray, FloatArray]: ...


@overload
def geodesic_nearest_on_path(
    lats: ArrayLike,
    lons: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayInput,
    *,
    threads: int | None = None,
) -> tuple[NDArray[np.intp], FloatArray, FloatArray]: ...


@overload
def geodesic_nearest_on_path(
    lats: ArrayLike,
    lons: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    *,
    threads: int | None = None,
) -> tuple[int, float, float] | tuple[NDArray[np.intp], FloatArray, FloatArray]: ...


def geodesic_nearest_on_path(
    lats: ArrayLike,
    lons: ArrayLike,
    lat3: Any,
    lon3: Any,
    *,
    threads: int | None = None,
) -> tuple[int, float, float] | tuple[NDArray[np.intp], FloatArray, FloatArray]:
    """Find the closest finite WGS84 geodesic leg of a polyline to `(lat3, lon3)`.

    Uses a provable 3-D ECEF chord-distance lower bound (Prolate-Spheroid Sagitta Theorem
    + Schur's Bow Lemma) to eliminate provably unreachable legs with zero false pruning.
    Supports both scalar query points and NumPy-broadcast query arrays.

    Parameters
    ----------
    lats, lons : array_like
        1-D equal-length polyline vertex arrays (`M >= 2`).
    lat3, lon3 : float or array_like
        Query point latitude(s) and longitude(s) in degrees.
    threads : int or None, optional
        Optional worker thread count override (`>= 1`) for batched queries.

    Returns
    -------
    leg_index : int or ndarray of intp
        Zero-based index `k` of the nearest leg `(lats[k], lons[k]) -> (lats[k+1], lons[k+1])`,
        or `-1` if the query point or all polyline legs are domain-invalid.
    xtd_m : float or ndarray of float64
        Signed clamped cross-track distance in meters (`abs(xtd_m)` is the exact minimum
        point-to-polyline distance; `+` starboard, `-` port relative to leg `k`).
    atd_m : float or ndarray of float64
        Clamped along-track distance along leg `k` in `[0, leg_length]`.

    Examples
    --------
    >>> import dromic
    >>> idx, xtd, atd = dromic.geodesic_nearest_on_path([0.0, 0.0, 1.0], [0.0, 2.0, 2.0], 0.5, 1.0)
    >>> (idx, round(xtd, 1), round(atd, 1))
    (0, -55287.2, 111319.5)
    """
    _check_threads(threads)
    la, lo = _as_vertex_arrays(lats, lons)
    if la.shape[0] < 2:
        raise ValueError(f"Polyline must contain at least 2 vertices, got {la.shape[0]}.")

    if type(lat3) is float and type(lon3) is float:
        if not (-90.0 <= lat3 <= 90.0 and _isfinite(lon3)):
            return -1, _NAN, _NAN
        gb = _active_geodesic_bundle()
        if gb.geod_nearest_on_path_scalar is not None:
            r_idx, r_xtd, r_atd = gb.geod_nearest_on_path_scalar(la, lo, lat3, lon3)
            return int(r_idx), float(r_xtd), float(r_atd)
        idx_1, xtd_1, atd_1 = _nearest_on_path_geodesic_batch(
            la,
            lo,
            np.array([lat3], dtype=np.float64),
            np.array([lon3], dtype=np.float64),
            threads=threads,
        )
        return int(idx_1[0]), float(xtd_1[0]), float(atd_1[0])

    qla_raw = _as_float64_masked_safe(lat3)
    qlo_raw = _as_float64_masked_safe(lon3)
    if qla_raw.ndim == 0 and qlo_raw.ndim == 0:
        la3 = float(qla_raw.item())
        lo3 = float(qlo_raw.item())
        if not (-90.0 <= la3 <= 90.0 and _isfinite(lo3)):
            return -1, _NAN, _NAN
        gb = _active_geodesic_bundle()
        if gb.geod_nearest_on_path_scalar is not None:
            r_idx, r_xtd, r_atd = gb.geod_nearest_on_path_scalar(la, lo, la3, lo3)
            return int(r_idx), float(r_xtd), float(r_atd)
        idx_1, xtd_1, atd_1 = _nearest_on_path_geodesic_batch(
            la,
            lo,
            np.array([la3], dtype=np.float64),
            np.array([lo3], dtype=np.float64),
            threads=threads,
        )
        return int(idx_1[0]), float(xtd_1[0]), float(atd_1[0])

    qla_b, qlo_b = (
        (qla_raw, qlo_raw)
        if qla_raw.shape == qlo_raw.shape
        else np.broadcast_arrays(qla_raw, qlo_raw)
    )
    q_shape = qla_b.shape
    if qla_b.size == 0:
        return (
            np.empty(q_shape, dtype=np.intp),
            np.empty(q_shape, dtype=np.float64),
            np.empty(q_shape, dtype=np.float64),
        )
    qla_f = np.ascontiguousarray(qla_b, dtype=np.float64).reshape(-1)
    qlo_f = np.ascontiguousarray(qlo_b, dtype=np.float64).reshape(-1)
    o_idx, o_xtd, o_atd = _nearest_on_path_geodesic_batch(la, lo, qla_f, qlo_f, threads=threads)
    return o_idx.reshape(q_shape), o_xtd.reshape(q_shape), o_atd.reshape(q_shape)


def _sphere_frame_scalar(
    lat_deg: float, lon_deg: float, az_deg: float
) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]:
    """Exact unit-sphere `(v, t, n = v x t)` with IEEE remainder reduction and zero C calls."""
    p = lat_deg * _DEG2RAD
    sp = math.sin(p)
    cp = 0.0 if abs(lat_deg) == 90.0 else math.cos(p)
    lo_r = lon_deg if -180.0 <= lon_deg <= 180.0 else math.remainder(lon_deg, 360.0)
    az_r = az_deg if -180.0 <= az_deg <= 180.0 else math.remainder(az_deg, 360.0)
    lam = lo_r * _DEG2RAD
    az = az_r * _DEG2RAD
    sl, cl = math.sin(lam), math.cos(lam)
    sa, ca = math.sin(az), math.cos(az)
    vx, vy, vz = cp * cl, cp * sl, sp
    enx, eny, enz = -sp * cl, -sp * sl, cp
    eex, eey = -sl, cl
    tx, ty, tz = ca * enx + sa * eex, ca * eny + sa * eey, ca * enz
    nx, ny, nz = sa * enx - ca * eex, sa * eny - ca * eey, sa * enz
    return (vx, vy, vz), (tx, ty, tz), (nx, ny, nz)


def _intersect_newton_scalar(
    la1: float,
    lo1: float,
    az1: float,
    la2: float,
    lo2: float,
    az2: float,
    s1: float,
    s2: float,
    geod_inv: Callable[..., Any],
    geod_fwd: Callable[..., Any],
) -> tuple[float, float, float, float, float]:
    """Step-clamped 2-D tangent Newton with scale-aware float64 noise-floor exit."""
    prev_d = math.inf
    for _ in range(32):
        x1lo, x1la, b1 = geod_fwd(lo1, la1, az1, s1, False, False, False)
        x2lo, x2la, b2 = geod_fwd(lo2, la2, az2, s2, False, False, False)
        a12, a2f, d_last = geod_inv(x1lo, x1la, x2lo, x2la, False, False, False)
        if not _isfinite(d_last):
            return _NAN, _NAN, _NAN, _NAN, _NAN
        tol_d = max(1e-9, 2e-15 * (abs(s1) + abs(s2)))
        if d_last <= tol_d or (d_last <= 1e-7 and d_last >= prev_d):
            return float(d_last), float(x1la), float(x1lo), s1, s2
        prev_d = float(d_last)
        rot = (a2f - a12) * _DEG2RAD
        b1r = b1 * _DEG2RAD
        b2r = b2 * _DEG2RAD - rot
        u1x, u1y = math.sin(b1r), math.cos(b1r)
        u2x, u2y = math.sin(b2r), math.cos(b2r)
        a12r = a12 * _DEG2RAD
        px, py = d_last * math.sin(a12r), d_last * math.cos(a12r)
        det = -u1x * u2y + u2x * u1y
        if abs(det) < 1e-14:
            break
        t1 = (-px * u2y + u2x * py) / det
        t2 = (u1x * py - u1y * px) / det
        if not (_isfinite(t1) and _isfinite(t2)):
            return _NAN, _NAN, _NAN, _NAN, _NAN
        max_t = max(abs(t1), abs(t2))
        if max_t > 5_000_000.0:
            sc = 5_000_000.0 / max_t
            t1 *= sc
            t2 *= sc
        s1 += t1
        s2 += t2
    if _isfinite(s1) and _isfinite(s2):
        x1lo, x1la, _ = geod_fwd(lo1, la1, az1, s1, False, False, False)
        x2lo, x2la, _ = geod_fwd(lo2, la2, az2, s2, False, False, False)
        _, _, d_final = geod_inv(x1lo, x1la, x2lo, x2la, False, False, False)
        return float(d_final), float(x1la), float(x1lo), s1, s2
    return _NAN, _NAN, _NAN, _NAN, _NAN


def _geodesic_intersect_scalar(
    la1: float, lo1: float, az1: float, la2: float, lo2: float, az2: float
) -> tuple[float, float, float, float]:
    """Fast scalar geodesic intersection via analytic unit-sphere seeding + 2-D tangent Newton."""
    gb = _active_geodesic_bundle()
    if gb.intersect_scalar is not None:
        res_is: tuple[float, float, float, float] = gb.intersect_scalar(
            la1, lo1, az1, la2, lo2, az2
        )
        return res_is
    if not (
        -90.0 <= la1 <= 90.0
        and -90.0 <= la2 <= 90.0
        and _isfinite(lo1)
        and _isfinite(lo2)
        and _isfinite(az1)
        and _isfinite(az2)
    ):
        return _NAN, _NAN, _NAN, _NAN

    geod_inv, geod_fwd = _active_geod_inv_fwd()
    v1, t1, n1 = _sphere_frame_scalar(la1, lo1, az1)
    v2, t2, n2 = _sphere_frame_scalar(la2, lo2, az2)
    cx = n1[1] * n2[2] - n1[2] * n2[1]
    cy = n1[2] * n2[0] - n1[0] * n2[2]
    cz = n1[0] * n2[1] - n1[1] * n2[0]
    nx = math.sqrt(cx * cx + cy * cy + cz * cz)

    # Coincident start check using `||n1 x n2||` so exact poles with `lon1 != lon2` work cleanly.
    lo1_r = lo1 if -180.0 <= lo1 <= 180.0 else math.remainder(lo1, 360.0)
    lo2_r = lo2 if -180.0 <= lo2 <= 180.0 else math.remainder(lo2, 360.0)
    if abs(la1 - la2) < 1e-7 and (
        abs(la1) >= 89.9999999 or abs(math.remainder(lo2_r - lo1_r, 360.0)) < 1e-7
    ):
        _, _, d0 = geod_inv(lo1, la1, lo2, la2, False, False, False)
        if d0 <= 1e-12:
            if nx <= 1e-12:
                return _NAN, _NAN, _NAN, _NAN
            return (0.0 if la1 == 0.0 else la1), wrap_lon180_scalar(lo1), 0.0, 0.0

    seeds: tuple[tuple[float, float], ...]
    if nx >= 1e-14:
        inv_nx = 1.0 / nx
        ux, uy, uz = cx * inv_nx, cy * inv_nx, cz * inv_nx
        d1t = ux * t1[0] + uy * t1[1] + uz * t1[2]
        d1v = ux * v1[0] + uy * v1[1] + uz * v1[2]
        d2t = ux * t2[0] + uy * t2[1] + uz * t2[2]
        d2v = ux * v2[0] + uy * v2[1] + uz * v2[2]
        s1_a = _R_MEAN * math.atan2(d1t, d1v)
        s2_a = _R_MEAN * math.atan2(d2t, d2v)
        s1_b = _R_MEAN * math.atan2(-d1t, -d1v)
        s2_b = _R_MEAN * math.atan2(-d2t, -d2v)
        if abs(s1_a) + abs(s2_a) <= abs(s1_b) + abs(s2_b):
            seeds = ((s1_a, s2_a), (s1_b, s2_b))
        else:
            seeds = ((s1_b, s2_b), (s1_a, s2_a))
    else:
        seeds = ((0.0, 0.0),)

    best: tuple[float, float, float, float, float] | None = None
    for idx_s, (s1_0, s2_0) in enumerate(seeds):
        d_fin, x1la, x1lo, s1_r, s2_r = _intersect_newton_scalar(
            la1, lo1, az1, la2, lo2, az2, s1_0, s2_0, geod_inv, geod_fwd
        )
        if _isfinite(d_fin) and d_fin <= 1e-6:
            cost = abs(s1_r) + abs(s2_r)
            if best is None or cost < best[0]:
                best = (cost, x1la, x1lo, s1_r, s2_r)
            if idx_s == 0 and cost <= 18_500_000.0:
                break

    if best is None:
        return _NAN, _NAN, _NAN, _NAN
    _, lat_r, lon_r, s1_r, s2_r = best
    return (
        0.0 if lat_r == 0.0 else lat_r,
        wrap_lon180_scalar(lon_r),
        0.0 if s1_r == 0.0 else s1_r,
        0.0 if s2_r == 0.0 else s2_r,
    )


def _effective_intersect_workers(threads: int | None, n: int) -> int:
    """Resolve worker count for multi-iteration intersection batches (~6-9 C calls/lane)."""
    cfg_workers, threshold = _GEOD_THREADS_CONFIG
    eff_workers = cfg_workers if threads is None else int(threads)
    if eff_workers <= 1:
        return 1
    eff_thresh = max(512, threshold // 8)
    if n < eff_thresh:
        return 1
    return min(eff_workers, max(1, n // 256))


def _intersect_batch_chunk(
    la1: FloatArray,
    lo1: FloatArray,
    az1: FloatArray,
    la2: FloatArray,
    lo2: FloatArray,
    az2: FloatArray,
    o_lat: FloatArray,
    o_lon: FloatArray,
    o_s1: FloatArray,
    o_s2: FloatArray,
    offset: int,
    *,
    segment_mode: bool = False,
    geod_inv: Callable[..., Any] | None = None,
    geod_fwd: Callable[..., Any] | None = None,
) -> list[int]:
    """Vectorized analytic seeding + active-lane compressed inplace 2-D Newton."""
    if geod_inv is None or geod_fwd is None:
        geod_inv, geod_fwd = _active_geod_inv_fwd()
    n = la1.shape[0]
    valid: _BoolArray = (
        (la1 >= -90.0)
        & (la1 <= 90.0)
        & (la2 >= -90.0)
        & (la2 <= 90.0)
        & np.isfinite(lo1)
        & np.isfinite(lo2)
        & np.isfinite(az1)
        & np.isfinite(az2)
    )
    all_valid = bool(valid.all())
    la1_s = la1 if all_valid else np.where(valid, la1, 0.0)
    lo1_s = lo1 if all_valid else np.where(valid, lo1, 0.0)
    az1_s = az1 if all_valid else np.where(valid, az1, 0.0)
    la2_s = la2 if all_valid else np.where(valid, la2, 0.0)
    lo2_s = lo2 if all_valid else np.where(valid, lo2, 0.0)
    az2_s = az2 if all_valid else np.where(valid, az2, 0.0)

    # Unconditional IEEE remainder reduction preserves trig precision at |lon|,|az| ~ 1e18
    # and guarantees strict 0-ULP batch-lane independence.
    lo1_r = rem360_ieee(lo1_s)
    az1_r = rem360_ieee(az1_s)
    lo2_r = rem360_ieee(lo2_s)
    az2_r = rem360_ieee(az2_s)

    p1, l1, a1 = la1_s * _DEG2RAD, lo1_r * _DEG2RAD, az1_r * _DEG2RAD
    sp1 = np.sin(p1)
    cp1 = np.where(np.abs(la1_s) == 90.0, 0.0, np.cos(p1))
    sl1, cl1 = np.sin(l1), np.cos(l1)
    sa1, ca1 = np.sin(a1), np.cos(a1)
    v1x, v1y, v1z = cp1 * cl1, cp1 * sl1, sp1
    en1x, en1y, en1z = -sp1 * cl1, -sp1 * sl1, cp1
    ee1x, ee1y = -sl1, cl1
    t1x, t1y, t1z = ca1 * en1x + sa1 * ee1x, ca1 * en1y + sa1 * ee1y, ca1 * en1z
    n1x, n1y, n1z = sa1 * en1x - ca1 * ee1x, sa1 * en1y - ca1 * ee1y, sa1 * en1z

    p2, l2, a2 = la2_s * _DEG2RAD, lo2_r * _DEG2RAD, az2_r * _DEG2RAD
    sp2 = np.sin(p2)
    cp2 = np.where(np.abs(la2_s) == 90.0, 0.0, np.cos(p2))
    sl2, cl2 = np.sin(l2), np.cos(l2)
    sa2, ca2 = np.sin(a2), np.cos(a2)
    v2x, v2y, v2z = cp2 * cl2, cp2 * sl2, sp2
    en2x, en2y, en2z = -sp2 * cl2, -sp2 * sl2, cp2
    ee2x, ee2y = -sl2, cl2
    t2x, t2y, t2z = ca2 * en2x + sa2 * ee2x, ca2 * en2y + sa2 * ee2y, ca2 * en2z
    n2x, n2y, n2z = sa2 * en2x - ca2 * ee2x, sa2 * en2y - ca2 * ee2y, sa2 * en2z

    cx = n1y * n2z - n1z * n2y
    cy = n1z * n2x - n1x * n2z
    cz = n1x * n2y - n1y * n2x
    nx = np.sqrt(cx * cx + cy * cy + cz * cz)

    coinc: _BoolArray = (
        valid
        & (np.abs(la1_s - la2_s) < 1e-7)
        & ((np.abs(la1_s) >= 89.9999999) | (np.abs(rem360_ieee(lo2_r - lo1_r)) < 1e-7))
    )
    fallback: _BoolArray = valid & ((nx < 1e-10) | coinc)
    active: _BoolArray = valid & (~fallback)

    o_lat.fill(_NAN)
    o_lon.fill(_NAN)
    o_s1.fill(_NAN)
    o_s2.fill(_NAN)

    if bool(active.any()):
        safe_nx = np.where(active, nx, 1.0)
        ux, uy, uz = cx / safe_nx, cy / safe_nx, cz / safe_nx
        d1t = ux * t1x + uy * t1y + uz * t1z
        d1v = ux * v1x + uy * v1y + uz * v1z
        d2t = ux * t2x + uy * t2y + uz * t2z
        d2v = ux * v2x + uy * v2y + uz * v2z
        s1_a = _R_MEAN * np.arctan2(d1t, d1v)
        s2_a = _R_MEAN * np.arctan2(d2t, d2v)
        s1_b = _R_MEAN * np.arctan2(-d1t, -d1v)
        s2_b = _R_MEAN * np.arctan2(-d2t, -d2v)

        cost_a = np.abs(s1_a) + np.abs(s2_a)
        cost_b = np.abs(s1_b) + np.abs(s2_b)
        use_a = cost_a <= cost_b
        s1: FloatArray = np.where(use_a, s1_a, s1_b)
        s2: FloatArray = np.where(use_a, s2_a, s2_b)

        if not segment_mode:
            near_ambig = active & (np.minimum(cost_a, cost_b) > 18_500_000.0)
            if bool(near_ambig.any()):
                fallback |= near_ambig
                active &= ~near_ambig

        lat_cur = np.full(n, _NAN, dtype=np.float64)
        lon_cur = np.full(n, _NAN, dtype=np.float64)
        prev_d = np.full(n, np.inf, dtype=np.float64)

        b1_lo = np.empty(n, dtype=np.float64)
        b1_la = np.empty(n, dtype=np.float64)
        b1_az = np.empty(n, dtype=np.float64)
        b1_s = np.empty(n, dtype=np.float64)
        b2_lo = np.empty(n, dtype=np.float64)
        b2_la = np.empty(n, dtype=np.float64)
        b2_az = np.empty(n, dtype=np.float64)
        b2_s = np.empty(n, dtype=np.float64)
        i_a12 = np.empty(n, dtype=np.float64)
        i_a2f = np.empty(n, dtype=np.float64)
        i_d = np.empty(n, dtype=np.float64)

        for _ in range(10):
            if not bool(active.any()):
                break
            idx = np.flatnonzero(active)
            m = idx.shape[0]
            x1lo, x1la, b1, s1_b_v = b1_lo[:m], b1_la[:m], b1_az[:m], b1_s[:m]
            x2lo, x2la, b2, s2_b_v = b2_lo[:m], b2_la[:m], b2_az[:m], b2_s[:m]
            x1lo[:] = lo1_s[idx]
            x1la[:] = la1_s[idx]
            b1[:] = az1_s[idx]
            s1_b_v[:] = s1[idx]
            geod_fwd(x1lo, x1la, b1, s1_b_v, False, True, False)

            x2lo[:] = lo2_s[idx]
            x2la[:] = la2_s[idx]
            b2[:] = az2_s[idx]
            s2_b_v[:] = s2[idx]
            geod_fwd(x2lo, x2la, b2, s2_b_v, False, True, False)

            a12, a2f, d_last = i_a12[:m], i_a2f[:m], i_d[:m]
            np.copyto(a12, x1lo)
            np.copyto(a2f, x1la)
            np.copyto(d_last, x2lo)
            geod_inv(a12, a2f, d_last, x2la, False, True, False)

            bad = ~np.isfinite(d_last)
            tol_d = np.maximum(1e-9, 2e-15 * (np.abs(s1_b_v) + np.abs(s2_b_v)))
            conv = (~bad) & ((d_last <= tol_d) | ((d_last <= 1e-7) & (d_last >= prev_d[idx])))
            if bool(conv.any()):
                ok = idx[conv]
                lat_cur[ok] = x1la[conv]
                lon_cur[ok] = x1lo[conv]
                active[ok] = False
            if bool(bad.any()):
                fb = idx[bad]
                fallback[fb] = True
                active[fb] = False

            rem = ~(bad | conv)
            if not bool(rem.any()):
                break
            idx_r = idx[rem]
            prev_d[idx_r] = d_last[rem]
            rot = (a2f[rem] - a12[rem]) * _DEG2RAD
            b1r = b1[rem] * _DEG2RAD
            b2r = b2[rem] * _DEG2RAD - rot
            u1x, u1y = np.sin(b1r), np.cos(b1r)
            u2x, u2y = np.sin(b2r), np.cos(b2r)
            a12r = a12[rem] * _DEG2RAD
            d_r = d_last[rem]
            px, py = d_r * np.sin(a12r), d_r * np.cos(a12r)
            det = -u1x * u2y + u2x * u1y
            bad_det = np.abs(det) < 1e-12
            safe_det = np.where(bad_det, 1.0, det)
            t1_s = (-px * u2y + u2x * py) / safe_det
            t2_s = (u1x * py - u1y * px) / safe_det
            bad_step = bad_det | (~np.isfinite(t1_s)) | (~np.isfinite(t2_s))
            if bool(bad_step.any()):
                fb2 = idx_r[bad_step]
                fallback[fb2] = True
                active[fb2] = False
            ok_step = ~bad_step
            if bool(ok_step.any()):
                idx_ok = idx_r[ok_step]
                t1_o, t2_o = t1_s[ok_step], t2_s[ok_step]
                max_t = np.maximum(np.abs(t1_o), np.abs(t2_o))
                sc = np.where(max_t > 5_000_000.0, 5_000_000.0 / np.maximum(max_t, 1.0), 1.0)
                s1[idx_ok] += t1_o * sc
                s2[idx_ok] += t2_o * sc

        if bool(active.any()):
            fallback |= active
        solved: _BoolArray = valid & (~fallback) & np.isfinite(lat_cur)
        if bool(solved.any()):
            if not segment_mode:
                post_ambig = solved & ((np.abs(s1) + np.abs(s2)) > 18_500_000.0)
                if bool(post_ambig.any()):
                    fallback |= post_ambig
                    solved &= ~post_ambig
            o_lat[solved] = lat_cur[solved] + 0.0
            lon_w = lon_cur[solved]
            lon_w = np.where(lon_w >= 180.0, -180.0, lon_w) + 0.0
            o_lon[solved] = lon_w
            o_s1[solved] = s1[solved] + 0.0
            o_s2[solved] = s2[solved] + 0.0

    return [offset + int(i) for i in np.flatnonzero(fallback)] if bool(fallback.any()) else []


@overload
def geodesic_intersect(
    lat1: ScalarInput,
    lon1: ScalarInput,
    azi1: ScalarInput,
    lat2: ScalarInput,
    lon2: ScalarInput,
    azi2: ScalarInput,
    *,
    threads: int | None = None,
) -> tuple[float, float, float, float]: ...


@overload
def geodesic_intersect(
    lat1: ArrayInput,
    lon1: ArrayLike,
    azi1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    azi2: ArrayLike,
    *,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_intersect(
    lat1: ArrayLike,
    lon1: ArrayInput,
    azi1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    azi2: ArrayLike,
    *,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_intersect(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi1: ArrayInput,
    lat2: ArrayLike,
    lon2: ArrayLike,
    azi2: ArrayLike,
    *,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_intersect(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi1: ArrayLike,
    lat2: ArrayInput,
    lon2: ArrayLike,
    azi2: ArrayLike,
    *,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_intersect(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayInput,
    azi2: ArrayLike,
    *,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_intersect(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    azi2: ArrayInput,
    *,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_intersect(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    azi2: ArrayLike,
    *,
    threads: int | None = None,
) -> tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


def geodesic_intersect(
    lat1: Any,
    lon1: Any,
    azi1: Any,
    lat2: Any,
    lon2: Any,
    azi2: Any,
    *,
    threads: int | None = None,
) -> tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Find the closest primary intersection of two WGS84 geodesics `(lat, lon, s1, s2)`.

    Solves for the intersection minimizing `|s1| + |s2|` of the infinite geodesics defined
    by `(lat1, lon1, azi1)` and `(lat2, lon2, azi2)` via analytic unit-sphere seeding and
    step-clamped 2-D tangent Newton iteration (native Rust Karney in `'rust'` mode, or
    public `pyproj.Geod.fwd`/`inv` in `'pyproj'` mode).
    Supports both scalar inputs and NumPy-broadcast arrays.

    Returns `NaN`s on invalid domain inputs, collinear/coincident geodesics, or grazing
    non-convergence (`residual > 1e-6 m`).

    Parameters
    ----------
    lat1, lon1, azi1 : float or array_like
        First geodesic origin latitude, longitude, and initial azimuth (degrees).
    lat2, lon2, azi2 : float or array_like
        Second geodesic origin latitude, longitude, and initial azimuth (degrees).
    threads : int or None, optional
        Optional worker thread count override (`>= 1`) for batch inputs.

    Examples
    --------
    >>> import dromic
    >>> lat, lon, s1, s2 = dromic.geodesic_intersect(0.0, 0.0, 45.0, 0.0, 2.0, 315.0)
    >>> (round(lat, 4), round(lon, 4))
    (1.0066, 1.0)
    """
    if (
        threads is None
        and type(lat1) is float
        and type(lon1) is float
        and type(azi1) is float
        and type(lat2) is float
        and type(lon2) is float
        and type(azi2) is float
    ):
        return _geodesic_intersect_scalar(lat1, lon1, azi1, lat2, lon2, azi2)

    _check_threads(threads)
    if (
        type(lat1) is float
        and type(lon1) is float
        and type(azi1) is float
        and type(lat2) is float
        and type(lon2) is float
        and type(azi2) is float
    ):
        return _geodesic_intersect_scalar(lat1, lon1, azi1, lat2, lon2, azi2)

    la1 = _as_float64_masked_safe(lat1)
    lo1 = _as_float64_masked_safe(lon1)
    az1 = _as_float64_masked_safe(azi1)
    la2 = _as_float64_masked_safe(lat2)
    lo2 = _as_float64_masked_safe(lon2)
    az2 = _as_float64_masked_safe(azi2)

    if (
        la1.ndim == 0
        and lo1.ndim == 0
        and az1.ndim == 0
        and la2.ndim == 0
        and lo2.ndim == 0
        and az2.ndim == 0
    ):
        return _geodesic_intersect_scalar(
            float(la1.item()),
            float(lo1.item()),
            float(az1.item()),
            float(la2.item()),
            float(lo2.item()),
            float(az2.item()),
        )

    gb = _active_geodesic_bundle()
    if gb.intersect_batch is not None:
        res_ib: tuple[FloatArray, FloatArray, FloatArray, FloatArray] = gb.intersect_batch(
            la1,
            lo1,
            az1,
            la2,
            lo2,
            az2,
            None if threads is None else int(threads),
            gb.parallel,
            gb.parallel_threshold,
        )
        return res_ib

    if la1.shape == lo1.shape == az1.shape == la2.shape == lo2.shape == az2.shape:
        la1_b, lo1_b, az1_b, la2_b, lo2_b, az2_b = la1, lo1, az1, la2, lo2, az2
    else:
        la1_b, lo1_b, az1_b, la2_b, lo2_b, az2_b = np.broadcast_arrays(la1, lo1, az1, la2, lo2, az2)
    shape = la1_b.shape
    n = la1_b.size
    o_lat = np.empty(shape, dtype=np.float64)
    o_lon = np.empty(shape, dtype=np.float64)
    o_s1 = np.empty(shape, dtype=np.float64)
    o_s2 = np.empty(shape, dtype=np.float64)
    if n == 0:
        return o_lat, o_lon, o_s1, o_s2

    fl_lat = o_lat.reshape(-1)
    fl_lon = o_lon.reshape(-1)
    fl_s1 = o_s1.reshape(-1)
    fl_s2 = o_s2.reshape(-1)

    if n < _INTERSECT_BATCH_THRESHOLD:
        f1, f2, f3 = la1_b.flat, lo1_b.flat, az1_b.flat
        f4, f5, f6 = la2_b.flat, lo2_b.flat, az2_b.flat
        for i in range(n):
            fl_lat[i], fl_lon[i], fl_s1[i], fl_s2[i] = _geodesic_intersect_scalar(
                float(f1[i]), float(f2[i]), float(f3[i]), float(f4[i]), float(f5[i]), float(f6[i])
            )
        return o_lat, o_lon, o_s1, o_s2

    la1_f = np.ascontiguousarray(la1_b, dtype=np.float64).reshape(-1)
    lo1_f = np.ascontiguousarray(lo1_b, dtype=np.float64).reshape(-1)
    az1_f = np.ascontiguousarray(az1_b, dtype=np.float64).reshape(-1)
    la2_f = np.ascontiguousarray(la2_b, dtype=np.float64).reshape(-1)
    lo2_f = np.ascontiguousarray(lo2_b, dtype=np.float64).reshape(-1)
    az2_f = np.ascontiguousarray(az2_b, dtype=np.float64).reshape(-1)

    geod_inv_i, geod_fwd_i = _active_geod_inv_fwd()
    workers = _effective_intersect_workers(threads, n)
    fb_all: list[int] = []
    if workers <= 1:
        fb_all = _intersect_batch_chunk(
            la1_f,
            lo1_f,
            az1_f,
            la2_f,
            lo2_f,
            az2_f,
            fl_lat,
            fl_lon,
            fl_s1,
            fl_s2,
            0,
            geod_inv=geod_inv_i,
            geod_fwd=geod_fwd_i,
        )
    else:
        ranges = [((i * n) // workers, ((i + 1) * n) // workers) for i in range(workers)]
        chunk_fbs = run_in_pool(
            lambda r: _intersect_batch_chunk(
                la1_f[r[0] : r[1]],
                lo1_f[r[0] : r[1]],
                az1_f[r[0] : r[1]],
                la2_f[r[0] : r[1]],
                lo2_f[r[0] : r[1]],
                az2_f[r[0] : r[1]],
                fl_lat[r[0] : r[1]],
                fl_lon[r[0] : r[1]],
                fl_s1[r[0] : r[1]],
                fl_s2[r[0] : r[1]],
                r[0],
                geod_inv=geod_inv_i,
                geod_fwd=geod_fwd_i,
            ),
            ranges,
        )
        for fb in chunk_fbs:
            fb_all.extend(fb)

    for i in fb_all:
        fl_lat[i], fl_lon[i], fl_s1[i], fl_s2[i] = _geodesic_intersect_scalar(
            float(la1_f[i]),
            float(lo1_f[i]),
            float(az1_f[i]),
            float(la2_f[i]),
            float(lo2_f[i]),
            float(az2_f[i]),
        )
    return o_lat, o_lon, o_s1, o_s2


def _geodesic_segment_intersect_scalar(
    la1: float,
    lo1: float,
    la2: float,
    lo2: float,
    la3: float,
    lo3: float,
    la4: float,
    lo4: float,
) -> tuple[float, float, float, float]:
    """Scalar finite segment intersection with midpoint seeding and 2-seed ambiguity guard."""
    gb = _active_geodesic_bundle()
    if gb.segment_intersect_scalar is not None:
        res_ss: tuple[float, float, float, float] = gb.segment_intersect_scalar(
            la1, lo1, la2, lo2, la3, lo3, la4, lo4
        )
        return res_ss
    if not (
        -90.0 <= la1 <= 90.0
        and -90.0 <= la2 <= 90.0
        and -90.0 <= la3 <= 90.0
        and -90.0 <= la4 <= 90.0
        and _isfinite(lo1)
        and _isfinite(lo2)
        and _isfinite(lo3)
        and _isfinite(lo4)
    ):
        return _NAN, _NAN, _NAN, _NAN

    geod_inv, geod_fwd = _active_geod_inv_fwd()
    az1, _, s12_a = geod_inv(lo1, la1, lo2, la2, False, False, False)
    az2, _, s12_b = geod_inv(lo3, la3, lo4, la4, False, False, False)
    if not (
        _isfinite(s12_a)
        and _isfinite(s12_b)
        and s12_a > 0.0
        and s12_b > 0.0
        and _isfinite(az1)
        and _isfinite(az2)
    ):
        return _NAN, _NAN, _NAN, _NAN

    half_a = 0.5 * float(s12_a)
    half_b = 0.5 * float(s12_b)
    m1_lo, m1_la, m1_az = geod_fwd(lo1, la1, az1, half_a, False, False, False)
    m2_lo, m2_la, m2_az = geod_fwd(lo3, la3, az2, half_b, False, False, False)
    m1_la_f, m1_lo_f, m1_az_f = float(m1_la), float(m1_lo), float(m1_az)
    m2_la_f, m2_lo_f, m2_az_f = float(m2_la), float(m2_lo), float(m2_az)

    v1, t1, n1 = _sphere_frame_scalar(m1_la_f, m1_lo_f, m1_az_f)
    v2, t2, n2 = _sphere_frame_scalar(m2_la_f, m2_lo_f, m2_az_f)
    cx = n1[1] * n2[2] - n1[2] * n2[1]
    cy = n1[2] * n2[0] - n1[0] * n2[2]
    cz = n1[0] * n2[1] - n1[1] * n2[0]
    nx = math.sqrt(cx * cx + cy * cy + cz * cz)

    m1_lo_r = m1_lo_f if -180.0 <= m1_lo_f <= 180.0 else math.remainder(m1_lo_f, 360.0)
    m2_lo_r = m2_lo_f if -180.0 <= m2_lo_f <= 180.0 else math.remainder(m2_lo_f, 360.0)
    if abs(m1_la_f - m2_la_f) < 1e-7 and (
        abs(m1_la_f) >= 89.9999999 or abs(math.remainder(m2_lo_r - m1_lo_r, 360.0)) < 1e-7
    ):
        _, _, d0 = geod_inv(m1_lo_f, m1_la_f, m2_lo_f, m2_la_f, False, False, False)
        if d0 <= 1e-12:
            if nx <= 1e-12:
                return _NAN, _NAN, _NAN, _NAN
            return (
                0.0 if m1_la_f == 0.0 else m1_la_f,
                wrap_lon180_scalar(m1_lo_f),
                half_a,
                half_b,
            )

    if nx < 1e-14:
        return _NAN, _NAN, _NAN, _NAN

    inv_nx = 1.0 / nx
    ux, uy, uz = cx * inv_nx, cy * inv_nx, cz * inv_nx
    d1t = ux * t1[0] + uy * t1[1] + uz * t1[2]
    d1v = ux * v1[0] + uy * v1[1] + uz * v1[2]
    d2t = ux * t2[0] + uy * t2[1] + uz * t2[2]
    d2v = ux * v2[0] + uy * v2[1] + uz * v2[2]
    u1_a = _R_MEAN * math.atan2(d1t, d1v)
    u2_a = _R_MEAN * math.atan2(d2t, d2v)
    u1_b = _R_MEAN * math.atan2(-d1t, -d1v)
    u2_b = _R_MEAN * math.atan2(-d2t, -d2v)
    seeds = (
        ((u1_a, u2_a), (u1_b, u2_b))
        if abs(u1_a) + abs(u2_a) <= abs(u1_b) + abs(u2_b)
        else ((u1_b, u2_b), (u1_a, u2_a))
    )

    s12_af = float(s12_a)
    s12_bf = float(s12_b)
    best: tuple[float, float, float, float, float] | None = None
    for idx_s, (u1_0, u2_0) in enumerate(seeds):
        if idx_s == 1 and best is not None:
            break
        if idx_s == 1 and (abs(u1_0) > half_a + 300_000.0 or abs(u2_0) > half_b + 300_000.0):
            continue
        d_fin, x1la, x1lo, u1_r, u2_r = _intersect_newton_scalar(
            m1_la_f, m1_lo_f, m1_az_f, m2_la_f, m2_lo_f, m2_az_f, u1_0, u2_0, geod_inv, geod_fwd
        )
        if _isfinite(d_fin) and d_fin <= 1e-6:
            s1_r = u1_r + half_a
            s2_r = u2_r + half_b
            if (
                -_SEG_TOL_M <= s1_r <= s12_af + _SEG_TOL_M
                and -_SEG_TOL_M <= s2_r <= s12_bf + _SEG_TOL_M
            ):
                s1_c = 0.0 if s1_r <= 0.0 else (s12_af if s1_r >= s12_af else s1_r)
                s2_c = 0.0 if s2_r <= 0.0 else (s12_bf if s2_r >= s12_bf else s2_r)
                cost = abs(u1_r) + abs(u2_r)
                if best is None or cost < best[0]:
                    best = (cost, x1la, x1lo, s1_c, s2_c)
                if (
                    idx_s == 0
                    and max(abs(u1_r), abs(u2_r)) <= _SEG_AMBIG_DIST
                    and max(half_a, half_b) <= 8_500_000.0
                ):
                    break

    if best is None:
        return _NAN, _NAN, _NAN, _NAN
    _, lat_r, lon_r, s1_c, s2_c = best
    return (
        0.0 if lat_r == 0.0 else lat_r,
        wrap_lon180_scalar(lon_r),
        0.0 if s1_c == 0.0 else s1_c,
        0.0 if s2_c == 0.0 else s2_c,
    )


@overload
def geodesic_segment_intersect(
    lat1: ScalarInput,
    lon1: ScalarInput,
    lat2: ScalarInput,
    lon2: ScalarInput,
    lat3: ScalarInput,
    lon3: ScalarInput,
    lat4: ScalarInput,
    lon4: ScalarInput,
    *,
    threads: int | None = None,
) -> tuple[float, float, float, float]: ...


@overload
def geodesic_segment_intersect(
    lat1: ArrayInput,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    lat4: ArrayLike,
    lon4: ArrayLike,
    *,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_segment_intersect(
    lat1: ArrayLike,
    lon1: ArrayInput,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    lat4: ArrayLike,
    lon4: ArrayLike,
    *,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_segment_intersect(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayInput,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    lat4: ArrayLike,
    lon4: ArrayLike,
    *,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_segment_intersect(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayInput,
    lat3: ArrayLike,
    lon3: ArrayLike,
    lat4: ArrayLike,
    lon4: ArrayLike,
    *,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_segment_intersect(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayInput,
    lon3: ArrayLike,
    lat4: ArrayLike,
    lon4: ArrayLike,
    *,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_segment_intersect(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayInput,
    lat4: ArrayLike,
    lon4: ArrayLike,
    *,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_segment_intersect(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    lat4: ArrayInput,
    lon4: ArrayLike,
    *,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_segment_intersect(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    lat4: ArrayLike,
    lon4: ArrayInput,
    *,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_segment_intersect(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    lat4: ArrayLike,
    lon4: ArrayLike,
    *,
    threads: int | None = None,
) -> tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


def geodesic_segment_intersect(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
    lat3: Any,
    lon3: Any,
    lat4: Any,
    lon4: Any,
    *,
    threads: int | None = None,
) -> tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Find the intersection of two finite WGS84 geodesic segments `(lat, lon, s1, s2)`.

    Computes the unique crossing of shortest geodesic segment `(lat1, lon1) -> (lat2, lon2)`
    and `(lat3, lon3) -> (lat4, lon4)` using midpoint-centered 3-D spherical seeding and
    step-clamped 2-D tangent Newton (with 2-seed near-antipodal ambiguity fallback so
    trans-oceanic segments crossing near endpoints are handled cleanly).

    Contract:
    - Returns `(lat, lon, s1, s2)` with `s1 in [0, L1]` and `s2 in [0, L2]` (meters from
      segment starts, endpoint-touching tolerance `1e-6 m`).
    - Returns `NaN`s when the finite segments do not intersect, either segment is degenerate
      (zero length) or domain-invalid, or the two segments are **collinear / overlapping**.

    Parameters
    ----------
    lat1, lon1, lat2, lon2 : float or array_like
        Endpoints of the first finite geodesic segment (degrees).
    lat3, lon3, lat4, lon4 : float or array_like
        Endpoints of the second finite geodesic segment (degrees).
    threads : int or None, optional
        Optional worker thread count override (`>= 1`) for batch inputs.

    Examples
    --------
    >>> import dromic
    >>> lat, lon, s1, s2 = dromic.geodesic_segment_intersect(0.0, 0.0, 2.0, 2.0, 2.0, 0.0, 0.0, 2.0)
    >>> (round(lat, 4), round(lon, 4))
    (1.0005, 1.0)
    """
    if (
        threads is None
        and type(lat1) is float
        and type(lon1) is float
        and type(lat2) is float
        and type(lon2) is float
        and type(lat3) is float
        and type(lon3) is float
        and type(lat4) is float
        and type(lon4) is float
    ):
        return _geodesic_segment_intersect_scalar(lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4)

    _check_threads(threads)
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
        return _geodesic_segment_intersect_scalar(lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4)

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
        return _geodesic_segment_intersect_scalar(
            float(a1.item()),
            float(o1.item()),
            float(a2.item()),
            float(o2.item()),
            float(a3.item()),
            float(o3.item()),
            float(a4.item()),
            float(o4.item()),
        )

    gb = _active_geodesic_bundle()
    if gb.segment_intersect_batch is not None:
        res_sb: tuple[FloatArray, FloatArray, FloatArray, FloatArray] = gb.segment_intersect_batch(
            a1,
            o1,
            a2,
            o2,
            a3,
            o3,
            a4,
            o4,
            None if threads is None else int(threads),
            gb.parallel,
            gb.parallel_threshold,
        )
        return res_sb

    if a1.shape == o1.shape == a2.shape == o2.shape == a3.shape == o3.shape == a4.shape == o4.shape:
        a1_b, o1_b, a2_b, o2_b, a3_b, o3_b, a4_b, o4_b = a1, o1, a2, o2, a3, o3, a4, o4
    else:
        a1_b, o1_b, a2_b, o2_b, a3_b, o3_b, a4_b, o4_b = np.broadcast_arrays(
            a1, o1, a2, o2, a3, o3, a4, o4
        )
    shape = a1_b.shape
    n = a1_b.size
    o_lat = np.empty(shape, dtype=np.float64)
    o_lon = np.empty(shape, dtype=np.float64)
    o_s1 = np.empty(shape, dtype=np.float64)
    o_s2 = np.empty(shape, dtype=np.float64)
    if n == 0:
        return o_lat, o_lon, o_s1, o_s2

    fl_lat = o_lat.reshape(-1)
    fl_lon = o_lon.reshape(-1)
    fl_s1 = o_s1.reshape(-1)
    fl_s2 = o_s2.reshape(-1)

    if n < _INTERSECT_BATCH_THRESHOLD:
        f1, f2, f3, f4 = a1_b.flat, o1_b.flat, a2_b.flat, o2_b.flat
        f5, f6, f7, f8 = a3_b.flat, o3_b.flat, a4_b.flat, o4_b.flat
        for i in range(n):
            fl_lat[i], fl_lon[i], fl_s1[i], fl_s2[i] = _geodesic_segment_intersect_scalar(
                float(f1[i]),
                float(f2[i]),
                float(f3[i]),
                float(f4[i]),
                float(f5[i]),
                float(f6[i]),
                float(f7[i]),
                float(f8[i]),
            )
        return o_lat, o_lon, o_s1, o_s2

    a1_f = np.ascontiguousarray(a1_b, dtype=np.float64).reshape(-1)
    o1_f = np.ascontiguousarray(o1_b, dtype=np.float64).reshape(-1)
    a2_f = np.ascontiguousarray(a2_b, dtype=np.float64).reshape(-1)
    o2_f = np.ascontiguousarray(o2_b, dtype=np.float64).reshape(-1)
    a3_f = np.ascontiguousarray(a3_b, dtype=np.float64).reshape(-1)
    o3_f = np.ascontiguousarray(o3_b, dtype=np.float64).reshape(-1)
    a4_f = np.ascontiguousarray(a4_b, dtype=np.float64).reshape(-1)
    o4_f = np.ascontiguousarray(o4_b, dtype=np.float64).reshape(-1)

    az1, _, s12_a = geodesic_inverse(a1_f, o1_f, a2_f, o2_f, threads=threads)
    az2, _, s12_b = geodesic_inverse(a3_f, o3_f, a4_f, o4_f, threads=threads)
    half_a = 0.5 * s12_a
    half_b = 0.5 * s12_b
    m1_la, m1_lo, m1_az = geodesic_direct(a1_f, o1_f, az1, half_a, threads=threads)
    m2_la, m2_lo, m2_az = geodesic_direct(a3_f, o3_f, az2, half_b, threads=threads)

    geod_inv_s, geod_fwd_s = _active_geod_inv_fwd()
    o_u1 = np.empty(n, dtype=np.float64)
    o_u2 = np.empty(n, dtype=np.float64)
    workers = _effective_intersect_workers(threads, n)
    fb_all: list[int] = []
    if workers <= 1:
        fb_all = _intersect_batch_chunk(
            m1_la,
            m1_lo,
            m1_az,
            m2_la,
            m2_lo,
            m2_az,
            fl_lat,
            fl_lon,
            o_u1,
            o_u2,
            0,
            segment_mode=True,
            geod_inv=geod_inv_s,
            geod_fwd=geod_fwd_s,
        )
    else:
        ranges = [((i * n) // workers, ((i + 1) * n) // workers) for i in range(workers)]
        chunk_fbs = run_in_pool(
            lambda r: _intersect_batch_chunk(
                m1_la[r[0] : r[1]],
                m1_lo[r[0] : r[1]],
                m1_az[r[0] : r[1]],
                m2_la[r[0] : r[1]],
                m2_lo[r[0] : r[1]],
                m2_az[r[0] : r[1]],
                fl_lat[r[0] : r[1]],
                fl_lon[r[0] : r[1]],
                o_u1[r[0] : r[1]],
                o_u2[r[0] : r[1]],
                r[0],
                segment_mode=True,
                geod_inv=geod_inv_s,
                geod_fwd=geod_fwd_s,
            ),
            ranges,
        )
        for fb in chunk_fbs:
            fb_all.extend(fb)

    np.add(o_u1, half_a, out=fl_s1)
    np.add(o_u2, half_b, out=fl_s2)
    valid_seg = np.isfinite(s12_a) & np.isfinite(s12_b) & (s12_a > 0.0) & (s12_b > 0.0)
    in_seg = (
        valid_seg
        & np.isfinite(fl_lat)
        & (fl_s1 >= -_SEG_TOL_M)
        & (fl_s1 <= s12_a + _SEG_TOL_M)
        & (fl_s2 >= -_SEG_TOL_M)
        & (fl_s2 <= s12_b + _SEG_TOL_M)
    )
    np.clip(fl_s1, 0.0, s12_a, out=fl_s1)
    np.clip(fl_s2, 0.0, s12_b, out=fl_s2)
    np.add(fl_s1, 0.0, out=fl_s1)
    np.add(fl_s2, 0.0, out=fl_s2)
    if not bool(in_seg.all()):
        miss = ~in_seg
        fl_lat[miss] = _NAN
        fl_lon[miss] = _NAN
        fl_s1[miss] = _NAN
        fl_s2[miss] = _NAN

    # Near-antipodal ambiguity fallback (> 17 Mm or max(|u1|, |u2|) > 0.45*pi*R) + chunk fallbacks.
    ambig_mask: _BoolArray = valid_seg & (
        (np.maximum(half_a, half_b) > 8_500_000.0)
        | (np.isfinite(o_u1) & (np.maximum(np.abs(o_u1), np.abs(o_u2)) > _SEG_AMBIG_DIST))
    )
    if fb_all:
        ambig_mask[fb_all] = True
    if bool(ambig_mask.any()):
        for i_np in np.flatnonzero(ambig_mask):
            i = int(i_np)
            fl_lat[i], fl_lon[i], fl_s1[i], fl_s2[i] = _geodesic_segment_intersect_scalar(
                float(a1_f[i]),
                float(o1_f[i]),
                float(a2_f[i]),
                float(o2_f[i]),
                float(a3_f[i]),
                float(o3_f[i]),
                float(a4_f[i]),
                float(o4_f[i]),
            )
    return o_lat, o_lon, o_s1, o_s2


def _as_coords_2d(pts: ArrayLike, name: str) -> FloatArray:
    arr = _as_float64_masked_safe(pts)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"{name} must have shape (N, 2) of (lat, lon) pairs, got {arr.shape}.")
    return arr


def _cdist_row_strip(
    la1_s: FloatArray,
    lo1_s: FloatArray,
    v1: _BoolArray,
    la2_s: FloatArray,
    lo2_s: FloatArray,
    v2: _BoolArray,
    v2_all: bool,
    out_arr: FloatArray,
    r0: int,
    r1: int,
) -> None:
    """Compute rows `[r0, r1)` of `(M, N)` geodesic `cdist` using L2-resident scratch tiles."""
    n = la2_s.shape[0]
    tile = min(_DIST_TILE, n)
    sa = np.empty(tile, dtype=np.float64)
    sb = np.empty(tile, dtype=np.float64)
    sc = np.empty(tile, dtype=np.float64)
    for i in range(r0, r1):
        if not v1[i]:
            out_arr[i, :] = _NAN
            continue
        row = out_arr[i]
        v_la = float(la1_s[i])
        v_lo = float(lo1_s[i])
        for j0 in range(0, n, tile):
            j1 = min(j0 + tile, n)
            cnt = j1 - j0
            a = sa[:cnt]
            b = sb[:cnt]
            c = sc[:cnt]
            d = row[j0:j1]
            a.fill(v_lo)
            b.fill(v_la)
            np.copyto(c, la2_s[j0:j1])
            np.copyto(d, lo2_s[j0:j1])
            _get_geod_inv()(a, b, d, c, False, True, False)
            np.add(d, 0.0, out=d)
            if not v2_all and not bool(v2[j0:j1].all()):
                d[~v2[j0:j1]] = _NAN


@overload
def geodesic_cdist(
    pts1: ArrayInput,
    pts2: ArrayInput,
    *,
    order: CoordOrder = "latlon",
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray: ...


@overload
def geodesic_cdist(
    pts1: Any,
    pts2: Any,
    *,
    order: CoordOrder = "latlon",
    out: FloatArray | None = None,
    threads: int | None = None,
) -> Any: ...


def geodesic_cdist(
    pts1: Any,
    pts2: Any,
    *,
    order: CoordOrder = "latlon",
    out: FloatArray | None = None,
    threads: int | None = None,
) -> Any:
    """Compute the `(M, N)` pairwise WGS84 geodesic distance matrix (m) between point sets.

    Supports NumPy arrays (dispatching to `'rust'`, `'numpy'`, or `'pyproj'`) and Python
    Array API tensors. Pass `order='lonlat'` for GIS `(lon, lat)` column order.

    Parameters
    ----------
    pts1, pts2 : array_like
        Coordinate arrays of shape `(M, 2)` and `(N, 2)` in degrees (`(lat, lon)` when
        `order='latlon'` or `(lon, lat)` when `order='lonlat'`).
    order : {'latlon', 'lonlat'}, default 'latlon'
        Column order of `pts1` and `pts2`.
    out : ndarray of float64, optional
        Preallocated C-contiguous writeable buffer of shape `(M, N)` (NumPy inputs only).
    threads : int, optional
        Optional worker thread count override (`>= 1`) (NumPy inputs only).

    Examples
    --------
    >>> import dromic
    >>> d = dromic.geodesic_cdist([[0.0, 0.0]], [[0.0, 1.0], [0.0, 2.0]])
    >>> [round(float(x), 2) for x in d[0]]
    [111319.49, 222638.98]
    """
    ord_v = _validate_coord_order(order)
    if _is_foreign_xp(pts1) or _is_foreign_xp(pts2):
        if out is not None:
            raise ValueError("out= is only supported for NumPy ndarray inputs.")
        if threads is not None:
            raise ValueError("threads= is only supported for NumPy ndarray inputs.")
        if ord_v == "lonlat":
            pts1 = _swap_xp_2d(pts1, "pts1")
            pts2 = _swap_xp_2d(pts2, "pts2")
        return geodesic_cdist_array_api(pts1, pts2)
    _check_threads(threads)
    p1 = _as_coords_2d(pts1, "pts1")
    p2 = _as_coords_2d(pts2, "pts2")
    if ord_v == "lonlat":
        p1 = np.ascontiguousarray(p1[:, ::-1])
        p2 = np.ascontiguousarray(p2[:, ::-1])
    gb = _active_geodesic_bundle()
    if gb.cdist is not None:
        use_par = gb.parallel if threads is None else (threads > 1)
        res_cd: FloatArray = gb.cdist(
            p1,
            p2,
            out,
            use_par,
            gb.parallel_threshold,
            None if threads is None else int(threads),
        )
        return res_cd
    m, n = p1.shape[0], p2.shape[0]
    if out is not None:
        out_arr = _check_out_array(out, (m, n), "out")
        if np.may_share_memory(p1, out_arr):
            p1 = np.array(p1, dtype=np.float64, order="C", copy=True)
        if np.may_share_memory(p2, out_arr):
            p2 = np.array(p2, dtype=np.float64, order="C", copy=True)
    else:
        out_arr = np.empty((m, n), dtype=np.float64)
    if m == 0 or n == 0:
        return out_arr

    workers = _effective_workers(threads, m * n)
    if workers > 1 and m < workers:
        return geodesic_distance(
            p1[:, 0:1],
            p1[:, 1:2],
            p2[:, 0][None, :],
            p2[:, 1][None, :],
            out=out_arr,
            threads=threads,
        )

    la1 = np.ascontiguousarray(p1[:, 0], dtype=np.float64)
    lo1 = np.ascontiguousarray(p1[:, 1], dtype=np.float64)
    la2 = np.ascontiguousarray(p2[:, 0], dtype=np.float64)
    lo2 = np.ascontiguousarray(p2[:, 1], dtype=np.float64)
    v1 = _vertex_valid(la1, lo1)
    v2 = _vertex_valid(la2, lo2)
    v1_all = bool(v1.all())
    v2_all = bool(v2.all())
    la1_s = la1 if v1_all else np.where(v1, la1, 0.0)
    lo1_s = lo1 if v1_all else np.where(v1, lo1, 0.0)
    la2_s = la2 if v2_all else np.where(v2, la2, 0.0)
    lo2_s = lo2 if v2_all else np.where(v2, lo2, 0.0)

    if workers > 1:
        _ensure_pyproj()
        ranges = [((i * m) // workers, ((i + 1) * m) // workers) for i in range(workers)]
        run_in_pool(
            lambda r: _cdist_row_strip(
                la1_s, lo1_s, v1, la2_s, lo2_s, v2, v2_all, out_arr, r[0], r[1]
            ),
            ranges,
        )
    else:
        _cdist_row_strip(la1_s, lo1_s, v1, la2_s, lo2_s, v2, v2_all, out_arr, 0, m)
    return out_arr


def _pdist_row_strip(
    la_s: FloatArray,
    lo_s: FloatArray,
    valid: _BoolArray,
    all_valid: bool,
    row_start: int,
    row_end: int,
    cond: FloatArray | None,
    mat: FloatArray | None,
) -> None:
    """Zero-`triu_indices` streaming upper-triangle rows `[row_start, row_end)`."""
    m = la_s.shape[0]
    tile = min(_DIST_TILE, max(1, m - 1 - row_start))
    sa = np.empty(tile, dtype=np.float64)
    sb = np.empty(tile, dtype=np.float64)
    sc = np.empty(tile, dtype=np.float64)
    sd = np.empty(tile, dtype=np.float64)

    for i in range(row_start, row_end):
        row_len = m - 1 - i
        if row_len == 0:
            continue
        base_off = i * (2 * m - i - 1) // 2
        if not valid[i]:
            if cond is not None:
                cond[base_off : base_off + row_len] = _NAN
            if mat is not None:
                mat[i, i + 1 :] = _NAN
                mat[i + 1 :, i] = _NAN
            continue
        v_i_la = float(la_s[i])
        v_i_lo = float(lo_s[i])
        j0 = i + 1
        off = base_off
        while j0 < m:
            cnt = min(tile, m - j0)
            j1 = j0 + cnt
            a = sa[:cnt]
            b = sb[:cnt]
            c = sc[:cnt]
            d = sd[:cnt]
            a.fill(v_i_lo)
            b.fill(v_i_la)
            np.copyto(d, lo_s[j0:j1])
            np.copyto(c, la_s[j0:j1])
            _get_geod_inv()(a, b, d, c, False, True, False)
            np.add(d, 0.0, out=d)
            if not all_valid and not bool(valid[j0:j1].all()):
                d[~valid[j0:j1]] = _NAN
            if cond is not None:
                np.copyto(cond[off : off + cnt], d)
            if mat is not None:
                mat[i, j0:j1] = d
                mat[j0:j1, i] = d
            j0 = j1
            off += cnt


def _run_pdist_streaming(
    la: FloatArray,
    lo: FloatArray,
    valid: _BoolArray,
    m: int,
    k_pairs: int,
    threads: int | None,
    cond_buf: FloatArray | None,
    mat_buf: FloatArray | None,
) -> None:
    """Stream upper-triangle geodesic `pdist` rows across `run_in_pool` without `triu_indices`."""
    all_valid = bool(valid.all())
    la_s = la if all_valid else np.where(valid, la, 0.0)
    lo_s = lo if all_valid else np.where(valid, lo, 0.0)

    workers = min(_effective_workers(threads, k_pairs), m - 1)
    if workers > 1:
        _ensure_pyproj()
        cuts = [0]
        target_step = k_pairs / workers
        acc = 0
        next_t = target_step
        for i in range(m - 1):
            acc += m - 1 - i
            if acc >= next_t and len(cuts) < workers:
                cuts.append(i + 1)
                next_t += target_step
        cuts.append(m - 1)
        strips = [(cuts[t], cuts[t + 1]) for t in range(len(cuts) - 1) if cuts[t] < cuts[t + 1]]
        run_in_pool(
            lambda r: _pdist_row_strip(la_s, lo_s, valid, all_valid, r[0], r[1], cond_buf, mat_buf),
            strips,
        )
    else:
        _pdist_row_strip(la_s, lo_s, valid, all_valid, 0, m - 1, cond_buf, mat_buf)


@overload
def geodesic_pdist(
    pts: ArrayInput,
    *,
    condensed: bool = False,
    order: CoordOrder = "latlon",
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray: ...


@overload
def geodesic_pdist(
    pts: Any,
    *,
    condensed: bool = False,
    order: CoordOrder = "latlon",
    out: FloatArray | None = None,
    threads: int | None = None,
) -> Any: ...


def geodesic_pdist(
    pts: Any,
    *,
    condensed: bool = False,
    order: CoordOrder = "latlon",
    out: FloatArray | None = None,
    threads: int | None = None,
) -> Any:
    """Compute pairwise WGS84 geodesic distances (meters) within one `(M, 2)` coordinate set.

    Supports NumPy arrays (dispatching to `'rust'`, `'numpy'`, or `'pyproj'`) and Python
    Array API tensors. Pass `order='lonlat'` for GIS `(lon, lat)` column order.

    Parameters
    ----------
    pts : array_like
        Coordinate array of shape `(M, 2)` in degrees (`(lat, lon)` when `order='latlon'`
        or `(lon, lat)` when `order='lonlat'`).
    condensed : bool, default False
        When `False`, returns a symmetric `(M, M)` matrix (`0.0` on valid diagonals, `NaN`
        on invalid vertex diagonals/rows/columns). When `True`, returns the 1-D condensed
        upper-triangle vector of length `M * (M - 1) // 2` (`scipy.spatial.distance.pdist`).
    order : {'latlon', 'lonlat'}, default 'latlon'
        Column order of `pts`.
    out : ndarray of float64, optional
        Preallocated C-contiguous writeable output buffer of shape `(M * (M - 1) // 2,)`
        if `condensed=True` else `(M, M)` (NumPy inputs only).
    threads : int, optional
        Optional worker thread count override (`>= 1`) (NumPy inputs only).

    Examples
    --------
    >>> import dromic
    >>> pts = [[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]]
    >>> [round(float(x), 2) for x in dromic.geodesic_pdist(pts, condensed=True)]
    [111319.49, 222638.98, 111319.49]
    """
    ord_v = _validate_coord_order(order)
    if _is_foreign_xp(pts):
        if out is not None:
            raise ValueError("out= is only supported for NumPy ndarray inputs.")
        if threads is not None:
            raise ValueError("threads= is only supported for NumPy ndarray inputs.")
        if ord_v == "lonlat":
            pts = _swap_xp_2d(pts, "pts")
        return geodesic_pdist_array_api(pts, condensed=condensed)
    _check_threads(threads)
    p = _as_coords_2d(pts, "pts")
    if ord_v == "lonlat":
        p = np.ascontiguousarray(p[:, ::-1])
    gb = _active_geodesic_bundle()
    if gb.pdist is not None:
        use_par = gb.parallel if threads is None else (threads > 1)
        res_pd: FloatArray = gb.pdist(
            p,
            bool(condensed),
            out,
            use_par,
            gb.parallel_threshold,
            None if threads is None else int(threads),
        )
        return res_pd
    m = p.shape[0]
    k_pairs = (m * (m - 1)) // 2
    expected_shape: tuple[int, ...] = (k_pairs,) if condensed else (m, m)
    out_arr: FloatArray | None = None
    if out is not None:
        out_arr = _check_out_array(out, expected_shape, "out")
        if np.may_share_memory(p, out_arr):
            p = np.array(p, dtype=np.float64, order="C", copy=True)

    la = np.ascontiguousarray(p[:, 0], dtype=np.float64)
    lo = np.ascontiguousarray(p[:, 1], dtype=np.float64)

    if condensed:
        cond = out_arr if out_arr is not None else np.empty(k_pairs, dtype=np.float64)
        if k_pairs == 0:
            return cond
        if m < _PDIST_STREAM_THRESHOLD:
            iu, ju = np.triu_indices(m, k=1)
            geodesic_distance(la[iu], lo[iu], la[ju], lo[ju], out=cond, threads=threads)
            return cond
        _run_pdist_streaming(la, lo, _vertex_valid(la, lo), m, k_pairs, threads, cond, None)
        return cond

    mat = out_arr if out_arr is not None else np.empty((m, m), dtype=np.float64)
    if m == 0:
        return mat
    valid = _vertex_valid(la, lo)
    np.fill_diagonal(mat, np.where(valid, 0.0, _NAN))
    if k_pairs == 0:
        return mat
    if m < _PDIST_STREAM_THRESHOLD:
        iu, ju = np.triu_indices(m, k=1)
        cond_tmp = geodesic_distance(la[iu], lo[iu], la[ju], lo[ju], threads=threads)
        mat[iu, ju] = cond_tmp
        mat[ju, iu] = cond_tmp
        return mat
    _run_pdist_streaming(la, lo, valid, m, k_pairs, threads, None, mat)
    return mat


# ---------------------------------------------------------------------------
# WGS84 Geodesic-Rhumb (Orthodrome-Loxodrome) Intersection Solvers
# ---------------------------------------------------------------------------


def geodesic_rhumb_intersect_scalar(
    lat_g: float,
    lon_g: float,
    azi_g: float,
    lat_r: float,
    lon_r: float,
    azi_r: float,
    *,
    ellipsoid: Ellipsoid | None = None,
) -> tuple[float, float, float, float]:
    """Find the primary ellipsoidal intersection of an unbounded geodesic and rhumb line.

    Computes the crossing minimizing ``|s_geod| + |s_rhumb|`` between the geodesic
    through ``(lat_g, lon_g)`` with initial forward azimuth ``azi_g`` and the rhumb line
    through ``(lat_r, lon_r)`` with constant azimuth ``azi_r``.

    Parameters
    ----------
    lat_g, lon_g, azi_g : float
        Geodesic start latitude, longitude, and initial forward azimuth (degrees).
    lat_r, lon_r, azi_r : float
        Rhumb line start latitude, longitude, and constant azimuth (degrees).
    ellipsoid : Ellipsoid or None, optional
        Reference ellipsoid (defaults to WGS84).

    Returns
    -------
    lat, lon, s_geod, s_rhumb : float
        Intersection latitude in ``[-90, 90]``, longitude in ``[-180, 180)``, and signed
        arc lengths ``s_geod`` and ``s_rhumb`` in meters. Returns ``(nan, nan, nan, nan)``
        when disjoint, collinear, or domain-invalid.

    Examples
    --------
    >>> import dromic
    >>> lat, lon, sg, sr = dromic.geodesic_rhumb_intersect_scalar(
    ...     0.0, 0.0, 45.0, 0.0, 2.0, 315.0
    ... )
    >>> (round(lat, 3), round(lon, 3), sg > 0.0, sr > 0.0)
    (1.007, 1.0, True, True)
    """
    ell = _validate_ellipsoid(ellipsoid)
    la_g, lo_g, az_g = float(lat_g), float(lon_g), float(azi_g)
    la_r, lo_r, az_r = float(lat_r), float(lon_r), float(azi_r)
    gb = _active_geodesic_bundle()
    if ell is not None:
        if gb.ell_geod_rhumb_intersect_scalar is not None:
            buf = ell._nb_buf
            if buf is None:
                buf = ell._get_nb_buf(gb.pack_ellipsoid_params)
            res_ers: tuple[float, float, float, float] = gb.ell_geod_rhumb_intersect_scalar(
                la_g, lo_g, az_g, la_r, lo_r, az_r, buf
            )
            return res_ers
        return _py_geod_rhumb_intersect_scalar(la_g, lo_g, az_g, la_r, lo_r, az_r, ellipsoid=ell)
    if gb.geod_rhumb_intersect_scalar is not None:
        res_rs: tuple[float, float, float, float] = gb.geod_rhumb_intersect_scalar(
            la_g, lo_g, az_g, la_r, lo_r, az_r
        )
        return res_rs
    return _py_geod_rhumb_intersect_scalar(la_g, lo_g, az_g, la_r, lo_r, az_r)


@overload
def geodesic_rhumb_intersect(
    lat_g: ScalarInput,
    lon_g: ScalarInput,
    azi_g: ScalarInput,
    lat_r: ScalarInput,
    lon_r: ScalarInput,
    azi_r: ScalarInput,
    *,
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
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
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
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
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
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
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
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
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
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
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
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
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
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
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


def geodesic_rhumb_intersect(
    lat_g: Any,
    lon_g: Any,
    azi_g: Any,
    lat_r: Any,
    lon_r: Any,
    azi_r: Any,
    *,
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Find the primary ellipsoidal intersection of unbounded geodesic and rhumb line(s).

    Solves scalar or NumPy-broadcasted geodesic-rhumb line intersections minimizing
    ``|s_geod| + |s_rhumb|`` using exact ellipsoidal Mercator Clairaut critical-point
    partitioning with sub-nanometer surface polish. Dispatches to native Rayon-parallel
    Rust in ``'rust'`` mode and pure-Python/NumPy otherwise (zero ``pyproj`` import).

    Parameters
    ----------
    lat_g, lon_g, azi_g : float or array_like
        Geodesic start latitude, longitude, and initial forward azimuth (degrees).
    lat_r, lon_r, azi_r : float or array_like
        Rhumb line start latitude, longitude, and constant azimuth (degrees).
    ellipsoid : Ellipsoid or None, optional
        Reference ellipsoid (defaults to WGS84).
    threads : int or None, optional
        Optional worker thread count override (``>= 1``) for batched arrays.

    Returns
    -------
    lat, lon, s_geod, s_rhumb : float or ndarray of float64
        Intersection coordinates (degrees) and signed arc lengths (meters), with ``NaN``
        for disjoint, collinear, or invalid entries.

    Examples
    --------
    >>> import dromic
    >>> lat, lon, sg, sr = dromic.geodesic_rhumb_intersect(0.0, 0.0, 45.0, 0.0, 2.0, 315.0)
    >>> (round(lat, 3), round(lon, 3), sg > 0.0, sr > 0.0)
    (1.007, 1.0, True, True)
    """
    _check_threads(threads)
    ell = _validate_ellipsoid(ellipsoid)
    if (
        type(lat_g) is float
        and type(lon_g) is float
        and type(azi_g) is float
        and type(lat_r) is float
        and type(lon_r) is float
        and type(azi_r) is float
    ):
        return geodesic_rhumb_intersect_scalar(
            lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, ellipsoid=ell
        )

    if (
        isinstance(lat_g, _SCALAR_TYPES)
        and isinstance(lon_g, _SCALAR_TYPES)
        and isinstance(azi_g, _SCALAR_TYPES)
        and isinstance(lat_r, _SCALAR_TYPES)
        and isinstance(lon_r, _SCALAR_TYPES)
        and isinstance(azi_r, _SCALAR_TYPES)
    ):
        return geodesic_rhumb_intersect_scalar(
            float(lat_g),
            float(lon_g),
            float(azi_g),
            float(lat_r),
            float(lon_r),
            float(azi_r),
            ellipsoid=ell,
        )

    la_g = _as_float64_masked_safe(lat_g)
    lo_g = _as_float64_masked_safe(lon_g)
    az_g = _as_float64_masked_safe(azi_g)
    la_r = _as_float64_masked_safe(lat_r)
    lo_r = _as_float64_masked_safe(lon_r)
    az_r = _as_float64_masked_safe(azi_r)

    if (
        la_g.ndim == 0
        and lo_g.ndim == 0
        and az_g.ndim == 0
        and la_r.ndim == 0
        and lo_r.ndim == 0
        and az_r.ndim == 0
    ):
        return geodesic_rhumb_intersect_scalar(
            float(la_g.item()),
            float(lo_g.item()),
            float(az_g.item()),
            float(la_r.item()),
            float(lo_r.item()),
            float(az_r.item()),
            ellipsoid=ell,
        )

    gb = _active_geodesic_bundle()
    if ell is not None:
        if gb.ell_geod_rhumb_intersect_batch is not None:
            buf = ell._nb_buf
            if buf is None:
                buf = ell._get_nb_buf(gb.pack_ellipsoid_params)
            res_erb: tuple[FloatArray, FloatArray, FloatArray, FloatArray] = (
                gb.ell_geod_rhumb_intersect_batch(
                    la_g,
                    lo_g,
                    az_g,
                    la_r,
                    lo_r,
                    az_r,
                    buf,
                    None if threads is None else int(threads),
                    gb.parallel,
                    gb.parallel_threshold,
                )
            )
            return res_erb
        return _py_geod_rhumb_intersect(
            la_g, lo_g, az_g, la_r, lo_r, az_r, ellipsoid=ell, threads=threads
        )
    if gb.geod_rhumb_intersect_batch is not None:
        res_rb: tuple[FloatArray, FloatArray, FloatArray, FloatArray] = (
            gb.geod_rhumb_intersect_batch(
                la_g,
                lo_g,
                az_g,
                la_r,
                lo_r,
                az_r,
                None if threads is None else int(threads),
                gb.parallel,
                gb.parallel_threshold,
            )
        )
        return res_rb
    return _py_geod_rhumb_intersect(la_g, lo_g, az_g, la_r, lo_r, az_r, threads=threads)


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
    ellipsoid: Ellipsoid | None = None,
) -> tuple[float, float, float, float]:
    """Find the first intersection (smallest ``s_geod``) of finite geodesic & rhumb segments.

    Parameters
    ----------
    lat_g1, lon_g1, lat_g2, lon_g2 : float
        Endpoints of the finite geodesic segment (degrees).
    lat_r1, lon_r1, lat_r2, lon_r2 : float
        Endpoints of the finite rhumb segment (degrees).
    ellipsoid : Ellipsoid or None, optional
        Reference ellipsoid (defaults to WGS84).

    Returns
    -------
    lat, lon, s_geod, s_rhumb : float
        First intersection along the geodesic segment (smallest ``s_geod >= 0``), or
        ``(nan, nan, nan, nan)`` when disjoint, collinear, degenerate, or domain-invalid.

    Examples
    --------
    >>> import dromic
    >>> lat, lon, sg, sr = dromic.geodesic_rhumb_segment_intersect_scalar(
    ...     0.0, 0.0, 2.0, 2.0, 2.0, 0.0, 0.0, 2.0
    ... )
    >>> (round(lat, 3), round(lon, 3), sg > 0.0, sr > 0.0)
    (1.0, 1.0, True, True)
    """
    ell = _validate_ellipsoid(ellipsoid)
    a1, o1, a2, o2 = float(lat_g1), float(lon_g1), float(lat_g2), float(lon_g2)
    a3, o3, a4, o4 = float(lat_r1), float(lon_r1), float(lat_r2), float(lon_r2)
    gb = _active_geodesic_bundle()
    if ell is not None:
        if gb.ell_geod_rhumb_seg_intersect_scalar is not None:
            buf = ell._nb_buf
            if buf is None:
                buf = ell._get_nb_buf(gb.pack_ellipsoid_params)
            res_ers: tuple[float, float, float, float] = gb.ell_geod_rhumb_seg_intersect_scalar(
                a1, o1, a2, o2, a3, o3, a4, o4, buf
            )
            return res_ers
        return _py_geod_rhumb_seg_intersect_scalar(a1, o1, a2, o2, a3, o3, a4, o4, ellipsoid=ell)
    if gb.geod_rhumb_seg_intersect_scalar is not None:
        res_rs: tuple[float, float, float, float] = gb.geod_rhumb_seg_intersect_scalar(
            a1, o1, a2, o2, a3, o3, a4, o4
        )
        return res_rs
    return _py_geod_rhumb_seg_intersect_scalar(a1, o1, a2, o2, a3, o3, a4, o4)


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
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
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
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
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
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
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
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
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
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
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
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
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
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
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
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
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
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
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
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


def geodesic_rhumb_segment_intersect(
    lat_g1: Any,
    lon_g1: Any,
    lat_g2: Any,
    lon_g2: Any,
    lat_r1: Any,
    lon_r1: Any,
    lat_r2: Any,
    lon_r2: Any,
    *,
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Find the first intersection of finite ellipsoidal geodesic and rhumb segment(s).

    Returns the first crossing (smallest ``s_geod``) for scalar or NumPy-broadcasted
    segment pairs. Use `geodesic_rhumb_segment_intersections` to retrieve all ``0..N``
    crossings for a single segment pair (for example, a northern-hemisphere great-circle
    arc crossing a constant-latitude parallel twice).

    Parameters
    ----------
    lat_g1, lon_g1, lat_g2, lon_g2 : float or array_like
        Endpoints of the finite geodesic segment(s) in degrees.
    lat_r1, lon_r1, lat_r2, lon_r2 : float or array_like
        Endpoints of the finite rhumb segment(s) in degrees.
    ellipsoid : Ellipsoid or None, optional
        Reference ellipsoid (defaults to WGS84).
    threads : int or None, optional
        Optional worker thread count override (``>= 1``) for batched arrays.

    Returns
    -------
    lat, lon, s_geod, s_rhumb : float or ndarray of float64
        Intersection coordinates (degrees) and distances along each segment (meters),
        with ``NaN`` when disjoint, collinear, degenerate, or domain-invalid.

    Examples
    --------
    >>> import dromic
    >>> lat, lon, sg, sr = dromic.geodesic_rhumb_segment_intersect(
    ...     0.0, 0.0, 2.0, 2.0, 2.0, 0.0, 0.0, 2.0
    ... )
    >>> (round(lat, 3), round(lon, 3), sg > 0.0, sr > 0.0)
    (1.0, 1.0, True, True)
    """
    _check_threads(threads)
    ell = _validate_ellipsoid(ellipsoid)
    if (
        type(lat_g1) is float
        and type(lon_g1) is float
        and type(lat_g2) is float
        and type(lon_g2) is float
        and type(lat_r1) is float
        and type(lon_r1) is float
        and type(lat_r2) is float
        and type(lon_r2) is float
    ):
        return geodesic_rhumb_segment_intersect_scalar(
            lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2, ellipsoid=ell
        )

    if (
        isinstance(lat_g1, _SCALAR_TYPES)
        and isinstance(lon_g1, _SCALAR_TYPES)
        and isinstance(lat_g2, _SCALAR_TYPES)
        and isinstance(lon_g2, _SCALAR_TYPES)
        and isinstance(lat_r1, _SCALAR_TYPES)
        and isinstance(lon_r1, _SCALAR_TYPES)
        and isinstance(lat_r2, _SCALAR_TYPES)
        and isinstance(lon_r2, _SCALAR_TYPES)
    ):
        return geodesic_rhumb_segment_intersect_scalar(
            float(lat_g1),
            float(lon_g1),
            float(lat_g2),
            float(lon_g2),
            float(lat_r1),
            float(lon_r1),
            float(lat_r2),
            float(lon_r2),
            ellipsoid=ell,
        )

    a1 = _as_float64_masked_safe(lat_g1)
    o1 = _as_float64_masked_safe(lon_g1)
    a2 = _as_float64_masked_safe(lat_g2)
    o2 = _as_float64_masked_safe(lon_g2)
    a3 = _as_float64_masked_safe(lat_r1)
    o3 = _as_float64_masked_safe(lon_r1)
    a4 = _as_float64_masked_safe(lat_r2)
    o4 = _as_float64_masked_safe(lon_r2)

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
        return geodesic_rhumb_segment_intersect_scalar(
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

    gb = _active_geodesic_bundle()
    if ell is not None:
        if gb.ell_geod_rhumb_seg_intersect_batch is not None:
            buf = ell._nb_buf
            if buf is None:
                buf = ell._get_nb_buf(gb.pack_ellipsoid_params)
            res_erb: tuple[FloatArray, FloatArray, FloatArray, FloatArray] = (
                gb.ell_geod_rhumb_seg_intersect_batch(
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
                    gb.parallel,
                    gb.parallel_threshold,
                )
            )
            return res_erb
        return _py_geod_rhumb_seg_intersect(
            a1, o1, a2, o2, a3, o3, a4, o4, ellipsoid=ell, threads=threads
        )
    if gb.geod_rhumb_seg_intersect_batch is not None:
        res_rb: tuple[FloatArray, FloatArray, FloatArray, FloatArray] = (
            gb.geod_rhumb_seg_intersect_batch(
                a1,
                o1,
                a2,
                o2,
                a3,
                o3,
                a4,
                o4,
                None if threads is None else int(threads),
                gb.parallel,
                gb.parallel_threshold,
            )
        )
        return res_rb
    return _py_geod_rhumb_seg_intersect(a1, o1, a2, o2, a3, o3, a4, o4, threads=threads)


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
    ellipsoid: Ellipsoid | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return all ``0..N`` intersections of a finite ellipsoidal geodesic and rhumb segment.

    A shortest geodesic segment and a shortest rhumb segment on an ellipsoid can intersect
    0, 1, 2 (arched mid-latitude crossing of a parallel), or 3 times (trans-equatorial
    S-curve). Uses exact Clairaut critical-point partitioning to guarantee all crossings
    are captured and returned sorted by ascending ``s_geod``.

    Parameters
    ----------
    lat_g1, lon_g1, lat_g2, lon_g2 : float
        Endpoints of the finite geodesic segment (degrees).
    lat_r1, lon_r1, lat_r2, lon_r2 : float
        Endpoints of the finite rhumb segment (degrees).
    ellipsoid : Ellipsoid or None, optional
        Reference ellipsoid (defaults to WGS84).

    Returns
    -------
    lats, lons, s_geod, s_rhumb : ndarray of float64
        Four 1-D arrays of identical length ``N`` (``0`` if disjoint, collinear,
        degenerate, or invalid), sorted by ascending ``s_geod`` in meters.

    Examples
    --------
    >>> import dromic
    >>> lats, lons, s_geod, s_rhumb = dromic.geodesic_rhumb_segment_intersections(
    ...     45.0, -60.0, 45.0, 60.0, 52.0, -60.0, 52.0, 60.0
    ... )
    >>> (len(lats), bool(s_geod[0] < s_geod[1]))
    (2, True)
    """
    ell = _validate_ellipsoid(ellipsoid)
    a1, o1, a2, o2 = float(lat_g1), float(lon_g1), float(lat_g2), float(lon_g2)
    a3, o3, a4, o4 = float(lat_r1), float(lon_r1), float(lat_r2), float(lon_r2)
    gb = _active_geodesic_bundle()
    if ell is not None:
        if gb.ell_geod_rhumb_seg_intersections_scalar is not None:
            buf = ell._nb_buf
            if buf is None:
                buf = ell._get_nb_buf(gb.pack_ellipsoid_params)
            res_ers: tuple[FloatArray, FloatArray, FloatArray, FloatArray] = (
                gb.ell_geod_rhumb_seg_intersections_scalar(a1, o1, a2, o2, a3, o3, a4, o4, buf)
            )
            return res_ers
        hits = _py_geod_rhumb_seg_intersections_scalar(
            a1, o1, a2, o2, a3, o3, a4, o4, ellipsoid=ell
        )
    else:
        if gb.geod_rhumb_seg_intersections_scalar is not None:
            res_rs: tuple[FloatArray, FloatArray, FloatArray, FloatArray] = (
                gb.geod_rhumb_seg_intersections_scalar(a1, o1, a2, o2, a3, o3, a4, o4)
            )
            return res_rs
        hits = _py_geod_rhumb_seg_intersections_scalar(a1, o1, a2, o2, a3, o3, a4, o4)
    k = len(hits)
    if k == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy(), empty.copy()
    return (
        np.fromiter((h.lat for h in hits), dtype=np.float64, count=k),
        np.fromiter((h.lon for h in hits), dtype=np.float64, count=k),
        np.fromiter((h.s_geod for h in hits), dtype=np.float64, count=k),
        np.fromiter((h.s_rhumb for h in hits), dtype=np.float64, count=k),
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
    ellipsoid: Ellipsoid | None = None,
) -> tuple[float, float, float, float]:
    """Find the first forward ellipsoidal intersection (``s_geod >= s_geod_min``).

    Steps strictly forward along the geodesic from ``s_geod_min`` (meters) to the first
    crossing with the unbounded rhumb line in ``O(1)`` time per Clairaut subinterval.

    Parameters
    ----------
    lat_g, lon_g, azi_g : float
        Geodesic start latitude, longitude, and initial forward azimuth (degrees).
    lat_r, lon_r, azi_r : float
        Rhumb line start latitude, longitude, and constant azimuth (degrees).
    s_geod_min : float, default 0.0
        Minimum geodesic arc length (meters) from the geodesic start point.
    ellipsoid : Ellipsoid or None, optional
        Reference ellipsoid (defaults to WGS84).

    Returns
    -------
    lat, lon, s_geod, s_rhumb : float
        Next forward crossing coordinates (degrees) and signed arc lengths (meters),
        or ``(nan, nan, nan, nan)`` when disjoint, collinear, or domain-invalid.

    Examples
    --------
    >>> import dromic
    >>> lat, lon, sg, sr = dromic.geodesic_rhumb_intersect_next_scalar(
    ...     0.0, 0.0, 45.0, 0.0, 2.0, 315.0
    ... )
    >>> (round(lat, 3), round(lon, 3), sg > 0.0)
    (1.007, 1.0, True)
    """
    ell = _validate_ellipsoid(ellipsoid)
    la_g, lo_g, az_g = float(lat_g), float(lon_g), float(azi_g)
    la_r, lo_r, az_r = float(lat_r), float(lon_r), float(azi_r)
    s_min = float(s_geod_min)
    gb = _active_geodesic_bundle()
    if ell is not None:
        if gb.ell_geod_rhumb_intersect_next_scalar is not None:
            buf = ell._nb_buf
            if buf is None:
                buf = ell._get_nb_buf(gb.pack_ellipsoid_params)
            res_ers: tuple[float, float, float, float] = gb.ell_geod_rhumb_intersect_next_scalar(
                la_g, lo_g, az_g, la_r, lo_r, az_r, s_min, buf
            )
            return res_ers
        return _py_geod_rhumb_intersect_next_scalar(
            la_g, lo_g, az_g, la_r, lo_r, az_r, s_min, ellipsoid=ell
        )
    if gb.geod_rhumb_intersect_next_scalar is not None:
        res_rs: tuple[float, float, float, float] = gb.geod_rhumb_intersect_next_scalar(
            la_g, lo_g, az_g, la_r, lo_r, az_r, s_min
        )
        return res_rs
    return _py_geod_rhumb_intersect_next_scalar(la_g, lo_g, az_g, la_r, lo_r, az_r, s_min)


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
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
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
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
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
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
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
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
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
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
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
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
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
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


@overload
def geodesic_rhumb_intersect_next(
    lat_g: ArrayLike,
    lon_g: ArrayLike,
    azi_g: ArrayLike,
    lat_r: ArrayLike,
    lon_r: ArrayLike,
    azi_r: ArrayLike,
    s_geod_min: ArrayInput = ...,
    *,
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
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
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...


def geodesic_rhumb_intersect_next(
    lat_g: Any,
    lon_g: Any,
    azi_g: Any,
    lat_r: Any,
    lon_r: Any,
    azi_r: Any,
    s_geod_min: Any = 0.0,
    *,
    ellipsoid: Ellipsoid | None = None,
    threads: int | None = None,
) -> tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Find the next forward ellipsoidal intersection (``s_geod >= s_geod_min``) of unbounded lines.

    Parameters
    ----------
    lat_g, lon_g, azi_g : float or array_like
        Geodesic start latitude, longitude, and initial forward azimuth (degrees).
    lat_r, lon_r, azi_r : float or array_like
        Rhumb line start latitude, longitude, and constant azimuth (degrees).
    s_geod_min : float or array_like, default 0.0
        Minimum geodesic arc length (meters) from the geodesic start point.
    ellipsoid : Ellipsoid or None, optional
        Reference ellipsoid (defaults to WGS84).
    threads : int or None, optional
        Optional worker thread count override (``>= 1``) for batched arrays.

    Returns
    -------
    lat, lon, s_geod, s_rhumb : float or ndarray of float64
        Next forward crossing coordinates (degrees) and signed arc lengths (meters),
        with ``NaN`` when disjoint, collinear, or domain-invalid.

    Examples
    --------
    >>> import dromic
    >>> lat, lon, sg1, sr1 = dromic.geodesic_rhumb_intersect_next(
    ...     0.0, 0.0, 45.0, 20.0, 0.0, 90.0
    ... )
    >>> _, _, sg2, _ = dromic.geodesic_rhumb_intersect_next(
    ...     0.0, 0.0, 45.0, 20.0, 0.0, 90.0, s_geod_min=sg1 + 1.0
    ... )
    >>> bool(sg2 > sg1 > 0.0)
    True
    """
    _check_threads(threads)
    ell = _validate_ellipsoid(ellipsoid)
    if (
        type(lat_g) is float
        and type(lon_g) is float
        and type(azi_g) is float
        and type(lat_r) is float
        and type(lon_r) is float
        and type(azi_r) is float
        and type(s_geod_min) is float
    ):
        return geodesic_rhumb_intersect_next_scalar(
            lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_min, ellipsoid=ell
        )

    if (
        isinstance(lat_g, _SCALAR_TYPES)
        and isinstance(lon_g, _SCALAR_TYPES)
        and isinstance(azi_g, _SCALAR_TYPES)
        and isinstance(lat_r, _SCALAR_TYPES)
        and isinstance(lon_r, _SCALAR_TYPES)
        and isinstance(azi_r, _SCALAR_TYPES)
        and isinstance(s_geod_min, _SCALAR_TYPES)
    ):
        return geodesic_rhumb_intersect_next_scalar(
            float(lat_g),
            float(lon_g),
            float(azi_g),
            float(lat_r),
            float(lon_r),
            float(azi_r),
            float(s_geod_min),
            ellipsoid=ell,
        )

    la_g = _as_float64_masked_safe(lat_g)
    lo_g = _as_float64_masked_safe(lon_g)
    az_g = _as_float64_masked_safe(azi_g)
    la_r = _as_float64_masked_safe(lat_r)
    lo_r = _as_float64_masked_safe(lon_r)
    az_r = _as_float64_masked_safe(azi_r)
    sm_a = _as_float64_masked_safe(s_geod_min)

    if (
        la_g.ndim == 0
        and lo_g.ndim == 0
        and az_g.ndim == 0
        and la_r.ndim == 0
        and lo_r.ndim == 0
        and az_r.ndim == 0
        and sm_a.ndim == 0
    ):
        return geodesic_rhumb_intersect_next_scalar(
            float(la_g.item()),
            float(lo_g.item()),
            float(az_g.item()),
            float(la_r.item()),
            float(lo_r.item()),
            float(az_r.item()),
            float(sm_a.item()),
            ellipsoid=ell,
        )

    gb = _active_geodesic_bundle()
    if ell is not None:
        if gb.ell_geod_rhumb_intersect_next_batch is not None:
            buf = ell._nb_buf
            if buf is None:
                buf = ell._get_nb_buf(gb.pack_ellipsoid_params)
            res_erb: tuple[FloatArray, FloatArray, FloatArray, FloatArray] = (
                gb.ell_geod_rhumb_intersect_next_batch(
                    la_g,
                    lo_g,
                    az_g,
                    la_r,
                    lo_r,
                    az_r,
                    sm_a,
                    buf,
                    None if threads is None else int(threads),
                    gb.parallel,
                    gb.parallel_threshold,
                )
            )
            return res_erb
        return _py_geod_rhumb_intersect_next(
            la_g, lo_g, az_g, la_r, lo_r, az_r, sm_a, ellipsoid=ell, threads=threads
        )
    if gb.geod_rhumb_intersect_next_batch is not None:
        res_rb: tuple[FloatArray, FloatArray, FloatArray, FloatArray] = (
            gb.geod_rhumb_intersect_next_batch(
                la_g,
                lo_g,
                az_g,
                la_r,
                lo_r,
                az_r,
                sm_a,
                None if threads is None else int(threads),
                gb.parallel,
                gb.parallel_threshold,
            )
        )
        return res_rb
    return _py_geod_rhumb_intersect_next(la_g, lo_g, az_g, la_r, lo_r, az_r, sm_a, threads=threads)


def geodesic_rhumb_intersections_within(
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
    ellipsoid: Ellipsoid | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Enumerate all ellipsoidal geodesic-rhumb intersections within a geodesic distance range.

    Returns up to ``max_hits`` crossings satisfying ``s_geod_min <= s_geod <= s_geod_max``
    (and optionally ``|s_rhumb| <= s_rhumb_max``), sorted by ascending ``s_geod``.
    When an exact meridian geodesic window passes through a pole against an oblique
    rhumb line (which accumulates infinitely many crossings at the pole), crossings are
    enumerated chronologically across each pole-bounded half-meridian sub-arc up to the
    ``float64`` polar representation / deduplication cutoff, subject to ``max_hits``.

    Parameters
    ----------
    lat_g, lon_g, azi_g : float
        Geodesic start latitude, longitude, and initial forward azimuth (degrees).
    lat_r, lon_r, azi_r : float
        Rhumb line start latitude, longitude, and constant azimuth (degrees).
    s_geod_max : float
        Upper geodesic arc-length bound in meters (``>= s_geod_min``).
    s_geod_min : float, default 0.0
        Lower geodesic arc-length bound in meters.
    s_rhumb_max : float or None, optional
        Optional symmetric cap ``|s_rhumb| <= s_rhumb_max`` in meters.
    max_hits : int, default 1024
        Maximum number of crossings returned in ascending ``s_geod`` order.
    ellipsoid : Ellipsoid or None, optional
        Reference ellipsoid (defaults to WGS84).

    Returns
    -------
    lats, lons, s_geod, s_rhumb : ndarray of float64
        Four 1-D arrays of identical length ``N`` sorted by ascending ``s_geod``.

    Examples
    --------
    >>> import dromic
    >>> lats, lons, s_geod, s_rhumb = dromic.geodesic_rhumb_intersections_within(
    ...     0.0, 0.0, 45.0, 20.0, 0.0, 90.0, 20_000_000.0
    ... )
    >>> (len(lats), bool(s_geod[0] < s_geod[1]))
    (2, True)
    """
    if (
        isinstance(max_hits, bool)
        or not isinstance(max_hits, (int, np.integer))
        or int(max_hits) < 0
    ):
        raise ValueError(f"max_hits must be a non-negative integer, got {max_hits!r}.")
    ell = _validate_ellipsoid(ellipsoid)
    mh = int(max_hits)
    la_g, lo_g, az_g = float(lat_g), float(lon_g), float(azi_g)
    la_r, lo_r, az_r = float(lat_r), float(lon_r), float(azi_r)
    sg_max, sg_min = float(s_geod_max), float(s_geod_min)
    sr_max = None if s_rhumb_max is None else float(s_rhumb_max)

    gb = _active_geodesic_bundle()
    if ell is not None:
        if gb.ell_geod_rhumb_intersections_within_scalar is not None:
            buf = ell._nb_buf
            if buf is None:
                buf = ell._get_nb_buf(gb.pack_ellipsoid_params)
            res_ers: tuple[FloatArray, FloatArray, FloatArray, FloatArray] = (
                gb.ell_geod_rhumb_intersections_within_scalar(
                    la_g, lo_g, az_g, la_r, lo_r, az_r, sg_max, buf, sg_min, sr_max, mh
                )
            )
            return res_ers
        hits = _py_geod_rhumb_intersections_within_scalar(
            la_g,
            lo_g,
            az_g,
            la_r,
            lo_r,
            az_r,
            sg_max,
            s_geod_min=sg_min,
            s_rhumb_max=sr_max,
            max_hits=mh,
            ellipsoid=ell,
        )
    else:
        if gb.geod_rhumb_intersections_within_scalar is not None:
            res_rs: tuple[FloatArray, FloatArray, FloatArray, FloatArray] = (
                gb.geod_rhumb_intersections_within_scalar(
                    la_g, lo_g, az_g, la_r, lo_r, az_r, sg_max, sg_min, sr_max, mh
                )
            )
            return res_rs
        hits = _py_geod_rhumb_intersections_within_scalar(
            la_g,
            lo_g,
            az_g,
            la_r,
            lo_r,
            az_r,
            sg_max,
            s_geod_min=sg_min,
            s_rhumb_max=sr_max,
            max_hits=mh,
        )
    k = len(hits)
    if k == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy(), empty.copy()
    return (
        np.fromiter((h.lat for h in hits), dtype=np.float64, count=k),
        np.fromiter((h.lon for h in hits), dtype=np.float64, count=k),
        np.fromiter((h.s_geod for h in hits), dtype=np.float64, count=k),
        np.fromiter((h.s_rhumb for h in hits), dtype=np.float64, count=k),
    )


__all__ = [
    "geodesic_azimuth",
    "geodesic_azimuth_scalar",
    "geodesic_cdist",
    "geodesic_cross_track",
    "geodesic_cross_track_scalar",
    "geodesic_direct",
    "geodesic_direct_scalar",
    "geodesic_distance",
    "geodesic_distance_scalar",
    "geodesic_intermediate",
    "geodesic_intersect",
    "geodesic_inverse",
    "geodesic_inverse_full",
    "geodesic_inverse_full_scalar",
    "geodesic_inverse_scalar",
    "geodesic_leg_lengths",
    "geodesic_nearest_on_path",
    "geodesic_path_length",
    "geodesic_pdist",
    "geodesic_polygon_area_perimeter",
    "geodesic_rhumb_intersect",
    "geodesic_rhumb_intersect_next",
    "geodesic_rhumb_intersect_next_scalar",
    "geodesic_rhumb_intersect_scalar",
    "geodesic_rhumb_intersections_within",
    "geodesic_rhumb_segment_intersect",
    "geodesic_rhumb_segment_intersect_scalar",
    "geodesic_rhumb_segment_intersections",
    "geodesic_segment_intersect",
    "get_geodesic_threads",
    "set_geodesic_threads",
]
