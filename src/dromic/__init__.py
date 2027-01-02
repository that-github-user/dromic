"""Fast, accurate, vectorized WGS84 rhumb line and geodesic calculations."""

from __future__ import annotations

import contextlib
import contextvars
import importlib
import math
import os
import threading
import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager
from typing import Any, Literal, NamedTuple, Protocol, overload

import numpy as np
from numpy.typing import NDArray

from dromic._arrays import check_scalars as _check_scalars
from dromic._arrays import is_foreign as _is_foreign
from dromic._cartesian import (
    aer_to_geodetic,
    aer_to_geodetic_scalar,
    ecef_to_enu,
    ecef_to_enu_scalar,
    ecef_to_geodetic,
    ecef_to_geodetic_scalar,
    enu_to_ecef,
    enu_to_ecef_scalar,
    enu_to_geodetic,
    enu_to_geodetic_scalar,
    geodetic_horizon,
    geodetic_horizon_scalar,
    geodetic_line_of_sight,
    geodetic_line_of_sight_scalar,
    geodetic_to_aer,
    geodetic_to_aer_scalar,
    geodetic_to_ecef,
    geodetic_to_ecef_scalar,
    geodetic_to_enu,
    geodetic_to_enu_scalar,
    geodetic_to_ned,
    geodetic_to_ned_scalar,
    ned_to_geodetic,
    ned_to_geodetic_scalar,
    ray_ellipsoid_intersect,
    ray_ellipsoid_intersect_scalar,
)
from dromic._ellipsoid import (
    _EMPTY_ELLIPSOID_BUNDLE,
    CLARKE1866,
    FAI_SPHERE,
    GRS80,
    MARS,
    MOON,
    NAD83,
    WGS84,
    Ellipsoid,
    _EllipsoidBundle,
    _set_ellipsoid_bundle,
    _set_ellipsoid_context_getter,
    _set_wgs84_rhumb_dispatch,
)
from dromic._geodesic import (
    _NUMPY_GEODESIC_BUNDLE,
    _PYPROJ_GEODESIC_BUNDLE,
    _PYPROJ_MISSING_MSG,
    GeodesicBackend,
    _check_intermediate_args,
    _check_intermediate_endpoints,
    _GeodesicBundle,
    _has_pyproj,
    _set_geodesic_bundle,
    _set_geodesic_context_getter,
    geodesic_azimuth,
    geodesic_azimuth_scalar,
    geodesic_cdist,
    geodesic_cross_track,
    geodesic_cross_track_scalar,
    geodesic_direct,
    geodesic_direct_scalar,
    geodesic_distance,
    geodesic_distance_scalar,
    geodesic_intermediate,
    geodesic_intersect,
    geodesic_intersections_within,
    geodesic_inverse,
    geodesic_inverse_full,
    geodesic_inverse_full_scalar,
    geodesic_inverse_scalar,
    geodesic_leg_lengths,
    geodesic_nearest_on_path,
    geodesic_path_length,
    geodesic_pdist,
    geodesic_polygon_area_perimeter,
    geodesic_rhumb_intersect,
    geodesic_rhumb_intersect_next,
    geodesic_rhumb_intersect_next_scalar,
    geodesic_rhumb_intersect_scalar,
    geodesic_rhumb_intersections_within,
    geodesic_rhumb_segment_intersect,
    geodesic_rhumb_segment_intersect_scalar,
    geodesic_rhumb_segment_intersections,
    geodesic_segment_intersect,
    get_geodesic_threads,
    set_geodesic_threads,
)
from dromic._interop import (
    CoordOrder,
    GeoArrowGeometries,
    GeoArrowPointArray,
    PolygonCoords,
    _combine_polygon_with_holes,
    _from_arrow_1d_float64,
    _swap_xp_2d,
    _unpack_polygon_and_holes,
    _unpack_polyline_coords,
    _validate_coord_order,
    from_geo_interface,
    from_geoarrow,
    from_lonlat,
    from_wkb,
    to_geoarrow,
    to_lonlat,
)
from dromic._lines import (
    GeodesicLine,
    RhumbLine,
    RhumbPoint,
    RhumbPointTable,
    _LinesBundle,
    _set_lines_bundle,
    _set_lines_context_getter,
    rhumb_cross_track,
    rhumb_cross_track_scalar,
    rhumb_nearest_on_path,
)
from dromic._math import _as_float64_masked_safe, wrap_lon180_scalar
from dromic._rhumb_area import rhumb_polygon_area_perimeter_numpy
from dromic._rhumb_array_api import (
    rhumb_azimuth_array_api,
    rhumb_cdist_array_api,
    rhumb_direct_array_api,
    rhumb_distance_array_api,
    rhumb_intermediate_array_api,
    rhumb_inverse_array_api,
    rhumb_leg_lengths_array_api,
    rhumb_path_length_array_api,
    rhumb_pdist_array_api,
)
from dromic._rhumb_intersect import (
    _EMPTY_RHUMB_INTERSECT_BUNDLE,
    _RhumbIntersectBundle,
    _set_rhumb_intersect_bundle,
    _set_rhumb_intersect_context_getter,
    rhumb_intersect,
    rhumb_intersect_scalar,
    rhumb_segment_intersect,
    rhumb_segment_intersect_scalar,
    rhumb_segment_intersections,
)
from dromic._rhumb_numpy import (
    _check_rhumb_threads,
    get_rhumb_threads,
    rhumb_azimuth_numpy,
    rhumb_cdist_numpy,
    rhumb_direct_numpy,
    rhumb_distance_numpy,
    rhumb_inverse_numpy,
    rhumb_leg_lengths_numpy,
    rhumb_pdist_numpy,
    set_rhumb_threads,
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
from dromic._riemannian import (
    geodesic_cpa,
    geodesic_cpa_scalar,
    geodesic_enclosing_circle,
    geodesic_mean,
    geodesic_median,
    rhumb_cpa,
    rhumb_cpa_scalar,
)
from dromic._torch import run as _run
from dromic._types import ArrayInput, ArrayLike, FloatArray, ScalarInput

__version__ = "1.2.0"

RhumbBackend = Literal["numpy", "numba", "rust"]
_EXPECTED_RUST_ABI: int = 8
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
    inv_1d_serial: Any
    dir_1d_serial: Any
    dist_1d_serial: Any
    azi_1d_serial: Any
    inv_loop: Any
    dir_loop: Any
    dist_loop: Any
    azi_loop: Any
    leg_numba: Any
    path_numba: Any
    cdist_numba: Any
    pdist_numba: Any
    line_pos_scalar: Any
    line_pos_array: Any
    point_inv: Any
    point_dist: Any
    point_azi: Any
    table_build: Any
    table_dist_edges: Any
    table_inv_edges: Any
    table_azi_edges: Any
    table_dist_1tok: Any
    table_inv_1tok: Any
    table_azi_1tok: Any
    table_pdist: Any
    table_build_ecef: Any
    table_ecef_dist_sq: Any
    table_within_radius_cands: Any
    ell_inv_scalar: Any
    ell_dir_scalar: Any
    ell_dist_scalar: Any
    ell_azi_scalar: Any
    ell_inv_batch: Any
    ell_dir_batch: Any
    ell_dist_batch: Any
    ell_azi_batch: Any
    ell_pack_params: Any
    inv_rust: Any = None
    dir_rust: Any = None
    dist_rust: Any = None
    azi_rust: Any = None
    inv_rust_fast: Any = None
    dir_rust_fast: Any = None
    dist_rust_fast: Any = None
    azi_rust_fast: Any = None
    rust_set_default_parallel: Any = None
    table_cdist: Any = None
    table_within_radius_rhumb: Any = None
    table_nearest_k_rhumb: Any = None
    rhumb_nearest_on_path: Any = None
    rhumb_polygon: Any = None
    ell_rhumb_polygon: Any = None
    accepts_threads: bool = False
    pack_rhumb_line: Any = None
    rhumb_xtd_scalar: Any = None
    rhumb_xtd_batch: Any = None
    rhumb_nearest_on_path_full_scalar: Any = None
    rhumb_nearest_on_path_full: Any = None
    rhumb_intersect_scalar: Any = None
    rhumb_intersect_batch: Any = None
    ell_rhumb_intersect_scalar: Any = None
    ell_rhumb_intersect_batch: Any = None
    rhumb_seg_intersect_scalar: Any = None
    rhumb_seg_intersect_batch: Any = None
    ell_rhumb_seg_intersect_scalar: Any = None
    ell_rhumb_seg_intersect_batch: Any = None
    rhumb_seg_intersections_scalar: Any = None
    ell_rhumb_seg_intersections_scalar: Any = None
    table_build_ecef_index: Any = None
    slopes: Any = None
    direct_slopes: Any = None


class _BackendBundle(NamedTuple):
    """Immutable snapshot of the rhumb backend configuration (swapped atomically)."""

    name: RhumbBackend
    inv_scalar: _RhumbScalarKernel
    dir_scalar: _RhumbScalarKernel
    dist_scalar: _RhumbScalarReduceKernel
    azi_scalar: _RhumbScalarReduceKernel
    inv_rust: Any
    dir_rust: Any
    dist_rust: Any
    azi_rust: Any
    inv_rust_fast: Any
    dir_rust_fast: Any
    dist_rust_fast: Any
    azi_rust_fast: Any
    rust_set_default_parallel: Any
    inv_numba: _RhumbNumbaKernel | None
    dir_numba: _RhumbNumbaKernel | None
    dist_numba: _RhumbNumbaReduceKernel | None
    azi_numba: _RhumbNumbaReduceKernel | None
    inv_1d_serial: Any
    dir_1d_serial: Any
    dist_1d_serial: Any
    azi_1d_serial: Any
    inv_loop: Any
    dir_loop: Any
    dist_loop: Any
    azi_loop: Any
    leg_numba: Any
    path_numba: Any
    cdist_numba: Any
    pdist_numba: Any
    lines_bundle: _LinesBundle
    ellipsoid_bundle: _EllipsoidBundle
    rhumb_intersect_bundle: _RhumbIntersectBundle
    parallel: bool
    parallel_threshold: int
    rhumb_polygon: Any = None


_F64_DTYPE: np.dtype[np.float64] = np.dtype(np.float64)
_F32_DTYPE: np.dtype[np.float32] = np.dtype(np.float32)
_NDARRAY = np.ndarray
_SCALAR_TYPES = (int, float, np.floating, np.integer)
_TINY_1D_THRESHOLD: int = 50
_TINY_1D_DIRECT_THRESHOLD: int = 60
_TINY_1_TO_K_THRESHOLD: int = 48
_TINY_LEGS_THRESHOLD: int = 48
_DEFAULT_NUMBA_PARALLEL_THRESHOLD: int = 2048
_SCALAR_OUT_MSG = "out= is not supported for scalar or 0-D inputs."


def _make_bundle(
    name: RhumbBackend, kern: _NumbaKernels | None, parallel: bool, parallel_threshold: int
) -> _BackendBundle:
    if kern is None:
        lb = _LinesBundle(
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            parallel,
            parallel_threshold,
        )
        eb = _EMPTY_ELLIPSOID_BUNDLE._replace(
            parallel=parallel, parallel_threshold=parallel_threshold
        )
        rib = _EMPTY_RHUMB_INTERSECT_BUNDLE._replace(
            parallel=parallel, parallel_threshold=parallel_threshold
        )
        return _BackendBundle(
            name=name,
            inv_scalar=rhumb_inverse_scalar_math,
            dir_scalar=rhumb_direct_scalar_math,
            dist_scalar=rhumb_distance_scalar_math,
            azi_scalar=rhumb_azimuth_scalar_math,
            inv_rust=None,
            dir_rust=None,
            dist_rust=None,
            azi_rust=None,
            inv_rust_fast=None,
            dir_rust_fast=None,
            dist_rust_fast=None,
            azi_rust_fast=None,
            rust_set_default_parallel=None,
            inv_numba=None,
            dir_numba=None,
            dist_numba=None,
            azi_numba=None,
            inv_1d_serial=None,
            dir_1d_serial=None,
            dist_1d_serial=None,
            azi_1d_serial=None,
            inv_loop=None,
            dir_loop=None,
            dist_loop=None,
            azi_loop=None,
            leg_numba=None,
            path_numba=None,
            cdist_numba=None,
            pdist_numba=None,
            lines_bundle=lb,
            ellipsoid_bundle=eb,
            rhumb_intersect_bundle=rib,
            parallel=parallel,
            parallel_threshold=parallel_threshold,
            rhumb_polygon=None,
        )
    lb = _LinesBundle(
        line_scalar=kern.line_pos_scalar,
        line_array=kern.line_pos_array,
        pt_inv=kern.point_inv,
        pt_dist=kern.point_dist,
        pt_azi=kern.point_azi,
        table_build=kern.table_build,
        table_dist_edges=kern.table_dist_edges,
        table_inv_edges=kern.table_inv_edges,
        table_azi_edges=kern.table_azi_edges,
        table_dist_1tok=kern.table_dist_1tok,
        table_inv_1tok=kern.table_inv_1tok,
        parallel=parallel,
        parallel_threshold=parallel_threshold,
        table_azi_1tok=kern.table_azi_1tok,
        table_pdist=kern.table_pdist,
        table_build_ecef=kern.table_build_ecef,
        table_ecef_dist_sq=kern.table_ecef_dist_sq,
        table_within_radius_cands=kern.table_within_radius_cands,
        table_cdist=kern.table_cdist,
        table_within_radius_rhumb=kern.table_within_radius_rhumb,
        table_nearest_k_rhumb=kern.table_nearest_k_rhumb,
        rhumb_nearest_on_path=kern.rhumb_nearest_on_path,
        inv_batch=kern.inv_numba,
        dir_batch=kern.dir_numba,
        accepts_threads=kern.accepts_threads,
        inv_scalar=kern.inv_scalar,
        pack_line=kern.pack_rhumb_line,
        rhumb_xtd_scalar=kern.rhumb_xtd_scalar,
        rhumb_xtd_batch=kern.rhumb_xtd_batch,
        rhumb_nearest_on_path_full_scalar=kern.rhumb_nearest_on_path_full_scalar,
        rhumb_nearest_on_path_full=kern.rhumb_nearest_on_path_full,
        table_build_ecef_index=kern.table_build_ecef_index,
    )
    eb = _EllipsoidBundle(
        inv_scalar=kern.ell_inv_scalar,
        dir_scalar=kern.ell_dir_scalar,
        dist_scalar=kern.ell_dist_scalar,
        azi_scalar=kern.ell_azi_scalar,
        inv_batch=kern.ell_inv_batch,
        dir_batch=kern.ell_dir_batch,
        dist_batch=kern.ell_dist_batch,
        azi_batch=kern.ell_azi_batch,
        pack_params=kern.ell_pack_params,
        parallel=parallel,
        parallel_threshold=parallel_threshold,
        accepts_threads=kern.accepts_threads,
        rhumb_polygon=kern.ell_rhumb_polygon,
        slopes=kern.slopes,
        direct_slopes=kern.direct_slopes,
    )
    rib = _RhumbIntersectBundle(
        intersect_scalar=kern.rhumb_intersect_scalar,
        intersect_batch=kern.rhumb_intersect_batch,
        ell_intersect_scalar=kern.ell_rhumb_intersect_scalar,
        ell_intersect_batch=kern.ell_rhumb_intersect_batch,
        seg_intersect_scalar=kern.rhumb_seg_intersect_scalar,
        seg_intersect_batch=kern.rhumb_seg_intersect_batch,
        ell_seg_intersect_scalar=kern.ell_rhumb_seg_intersect_scalar,
        ell_seg_intersect_batch=kern.ell_rhumb_seg_intersect_batch,
        seg_intersections_scalar=kern.rhumb_seg_intersections_scalar,
        ell_seg_intersections_scalar=kern.ell_rhumb_seg_intersections_scalar,
        pack_ellipsoid_params=kern.ell_pack_params,
        parallel=parallel,
        parallel_threshold=parallel_threshold,
    )
    return _BackendBundle(
        name=name,
        inv_scalar=kern.inv_scalar,
        dir_scalar=kern.dir_scalar,
        dist_scalar=kern.dist_scalar,
        azi_scalar=kern.azi_scalar,
        inv_rust=kern.inv_rust,
        dir_rust=kern.dir_rust,
        dist_rust=kern.dist_rust,
        azi_rust=kern.azi_rust,
        inv_rust_fast=kern.inv_rust_fast,
        dir_rust_fast=kern.dir_rust_fast,
        dist_rust_fast=kern.dist_rust_fast,
        azi_rust_fast=kern.azi_rust_fast,
        rust_set_default_parallel=kern.rust_set_default_parallel,
        inv_numba=kern.inv_numba,
        dir_numba=kern.dir_numba,
        dist_numba=kern.dist_numba,
        azi_numba=kern.azi_numba,
        inv_1d_serial=kern.inv_1d_serial,
        dir_1d_serial=kern.dir_1d_serial,
        dist_1d_serial=kern.dist_1d_serial,
        azi_1d_serial=kern.azi_1d_serial,
        inv_loop=kern.inv_loop,
        dir_loop=kern.dir_loop,
        dist_loop=kern.dist_loop,
        azi_loop=kern.azi_loop,
        leg_numba=kern.leg_numba,
        path_numba=kern.path_numba,
        cdist_numba=kern.cdist_numba,
        pdist_numba=kern.pdist_numba,
        lines_bundle=lb,
        ellipsoid_bundle=eb,
        rhumb_intersect_bundle=rib,
        parallel=parallel,
        parallel_threshold=parallel_threshold,
        rhumb_polygon=kern.rhumb_polygon,
    )


def _numba_kernels() -> _NumbaKernels:
    """Lazily import the optional Numba backend (strictly `fastmath=False`)."""
    try:
        from dromic._rhumb_numba import (
            _azi_1d_alloc_serial,
            _dir_1d_alloc_serial,
            _dist_1d_alloc_serial,
            _inv_1d_alloc_serial,
            _rhumb_azimuth_loop,
            _rhumb_direct_loop,
            _rhumb_distance_loop,
            _rhumb_inverse_loop,
            build_point_table_numba,
            pack_ellipsoid_params,
            point_table_azimuth_1tok_numba,
            point_table_azimuth_edges_numba,
            point_table_distance_1tok_numba,
            point_table_distance_edges_numba,
            point_table_inverse_1tok_numba,
            point_table_inverse_edges_numba,
            point_table_pdist_numba,
            rhumb_azimuth_ellipsoid_numba,
            rhumb_azimuth_ellipsoid_scalar_numba,
            rhumb_azimuth_numba,
            rhumb_azimuth_scalar_numba,
            rhumb_cdist_numba,
            rhumb_direct_ellipsoid_numba,
            rhumb_direct_ellipsoid_scalar_numba,
            rhumb_direct_numba,
            rhumb_direct_scalar_numba,
            rhumb_distance_ellipsoid_numba,
            rhumb_distance_ellipsoid_scalar_numba,
            rhumb_distance_numba,
            rhumb_distance_scalar_numba,
            rhumb_inverse_ellipsoid_numba,
            rhumb_inverse_ellipsoid_scalar_numba,
            rhumb_inverse_numba,
            rhumb_inverse_scalar_numba,
            rhumb_leg_lengths_numba,
            rhumb_line_pos_array_packed_numba,
            rhumb_line_pos_packed_numba,
            rhumb_path_length_numba,
            rhumb_pdist_numba,
            rhumb_point_azimuth_packed_numba,
            rhumb_point_distance_packed_numba,
            rhumb_point_inverse_packed_numba,
            table_build_ecef_numba,
            table_ecef_dist_sq_numba,
            table_within_radius_ecef_candidates_numba,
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
        inv_1d_serial=_inv_1d_alloc_serial,
        dir_1d_serial=_dir_1d_alloc_serial,
        dist_1d_serial=_dist_1d_alloc_serial,
        azi_1d_serial=_azi_1d_alloc_serial,
        inv_loop=_rhumb_inverse_loop,
        dir_loop=_rhumb_direct_loop,
        dist_loop=_rhumb_distance_loop,
        azi_loop=_rhumb_azimuth_loop,
        leg_numba=rhumb_leg_lengths_numba,
        path_numba=rhumb_path_length_numba,
        cdist_numba=rhumb_cdist_numba,
        pdist_numba=rhumb_pdist_numba,
        line_pos_scalar=rhumb_line_pos_packed_numba,
        line_pos_array=rhumb_line_pos_array_packed_numba,
        point_inv=rhumb_point_inverse_packed_numba,
        point_dist=rhumb_point_distance_packed_numba,
        point_azi=rhumb_point_azimuth_packed_numba,
        table_build=build_point_table_numba,
        table_dist_edges=point_table_distance_edges_numba,
        table_inv_edges=point_table_inverse_edges_numba,
        table_azi_edges=point_table_azimuth_edges_numba,
        table_dist_1tok=point_table_distance_1tok_numba,
        table_inv_1tok=point_table_inverse_1tok_numba,
        table_azi_1tok=point_table_azimuth_1tok_numba,
        table_pdist=point_table_pdist_numba,
        table_build_ecef=table_build_ecef_numba,
        table_ecef_dist_sq=table_ecef_dist_sq_numba,
        table_within_radius_cands=table_within_radius_ecef_candidates_numba,
        ell_inv_scalar=rhumb_inverse_ellipsoid_scalar_numba,
        ell_dir_scalar=rhumb_direct_ellipsoid_scalar_numba,
        ell_dist_scalar=rhumb_distance_ellipsoid_scalar_numba,
        ell_azi_scalar=rhumb_azimuth_ellipsoid_scalar_numba,
        ell_inv_batch=rhumb_inverse_ellipsoid_numba,
        ell_dir_batch=rhumb_direct_ellipsoid_numba,
        ell_dist_batch=rhumb_distance_ellipsoid_numba,
        ell_azi_batch=rhumb_azimuth_ellipsoid_numba,
        ell_pack_params=pack_ellipsoid_params,
    )


_RUST_MOD_CACHE: Any = None
_RUST_KERNELS_CACHE: _NumbaKernels | None = None
_RUST_GEOD_MOD_CACHE: Any = None
_RUST_GEOD_BUNDLE_CACHE: _GeodesicBundle | None = None


def _import_rust_mod() -> Any:
    """Lazily import and ABI-validate `dromic_rs`."""
    try:
        mod = importlib.import_module("dromic_rs")
    except ImportError as exc:
        raise ImportError(
            'The "rust" backend requires the optional "rust" extra: pip install "dromic[rust]"'
        ) from exc
    abi = getattr(mod, "__abi_version__", None)
    if abi != _EXPECTED_RUST_ABI:
        raise ImportError(
            f"Incompatible dromic-rs ABI version {abi!r}; expected {_EXPECTED_RUST_ABI}. "
            'Reinstall the matching extension via `pip install --upgrade "dromic[rust]"`.'
        )
    return mod


def _rust_geodesic_template() -> _GeodesicBundle:
    """Build (and cache) the Rust `_GeodesicBundle` template from `dromic_rs` (ABI >= 2)."""
    global _RUST_GEOD_MOD_CACHE, _RUST_GEOD_BUNDLE_CACHE
    mod = _import_rust_mod()
    if mod is _RUST_GEOD_MOD_CACHE and _RUST_GEOD_BUNDLE_CACHE is not None:
        return _RUST_GEOD_BUNDLE_CACHE
    if not hasattr(mod, "geodesic_inverse_scalar"):
        raise ImportError(
            'The "rust" geodesic backend requires dromic-rs with ABI >= 2; '
            'upgrade via `pip install --upgrade "dromic[rust]"`.'
        )
    gb = _GeodesicBundle(
        name="rust",
        inv_scalar=mod.geodesic_inverse_scalar,
        dir_scalar=mod.geodesic_direct_scalar,
        dist_scalar=mod.geodesic_distance_scalar,
        azi_scalar=mod.geodesic_azimuth_scalar,
        inv_fast=mod._geodesic_inverse_fast,
        dir_fast=mod._geodesic_direct_fast,
        dist_fast=mod._geodesic_distance_fast,
        azi_fast=mod._geodesic_azimuth_fast,
        inv_batch=mod.geodesic_inverse_batch,
        dir_batch=mod.geodesic_direct_batch,
        dist_batch=mod.geodesic_distance_batch,
        azi_batch=mod.geodesic_azimuth_batch,
        inv_full_scalar=mod.geodesic_inverse_full_scalar,
        inv_full_batch=mod.geodesic_inverse_full_batch,
        slopes=getattr(mod, "geodesic_slopes_batch", None),
        direct_slopes=getattr(mod, "geodesic_direct_slopes_batch", None),
        geod_rhumb_slopes=getattr(mod, "geodesic_rhumb_slopes_batch", None),
        cdist=mod.geodesic_cdist,
        pdist=mod.geodesic_pdist,
        leg_lengths=mod.geodesic_leg_lengths,
        path_length=mod.geodesic_path_length,
        intermediate=mod.geodesic_intermediate,
        polygon_area_perimeter=mod.geodesic_polygon_area_perimeter,
        pack_line=mod.pack_geodesic_line,
        pack_line_from_inverse=mod.pack_geodesic_line_from_inverse,
        line_pos_scalar=mod.geodesic_line_pos_scalar,
        line_pos_array=mod.geodesic_line_pos_array,
        line_sample_uniform=mod.geodesic_line_sample_uniform,
        pack_ellipsoid_params=mod.pack_ellipsoid_params,
        ell_inv_scalar=mod.geodesic_inverse_ellipsoid_scalar,
        ell_dir_scalar=mod.geodesic_direct_ellipsoid_scalar,
        ell_dist_scalar=mod.geodesic_distance_ellipsoid_scalar,
        ell_azi_scalar=mod.geodesic_azimuth_ellipsoid_scalar,
        ell_inv_batch=mod.geodesic_inverse_ellipsoid_batch,
        ell_dir_batch=mod.geodesic_direct_ellipsoid_batch,
        ell_dist_batch=mod.geodesic_distance_ellipsoid_batch,
        ell_azi_batch=mod.geodesic_azimuth_ellipsoid_batch,
        ell_inv_full_scalar=mod.geodesic_inverse_full_ellipsoid_scalar,
        ell_inv_full_batch=mod.geodesic_inverse_full_ellipsoid_batch,
        ell_cdist=mod.geodesic_cdist_ellipsoid,
        ell_pdist=mod.geodesic_pdist_ellipsoid,
        ell_leg_lengths=mod.geodesic_leg_lengths_ellipsoid,
        ell_path_length=mod.geodesic_path_length_ellipsoid,
        ell_intermediate=mod.geodesic_intermediate_ellipsoid,
        ell_pack_line=mod.pack_geodesic_line_ellipsoid,
        ell_pack_line_from_inverse=mod.pack_geodesic_line_from_inverse_ellipsoid,
        ell_polygon=mod.geodesic_polygon_area_perimeter_ellipsoid,
        intersect_scalar=mod.geodesic_intersect_scalar,
        intersect_batch=mod.geodesic_intersect_batch,
        intersections_within_scalar=getattr(mod, "geodesic_intersections_within_scalar", None),
        segment_intersect_scalar=mod.geodesic_segment_intersect_scalar,
        segment_intersect_batch=mod.geodesic_segment_intersect_batch,
        geod_xtd_scalar=mod.geodesic_cross_track_scalar,
        geod_xtd_batch=mod.geodesic_cross_track_batch,
        rhumb_xtd_scalar=mod.rhumb_cross_track_scalar,
        rhumb_xtd_batch=mod.rhumb_cross_track_batch,
        geod_nearest_on_path_scalar=mod.geodesic_nearest_on_path_scalar,
        geod_nearest_on_path=mod.geodesic_nearest_on_path,
        rhumb_nearest_on_path_full_scalar=mod.rhumb_nearest_on_path_full_scalar,
        rhumb_nearest_on_path_full=mod.rhumb_nearest_on_path_full,
        table_within_radius_geodesic=mod.table_within_radius_geodesic,
        table_nearest_k_geodesic=mod.table_nearest_k_geodesic,
        geod_rhumb_intersect_scalar=mod.geodesic_rhumb_intersect_scalar,
        geod_rhumb_intersect_batch=mod.geodesic_rhumb_intersect_batch,
        geod_rhumb_intersect_next_scalar=mod.geodesic_rhumb_intersect_next_scalar,
        geod_rhumb_intersect_next_batch=mod.geodesic_rhumb_intersect_next_batch,
        geod_rhumb_intersections_within_scalar=mod.geodesic_rhumb_intersections_within_scalar,
        geod_rhumb_seg_intersect_scalar=mod.geodesic_rhumb_segment_intersect_scalar,
        geod_rhumb_seg_intersect_batch=mod.geodesic_rhumb_segment_intersect_batch,
        geod_rhumb_seg_intersections_scalar=mod.geodesic_rhumb_segment_intersections_scalar,
        ell_geod_rhumb_intersect_scalar=mod.geodesic_rhumb_intersect_ellipsoid_scalar,
        ell_geod_rhumb_intersect_batch=mod.geodesic_rhumb_intersect_ellipsoid_batch,
        ell_geod_rhumb_intersect_next_scalar=mod.geodesic_rhumb_intersect_next_ellipsoid_scalar,
        ell_geod_rhumb_intersect_next_batch=mod.geodesic_rhumb_intersect_next_ellipsoid_batch,
        ell_geod_rhumb_intersections_within_scalar=mod.geodesic_rhumb_intersections_within_ellipsoid_scalar,
        ell_geod_rhumb_seg_intersect_scalar=mod.geodesic_rhumb_segment_intersect_ellipsoid_scalar,
        ell_geod_rhumb_seg_intersect_batch=mod.geodesic_rhumb_segment_intersect_ellipsoid_batch,
        ell_geod_rhumb_seg_intersections_scalar=mod.geodesic_rhumb_segment_intersections_ellipsoid_scalar,
    )
    _RUST_GEOD_MOD_CACHE = mod
    _RUST_GEOD_BUNDLE_CACHE = gb
    return gb


def _rust_kernels() -> _NumbaKernels:
    """Lazily import and ABI-validate the optional Rust SIMD/Rayon backend (`dromic-rs`)."""
    global _RUST_MOD_CACHE, _RUST_KERNELS_CACHE
    mod = _import_rust_mod()
    if mod is _RUST_MOD_CACHE and _RUST_KERNELS_CACHE is not None:
        return _RUST_KERNELS_CACHE
    kern = _NumbaKernels(
        inv_scalar=mod.rhumb_inverse_scalar,
        dir_scalar=mod.rhumb_direct_scalar,
        dist_scalar=mod.rhumb_distance_scalar,
        azi_scalar=mod.rhumb_azimuth_scalar,
        inv_numba=mod.rhumb_inverse_batch,
        dir_numba=mod.rhumb_direct_batch,
        dist_numba=mod.rhumb_distance_batch,
        azi_numba=mod.rhumb_azimuth_batch,
        inv_1d_serial=None,
        dir_1d_serial=None,
        dist_1d_serial=None,
        azi_1d_serial=None,
        inv_loop=None,
        dir_loop=None,
        dist_loop=None,
        azi_loop=None,
        leg_numba=mod.rhumb_leg_lengths,
        path_numba=mod.rhumb_path_length,
        cdist_numba=mod.rhumb_cdist,
        pdist_numba=mod.rhumb_pdist,
        line_pos_scalar=mod.rhumb_line_pos_scalar,
        line_pos_array=mod.rhumb_line_pos_array,
        point_inv=mod.rhumb_point_inverse_scalar,
        point_dist=mod.rhumb_point_distance_scalar,
        point_azi=mod.rhumb_point_azimuth_scalar,
        table_build=mod.build_point_table,
        table_dist_edges=mod.table_distance_edges,
        table_inv_edges=mod.table_inverse_edges,
        table_azi_edges=mod.table_azimuth_edges,
        table_dist_1tok=mod.table_distance_1tok,
        table_inv_1tok=mod.table_inverse_1tok,
        table_azi_1tok=mod.table_azimuth_1tok,
        table_pdist=mod.table_pdist,
        table_build_ecef=mod.table_build_ecef,
        table_ecef_dist_sq=mod.table_ecef_dist_sq,
        table_within_radius_cands=mod.table_within_radius_ecef_candidates,
        ell_inv_scalar=mod.rhumb_inverse_ellipsoid_scalar,
        ell_dir_scalar=mod.rhumb_direct_ellipsoid_scalar,
        ell_dist_scalar=mod.rhumb_distance_ellipsoid_scalar,
        ell_azi_scalar=mod.rhumb_azimuth_ellipsoid_scalar,
        ell_inv_batch=mod.rhumb_inverse_ellipsoid_batch,
        ell_dir_batch=mod.rhumb_direct_ellipsoid_batch,
        ell_dist_batch=mod.rhumb_distance_ellipsoid_batch,
        ell_azi_batch=mod.rhumb_azimuth_ellipsoid_batch,
        ell_pack_params=mod.pack_ellipsoid_params,
        inv_rust=mod.rhumb_inverse_batch,
        dir_rust=mod.rhumb_direct_batch,
        dist_rust=mod.rhumb_distance_batch,
        azi_rust=mod.rhumb_azimuth_batch,
        inv_rust_fast=mod._rhumb_inverse_fast,
        dir_rust_fast=mod._rhumb_direct_fast,
        dist_rust_fast=mod._rhumb_distance_fast,
        azi_rust_fast=mod._rhumb_azimuth_fast,
        rust_set_default_parallel=mod._set_default_parallel,
        table_cdist=mod.table_cdist,
        table_within_radius_rhumb=mod.table_within_radius_rhumb,
        table_nearest_k_rhumb=mod.table_nearest_k_rhumb,
        rhumb_nearest_on_path=mod.rhumb_nearest_on_path,
        rhumb_polygon=mod.rhumb_polygon_area_perimeter,
        ell_rhumb_polygon=mod.rhumb_polygon_area_perimeter_ellipsoid,
        accepts_threads=True,
        pack_rhumb_line=mod.pack_rhumb_line,
        rhumb_xtd_scalar=mod.rhumb_cross_track_scalar,
        rhumb_xtd_batch=mod.rhumb_cross_track_batch,
        rhumb_nearest_on_path_full_scalar=mod.rhumb_nearest_on_path_full_scalar,
        rhumb_nearest_on_path_full=mod.rhumb_nearest_on_path_full,
        rhumb_intersect_scalar=getattr(mod, "rhumb_intersect_scalar", None),
        rhumb_intersect_batch=getattr(mod, "rhumb_intersect_batch", None),
        ell_rhumb_intersect_scalar=getattr(mod, "rhumb_intersect_ellipsoid_scalar", None),
        ell_rhumb_intersect_batch=getattr(mod, "rhumb_intersect_ellipsoid_batch", None),
        rhumb_seg_intersect_scalar=getattr(mod, "rhumb_segment_intersect_scalar", None),
        rhumb_seg_intersect_batch=getattr(mod, "rhumb_segment_intersect_batch", None),
        ell_rhumb_seg_intersect_scalar=getattr(
            mod, "rhumb_segment_intersect_ellipsoid_scalar", None
        ),
        ell_rhumb_seg_intersect_batch=getattr(mod, "rhumb_segment_intersect_ellipsoid_batch", None),
        rhumb_seg_intersections_scalar=getattr(mod, "rhumb_segment_intersections_scalar", None),
        ell_rhumb_seg_intersections_scalar=getattr(
            mod, "rhumb_segment_intersections_ellipsoid_scalar", None
        ),
        table_build_ecef_index=getattr(mod, "table_build_ecef_index", None),
        slopes=getattr(mod, "rhumb_slopes_batch", None),
        direct_slopes=getattr(mod, "rhumb_direct_slopes_batch", None),
    )
    _RUST_MOD_CACHE = mod
    _RUST_KERNELS_CACHE = kern
    return kern


def _kernels_for_backend(backend: RhumbBackend) -> _NumbaKernels | None:
    if backend == "numba":
        return _numba_kernels()
    if backend == "rust":
        return _rust_kernels()
    return None


def _validate_parallel_threshold(value: int | None, name: str = "parallel_threshold") -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer >= 1, got {type(value).__name__}.")
    v = int(value)
    if v < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}.")
    return v


def _validate_backend_args(backend: Any, parallel_threshold: int | None) -> None:
    _validate_parallel_threshold(parallel_threshold)
    if backend not in ("numpy", "numba", "rust"):
        raise ValueError(
            f"Unsupported rhumb backend {backend!r}; expected 'numpy', 'numba', or 'rust'."
        )


def _validate_geodesic_backend_args(backend: Any, parallel_threshold: int | None) -> None:
    _validate_parallel_threshold(parallel_threshold)
    if backend not in ("numpy", "pyproj", "rust"):
        raise ValueError(
            f"Unsupported geodesic backend {backend!r}; expected 'numpy', 'pyproj', or 'rust'."
        )


def _make_geodesic_bundle(
    name: GeodesicBackend, parallel: bool, parallel_threshold: int
) -> _GeodesicBundle:
    if name == "rust":
        return _rust_geodesic_template()._replace(
            parallel=parallel, parallel_threshold=parallel_threshold
        )
    if name == "numpy":
        return _NUMPY_GEODESIC_BUNDLE._replace(
            parallel=parallel, parallel_threshold=parallel_threshold
        )
    if not _has_pyproj():
        raise ImportError(_PYPROJ_MISSING_MSG)
    return _PYPROJ_GEODESIC_BUNDLE._replace(
        parallel=parallel, parallel_threshold=parallel_threshold
    )


def _resolve_unified_backend(
    choice: Any,
) -> tuple[RhumbBackend, _NumbaKernels | None, GeodesicBackend]:
    """Resolve `'numpy'`, `'numba'`, `'rust'`, or `'auto'` to `(rhumb, kernels, geodesic)`."""
    if choice == "numpy":
        return "numpy", None, "numpy"
    if choice == "numba":
        return "numba", _numba_kernels(), ("pyproj" if _has_pyproj() else "numpy")
    if choice == "rust":
        rk_req = _rust_kernels()
        _rust_geodesic_template()
        return "rust", rk_req, "rust"
    if choice == "auto":
        try:
            rk = _rust_kernels()
            _rust_geodesic_template()
        except ImportError:
            pass
        else:
            return "rust", rk, "rust"
        g_fallback: GeodesicBackend = "pyproj" if _has_pyproj() else "numpy"
        try:
            nk = _numba_kernels()
        except ImportError:
            return "numpy", None, g_fallback
        return "numba", nk, g_fallback
    raise ValueError(
        f"Unsupported backend {choice!r}; expected 'numpy', 'numba', 'rust', or 'auto'."
    )


# Process-wide default backends, swapped atomically under `_BACKEND_LOCK`.
_BACKEND_LOCK = threading.Lock()
_CURRENT_BUNDLE: _BackendBundle = _make_bundle(
    "numpy", None, True, _DEFAULT_NUMBA_PARALLEL_THRESHOLD
)
_GEOD_CURRENT_BUNDLE: _GeodesicBundle = _NUMPY_GEODESIC_BUNDLE

# Scoped `with rhumb_backend(...)` / `with geodesic_backend(...)` / `with backend(...)` overrides.
_CTX_BUNDLE: contextvars.ContextVar[_BackendBundle | None] = contextvars.ContextVar(
    "dromic_rhumb_backend", default=None
)
_ACTIVE_CTX_COUNT: int = 0
_GEOD_CTX_BUNDLE: contextvars.ContextVar[_GeodesicBundle | None] = contextvars.ContextVar(
    "dromic_geodesic_backend", default=None
)
_GEOD_ACTIVE_CTX_COUNT: int = 0


class _RhumbDispatch(NamedTuple):
    """Immutable atomic dispatch snapshot swapped via a single reference write."""

    bundle: _BackendBundle
    ctx_active: bool
    inv_scalar: _RhumbScalarKernel
    dir_scalar: _RhumbScalarKernel
    dist_scalar: _RhumbScalarReduceKernel
    azi_scalar: _RhumbScalarReduceKernel
    inv_rust_fast: Any
    dir_rust_fast: Any
    dist_rust_fast: Any
    azi_rust_fast: Any


# Direct scalar & fast-ndarray kernel pointers kept in sync under `_BACKEND_LOCK`
# for legacy inspection; hot paths read ONLY the atomic `_RHUMB_DISPATCH` snapshot.
_RHUMB_INV_SCALAR_IMPL: _RhumbScalarKernel = rhumb_inverse_scalar_math
_RHUMB_DIR_SCALAR_IMPL: _RhumbScalarKernel = rhumb_direct_scalar_math
_RHUMB_DIST_SCALAR_IMPL: _RhumbScalarReduceKernel = rhumb_distance_scalar_math
_RHUMB_AZI_SCALAR_IMPL: _RhumbScalarReduceKernel = rhumb_azimuth_scalar_math
_RHUMB_INV_RUST_FAST: Any = None
_RHUMB_DIR_RUST_FAST: Any = None
_RHUMB_DIST_RUST_FAST: Any = None
_RHUMB_AZI_RUST_FAST: Any = None

_RHUMB_DISPATCH: _RhumbDispatch = _RhumbDispatch(
    bundle=_CURRENT_BUNDLE,
    ctx_active=False,
    inv_scalar=rhumb_inverse_scalar_math,
    dir_scalar=rhumb_direct_scalar_math,
    dist_scalar=rhumb_distance_scalar_math,
    azi_scalar=rhumb_azimuth_scalar_math,
    inv_rust_fast=None,
    dir_rust_fast=None,
    dist_rust_fast=None,
    azi_rust_fast=None,
)
_GEOD_DISPATCH_STATE: tuple[_GeodesicBundle, bool] = (_GEOD_CURRENT_BUNDLE, False)


def _current_rhumb_bundle() -> _BackendBundle:
    """Return active `_BackendBundle` via a single atomic snapshot read."""
    d = _RHUMB_DISPATCH
    if d.ctx_active:
        b = _CTX_BUNDLE.get()
        return d.bundle if b is None else b
    return d.bundle


def _current_geod_bundle() -> _GeodesicBundle:
    """Return active `_GeodesicBundle` via a single atomic snapshot read."""
    gb_default, ctx_active = _GEOD_DISPATCH_STATE
    if ctx_active:
        gb = _GEOD_CTX_BUNDLE.get()
        return gb_default if gb is None else gb
    return gb_default


def _active_bundle() -> _BackendBundle:
    """Return the innermost scoped bundle for this context, else the process-wide default."""
    b = _CTX_BUNDLE.get()
    return _RHUMB_DISPATCH.bundle if b is None else b


def _active_geod_bundle() -> _GeodesicBundle:
    """Return the innermost scoped geodesic bundle, else the process-wide default."""
    gb = _GEOD_CTX_BUNDLE.get()
    return _GEOD_DISPATCH_STATE[0] if gb is None else gb


def _geod_ctx_getter() -> _GeodesicBundle:
    return _active_geod_bundle()


def _ctx_inv_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> tuple[float, float]:
    b = _CTX_BUNDLE.get()
    return (_RHUMB_DISPATCH.bundle if b is None else b).inv_scalar(lat1, lon1, lat2, lon2)


def _ctx_dir_scalar(lat1: float, lon1: float, azi: float, s12: float) -> tuple[float, float]:
    b = _CTX_BUNDLE.get()
    return (_RHUMB_DISPATCH.bundle if b is None else b).dir_scalar(lat1, lon1, azi, s12)


def _ctx_dist_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    b = _CTX_BUNDLE.get()
    return (_RHUMB_DISPATCH.bundle if b is None else b).dist_scalar(lat1, lon1, lat2, lon2)


def _ctx_azi_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    b = _CTX_BUNDLE.get()
    return (_RHUMB_DISPATCH.bundle if b is None else b).azi_scalar(lat1, lon1, lat2, lon2)


def _lines_ctx_getter() -> _LinesBundle:
    return _active_bundle().lines_bundle


def _ellipsoid_ctx_getter() -> _EllipsoidBundle:
    return _active_bundle().ellipsoid_bundle


def _rhumb_intersect_ctx_getter() -> _RhumbIntersectBundle:
    return _active_bundle().rhumb_intersect_bundle


def _publish_rhumb_dispatch_locked(b: _BackendBundle, ctx_active: bool) -> None:
    """Atomically publish `_RHUMB_DISPATCH` via a single reference write (caller holds lock)."""
    global _RHUMB_DISPATCH
    global _RHUMB_INV_SCALAR_IMPL, _RHUMB_DIR_SCALAR_IMPL
    global _RHUMB_DIST_SCALAR_IMPL, _RHUMB_AZI_SCALAR_IMPL
    global _RHUMB_INV_RUST_FAST, _RHUMB_DIR_RUST_FAST
    global _RHUMB_DIST_RUST_FAST, _RHUMB_AZI_RUST_FAST
    if ctx_active:
        d = _RhumbDispatch(
            bundle=b,
            ctx_active=True,
            inv_scalar=_ctx_inv_scalar,
            dir_scalar=_ctx_dir_scalar,
            dist_scalar=_ctx_dist_scalar,
            azi_scalar=_ctx_azi_scalar,
            inv_rust_fast=None,
            dir_rust_fast=None,
            dist_rust_fast=None,
            azi_rust_fast=None,
        )
    else:
        d = _RhumbDispatch(
            bundle=b,
            ctx_active=False,
            inv_scalar=b.inv_scalar,
            dir_scalar=b.dir_scalar,
            dist_scalar=b.dist_scalar,
            azi_scalar=b.azi_scalar,
            inv_rust_fast=b.inv_rust_fast,
            dir_rust_fast=b.dir_rust_fast,
            dist_rust_fast=b.dist_rust_fast,
            azi_rust_fast=b.azi_rust_fast,
        )
    _RHUMB_DISPATCH = d
    _RHUMB_INV_SCALAR_IMPL = d.inv_scalar
    _RHUMB_DIR_SCALAR_IMPL = d.dir_scalar
    _RHUMB_DIST_SCALAR_IMPL = d.dist_scalar
    _RHUMB_AZI_SCALAR_IMPL = d.azi_scalar
    _RHUMB_INV_RUST_FAST = d.inv_rust_fast
    _RHUMB_DIR_RUST_FAST = d.dir_rust_fast
    _RHUMB_DIST_RUST_FAST = d.dist_rust_fast
    _RHUMB_AZI_RUST_FAST = d.azi_rust_fast


def _apply_global_bundle_locked(b: _BackendBundle) -> None:
    """Publish a new process-wide bundle atomically (caller holds `_BACKEND_LOCK`)."""
    global _CURRENT_BUNDLE
    if b.rust_set_default_parallel is not None:
        b.rust_set_default_parallel(b.parallel, b.parallel_threshold)
    _CURRENT_BUNDLE = b
    _set_lines_bundle(b.lines_bundle)
    _set_ellipsoid_bundle(b.ellipsoid_bundle)
    _set_rhumb_intersect_bundle(b.rhumb_intersect_bundle)
    _publish_rhumb_dispatch_locked(b, _ACTIVE_CTX_COUNT > 0)


def _ctx_enter() -> None:
    global _ACTIVE_CTX_COUNT
    with _BACKEND_LOCK:
        _ACTIVE_CTX_COUNT += 1
        if _ACTIVE_CTX_COUNT == 1:
            _publish_rhumb_dispatch_locked(_CURRENT_BUNDLE, True)
            _set_lines_context_getter(_lines_ctx_getter)
            _set_ellipsoid_context_getter(_ellipsoid_ctx_getter)
            _set_rhumb_intersect_context_getter(_rhumb_intersect_ctx_getter)


def _ctx_exit() -> None:
    global _ACTIVE_CTX_COUNT
    with _BACKEND_LOCK:
        _ACTIVE_CTX_COUNT -= 1
        if _ACTIVE_CTX_COUNT == 0:
            _publish_rhumb_dispatch_locked(_CURRENT_BUNDLE, False)
            _set_lines_context_getter(None)
            _set_ellipsoid_context_getter(None)
            _set_rhumb_intersect_context_getter(None)


def _apply_global_geod_bundle_locked(gb: _GeodesicBundle) -> None:
    """Publish a new process-wide geodesic bundle atomically (caller holds `_BACKEND_LOCK`)."""
    global _GEOD_CURRENT_BUNDLE, _GEOD_DISPATCH_STATE
    if gb.name == "rust" and _RUST_GEOD_MOD_CACHE is not None:
        setter = getattr(_RUST_GEOD_MOD_CACHE, "_set_default_geod_parallel", None)
        if setter is not None:
            setter(gb.parallel, gb.parallel_threshold)
    _GEOD_CURRENT_BUNDLE = gb
    _GEOD_DISPATCH_STATE = (gb, _GEOD_ACTIVE_CTX_COUNT > 0)
    _set_geodesic_bundle(gb)


def _geod_ctx_enter() -> None:
    global _GEOD_ACTIVE_CTX_COUNT, _GEOD_DISPATCH_STATE
    with _BACKEND_LOCK:
        _GEOD_ACTIVE_CTX_COUNT += 1
        if _GEOD_ACTIVE_CTX_COUNT == 1:
            _GEOD_DISPATCH_STATE = (_GEOD_CURRENT_BUNDLE, True)
            _set_geodesic_context_getter(_geod_ctx_getter)


def _geod_ctx_exit() -> None:
    global _GEOD_ACTIVE_CTX_COUNT, _GEOD_DISPATCH_STATE
    with _BACKEND_LOCK:
        _GEOD_ACTIVE_CTX_COUNT -= 1
        if _GEOD_ACTIVE_CTX_COUNT == 0:
            _GEOD_DISPATCH_STATE = (_GEOD_CURRENT_BUNDLE, False)
            _set_geodesic_context_getter(None)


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


@contextlib.contextmanager
def _geodesic_backend_scope(bundle: _GeodesicBundle) -> Iterator[None]:
    _geod_ctx_enter()
    try:
        token = _GEOD_CTX_BUNDLE.set(bundle)
        try:
            yield
        finally:
            _GEOD_CTX_BUNDLE.reset(token)
    finally:
        _geod_ctx_exit()


@contextlib.contextmanager
def _unified_backend_scope(r_bundle: _BackendBundle, g_bundle: _GeodesicBundle) -> Iterator[None]:
    _ctx_enter()
    try:
        _geod_ctx_enter()
        try:
            r_tok = _CTX_BUNDLE.set(r_bundle)
            try:
                g_tok = _GEOD_CTX_BUNDLE.set(g_bundle)
                try:
                    yield
                finally:
                    _GEOD_CTX_BUNDLE.reset(g_tok)
            finally:
                _CTX_BUNDLE.reset(r_tok)
        finally:
            _geod_ctx_exit()
    finally:
        _ctx_exit()


def get_rhumb_backend() -> RhumbBackend:
    """Return the active rhumb line backend (`'numpy'`, `'numba'`, or `'rust'`).

    Inside a `with rhumb_backend(...):` or `with backend(...):` scope this reports
    the scoped backend.
    """
    return _current_rhumb_bundle().name


def get_geodesic_backend() -> GeodesicBackend:
    """Return the active geodesic & fused-geometry backend (`'numpy'`, `'pyproj'`, or `'rust'`).

    Inside a `with geodesic_backend(...):` or `with backend(...):` scope this reports
    the scoped geodesic backend.

    Examples
    --------
    >>> import dromic
    >>> dromic.get_geodesic_backend() in ("numpy", "pyproj", "rust")
    True
    """
    return _current_geod_bundle().name


def get_backend() -> RhumbBackend:
    """Return the active accelerated backend (`'numpy'`, `'numba'`, or `'rust'`).

    Inside a `with backend(...):` or `with rhumb_backend(...):` scope this reports
    the scoped backend.

    Examples
    --------
    >>> import dromic
    >>> dromic.get_backend() in ("numpy", "numba", "rust")
    True
    """
    return get_rhumb_backend()


def get_numba_parallel() -> tuple[bool, int]:
    """Return the active `(enabled, threshold)` for multi-core Numba `prange` execution."""
    bundle = _current_rhumb_bundle()
    return bundle.parallel, bundle.parallel_threshold


def set_numba_parallel(enabled: bool, *, threshold: int = 2048) -> None:
    """Configure process-wide multi-core parallel execution and its element threshold.

    Active `with rhumb_backend(...):` scopes keep their own (immutable) settings.
    """
    validated = _validate_parallel_threshold(threshold, "threshold")
    if validated is None:
        raise TypeError("threshold must be an integer >= 1, got NoneType.")
    new_parallel = bool(enabled)
    new_threshold = validated
    with _BACKEND_LOCK:
        cur = _CURRENT_BUNDLE
        new_lb = cur.lines_bundle._replace(parallel=new_parallel, parallel_threshold=new_threshold)
        new_eb = cur.ellipsoid_bundle._replace(
            parallel=new_parallel, parallel_threshold=new_threshold
        )
        _apply_global_bundle_locked(
            cur._replace(
                lines_bundle=new_lb,
                ellipsoid_bundle=new_eb,
                parallel=new_parallel,
                parallel_threshold=new_threshold,
            )
        )
        _apply_global_geod_bundle_locked(
            _GEOD_CURRENT_BUNDLE._replace(parallel=new_parallel, parallel_threshold=new_threshold)
        )


def set_rhumb_backend(
    backend: RhumbBackend,
    *,
    parallel: bool | None = None,
    parallel_threshold: int | None = None,
) -> None:
    """Select the process-wide rhumb line backend (`'numpy'`, `'numba'`, or `'rust'`).

    On import, `dromic` automatically activates `'rust'` when the optional `dromic-rs`
    companion wheel is installed, and defaults to `'numpy'` otherwise (never eagerly
    importing `numba` or `pyproj`). Optional backends are imported lazily (`'numba'`
    enforces `fastmath=False`; `'rust'` dispatches runtime multi-ISA SIMD + Rayon via
    `dromic-rs`). Optional `parallel` and `parallel_threshold` configure multi-core
    dispatch for large batches. Active `with rhumb_backend(...):` / `with backend(...):`
    scopes take precedence within their own thread / asyncio task until they exit.
    """
    _validate_backend_args(backend, parallel_threshold)
    kern = _kernels_for_backend(backend)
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


def set_geodesic_backend(
    backend: GeodesicBackend,
    *,
    parallel: bool | None = None,
    parallel_threshold: int | None = None,
) -> None:
    """Select the process-wide geodesic backend (`'numpy'`, `'pyproj'`, or `'rust'`).

    On import, `dromic` automatically activates `'rust'` when the optional `dromic-rs`
    companion wheel is installed, else `'pyproj'` when `pyproj` is installed (lazily
    imported on first geodesic call), else pure-NumPy `'numpy'` with zero optional
    dependencies. Both `'rust'` and `'numpy'` execute 100% of geodesic, `GeodesicLine`,
    `Ellipsoid.geodesic_*`, polygon, geometry, and `RhumbPointTable(..., metric='geodesic')`
    operations with zero `pyproj` import.
    """
    _validate_geodesic_backend_args(backend, parallel_threshold)
    if backend == "rust":
        _rust_geodesic_template()
    elif backend == "pyproj" and not _has_pyproj():
        raise ImportError(_PYPROJ_MISSING_MSG)
    with _BACKEND_LOCK:
        cur = _GEOD_CURRENT_BUNDLE
        _apply_global_geod_bundle_locked(
            _make_geodesic_bundle(
                backend,
                cur.parallel if parallel is None else bool(parallel),
                cur.parallel_threshold if parallel_threshold is None else int(parallel_threshold),
            )
        )


def set_backend(
    backend: RhumbBackend | Literal["auto"],
    *,
    parallel: bool | None = None,
    parallel_threshold: int | None = None,
) -> None:
    """Select the process-wide backend (`'numpy'`, `'numba'`, `'rust'`, or `'auto'`).

    On import (when `DROMIC_BACKEND` is unset), `dromic` automatically activates `'rust'`
    if the optional `dromic-rs` companion wheel is installed, else `'numpy'` / `'pyproj'`
    when `pyproj` is installed, else `'numpy'` / `'numpy'` (never eagerly importing
    `numba` or `pyproj`). Set `DROMIC_BACKEND=numpy` (or call `set_backend("numpy")`)
    to force pure-Python/NumPy execution even when `dromic-rs` or `pyproj` is installed.

    Switches both rhumb and geodesic execution atomically:
    - `'rust'` activates native Rust for both rhumb and geodesic (zero `pyproj` import).
    - `'numba'` activates Numba for rhumb and `'pyproj'` (or `'numpy'` if absent) for geodesic.
    - `'numpy'` activates pure NumPy for both rhumb and geodesic (zero optional imports).
    - `'auto'` picks `'rust'` if `dromic-rs` is available, else `'numba'` -> `'numpy'` for
      rhumb and `'pyproj'` -> `'numpy'` for geodesic.

    Examples
    --------
    >>> import dromic
    >>> prev_r, prev_g = dromic.get_rhumb_backend(), dromic.get_geodesic_backend()
    >>> dromic.set_backend("numpy")
    >>> (dromic.get_backend(), dromic.get_geodesic_backend())
    ('numpy', 'numpy')
    >>> dromic.set_rhumb_backend(prev_r)
    >>> dromic.set_geodesic_backend(prev_g)
    """
    _validate_parallel_threshold(parallel_threshold)
    r_name, r_kern, g_name = _resolve_unified_backend(backend)
    with _BACKEND_LOCK:
        cur_r = _CURRENT_BUNDLE
        cur_g = _GEOD_CURRENT_BUNDLE
        r_par = cur_r.parallel if parallel is None else bool(parallel)
        r_thr = cur_r.parallel_threshold if parallel_threshold is None else int(parallel_threshold)
        g_par = cur_g.parallel if parallel is None else bool(parallel)
        g_thr = cur_g.parallel_threshold if parallel_threshold is None else int(parallel_threshold)
        _apply_global_bundle_locked(_make_bundle(r_name, r_kern, r_par, r_thr))
        _apply_global_geod_bundle_locked(_make_geodesic_bundle(g_name, g_par, g_thr))


def rhumb_backend(
    backend: RhumbBackend,
    *,
    parallel: bool | None = None,
    parallel_threshold: int | None = None,
) -> AbstractContextManager[None]:
    """Temporarily select a rhumb backend for the current thread / asyncio task.

    Example::

        with dromic.rhumb_backend("rust", parallel=False):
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
    kern = _kernels_for_backend(backend)
    base = _current_rhumb_bundle()
    bundle = _make_bundle(
        backend,
        kern,
        base.parallel if parallel is None else bool(parallel),
        base.parallel_threshold if parallel_threshold is None else int(parallel_threshold),
    )
    return _rhumb_backend_scope(bundle)


def geodesic_backend(
    backend: GeodesicBackend,
    *,
    parallel: bool | None = None,
    parallel_threshold: int | None = None,
) -> AbstractContextManager[None]:
    """Temporarily select a geodesic backend (`'numpy'`, `'pyproj'`, or `'rust'`) for this scope.

    Scopes are isolated per `contextvars` context (threads, asyncio tasks), nest cleanly,
    and are restored on exceptions.

    Examples
    --------
    >>> import dromic
    >>> with dromic.geodesic_backend("numpy"):
    ...     dromic.get_geodesic_backend()
    'numpy'
    """
    _validate_geodesic_backend_args(backend, parallel_threshold)
    base = _current_geod_bundle()
    gb = _make_geodesic_bundle(
        backend,
        base.parallel if parallel is None else bool(parallel),
        base.parallel_threshold if parallel_threshold is None else int(parallel_threshold),
    )
    return _geodesic_backend_scope(gb)


def backend(
    backend: RhumbBackend | Literal["auto"],
    *,
    parallel: bool | None = None,
    parallel_threshold: int | None = None,
) -> AbstractContextManager[None]:
    """Temporarily select both rhumb & geodesic backends for the current thread / asyncio task.

    Accepts `'numpy'`, `'numba'`, `'rust'`, or `'auto'`. Scopes are isolated per
    `contextvars` context (threads, asyncio tasks), nest cleanly, and restore on exceptions.

    Examples
    --------
    >>> import dromic
    >>> with dromic.backend("numpy"):
    ...     (dromic.get_backend(), dromic.get_geodesic_backend())
    ('numpy', 'numpy')
    """
    _validate_parallel_threshold(parallel_threshold)
    r_name, r_kern, g_name = _resolve_unified_backend(backend)
    base_r = _current_rhumb_bundle()
    base_g = _current_geod_bundle()
    r_bundle = _make_bundle(
        r_name,
        r_kern,
        base_r.parallel if parallel is None else bool(parallel),
        base_r.parallel_threshold if parallel_threshold is None else int(parallel_threshold),
    )
    g_bundle = _make_geodesic_bundle(
        g_name,
        base_g.parallel if parallel is None else bool(parallel),
        base_g.parallel_threshold if parallel_threshold is None else int(parallel_threshold),
    )
    return _unified_backend_scope(r_bundle, g_bundle)


def _promote(x: Any) -> NDArray[Any]:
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


def _is_tiny_matched_1d(
    a: NDArray[Any],
    b: NDArray[Any],
    c: NDArray[Any],
    d: NDArray[Any],
    limit: int = _TINY_1D_THRESHOLD,
) -> bool:
    return (
        a.ndim == 1
        and b.ndim == 1
        and c.ndim == 1
        and d.ndim == 1
        and a.shape == b.shape == c.shape == d.shape
        and 1 <= a.shape[0] <= limit
        and a.flags.c_contiguous
        and b.flags.c_contiguous
        and c.flags.c_contiguous
        and d.flags.c_contiguous
        and a.flags.aligned
        and b.flags.aligned
        and c.flags.aligned
        and d.flags.aligned
        and a.dtype.isnative
        and b.dtype.isnative
        and c.dtype.isnative
        and d.dtype.isnative
    )


def _is_tiny_fan(s1: NDArray[Any], s2: NDArray[Any], v1: NDArray[Any], v2: NDArray[Any]) -> bool:
    """True when `(s1, s2)` are 0-D and `(v1, v2)` are matched tiny aligned C-contiguous 1-D."""
    return (
        s1.ndim == 0
        and s2.ndim == 0
        and v1.ndim == 1
        and v2.ndim == 1
        and v1.shape == v2.shape
        and 1 <= v1.shape[0] <= _TINY_1_TO_K_THRESHOLD
        and v1.flags.c_contiguous
        and v2.flags.c_contiguous
        and v1.flags.aligned
        and v2.flags.aligned
        and v1.dtype.isnative
        and v2.dtype.isnative
    )


def rhumb_inverse_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> tuple[float, float]:
    """Solve a single WGS84 inverse rhumb leg with zero array/broadcast overhead.

    Dispatches to the pure-Python `math` kernel in `'numpy'` mode, the direct
    `@numba.njit(fastmath=False)` scalar kernel in `'numba'` mode, or the
    `METH_FASTCALL` Rust kernel in `'rust'` mode, returning native Python
    `float`s `(azi, s12)`.
    """
    if type(lat1) is float and type(lon1) is float and type(lat2) is float and type(lon2) is float:
        return _RHUMB_DISPATCH.inv_scalar(lat1, lon1, lat2, lon2)
    return _RHUMB_DISPATCH.inv_scalar(float(lat1), float(lon1), float(lat2), float(lon2))


def rhumb_direct_scalar(lat1: float, lon1: float, azi: float, s12: float) -> tuple[float, float]:
    """Solve a single WGS84 direct rhumb leg with zero array/broadcast overhead.

    Dispatches to the pure-Python `math` kernel in `'numpy'` mode, the direct
    `@numba.njit(fastmath=False)` scalar kernel in `'numba'` mode, or the
    `METH_FASTCALL` Rust kernel in `'rust'` mode, returning native Python
    `float`s `(lat2, lon2)`.
    """
    if type(lat1) is float and type(lon1) is float and type(azi) is float and type(s12) is float:
        return _RHUMB_DISPATCH.dir_scalar(lat1, lon1, azi, s12)
    return _RHUMB_DISPATCH.dir_scalar(float(lat1), float(lon1), float(azi), float(s12))


def rhumb_distance_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Solve a single WGS84 inverse rhumb distance `s12` (meters) as a native float.

    Skips the azimuth (`atan2d`/`wrap360`) and, on meridional/polar legs, the
    isometric-latitude series.
    """
    if type(lat1) is float and type(lon1) is float and type(lat2) is float and type(lon2) is float:
        return _RHUMB_DISPATCH.dist_scalar(lat1, lon1, lat2, lon2)
    return _RHUMB_DISPATCH.dist_scalar(float(lat1), float(lon1), float(lat2), float(lon2))


def rhumb_azimuth_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Solve a single WGS84 inverse rhumb azimuth (degrees in `[0, 360)`) as a native float.

    Skips the rectifying-latitude series and distance computation.
    """
    if type(lat1) is float and type(lon1) is float and type(lat2) is float and type(lon2) is float:
        return _RHUMB_DISPATCH.azi_scalar(lat1, lon1, lat2, lon2)
    return _RHUMB_DISPATCH.azi_scalar(float(lat1), float(lon1), float(lat2), float(lon2))


@overload
def rhumb_inverse(
    lat1: ScalarInput,
    lon1: ScalarInput,
    lat2: ScalarInput,
    lon2: ScalarInput,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[float, float]: ...


@overload
def rhumb_inverse(
    lat1: ArrayInput,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def rhumb_inverse(
    lat1: ArrayLike,
    lon1: ArrayInput,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def rhumb_inverse(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayInput,
    lon2: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def rhumb_inverse(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayInput,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def rhumb_inverse(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[float, float] | tuple[FloatArray, FloatArray]: ...


def rhumb_inverse(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> Any:
    """Solve the WGS84 inverse rhumb line (loxodrome) problem.

    Parameters
    ----------
    lat1, lon1 : float or array_like
        Start point latitude and longitude in degrees (NumPy arrays, PyTorch
        tensors, and arrays with `__array_namespace__` such as those of JAX).
    lat2, lon2 : float or array_like
        End point latitude and longitude in degrees.
    out : tuple of 2 ndarray of float64, optional
        Preallocated C-contiguous writeable `(azi, s12)` buffers of the broadcast shape,
        filled in-place and returned (NumPy array inputs only).
    threads : int, optional
        Optional worker thread count override (`>= 1`). In `'numpy'` mode dispatches
        chunks across threads above the configured threshold (`set_rhumb_threads`); in
        `'numba'` mode `threads=1` forces serial execution and `threads > 1` enables `prange`.

    Returns
    -------
    azi, s12 : float or ndarray of float64
        Constant rhumb azimuth in degrees clockwise from true North in `[0, 360)`
        and rhumb distance `s12` in meters. Scalar/0-D inputs return native Python
        `float`s; array inputs return `float64` `ndarray`s (or same-backend Array API tensors).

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
        if threads is not None:
            _check_rhumb_threads(threads)
        return _RHUMB_DISPATCH.inv_scalar(lat1, lon1, lat2, lon2)

    # Tier 1b: global Rust zero-overhead 4-arg METH_FASTCALL ndarray fast path (including 0-D)
    if (
        out is None
        and threads is None
        and type(lat1) is _NDARRAY
        and type(lon1) is _NDARRAY
        and type(lat2) is _NDARRAY
        and type(lon2) is _NDARRAY
        and (rust_fast0 := _RHUMB_DISPATCH.inv_rust_fast) is not None
    ):
        return rust_fast0(lat1, lon1, lat2, lon2)

    threads_i: int | None = None
    if threads is not None:
        _check_rhumb_threads(threads)
        threads_i = int(threads)

    # Fast matched ndarray dispatch (excludes MaskedArray & foreign XP)
    if (
        type(lat1) is _NDARRAY
        and type(lon1) is _NDARRAY
        and type(lat2) is _NDARRAY
        and type(lon2) is _NDARRAY
    ):
        bundle_1d = _current_rhumb_bundle()
        rust_fast = bundle_1d.inv_rust
        if rust_fast is not None:
            if lat1.ndim != 0 or lon1.ndim != 0 or lat2.ndim != 0 or lon2.ndim != 0:
                return rust_fast(
                    lat1,
                    lon1,
                    lat2,
                    lon2,
                    out,
                    threads_i,
                    bundle_1d.parallel,
                    bundle_1d.parallel_threshold,
                )
        elif (
            bundle_1d.inv_1d_serial is not None
            and lat1.ndim == 1
            and lat1.shape == lon1.shape == lat2.shape == lon2.shape
            and lat1.dtype == _F64_DTYPE
            and lon1.dtype == _F64_DTYPE
            and lat2.dtype == _F64_DTYPE
            and lon2.dtype == _F64_DTYPE
            and lat1.flags.c_contiguous
            and lon1.flags.c_contiguous
            and lat2.flags.c_contiguous
            and lon2.flags.c_contiguous
            and lat1.flags.aligned
            and lon1.flags.aligned
            and lat2.flags.aligned
            and lon2.flags.aligned
        ):
            n1 = lat1.shape[0]
            use_par1 = (bundle_1d.parallel if threads_i is None else (threads_i > 1)) and (
                n1 >= bundle_1d.parallel_threshold
            )
            if n1 > 0 and not use_par1:
                if out is None:
                    return bundle_1d.inv_1d_serial(lat1, lon1, lat2, lon2)
                if (
                    isinstance(out, tuple)
                    and len(out) == 2
                    and type(out[0]) is _NDARRAY
                    and type(out[1]) is _NDARRAY
                    and out[0].shape == lat1.shape
                    and out[1].shape == lat1.shape
                    and out[0].dtype == _F64_DTYPE
                    and out[1].dtype == _F64_DTYPE
                    and out[0].flags.c_contiguous
                    and out[1].flags.c_contiguous
                    and out[0].flags.aligned
                    and out[1].flags.aligned
                    and out[0].flags.writeable
                    and out[1].flags.writeable
                ):
                    o0, o1 = out
                    if (
                        o0 is not o1
                        and o0.base is None
                        and o1.base is None
                        and lat1.base is None
                        and lon1.base is None
                        and lat2.base is None
                        and lon2.base is None
                        and o0 is not lat1
                        and o0 is not lon1
                        and o0 is not lat2
                        and o0 is not lon2
                        and o1 is not lat1
                        and o1 is not lon1
                        and o1 is not lat2
                        and o1 is not lon2
                    ):
                        bundle_1d.inv_loop(lat1, lon1, lat2, lon2, o0, o1)
                        return o0, o1

    # Tier 2: numeric scalars (int, np.floating, np.integer) unboxed to native float
    if (
        isinstance(lat1, _SCALAR_TYPES)
        and isinstance(lon1, _SCALAR_TYPES)
        and isinstance(lat2, _SCALAR_TYPES)
        and isinstance(lon2, _SCALAR_TYPES)
    ):
        if out is not None:
            raise ValueError(_SCALAR_OUT_MSG)
        return _RHUMB_DISPATCH.inv_scalar(float(lat1), float(lon1), float(lat2), float(lon2))

    # Arrays of other libraries (PyTorch, JAX, array-api-strict)
    if _is_foreign(lat1) or _is_foreign(lon1) or _is_foreign(lat2) or _is_foreign(lon2):
        if out is not None:
            raise ValueError("out= is only supported for NumPy ndarray inputs.")
        if threads is not None:
            raise ValueError("threads= is only supported for NumPy ndarray inputs.")
        return _run(rhumb_inverse, rhumb_inverse_array_api, lat1, lon1, lat2, lon2)

    # Promote without pre-broadcasting (and keep float32 zero-copy) so shapes remain hoistable
    la1 = _promote(lat1)
    lo1 = _promote(lon1)
    la2 = _promote(lat2)
    lo2 = _promote(lon2)

    # Tier 3: all 0-D ndarrays (or mixed scalar + 0-D ndarray)
    if la1.ndim == 0 and lo1.ndim == 0 and la2.ndim == 0 and lo2.ndim == 0:
        if out is not None:
            raise ValueError(_SCALAR_OUT_MSG)
        return _RHUMB_DISPATCH.inv_scalar(
            float(la1.item()), float(lo1.item()), float(la2.item()), float(lo2.item())
        )

    bundle = _current_rhumb_bundle()
    if bundle.inv_rust is not None:
        return bundle.inv_rust(
            la1,
            lo1,
            la2,
            lo2,
            out,
            threads_i,
            bundle.parallel,
            bundle.parallel_threshold,
        )
    if bundle.inv_numba is not None:
        use_par = bundle.parallel if threads_i is None else (threads_i > 1)
        return bundle.inv_numba(
            la1,
            lo1,
            la2,
            lo2,
            out=out,
            parallel=use_par,
            parallel_threshold=bundle.parallel_threshold,
        )
    if out is not None:
        return rhumb_inverse_numpy(la1, lo1, la2, lo2, out=out, threads=threads)
    if _is_tiny_matched_1d(la1, lo1, la2, lo2):
        return rhumb_inverse_tiny_1d(la1, lo1, la2, lo2)
    if _is_tiny_fan(la1, lo1, la2, lo2):
        return rhumb_inverse_tiny_1_to_k(float(la1.item()), float(lo1.item()), la2, lo2)
    if _is_tiny_fan(la2, lo2, la1, lo1):
        return rhumb_inverse_tiny_k_to_1(la1, lo1, float(la2.item()), float(lo2.item()))
    return rhumb_inverse_numpy(la1, lo1, la2, lo2, threads=threads)


@overload
def rhumb_direct(
    lat1: ScalarInput,
    lon1: ScalarInput,
    azi: ScalarInput,
    s12: ScalarInput,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[float, float]: ...


@overload
def rhumb_direct(
    lat1: ArrayInput,
    lon1: ArrayLike,
    azi: ArrayLike,
    s12: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def rhumb_direct(
    lat1: ArrayLike,
    lon1: ArrayInput,
    azi: ArrayLike,
    s12: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def rhumb_direct(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi: ArrayInput,
    s12: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def rhumb_direct(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi: ArrayLike,
    s12: ArrayInput,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def rhumb_direct(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi: ArrayLike,
    s12: ArrayLike,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[float, float] | tuple[FloatArray, FloatArray]: ...


def rhumb_direct(
    lat1: Any,
    lon1: Any,
    azi: Any,
    s12: Any,
    *,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> Any:
    """Solve the WGS84 direct rhumb line (loxodrome) problem.

    Parameters
    ----------
    lat1, lon1 : float or array_like
        Start point latitude and longitude in degrees (NumPy arrays, PyTorch
        tensors, and arrays with `__array_namespace__` such as those of JAX).
    azi : float or array_like
        Constant rhumb azimuth in degrees clockwise from true North.
    s12 : float or array_like
        Signed rhumb distance in meters.
    out : tuple of 2 ndarray of float64, optional
        Preallocated C-contiguous writeable `(lat2, lon2)` buffers of the broadcast
        shape, filled in-place and returned (NumPy array inputs only).
    threads : int, optional
        Optional worker thread count override (`>= 1`).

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
        if threads is not None:
            _check_rhumb_threads(threads)
        return _RHUMB_DISPATCH.dir_scalar(lat1, lon1, azi, s12)

    # Tier 1b: global Rust zero-overhead 4-arg METH_FASTCALL ndarray fast path (including 0-D)
    if (
        out is None
        and threads is None
        and type(lat1) is _NDARRAY
        and type(lon1) is _NDARRAY
        and type(azi) is _NDARRAY
        and type(s12) is _NDARRAY
        and (rust_fast0 := _RHUMB_DISPATCH.dir_rust_fast) is not None
    ):
        return rust_fast0(lat1, lon1, azi, s12)

    threads_i: int | None = None
    if threads is not None:
        _check_rhumb_threads(threads)
        threads_i = int(threads)

    # Fast matched ndarray dispatch (excludes MaskedArray & foreign XP)
    if (
        type(lat1) is _NDARRAY
        and type(lon1) is _NDARRAY
        and type(azi) is _NDARRAY
        and type(s12) is _NDARRAY
    ):
        bundle_1d = _current_rhumb_bundle()
        rust_fast = bundle_1d.dir_rust
        if rust_fast is not None:
            if lat1.ndim != 0 or lon1.ndim != 0 or azi.ndim != 0 or s12.ndim != 0:
                return rust_fast(
                    lat1,
                    lon1,
                    azi,
                    s12,
                    out,
                    threads_i,
                    bundle_1d.parallel,
                    bundle_1d.parallel_threshold,
                )
        elif (
            bundle_1d.dir_1d_serial is not None
            and lat1.ndim == 1
            and lat1.shape == lon1.shape == azi.shape == s12.shape
            and lat1.dtype == _F64_DTYPE
            and lon1.dtype == _F64_DTYPE
            and azi.dtype == _F64_DTYPE
            and s12.dtype == _F64_DTYPE
            and lat1.flags.c_contiguous
            and lon1.flags.c_contiguous
            and azi.flags.c_contiguous
            and s12.flags.c_contiguous
            and lat1.flags.aligned
            and lon1.flags.aligned
            and azi.flags.aligned
            and s12.flags.aligned
        ):
            n1 = lat1.shape[0]
            use_par1 = (bundle_1d.parallel if threads_i is None else (threads_i > 1)) and (
                n1 >= bundle_1d.parallel_threshold
            )
            if n1 > 0 and not use_par1:
                if out is None:
                    return bundle_1d.dir_1d_serial(lat1, lon1, azi, s12)
                if (
                    isinstance(out, tuple)
                    and len(out) == 2
                    and type(out[0]) is _NDARRAY
                    and type(out[1]) is _NDARRAY
                    and out[0].shape == lat1.shape
                    and out[1].shape == lat1.shape
                    and out[0].dtype == _F64_DTYPE
                    and out[1].dtype == _F64_DTYPE
                    and out[0].flags.c_contiguous
                    and out[1].flags.c_contiguous
                    and out[0].flags.aligned
                    and out[1].flags.aligned
                    and out[0].flags.writeable
                    and out[1].flags.writeable
                ):
                    o0, o1 = out
                    if (
                        o0 is not o1
                        and o0.base is None
                        and o1.base is None
                        and lat1.base is None
                        and lon1.base is None
                        and azi.base is None
                        and s12.base is None
                        and o0 is not lat1
                        and o0 is not lon1
                        and o0 is not azi
                        and o0 is not s12
                        and o1 is not lat1
                        and o1 is not lon1
                        and o1 is not azi
                        and o1 is not s12
                    ):
                        bundle_1d.dir_loop(lat1, lon1, azi, s12, o0, o1)
                        return o0, o1

    # Tier 2: numeric scalars (int, np.floating, np.integer) unboxed to native float
    if (
        isinstance(lat1, _SCALAR_TYPES)
        and isinstance(lon1, _SCALAR_TYPES)
        and isinstance(azi, _SCALAR_TYPES)
        and isinstance(s12, _SCALAR_TYPES)
    ):
        if out is not None:
            raise ValueError(_SCALAR_OUT_MSG)
        return _RHUMB_DISPATCH.dir_scalar(float(lat1), float(lon1), float(azi), float(s12))

    # Zero-dependency Python Array API dispatch
    if _is_foreign(lat1) or _is_foreign(lon1) or _is_foreign(azi) or _is_foreign(s12):
        if out is not None:
            raise ValueError("out= is only supported for NumPy ndarray inputs.")
        if threads is not None:
            raise ValueError("threads= is only supported for NumPy ndarray inputs.")
        return _run(rhumb_direct, rhumb_direct_array_api, lat1, lon1, azi, s12)

    # Promote without pre-broadcasting (and keep float32 zero-copy) so shapes remain hoistable
    la1 = _promote(lat1)
    lo1 = _promote(lon1)
    az = _promote(azi)
    dist = _promote(s12)

    # Tier 3: all 0-D ndarrays (or mixed scalar + 0-D ndarray)
    if la1.ndim == 0 and lo1.ndim == 0 and az.ndim == 0 and dist.ndim == 0:
        if out is not None:
            raise ValueError(_SCALAR_OUT_MSG)
        return _RHUMB_DISPATCH.dir_scalar(
            float(la1.item()), float(lo1.item()), float(az.item()), float(dist.item())
        )

    bundle = _current_rhumb_bundle()
    if bundle.dir_rust is not None:
        return bundle.dir_rust(
            la1,
            lo1,
            az,
            dist,
            out,
            threads_i,
            bundle.parallel,
            bundle.parallel_threshold,
        )
    if bundle.dir_numba is not None:
        use_par = bundle.parallel if threads_i is None else (threads_i > 1)
        return bundle.dir_numba(
            la1,
            lo1,
            az,
            dist,
            out=out,
            parallel=use_par,
            parallel_threshold=bundle.parallel_threshold,
        )
    if out is not None:
        return rhumb_direct_numpy(la1, lo1, az, dist, out=out, threads=threads)
    if _is_tiny_matched_1d(la1, lo1, az, dist, _TINY_1D_DIRECT_THRESHOLD):
        return rhumb_direct_tiny_1d(la1, lo1, az, dist)

    if la1.ndim == 0 and lo1.ndim == 0:
        if _is_tiny_fan(la1, lo1, az, dist):
            return rhumb_direct_tiny_1_to_k(float(la1.item()), float(lo1.item()), az, dist)
        if (
            az.ndim == 0
            and dist.ndim == 1
            and 1 <= dist.shape[0] <= _TINY_1_TO_K_THRESHOLD
            and dist.flags.c_contiguous
            and dist.flags.aligned
            and dist.dtype.isnative
        ):
            return rhumb_direct_tiny_1_to_k(
                float(la1.item()), float(lo1.item()), float(az.item()), dist
            )
        if (
            az.ndim == 1
            and dist.ndim == 0
            and 1 <= az.shape[0] <= _TINY_1_TO_K_THRESHOLD
            and az.flags.c_contiguous
            and az.flags.aligned
            and az.dtype.isnative
        ):
            return rhumb_direct_tiny_1_to_k(
                float(la1.item()), float(lo1.item()), az, float(dist.item())
            )

    return rhumb_direct_numpy(la1, lo1, az, dist, threads=threads)


@overload
def rhumb_distance(
    lat1: ScalarInput,
    lon1: ScalarInput,
    lat2: ScalarInput,
    lon2: ScalarInput,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> float: ...


@overload
def rhumb_distance(
    lat1: ArrayInput,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray: ...


@overload
def rhumb_distance(
    lat1: ArrayLike,
    lon1: ArrayInput,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray: ...


@overload
def rhumb_distance(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayInput,
    lon2: ArrayLike,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray: ...


@overload
def rhumb_distance(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayInput,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray: ...


@overload
def rhumb_distance(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> float | FloatArray: ...


def rhumb_distance(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> Any:
    """Solve the WGS84 inverse rhumb problem returning only the distance `s12` (meters).

    Skips the azimuth and halves output memory versus `rhumb_inverse`. Accepts the same
    broadcasting inputs (and Array API tensors) as `rhumb_inverse`; `out` (NumPy array inputs
    only) must be a C-contiguous writeable float64 array of the broadcast shape.

    Examples
    --------
    >>> import dromic
    >>> round(dromic.rhumb_distance(0.0, 0.0, 0.0, 1.0), 2)
    111319.49
    """
    if type(lat1) is float and type(lon1) is float and type(lat2) is float and type(lon2) is float:
        if out is not None:
            raise ValueError(_SCALAR_OUT_MSG)
        if threads is not None:
            _check_rhumb_threads(threads)
        return _RHUMB_DISPATCH.dist_scalar(lat1, lon1, lat2, lon2)

    if (
        out is None
        and threads is None
        and type(lat1) is _NDARRAY
        and type(lon1) is _NDARRAY
        and type(lat2) is _NDARRAY
        and type(lon2) is _NDARRAY
        and (rust_fast0 := _RHUMB_DISPATCH.dist_rust_fast) is not None
    ):
        return rust_fast0(lat1, lon1, lat2, lon2)
    threads_i: int | None = None
    if threads is not None:
        _check_rhumb_threads(threads)
        threads_i = int(threads)

    # Fast matched ndarray dispatch (excludes MaskedArray & foreign XP)
    if (
        type(lat1) is _NDARRAY
        and type(lon1) is _NDARRAY
        and type(lat2) is _NDARRAY
        and type(lon2) is _NDARRAY
    ):
        bundle_1d = _current_rhumb_bundle()
        rust_fast = bundle_1d.dist_rust
        if rust_fast is not None:
            if lat1.ndim != 0 or lon1.ndim != 0 or lat2.ndim != 0 or lon2.ndim != 0:
                return rust_fast(
                    lat1,
                    lon1,
                    lat2,
                    lon2,
                    out,
                    threads_i,
                    bundle_1d.parallel,
                    bundle_1d.parallel_threshold,
                )
        elif (
            bundle_1d.dist_1d_serial is not None
            and lat1.ndim == 1
            and lat1.shape == lon1.shape == lat2.shape == lon2.shape
            and lat1.dtype == _F64_DTYPE
            and lon1.dtype == _F64_DTYPE
            and lat2.dtype == _F64_DTYPE
            and lon2.dtype == _F64_DTYPE
            and lat1.flags.c_contiguous
            and lon1.flags.c_contiguous
            and lat2.flags.c_contiguous
            and lon2.flags.c_contiguous
            and lat1.flags.aligned
            and lon1.flags.aligned
            and lat2.flags.aligned
            and lon2.flags.aligned
        ):
            n1 = lat1.shape[0]
            use_par1 = (bundle_1d.parallel if threads_i is None else (threads_i > 1)) and (
                n1 >= bundle_1d.parallel_threshold
            )
            if n1 > 0 and not use_par1:
                if out is None:
                    return bundle_1d.dist_1d_serial(lat1, lon1, lat2, lon2)
                if (
                    type(out) is _NDARRAY
                    and out.shape == lat1.shape
                    and out.dtype == _F64_DTYPE
                    and out.flags.c_contiguous
                    and out.flags.aligned
                    and out.flags.writeable
                    and out.base is None
                    and lat1.base is None
                    and lon1.base is None
                    and lat2.base is None
                    and lon2.base is None
                    and out is not lat1
                    and out is not lon1
                    and out is not lat2
                    and out is not lon2
                ):
                    bundle_1d.dist_loop(lat1, lon1, lat2, lon2, out)
                    return out

    if (
        isinstance(lat1, _SCALAR_TYPES)
        and isinstance(lon1, _SCALAR_TYPES)
        and isinstance(lat2, _SCALAR_TYPES)
        and isinstance(lon2, _SCALAR_TYPES)
    ):
        if out is not None:
            raise ValueError(_SCALAR_OUT_MSG)
        return _RHUMB_DISPATCH.dist_scalar(float(lat1), float(lon1), float(lat2), float(lon2))

    if _is_foreign(lat1) or _is_foreign(lon1) or _is_foreign(lat2) or _is_foreign(lon2):
        if out is not None:
            raise ValueError("out= is only supported for NumPy ndarray inputs.")
        if threads is not None:
            raise ValueError("threads= is only supported for NumPy ndarray inputs.")
        return _run(rhumb_distance, rhumb_distance_array_api, lat1, lon1, lat2, lon2)

    la1 = _promote(lat1)
    lo1 = _promote(lon1)
    la2 = _promote(lat2)
    lo2 = _promote(lon2)
    if la1.ndim == 0 and lo1.ndim == 0 and la2.ndim == 0 and lo2.ndim == 0:
        if out is not None:
            raise ValueError(_SCALAR_OUT_MSG)
        return _RHUMB_DISPATCH.dist_scalar(
            float(la1.item()), float(lo1.item()), float(la2.item()), float(lo2.item())
        )

    bundle = _current_rhumb_bundle()
    if bundle.dist_rust is not None:
        return bundle.dist_rust(
            la1,
            lo1,
            la2,
            lo2,
            out,
            threads_i,
            bundle.parallel,
            bundle.parallel_threshold,
        )
    if bundle.dist_numba is not None:
        use_par = bundle.parallel if threads_i is None else (threads_i > 1)
        return bundle.dist_numba(
            la1,
            lo1,
            la2,
            lo2,
            out=out,
            parallel=use_par,
            parallel_threshold=bundle.parallel_threshold,
        )
    if out is None:
        if _is_tiny_matched_1d(la1, lo1, la2, lo2):
            return rhumb_distance_tiny_1d(la1, lo1, la2, lo2)
        if _is_tiny_fan(la1, lo1, la2, lo2):
            return rhumb_inverse_tiny_1_to_k(float(la1.item()), float(lo1.item()), la2, lo2)[1]
        if _is_tiny_fan(la2, lo2, la1, lo1):
            return rhumb_inverse_tiny_k_to_1(la1, lo1, float(la2.item()), float(lo2.item()))[1]
    return rhumb_distance_numpy(la1, lo1, la2, lo2, out=out, threads=threads)


@overload
def rhumb_azimuth(
    lat1: ScalarInput,
    lon1: ScalarInput,
    lat2: ScalarInput,
    lon2: ScalarInput,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> float: ...


@overload
def rhumb_azimuth(
    lat1: ArrayInput,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray: ...


@overload
def rhumb_azimuth(
    lat1: ArrayLike,
    lon1: ArrayInput,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray: ...


@overload
def rhumb_azimuth(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayInput,
    lon2: ArrayLike,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray: ...


@overload
def rhumb_azimuth(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayInput,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray: ...


@overload
def rhumb_azimuth(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> float | FloatArray: ...


def rhumb_azimuth(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
    *,
    out: FloatArray | None = None,
    threads: int | None = None,
) -> Any:
    """Solve the WGS84 inverse rhumb problem returning only the azimuth (degrees, `[0, 360)`).

    Skips the rectifying-latitude series and distance. Accepts the same broadcasting
    inputs (and Array API tensors) as `rhumb_inverse`; `out` (NumPy array inputs only)
    must be a C-contiguous writeable float64 array of the broadcast shape.

    Examples
    --------
    >>> import dromic
    >>> round(dromic.rhumb_azimuth(0.0, 0.0, 1.0, 0.0), 6)
    0.0
    """
    if type(lat1) is float and type(lon1) is float and type(lat2) is float and type(lon2) is float:
        if out is not None:
            raise ValueError(_SCALAR_OUT_MSG)
        if threads is not None:
            _check_rhumb_threads(threads)
        return _RHUMB_DISPATCH.azi_scalar(lat1, lon1, lat2, lon2)

    if (
        out is None
        and threads is None
        and type(lat1) is _NDARRAY
        and type(lon1) is _NDARRAY
        and type(lat2) is _NDARRAY
        and type(lon2) is _NDARRAY
        and (rust_fast0 := _RHUMB_DISPATCH.azi_rust_fast) is not None
    ):
        return rust_fast0(lat1, lon1, lat2, lon2)
    threads_i: int | None = None
    if threads is not None:
        _check_rhumb_threads(threads)
        threads_i = int(threads)

    # Fast matched ndarray dispatch (excludes MaskedArray & foreign XP)
    if (
        type(lat1) is _NDARRAY
        and type(lon1) is _NDARRAY
        and type(lat2) is _NDARRAY
        and type(lon2) is _NDARRAY
    ):
        bundle_1d = _current_rhumb_bundle()
        rust_fast = bundle_1d.azi_rust
        if rust_fast is not None:
            if lat1.ndim != 0 or lon1.ndim != 0 or lat2.ndim != 0 or lon2.ndim != 0:
                return rust_fast(
                    lat1,
                    lon1,
                    lat2,
                    lon2,
                    out,
                    threads_i,
                    bundle_1d.parallel,
                    bundle_1d.parallel_threshold,
                )
        elif (
            bundle_1d.azi_1d_serial is not None
            and lat1.ndim == 1
            and lat1.shape == lon1.shape == lat2.shape == lon2.shape
            and lat1.dtype == _F64_DTYPE
            and lon1.dtype == _F64_DTYPE
            and lat2.dtype == _F64_DTYPE
            and lon2.dtype == _F64_DTYPE
            and lat1.flags.c_contiguous
            and lon1.flags.c_contiguous
            and lat2.flags.c_contiguous
            and lon2.flags.c_contiguous
            and lat1.flags.aligned
            and lon1.flags.aligned
            and lat2.flags.aligned
            and lon2.flags.aligned
        ):
            n1 = lat1.shape[0]
            use_par1 = (bundle_1d.parallel if threads_i is None else (threads_i > 1)) and (
                n1 >= bundle_1d.parallel_threshold
            )
            if n1 > 0 and not use_par1:
                if out is None:
                    return bundle_1d.azi_1d_serial(lat1, lon1, lat2, lon2)
                if (
                    type(out) is _NDARRAY
                    and out.shape == lat1.shape
                    and out.dtype == _F64_DTYPE
                    and out.flags.c_contiguous
                    and out.flags.aligned
                    and out.flags.writeable
                    and out.base is None
                    and lat1.base is None
                    and lon1.base is None
                    and lat2.base is None
                    and lon2.base is None
                    and out is not lat1
                    and out is not lon1
                    and out is not lat2
                    and out is not lon2
                ):
                    bundle_1d.azi_loop(lat1, lon1, lat2, lon2, out)
                    return out

    if (
        isinstance(lat1, _SCALAR_TYPES)
        and isinstance(lon1, _SCALAR_TYPES)
        and isinstance(lat2, _SCALAR_TYPES)
        and isinstance(lon2, _SCALAR_TYPES)
    ):
        if out is not None:
            raise ValueError(_SCALAR_OUT_MSG)
        return _RHUMB_DISPATCH.azi_scalar(float(lat1), float(lon1), float(lat2), float(lon2))

    if _is_foreign(lat1) or _is_foreign(lon1) or _is_foreign(lat2) or _is_foreign(lon2):
        if out is not None:
            raise ValueError("out= is only supported for NumPy ndarray inputs.")
        if threads is not None:
            raise ValueError("threads= is only supported for NumPy ndarray inputs.")
        return _run(rhumb_azimuth, rhumb_azimuth_array_api, lat1, lon1, lat2, lon2)

    la1 = _promote(lat1)
    lo1 = _promote(lon1)
    la2 = _promote(lat2)
    lo2 = _promote(lon2)
    if la1.ndim == 0 and lo1.ndim == 0 and la2.ndim == 0 and lo2.ndim == 0:
        if out is not None:
            raise ValueError(_SCALAR_OUT_MSG)
        return _RHUMB_DISPATCH.azi_scalar(
            float(la1.item()), float(lo1.item()), float(la2.item()), float(lo2.item())
        )

    bundle = _current_rhumb_bundle()
    if bundle.azi_rust is not None:
        return bundle.azi_rust(
            la1,
            lo1,
            la2,
            lo2,
            out,
            threads_i,
            bundle.parallel,
            bundle.parallel_threshold,
        )
    if bundle.azi_numba is not None:
        use_par = bundle.parallel if threads_i is None else (threads_i > 1)
        return bundle.azi_numba(
            la1,
            lo1,
            la2,
            lo2,
            out=out,
            parallel=use_par,
            parallel_threshold=bundle.parallel_threshold,
        )
    if out is None:
        if _is_tiny_matched_1d(la1, lo1, la2, lo2):
            return rhumb_azimuth_tiny_1d(la1, lo1, la2, lo2)
        if _is_tiny_fan(la1, lo1, la2, lo2):
            return rhumb_inverse_tiny_1_to_k(float(la1.item()), float(lo1.item()), la2, lo2)[0]
        if _is_tiny_fan(la2, lo2, la1, lo1):
            return rhumb_inverse_tiny_k_to_1(la1, lo1, float(la2.item()), float(lo2.item()))[0]
    return rhumb_azimuth_numpy(la1, lo1, la2, lo2, out=out, threads=threads)


def _as_rhumb_coords_2d(pts: ArrayLike, name: str) -> FloatArray:
    arr = _as_float64_masked_safe(pts)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"{name} must have shape (N, 2) of (lat, lon) pairs, got {arr.shape}.")
    return arr


@overload
def rhumb_cdist(
    pts1: ArrayInput,
    pts2: ArrayInput,
    *,
    order: CoordOrder = "latlon",
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray: ...


@overload
def rhumb_cdist(
    pts1: Any,
    pts2: Any,
    *,
    order: CoordOrder = "latlon",
    out: FloatArray | None = None,
    threads: int | None = None,
) -> Any: ...


def rhumb_cdist(
    pts1: Any,
    pts2: Any,
    *,
    order: CoordOrder = "latlon",
    out: FloatArray | None = None,
    threads: int | None = None,
) -> Any:
    """Compute the `(M, N)` pairwise WGS84 rhumb distance matrix (meters) between point sets.

    Hoists per-vertex trigonometry and auxiliary-latitude series across both point sets (`O(M + N)`
    vertex work instead of `O(M * N)`). Supports NumPy arrays (dispatching automatically to the
    active `'numpy'`, `'numba'`, or `'rust'` backend) and Python Array API tensors. Pass
    `order='lonlat'` for GIS `(lon, lat)` column order.

    Examples
    --------
    >>> import dromic
    >>> d = dromic.rhumb_cdist([[0.0, 0.0]], [[0.0, 1.0], [0.0, 2.0]])
    >>> [round(float(x), 2) for x in d[0]]
    [111319.49, 222638.98]
    """
    ord_v = _validate_coord_order(order)
    if _is_foreign(pts1) or _is_foreign(pts2):
        if out is not None:
            raise ValueError("out= is only supported for NumPy ndarray inputs.")
        if threads is not None:
            raise ValueError("threads= is only supported for NumPy ndarray inputs.")
        if ord_v == "lonlat":
            pts1 = _swap_xp_2d(pts1, "pts1")
            pts2 = _swap_xp_2d(pts2, "pts2")
        return _run(rhumb_cdist, rhumb_cdist_array_api, pts1, pts2)
    _check_rhumb_threads(threads)
    p1 = _as_rhumb_coords_2d(pts1, "pts1")
    p2 = _as_rhumb_coords_2d(pts2, "pts2")
    if ord_v == "lonlat":
        p1 = np.ascontiguousarray(p1[:, ::-1])
        p2 = np.ascontiguousarray(p2[:, ::-1])
    bundle = _current_rhumb_bundle()
    if bundle.cdist_numba is not None:
        use_par = bundle.parallel if threads is None else (threads > 1)
        if bundle.name == "rust":
            res_rs: FloatArray = bundle.cdist_numba(
                p1,
                p2,
                out,
                use_par,
                bundle.parallel_threshold,
                None if threads is None else int(threads),
            )
            return res_rs
        res_nb: FloatArray = bundle.cdist_numba(
            p1, p2, out=out, parallel=use_par, parallel_threshold=bundle.parallel_threshold
        )
        return res_nb
    return rhumb_cdist_numpy(p1, p2, out=out, threads=threads)


@overload
def rhumb_pdist(
    pts: ArrayInput,
    *,
    condensed: bool = False,
    order: CoordOrder = "latlon",
    out: FloatArray | None = None,
    threads: int | None = None,
) -> FloatArray: ...


@overload
def rhumb_pdist(
    pts: Any,
    *,
    condensed: bool = False,
    order: CoordOrder = "latlon",
    out: FloatArray | None = None,
    threads: int | None = None,
) -> Any: ...


def rhumb_pdist(
    pts: Any,
    *,
    condensed: bool = False,
    order: CoordOrder = "latlon",
    out: FloatArray | None = None,
    threads: int | None = None,
) -> Any:
    """Compute symmetric pairwise WGS84 rhumb distances (meters) within one `(M, 2)` point set.

    Exploits bitwise symmetry `s(p, q) == s(q, p)` by evaluating only the `M * (M - 1) // 2`
    upper-triangle pairs with `O(M)` vertex hoisting. When `condensed=True`, returns the 1-D
    condensed upper-triangle vector (`scipy.spatial.distance.pdist` layout, halving memory).
    Supports NumPy arrays and Python Array API tensors. Pass `order='lonlat'` for GIS
    `(lon, lat)` column order.

    Examples
    --------
    >>> import dromic
    >>> pts = [[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]]
    >>> [round(float(x), 2) for x in dromic.rhumb_pdist(pts, condensed=True)]
    [111319.49, 222638.98, 111319.49]
    """
    ord_v = _validate_coord_order(order)
    if _is_foreign(pts):
        if out is not None:
            raise ValueError("out= is only supported for NumPy ndarray inputs.")
        if threads is not None:
            raise ValueError("threads= is only supported for NumPy ndarray inputs.")
        if ord_v == "lonlat":
            pts = _swap_xp_2d(pts, "pts")
        return _run(rhumb_pdist, rhumb_pdist_array_api, pts, condensed=condensed)
    _check_rhumb_threads(threads)
    p = _as_rhumb_coords_2d(pts, "pts")
    if ord_v == "lonlat":
        p = np.ascontiguousarray(p[:, ::-1])
    bundle = _current_rhumb_bundle()
    if bundle.pdist_numba is not None:
        use_par = bundle.parallel if threads is None else (threads > 1)
        if bundle.name == "rust":
            res_rs: FloatArray = bundle.pdist_numba(
                p,
                condensed,
                out,
                use_par,
                bundle.parallel_threshold,
                None if threads is None else int(threads),
            )
            return res_rs
        res_nb: FloatArray = bundle.pdist_numba(
            p,
            condensed=condensed,
            out=out,
            parallel=use_par,
            parallel_threshold=bundle.parallel_threshold,
        )
        return res_nb
    return rhumb_pdist_numpy(p, condensed=condensed, out=out, threads=threads)


def _as_rhumb_vertices(lats: ArrayLike, lons: ArrayLike) -> tuple[NDArray[Any], NDArray[Any]]:
    la = _promote(lats)
    lo = _promote(lons)
    if la.ndim != 1 or lo.ndim != 1 or la.shape != lo.shape:
        raise ValueError(
            f"lats and lons must be 1-D arrays of equal length, got shapes {la.shape} and "
            f"{lo.shape}."
        )
    return la, lo


@overload
def rhumb_leg_lengths(
    lats: ArrayInput,
    lons: ArrayInput | None = None,
    *,
    order: CoordOrder = "latlon",
    threads: int | None = None,
) -> FloatArray: ...


@overload
def rhumb_leg_lengths(
    lats: Any,
    lons: Any = None,
    *,
    order: CoordOrder = "latlon",
    threads: int | None = None,
) -> Any: ...


def rhumb_leg_lengths(
    lats: Any,
    lons: Any = None,
    *,
    order: CoordOrder = "latlon",
    threads: int | None = None,
) -> Any:
    """Return the WGS84 rhumb length (meters) of each leg of a polyline.

    Accepts either separate 1-D `(lats, lons)` arrays or a single `(N, 2)` coordinate array
    (pass `order='lonlat'` for GIS `(lon, lat)` order). Vertex-hoisted: per-vertex
    trigonometry and isometric/rectifying latitude series are evaluated once per vertex
    rather than twice per leg. Returns shape `(max(0, M - 1),)`; legs touching a
    domain-invalid vertex are `NaN`. Supports NumPy arrays and Python Array API tensors.

    Examples
    --------
    >>> import dromic
    >>> [round(float(x), 2) for x in dromic.rhumb_leg_lengths([0.0, 0.0, 0.0], [0.0, 1.0, 2.0])]
    [111319.49, 111319.49]
    """
    lats, lons = _unpack_polyline_coords(lats, lons, order=order)
    if _is_foreign(lats) or _is_foreign(lons):
        if threads is not None:
            raise ValueError("threads= is only supported for NumPy ndarray inputs.")
        return _run(rhumb_leg_lengths, rhumb_leg_lengths_array_api, lats, lons)
    _check_rhumb_threads(threads)
    threads_i = None if threads is None else int(threads)
    la, lo = _as_rhumb_vertices(lats, lons)
    m = la.shape[0]
    if m <= 1:
        return np.empty(0, dtype=np.float64)
    bundle = _current_rhumb_bundle()
    if bundle.leg_numba is not None:
        use_par = bundle.parallel if threads_i is None else (threads_i > 1)
        if bundle.name == "rust":
            res_rs: FloatArray = bundle.leg_numba(
                la, lo, use_par, bundle.parallel_threshold, threads_i
            )
            return res_rs
        res_nb: FloatArray = bundle.leg_numba(
            la, lo, parallel=use_par, parallel_threshold=bundle.parallel_threshold
        )
        return res_nb
    if m <= _TINY_LEGS_THRESHOLD:
        return rhumb_leg_lengths_scalar(la, lo)
    return rhumb_leg_lengths_numpy(la, lo)


@overload
def rhumb_path_length(
    lats: ArrayInput,
    lons: ArrayInput | None = None,
    *,
    order: CoordOrder = "latlon",
    threads: int | None = None,
) -> float: ...


@overload
def rhumb_path_length(
    lats: Any,
    lons: Any = None,
    *,
    order: CoordOrder = "latlon",
    threads: int | None = None,
) -> Any: ...


def rhumb_path_length(
    lats: Any,
    lons: Any = None,
    *,
    order: CoordOrder = "latlon",
    threads: int | None = None,
) -> Any:
    """Return the total WGS84 rhumb length (meters) of a polyline.

    Accepts either separate 1-D `(lats, lons)` arrays or a single `(N, 2)` coordinate array
    (pass `order='lonlat'` for GIS `(lon, lat)` order). `M <= 1` returns `0.0`; any
    domain-invalid vertex returns `NaN`. Supports NumPy arrays (returning a native `float`)
    and Python Array API tensors (returning a 0-D same-backend tensor without host
    synchronization).

    Examples
    --------
    >>> import dromic
    >>> round(dromic.rhumb_path_length([0.0, 0.0, 0.0], [0.0, 1.0, 2.0]), 2)
    222638.98
    """
    lats, lons = _unpack_polyline_coords(lats, lons, order=order)
    if _is_foreign(lats) or _is_foreign(lons):
        if threads is not None:
            raise ValueError("threads= is only supported for NumPy ndarray inputs.")
        return _run(rhumb_path_length, rhumb_path_length_array_api, lats, lons)
    _check_rhumb_threads(threads)
    threads_i = None if threads is None else int(threads)
    la, lo = _as_rhumb_vertices(lats, lons)
    m = la.shape[0]
    if m <= 1:
        return 0.0
    bundle = _current_rhumb_bundle()
    total: float
    if bundle.path_numba is not None:
        if bundle.name == "rust":
            use_par = bundle.parallel if threads_i is None else (threads_i > 1)
            total = float(bundle.path_numba(la, lo, use_par, bundle.parallel_threshold, threads_i))
        else:
            total = float(bundle.path_numba(la, lo))
    else:
        legs = (
            rhumb_leg_lengths_scalar(la, lo)
            if m <= _TINY_LEGS_THRESHOLD
            else rhumb_leg_lengths_numpy(la, lo)
        )
        total = float(np.sum(legs))
    return 0.0 if total == 0.0 else total


@overload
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
) -> tuple[FloatArray, FloatArray]: ...


@overload
def rhumb_intermediate(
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


def rhumb_intermediate(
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
    """Sample equally spaced points along the WGS84 rhumb line between two points.

    Parameters
    ----------
    lat1, lon1, lat2, lon2 : float or 0-D Array API tensor
        Start and end point latitude/longitude in degrees.
    n_points : int, optional
        Total number of returned points (including any requested endpoints).
        Supported for both scalar/NumPy and Python Array API tensor inputs.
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
    >>> lats, lons = dromic.rhumb_intermediate(0.0, 0.0, 0.0, 2.0, n_points=3)
    >>> ([round(float(x), 6) for x in lats], [round(float(x), 6) for x in lons])
    ([0.0, 0.0, 0.0], [0.0, 1.0, 2.0])
    """
    if _is_foreign(lat1) or _is_foreign(lon1) or _is_foreign(lat2) or _is_foreign(lon2):
        if max_del_s is not None:
            raise TypeError(
                "max_del_s= is not supported for Array API tensor inputs; pass n_points=."
            )
        if n_points is None:
            _check_intermediate_args(None, None)
            raise ValueError("n_points must be specified for Array API tensor inputs.")
        _check_intermediate_args(n_points, None)
        _check_intermediate_endpoints(n_points, include_start, include_end)
        _check_scalars("rhumb_intermediate", lat1, lon1, lat2, lon2)
        points: tuple[Any, Any] = _run(
            rhumb_intermediate,
            rhumb_intermediate_array_api,
            lat1,
            lon1,
            lat2,
            lon2,
            n_points=n_points,
            include_start=include_start,
            include_end=include_end,
        )
        return points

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

    bundle = _current_rhumb_bundle()
    lb = bundle.lines_bundle
    initial_idx = 0 if include_start else 1
    terminus_idx = 0 if include_end else 1
    if lb.pack_line is not None and lb.line_array is not None:
        azi, s12 = bundle.inv_scalar(la1, lo1, la2, lo2)
        if n_points is not None:
            npts = int(n_points)
            n_seg = npts + initial_idx + terminus_idx - 1
        else:
            n_seg = max(1, math.ceil(s12 / float(max_del_s)))  # type: ignore[arg-type]
            npts = n_seg + 1 - initial_idx - terminus_idx
            if npts == 0:
                return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        ds = s12 / n_seg if n_seg > 0 else 0.0
        if ds == 0.0:
            lats = np.full(npts, 0.0 if la1 == 0.0 else la1, dtype=np.float64)
            lons = np.full(npts, wrap_lon180_scalar(lo1), dtype=np.float64)
        else:
            st = lb.pack_line(la1, lo1, azi)
            dist = np.arange(initial_idx, initial_idx + npts, dtype=np.float64) * ds
            lats, lons = lb.line_array(dist, st, lb.parallel, lb.parallel_threshold, None)
    else:
        line, s12 = RhumbLine.from_inverse(la1, lo1, la2, lo2)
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


def _rhumb_polygon_single(
    lats: ArrayLike, lons: ArrayLike, *, is_poly: bool
) -> tuple[float, float]:
    la = _as_float64_masked_safe(lats)
    lo = _as_float64_masked_safe(lons)
    if la.ndim != 1 or lo.ndim != 1 or la.shape != lo.shape:
        raise ValueError(
            f"lats and lons must be 1-D arrays of equal length, got shapes {la.shape} and "
            f"{lo.shape}."
        )
    if la.shape[0] <= 1:
        return 0.0, 0.0
    bundle = _current_rhumb_bundle()
    if bundle.rhumb_polygon is not None:
        area_r, perim_r = bundle.rhumb_polygon(la, lo, is_poly)
        af = float(area_r)
        pf = float(perim_r)
        return (0.0 if af == 0.0 else af), (0.0 if pf == 0.0 else pf)
    return rhumb_polygon_area_perimeter_numpy(la, lo, polyline=is_poly)


def rhumb_polygon_area_perimeter(
    lats: Any,
    lons: Any = None,
    *,
    polyline: bool = False,
    order: CoordOrder = "latlon",
    holes: Sequence[Any] | None = None,
) -> tuple[float, float]:
    """Return signed WGS84 rhumb polygon `(area_m2, perimeter_m)` using Karney (2024b).

    Accepts separate 1-D `(lats, lons)` arrays, a single `(N, 2)` coordinate array, or a
    `PolygonCoords` object (pass `order='lonlat'` for GIS `(lon, lat)` order). Interior
    hole rings may be passed via `holes=` or inside `PolygonCoords`; hole areas are
    subtracted from the exterior area regardless of hole winding, and all ring perimeters
    are summed. Evaluates exact `O(n^6)` ellipsoidal rhumb-area Fourier integrals with
    cancellation-free divided-difference Clenshaw summation and 106-bit Dekker/Shewchuk
    compensated accumulation. Counter-clockwise vertex order yields positive area in
    `(-area0/2, area0/2]`, matching `geodesic_polygon_area_perimeter`. The polygon is
    closed implicitly unless `polyline=True`, in which case `(0.0, path_length_m)` is
    returned without closing the final edge. `M <= 1` returns `(0.0, 0.0)`, `M == 2`
    returns `(0.0, 2 * s12)` (or `(0.0, s12)` when `polyline=True`), and any domain-invalid
    vertex (`|lat| > 90`, `NaN`, or `±Inf`) returns `(NaN, NaN)`.

    Parameters
    ----------
    lats : array_like or PolygonCoords
        1-D array of vertex latitudes (with `lons`), a `(N, 2)` coordinate array, or a
        `PolygonCoords` object.
    lons : array_like or None, optional
        1-D array of vertex longitudes (omit when passing `(N, 2)` coords or `PolygonCoords`).
    polyline : bool, default False
        If `True`, compute open-polyline length `(0.0, path_length_m)` without closing
        the final edge.
    order : {'latlon', 'lonlat'}, default 'latlon'
        Coordinate order of vertex inputs (`'lonlat'` for GIS `(lon, lat)` order).
    holes : Sequence or None, default None
        Optional sequence of interior hole rings (each a `(K, 2)` array or `(lats, lons)` tuple).

    Returns
    -------
    area_m2 : float
        Signed enclosed rhumb polygon area in square meters (positive counter-clockwise),
        or `0.0` when `polyline=True`.
    perimeter_m : float
        Closed rhumb polygon perimeter (or open polyline length) in meters (`>= 0`).

    Examples
    --------
    >>> import dromic
    >>> area, perim = dromic.rhumb_polygon_area_perimeter(
    ...     [0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 0.0]
    ... )
    >>> (round(area / 1e9, 3), round(perim, 1))
    (12.308, 443770.9)
    """
    is_poly = bool(polyline)
    ext_la, ext_lo, hole_pairs = _unpack_polygon_and_holes(
        lats, lons, order=order, holes=holes, polyline=is_poly
    )
    return _combine_polygon_with_holes(
        ext_la,
        ext_lo,
        hole_pairs,
        lambda a, b: _rhumb_polygon_single(a, b, is_poly=is_poly),
    )


# Bind top-level WGS84 rhumb dispatch into `_ellipsoid` once at import time so
# `WGS84.rhumb_*` never pays repeated `import dromic` lookups on the hot path.
_set_wgs84_rhumb_dispatch(
    rhumb_inverse,
    rhumb_direct,
    rhumb_distance,
    rhumb_azimuth,
    rhumb_inverse_scalar,
    rhumb_direct_scalar,
    rhumb_distance_scalar,
    rhumb_azimuth_scalar,
    rhumb_polygon_area_perimeter,
)


def _activate_default_fallback() -> None:
    """Select `('numpy', 'pyproj')` if `pyproj` is installed, else `('numpy', 'numpy')`."""
    g_name: GeodesicBackend = "pyproj" if _has_pyproj() else "numpy"
    set_rhumb_backend("numpy")
    set_geodesic_backend(g_name)


def _try_activate_default_rust() -> None:
    """Auto-activate the dedicated `dromic-rs` companion wheel when installed.

    Falls back to `('numpy', 'pyproj')` when `pyproj` is installed or `('numpy', 'numpy')`
    when absent (never eagerly importing `numba` or `pyproj`). If an incompatible or broken
    `dromic_rs` installation is present, emits a `UserWarning` before falling back.
    """
    try:
        mod = importlib.import_module("dromic_rs")
    except ModuleNotFoundError as exc:
        if exc.name == "dromic_rs":
            _activate_default_fallback()
            return
        warnings.warn(
            f"dromic-rs is installed but failed to import ({exc}); "
            "falling back to the pure-Python backend.",
            UserWarning,
            stacklevel=3,
        )
        _activate_default_fallback()
        return
    except ImportError as exc:
        warnings.warn(
            f"dromic-rs is installed but could not be loaded ({exc}); "
            "falling back to the pure-Python backend.",
            UserWarning,
            stacklevel=3,
        )
        _activate_default_fallback()
        return
    abi = getattr(mod, "__abi_version__", None)
    if abi != _EXPECTED_RUST_ABI or not hasattr(mod, "geodesic_inverse_scalar"):
        warnings.warn(
            f"Installed dromic-rs has incompatible ABI version {abi!r} "
            f"(expected {_EXPECTED_RUST_ABI}); falling back to the pure-Python backend. "
            'Upgrade via `pip install --upgrade "dromic[rust]"`.',
            UserWarning,
            stacklevel=3,
        )
        _activate_default_fallback()
        return
    set_backend("rust")


def _apply_env_backend() -> None:
    """Configure startup backend: respect `DROMIC_BACKEND`, else auto-activate `dromic-rs`."""
    val = os.environ.get("DROMIC_BACKEND")
    if not val or not val.strip():
        _try_activate_default_rust()
        return
    cleaned = val.strip()
    if cleaned == "numpy":
        set_backend("numpy")
    elif cleaned == "numba":
        set_backend("numba")
    elif cleaned == "rust":
        set_backend("rust")
    elif cleaned == "auto":
        set_backend("auto")
    else:
        raise ValueError(
            f"Unsupported DROMIC_BACKEND value {val!r}; "
            "expected 'numpy', 'numba', 'rust', or 'auto'."
        )


_apply_env_backend()


__all__ = [
    "CLARKE1866",
    "FAI_SPHERE",
    "GRS80",
    "MARS",
    "MOON",
    "NAD83",
    "WGS84",
    "Ellipsoid",
    "GeoArrowGeometries",
    "GeoArrowPointArray",
    "GeodesicBackend",
    "GeodesicLine",
    "PolygonCoords",
    "RhumbBackend",
    "RhumbLine",
    "RhumbPoint",
    "RhumbPointTable",
    "__version__",
    "aer_to_geodetic",
    "aer_to_geodetic_scalar",
    "backend",
    "ecef_to_enu",
    "ecef_to_enu_scalar",
    "ecef_to_geodetic",
    "ecef_to_geodetic_scalar",
    "enu_to_ecef",
    "enu_to_ecef_scalar",
    "enu_to_geodetic",
    "enu_to_geodetic_scalar",
    "from_geo_interface",
    "from_geoarrow",
    "from_lonlat",
    "from_wkb",
    "geodesic_azimuth",
    "geodesic_azimuth_scalar",
    "geodesic_backend",
    "geodesic_cdist",
    "geodesic_cpa",
    "geodesic_cpa_scalar",
    "geodesic_cross_track",
    "geodesic_cross_track_scalar",
    "geodesic_direct",
    "geodesic_direct_scalar",
    "geodesic_distance",
    "geodesic_distance_scalar",
    "geodesic_enclosing_circle",
    "geodesic_intermediate",
    "geodesic_intersect",
    "geodesic_intersections_within",
    "geodesic_inverse",
    "geodesic_inverse_full",
    "geodesic_inverse_full_scalar",
    "geodesic_inverse_scalar",
    "geodesic_leg_lengths",
    "geodesic_mean",
    "geodesic_median",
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
    "geodetic_horizon",
    "geodetic_horizon_scalar",
    "geodetic_line_of_sight",
    "geodetic_line_of_sight_scalar",
    "geodetic_to_aer",
    "geodetic_to_aer_scalar",
    "geodetic_to_ecef",
    "geodetic_to_ecef_scalar",
    "geodetic_to_enu",
    "geodetic_to_enu_scalar",
    "geodetic_to_ned",
    "geodetic_to_ned_scalar",
    "get_backend",
    "get_geodesic_backend",
    "get_geodesic_threads",
    "get_numba_parallel",
    "get_rhumb_backend",
    "get_rhumb_threads",
    "ned_to_geodetic",
    "ned_to_geodetic_scalar",
    "ray_ellipsoid_intersect",
    "ray_ellipsoid_intersect_scalar",
    "rhumb_azimuth",
    "rhumb_azimuth_scalar",
    "rhumb_backend",
    "rhumb_cdist",
    "rhumb_cpa",
    "rhumb_cpa_scalar",
    "rhumb_cross_track",
    "rhumb_cross_track_scalar",
    "rhumb_direct",
    "rhumb_direct_scalar",
    "rhumb_distance",
    "rhumb_distance_scalar",
    "rhumb_intermediate",
    "rhumb_intersect",
    "rhumb_intersect_scalar",
    "rhumb_inverse",
    "rhumb_inverse_scalar",
    "rhumb_leg_lengths",
    "rhumb_nearest_on_path",
    "rhumb_path_length",
    "rhumb_pdist",
    "rhumb_polygon_area_perimeter",
    "rhumb_segment_intersect",
    "rhumb_segment_intersect_scalar",
    "rhumb_segment_intersections",
    "set_backend",
    "set_geodesic_backend",
    "set_geodesic_threads",
    "set_numba_parallel",
    "set_rhumb_backend",
    "set_rhumb_threads",
    "to_geoarrow",
    "to_lonlat",
]
