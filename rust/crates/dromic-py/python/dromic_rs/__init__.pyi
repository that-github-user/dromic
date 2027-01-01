from __future__ import annotations

from typing import Any, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

_FloatArray: TypeAlias = NDArray[np.float64]
_IntpArray: TypeAlias = NDArray[np.intp]

__version__: str
__abi_version__: int
__all__: list[str]

# Module metadata & global parallel configuration
def abi_version() -> int: ...
def cpu_isa() -> str: ...
def _set_default_parallel(parallel: bool, parallel_threshold: int) -> None: ...
def _set_default_geod_parallel(parallel: bool, parallel_threshold: int) -> None: ...

# WGS84 rhumb scalars, fast paths, batches, polylines, matrices & polygons
def rhumb_inverse_scalar(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> tuple[float, float]: ...
def rhumb_direct_scalar(
    lat1: float, lon1: float, azi: float, s12: float
) -> tuple[float, float]: ...
def rhumb_distance_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> float: ...
def rhumb_azimuth_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> float: ...
def _rhumb_inverse_fast(
    lat1: Any, lon1: Any, lat2: Any, lon2: Any
) -> tuple[float, float] | tuple[_FloatArray, _FloatArray]: ...
def _rhumb_direct_fast(
    lat1: Any, lon1: Any, azi: Any, s12: Any
) -> tuple[float, float] | tuple[_FloatArray, _FloatArray]: ...
def _rhumb_distance_fast(lat1: Any, lon1: Any, lat2: Any, lon2: Any) -> float | _FloatArray: ...
def _rhumb_azimuth_fast(lat1: Any, lon1: Any, lat2: Any, lon2: Any) -> float | _FloatArray: ...
def rhumb_inverse_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    out: Any = None,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> tuple[_FloatArray, _FloatArray]: ...
def rhumb_direct_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi: ArrayLike,
    s12: ArrayLike,
    out: Any = None,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> tuple[_FloatArray, _FloatArray]: ...
def rhumb_distance_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    out: Any = None,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> _FloatArray: ...
def rhumb_azimuth_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    out: Any = None,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> _FloatArray: ...
def rhumb_leg_lengths(
    lats: ArrayLike,
    lons: ArrayLike,
    parallel: bool = True,
    parallel_threshold: int = 2048,
    threads: int | None = None,
) -> _FloatArray: ...
def rhumb_path_length(
    lats: ArrayLike,
    lons: ArrayLike,
    parallel: bool = True,
    parallel_threshold: int = 2048,
    threads: int | None = None,
) -> float: ...
def rhumb_cdist(
    pts1: ArrayLike,
    pts2: ArrayLike,
    out: Any = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
    threads: int | None = None,
) -> _FloatArray: ...
def rhumb_pdist(
    pts: ArrayLike,
    condensed: bool = False,
    out: Any = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
    threads: int | None = None,
) -> _FloatArray: ...
def rhumb_polygon_area_perimeter(
    lats: ArrayLike, lons: ArrayLike, polyline: bool = False
) -> tuple[float, float]: ...

# Custom ellipsoid (29-f64 ABI) rhumb scalars, batches & polygons
def pack_ellipsoid_params(
    a: float,
    f: float,
    e2: float,
    rq: float,
    is_sphere: bool,
    c_mu_phi: ArrayLike,
    c_chi_phi: ArrayLike,
    c_phi_mu: ArrayLike,
    c_chi_mu: ArrayLike,
) -> _FloatArray: ...
def rhumb_inverse_ellipsoid_scalar(
    lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: _FloatArray
) -> tuple[float, float]: ...
def rhumb_direct_ellipsoid_scalar(
    lat1: float, lon1: float, azi: float, s12: float, ell_buf: _FloatArray
) -> tuple[float, float]: ...
def rhumb_distance_ellipsoid_scalar(
    lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: _FloatArray
) -> float: ...
def rhumb_azimuth_ellipsoid_scalar(
    lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: _FloatArray
) -> float: ...
def rhumb_inverse_ellipsoid_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    ell_buf: _FloatArray,
    out: Any = None,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> tuple[_FloatArray, _FloatArray]: ...
def rhumb_direct_ellipsoid_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi: ArrayLike,
    s12: ArrayLike,
    ell_buf: _FloatArray,
    out: Any = None,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> tuple[_FloatArray, _FloatArray]: ...
def rhumb_distance_ellipsoid_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    ell_buf: _FloatArray,
    out: Any = None,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> _FloatArray: ...
def rhumb_azimuth_ellipsoid_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    ell_buf: _FloatArray,
    out: Any = None,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> _FloatArray: ...
def rhumb_polygon_area_perimeter_ellipsoid(
    lats: ArrayLike, lons: ArrayLike, ell_buf: _FloatArray, polyline: bool = False
) -> tuple[float, float]: ...

# RhumbLine, RhumbPoint, RhumbPointTable, ECEF spatial & nearest_on_path prefilter
def pack_rhumb_point(lat: float, lon: float) -> _FloatArray: ...
def pack_rhumb_line(lat1: float, lon1: float, azi: float) -> _FloatArray: ...
def rhumb_line_pos_scalar(s12: float, state: _FloatArray) -> tuple[float, float]: ...
def rhumb_line_pos_array(
    s12_arr: ArrayLike,
    state: _FloatArray,
    parallel: bool = True,
    parallel_threshold: int = 2048,
    threads: int | None = None,
) -> tuple[_FloatArray, _FloatArray]: ...
def rhumb_point_inverse_scalar(s1: _FloatArray, s2: _FloatArray) -> tuple[float, float]: ...
def rhumb_point_distance_scalar(s1: _FloatArray, s2: _FloatArray) -> float: ...
def rhumb_point_azimuth_scalar(s1: _FloatArray, s2: _FloatArray) -> float: ...
def build_point_table(
    lats: ArrayLike,
    lons: ArrayLike,
    parallel: bool = True,
    parallel_threshold: int = 2048,
    threads: int | None = None,
) -> _FloatArray: ...
def table_distance_edges(
    state: _FloatArray,
    u_idx: ArrayLike,
    v_idx: ArrayLike,
    out: _FloatArray,
    parallel: bool = True,
    parallel_threshold: int = 2048,
    threads: int | None = None,
) -> None: ...
def table_inverse_edges(
    state: _FloatArray,
    u_idx: ArrayLike,
    v_idx: ArrayLike,
    out_azi: _FloatArray,
    out_s12: _FloatArray,
    parallel: bool = True,
    parallel_threshold: int = 2048,
    threads: int | None = None,
) -> None: ...
def table_azimuth_edges(
    state: _FloatArray,
    u_idx: ArrayLike,
    v_idx: ArrayLike,
    out_azi: _FloatArray,
    parallel: bool = True,
    parallel_threshold: int = 2048,
    threads: int | None = None,
) -> None: ...
def table_distance_1tok(
    u_state: _FloatArray,
    state: _FloatArray,
    v_idx: ArrayLike,
    out: _FloatArray,
    parallel: bool = True,
    parallel_threshold: int = 2048,
    threads: int | None = None,
) -> None: ...
def table_inverse_1tok(
    u_state: _FloatArray,
    state: _FloatArray,
    v_idx: ArrayLike,
    out_azi: _FloatArray,
    out_s12: _FloatArray,
    parallel: bool = True,
    parallel_threshold: int = 2048,
    threads: int | None = None,
) -> None: ...
def table_azimuth_1tok(
    u_state: _FloatArray,
    state: _FloatArray,
    v_idx: ArrayLike,
    out_azi: _FloatArray,
    parallel: bool = True,
    parallel_threshold: int = 2048,
    threads: int | None = None,
) -> None: ...
def table_pdist(
    state: _FloatArray,
    condensed: bool = False,
    out: Any = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
    threads: int | None = None,
) -> _FloatArray: ...
def table_cdist(
    state1: _FloatArray,
    state2: _FloatArray,
    out: Any = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
    threads: int | None = None,
) -> _FloatArray: ...
def table_build_ecef(
    state: _FloatArray,
    parallel: bool = True,
    parallel_threshold: int = 2048,
    threads: int | None = None,
) -> _FloatArray: ...
def table_ecef_dist_sq(
    ecef: _FloatArray,
    qx: float,
    qy: float,
    qz: float,
    out: Any = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
    threads: int | None = None,
) -> _FloatArray: ...
def table_within_radius_ecef_candidates(
    ecef: _FloatArray,
    qx: float,
    qy: float,
    qz: float,
    r_guard_sq: float,
    parallel: bool = True,
    parallel_threshold: int = 2048,
    threads: int | None = None,
) -> _IntpArray: ...

class EcefPointIndex:
    @property
    def n_total(self) -> int: ...
    @property
    def n_valid(self) -> int: ...

def table_build_ecef_index(ecef: _FloatArray) -> EcefPointIndex: ...
def table_within_radius_rhumb(
    state: _FloatArray,
    ecef: _FloatArray,
    lat: float,
    lon: float,
    radius_m: float,
    parallel: bool = True,
    parallel_threshold: int = 2048,
    threads: int | None = None,
    index: EcefPointIndex | None = None,
) -> tuple[_IntpArray, _FloatArray]: ...
def table_nearest_k_rhumb(
    state: _FloatArray,
    ecef: _FloatArray,
    lat: float,
    lon: float,
    k: int,
    parallel: bool = True,
    parallel_threshold: int = 2048,
    threads: int | None = None,
    index: EcefPointIndex | None = None,
) -> tuple[_IntpArray, _FloatArray]: ...
def table_within_radius_geodesic(
    state: _FloatArray,
    ecef: _FloatArray,
    lat: float,
    lon: float,
    radius_m: float,
    parallel: bool = True,
    parallel_threshold: int = 1024,
    threads: int | None = None,
    index: EcefPointIndex | None = None,
) -> tuple[_IntpArray, _FloatArray]: ...
def table_nearest_k_geodesic(
    state: _FloatArray,
    ecef: _FloatArray,
    lat: float,
    lon: float,
    k: int,
    parallel: bool = True,
    parallel_threshold: int = 1024,
    threads: int | None = None,
    index: EcefPointIndex | None = None,
) -> tuple[_IntpArray, _FloatArray]: ...
def rhumb_nearest_on_path(
    lats: ArrayLike,
    lons: ArrayLike,
    q_lats: ArrayLike,
    q_lons: ArrayLike,
    parallel: bool = True,
    parallel_threshold: int = 2048,
    threads: int | None = None,
) -> tuple[_IntpArray, _IntpArray]: ...

# Native Karney (2013) WGS84 & custom-ellipsoid geodesics
def geodesic_inverse_scalar(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> tuple[float, float, float]: ...
def geodesic_direct_scalar(
    lat1: float, lon1: float, azi1: float, s12: float
) -> tuple[float, float, float]: ...
def geodesic_distance_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> float: ...
def geodesic_azimuth_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> float: ...
def geodesic_inverse_ellipsoid_scalar(
    lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: _FloatArray
) -> tuple[float, float, float]: ...
def geodesic_direct_ellipsoid_scalar(
    lat1: float, lon1: float, azi1: float, s12: float, ell_buf: _FloatArray
) -> tuple[float, float, float]: ...
def geodesic_distance_ellipsoid_scalar(
    lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: _FloatArray
) -> float: ...
def geodesic_azimuth_ellipsoid_scalar(
    lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: _FloatArray
) -> float: ...
def geodesic_inverse_full_scalar(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> tuple[float, float, float, float, float, float, float, float]: ...
def geodesic_inverse_full_ellipsoid_scalar(
    lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: _FloatArray
) -> tuple[float, float, float, float, float, float, float, float]: ...
def _geodesic_inverse_fast(
    lat1: Any, lon1: Any, lat2: Any, lon2: Any
) -> tuple[float, float, float] | tuple[_FloatArray, _FloatArray, _FloatArray]: ...
def _geodesic_direct_fast(
    lat1: Any, lon1: Any, azi1: Any, s12: Any
) -> tuple[float, float, float] | tuple[_FloatArray, _FloatArray, _FloatArray]: ...
def _geodesic_distance_fast(lat1: Any, lon1: Any, lat2: Any, lon2: Any) -> float | _FloatArray: ...
def _geodesic_azimuth_fast(lat1: Any, lon1: Any, lat2: Any, lon2: Any) -> float | _FloatArray: ...
def geodesic_inverse_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    out: Any = None,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 1024,
) -> tuple[_FloatArray, _FloatArray, _FloatArray]: ...
def geodesic_direct_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi1: ArrayLike,
    s12: ArrayLike,
    out: Any = None,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> tuple[_FloatArray, _FloatArray, _FloatArray]: ...
def geodesic_distance_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    out: Any = None,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 1024,
) -> _FloatArray: ...
def geodesic_azimuth_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    out: Any = None,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 1024,
) -> _FloatArray: ...
def geodesic_inverse_ellipsoid_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    ell_buf: _FloatArray,
    out: Any = None,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 1024,
) -> tuple[_FloatArray, _FloatArray, _FloatArray]: ...
def geodesic_direct_ellipsoid_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi1: ArrayLike,
    s12: ArrayLike,
    ell_buf: _FloatArray,
    out: Any = None,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> tuple[_FloatArray, _FloatArray, _FloatArray]: ...
def geodesic_distance_ellipsoid_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    ell_buf: _FloatArray,
    out: Any = None,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 1024,
) -> _FloatArray: ...
def geodesic_azimuth_ellipsoid_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    ell_buf: _FloatArray,
    out: Any = None,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 1024,
) -> _FloatArray: ...
def geodesic_inverse_full_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 1024,
) -> tuple[
    _FloatArray,
    _FloatArray,
    _FloatArray,
    _FloatArray,
    _FloatArray,
    _FloatArray,
    _FloatArray,
    _FloatArray,
]: ...
def geodesic_slopes_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    azimuths: bool,
    a: float = 6378137.0,
    f: float = 0.0033528106647474805,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 1024,
) -> tuple[_FloatArray, ...]: ...
def geodesic_direct_slopes_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi1: ArrayLike,
    s12: ArrayLike,
    a: float = 6378137.0,
    f: float = 0.0033528106647474805,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 1024,
) -> tuple[_FloatArray, ...]: ...
def rhumb_slopes_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    azimuths: bool,
    lengths: bool,
    ell_buf: _FloatArray | None = None,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> tuple[_FloatArray, ...]: ...
def rhumb_direct_slopes_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi: ArrayLike,
    s12: ArrayLike,
    ell_buf: _FloatArray | None = None,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> tuple[_FloatArray, ...]: ...
def geodesic_rhumb_slopes_batch(
    lat_g: ArrayLike,
    azi_g: ArrayLike,
    s_geod: ArrayLike,
    lat_r: ArrayLike,
    azi_r: ArrayLike,
    s_rhumb: ArrayLike,
    ell_buf: _FloatArray | None = None,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 1024,
) -> tuple[_FloatArray, ...]: ...
def geodesic_inverse_full_ellipsoid_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    ell_buf: _FloatArray,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 1024,
) -> tuple[
    _FloatArray,
    _FloatArray,
    _FloatArray,
    _FloatArray,
    _FloatArray,
    _FloatArray,
    _FloatArray,
    _FloatArray,
]: ...
def pack_geodesic_line(lat1: float, lon1: float, azi1: float) -> _FloatArray: ...
def pack_geodesic_line_ellipsoid(
    lat1: float, lon1: float, azi1: float, ell_buf: _FloatArray
) -> _FloatArray: ...
def pack_geodesic_line_from_inverse(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> tuple[_FloatArray, float, float, float]: ...
def pack_geodesic_line_from_inverse_ellipsoid(
    lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: _FloatArray
) -> tuple[_FloatArray, float, float, float]: ...
def geodesic_line_pos_scalar(s12: float, state: _FloatArray) -> tuple[float, float, float]: ...
def geodesic_line_pos_array(
    s12_arr: ArrayLike,
    state: _FloatArray,
    parallel: bool = True,
    parallel_threshold: int = 2048,
    threads: int | None = None,
) -> tuple[_FloatArray, _FloatArray, _FloatArray]: ...
def geodesic_line_sample_uniform(
    state: _FloatArray,
    n_points: int,
    del_s: float,
    include_start: bool = False,
    parallel: bool = True,
    parallel_threshold: int = 2048,
    threads: int | None = None,
) -> tuple[_FloatArray, _FloatArray]: ...
def geodesic_intermediate(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    n_points: int | None = None,
    max_del_s: float | None = None,
    include_start: bool = True,
    include_end: bool = True,
) -> tuple[_FloatArray, _FloatArray]: ...
def geodesic_intermediate_ellipsoid(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    ell_buf: _FloatArray,
    n_points: int | None = None,
    max_del_s: float | None = None,
    include_start: bool = True,
    include_end: bool = True,
) -> tuple[_FloatArray, _FloatArray]: ...
def geodesic_cdist(
    pts1: ArrayLike,
    pts2: ArrayLike,
    out: Any = None,
    parallel: bool = True,
    parallel_threshold: int = 1024,
    threads: int | None = None,
) -> _FloatArray: ...
def geodesic_cdist_ellipsoid(
    pts1: ArrayLike,
    pts2: ArrayLike,
    ell_buf: _FloatArray,
    out: Any = None,
    parallel: bool = True,
    parallel_threshold: int = 1024,
    threads: int | None = None,
) -> _FloatArray: ...
def geodesic_pdist(
    pts: ArrayLike,
    condensed: bool = False,
    out: Any = None,
    parallel: bool = True,
    parallel_threshold: int = 1024,
    threads: int | None = None,
) -> _FloatArray: ...
def geodesic_pdist_ellipsoid(
    pts: ArrayLike,
    ell_buf: _FloatArray,
    condensed: bool = False,
    out: Any = None,
    parallel: bool = True,
    parallel_threshold: int = 1024,
    threads: int | None = None,
) -> _FloatArray: ...
def geodesic_leg_lengths(
    lats: ArrayLike,
    lons: ArrayLike,
    parallel: bool = True,
    parallel_threshold: int = 1024,
    threads: int | None = None,
) -> _FloatArray: ...
def geodesic_leg_lengths_ellipsoid(
    lats: ArrayLike,
    lons: ArrayLike,
    ell_buf: _FloatArray,
    parallel: bool = True,
    parallel_threshold: int = 1024,
    threads: int | None = None,
) -> _FloatArray: ...
def geodesic_path_length(
    lats: ArrayLike,
    lons: ArrayLike,
    parallel: bool = True,
    parallel_threshold: int = 1024,
    threads: int | None = None,
) -> float: ...
def geodesic_path_length_ellipsoid(
    lats: ArrayLike,
    lons: ArrayLike,
    ell_buf: _FloatArray,
    parallel: bool = True,
    parallel_threshold: int = 1024,
    threads: int | None = None,
) -> float: ...
def geodesic_polygon_area_perimeter(
    lats: ArrayLike, lons: ArrayLike, polyline: bool = False
) -> tuple[float, float]: ...
def geodesic_polygon_area_perimeter_ellipsoid(
    lats: ArrayLike, lons: ArrayLike, ell_buf: _FloatArray, polyline: bool = False
) -> tuple[float, float]: ...

# Fused native geometry solvers (intersect, segment_intersect, cross_track, nearest_on_path,
# WGS84 & custom-ellipsoid loxodrome-orthodrome intersections)
def geodesic_intersect_scalar(
    lat1: float, lon1: float, azi1: float, lat2: float, lon2: float, azi2: float
) -> tuple[float, float, float, float]: ...
def geodesic_intersections_within_scalar(
    lat1: float,
    lon1: float,
    azi1: float,
    lat2: float,
    lon2: float,
    azi2: float,
    s1_max: float,
    s2_max: float,
    s1_min: float = 0.0,
    s2_min: float = 0.0,
    sum_max: float | None = None,
    max_hits: int = 1024,
) -> tuple[_FloatArray, _FloatArray, _FloatArray, _FloatArray]: ...
def geodesic_segment_intersect_scalar(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    lat3: float,
    lon3: float,
    lat4: float,
    lon4: float,
) -> tuple[float, float, float, float]: ...
def geodesic_cross_track_scalar(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    lat3: float,
    lon3: float,
    clamp: bool = False,
) -> tuple[float, float]: ...
def rhumb_cross_track_scalar(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    lat3: float,
    lon3: float,
    clamp: bool = False,
) -> tuple[float, float]: ...
def geodesic_intersect_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    azi2: ArrayLike,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 1024,
) -> tuple[_FloatArray, _FloatArray, _FloatArray, _FloatArray]: ...
def geodesic_segment_intersect_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    lat4: ArrayLike,
    lon4: ArrayLike,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 1024,
) -> tuple[_FloatArray, _FloatArray, _FloatArray, _FloatArray]: ...
def geodesic_cross_track_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    clamp: bool = False,
    out: Any = None,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 1024,
) -> tuple[_FloatArray, _FloatArray]: ...
def rhumb_cross_track_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    clamp: bool = False,
    out: Any = None,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> tuple[_FloatArray, _FloatArray]: ...
def geodesic_nearest_on_path_scalar(
    lats: ArrayLike, lons: ArrayLike, lat3: float, lon3: float
) -> tuple[int, float, float]: ...
def geodesic_nearest_on_path(
    lats: ArrayLike,
    lons: ArrayLike,
    q_lats: ArrayLike,
    q_lons: ArrayLike,
    parallel: bool = True,
    parallel_threshold: int = 1024,
    threads: int | None = None,
) -> tuple[_IntpArray, _FloatArray, _FloatArray]: ...
def rhumb_nearest_on_path_full_scalar(
    lats: ArrayLike, lons: ArrayLike, lat3: float, lon3: float
) -> tuple[int, float, float]: ...
def rhumb_nearest_on_path_full(
    lats: ArrayLike,
    lons: ArrayLike,
    q_lats: ArrayLike,
    q_lons: ArrayLike,
    parallel: bool = True,
    parallel_threshold: int = 2048,
    threads: int | None = None,
) -> tuple[_IntpArray, _FloatArray, _FloatArray]: ...
def geodesic_rhumb_intersect_scalar(
    lat_g: float, lon_g: float, azi_g: float, lat_r: float, lon_r: float, azi_r: float
) -> tuple[float, float, float, float]: ...
def geodesic_rhumb_intersect_batch(
    lat_g: ArrayLike,
    lon_g: ArrayLike,
    azi_g: ArrayLike,
    lat_r: ArrayLike,
    lon_r: ArrayLike,
    azi_r: ArrayLike,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 1024,
) -> tuple[_FloatArray, _FloatArray, _FloatArray, _FloatArray]: ...
def geodesic_rhumb_intersect_ellipsoid_scalar(
    lat_g: float,
    lon_g: float,
    azi_g: float,
    lat_r: float,
    lon_r: float,
    azi_r: float,
    ell_buf: _FloatArray,
) -> tuple[float, float, float, float]: ...
def geodesic_rhumb_intersect_ellipsoid_batch(
    lat_g: ArrayLike,
    lon_g: ArrayLike,
    azi_g: ArrayLike,
    lat_r: ArrayLike,
    lon_r: ArrayLike,
    azi_r: ArrayLike,
    ell_buf: _FloatArray,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 1024,
) -> tuple[_FloatArray, _FloatArray, _FloatArray, _FloatArray]: ...
def geodesic_rhumb_intersect_next_scalar(
    lat_g: float,
    lon_g: float,
    azi_g: float,
    lat_r: float,
    lon_r: float,
    azi_r: float,
    s_geod_min: float = 0.0,
) -> tuple[float, float, float, float]: ...
def geodesic_rhumb_intersect_next_batch(
    lat_g: ArrayLike,
    lon_g: ArrayLike,
    azi_g: ArrayLike,
    lat_r: ArrayLike,
    lon_r: ArrayLike,
    azi_r: ArrayLike,
    s_geod_min: ArrayLike,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 1024,
) -> tuple[_FloatArray, _FloatArray, _FloatArray, _FloatArray]: ...
def geodesic_rhumb_intersect_next_ellipsoid_scalar(
    lat_g: float,
    lon_g: float,
    azi_g: float,
    lat_r: float,
    lon_r: float,
    azi_r: float,
    s_geod_min: float,
    ell_buf: _FloatArray,
) -> tuple[float, float, float, float]: ...
def geodesic_rhumb_intersect_next_ellipsoid_batch(
    lat_g: ArrayLike,
    lon_g: ArrayLike,
    azi_g: ArrayLike,
    lat_r: ArrayLike,
    lon_r: ArrayLike,
    azi_r: ArrayLike,
    s_geod_min: ArrayLike,
    ell_buf: _FloatArray,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 1024,
) -> tuple[_FloatArray, _FloatArray, _FloatArray, _FloatArray]: ...
def geodesic_rhumb_intersections_within_scalar(
    lat_g: float,
    lon_g: float,
    azi_g: float,
    lat_r: float,
    lon_r: float,
    azi_r: float,
    s_geod_max: float,
    s_geod_min: float = 0.0,
    s_rhumb_max: float | None = None,
    max_hits: int = 1024,
) -> tuple[_FloatArray, _FloatArray, _FloatArray, _FloatArray]: ...
def geodesic_rhumb_intersections_within_ellipsoid_scalar(
    lat_g: float,
    lon_g: float,
    azi_g: float,
    lat_r: float,
    lon_r: float,
    azi_r: float,
    s_geod_max: float,
    ell_buf: _FloatArray,
    s_geod_min: float = 0.0,
    s_rhumb_max: float | None = None,
    max_hits: int = 1024,
) -> tuple[_FloatArray, _FloatArray, _FloatArray, _FloatArray]: ...
def geodesic_rhumb_segment_intersect_scalar(
    lat_g1: float,
    lon_g1: float,
    lat_g2: float,
    lon_g2: float,
    lat_r1: float,
    lon_r1: float,
    lat_r2: float,
    lon_r2: float,
) -> tuple[float, float, float, float]: ...
def geodesic_rhumb_segment_intersect_batch(
    lat_g1: ArrayLike,
    lon_g1: ArrayLike,
    lat_g2: ArrayLike,
    lon_g2: ArrayLike,
    lat_r1: ArrayLike,
    lon_r1: ArrayLike,
    lat_r2: ArrayLike,
    lon_r2: ArrayLike,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 1024,
) -> tuple[_FloatArray, _FloatArray, _FloatArray, _FloatArray]: ...
def geodesic_rhumb_segment_intersect_ellipsoid_scalar(
    lat_g1: float,
    lon_g1: float,
    lat_g2: float,
    lon_g2: float,
    lat_r1: float,
    lon_r1: float,
    lat_r2: float,
    lon_r2: float,
    ell_buf: _FloatArray,
) -> tuple[float, float, float, float]: ...
def geodesic_rhumb_segment_intersect_ellipsoid_batch(
    lat_g1: ArrayLike,
    lon_g1: ArrayLike,
    lat_g2: ArrayLike,
    lon_g2: ArrayLike,
    lat_r1: ArrayLike,
    lon_r1: ArrayLike,
    lat_r2: ArrayLike,
    lon_r2: ArrayLike,
    ell_buf: _FloatArray,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 1024,
) -> tuple[_FloatArray, _FloatArray, _FloatArray, _FloatArray]: ...
def geodesic_rhumb_segment_intersections_scalar(
    lat_g1: float,
    lon_g1: float,
    lat_g2: float,
    lon_g2: float,
    lat_r1: float,
    lon_r1: float,
    lat_r2: float,
    lon_r2: float,
) -> tuple[_FloatArray, _FloatArray, _FloatArray, _FloatArray]: ...
def geodesic_rhumb_segment_intersections_ellipsoid_scalar(
    lat_g1: float,
    lon_g1: float,
    lat_g2: float,
    lon_g2: float,
    lat_r1: float,
    lon_r1: float,
    lat_r2: float,
    lon_r2: float,
    ell_buf: _FloatArray,
) -> tuple[_FloatArray, _FloatArray, _FloatArray, _FloatArray]: ...
def rhumb_intersect_scalar(
    lat1: float, lon1: float, azi1: float, lat2: float, lon2: float, azi2: float
) -> tuple[float, float, float, float]: ...
def rhumb_intersect_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    azi2: ArrayLike,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> tuple[_FloatArray, _FloatArray, _FloatArray, _FloatArray]: ...
def rhumb_intersect_ellipsoid_scalar(
    lat1: float,
    lon1: float,
    azi1: float,
    lat2: float,
    lon2: float,
    azi2: float,
    ell_buf: _FloatArray,
) -> tuple[float, float, float, float]: ...
def rhumb_intersect_ellipsoid_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    azi1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    azi2: ArrayLike,
    ell_buf: _FloatArray,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> tuple[_FloatArray, _FloatArray, _FloatArray, _FloatArray]: ...
def rhumb_segment_intersect_scalar(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    lat3: float,
    lon3: float,
    lat4: float,
    lon4: float,
) -> tuple[float, float, float, float]: ...
def rhumb_segment_intersect_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    lat4: ArrayLike,
    lon4: ArrayLike,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> tuple[_FloatArray, _FloatArray, _FloatArray, _FloatArray]: ...
def rhumb_segment_intersect_ellipsoid_scalar(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    lat3: float,
    lon3: float,
    lat4: float,
    lon4: float,
    ell_buf: _FloatArray,
) -> tuple[float, float, float, float]: ...
def rhumb_segment_intersect_ellipsoid_batch(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    lat4: ArrayLike,
    lon4: ArrayLike,
    ell_buf: _FloatArray,
    threads: int | None = None,
    parallel: bool = True,
    parallel_threshold: int = 2048,
) -> tuple[_FloatArray, _FloatArray, _FloatArray, _FloatArray]: ...
def rhumb_segment_intersections_scalar(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    lat3: float,
    lon3: float,
    lat4: float,
    lon4: float,
) -> tuple[_FloatArray, _FloatArray, _FloatArray, _FloatArray]: ...
def rhumb_segment_intersections_ellipsoid_scalar(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    lat3: float,
    lon3: float,
    lat4: float,
    lon4: float,
    ell_buf: _FloatArray,
) -> tuple[_FloatArray, _FloatArray, _FloatArray, _FloatArray]: ...
