---
title: Conventions & Recipes
description: Coordinate conventions, NumPy/PyTorch/JAX Array API broadcasting, custom Ellipsoid definitions (WGS84, GRS80, Mars, Moon), and GeoArrow interoperability in dromic.
---

# Conventions & API Contract

## Public Functions, Classes & Types (124 Exports in `dromic.__all__` + 15 in `dromic.numba` + 58 in `dromic.rust`)

```python
from dromic import (
    CLARKE1866,
    FAI_SPHERE,
    GRS80,
    MARS,
    MOON,
    NAD83,
    WGS84,
    Ellipsoid,
    GeoArrowPointArray,
    GeodesicBackend,
    GeodesicLine,
    RhumbBackend,
    RhumbLine,
    RhumbPoint,
    RhumbPointTable,
    __version__,
    aer_to_geodetic,
    aer_to_geodetic_scalar,
    backend,
    ecef_to_enu,
    ecef_to_enu_scalar,
    ecef_to_geodetic,
    ecef_to_geodetic_scalar,
    enu_to_ecef,
    enu_to_ecef_scalar,
    enu_to_geodetic,
    enu_to_geodetic_scalar,
    from_geo_interface,
    from_geoarrow,
    from_lonlat,
    from_wkb,
    geodesic_azimuth,
    geodesic_azimuth_scalar,
    geodesic_backend,
    geodesic_cdist,
    geodesic_cpa,
    geodesic_cpa_scalar,
    geodesic_cross_track,
    geodesic_cross_track_scalar,
    geodesic_direct,
    geodesic_direct_scalar,
    geodesic_distance,
    geodesic_distance_scalar,
    geodesic_enclosing_circle,
    geodesic_intermediate,
    geodesic_intersect,
    geodesic_intersections_within,
    geodesic_inverse,
    geodesic_inverse_full,
    geodesic_inverse_full_scalar,
    geodesic_inverse_scalar,
    geodesic_leg_lengths,
    geodesic_mean,
    geodesic_median,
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
    get_backend,
    get_geodesic_backend,
    get_geodesic_threads,
    get_numba_parallel,
    get_rhumb_backend,
    get_rhumb_threads,
    ned_to_geodetic,
    ned_to_geodetic_scalar,
    ray_ellipsoid_intersect,
    ray_ellipsoid_intersect_scalar,
    rhumb_azimuth,
    rhumb_azimuth_scalar,
    rhumb_backend,
    rhumb_cdist,
    rhumb_cpa,
    rhumb_cpa_scalar,
    rhumb_cross_track,
    rhumb_cross_track_scalar,
    rhumb_direct,
    rhumb_direct_scalar,
    rhumb_distance,
    rhumb_distance_scalar,
    rhumb_intermediate,
    rhumb_intersect,
    rhumb_intersect_scalar,
    rhumb_inverse,
    rhumb_inverse_scalar,
    rhumb_leg_lengths,
    rhumb_nearest_on_path,
    rhumb_path_length,
    rhumb_pdist,
    rhumb_polygon_area_perimeter,
    rhumb_segment_intersect,
    rhumb_segment_intersect_scalar,
    rhumb_segment_intersections,
    set_backend,
    set_geodesic_backend,
    set_geodesic_threads,
    set_numba_parallel,
    set_rhumb_backend,
    set_rhumb_threads,
    to_geoarrow,
    to_lonlat,
)
```

### Core Rhumb & Geodesic Batch / Scalar APIs

| API | Inputs | Outputs |
| :--- | :--- | :--- |
| `rhumb_inverse` | `(lat1, lon1, lat2, lon2, *, out=None, threads=None)` | `(azi, s12)` |
| `rhumb_direct` | `(lat1, lon1, azi, s12, *, out=None, threads=None)` | `(lat2, lon2)` |
| `rhumb_distance` | `(lat1, lon1, lat2, lon2, *, out=None, threads=None)` | `s12` |
| `rhumb_azimuth` | `(lat1, lon1, lat2, lon2, *, out=None, threads=None)` | `azi` |
| `geodesic_inverse` | `(lat1, lon1, lat2, lon2, *, out=None, threads=None)` | `(azi1, azi2, s12)` |
| `geodesic_direct` | `(lat1, lon1, azi1, s12, *, out=None, threads=None)` | `(lat2, lon2, azi2)` |
| `geodesic_distance` | `(lat1, lon1, lat2, lon2, *, out=None, threads=None)` | `s12` |
| `geodesic_azimuth` | `(lat1, lon1, lat2, lon2, *, out=None, threads=None)` | `azi1` |
| `geodesic_cross_track` | `(lat1, lon1, lat2, lon2, lat3, lon3, *, clamp=False, out=None, threads=None)` | `(xtd, atd)` |
| `rhumb_cross_track` | `(lat1, lon1, lat2, lon2, lat3, lon3, *, clamp=False, out=None, threads=None)` | `(xtd, atd)` |
| `rhumb_inverse_scalar` | `(lat1, lon1, lat2, lon2)` (scalars) | `tuple[float, float]` |
| `rhumb_direct_scalar` | `(lat1, lon1, azi, s12)` (scalars) | `tuple[float, float]` |
| `rhumb_distance_scalar` | `(lat1, lon1, lat2, lon2)` (scalars) | `float` |
| `rhumb_azimuth_scalar` | `(lat1, lon1, lat2, lon2)` (scalars) | `float` |
| `geodesic_inverse_scalar` | `(lat1, lon1, lat2, lon2)` (scalars) | `tuple[float, float, float]` |
| `geodesic_direct_scalar` | `(lat1, lon1, azi1, s12)` (scalars) | `tuple[float, float, float]` |
| `geodesic_distance_scalar` | `(lat1, lon1, lat2, lon2)` (scalars) | `float` |
| `geodesic_azimuth_scalar` | `(lat1, lon1, lat2, lon2)` (scalars) | `float` |
| `geodesic_cross_track_scalar` | `(lat1, lon1, lat2, lon2, lat3, lon3, *, clamp=False)` (scalars) | `tuple[float, float]` |
| `rhumb_cross_track_scalar` | `(lat1, lon1, lat2, lon2, lat3, lon3, *, clamp=False)` (scalars) | `tuple[float, float]` |

### Pairwise Matrices, Polylines, Interpolation, Intersections & Polygons

| API | Inputs | Outputs |
| :--- | :--- | :--- |
| `rhumb_cdist` | `(pts1, pts2, *, order="latlon", out=None, threads=None)` (`(M, 2)` & `(N, 2)` `"latlon"` or `"lonlat"`) | `(M, N)` `FloatArray` (meters) |
| `rhumb_pdist` | `(pts, *, condensed=False, order="latlon", out=None, threads=None)` (`(M, 2)` `"latlon"` or `"lonlat"`) | `(M, M)` matrix or `(M*(M-1)//2,)` condensed `FloatArray` |
| `geodesic_cdist` | `(pts1, pts2, *, order="latlon", out=None, threads=None)` (`(M, 2)` & `(N, 2)` `"latlon"` or `"lonlat"`) | `(M, N)` `FloatArray` (meters) |
| `geodesic_pdist` | `(pts, *, condensed=False, order="latlon", out=None, threads=None)` (`(M, 2)` `"latlon"` or `"lonlat"`) | `(M, M)` matrix or `(M*(M-1)//2,)` condensed `FloatArray` |
| `from_lonlat` / `to_lonlat` | `(coords)` (`(..., 2)` NumPy / `MaskedArray` / Array API, `__geo_interface__`, or GeoArrow / Polars `__arrow_c_array__` / `__arrow_c_stream__`) | Fresh writeable swapped `(..., 2)` `(lat, lon)` or `(lon, lat)` array |
| `to_geoarrow` | `(coords, *, order="latlon")` (`(N, 2)` array or `__geo_interface__`) | Immutable `_GeoArrowPointArray` (`__arrow_c_schema__` / `__arrow_c_array__` `geoarrow.point` `FixedSizeList<2, float64>`) |
| `rhumb_leg_lengths` | `(lats, lons)` (1-D equal-length arrays) | `FloatArray` of shape `(max(0, M - 1),)` |
| `rhumb_path_length` | `(lats, lons)` (1-D equal-length arrays) | `float` total meters (`0.0` if `M <= 1`) |
| `rhumb_intermediate` | `(lat1, lon1, lat2, lon2, *, n_points=None, max_del_s=None, include_start=True, include_end=True)` | `(lats, lons)` |
| `rhumb_polygon_area_perimeter` | `(lats, lons)` (1-D equal-length arrays) | `(area_m2, perimeter_m)` (`float`, Karney 2024b CCW positive) |
| `geodesic_leg_lengths` | `(lats, lons)` (1-D equal-length arrays) | `FloatArray` of shape `(max(0, M - 1),)` |
| `geodesic_path_length` | `(lats, lons)` (1-D equal-length arrays) | `float` total meters (`0.0` if `M <= 1`) |
| `geodesic_intermediate` | `(lat1, lon1, lat2, lon2, *, n_points=None, max_del_s=None, include_start=True, include_end=True)` | `(lats, lons)` |
| `geodesic_polygon_area_perimeter` | `(lats, lons)` (1-D equal-length arrays) | `(area_m2, perimeter_m)` (`float`, CCW positive) |
| `geodesic_nearest_on_path` | `(lats, lons, lat3, lon3)` (`M >= 2` polyline + scalar or broadcast array query) | `(leg_index, xtd_m, atd_m)` (`-1, nan, nan` if invalid) |
| `rhumb_nearest_on_path` | `(lats, lons, lat3, lon3)` (`M >= 2` polyline + scalar or broadcast array query) | `(leg_index, xtd_m, atd_m)` (`-1, nan, nan` if invalid) |
| `geodesic_intersect` | `(lat1, lon1, azi1, lat2, lon2, azi2, *, threads=None)` (scalars or broadcast arrays) | `(lat, lon, s1, s2)` (`nan` lanes if collinear/divergent) |
| `geodesic_intersections_within` | `(lat1, lon1, azi1, lat2, lon2, azi2, s1_max, s2_max, *, s1_min=0.0, s2_min=0.0, sum_max=None, max_hits=1024)` (scalars) | `(lats, lons, s1, s2)` 1-D `FloatArray`s (up to `max_hits` hits sorted by ascending $s_1$) |
| `geodesic_segment_intersect` | `(lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4, *, threads=None)` (scalars or broadcast arrays) | `(lat, lon, s1, s2)` (`nan` lanes if miss/degenerate/collinear) |
| `geodesic_rhumb_intersect` | `(lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, *, threads=None)` (scalars or broadcast arrays) | `(lat, lon, s_geod, s_rhumb)` minimizing $\lvert s_g \rvert + \lvert s_r \rvert$ (`nan` lanes if disjoint/collinear/invalid) |
| `geodesic_rhumb_intersect_scalar` | `(lat_g, lon_g, azi_g, lat_r, lon_r, azi_r)` (scalars) | `tuple[float, float, float, float]` (`lat, lon, s_geod, s_rhumb`) |
| `geodesic_rhumb_intersect_next` | `(lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_min=0.0, *, threads=None)` (scalars or broadcast arrays) | `(lat, lon, s_geod, s_rhumb)` (earliest crossing with $s_g \ge s_{g,\min}$; `nan` lanes if disjoint/collinear/invalid) |
| `geodesic_rhumb_intersect_next_scalar` | `(lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_min=0.0)` (scalars) | `tuple[float, float, float, float]` (`lat, lon, s_geod, s_rhumb`) |
| `geodesic_rhumb_intersections_within` | `(lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_max, *, s_geod_min=0.0, s_rhumb_max=None, max_hits=1024)` (scalars) | `(lats, lons, s_geod, s_rhumb)` 1-D `FloatArray`s (up to `max_hits` hits sorted by ascending $(s_g, \lvert s_r \rvert)$) |
| `geodesic_rhumb_segment_intersect` | `(lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2, *, threads=None)` (scalars or broadcast arrays) | `(lat, lon, s_geod, s_rhumb)` (first crossing, smallest $s_g \in [0, L_g]$) |
| `geodesic_rhumb_segment_intersect_scalar` | `(lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2)` (scalars) | `tuple[float, float, float, float]` (first crossing) |
| `geodesic_rhumb_segment_intersections` | `(lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2)` (scalars) | `(lats, lons, s_geod, s_rhumb)` 1-D `FloatArray`s (`0..3` hits sorted by ascending $s_g$) |

### Custom Ellipsoids, Stateful Primitives & Runtime Configuration

| API | Inputs / Methods | Outputs |
| :--- | :--- | :--- |
| `Ellipsoid(a, f, *, name="")` | `.from_inv_f(a, inv_f, *, name="")`, `.rhumb_{inverse,direct,distance,azimuth}(..., *, out=None, threads=None)` (NumPy, optional Numba, optional Rust & Array API), `.rhumb_*_scalar`, `.rhumb_polygon_area_perimeter(lats, lons)`, `.geodesic_{inverse,direct,distance,azimuth}` (NumPy, optional `pyproj`, optional Rust & Array API), `.geodesic_*_scalar`, `.geodesic_polygon_area_perimeter(lats, lons)`, properties `.a`, `.b`, `.f`, `.n`, `.e2`, `.rq`, `.is_sphere`, `.name` | Immutable ellipsoid (`\|f\| <= 0.01`, exact `f == 0` sphere) |
| Presets (`WGS84`, `GRS80`, `NAD83`, `CLARKE1866`, `FAI_SPHERE`, `MARS`, `MOON`) | Pre-instantiated `Ellipsoid` constants | Ready-to-use immutable `Ellipsoid` instances |
| `RhumbLine(lat1, lon1, azi)` | `.from_inverse(...)`, `.position(s12)`, `.position_scalar(s12)`, `.sample_uniform(n_points, del_s, *, include_start=False)` | `(RhumbLine, s12)` / `(lat2, lon2)` / `(lats, lons)` |
| `GeodesicLine(lat1, lon1, azi1)` | `.from_inverse(...)`, `.position(s12)`, `.position_scalar(s12)`, `.sample_uniform(n_points, del_s, *, include_start=False)` | `(GeodesicLine, s12)` / `(lat2, lon2, azi2)` / `(lats, lons)` |
| `RhumbPoint(lat, lon)` | `.inverse_to(other)`, `.distance_to(other)`, `.azimuth_to(other)` | `(azi, s12)` / `s12` / `azi` (native `float`) |
| `RhumbPointTable(lats, lons)` | `.distance_edges(u_idx, v_idx, *, out=None, threads=None)`, `.inverse_edges(u_idx, v_idx, *, out=None, threads=None)`, `.azimuth_edges(u_idx, v_idx, *, out=None, threads=None)`, `.distance_from(u, v_idx, *, out=None, threads=None)`, `.inverse_from(u, v_idx, *, out=None, threads=None)`, `.azimuth_from(u, v_idx, *, out=None, threads=None)`, `.pdist(*, condensed=False, out=None, threads=None)`, `.cdist(other, *, out=None, threads=None)`, `.within_radius(lat, lon, radius_m, *, metric="rhumb")`, `.nearest_k(lat, lon, k, *, metric="rhumb")`, `.lats`, `.lons`, `.state` (`(V, 11)` read-only) | `FloatArray`, `(azi, s12)`, or `(indices, distances)` |
| `get_backend()` / `set_backend(backend, *, parallel=None, parallel_threshold=None)` | `backend`: `"numpy"` \| `"numba"` \| `"rust"` \| `"auto"` (`"numpy"` sets zero-`pyproj` `("numpy", "numpy")`; `"numba"` sets `("numba", "pyproj"` if installed else `"numpy")`; `"auto"` resolves `"rust" -> "numba" -> "numpy"` for rhumb and `"rust" -> optional "pyproj" -> "numpy"` for geodesic) | Active backend name / `None` |
| `backend(backend, *, parallel=None, parallel_threshold=None)` | `with dromic.backend(...):` (switches rhumb & geodesic atomically) | Unified thread- and asyncio-task-scoped context manager |
| `get_rhumb_backend()` / `set_rhumb_backend(backend, *, parallel=None, parallel_threshold=None)` | `backend: RhumbBackend` (`"numpy"` \| `"numba"` \| `"rust"`) | Active rhumb backend name / `None` |
| `rhumb_backend(backend, *, parallel=None, parallel_threshold=None)` | `with dromic.rhumb_backend(...):` | Thread- and asyncio-task-scoped rhumb context manager |
| `get_geodesic_backend()` / `set_geodesic_backend(backend, *, parallel=None, parallel_threshold=None)` | `backend: GeodesicBackend` (`"numpy"` \| `"pyproj"` \| `"rust"`) | Active geodesic backend name / `None` |
| `geodesic_backend(backend, *, parallel=None, parallel_threshold=None)` | `with dromic.geodesic_backend(...):` | Thread- and asyncio-task-scoped geodesic context manager |
| `get_numba_parallel()` / `set_numba_parallel(enabled, *, threshold=512)` | Boolean + element threshold (`>= 1`) | `(enabled, threshold)` / `None` |
| `get_rhumb_threads()` / `set_rhumb_threads(workers, *, threshold=32_768)` | Pure-NumPy worker thread count (`>= 1`) + threshold (`>= 1`) | `(workers, threshold)` / `None` |
| `get_geodesic_threads()` / `set_geodesic_threads(workers, *, threshold=16_384)` | Geodesic worker thread count (`>= 1`) + threshold (`>= 1`) | `(workers, threshold)` / `None` |

### `dromic.numba` `@njit`-Callable Device Submodule (15 Exports)

Import `dromic.numba` (requires `dromic[numba]`) to call `dromic` kernels directly inside user `@numba.njit` functions with zero Python-to-JIT FFI overhead (all scalar/packed kernels are `@numba.njit(fastmath=False, cache=True)`):

| Export (`dromic.numba.*`) | Signature | Return |
| :--- | :--- | :--- |
| `rhumb_inverse_scalar` | `(lat1: float, lon1: float, lat2: float, lon2: float)` | `tuple[float, float]` (`azi, s12`) |
| `rhumb_direct_scalar` | `(lat1: float, lon1: float, azi: float, s12: float)` | `tuple[float, float]` (`lat2, lon2`) |
| `rhumb_distance_scalar` | `(lat1: float, lon1: float, lat2: float, lon2: float)` | `float` (`s12`) |
| `rhumb_azimuth_scalar` | `(lat1: float, lon1: float, lat2: float, lon2: float)` | `float` (`azi`) |
| `pack_ellipsoid` | `(ellipsoid: Ellipsoid)` | Read-only `(29,)` `float64` ellipsoid parameter buffer |
| `rhumb_inverse_ellipsoid_scalar` | `(lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: FloatArray)` | `tuple[float, float]` (`azi, s12`) |
| `rhumb_direct_ellipsoid_scalar` | `(lat1: float, lon1: float, azi: float, s12: float, ell_buf: FloatArray)` | `tuple[float, float]` (`lat2, lon2`) |
| `rhumb_distance_ellipsoid_scalar` | `(lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: FloatArray)` | `float` (`s12`) |
| `rhumb_azimuth_ellipsoid_scalar` | `(lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: FloatArray)` | `float` (`azi`) |
| `pack_rhumb_line` | `(lat1: float, lon1: float, azi: float)` | Read-only `(17,)` `float64` state |
| `pack_rhumb_point` | `(lat: float, lon: float)` | Read-only `(11,)` `float64` state |
| `rhumb_line_position_packed` | `(s12: float, state: FloatArray)` | `tuple[float, float]` (`lat2, lon2`) |
| `rhumb_point_inverse_packed` | `(s1: FloatArray, s2: FloatArray)` | `tuple[float, float]` (`azi, s12`) |
| `rhumb_point_distance_packed` | `(s1: FloatArray, s2: FloatArray)` | `float` (`s12`) |
| `rhumb_point_azimuth_packed` | `(s1: FloatArray, s2: FloatArray)` | `float` (`azi`) |

*(Rows `table.state[i]` from `RhumbPointTable` share the exact `(11,)` layout expected by `rhumb_point_*_packed`. Calling `dromic.numba.rhumb_{inverse,direct,distance,azimuth}_scalar` directly from Python also skips live backend-switch dispatch overhead for lowest `N = 1` Python-to-JIT latency.)*

### `dromic.rust` Direct `METH_FASTCALL` Submodule (58 Exports)

Import `dromic.rust` (requires optional `pip install "dromic[rust]"`) for zero-JIT direct PyO3 `METH_FASTCALL` scalar calls (rhumb, Karney geodesic, and fused geometry) and ISA introspection without Python wrapper dispatch overhead:

| Export (`dromic.rust.*`) | Signature | Return |
| :--- | :--- | :--- |
| `cpu_isa` | `()` | Active runtime SIMD ISA string (`"avx512"`, `"avx2+fma"`, `"neon"`, or `"scalar"`) |
| `rhumb_inverse_scalar` | `(lat1: float, lon1: float, lat2: float, lon2: float)` | `tuple[float, float]` (`azi, s12`) |
| `rhumb_direct_scalar` | `(lat1: float, lon1: float, azi: float, s12: float)` | `tuple[float, float]` (`lat2, lon2`) |
| `rhumb_distance_scalar` | `(lat1: float, lon1: float, lat2: float, lon2: float)` | `float` (`s12`) |
| `rhumb_azimuth_scalar` | `(lat1: float, lon1: float, lat2: float, lon2: float)` | `float` (`azi`) |
| `pack_ellipsoid` | `(ellipsoid: Ellipsoid)` | Read-only `(29,)` `float64` ellipsoid parameter buffer |
| `rhumb_inverse_ellipsoid_scalar` | `(lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: FloatArray)` | `tuple[float, float]` (`azi, s12`) |
| `rhumb_direct_ellipsoid_scalar` | `(lat1: float, lon1: float, azi: float, s12: float, ell_buf: FloatArray)` | `tuple[float, float]` (`lat2, lon2`) |
| `rhumb_distance_ellipsoid_scalar` | `(lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: FloatArray)` | `float` (`s12`) |
| `rhumb_azimuth_ellipsoid_scalar` | `(lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: FloatArray)` | `float` (`azi`) |
| `pack_rhumb_line` | `(lat1: float, lon1: float, azi: float)` | Read-only `(17,)` `float64` state |
| `pack_rhumb_point` | `(lat: float, lon: float)` | Read-only `(11,)` `float64` state |
| `rhumb_line_position_packed` | `(s12: float, state: FloatArray)` | `tuple[float, float]` (`lat2, lon2`) |
| `rhumb_point_inverse_packed` | `(s1: FloatArray, s2: FloatArray)` | `tuple[float, float]` (`azi, s12`) |
| `rhumb_point_distance_packed` | `(s1: FloatArray, s2: FloatArray)` | `float` (`s12`) |
| `rhumb_point_azimuth_packed` | `(s1: FloatArray, s2: FloatArray)` | `float` (`azi`) |
| `geodesic_inverse_scalar` | `(lat1: float, lon1: float, lat2: float, lon2: float)` | `tuple[float, float, float]` (`azi1, azi2, s12`) |
| `geodesic_direct_scalar` | `(lat1: float, lon1: float, azi1: float, s12: float)` | `tuple[float, float, float]` (`lat2, lon2, azi2`) |
| `geodesic_distance_scalar` | `(lat1: float, lon1: float, lat2: float, lon2: float)` | `float` (`s12`) |
| `geodesic_azimuth_scalar` | `(lat1: float, lon1: float, lat2: float, lon2: float)` | `float` (`azi1`) |
| `geodesic_inverse_ellipsoid_scalar` | `(lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: FloatArray)` | `tuple[float, float, float]` (`azi1, azi2, s12`) |
| `geodesic_direct_ellipsoid_scalar` | `(lat1: float, lon1: float, azi1: float, s12: float, ell_buf: FloatArray)` | `tuple[float, float, float]` (`lat2, lon2, azi2`) |
| `geodesic_distance_ellipsoid_scalar` | `(lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: FloatArray)` | `float` (`s12`) |
| `geodesic_azimuth_ellipsoid_scalar` | `(lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: FloatArray)` | `float` (`azi1`) |
| `geodesic_inverse_full_scalar` | `(lat1: float, lon1: float, lat2: float, lon2: float)` | `tuple[float, ...]` (`azi1, azi2, s12, a12, m12, M12, M21, S12`) |
| `geodesic_inverse_full_ellipsoid_scalar` | `(lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: FloatArray)` | `tuple[float, ...]` (`azi1, azi2, s12, a12, m12, M12, M21, S12`) |
| `pack_geodesic_line` | `(lat1: float, lon1: float, azi1: float)` | Read-only `(36,)` `float64` geodesic line state |
| `geodesic_line_position_packed` | `(s12: float, state: FloatArray)` | `tuple[float, float, float]` (`lat2, lon2, azi2`) |
| `geodesic_intersect_scalar` | `(lat1, lon1, azi1, lat2, lon2, azi2)` | `tuple[float, float, float, float]` (`lat, lon, s1, s2`) |
| `geodesic_intersections_within_scalar` | `(lat1, lon1, azi1, lat2, lon2, azi2, s1_max, s2_max, s1_min: float = 0.0, s2_min: float = 0.0, sum_max: float \| None = None, max_hits: int = 1024)` | `tuple[FloatArray, FloatArray, FloatArray, FloatArray]` (all hits sorted by ascending $s_1$) |
| `geodesic_segment_intersect_scalar` | `(lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4)` | `tuple[float, float, float, float]` (`lat, lon, s1, s2`) |
| `geodesic_rhumb_intersect_scalar` | `(lat_g, lon_g, azi_g, lat_r, lon_r, azi_r)` | `tuple[float, float, float, float]` (`lat, lon, s_geod, s_rhumb`) |
| `geodesic_rhumb_intersect_next_scalar` | `(lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_min: float = 0.0)` | `tuple[float, float, float, float]` (earliest hit with $s_g \ge s_{g,\min}$) |
| `geodesic_rhumb_intersections_within_scalar` | `(lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_max, s_geod_min: float = 0.0, s_rhumb_max: float \| None = None, max_hits: int = 1024)` | `tuple[FloatArray, FloatArray, FloatArray, FloatArray]` (all hits sorted by ascending $(s_g, \lvert s_r \rvert)$) |
| `geodesic_rhumb_segment_intersect_scalar` | `(lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2)` | `tuple[float, float, float, float]` (`lat, lon, s_geod, s_rhumb`) |
| `geodesic_rhumb_segment_intersections_scalar` | `(lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2)` | `tuple[FloatArray, FloatArray, FloatArray, FloatArray]` (`0..3` hits sorted by `s_geod`) |
| `geodesic_cross_track_scalar` | `(lat1, lon1, lat2, lon2, lat3, lon3, clamp: bool = False)` | `tuple[float, float]` (`xtd, atd`) |
| `rhumb_cross_track_scalar` | `(lat1, lon1, lat2, lon2, lat3, lon3, clamp: bool = False)` | `tuple[float, float]` (`xtd, atd`) |
| `geodesic_nearest_on_path_scalar` | `(lats: ArrayLike, lons: ArrayLike, lat3: float, lon3: float)` | `tuple[int, float, float]` (`leg_index, xtd_m, atd_m`) |
| `rhumb_nearest_on_path_full_scalar` | `(lats: ArrayLike, lons: ArrayLike, lat3: float, lon3: float)` | `tuple[int, float, float]` (`leg_index, xtd_m, atd_m`) |
| `rhumb_intersect_scalar` | `(lat1, lon1, azi1, lat2, lon2, azi2)` | `tuple[float, float, float, float]` (`lat, lon, s1, s2`) |
| `rhumb_segment_intersect_scalar` | `(lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4)` | `tuple[float, float, float, float]` (`lat, lon, s1, s2`) |
| `rhumb_segment_intersections_scalar` | `(lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4)` | `tuple[FloatArray, FloatArray, FloatArray, FloatArray]` (`0..2` hits sorted by `s1`) |
| `geodetic_to_ecef_scalar` | `(lat: float, lon: float, h: float)` | `tuple[float, float, float]` (`x, y, z` meters) |
| `ecef_to_geodetic_scalar` | `(x: float, y: float, z: float)` | `tuple[float, float, float]` (`lat_deg, lon_deg, h_m`) |
| `ecef_to_enu_scalar` | `(x, y, z, lat0, lon0, h0)` | `tuple[float, float, float]` (`east, north, up` meters) |
| `enu_to_ecef_scalar` | `(e, n, u, lat0, lon0, h0)` | `tuple[float, float, float]` (`x, y, z` meters) |
| `geodetic_to_enu_scalar` | `(lat, lon, h, lat0, lon0, h0)` | `tuple[float, float, float]` (`east, north, up` meters) |
| `enu_to_geodetic_scalar` | `(e, n, u, lat0, lon0, h0)` | `tuple[float, float, float]` (`lat_deg, lon_deg, h_m`) |
| `geodetic_to_ned_scalar` | `(lat, lon, h, lat0, lon0, h0)` | `tuple[float, float, float]` (`north, east, down` meters) |
| `ned_to_geodetic_scalar` | `(n, e, d, lat0, lon0, h0)` | `tuple[float, float, float]` (`lat_deg, lon_deg, h_m`) |
| `geodetic_to_aer_scalar` | `(lat, lon, h, lat0, lon0, h0)` | `tuple[float, float, float]` (`azi_deg, elev_deg, slant_range_m`) |
| `aer_to_geodetic_scalar` | `(azi, elev, slant_range, lat0, lon0, h0)` | `tuple[float, float, float]` (`lat_deg, lon_deg, h_m`) |
| `geodetic_line_of_sight_scalar` | `(lat1, lon1, h1, lat2, lon2, h2)` | `tuple[bool, float, float]` (`visible, clearance_m, slant_range_m`) |
| `ray_ellipsoid_intersect_scalar` | `(lat0, lon0, h0, azi, elev)` | `tuple[float, float, float]` (`lat_deg, lon_deg, slant_range_m`) |
| `geodetic_horizon_scalar` | `(lat, lon, h, azi)` | `tuple[float, float, float]` (`slant_range_m, ground_dist_m, dip_deg`) |
| `geodesic_cpa_scalar` | `(lat1, lon1, azi1, speed1, lat2, lon2, azi2, speed2, t_min=0.0, t_max=None)` | `tuple[float, ...]` (`t_cpa_s, dist_m, lat1, lon1, lat2, lon2`) |
| `rhumb_cpa_scalar` | `(lat1, lon1, azi1, speed1, lat2, lon2, azi2, speed2, t_min=0.0, t_max=None)` | `tuple[float, ...]` (`t_cpa_s, dist_m, lat1, lon1, lat2, lon2`) |

*(All `pack_*` buffers share the exact binary layouts used by `dromic._lines`, `dromic._ellipsoid`, and `dromic.numba`, so `RhumbPointTable`, `RhumbPoint`, `RhumbLine`, `GeodesicLine`, and `Ellipsoid` instances interoperate transparently across backends.)*

## Mathematical Symbology & Coordinate, Unit, and Angle Rules

### Unified Symbology

Mathematical notation across `dromic` documentation aligns strictly with Table 1 of the companion manuscript ([loxodrome-orthodrome.md](loxodrome-orthodrome.md) / `paper/loxodrome_orthodrome_intersection.tex`) and [derivation.md](derivation.md). Analytical angles ($\phi, \beta, \chi, \mu, \lambda, \Lambda, \alpha_g, \alpha_r, \alpha_0, \sigma, \epsilon, \delta$) are in **radians**; API degree-valued inputs and outputs carry the subscript $\mathrm{deg}$ (e.g., $\phi_{\mathrm{deg}}, \lambda_{\mathrm{deg}}, \alpha_{\mathrm{deg}}$).

| Symbol | Quantity | API Correspondence / Domain |
| :--- | :--- | :--- |
| $a, b, f, n$ | Equatorial & polar semi-axes ($b = a(1 - f)$), flattening $f = (a - b)/a$, third flattening $n = f/(2 - f)$ | `Ellipsoid.{a, b, f, n}`; $\lvert f \rvert \le 0.01$ |
| $e, e', R_q$ | First eccentricity ($e^2 = f(2 - f)$), second eccentricity ($e'^2 = e^2 / (1 - e^2)$), rectifying radius $R_q$ | `Ellipsoid.{e2, rq}` |
| $M(\phi), N(\phi), R_\parallel(\phi)$ | Meridional radius, prime-vertical radius, parallel circle radius $R_\parallel(\phi) = N(\phi)\cos\phi = a\cos\beta$ | Internal radii (meters) |
| $\phi, \beta, \chi, \mu, \psi$ | Geodetic, reduced (parametric), conformal, rectifying, and Mercator isometric latitudes | `lat` ($\phi_{\mathrm{deg}} \in [-90^\circ, 90^\circ]$) |
| $\lambda, \Lambda$ | Wrapped longitude in $[-\pi, \pi)$ and continuous unwrapped longitude in $\mathbb{R}$ ($\Lambda_g, \Lambda_r$) | `lon` ($\lambda_{\mathrm{deg}} \in [-180^\circ, 180^\circ)$ out) |
| $\alpha_g, \alpha_r, \alpha_0$ | Clockwise azimuth from true North along geodesic $\gamma_g$, loxodrome $\gamma_r$, and equator | `azi`, `azi1`, `azi2`, `azi_g`, `azi_r` ($[0^\circ, 360^\circ)$) |
| $\sigma, s_g, s_r, J$ | Auxiliary-sphere arc length ($\sigma = \sigma_1 + \sigma_{12}$), signed geodesic/loxodrome arc lengths, objective $J = \lvert s_g \rvert + \lvert s_r \rvert$ | `s12`, `s_geod`, `s_rhumb` (meters) |
| $k, \epsilon, \delta$ | Unwrapped Mercator sheet wrap index $k \in \mathbb{Z}$ (distinct from Karney's $k_{\mathrm{geod}}^2 = e'^2\cos^2\alpha_0$), loxodrome bearing clearance $\epsilon = \lvert \pi/2 - \lvert \alpha_r \rvert \rvert = \arcsin\lvert \cos\alpha_r \rvert$, transverse/polar clearance $\delta$ | Internal sheet & conditioning parameters |

### Coordinate, Unit, and Angle Rules

1. **Latitude First:** Every signature places latitude before longitude (`lat, lon`), including `(M, 2)` arrays in `*_cdist` / `*_pdist`. Coordinates stay latitude-first end to end in both native `"numpy"` and `"rust"` geodesic modes; only the optional `"pyproj"` mode (delegating to PROJ's C port of GeographicLib) swaps internally to match `pyproj.Geod`'s `(lon, lat)` order.
2. **Reference Ellipsoid:** Top-level functions operate on WGS84 ($a = 6\,378\,137.0\ \mathrm{m}$, $1/f = 298.257223563$) with zero dispatch overhead. Custom bodies use `Ellipsoid(a, f)` / `Ellipsoid.from_inv_f(a, inv_f)` or presets (`WGS84`, `GRS80`, `NAD83`, `CLARKE1866`, `FAI_SPHERE`, `MARS`, `MOON`), supporting oblate ($f > 0$), exact spherical ($f = 0$, Clenshaw-free), and prolate ($f < 0$) ellipsoids with $\lvert f \rvert \le 0.01$ (`ValueError` otherwise).
3. **Units:** Degrees in, degrees out ($\phi_{\mathrm{deg}}, \lambda_{\mathrm{deg}}, \alpha_{\mathrm{deg}}$); distances `s12`, `s_geod` ($s_g$), `s_rhumb` ($s_r$), `xtd`, `atd`, `del_s`, and perimeters in meters (`float64`); polygon areas in square meters ($\mathrm{m}^2$). Small numerical errors in documentation are always spelled out in **nanometers** ($10^{-9}\ \mathrm{m}$, never abbreviated to avoid ambiguity with nautical miles `nmi`).
4. **Azimuth Range (`[0, 360)`):** Clockwise from true North ($0^\circ$ = North, $90^\circ$ = East, $180^\circ$ = South, $270^\circ$ = West). IEEE 754 negative-tiny wrap edge cases (e.g., `-1e-17 % 360.0 == 360.0`) and `-0.0` are canonicalized to `+0.0`.
5. **Geodesic `azi2` Convention:** Forward azimuth at the destination (`return_back_azimuth=False` in `pyproj.Geod`, matching Karney 2013 $\alpha_2$), so `azi1 == azi2` along equator and meridian legs, matching rhumb courses.
6. **Exact Longitude Wrapping (`[-180, 180)` up to `±DBL_MAX`):** Input longitudes accept any finite degree value up to `±DBL_MAX` ($\pm 1.797 \times 10^{308}$). Shortest longitude differences $\Delta\lambda_{\mathrm{deg}}$ follow GeographicLib 2.0+ `Math::AngDiff` with exact IEEE 754 `remainder(..., 360.0)` (preserving $\pm 180^\circ$ sign so $0^\circ \to +180^\circ$ goes East and $0^\circ \to -180^\circ$ goes West). Output longitudes `lon2` are normalized into $[-180^\circ, 180^\circ)$ with canonical `+0.0`, preserving all 53 mantissa bits in $[-180^\circ, 180^\circ)$ and pre-reducing both `lon1` and `dlon_deg` before addition.
7. **Polygons, Cross-Track, Clamping, Polyline Nearest, Spatial Queries & Geodesic Intersection Conventions:**
   * **`geodesic_polygon_area_perimeter` / `rhumb_polygon_area_perimeter` (and `Ellipsoid.*`):** Both close polygons implicitly, use 106-bit Dekker/Shewchuk compensated accumulation with prime-meridian winding parity, and return `(area_m2, perimeter_m)` with **counter-clockwise positive area** reduced into $(-A_0/2, A_0/2]$ ($A_0 = 4\pi c^2$). Degenerate vertex counts return `(0.0, 0.0)` for `M <= 1` and `(0.0, 2 * s12)` for `M == 2`; any domain-invalid vertex ($\lvert \phi_{\mathrm{deg}} \rvert > 90^\circ$ or non-finite) returns `(NaN, NaN)`. `rhumb_polygon_area_perimeter` implements Karney (2024b) exact $O(n^6)$ rhumb-area Fourier integrals (`< 1e-2 m²` vs. 65-digit Gauss–Legendre across global, tiny, antimeridian, polar-cap, pole-lune, and custom-ellipsoid polygons).
   * **`geodesic_cross_track` / `rhumb_cross_track`:** Returns `(xtd, atd)` in meters for query point `(lat3, lon3)` relative to the reference track `1 -> 2`. `xtd` is signed geodesic distance (**positive to starboard/right**, **negative to port/left**, canonical `+0.0`); `atd` is signed along-track distance from `(lat1, lon1)`. `geodesic_cross_track` considers half a revolution of the geodesic on both sides of `(lat1, lon1)`. An oblique rhumb line winds around the poles infinitely often. There the turns next to the segment count, on which the longitude of the query point lies at most half a revolution before the first point of the segment or behind the second one, and all turns only if a pole is nearer than those. With `clamp=True` the result belongs to the **nearest point of the segment itself**. This is the nearer endpoint `min(dist(P1, P3), dist(P2, P3))` if the foot falls outside `[0, s12]`. Coincident `(lat3, lon3) == (lat1, lon1)` returns `(0.0, 0.0)`; degenerate zero-length legs (`s12 == 0`) or invalid inputs return `(NaN, NaN)`. Both `geodesic_cross_track` and `rhumb_cross_track` accept `threads=` to parallelize batch execution (`0 ULP` parity).
   * **`geodesic_nearest_on_path` / `rhumb_nearest_on_path(lats, lons, lat3, lon3)`:** Accepts a scalar or NumPy-broadcast array of query points `(lat3, lon3)` against a finite polyline (`M >= 2`). Uses provable 3-D ECEF chord-sagitta prefiltering (zero false pruning) before evaluating clamped cross-track across surviving legs, returning `(leg_index, xtd_m, atd_m)` minimizing `abs(xtd_m)` (`int, float, float` for scalars; `(NDArray[np.intp], FloatArray, FloatArray)` for arrays; `-1, nan, nan` on invalid queries or polylines with no valid finite leg).
   * **`geodesic_intersect` / `geodesic_segment_intersect`:** Support both scalar and NumPy-broadcast array inputs (`threads=` parallelizes large batches with `0 ULP` parity). `geodesic_intersect` returns `(lat, lon, s1, s2)` minimizing $\lvert s_1 \rvert + \lvert s_2 \rvert$ (`NaN` lanes for invalid input or collinear/coincident geodesics, $\lVert \mathbf{n}_1 \times \mathbf{n}_2 \rVert \le 10^{-12}$). Both lengths lead to the same point, also for very small angles. `geodesic_segment_intersect` accepts crossings within $[-10^{-6}\ \mathrm{m}, L + 10^{-6}\ \mathrm{m}]$ (clamped into $[0, L]$ at exact endpoints) and returns `NaN` on misses, degenerate legs, or overlaps. An end that both segments share exactly is their crossing at every angle above the limit of $10^{-12}$, with exactly the given coordinates and the lengths up to it.
   * **`geodesic_intersections_within`:** Returns all crossings of two geodesics with $s_1 \in [s_{1,\min}, s_{1,\max}]$ and $s_2 \in [s_{2,\min}, s_{2,\max}]$, sorted by $s_1$. With `sum_max` they also satisfy $\lvert s_1\rvert + \lvert s_2\rvert \le s_{\max}$, a limit for their distance from the two given points. The ends of the ranges belong to them, with a tolerance of $10^{-6}\ \mathrm{m}$. If there are more than `max_hits` crossings, the ones with the smallest $s_1$ are returned. For two descriptions of the same geodesic these are the places where it crosses itself. Invalid coordinates, empty ranges, and lengths beyond $10^{12}\ \mathrm{m}$ give empty arrays. The list is complete ([derivation](derivation.md), Section 6.2.1).
   * **`RhumbPointTable.within_radius` / `nearest_k`:** Uses a lazy thread-safe `(V, 3)` ECEF chord lower-bound prefilter ($\lVert P - Q \rVert_{\mathrm{ECEF}} \le d_{\mathrm{geod}} \le d_{\mathrm{rhumb}}$, zero false negatives) with `metric="rhumb"` (default) or `metric="geodesic"`. Returns `(indices, distances)` sorted by ascending distance with deterministic ascending vertex-index tie-breaks. Raises `ValueError` for invalid `metric`, negative `k`, or `bool` `k`; returns empty `(intp[], float64[])` arrays for empty tables, `k == 0`, `radius_m < 0`, or invalid (`NaN`/`Inf`/$\lvert \phi_{\mathrm{deg}} \rvert > 90^\circ$) query coordinates.

### Loxodrome–Orthodrome Intersection Contract

All five public functions (`geodesic_rhumb_intersect`, `geodesic_rhumb_intersect_next`, `geodesic_rhumb_intersections_within`, `geodesic_rhumb_segment_intersect`, `geodesic_rhumb_segment_intersections`) plus their `_scalar` and direct `dromic.rust.*_scalar` variants share one unified algorithm in unwrapped conformal Mercator coordinates $(\Lambda, \psi)$ parameterized by auxiliary-sphere arc length $\sigma$, using pole-safe closed-form $\psi(\phi)$, Clairaut critical-point partitioning ($\cos\sigma = q = \tan\alpha_0\cot\alpha_r$), sequential 106-bit Dekker sheet arithmetic, and the $\ell_2$-optimal loxodrome arc-length branch switch ($\bar{R} \ge 2 R_\parallel(\phi_2)\sin^2\alpha_r$) backed by a 106-bit perpendicular Mercator and meridional-arc consistency gate ($\le 1\ \mathrm{micrometer}$). See [loxodrome-orthodrome.md](loxodrome-orthodrome.md) for the theorems and `paper/loxodrome_orthodrome_intersection.tex` for full proofs.

* **Input / Output Conventions & Determinism:**
  * Coordinates and azimuths are in degrees (`lat_g, lon_g, azi_g, lat_r, lon_r, azi_r` for line queries; `lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2` for finite segments); arc-length bounds (`s_geod_min`, `s_geod_max`, `s_rhumb_max`) and returned signed distances `(s_geod, s_rhumb)` ($s_g, s_r$) are in meters.
  * Returned coordinates satisfy $\phi_{\mathrm{deg}} \in [-90^\circ, 90^\circ]$ and wrapped $\lambda_{\mathrm{deg}} \in [-180^\circ, 180^\circ)$ with canonical `+0.0`.
  * Vectorized functions (`geodesic_rhumb_intersect`, `geodesic_rhumb_intersect_next`, `geodesic_rhumb_segment_intersect`) support full NumPy broadcasting, `MaskedArray` (`masked -> NaN`), and `threads=` with bit-exact `0 ULP` `1T == MT` parity; all-scalar / 0-D inputs return native Python `tuple[float, float, float, float]`.
* **Unbounded Closest Crossing (`geodesic_rhumb_intersect[_scalar]`):**
  * Minimizes Karney's proximity objective $J(s_g, s_r) = \lvert s_g \rvert + \lvert s_r \rvert$ globally over all revolutions and Mercator sheets $k \in \mathbb{Z}$. The search proceeds from the origin of the geodesic in both directions and stops at $\lvert s_g \rvert \ge J_{\mathrm{best}} - s_{r,\min}$. On each piece where the sheet coordinate and $J$ are both monotone, the first integer names the only candidate sheet (Theorem 6), so the time does not depend on the number of wraps. The crossing itself is a quotient of two sums over 16 points of the geodesic (Theorem 8). The Rust backend takes one step from a single point instead, if two checks prove that its error is below `9e-18` rad (Theorem 9).
  * **Global-optimality scope & exclusions (Theorems 5 and 6):** Certified global optimality over $\mathbb{R} \times \mathbb{Z}$ applies to **non-meridian, non-equatorial geodesics** ($\sin\alpha_0 \neq 0$, $\cos\alpha_0 > 0$) paired with **non-parallel loxodromes** ($\cos\alpha_r \neq 0$) on $\lvert f \rvert \le 0.01$. Exact meridian geodesics ($\lvert \sin\alpha_0 \rvert \le 10^{-15}$), equatorial geodesics ($\cos\alpha_0 \le 10^{-15}$), and parallel loxodromes ($\cos\alpha_r = 0$) are handled by dedicated closed-form analytical branches (for example, a parallel outside $[-\phi_{\max}, \phi_{\max}]$ is disjoint and returns `NaN`).
* **Forward Next Crossing (`geodesic_rhumb_intersect_next[_scalar]`):**
  * Returns the earliest intersection along the geodesic satisfying $s_g \ge s_{g,\min}$ (default `0.0`), using a **`30 nanometers`** ($\tau_{\mathrm{next}} = 3 \cdot 10^{-8}\ \mathrm{m}$) lower-boundary inclusion tolerance (accepted hits slightly below $s_{g,\min}$ clamp to $s_{g,\min}$) and a `1 nanometer` tie-break tolerance (crossings within `1 nanometer` in $s_g$ prefer smaller $\lvert s_r \rvert$).
  * If both curves start at the same point and $s_{g,\min} \le 0$, this point is a crossing with $s_g = s_r = 0$ at any angle between the curves. It is the result unless another crossing lies between $s_{g,\min}$ and 0.
  * Takes the first sheet after the effective boundary $\sigma_{\mathrm{eff}} = \max(\mathrm{lo},\, \sigma(s_{g,\min} - \tau_{\mathrm{next}}))$ on each piece, in the same time for all bearings, across the full `binary64` representable sheet range $\lvert K \rvert \le 4.5 \times 10^{15}$ (supporting non-parallel loxodromes down to bearing clearance $\epsilon_{\mathrm{deg}} \gtrsim 10^{-13\,\circ}$).
* **Bounded Arc-Length Enumeration (`geodesic_rhumb_intersections_within`):**
  * Enumerates crossings satisfying $s_{g,\min} \le s_g \le s_{g,\max}$ (default `s_geod_min=0.0`, optional symmetric filter $\lvert s_r \rvert \le s_{r,\max}$) using a **`1 micrometer`** ($\tau_{\mathrm{seg}} = 10^{-6}\ \mathrm{m}$) boundary inclusion tolerance (clamping $s_g$ into $[s_{g,\min}, s_{g,\max}]$) and **`10 micrometers`** ($\tau_{\mathrm{dedup}} = 10^{-5}\ \mathrm{m}$) shared-boundary deduplication. If both curves start at the same point and the range includes 0, this point is reported once with $s_g = s_r = 0$, at any angle between the curves.
  * **Ordering & `max_hits` truncation semantics:** Returns four 1-D `float64` `ndarray`s `(lats, lons, s_geod, s_rhumb)` sorted by ascending `(s_geod, abs(s_rhumb))` and capped at `max_hits` (default `1024`). Sheet stepping starts exactly at $\sigma(s_{g,\min} - \tau_{\mathrm{seg}})$, ends at $\sigma(s_{g,\max} + \tau_{\mathrm{seg}})$, and advances monotonically, guaranteeing the exact earliest prefix (so `max_hits=1` runs in $O(1)$ time even on tightly wound spirals). Passing a negative or `bool` `max_hits` raises `ValueError`; `max_hits == 0`, `s_geod_max < s_geod_min`, negative/non-finite `s_rhumb_max`, or domain-invalid inputs return empty `(0,)` arrays.
* **Finite Segments (`geodesic_rhumb_segment_intersect[_scalar]` & `geodesic_rhumb_segment_intersections`):**
  * By Theorem 2, a non-collinear shortest geodesic segment ($\sigma_{12} \le \pi$, $\lvert \Delta\Lambda_g \rvert \le \pi$) and shortest loxodrome segment ($\lvert \Delta\Lambda_r \rvert \le \pi$) intersect **0, 1, 2** (e.g., an arched single-hemisphere geodesic against a parallel), or **3 times** (a trans-equatorial S-curve geodesic crossed by an oblique loxodrome).
  * Accepts crossings within **`1 micrometer`** ($\tau_{\mathrm{seg}} = 10^{-6}\ \mathrm{m}$) of segment endpoints ($[-\tau_{\mathrm{seg}}, L + \tau_{\mathrm{seg}}]$ on both curves, clamped into $[0, L_g]$ and $[0, L_r]$) and merges duplicates within **`10 micrometers`** ($\tau_{\mathrm{dedup}} = 10^{-5}\ \mathrm{m}$). An end point that both segments share exactly is reported once at any crossing angle.
  * `geodesic_rhumb_segment_intersections` returns all `0..3` hits as four 1-D `float64` `ndarray`s sorted by strictly ascending $s_g$; `geodesic_rhumb_segment_intersect[_scalar]` returns the **first crossing** (smallest $s_g \in [0, L_g]$).
* **Backward-Error Tangency Snap Band (`20 nanometers`):**
  * At a Clairaut critical point $\sigma_c \in \mathcal{C}$ where the sheet coordinate does not reach the nearest integer $k$, a grazing tangency hit is accepted if and only if the orthogonal surface clearance $d_\perp(\sigma_c) = \lvert F_k(\sigma_c) \rvert R_\parallel(\phi_g(\sigma_c)) \le \tau_{\mathrm{snap}} = 20\ \mathrm{nanometers}$ (`2e-8 m`). This provides a strict backward-error guarantee: every snapped tangency lies within `20 nanometers` of both curves, whereas grazing misses wider than `25 nanometers` produce zero false positives.
* **Polar Dichotomy & Exact-Meridian `20 micrometers` Polar Cutoff:**
  * Non-meridian geodesics ($\sin\alpha_0 \neq 0$) remain strictly within $\lvert \phi \rvert \le \phi_{\max} < 90^\circ$ ($\tan\phi_{\max} = (1 - f)^{-1}\lvert \cot\alpha_0 \rvert$), yielding finite intersections over every compact interval (Theorem 4(b)).
  * Exact meridian geodesics ($\lvert \sin\alpha_0 \rvert \le 10^{-15}$) crossing an oblique loxodrome accumulate countably infinitely many crossings at each pole within finite loxodrome arc length (Theorem 4(a)):
    * In unbounded mode (`geodesic_rhumb_intersect`), crossings within `0.79 nanometers` of a pole ($\lvert \psi_k \rvert > 40$ or $\lvert \phi_k \rvert$ rounding to $90^\circ$ in `binary64`) snap to $(\pm 90^\circ, \lambda_m)$ with exact finite arc lengths $s_g, s_r$ to the pole.
    * In bounded over-pole windows (`geodesic_rhumb_intersections_within`), the window is partitioned chronologically at every pole traversal into half-meridian sub-arcs and enumerated in ascending $s_g$ down to the `binary64` polar representation / `10-micrometer` deduplication cutoff (including the pole itself), certified complete with zero misses or spurious hits down to a **`20 micrometers`** ($2\tau_{\mathrm{dedup}}$) polar cutoff from either pole, subject to `max_hits`.
    * In `next` mode on an exact meridian starting at or within $10^{-13\,\circ}$ of a pole against an oblique loxodrome, returns `NaN` because no well-defined strictly-next crossing exists at the polar accumulation point.
* **Degenerate, Collinear & Endpoint Contracts:**
  * Exact endpoint intersections and T-junctions within `1 micrometer` are accepted and clamped to exact endpoints.
  * Zero-length segments ($L_g = 0$ or $L_r = 0$), collinear overlapping equatorial or meridional lines/segments (infinitely many shared points), disjoint parallels ($\lvert \phi_r \rvert > \phi_{\max}$), oblique or parallel loxodromes anchored at a pole ($\lvert \phi_{r,0} \rvert = 90^\circ$ with $\sin\alpha_r \neq 0$, except against an exact meridian where the pole itself is matched at $s_r = 0$), and domain-invalid inputs ($\lvert \phi_{\mathrm{deg}} \rvert > 90^\circ$, `NaN`, `±Inf`) return all-`NaN` in single-hit APIs (`intersect`, `intersect_next`, `segment_intersect`) and empty `(0,)` arrays in multi-hit APIs (`intersections_within`, `segment_intersections`).
* **Arbitrary Ellipsoid Domain ($\lvert f \rvert \le 0.01$):**
  * Top-level `dromic.geodesic_rhumb_*` functions operate on WGS84; the underlying core engines (`dromic._rhumb_geodesic_intersect` in Python and `dromic_core::geometry::rhumb_geodesic` in Rust) accept any oblate ($f > 0$), spherical ($f = 0$), or prolate ($f < 0$) ellipsoid with $\lvert f \rvert \le 0.01$ (`ValueError` otherwise).

## Broadcasting, `dtype`, `MaskedArray`, `out=`, and Array API

* **NumPy broadcasting & `dtype`:** Inputs broadcast like NumPy ufuncs (`np.broadcast_shapes`); incompatible shapes raise `ValueError`. `float64` and `float32` `ndarray`s pass through promotion zero-copy (staged per tile in NumPy, widened in registers in Numba, or widened via hardware SIMD instructions in Rust); NumPy, Numba, `pyproj`, and Rust outputs are `float64`.
* **`np.ma.MaskedArray` & nullable Arrow mask-to-`NaN` rule:** Any `np.ma.MaskedArray` passed to `dromic` converts masked lanes to `NaN` via `np.ma.filled(..., np.nan)`. Likewise, 1-D nullable Arrow/Polars columns (`__arrow_c_array__` / `__arrow_c_stream__`) pass as zero-copy `float64` views when null-free (`offset == 0`) and map null entries strictly to `NaN` otherwise.
* **Scalar / 0-D inputs return native Python `float`s:** All-scalar or 0-D `ndarray` inputs return native Python `float`s or tuples of `float`s. *(Static typing note: `ArrayInput` maps 0-D `np.array(37.5)` to `FloatArray` in `mypy`, while runtime Tier-3 unboxes 0-D arrays to `float`.)*
* **Preallocated `out=` buffers:** Array calls to `rhumb_{inverse,direct,distance,azimuth}`, `Ellipsoid.rhumb_{inverse,direct,distance,azimuth}`, `geodesic_{inverse,direct,distance,azimuth}`, `*_cdist`, `*_pdist`, `*_cross_track`, and `RhumbPointTable.{*_edges,*_from,pdist,cdist}` accept `out=`. Buffers must be C-contiguous, writeable `np.float64` `ndarray`s matching the expected shape with no overlap between output buffers; inputs aliasing `out` are copied safely before writing. Passing `out=` with scalar or 0-D inputs raises `ValueError`.
* **Arrays of PyTorch, JAX, and other libraries (zero dependencies):** `{rhumb,geodesic}_{inverse,direct,distance,azimuth,cdist,pdist,leg_lengths,path_length,intermediate}` and the methods of `Ellipsoid` with these names take PyTorch tensors, and arrays with `__array_namespace__` (Python Array API standard 2023.12) such as those of JAX and `array-api-strict`. The results are arrays of the same library on the same device. They have `float64` if one of the arrays has it or if all arrays hold integers, and `float32` otherwise. Numbers and lists beside the arrays do not count. `*_path_length` returns an array without dimensions. PyTorch tensors can also be passed to the five functions `geodesic_rhumb_*` for crossings.
  * **Computation:** `src/dromic/_rhumb_array_api.py` and `src/dromic/_geodesic_array_api.py` consist of pure functions that write to no array and wait for no values, so JAX can compile them and GPUs can run them. For $0 < f \le 1/290$, WGS84 included, the geodesic between two points comes from one formula with two geodesics for all pairs, without iteration ([derivation](derivation.md), Section 5.5). On spheres it has a closed form. Karney's method with a fixed number of masked Newton steps serves the remaining flattenings.
  * **PyTorch:** Tensors in main memory share their memory with NumPy arrays, so the active backend computes the results. If tensors need gradients, it also computes the exact slopes of the results in closed form ([derivation](derivation.md), Section 5.6). The operations of PyTorch compute everything else: tensors on a GPU, second derivatives, forward mode, and everything under `torch.func`, `torch.compile`, and `torch.export`. Apple's GPUs have no `float64`, so the results there have `float32`.
  * **Crossings with gradients (PyTorch):** The active backend computes the crossings in main memory with `float64`, also for tensors on a GPU. The derivatives of the place and of both lengths are closed formulas of the crossing ([derivation](derivation.md), Section 6.3.10). They exist for the points and azimuths of both curves, but not for `s_geod_min`, `s_geod_max`, and `s_rhumb_max`. Second derivatives, forward mode, and `torch.func` work. `torch.compile` leaves the compiled code for a crossing, and `torch.export` cannot record one. `geodesic_rhumb_intersections_within` and `geodesic_rhumb_segment_intersections` return tensors with all crossings of one pair of curves, so they take tensors without dimensions and do not work under `torch.func.vmap`.
  * **Precision:** With `float64` (JAX needs `jax_enable_x64=True`) the true errors on WGS84 are at most `2.7 nanometers` for geodesics between two points and `9.3 nanometers` for the direct problems and rhumb lines in the measurements of [Accuracy & Benchmarks](accuracy.md), and at most `15 nanometers` for geodesics on other ellipsoids. `float32` provides `~0.5–2 m` precision, limited by the 24-bit significand. For exactly the given coordinates the relative error of a length on WGS84 is then at most `4e-7`, also for short distances.
  * **Derivatives:** The first derivatives of all these functions are exact to rounding errors on WGS84, also for parallels, meridians, the equator, and lines without length. At poles, for coincident points, and next to antipodes they are never `NaN` or infinite. For tensors in main memory they are zero for coincident points and for lines of the direct problems that end exactly at a pole. The derivatives of a crossing are zero if there is no crossing (`NaN`), if the curves only touch, and if they cross at a pole. The same exactness holds on spheres and other ellipsoids, with one exception. For $f < 0$ and $f > 1/290$, JAX and second derivatives with PyTorch give the slope zero for the latitude of a point exactly at a pole. Next to the antipode of a point there are points with two shortest geodesics, where no derivative exists. The second derivatives of lengths of geodesics are exact to rounding errors, too. Those of the azimuths have relative errors of up to `2e-11`, or `3e-9` next to the antipode. Third derivatives of geodesics between two points are not supported.
  * **Limits:** Passing `out=` raises `ValueError`, `threads=` does so except for crossings, and `*_intermediate` with `max_del_s=` raises `TypeError`. All other functions turn tensors in main memory into NumPy arrays and return NumPy arrays. Dask arrays become NumPy arrays, too. `dask.array.map_blocks(dromic.geodesic_distance, lat1, lon1, lat2, lon2, dtype=float)` keeps them lazy. CuPy arrays offer no `__array_namespace__` (version 14.3) and are refused. DLPack shares them with PyTorch without a copy (`torch.from_dlpack`).

## Ecosystem Interop Recipes (GeoArrow, Polars, PyArrow, GeoPandas, Shapely, Pandas, Xarray, PyTorch)

* **Zero-dependency GeoArrow / Polars / PyArrow (`__arrow_c_array__` / `__arrow_c_stream__` & `to_geoarrow`):**
  ```python
  import dromic

  # Consume GeoArrow FixedSizeList<2, f64|f32>, Struct<x, y>, or multi-chunk streams with ZERO pyarrow dep:
  # latlon = dromic.from_lonlat(geoarrow_or_polars_points)   # nulls -> (NaN, NaN), fresh writeable (N, 2)
  # lonlat = dromic.to_lonlat(geoarrow_or_polars_points)     # extracts (N, 2) [lon, lat] directly

  # Export (N, 2) coords as a standard `geoarrow.point` FixedSizeList<2, float64> Arrow C Data object:
  ga = dromic.to_geoarrow([[36.85, -76.29], [50.80, -1.09]])  # implements __arrow_c_schema__ & __arrow_c_array__
  # Pass `ga` directly to pyarrow.array(ga), polars.from_arrow(ga), arro3, DuckDB, or Sedona!
  roundtrip = dromic.from_lonlat(ga)  # exact (N, 2) [lat, lon] round-trip

  # Pass 1-D nullable Arrow / Polars numeric columns directly into rhumb_* and geodesic_* kernels:
  # dists = dromic.geodesic_distance(df["lat1"], df["lon1"], df["lat2"], df["lon2"])
  # Null-free float64 columns with offset == 0 pass zero-copy; null entries map strictly to NaN.
  ```
* **GeoPandas / Shapely / GeoJSON (`(x=lon, y=lat)` -> `from_lonlat` / `to_lonlat` / `order="lonlat"`):**
  ```python
  # Zero-dependency __geo_interface__ or (..., 2) array conversion:
  # latlon = dromic.from_lonlat(geom)  # Point, MultiPoint, LineString, Polygon exterior, Feature, or (N, 2) array
  # lonlat = dromic.to_lonlat(latlon)
  # Or pass (N, 2) [lon, lat] directly into pairwise matrices:
  # mat = dromic.geodesic_pdist(coords, order="lonlat")
  # cmat = dromic.rhumb_cdist(coords1, coords2, order="lonlat")
  ```
* **Pandas Series:** Pandas `Series` (`__array__`) can be passed directly (returns a `float64` `ndarray`).
* **Xarray (`DataArray` / Dask):** Wrap with `xr.apply_ufunc(dromic.rhumb_distance, lat1, lon1, lat2, lon2, dask="parallelized", output_dtypes=[float])` to preserve coordinates and lazy Dask chunking.
* **PyTorch (tensors with gradients):**
  ```python
  import torch
  import dromic

  # A path from Monterey to Honolulu
  lat = torch.tensor([36.6, 34.0, 28.0, 21.3], dtype=torch.float64, requires_grad=True)
  lon = torch.tensor([-121.9, -135.0, -147.0, -157.9], dtype=torch.float64, requires_grad=True)
  length = dromic.geodesic_path_length(lat, lon)  # a tensor, 3,877,232.487 m
  length.backward()  # lat.grad and lon.grad in meters per degree
  # lat.grad: [18800.380, 17158.241, -2594.300, -65253.392]

  # A rhumb line from Honolulu to the geodesic from San Francisco to Tokyo
  start = dromic.geodesic_azimuth(37.77, -122.42, 35.68, 139.69)
  course = torch.tensor(345.0, dtype=torch.float64, requires_grad=True)
  lat, lon, s_geod, s_rhumb = dromic.geodesic_rhumb_intersect(
      37.77, -122.42, start, 21.31, -157.86, course
  )
  # They meet at 48.691° N, 166.952° W, after 3,145,013.770 m of the rhumb line
  s_rhumb.backward()  # course.grad is -16324.903 m per degree
  ```

* **JAX (`jax.grad`, `jax.jacrev`, `jax.jit`, `jax.vmap`):** Zero-dependency lazy `@jax.custom_vjp` and Array API support across all core rhumb/geodesic solvers, 3-D Earth transforms (`geodetic_to_ecef`, `ecef_to_geodetic`, `ENU`/`NED`/`AER`, `geodetic_line_of_sight`, `ray_ellipsoid_intersect`, `geodetic_horizon`), all intersections (`geodesic_intersect`, `geodesic_segment_intersect`, `geodesic_intersections_within`, `rhumb_intersect`, `rhumb_segment_intersect`, `rhumb_segment_intersections`, `geodesic_rhumb_*`), and cross-track (`geodesic_cross_track`, `rhumb_cross_track` with `clamp=False` and `clamp=True`).
  ```python
  import jax, jax.numpy as jnp, dromic
  jax.config.update("jax_enable_x64", True)

  # Smooth Vermeille (2011) ECEF round-trip (zero NaN gradients even at exact equator z = 0)
  g = jax.jit(jax.grad(lambda la, lo, h: sum(dromic.ecef_to_geodetic(*dromic.geodetic_to_ecef(la, lo, h)))))(
      jnp.array(0.0), jnp.array(25.0), jnp.array(500.0)
  )
  # Exact implicit-function crossing gradients under jit + vmap + grad:
  d_s1 = jax.jit(jax.grad(lambda az1: dromic.geodesic_intersect(10.0, -20.0, az1, 15.0, -10.0, 305.0)[2]))(
      jnp.array(48.0)
  )
  ```

## Edge Cases & Batch `NaN` Safety

`dromic` **never raises on domain values inside a batch** and emits zero floating-point warnings:

* **Invalid Inputs:** Any lane with `|lat| > 90°`, `NaN`, or `±Inf` produces `NaN` in all output slots for that lane without affecting valid lanes. Read-only buffers and `np.meshgrid(..., copy=False)` broadcast views are never mutated.
* **Direct Rhumb Pole Overshoot & Pole Landing:** Overshooting a pole ($\lvert \mu_2 \rvert > \pi/2 + 4\varepsilon_m$) returns `(NaN, NaN)`. Landing within $4\varepsilon_m$ (`~5.65 nanometers`, $10^{-9}\ \mathrm{m}$) returns `(±90.0, wrap_lon180(lon1))` on meridians ($\sin\alpha_r = 0$) and `(±90.0, NaN)` on oblique spirals.
* **Starting at a Pole ($\lvert \phi_{\mathrm{deg},1} \rvert = 90^\circ$), Zero/Negative `s12`, Coincident Points:** `s12 == 0` preserves `(lat1, wrap_lon180(lon1))`; `s12 < 0` steps backward along `(azi + 180) % 360`; coincident points return `s12 = 0.0` with deterministic azimuth in `[0, 360)`.

## Backends, Free-Threading (`Py_GIL_DISABLED`) & Concurrency

* **1-dependency `numpy`-only core (`dependencies = ["numpy>=2.0"]`):** Core `dromic` requires **only `numpy`** (no `pyproj`, no `numba`, no `dromic-rs`, 1-package CycloneDX 1.5 runtime SBOM). Pure-Python/NumPy mode (`get_rhumb_backend() == "numpy"`, `get_geodesic_backend() == "numpy"`) executes 100% of rhumb, Karney (2013) geodesic, Karney (2024b) rhumb polygon, loxodrome–orthodrome intersection, spatial table, Array API, and GeoArrow APIs with zero C extensions beyond `numpy`. Multi-threaded pure NumPy is enabled via `set_rhumb_threads(workers, *, threshold=32_768)` / `set_geodesic_threads(workers, *, threshold=16_384)` or per-call `threads=N`, dispatching tile-aligned `16,384`-element chunks per worker (`0 ULP` parity).
* **Unified backend selector & `DROMIC_BACKEND` environment variable:** `set_backend(backend, *, parallel=None, parallel_threshold=None)`, `get_backend()`, and the `contextvars`-scoped `with backend(...):` context manager switch both rhumb and geodesic backends atomically:
  * `"rust"` -> `("rust", "rust")` (strict `ImportError` if `dromic-rs` is absent or ABI-mismatched).
  * `"numpy"` -> `("numpy", "numpy")` (pure Python/NumPy with zero `dromic_rs`, `numba`, or `pyproj` import).
  * `"numba"` -> `("numba", "pyproj" if available else "numpy")`.
  * `"auto"` -> activates `("rust", "rust")` whenever `dromic-rs` is installed, else `"numba" -> "numpy"` for rhumb and optional `"pyproj" -> "numpy"` for geodesic (i.e., pure-Python zero-`pyproj` `("numpy", "numpy")` in a standard `pip install dromic` environment).
  * Individual scopes remain available via `set_rhumb_backend`/`rhumb_backend` and `set_geodesic_backend`/`geodesic_backend`. Requesting `set_geodesic_backend("pyproj")` when optional `dromic[pyproj]` is not installed fails fast with an actionable `ImportError` mentioning `pip install "dromic[pyproj]"`.
  * **Startup default (when `DROMIC_BACKEND` is unset/empty):** Automatically activates `("rust", "rust")` if compatible `dromic-rs` (ABI v8) is installed (emitting a `UserWarning` on ABI mismatch and falling back safely); otherwise runs zero-`pyproj` pure-Python `("numpy", "numpy")` when `pyproj` is not installed, or lazy `("numpy", "pyproj")` if optional `pyproj` is discoverable via `importlib.util.find_spec` (never eagerly importing `pyproj` or `numba`). Setting `DROMIC_BACKEND=numpy|numba|rust|auto` overrides startup explicitly; invalid values raise `ValueError` loudly.
* **Optional `dromic[rust]` (`dromic-rs` ABI v8) multi-ISA SIMD + Rayon backend (Rhumb + Native Karney Geodesics + 3-D Earth Transforms + Riemannian Stats/CPA + Rhumb Polygons + Fused Geometry):** Built as an independent companion PyPI wheel (`PyO3 0.30` + `rust-numpy 0.30`, `#[pymodule(gil_used = false)]`) on top of the standalone `#![no_std]` + `libm`-compatible `dromic-core` Rust crate, while core `dromic` remains a 100% pure-Python `py3-none-any` wheel. Pure-Rust runtime CPUID dispatch selects `AVX-512` (8-lane), `AVX2+FMA` (4-lane), `ARM NEON` (2-lane), or `Scalar` (1-lane) with zero external C/C++ libraries and `#![deny(unsafe_code)]` enforced outside `simd/arch/`. Setting `DROMIC_SIMD=scalar|neon|avx2|avx512` before first load pins a specific host-supported ISA for deterministic testing.
  * **Zero-`pyproj`-import guarantee:** Under both `"numpy"` and `"rust"` geodesic modes, every geodesic, `GeodesicLine`, `Ellipsoid.geodesic_*`, `{geodesic,rhumb}_polygon_area_perimeter`, `geodesic_[segment_]intersect`, `geodesic_rhumb_[intersect|intersect_next|intersections_within|segment_intersect|segment_intersections]`, `{geodesic,rhumb}_cross_track`, `{geodesic,rhumb}_nearest_on_path`, and `RhumbPointTable(..., metric="geodesic")` call **never imports `pyproj`**.
  * **Rust precision & determinism contract:** Bounded-domain Remez/Estrin FMA SIMD transcendentals (`sincos_deg_r45`, `tan_half_chi`, `ln_pos`/`asinh_fast`, `atan_deg_unit`) are verified to `<= 0.583 ULP`, achieving **`<= 15 nanometers`** max true WGS84 error against 60-digit exact math (`14.90 nanometers` rhumb inverse, `12.48 nanometers` rhumb direct, `<= 15 nanometers` Karney geodesic vs. `pyproj.Geod`, `<= 12.84 nanometers` across `100,000` WGS84 unbounded loxodrome–orthodrome pairs and `<= 2.94 nanometers` across `100,000` segments, `< 1e-2 m²` Karney 2024b rhumb polygon area; `<= 25` / `<= 30 nanometers` combined 1.2M-pair CI gate including `float64` quadrature oracle roundoff) and `<= 1e-9 deg` max azimuth error across 1,200,000 stratified global pairs, with masked exact scalar IEEE 754 fallback (including Karney's `Astroid` antipodal solver). Results are bit-exact (`0 ULP`) between `1T` and multi-core Rayon and across ISAs (`scalar == avx2 == avx512 == neon`), and symmetric `pdist` matrices guarantee `mat[i, j] == mat[j, i]`.
  * **Rust threading & fork safety:** Passing `parallel=False` (via `set_backend`/`set_rhumb_backend`/`set_geodesic_backend`/`backend`/`rhumb_backend`/`geodesic_backend`) or per-call `threads=1` executes inline on the calling thread without ever initializing Rayon (100% `os.fork()`-safe). With `parallel=True` (default, `parallel_threshold=2048` for rhumb/geodesic-direct and `1024` for geodesic inverse/matrix/geometry), `threads=None` dispatches large batches to Rayon's global work-stealing pool and `threads=k` (`k > 1`) uses a lazily cached `k`-thread Rayon pool while releasing the GIL via `py.detach()`.
* **Optional `dromic[pyproj]` backend & prolate ($f < 0$) clamped fallback:** `pyproj` is strictly optional (`pip install "dromic[pyproj]"`), providing delegation to **PROJ's C port of GeographicLib** (`set_geodesic_backend("pyproj")`, lazily imported on first geodesic call) and independent oracle cross-checks. On prolate ellipsoids ($f < 0$), upstream PROJ's `geodesic.c` can return `NaN` on valid finite 1-ULP latitude pairs on non-FMA `x86_64` platforms when rounding drives $(1 - \sin^2\alpha_2)$ slightly negative inside $\Lambda_{12}$; `Ellipsoid.geodesic_inverse[_scalar]` automatically detects such non-finite outputs on valid lanes and falls back transparently to `dromic`'s pure-NumPy Karney solver with radicand clamping $\max((\cos\alpha_1\cos\beta_1)^2 + (\Delta\beta)^2,\, 0)$ (enforced natively across both `"numpy"` and `"rust"` geodesic backends). On macOS ARM64 where PROJ FMA can return `~1.4e-10 m` on exact coincident points, a one-time lazy probe wraps `Geod.inv` to clamp coincident distances to exact `0.0` (zero steady-state overhead on unaffected platforms).
* **Optional `dromic[numba]` backend:** `set_rhumb_backend("numba", ...)` or thread/task-scoped `with rhumb_backend("numba", ...):` (`contextvars`) lazily imports `_rhumb_numba.py` (`@numba.njit(fastmath=False, cache=True, nogil=True)`, including `TILE=128` AVX2 micro-tiled batch kernels and packed 29-`float64` custom `Ellipsoid` kernels), activating `numba.prange` at `threshold = 2048` whenever `numba.get_num_threads() > 1`.
* **Shared persistent thread pool (`dromic._pool`):** `rhumb_*`, `geodesic_{inverse,direct,distance,azimuth}`, `geodesic_{cdist,pdist}`, `geodesic_{intersect,segment_intersect,cross_track}`, `geodesic_rhumb_{intersect,intersect_next,segment_intersect}`, and `rhumb_cross_track` share a process-wide lazy bounded `ThreadPoolExecutor` (`max_workers = min(32, max(8, cpu_count))`) that runs slice `0` inline on the caller thread, keeps thread-local NumPy scratch pools warm across calls, avoids nested-pool deadlocks via a TLS worker tag, resets safely across `os.fork()`, shuts down cleanly on interpreter exit (`atexit` + `sys.is_finalizing()`), and cancels + awaits in-flight futures before propagating any exception so no worker mutates a caller's `out=` buffer after return.
* **Python 3.13t / 3.14t / 3.15t (`Py_GIL_DISABLED`) readiness:** Core `dromic` ships a pure-Python `py3-none-any` wheel (never re-enables the GIL) with immutable atomic `_BackendBundle`, `_LinesBundle`, `_EllipsoidBundle`, and `_GeodesicBundle` snapshots under `_BACKEND_LOCK`, per-OS-thread `threading.local()` NumPy scratch pools, immutable `_GEOD_THREADS_CONFIG` / `_RHUMB_THREADS_CONFIG` tuples, and read-only `_nb_state` / `_ecef` publication; optional `dromic-rs` declares `#[pymodule(gil_used = false)]` and ships dedicated `cp314t` and stable-ABI `cp315-abi3t` free-threaded wheels (alongside `cp311-abi3` for standard CPython `3.11+`).
