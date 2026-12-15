# Conventions & API Contract

## Public Functions, Classes & Types (74 Exports in `dromic.__all__` + 15 in `dromic.numba` + 33 in `dromic.rust`)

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
    GeodesicBackend,
    GeodesicLine,
    RhumbBackend,
    RhumbLine,
    RhumbPoint,
    RhumbPointTable,
    __version__,
    backend,
    from_lonlat,
    geodesic_azimuth,
    geodesic_azimuth_scalar,
    geodesic_backend,
    geodesic_cdist,
    geodesic_cross_track,
    geodesic_cross_track_scalar,
    geodesic_direct,
    geodesic_direct_scalar,
    geodesic_distance,
    geodesic_distance_scalar,
    geodesic_intermediate,
    geodesic_intersect,
    geodesic_inverse,
    geodesic_inverse_scalar,
    geodesic_leg_lengths,
    geodesic_nearest_on_path,
    geodesic_path_length,
    geodesic_pdist,
    geodesic_polygon_area_perimeter,
    geodesic_rhumb_intersect,
    geodesic_rhumb_intersect_scalar,
    geodesic_rhumb_segment_intersect,
    geodesic_rhumb_segment_intersect_scalar,
    geodesic_rhumb_segment_intersections,
    geodesic_segment_intersect,
    get_backend,
    get_geodesic_backend,
    get_geodesic_threads,
    get_numba_parallel,
    get_rhumb_backend,
    get_rhumb_threads,
    rhumb_azimuth,
    rhumb_azimuth_scalar,
    rhumb_backend,
    rhumb_cdist,
    rhumb_cross_track,
    rhumb_cross_track_scalar,
    rhumb_direct,
    rhumb_direct_scalar,
    rhumb_distance,
    rhumb_distance_scalar,
    rhumb_intermediate,
    rhumb_inverse,
    rhumb_inverse_scalar,
    rhumb_leg_lengths,
    rhumb_nearest_on_path,
    rhumb_path_length,
    rhumb_pdist,
    rhumb_polygon_area_perimeter,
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
| `geodesic_segment_intersect` | `(lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4, *, threads=None)` (scalars or broadcast arrays) | `(lat, lon, s1, s2)` (`nan` lanes if miss/degenerate/collinear) |
| `geodesic_rhumb_intersect` | `(lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, *, threads=None)` (scalars or broadcast arrays) | `(lat, lon, s_geod, s_rhumb)` (`nan` lanes if disjoint/collinear) |
| `geodesic_rhumb_intersect_scalar` | `(lat_g, lon_g, azi_g, lat_r, lon_r, azi_r)` (scalars) | `tuple[float, float, float, float]` (`lat, lon, s_geod, s_rhumb`) |
| `geodesic_rhumb_segment_intersect` | `(lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2, *, threads=None)` (scalars or broadcast arrays) | `(lat, lon, s_geod, s_rhumb)` (first crossing, smallest `s_geod`) |
| `geodesic_rhumb_segment_intersect_scalar` | `(lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2)` (scalars) | `tuple[float, float, float, float]` (first crossing) |
| `geodesic_rhumb_segment_intersections` | `(lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2)` (scalars) | `(lats, lons, s_geod, s_rhumb)` 1-D `FloatArray`s (`0..3` hits sorted by ascending `s_geod`) |

### Custom Ellipsoids, Stateful Primitives & Runtime Configuration

| API | Inputs / Methods | Outputs |
| :--- | :--- | :--- |
| `Ellipsoid(a, f, *, name="")` | `.from_inv_f(a, inv_f, *, name="")`, `.rhumb_{inverse,direct,distance,azimuth}(..., *, out=None, threads=None)` (NumPy, optional Numba, optional Rust & Array API), `.rhumb_*_scalar`, `.rhumb_polygon_area_perimeter(lats, lons)`, `.geodesic_{inverse,direct,distance,azimuth}` (NumPy, optional `pyproj`, optional Rust & Array API), `.geodesic_*_scalar`, `.geodesic_polygon_area_perimeter(lats, lons)`, properties `.a`, `.b`, `.f`, `.n`, `.e2`, `.rq`, `.is_sphere`, `.name` | Immutable ellipsoid (`\|f\| <= 0.01`, exact `f == 0` sphere) |
| Presets (`WGS84`, `GRS80`, `NAD83`, `CLARKE1866`, `FAI_SPHERE`, `MARS`, `MOON`) | Pre-instantiated `Ellipsoid` constants | Ready-to-use immutable `Ellipsoid` instances |
| `RhumbLine(lat1, lon1, azi)` | `.from_inverse(...)`, `.position(s12)`, `.position_scalar(s12)`, `.sample_uniform(n_points, del_s, *, include_start=False)` | `(RhumbLine, s12)` / `(lat2, lon2)` / `(lats, lons)` |
| `GeodesicLine(lat1, lon1, azi1)` | `.from_inverse(...)`, `.position(s12)`, `.position_scalar(s12)`, `.sample_uniform(n_points, del_s, *, include_start=False)` | `(GeodesicLine, s12)` / `(lat2, lon2, azi2)` / `(lats, lons)` |
| `RhumbPoint(lat, lon)` | `.inverse_to(other)`, `.distance_to(other)`, `.azimuth_to(other)` | `(azi, s12)` / `s12` / `azi` (native `float`) |
| `RhumbPointTable(lats, lons)` | `.distance_edges(u_idx, v_idx, *, out=None, threads=None)`, `.inverse_edges(u_idx, v_idx, *, out=None, threads=None)`, `.azimuth_edges(u_idx, v_idx, *, out=None, threads=None)`, `.distance_from(u, v_idx, *, out=None, threads=None)`, `.inverse_from(u, v_idx, *, out=None, threads=None)`, `.azimuth_from(u, v_idx, *, out=None, threads=None)`, `.pdist(*, condensed=False, out=None, threads=None)`, `.cdist(other, *, out=None, threads=None)`, `.within_radius(lat, lon, radius_m, *, metric="rhumb")`, `.nearest_k(lat, lon, k, *, metric="rhumb")`, `.lats`, `.lons`, `.state` (`(V, 11)` read-only) | `FloatArray`, `(azi, s12)`, or `(indices, distances)` |
| `get_backend()` / `set_backend(backend, *, parallel=None, parallel_threshold=None)` | `backend`: `"numpy"` \| `"numba"` \| `"rust"` \| `"auto"` (`"numpy"` sets `("numpy", "numpy")`; `"numba"` sets `("numba", "pyproj"` if installed else `"numpy")`; `"auto"` resolves `"rust" -> "numba" -> "numpy"` for rhumb and `"rust" -> "pyproj" -> "numpy"` for geodesic) | Active backend name / `None` |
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

### `dromic.rust` Direct `METH_FASTCALL` Submodule (35 Exports)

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
| `pack_geodesic_line` | `(lat1: float, lon1: float, azi1: float)` | Read-only `(36,)` `float64` geodesic line state |
| `geodesic_line_position_packed` | `(s12: float, state: FloatArray)` | `tuple[float, float, float]` (`lat2, lon2, azi2`) |
| `geodesic_intersect_scalar` | `(lat1, lon1, azi1, lat2, lon2, azi2)` | `tuple[float, float, float, float]` (`lat, lon, s1, s2`) |
| `geodesic_segment_intersect_scalar` | `(lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4)` | `tuple[float, float, float, float]` (`lat, lon, s1, s2`) |
| `geodesic_rhumb_intersect_scalar` | `(lat_g, lon_g, azi_g, lat_r, lon_r, azi_r)` | `tuple[float, float, float, float]` (`lat, lon, s_geod, s_rhumb`) |
| `geodesic_rhumb_intersect_next_scalar` | `(lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_min: float = 0.0)` | `tuple[float, float, float, float]` (earliest hit with `s_geod >= s_min`) |
| `geodesic_rhumb_intersections_within_scalar` | `(lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_max, s_rhumb_max = inf)` | `tuple[FloatArray, FloatArray, FloatArray, FloatArray]` (all hits sorted by `s_geod`) |
| `geodesic_rhumb_segment_intersect_scalar` | `(lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2)` | `tuple[float, float, float, float]` (`lat, lon, s_geod, s_rhumb`) |
| `geodesic_rhumb_segment_intersections_scalar` | `(lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2)` | `tuple[FloatArray, FloatArray, FloatArray, FloatArray]` (`0..3` hits sorted by `s_geod`) |
| `geodesic_cross_track_scalar` | `(lat1, lon1, lat2, lon2, lat3, lon3, clamp: bool = False)` | `tuple[float, float]` (`xtd, atd`) |
| `rhumb_cross_track_scalar` | `(lat1, lon1, lat2, lon2, lat3, lon3, clamp: bool = False)` | `tuple[float, float]` (`xtd, atd`) |

*(All `pack_*` buffers share the exact binary layouts used by `dromic._lines`, `dromic._ellipsoid`, and `dromic.numba`, so `RhumbPointTable`, `RhumbPoint`, `RhumbLine`, `GeodesicLine`, and `Ellipsoid` instances interoperate transparently across backends.)*

## Coordinate, Unit, and Angle Rules

1. **Latitude First:** Every signature places latitude before longitude (`lat, lon`), including `(M, 2)` arrays in `*_cdist` / `*_pdist`. Coordinates stay latitude-first end to end in both native `"numpy"` and `"rust"` geodesic modes; only the optional `"pyproj"` mode swaps internally to match `pyproj.Geod`'s `(lon, lat)` order.
2. **Reference Ellipsoid:** Top-level functions operate on WGS84 (`a = 6378137.0 m`, `1/f = 298.257223563`) with zero dispatch overhead. Custom bodies use `Ellipsoid(a, f)` / `Ellipsoid.from_inv_f(a, inv_f)` or presets (`WGS84`, `GRS80`, `NAD83`, `CLARKE1866`, `FAI_SPHERE`, `MARS`, `MOON`), supporting oblate, spherical (`f == 0`), and prolate ellipsoids with `|f| <= 0.01` (`ValueError` otherwise).
3. **Units:** Degrees in, degrees out; distances `s12`, `xtd`, `atd`, `del_s`, and perimeters in meters (`float64`); polygon areas in square meters (`m²`). Small numerical errors in documentation are stated in **nanometers** (`10⁻⁹ m`, not nautical miles; nautical miles are abbreviated `nmi`).
4. **Azimuth Range (`[0, 360)`):** Clockwise from true North (`0°` = North, `90°` = East, `180°` = South, `270°` = West). IEEE 754 negative-tiny wrap edge cases (e.g., `-1e-17 % 360.0 == 360.0`) and `-0.0` are canonicalized to `+0.0`.
5. **Geodesic `azi2` Convention:** Forward azimuth at the destination (`return_back_azimuth=False` in `pyproj.Geod`, matching Karney 2013 `azi2`), so `azi1 == azi2` along equator and meridian legs, matching rhumb courses.
6. **Exact Longitude Wrapping (`[-180, 180)` up to `±DBL_MAX`):** Input longitudes accept any finite degree value up to `±DBL_MAX` (`±1.797e308`). Shortest longitude differences follow GeographicLib 2.0+ `Math::AngDiff` with exact IEEE 754 `remainder(..., 360.0)` (preserving `±180°` sign so `0° -> +180°` goes East and `0° -> -180°` goes West). Output longitudes `lon2` are normalized into `[-180, 180)` with canonical `+0.0`, preserving all 53 mantissa bits in `[-180, 180)` and pre-reducing both `lon1` and `dlon_deg` before addition.
7. **Polygons, Cross-Track, Clamping, Polyline Nearest, Spatial Queries & Intersection Conventions:**
   * **`geodesic_polygon_area_perimeter` / `rhumb_polygon_area_perimeter` (and `Ellipsoid.*`):** Both close polygons implicitly, use 106-bit Dekker/Shewchuk compensated accumulation with prime-meridian winding parity, and return `(area_m2, perimeter_m)` with **counter-clockwise positive area** reduced into `(-area0/2, area0/2]`. Degenerate vertex counts return `(0.0, 0.0)` for `M <= 1` and `(0.0, 2 * s12)` for `M == 2`; any domain-invalid vertex (`|lat| > 90°` or non-finite) returns `(NaN, NaN)`. `rhumb_polygon_area_perimeter` implements Karney (2024b) exact $O(n^6)$ rhumb-area Fourier integrals (`< 1e-2 m²` across global, tiny, antimeridian, polar-cap, pole-lune, and custom-ellipsoid polygons).
   * **`geodesic_cross_track` / `rhumb_cross_track`:** Returns `(xtd, atd)` in meters for query point `(lat3, lon3)` relative to the reference track `1 -> 2`. `xtd` is signed geodesic distance (**positive to starboard/right**, **negative to port/left**, canonical `+0.0`); `atd` is signed along-track distance from `(lat1, lon1)`. When `clamp=True` and the intercept falls outside `[0, s12]`, the distance clamps to the **nearer endpoint `min(dist(P1, P3), dist(P2, P3))`** (preventing trans-oceanic wraparound errors when `s12 > 10,000 km`). Coincident `(lat3, lon3) == (lat1, lon1)` returns `(0.0, 0.0)`; degenerate zero-length legs (`s12 == 0`) or invalid inputs return `(NaN, NaN)`. Both `geodesic_cross_track` and `rhumb_cross_track` accept `threads=` to parallelize batch execution (`0 ULP` parity).
   * **`geodesic_nearest_on_path` / `rhumb_nearest_on_path(lats, lons, lat3, lon3)`:** Accepts a scalar or NumPy-broadcast array of query points `(lat3, lon3)` against a finite polyline (`M >= 2`). Uses provable 3-D ECEF chord-sagitta prefiltering (zero false pruning) before evaluating clamped cross-track across surviving legs, returning `(leg_index, xtd_m, atd_m)` minimizing `abs(xtd_m)` (`int, float, float` for scalars; `(NDArray[np.intp], FloatArray, FloatArray)` for arrays; `-1, nan, nan` on invalid queries or polylines with no valid finite leg).
   * **`geodesic_intersect` / `geodesic_segment_intersect`:** Support both scalar and NumPy-broadcast array inputs (`threads=` parallelizes large batches with `0 ULP` parity). `geodesic_intersect` returns `(lat, lon, s1, s2)` minimizing `|s1| + |s2|` (`NaN` lanes for invalid, collinear/coincident `||n1 x n2|| <= 1e-12`, or grazing `residual > 1e-6 m`). `geodesic_segment_intersect` uses midpoint seeding + 2-seed near-antipodal fallback, accepting crossings within `[-1e-6 m, leg_len + 1e-6 m]` (clamped into `[0, leg_len]` at exact endpoints) and returning `NaN` on misses, degenerate legs, or overlaps.
   * **`geodesic_rhumb_intersect[_scalar]` / `geodesic_rhumb_intersect_next[_scalar]` / `geodesic_rhumb_intersections_within` / `geodesic_rhumb_segment_intersect[_scalar]` / `geodesic_rhumb_segment_intersections`:** Ellipsoidal loxodrome–orthodrome solvers using Mercator Geodesic Curvature, Clairaut Critical-Point Partitioning (`cos(sigma) = tan(azi0) * cot(azi_r)`), certified expanding-shell global search, and non-asymptotic `O(1)` four-anchor spiral selection (`<= 15 nanometers` typical orthogonal residual, `20-nanometer` backward-error tangency snap):
     * **Unbounded (`geodesic_rhumb_intersect[_scalar]`):** Minimizes `|s_geod| + |s_rhumb|` globally over all revolutions and Mercator sheets, returning `(lat, lon, s_geod, s_rhumb)` (`NaN` when disjoint, collinear equatorial/meridional, polar-anchored oblique rhumb, or invalid). On exact meridian geodesics, oblique-rhumb crossings within `< 0.79 nanometers` of a pole (`|psi_k| > 40`, below half a `float64` ULP of `90°`) snap to `(±90°, lon)` with exact finite arc lengths to the pole.
     * **Next forward crossing (`geodesic_rhumb_intersect_next[_scalar]`):** Returns the earliest intersection along the geodesic with `s_geod >= s_geod_min` (default `0.0`, `1e-9 m` boundary tolerance) in `O(1)` per Clairaut subinterval across the full `binary64` sheet range `|K| <= 4.5e15` (`|azi_r ± 90°| >= ~1e-13°`, supports broadcasting and `threads=`).
     * **All crossings within arc-length bounds (`geodesic_rhumb_intersections_within`):** Returns up to `max_hits` (default `1024`) intersections with `s_geod_min <= s_geod <= s_geod_max` (default `s_geod_min = 0.0`, `1e-6 m` endpoint tolerance, and optionally `|s_rhumb| <= s_rhumb_max`) sorted by ascending `s_geod`, anchoring sheet enumeration directly at `[sigma(s_geod_min - 1e-6), sigma(s_geod_max + 1e-6)]` so `max_hits=1` runs in `O(1)` time even on tightly wound spirals. When an exact meridian geodesic window passes through a pole against an oblique rhumb line (which accumulates countably infinitely many crossings at the pole), crossings are enumerated chronologically across each pole-bounded half-meridian sub-arc up to the `binary64` polar representation / deduplication limit (`10 µm`, including the pole point itself), subject to `max_hits`.
     * **Finite segments (`0–3` crossing semantics):** A non-collinear shortest geodesic segment and shortest rhumb segment can intersect **0, 1, 2** (arched hemisphere geodesic vs. parallel), or **3 times** (trans-equatorial S-curve geodesic crossed by an oblique rhumb segment). `geodesic_rhumb_segment_intersections` returns all `0..3` crossings as 1-D `FloatArray`s `(lats, lons, s_geod, s_rhumb)` sorted by ascending `s_geod` (empty `(0,)` arrays when disjoint/collinear/invalid). `geodesic_rhumb_segment_intersect[_scalar]` returns the **first crossing** (smallest `s_geod` in `[0, len_g]`), supporting NumPy broadcasting and `threads=` (`0 ULP` `1T == MT`).
   * **`RhumbPointTable.within_radius` / `nearest_k`:** Uses a lazy thread-safe `(V, 3)` ECEF chord lower-bound prefilter (`||P - Q||_ECEF <= d_geod <= d_rhumb`, zero false negatives) with `metric="rhumb"` (default) or `metric="geodesic"`. Returns `(indices, distances)` sorted by ascending distance with deterministic ascending vertex-index tie-breaks. Raises `ValueError` for invalid `metric`, negative `k`, or `bool` `k`; returns empty `(intp[], float64[])` arrays for empty tables, `k == 0`, `radius_m < 0`, or invalid (`NaN`/`Inf`/`|lat| > 90°`) query coordinates.

## Broadcasting, `dtype`, `MaskedArray`, `out=`, and Array API

* **NumPy broadcasting & `dtype`:** Inputs broadcast like NumPy ufuncs (`np.broadcast_shapes`); incompatible shapes raise `ValueError`. `float64` and `float32` `ndarray`s pass through promotion zero-copy (staged per tile in NumPy, widened in registers in Numba, or widened via hardware SIMD instructions in Rust); NumPy, Numba, `pyproj`, and Rust outputs are `float64`.
* **`np.ma.MaskedArray` & nullable Arrow mask-to-`NaN` rule:** Any `np.ma.MaskedArray` passed to `dromic` converts masked lanes to `NaN` via `np.ma.filled(..., np.nan)`. Likewise, 1-D nullable Arrow/Polars columns (`__arrow_c_array__` / `__arrow_c_stream__`) pass as zero-copy `float64` views when null-free (`offset == 0`) and map null entries strictly to `NaN` otherwise.
* **Scalar / 0-D inputs return native Python `float`s:** All-scalar or 0-D `ndarray` inputs return native Python `float`s or tuples of `float`s. *(Static typing note: `ArrayInput` maps 0-D `np.array(37.5)` to `FloatArray` in `mypy`, while runtime Tier-3 unboxes 0-D arrays to `float`.)*
* **Preallocated `out=` buffers:** Array calls to `rhumb_{inverse,direct,distance,azimuth}`, `Ellipsoid.rhumb_{inverse,direct,distance,azimuth}`, `geodesic_{inverse,direct,distance,azimuth}`, `*_cdist`, `*_pdist`, `*_cross_track`, and `RhumbPointTable.{*_edges,*_from,pdist,cdist}` accept `out=`. Buffers must be C-contiguous, writeable `np.float64` `ndarray`s matching the expected shape with no overlap between output buffers; inputs aliasing `out` are copied safely before writing. Passing `out=` with scalar or 0-D inputs raises `ValueError`.
* **Zero-dependency Python Array API (`__array_namespace__`, 2023.12 — Rhumb AND Geodesic):** When any input to `{rhumb,geodesic}_{inverse,direct,distance,azimuth,cdist,pdist,leg_lengths,path_length,intermediate}` (with `n_points=`) or `Ellipsoid.{rhumb,geodesic}_{inverse,direct,distance,azimuth}` is a non-NumPy Array API tensor exposing `__array_namespace__` (e.g., JAX, PyTorch CPU/CUDA/MPS, CuPy, Dask, `array-api-strict`), `dromic` automatically dispatches BEFORE CPU backend selection to `src/dromic/_rhumb_array_api.py` or `src/dromic/_geodesic_array_api.py` (100% pure functional, zero in-place ops, zero host `.item()` syncs, branchless Cardano/trigonometric `Astroid` + 12-iteration masked Karney Newton, double-`where` singular & state-sanitization VJP guards).
  * **Precision, autodiff & host-sync notes:** `float64` tensors (`jax_enable_x64=True`, `torch.float64`, `cupy.float64`) achieve nanometer precision (`0 ULP` rhumb / `<= 15 nanometers` Karney geodesic across WGS84 and custom ellipsoids; `~15 nanometers` max diff under XLA `jax.jit`). `float32` tensors provide `~0.5–2 m` precision limited by the 24-bit significand. Reverse-mode autodiff (`jax.grad`, `torch.autograd`) produces **zero `NaN`/`Inf` gradients** on coincident, polar, equatorial, meridian, and near-antipodal/antipodal inputs. `*_path_length` returns a 0-D namespace tensor (zero host sync); `*_intermediate` with `max_del_s=` raises `TypeError` on Array API tensors; passing `out=` or `threads=` raises `ValueError`.

## Ecosystem Interop Recipes (GeoArrow, Polars, PyArrow, GeoPandas, Shapely, Pandas, Xarray)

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

## Edge Cases & Batch `NaN` Safety

`dromic` **never raises on domain values inside a batch** and emits zero floating-point warnings:

* **Invalid Inputs:** Any lane with `|lat| > 90°`, `NaN`, or `±Inf` produces `NaN` in all output slots for that lane without affecting valid lanes. Read-only buffers and `np.meshgrid(..., copy=False)` broadcast views are never mutated.
* **Direct Rhumb Pole Overshoot & Pole Landing:** Overshooting a pole (`|mu2| > pi/2 + 4*eps`) returns `(NaN, NaN)`. Landing within `4*eps` (`~5.65 nanometers`, `10⁻⁹ m`, not nautical miles; reserve `nmi` for nautical miles) returns `(±90.0, wrap_lon180(lon1))` on meridians (`sin(azi) == 0`) and `(±90.0, NaN)` on oblique spirals.
* **Starting at a Pole (`|lat1| == 90°`), Zero/Negative `s12`, Coincident Points:** `s12 == 0` preserves `(lat1, wrap_lon180(lon1))`; `s12 < 0` steps backward along `(azi + 180) % 360`; coincident points return `s12 = 0.0` with deterministic azimuth in `[0, 360)`.

## Backends, Free-Threading (`Py_GIL_DISABLED`) & Concurrency

* **1-dependency `numpy`-only core (`dependencies = ["numpy>=1.26"]`):** Core `dromic` requires **only `numpy`** (no `pyproj`, no `numba`, no `dromic-rs`, 1-package CycloneDX 1.5 runtime SBOM). Pure-Python/NumPy mode (`get_rhumb_backend() == "numpy"`, `get_geodesic_backend() == "numpy"`) executes 100% of rhumb, Karney (2013) geodesic, Karney (2024b) rhumb polygon, loxodrome–orthodrome intersection, spatial table, Array API, and GeoArrow APIs with zero C extensions beyond `numpy`. Multi-threaded pure NumPy is enabled via `set_rhumb_threads(workers, *, threshold=32_768)` / `set_geodesic_threads(workers, *, threshold=16_384)` or per-call `threads=N`, dispatching tile-aligned `16,384`-element chunks per worker (`0 ULP` parity).
* **Unified backend selector & `DROMIC_BACKEND` environment variable:** `set_backend(backend, *, parallel=None, parallel_threshold=None)`, `get_backend()`, and the `contextvars`-scoped `with backend(...):` context manager switch both rhumb and geodesic backends atomically:
  * `"rust"` -> `("rust", "rust")` (strict `ImportError` if `dromic-rs` is absent or ABI-mismatched).
  * `"numpy"` -> `("numpy", "numpy")` (pure Python/NumPy with zero `dromic_rs`, `numba`, or `pyproj` import).
  * `"numba"` -> `("numba", "pyproj" if available else "numpy")`.
  * `"auto"` -> rhumb `"rust" -> "numba" -> "numpy"`, geodesic `"rust" -> "pyproj" -> "numpy"`.
  * Individual scopes remain available via `set_rhumb_backend`/`rhumb_backend` and `set_geodesic_backend`/`geodesic_backend`. Requesting `set_geodesic_backend("pyproj")` when optional `dromic[pyproj]` is not installed fails fast with an actionable `ImportError` mentioning `pip install "dromic[pyproj]"`.
  * **Startup default (when `DROMIC_BACKEND` is unset/empty):** Automatically activates `("rust", "rust")` if compatible `dromic-rs` (ABI v3) is installed (emitting a `UserWarning` on ABI mismatch and falling back safely); otherwise activates `("numpy", "pyproj")` if `pyproj` is discoverable via `importlib.util.find_spec` (without eagerly importing `pyproj`) or `("numpy", "numpy")` if `pyproj` is not installed. Setting `DROMIC_BACKEND=numpy|numba|rust|auto` overrides startup explicitly; invalid values raise `ValueError` loudly.
* **Optional `dromic[rust]` (`dromic-rs` ABI v3) multi-ISA SIMD + Rayon backend (Rhumb + Native Karney Geodesics + Rhumb Polygons + Fused Geometry):** Built as an independent companion PyPI wheel (`PyO3 0.30` + `rust-numpy 0.30`, `#[pymodule(gil_used = false)]`) on top of the standalone `#![no_std]` + `libm`-compatible `dromic-core` Rust crate, while core `dromic` remains a 100% pure-Python `py3-none-any` wheel. Pure-Rust runtime CPUID dispatch selects `AVX-512` (8-lane), `AVX2+FMA` (4-lane), `ARM NEON` (2-lane), or `Scalar` (1-lane) with zero external C/C++ libraries and `#![deny(unsafe_code)]` enforced outside `simd/arch/`. Setting `DROMIC_SIMD=scalar|neon|avx2|avx512` before first load pins a specific host-supported ISA for deterministic testing.
  * **Zero-`pyproj`-import guarantee:** Under both `"numpy"` and `"rust"` geodesic modes, every geodesic, `GeodesicLine`, `Ellipsoid.geodesic_*`, `{geodesic,rhumb}_polygon_area_perimeter`, `geodesic_[segment_]intersect`, `geodesic_rhumb_[segment_]intersect[ions]`, `{geodesic,rhumb}_cross_track`, `{geodesic,rhumb}_nearest_on_path`, and `RhumbPointTable(..., metric="geodesic")` call **never imports `pyproj`**.
  * **Rust precision & determinism contract:** Bounded-domain Remez/Estrin FMA SIMD transcendentals (`sincos_deg_r45`, `tan_half_chi`, `ln_pos`/`asinh_fast`, `atan_deg_unit`) are verified to `<= 0.583 ULP`, achieving **`<= 15 nanometers`** max true WGS84 error against 60-digit exact math (`14.90 nanometers` rhumb inverse, `12.48 nanometers` rhumb direct, `<= 15 nanometers` Karney geodesic vs. `pyproj.Geod`, `<= 15 nanometers` loxodrome–orthodrome surface residual, `< 1e-2 m²` Karney 2024b rhumb polygon area; `<= 25` / `<= 30 nanometers` combined 1.2M-pair CI gate including `float64` quadrature oracle roundoff) and `<= 1e-9 deg` max azimuth error across 1,200,000 stratified global pairs, with masked exact scalar IEEE 754 fallback (including Karney's `Astroid` antipodal solver). Results are bit-exact (`0 ULP`) between `1T` and multi-core Rayon and across ISAs (`scalar == avx2 == avx512 == neon`), and symmetric `pdist` matrices guarantee `mat[i, j] == mat[j, i]`.
  * **Rust threading & fork safety:** Passing `parallel=False` (via `set_backend`/`set_rhumb_backend`/`set_geodesic_backend`/`backend`/`rhumb_backend`/`geodesic_backend`) or per-call `threads=1` executes inline on the calling thread without ever initializing Rayon (100% `os.fork()`-safe). With `parallel=True` (default, `parallel_threshold=512`), `threads=None` dispatches large batches to Rayon's global work-stealing pool and `threads=k` (`k > 1`) uses a lazily cached `k`-thread Rayon pool while releasing the GIL via `py.detach()`.
* **Optional `dromic[pyproj]` backend:** Installs `pyproj` for optional C GeographicLib delegation (`set_geodesic_backend("pyproj")`, lazily imported on first geodesic call) and oracle cross-checks.
* **Optional `dromic[numba]` backend:** `set_rhumb_backend("numba", ...)` or thread/task-scoped `with rhumb_backend("numba", ...):` (`contextvars`) lazily imports `_rhumb_numba.py` (`@numba.njit(fastmath=False, cache=True)`, including `TILE=128` AVX2 micro-tiled batch kernels and packed 29-`float64` custom `Ellipsoid` kernels), activating `numba.prange` at `threshold = 512` whenever `numba.get_num_threads() > 1`.
* **Shared persistent thread pool (`dromic._pool`):** `rhumb_*`, `geodesic_{inverse,direct,distance,azimuth}`, `geodesic_{cdist,pdist}`, `geodesic_{intersect,segment_intersect,cross_track}`, `geodesic_rhumb_[segment_]intersect`, and `rhumb_cross_track` share a process-wide lazy bounded `ThreadPoolExecutor` (`max_workers = min(32, max(8, cpu_count))`) that runs slice `0` inline on the caller thread, keeps thread-local NumPy scratch pools warm across calls, avoids nested-pool deadlocks via a TLS worker tag, resets safely across `os.fork()`, shuts down cleanly on interpreter exit (`atexit` + `sys.is_finalizing()`), and cancels + awaits in-flight futures before propagating any exception so no worker mutates a caller's `out=` buffer after return.
* **Python 3.13t / 3.14t (`Py_GIL_DISABLED`) readiness:** Core `dromic` ships a pure-Python `py3-none-any` wheel (never re-enables the GIL) with immutable atomic `_BackendBundle`, `_LinesBundle`, `_EllipsoidBundle`, and `_GeodesicBundle` snapshots under `_BACKEND_LOCK`, per-OS-thread `threading.local()` NumPy scratch pools, immutable `_GEOD_THREADS_CONFIG` / `_RHUMB_THREADS_CONFIG` tuples, and read-only `_nb_state` / `_ecef` publication; optional `dromic-rs` declares `#[pymodule(gil_used = false)]` and ships dedicated `cp314t` free-threaded wheels (alongside `cp311-abi3` for standard CPython `3.11+`).
