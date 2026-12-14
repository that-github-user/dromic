# Conventions & API Contract

## Public Functions, Classes & Types (67 Exports in `dromic.__all__` + 15 in `dromic.numba` + 30 in `dromic.rust`)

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
    set_backend,
    set_geodesic_backend,
    set_geodesic_threads,
    set_numba_parallel,
    set_rhumb_backend,
    set_rhumb_threads,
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
| `from_lonlat` / `to_lonlat` | `(coords)` (`(..., 2)` NumPy / `MaskedArray` / Array API or `__geo_interface__` `Point`/`MultiPoint`/`LineString`/`Polygon`) | Swapped `(..., 2)` `(lat, lon)` or `(lon, lat)` array |
| `rhumb_leg_lengths` | `(lats, lons)` (1-D equal-length arrays) | `FloatArray` of shape `(max(0, M - 1),)` |
| `rhumb_path_length` | `(lats, lons)` (1-D equal-length arrays) | `float` total meters (`0.0` if `M <= 1`) |
| `rhumb_intermediate` | `(lat1, lon1, lat2, lon2, *, n_points=None, max_del_s=None, include_start=True, include_end=True)` | `(lats, lons)` |
| `geodesic_leg_lengths` | `(lats, lons)` (1-D equal-length arrays) | `FloatArray` of shape `(max(0, M - 1),)` |
| `geodesic_path_length` | `(lats, lons)` (1-D equal-length arrays) | `float` total meters (`0.0` if `M <= 1`) |
| `geodesic_intermediate` | `(lat1, lon1, lat2, lon2, *, n_points=None, max_del_s=None, include_start=True, include_end=True)` | `(lats, lons)` |
| `geodesic_nearest_on_path` | `(lats, lons, lat3, lon3)` (`M >= 2` polyline + scalar or broadcast array query) | `(leg_index, xtd_m, atd_m)` (`-1, nan, nan` if invalid) |
| `rhumb_nearest_on_path` | `(lats, lons, lat3, lon3)` (`M >= 2` polyline + scalar or broadcast array query) | `(leg_index, xtd_m, atd_m)` (`-1, nan, nan` if invalid) |
| `geodesic_intersect` | `(lat1, lon1, azi1, lat2, lon2, azi2, *, threads=None)` (scalars or broadcast arrays) | `(lat, lon, s1, s2)` (`nan` lanes if collinear/divergent) |
| `geodesic_segment_intersect` | `(lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4, *, threads=None)` (scalars or broadcast arrays) | `(lat, lon, s1, s2)` (`nan` lanes if miss/degenerate/collinear) |
| `geodesic_polygon_area_perimeter` | `(lats, lons)` (1-D equal-length arrays) | `(area_m2, perimeter_m)` (`float`, CCW positive) |

### Custom Ellipsoids, Stateful Primitives & Runtime Configuration

| API | Inputs / Methods | Outputs |
| :--- | :--- | :--- |
| `Ellipsoid(a, f, *, name="")` | `.from_inv_f(a, inv_f, *, name="")`, `.rhumb_{inverse,direct,distance,azimuth}(..., *, out=None, threads=None)` (NumPy, optional Numba, optional Rust & Array API), `.rhumb_*_scalar`, `.geodesic_{inverse,direct,distance,azimuth}[_scalar]`, `.geodesic_polygon_area_perimeter`, properties `.a`, `.b`, `.f`, `.n`, `.e2`, `.rq`, `.is_sphere`, `.name` | Immutable ellipsoid (`\|f\| <= 0.01`, exact `f == 0` sphere) |
| Presets (`WGS84`, `GRS80`, `NAD83`, `CLARKE1866`, `FAI_SPHERE`, `MARS`, `MOON`) | Pre-instantiated `Ellipsoid` constants | Ready-to-use immutable `Ellipsoid` instances |
| `RhumbLine(lat1, lon1, azi)` | `.from_inverse(...)`, `.position(s12)`, `.position_scalar(s12)`, `.sample_uniform(n_points, del_s, *, include_start=False)` | `(RhumbLine, s12)` / `(lat2, lon2)` / `(lats, lons)` |
| `GeodesicLine(lat1, lon1, azi1)` | `.from_inverse(...)`, `.position(s12)`, `.position_scalar(s12)`, `.sample_uniform(n_points, del_s, *, include_start=False)` | `(GeodesicLine, s12)` / `(lat2, lon2, azi2)` / `(lats, lons)` |
| `RhumbPoint(lat, lon)` | `.inverse_to(other)`, `.distance_to(other)`, `.azimuth_to(other)` | `(azi, s12)` / `s12` / `azi` (native `float`) |
| `RhumbPointTable(lats, lons)` | `.distance_edges(u_idx, v_idx, *, out=None, threads=None)`, `.inverse_edges(u_idx, v_idx, *, out=None, threads=None)`, `.azimuth_edges(u_idx, v_idx, *, out=None, threads=None)`, `.distance_from(u, v_idx, *, out=None, threads=None)`, `.inverse_from(u, v_idx, *, out=None, threads=None)`, `.azimuth_from(u, v_idx, *, out=None, threads=None)`, `.pdist(*, condensed=False, out=None, threads=None)`, `.cdist(other, *, out=None, threads=None)`, `.within_radius(lat, lon, radius_m, *, metric="rhumb")`, `.nearest_k(lat, lon, k, *, metric="rhumb")`, `.lats`, `.lons`, `.state` (`(V, 11)` read-only) | `FloatArray`, `(azi, s12)`, or `(indices, distances)` |
| `get_backend()` / `set_backend(backend, *, parallel=None, parallel_threshold=None)` | `backend`: `"numpy"` \| `"numba"` \| `"rust"` \| `"auto"` (resolves `"rust"` -> `"numba"` -> `"numpy"` for rhumb and `"rust"` -> `"pyproj"` for geodesic) | Active backend name / `None` |
| `backend(backend, *, parallel=None, parallel_threshold=None)` | `with dromic.backend(...):` (switches rhumb & geodesic atomically) | Unified thread- and asyncio-task-scoped context manager |
| `get_rhumb_backend()` / `set_rhumb_backend(backend, *, parallel=None, parallel_threshold=None)` | `backend: RhumbBackend` (`"numpy"` \| `"numba"` \| `"rust"`) | Active rhumb backend name / `None` |
| `rhumb_backend(backend, *, parallel=None, parallel_threshold=None)` | `with dromic.rhumb_backend(...):` | Thread- and asyncio-task-scoped rhumb context manager |
| `get_geodesic_backend()` / `set_geodesic_backend(backend, *, parallel=None, parallel_threshold=None)` | `backend: GeodesicBackend` (`"pyproj"` \| `"rust"`) | Active geodesic backend name / `None` |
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

### `dromic.rust` Direct `METH_FASTCALL` Submodule (30 Exports)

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
| `geodesic_cross_track_scalar` | `(lat1, lon1, lat2, lon2, lat3, lon3, clamp: bool = False)` | `tuple[float, float]` (`xtd, atd`) |
| `rhumb_cross_track_scalar` | `(lat1, lon1, lat2, lon2, lat3, lon3, clamp: bool = False)` | `tuple[float, float]` (`xtd, atd`) |

*(All `pack_*` buffers share the exact binary layouts used by `dromic._lines`, `dromic._ellipsoid`, and `dromic.numba`, so `RhumbPointTable`, `RhumbPoint`, `RhumbLine`, `GeodesicLine`, and `Ellipsoid` instances interoperate transparently across backends.)*

## Coordinate, Unit, and Angle Rules

1. **Latitude First:** Every signature places latitude before longitude (`lat, lon`), including `(M, 2)` arrays in `*_cdist` / `*_pdist`. In pure-Python `pyproj` mode, geodesic functions and `GeodesicLine` swap arguments internally to match `pyproj.Geod`'s `(lon, lat)` order; in native `"rust"` mode (active automatically when `dromic-rs` is installed), coordinates stay latitude-first end to end.
2. **Reference Ellipsoid:** Top-level functions operate on WGS84 (`a = 6378137.0 m`, `1/f = 298.257223563`) with zero dispatch overhead. Custom bodies use `Ellipsoid(a, f)` / `Ellipsoid.from_inv_f(a, inv_f)` or presets (`WGS84`, `GRS80`, `NAD83`, `CLARKE1866`, `FAI_SPHERE`, `MARS`, `MOON`), supporting oblate, spherical (`f == 0`), and prolate ellipsoids with `|f| <= 0.01` (`ValueError` otherwise).
3. **Units:** Degrees in, degrees out; distances `s12`, `xtd`, `atd`, `del_s`, and perimeters in meters (`float64`); polygon areas in square meters (`m²`). Small numerical errors in documentation are stated in **nanometers** (`10⁻⁹ m`, not nautical miles; nautical miles are abbreviated `nmi`).
4. **Azimuth Range (`[0, 360)`):** Clockwise from true North (`0°` = North, `90°` = East, `180°` = South, `270°` = West). IEEE 754 negative-tiny wrap edge cases (e.g., `-1e-17 % 360.0 == 360.0`) and `-0.0` are canonicalized to `+0.0`.
5. **Geodesic `azi2` Convention:** Forward azimuth at the destination (`return_back_azimuth=False` in `pyproj.Geod`, matching Karney 2013 `azi2`), so `azi1 == azi2` along equator and meridian legs, matching rhumb courses.
6. **Exact Longitude Wrapping (`[-180, 180)` up to `±DBL_MAX`):** Input longitudes accept any finite degree value up to `±DBL_MAX` (`±1.797e308`). Shortest longitude differences follow GeographicLib 2.0+ `Math::AngDiff` with exact IEEE 754 `remainder(..., 360.0)` (preserving `±180°` sign so `0° -> +180°` goes East and `0° -> -180°` goes West). Output longitudes `lon2` are normalized into `[-180, 180)` with canonical `+0.0`, preserving all 53 mantissa bits in `[-180, 180)` and pre-reducing both `lon1` and `dlon_deg` before addition.
7. **Cross-Track, Clamping, Polyline Nearest, Spatial Queries & Intersection Conventions:**
   * **`geodesic_cross_track` / `rhumb_cross_track`:** Returns `(xtd, atd)` in meters for query point `(lat3, lon3)` relative to the reference track `1 -> 2`. `xtd` is signed geodesic distance (**positive to starboard/right**, **negative to port/left**, canonical `+0.0`); `atd` is signed along-track distance from `(lat1, lon1)`. When `clamp=True` and the intercept falls outside `[0, s12]`, the distance clamps to the **nearer endpoint `min(dist(P1, P3), dist(P2, P3))`** (preventing trans-oceanic wraparound errors when `s12 > 10,000 km`). Coincident `(lat3, lon3) == (lat1, lon1)` returns `(0.0, 0.0)`; degenerate zero-length legs (`s12 == 0`) or invalid inputs return `(NaN, NaN)`. Both `geodesic_cross_track` and `rhumb_cross_track` accept `threads=` to parallelize batch execution (`0 ULP` parity).
   * **`geodesic_nearest_on_path` / `rhumb_nearest_on_path(lats, lons, lat3, lon3)`:** Accepts a scalar or NumPy-broadcast array of query points `(lat3, lon3)` against a finite polyline (`M >= 2`). Uses provable 3-D ECEF chord-sagitta prefiltering (zero false pruning) before evaluating clamped cross-track across surviving legs, returning `(leg_index, xtd_m, atd_m)` minimizing `abs(xtd_m)` (`int, float, float` for scalars; `(NDArray[np.intp], FloatArray, FloatArray)` for arrays; `-1, nan, nan` on invalid queries or polylines with no valid finite leg).
   * **`geodesic_intersect(lat1, lon1, azi1, lat2, lon2, azi2, *, threads=None)`:** Supports both scalar and NumPy-broadcast array inputs (`threads=` parallelizes large batches with `0 ULP` parity). Returns `(lat, lon, s1, s2)` for the closest primary intersection minimizing `|s1| + |s2|`, or `NaN` lanes for invalid, collinear/coincident (checked uniformly in 3-D via `||n1 x n2|| <= 1e-12`, including poles with distinct longitudes), or grazing non-convergent (`residual > 1e-6 m`) inputs.
   * **`geodesic_segment_intersect(lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4, *, threads=None)`:** Supports both scalar and NumPy-broadcast array inputs (`threads=` supported). Solves the intersection of two finite geodesic segments `P1 -> P2` and `P3 -> P4` using midpoint seeding and a 2-seed near-antipodal ambiguity fallback, returning `(lat, lon, s1, s2)` when the crossing lies within `[-1e-6 m, leg_len + 1e-6 m]` of both segments (clamped into `[0, leg_len]` for exact endpoints) and `NaN` when the segments miss, are degenerate (`len == 0`), or are collinear/overlapping.
   * **`RhumbPointTable.within_radius` / `nearest_k`:** Uses a lazy thread-safe `(V, 3)` ECEF chord lower-bound prefilter (`||P - Q||_ECEF <= d_geod <= d_rhumb`, zero false negatives) with `metric="rhumb"` (default) or `metric="geodesic"`. Returns `(indices, distances)` sorted by ascending distance with deterministic ascending vertex-index tie-breaks. Raises `ValueError` for invalid `metric`, negative `k`, or `bool` `k`; returns empty `(intp[], float64[])` arrays for empty tables, `k == 0`, `radius_m < 0`, or invalid (`NaN`/`Inf`/`|lat| > 90°`) query coordinates.

## Broadcasting, `dtype`, `MaskedArray`, `out=`, and Array API

* **NumPy broadcasting & `dtype`:** Inputs broadcast like NumPy ufuncs (`np.broadcast_shapes`); incompatible shapes raise `ValueError`. `float64` and `float32` `ndarray`s pass through promotion zero-copy (staged per tile in NumPy, widened in registers in Numba, or widened via hardware SIMD instructions in Rust); NumPy, Numba, and Rust outputs are `float64`.
* **`np.ma.MaskedArray` mask-to-`NaN` rule:** Any `np.ma.MaskedArray` passed to `dromic` has its masked lanes converted to `NaN` via `np.ma.filled(..., np.nan)` during input promotion, returning a standard `float64` `ndarray` with `NaN` in every masked lane (never silently computing on hidden unmasked data).
* **Scalar / 0-D inputs return native Python `float`s:** All-scalar or 0-D `ndarray` inputs return native Python `float`s or tuples of `float`s. *(Static typing note: `ArrayInput` maps 0-D `np.array(37.5)` to `FloatArray` in `mypy`, while runtime Tier-3 unboxes 0-D arrays to `float`.)*
* **Preallocated `out=` buffers:** Array calls to `rhumb_{inverse,direct,distance,azimuth}`, `Ellipsoid.rhumb_{inverse,direct,distance,azimuth}`, `geodesic_{inverse,direct,distance,azimuth}`, `*_cdist`, `*_pdist`, `*_cross_track`, and `RhumbPointTable.{*_edges,*_from,pdist,cdist}` accept `out=`. Buffers must be C-contiguous, writeable `np.float64` `ndarray`s matching the expected shape with no overlap between output buffers; inputs aliasing `out` are copied safely before writing. Passing `out=` with scalar or 0-D inputs raises `ValueError`.
* **Zero-dependency Python Array API (`__array_namespace__`, 2023.12):** When any input to `rhumb_inverse`, `rhumb_direct`, `rhumb_distance`, `rhumb_azimuth`, `rhumb_cdist`, `rhumb_pdist`, `rhumb_leg_lengths`, `rhumb_path_length`, `rhumb_intermediate` (with `n_points=`), or `Ellipsoid.rhumb_{inverse,direct,distance,azimuth}` is a non-NumPy Array API tensor exposing `__array_namespace__` (e.g., JAX, PyTorch CPU/CUDA/MPS, CuPy, Dask, `array-api-strict`), `dromic` automatically dispatches to `src/dromic/_rhumb_array_api.py` (pure functional, zero in-place ops, zero host syncs, `NaN`-free autodiff including singular polar and coincident `atan2` guards).
  * **Precision & host-sync notes:** `float64` tensors (e.g., `jax_enable_x64=True`, `torch.float64`, `cupy.float64`) achieve nanometer precision (`0 ULP` on IEEE-754 host math; `~15 nanometers` max diff under XLA `jax.jit`). `float32` tensors (PyTorch/JAX default) use a dtype-scaled zonal threshold (`smallest_normal * 1e4`) and provide `~0.5–2 m` precision limited by the 24-bit significand. `rhumb_path_length` returns a 0-D namespace tensor (no host `.item()` sync); `rhumb_intermediate` with `max_del_s=` raises `TypeError` on Array API tensors because the output length depends on data values; passing `out=` or `threads=` with Array API tensors raises `ValueError`.

## Ecosystem Interop Recipes (GeoPandas, Shapely, Pandas, Polars, Xarray)

* **GeoPandas / Shapely / GeoJSON (`(x=lon, y=lat)` -> `from_lonlat` / `to_lonlat` / `order="lonlat"`):**
  ```python
  # Zero-dependency __geo_interface__ or (..., 2) array conversion:
  # latlon = dromic.from_lonlat(geom)  # Point, MultiPoint, LineString, Polygon exterior, or (N, 2) array
  # lonlat = dromic.to_lonlat(latlon)
  # Or pass (N, 2) [lon, lat] directly into pairwise matrices:
  # mat = dromic.geodesic_pdist(coords, order="lonlat")
  # cmat = dromic.rhumb_cdist(coords1, coords2, order="lonlat")
  ```
* **Pandas / Polars Series:** Pandas `Series` (`__array__`) can be passed directly (returns a `float64` `ndarray`); for Polars, use `df["lat1"].to_numpy(zero_copy_only=False)`.
* **Xarray (`DataArray` / Dask):** Wrap with `xr.apply_ufunc(dromic.rhumb_distance, lat1, lon1, lat2, lon2, dask="parallelized", output_dtypes=[float])` to preserve coordinates and lazy Dask chunking.

## Edge Cases & Batch `NaN` Safety

`dromic` **never raises on domain values inside a batch** and emits zero floating-point warnings:

* **Invalid Inputs:** Any lane with `|lat| > 90°`, `NaN`, or `±Inf` produces `NaN` in all output slots for that lane without affecting valid lanes. Read-only buffers and `np.meshgrid(..., copy=False)` broadcast views are never mutated.
* **Direct Rhumb Pole Overshoot & Pole Landing:** Overshooting a pole (`|mu2| > pi/2 + 4*eps`) returns `(NaN, NaN)`. Landing within `4*eps` (`~5.65 nanometers`, `10⁻⁹ m`, not nautical miles; reserve `nmi` for nautical miles) returns `(±90.0, wrap_lon180(lon1))` on meridians (`sin(azi) == 0`) and `(±90.0, NaN)` on oblique spirals.
* **Starting at a Pole (`|lat1| == 90°`), Zero/Negative `s12`, Coincident Points:** `s12 == 0` preserves `(lat1, wrap_lon180(lon1))`; `s12 < 0` steps backward along `(azi + 180) % 360`; coincident points return `s12 = 0.0` with deterministic azimuth in `[0, 360)`.

## Backends, Free-Threading (`Py_GIL_DISABLED`) & Concurrency

* **Pure-NumPy rhumb (`get_backend() == "numpy"`, default when `dromic-rs` is not installed):** Zero runtime dependency on `numba` or `dromic-rs`. Multi-threaded pure NumPy is enabled via `set_rhumb_threads(workers, *, threshold=32_768)` (default `(1, 32_768)`) or per-call `threads=N` across top-level rhumb functions, `Ellipsoid.rhumb_*`, and `RhumbPointTable`, dispatching `16,384`-element tile-aligned chunks per worker (`0 ULP` parity).
* **Unified backend selector & `DROMIC_BACKEND` environment variable:** `set_backend(backend, *, parallel=None, parallel_threshold=None)`, `get_backend()`, and the `contextvars`-scoped `with backend(...):` context manager switch both rhumb and geodesic backends atomically (`"rust"` sets both rhumb and geodesic to `"rust"`; `"numpy"` sets `"numpy"` / `"pyproj"`; `"numba"` sets `"numba"` / `"pyproj"`; `"auto"` resolves `"rust"` -> `"numba"` -> `"numpy"` for rhumb and `"rust"` -> `"pyproj"` for geodesic). Individual scopes remain available via `set_rhumb_backend`/`rhumb_backend` and `set_geodesic_backend`/`geodesic_backend`.
  * **Startup default:** Leaving `DROMIC_BACKEND` unset or empty automatically activates `("rust", "rust")` if the dedicated optional `dromic-rs` companion wheel is installed (emitting a `UserWarning` and falling back safely to `("numpy", "pyproj")` if an ABI-mismatched `dromic-rs` is present), and stays on pure-Python `("numpy", "pyproj")` otherwise — never eagerly importing `numba` or `pyproj`. Setting `DROMIC_BACKEND=numpy|numba|rust|auto` overrides startup explicitly (for example, `DROMIC_BACKEND=numpy` forces pure Python with zero `dromic_rs` import even when `dromic-rs` is installed). Invalid `DROMIC_BACKEND` values raise `ValueError` loudly; requesting an uninstalled explicit extra raises an actionable `ImportError`.
* **Optional `dromic[rust]` (`dromic-rs`) multi-ISA SIMD + Rayon backend (Rhumb + Native Karney Geodesics + Fused Geometry):** Built as an independent companion PyPI wheel (`PyO3 0.30` + `rust-numpy 0.30`, `#[pymodule(gil_used = false)]`) while core `dromic` remains a 100% pure-Python `py3-none-any` wheel. Pure-Rust runtime CPUID dispatch selects `AVX-512` (8-lane), `AVX2+FMA` (4-lane), `ARM NEON` (2-lane), or `Scalar` (1-lane) with zero external C/C++ libraries and `#![deny(unsafe_code)]` enforced outside `simd/arch/`. Setting `DROMIC_SIMD=scalar|neon|avx2|avx512` before first load pins a specific host-supported ISA for deterministic testing.
  * **Zero-`pyproj`-import guarantee:** When the geodesic backend is `"rust"` (automatic when `dromic-rs` is installed, or via `set_backend("rust")` / `set_geodesic_backend("rust")` / `DROMIC_BACKEND=rust`), every geodesic, `GeodesicLine`, `Ellipsoid.geodesic_*`, `geodesic_polygon_area_perimeter`, `geodesic_[segment_]intersect`, `{geodesic,rhumb}_cross_track`, `{geodesic,rhumb}_nearest_on_path`, and `RhumbPointTable(..., metric="geodesic")` call executes natively in Rust and **never imports `pyproj`**.
  * **Rust precision & determinism contract:** Bounded-domain Remez/Estrin FMA SIMD transcendentals (`sincos_deg_r45`, `tan_half_chi`, `ln_pos`/`asinh_fast`, `atan_deg_unit`) are verified to `<= 0.583 ULP`, achieving **`<= 15 nanometers`** max true WGS84 error against 60-digit exact math (`14.90 nanometers` rhumb inverse, `12.48 nanometers` rhumb direct, `<= 15 nanometers` Karney geodesic vs. `pyproj.Geod`; `<= 25` / `<= 30 nanometers` combined 1.2M-pair CI gate including `float64` quadrature oracle roundoff) and `<= 1e-9 deg` max azimuth error across 1,200,000 stratified global pairs, with masked exact scalar IEEE 754 fallback (including Karney's `Astroid` antipodal solver). Results are bit-exact (`0 ULP`) between `1T` and multi-core Rayon and across ISAs (`scalar == avx2 == avx512 == neon`), and symmetric `pdist` matrices guarantee `mat[i, j] == mat[j, i]`.
  * **Rust threading & fork safety:** Passing `parallel=False` (via `set_backend`/`set_rhumb_backend`/`set_geodesic_backend`/`backend`/`rhumb_backend`/`geodesic_backend`) or per-call `threads=1` executes inline on the calling thread without ever initializing Rayon (100% `os.fork()`-safe). With `parallel=True` (default, `parallel_threshold=512`), `threads=None` dispatches large batches to Rayon's global work-stealing pool and `threads=k` (`k > 1`) uses a lazily cached `k`-thread Rayon pool while releasing the GIL via `py.detach()`.
* **Optional `dromic[numba]` backend:** `set_rhumb_backend("numba", ...)` or thread/task-scoped `with rhumb_backend("numba", ...):` (`contextvars`) lazily imports `_rhumb_numba.py` (`@numba.njit(fastmath=False, cache=True)`, including `TILE=128` AVX2 micro-tiled batch kernels and packed 29-`float64` custom `Ellipsoid` kernels), activating `numba.prange` at `threshold = 512` whenever `numba.get_num_threads() > 1`.
* **Lazy `pyproj`, GIL-free geodesic threads & persistent shared pool (`dromic._pool`):** `pyproj` is imported lazily on the first geodesic call (`~50 ms` rhumb-only import). `geodesic_{inverse,direct,distance,azimuth}`, `geodesic_{cdist,pdist}`, `geodesic_{intersect,segment_intersect,cross_track}`, and `rhumb_cross_track` support GIL-free threading via `set_geodesic_threads(workers, *, threshold=16_384)` (default `(1, 16_384)`) or per-call `threads=N`. Both rhumb and geodesic multi-threading share a process-wide lazy bounded `ThreadPoolExecutor` (`max_workers = min(32, max(8, cpu_count))`) that runs slice `0` inline on the caller thread, keeps thread-local NumPy scratch pools warm across calls, avoids nested-pool deadlocks via a TLS worker tag, resets safely across `os.fork()`, shuts down cleanly on interpreter exit (`atexit` + `sys.is_finalizing()`), and cancels + awaits in-flight futures before propagating any exception so no worker mutates a caller's `out=` buffer after return.
* **Python 3.13t / 3.14t (`Py_GIL_DISABLED`) readiness:** Core `dromic` ships a pure-Python `py3-none-any` wheel (never re-enables the GIL) with immutable atomic `_BackendBundle`, `_LinesBundle`, and `_EllipsoidBundle` snapshots under `_BACKEND_LOCK`, per-OS-thread `threading.local()` NumPy scratch pools, immutable `_GEOD_THREADS_CONFIG` / `_RHUMB_THREADS_CONFIG` tuples, and read-only `_nb_state` / `_ecef` publication; optional `dromic-rs` declares `#[pymodule(gil_used = false)]` and ships dedicated `cp314t` free-threaded wheels (alongside `cp311-abi3` for standard CPython `3.11+`).
