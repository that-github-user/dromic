# Conventions & API Contract

## Public Functions, Classes & Types (37 Exports in `dromic.__all__`)

```python
from dromic import (
    GeodesicLine,
    RhumbBackend,
    RhumbLine,
    RhumbPoint,
    __version__,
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
    get_numba_parallel,
    get_rhumb_backend,
    rhumb_azimuth,
    rhumb_azimuth_scalar,
    rhumb_backend,
    rhumb_direct,
    rhumb_direct_scalar,
    rhumb_distance,
    rhumb_distance_scalar,
    rhumb_intermediate,
    rhumb_inverse,
    rhumb_inverse_scalar,
    rhumb_leg_lengths,
    rhumb_path_length,
    set_geodesic_threads,
    set_numba_parallel,
    set_rhumb_backend,
)
```

### Core Rhumb & Geodesic Batch / Scalar APIs

| API | Inputs | Outputs |
| :--- | :--- | :--- |
| `rhumb_inverse` | `(lat1, lon1, lat2, lon2, *, out=None)` | `(azi, s12)` |
| `rhumb_direct` | `(lat1, lon1, azi, s12, *, out=None)` | `(lat2, lon2)` |
| `rhumb_distance` | `(lat1, lon1, lat2, lon2, *, out=None)` | `s12` |
| `rhumb_azimuth` | `(lat1, lon1, lat2, lon2, *, out=None)` | `azi` |
| `geodesic_inverse` | `(lat1, lon1, lat2, lon2, *, out=None, threads=None)` | `(azi1, azi2, s12)` |
| `geodesic_direct` | `(lat1, lon1, azi1, s12, *, out=None, threads=None)` | `(lat2, lon2, azi2)` |
| `geodesic_distance` | `(lat1, lon1, lat2, lon2, *, out=None, threads=None)` | `s12` |
| `geodesic_azimuth` | `(lat1, lon1, lat2, lon2, *, out=None, threads=None)` | `azi1` |
| `geodesic_cross_track` | `(lat1, lon1, lat2, lon2, lat3, lon3, *, out=None)` | `(xtd, atd)` |
| `rhumb_inverse_scalar` | `(lat1, lon1, lat2, lon2)` (scalars) | `tuple[float, float]` |
| `rhumb_direct_scalar` | `(lat1, lon1, azi, s12)` (scalars) | `tuple[float, float]` |
| `rhumb_distance_scalar` | `(lat1, lon1, lat2, lon2)` (scalars) | `float` |
| `rhumb_azimuth_scalar` | `(lat1, lon1, lat2, lon2)` (scalars) | `float` |
| `geodesic_inverse_scalar` | `(lat1, lon1, lat2, lon2)` (scalars) | `tuple[float, float, float]` |
| `geodesic_direct_scalar` | `(lat1, lon1, azi1, s12)` (scalars) | `tuple[float, float, float]` |
| `geodesic_distance_scalar` | `(lat1, lon1, lat2, lon2)` (scalars) | `float` |
| `geodesic_azimuth_scalar` | `(lat1, lon1, lat2, lon2)` (scalars) | `float` |
| `geodesic_cross_track_scalar` | `(lat1, lon1, lat2, lon2, lat3, lon3)` (scalars) | `tuple[float, float]` |

### Polylines, Waypoint Sampling & Polygons

| API | Inputs | Outputs |
| :--- | :--- | :--- |
| `rhumb_leg_lengths` | `(lats, lons)` (1-D equal-length arrays) | `FloatArray` of shape `(max(0, M - 1),)` |
| `rhumb_path_length` | `(lats, lons)` (1-D equal-length arrays) | `float` total meters (`0.0` if `M <= 1`) |
| `rhumb_intermediate` | `(lat1, lon1, lat2, lon2, *, n_points=None, max_del_s=None, include_start=True, include_end=True)` | `(lats, lons)` |
| `geodesic_leg_lengths` | `(lats, lons)` (1-D equal-length arrays) | `FloatArray` of shape `(max(0, M - 1),)` |
| `geodesic_path_length` | `(lats, lons)` (1-D equal-length arrays) | `float` total meters (`0.0` if `M <= 1`) |
| `geodesic_intermediate` | `(lat1, lon1, lat2, lon2, *, n_points=None, max_del_s=None, include_start=True, include_end=True)` | `(lats, lons)` |
| `geodesic_polygon_area_perimeter` | `(lats, lons)` (1-D equal-length arrays) | `(area_m2, perimeter_m)` (`float`, CCW positive) |

### Stateful Primitives & Runtime Configuration

| API | Inputs / Methods | Outputs |
| :--- | :--- | :--- |
| `RhumbLine(lat1, lon1, azi)` | `.from_inverse(lat1, lon1, lat2, lon2)`, `.position(s12)`, `.position_scalar(s12)`, `.sample_uniform(n_points, del_s, *, include_start=False)` | `(RhumbLine, s12)` / `(lat2, lon2)` / `(lats, lons)` |
| `GeodesicLine(lat1, lon1, azi1)` | `.from_inverse(lat1, lon1, lat2, lon2)`, `.position(s12)`, `.position_scalar(s12)`, `.sample_uniform(n_points, del_s, *, include_start=False)` | `(GeodesicLine, s12)` / `(lat2, lon2, azi2)` / `(lats, lons)` |
| `RhumbPoint(lat, lon)` | `.inverse_to(other)`, `.distance_to(other)`, `.azimuth_to(other)` | `(azi, s12)` / `s12` / `azi` (native `float`) |
| `get_rhumb_backend()` / `set_rhumb_backend(backend, *, parallel=None, parallel_threshold=None)` | `backend: RhumbBackend` (`"numpy"` \| `"numba"`) | Active backend name / `None` |
| `rhumb_backend(backend, *, parallel=None, parallel_threshold=None)` | `with dromic.rhumb_backend(...):` | Thread- and asyncio-task-scoped context manager |
| `get_numba_parallel()` / `set_numba_parallel(enabled, *, threshold=512)` | Boolean + element threshold (`>= 1`) | `(enabled, threshold)` / `None` |
| `get_geodesic_threads()` / `set_geodesic_threads(workers, *, threshold=65_536)` | Worker thread count (`>= 1`) + threshold (`>= 1`) | `(workers, threshold)` / `None` |

## Coordinate, Unit, and Angle Rules

1. **Latitude First:** Every signature places latitude before longitude (`lat, lon`). Internally, geodesic functions and `GeodesicLine` swap arguments to match `pyproj.Geod`'s `(lon, lat)` order.
2. **Ellipsoid:** WGS84 (`a = 6378137.0 m`, `1/f = 298.257223563`).
3. **Units:** Degrees in, degrees out; distances `s12`, `xtd`, `atd`, `del_s`, and perimeters in meters (`float64`); polygon areas in square meters (`m²`). Small numerical errors in documentation are stated in **nanometers** (`10⁻⁹ m`, not nautical miles; nautical miles are abbreviated `nmi`).
4. **Azimuth Range (`[0, 360)`):** Clockwise from true North (`0°` = North, `90°` = East, `180°` = South, `270°` = West). IEEE 754 negative-tiny wrap edge cases (e.g., `-1e-17 % 360.0 == 360.0`) and `-0.0` are canonicalized to `+0.0`.
5. **Geodesic `azi2` Convention:** Forward azimuth at the destination (`return_back_azimuth=False` in `pyproj.Geod`, matching Karney 2013 `azi2`), so `azi1 == azi2` along equator and meridian legs, matching rhumb courses.
6. **Exact Longitude Wrapping (`[-180, 180)` up to `±DBL_MAX`):** Input longitudes accept any finite degree value up to `±DBL_MAX` (`±1.797e308`). Shortest longitude differences follow GeographicLib 2.0+ `Math::AngDiff` with exact IEEE 754 `remainder(..., 360.0)` (preserving `±180°` sign so `0° -> +180°` goes East and `0° -> -180°` goes West). Output longitudes `lon2` are normalized into `[-180, 180)` with canonical `+0.0`, preserving all 53 mantissa bits in `[-180, 180)` (no lossy `(lon + 180) % 360 - 180` rounding) and pre-reducing both `lon1` and `dlon_deg` before addition.
7. **Cross-Track Sign Convention (`geodesic_cross_track`):** Returns `(xtd, atd)` in meters for query point `(lat3, lon3)` relative to the infinite geodesic line through `(lat1, lon1) -> (lat2, lon2)`: `xtd` is **positive to starboard/right** of course `1 -> 2` and **negative to port/left** (canonical `+0.0`); `atd` is signed along-track distance from `(lat1, lon1)` to the closest intercept point. Coincident `(lat3, lon3) == (lat1, lon1)` returns `(0.0, 0.0)`; degenerate zero-length reference legs (`s12 == 0`) or domain-invalid inputs return `(NaN, NaN)`.

## Broadcasting, `dtype`, `out=`, and Return Types

* Inputs broadcast like NumPy ufuncs (`np.broadcast_shapes`); incompatible shapes raise `ValueError`.
* **Zero-copy `float32` / AoS staging:** `float64` and `float32` `ndarray`s pass through promotion without allocating full upfront `float64` copies. In NumPy mode, `float32` and strided Array-of-Structures (`coords[:, 0]`) inputs are staged per 16K tile into the thread-local `float64` scratch pool; in Numba mode, inputs are widened directly to `float64` in registers. All outputs are `float64`.
* **Scalar / 0-D inputs return native Python `float`s:** When all coordinate inputs are scalars (`float`, `int`, `np.floating`, `np.integer`) or 0-D `ndarray`s, outputs are native Python `float`s or tuples of `float`s. *(Typing note: in static `mypy` checks, `ArrayInput` maps 0-D `np.array(37.5)` to `FloatArray`, while runtime Tier-3 unboxes 0-D arrays to native Python `float`s.)*
* **Dedicated `*_scalar` functions:** `rhumb_inverse_scalar`, `rhumb_direct_scalar`, `rhumb_distance_scalar`, `rhumb_azimuth_scalar`, `geodesic_inverse_scalar`, `geodesic_direct_scalar`, `geodesic_distance_scalar`, `geodesic_azimuth_scalar`, and `geodesic_cross_track_scalar` bypass array/broadcast dispatch entirely and always return native Python `float`s.
* **Preallocated `out=` buffers:** Array calls to `rhumb_inverse`, `rhumb_direct`, `rhumb_distance`, `rhumb_azimuth`, `geodesic_inverse`, `geodesic_direct`, `geodesic_distance`, `geodesic_azimuth`, and `geodesic_cross_track` accept `out=` (a single `FloatArray` for scalar-valued outputs, or a tuple of 2 or 3 `FloatArray`s for tuple outputs). Every `out` buffer must be a C-contiguous, writeable `np.float64` `ndarray` matching the broadcast shape with no memory overlap between output buffers; inputs aliasing an `out` buffer are copied safely before writing, and the exact `out` buffer object(s) are returned. Passing `out=` with scalar or 0-D inputs raises `ValueError`.
* **Array inputs (`any ndim >= 1`):** Outputs are `np.ndarray` (`dtype == np.float64`) matching the broadcast shape. In `"numpy"` mode, contiguous 1-D batches (`1 <= N <= 40`) and tiny `1 -> K` / `K -> 1` fan-outs (`1 <= K <= 48`) use pure-Python `math` loops (`_rhumb_scalar`); larger batches use a `threading.local` 16,384-element cache-tiled scratch workspace pool with broadcast hoisting for `1 -> K`, `K -> 1`, `(M, 1) x (1, K)`, `(1, K) x (M, 1)`, and batched `(..., M, 1) x (..., 1, K)` grids.

## Stateful Routing Primitives

All three stateful classes (`RhumbLine`, `GeodesicLine`, `RhumbPoint`) are immutable value objects implementing value equality (`__eq__`), hashing (`__hash__`), readable `__repr__`, and compact constructor-argument pickling (`__reduce__`):

* **`RhumbLine(lat1, lon1, azi)` / `RhumbLine.from_inverse(lat1, lon1, lat2, lon2)`:** Precomputes start-point auxiliary latitudes, polar distances, parallel radius, and course trig once. `.position(s12)`, `.position_scalar(s12)`, and `.sample_uniform(n_points, del_s, *, include_start=False)` automatically accelerate via `@numba.njit` when the Numba backend is active (respecting `with rhumb_backend(...):` scopes).
* **`GeodesicLine(lat1, lon1, azi1)` / `GeodesicLine.from_inverse(lat1, lon1, lat2, lon2)`:** Thin `pyproj.Geod` wrapper for single-track evaluation; `.sample_uniform(n_points, del_s, *, include_start=False)` delegates directly to public `pyproj.Geod.fwd_intermediate` (C `geod_lineinit` + `geod_position`).
* **`RhumbPoint(lat, lon)`:** Precomputes per-node auxiliary latitudes and TwoSum remainders once for graph search (A* / Dijkstra); `.distance_to(other)` skips `atan2d`/`wrap360` and meridional isometric series when only edge weights are needed, and accelerates via Numba when active.

## Waypoint Sampling & Polylines

* **`rhumb_intermediate` / `geodesic_intermediate`:** Sample equally spaced waypoints along a leg given exactly one of `n_points` or `max_del_s` (meters), with `include_start=True` and `include_end=True` by default. Included endpoints are pinned exactly to the input coordinates (with longitudes wrapped to `[-180, 180)`). `geodesic_intermediate` wraps public `pyproj.Geod.inv_intermediate` and cleanly handles edge cases (`n_points=1` with both endpoints raises `ValueError`; coincident endpoints in `max_del_s` mode return the start point).
* **`rhumb_leg_lengths` / `rhumb_path_length` & `geodesic_leg_lengths` / `geodesic_path_length`:** Accept 1-D equal-length `(lats, lons)` arrays (`ValueError` otherwise). `M <= 1` returns an empty `float64` array / `0.0`. `rhumb_leg_lengths` is vertex-hoisted (evaluating per-vertex trig and series once per vertex rather than twice per leg). Any domain-invalid vertex marks only its adjacent legs `NaN` (and `path_length` returns `NaN`).
* **`geodesic_polygon_area_perimeter(lats, lons)`:** Wraps public `pyproj.Geod.polygon_area_perimeter` (Karney 2013), implicitly closing the polygon and returning `(area_m2, perimeter_m)` with counter-clockwise area positive (`(0.0, 0.0)` for `M <= 1`, `(NaN, NaN)` if any vertex is invalid).

## Edge Cases & Batch `NaN` Safety

`dromic` **never raises on domain values inside a batch** and emits zero floating-point warnings:

* **Invalid Inputs:** Any lane with `|lat| > 90°`, `NaN`, or `±Inf` produces `NaN` in all output slots for that lane without affecting valid lanes. Input arrays (including read-only C-contiguous and `np.meshgrid(..., copy=False)` broadcast views) are never mutated.
* **Direct Rhumb Pole Overshoot:** A direct rhumb whose distance strictly passes beyond a pole (`|mu2| > pi/2 + 4*eps`) returns `(NaN, NaN)`.
* **Direct Rhumb Landing on a Pole:** Within `4*eps` (`~5.65 nanometers`, `10⁻⁹ m`, not nautical miles; reserve `nmi` for nautical miles) of a pole, returns `(±90.0, wrap_lon180(lon1))` for meridian courses (`sin(azi) == 0`) and `(±90.0, NaN)` for oblique courses that spiral infinitely into the pole.
* **Starting at a Pole (`|lat1| == 90°`):** `s12 == 0` returns `(lat1, wrap_lon180(lon1))`; moving along a meridian (`sin(azi) == 0`) preserves `lon1`; oblique or east/west movement with `s12 != 0` returns `lon2 = NaN`.
* **Zero & Negative `s12`:** `s12 == 0` preserves `(lat1, wrap_lon180(lon1))`; `s12 < 0` steps backward along the same course (`direct(..., azi, -s12)` matches `direct(..., (azi + 180) % 360, +s12)`).
* **Coincident Points:** `s12 = 0.0` with deterministic azimuth in `[0, 360)`.

## Optional Numba Backend, Context Scoping & Geodesic Multi-Threading

* **Default pure-NumPy/math rhumb backend (`get_rhumb_backend() == "numpy"`):** Zero runtime dependency on `numba`.
* **Optional `dromic[numba]` backend:** `set_rhumb_backend("numba", *, parallel=None, parallel_threshold=None)` lazily imports `dromic._rhumb_numba` and atomically switches scalar, batch, `RhumbLine`, and `RhumbPoint` kernels to `@numba.njit(fastmath=False, cache=True)` (with default LLVM inlining for fast cold JIT compilation).
* **Scoped backend overrides (`with rhumb_backend(...):`):** Temporarily overrides the backend and/or `parallel` settings for the current thread or `asyncio` task via `contextvars`. Scopes nest cleanly, restore on exceptions, do not interfere with concurrent threads/tasks, and leave zero extra dispatch overhead on scalar fast paths when no scope is active.
* **Multi-core Numba `prange`:** Enabled by default for batches at or above `threshold = 512` (`get_numba_parallel() == (True, 512)`) whenever `numba.get_num_threads() > 1`, configurable via `set_numba_parallel(enabled, *, threshold=512)` or per-scope via `rhumb_backend(...)`. Every `@numba.njit` kernel enforces `fastmath=False, cache=True` (verified by automated AST and runtime tests).
* **GIL-free multi-threaded geodesics (`pyproj.Geod`):** `geodesic_inverse`, `geodesic_direct`, and `geodesic_distance` support optional multi-threaded chunked execution via `set_geodesic_threads(workers, *, threshold=65_536)` (default `(1, 65_536)`) or per-call `threads=N`, releasing the GIL inside PROJ's C geodesic loop.
