# API Reference

Complete searchable reference for all **80 public exports** of `dromic`, plus the optional direct-scalar accelerator modules [`dromic.rust`](#direct-rust-scalars-dromicrust) (**39 exports**) and [`dromic.numba`](#numba-device-kernels-dromicnumba) (**15 exports**). See [Conventions & Recipes](conventions.md) for coordinate ordering, broadcasting, `out=` buffers, `MaskedArray`, Array API, and GIS / GeoArrow interoperability rules.

---

## Core Rhumb-Line Solvers

::: dromic.rhumb_inverse
::: dromic.rhumb_direct
::: dromic.rhumb_distance
::: dromic.rhumb_azimuth
::: dromic.rhumb_inverse_scalar
::: dromic.rhumb_direct_scalar
::: dromic.rhumb_distance_scalar
::: dromic.rhumb_azimuth_scalar

---

## Core Geodesic Solvers

::: dromic.geodesic_inverse
::: dromic.geodesic_inverse_full
::: dromic.geodesic_direct
::: dromic.geodesic_distance
::: dromic.geodesic_azimuth
::: dromic.geodesic_inverse_scalar
::: dromic.geodesic_inverse_full_scalar
::: dromic.geodesic_direct_scalar
::: dromic.geodesic_distance_scalar
::: dromic.geodesic_azimuth_scalar

---

## Polylines, Interpolation & Polygons

::: dromic.rhumb_intermediate
::: dromic.rhumb_leg_lengths
::: dromic.rhumb_path_length
::: dromic.rhumb_polygon_area_perimeter
::: dromic.geodesic_intermediate
::: dromic.geodesic_leg_lengths
::: dromic.geodesic_path_length
::: dromic.geodesic_polygon_area_perimeter

---

## Cross-Track, Intersections & Nearest-on-Path

::: dromic.rhumb_cross_track
::: dromic.rhumb_cross_track_scalar
::: dromic.rhumb_nearest_on_path
::: dromic.geodesic_cross_track
::: dromic.geodesic_cross_track_scalar
::: dromic.geodesic_nearest_on_path
::: dromic.geodesic_intersect
::: dromic.geodesic_segment_intersect
::: dromic.geodesic_rhumb_intersect
::: dromic.geodesic_rhumb_intersect_scalar
::: dromic.geodesic_rhumb_intersect_next
::: dromic.geodesic_rhumb_intersect_next_scalar
::: dromic.geodesic_rhumb_intersections_within
::: dromic.geodesic_rhumb_segment_intersect
::: dromic.geodesic_rhumb_segment_intersect_scalar
::: dromic.geodesic_rhumb_segment_intersections

---

## Pairwise Distance Matrices

::: dromic.rhumb_cdist
::: dromic.rhumb_pdist
::: dromic.geodesic_cdist
::: dromic.geodesic_pdist

---

## Stateful Primitives & Spatial Point Table

::: dromic.RhumbLine
::: dromic.GeodesicLine
::: dromic.RhumbPoint
::: dromic.RhumbPointTable

---

## Custom Reference Ellipsoids & Presets

::: dromic.Ellipsoid

### Built-In Ellipsoid Presets

| Preset | Description | Parameters |
| :--- | :--- | :--- |
| `dromic.WGS84` | World Geodetic System 1984 (default) | $a = 6\,378\,137.0\ \mathrm{m}$, $1/f = 298.257223563$ |
| `dromic.GRS80` | Geodetic Reference System 1980 | $a = 6\,378\,137.0\ \mathrm{m}$, $1/f = 298.257222101$ |
| `dromic.NAD83` | North American Datum 1983 (GRS80) | $a = 6\,378\,137.0\ \mathrm{m}$, $1/f = 298.257222101$ |
| `dromic.CLARKE1866` | Clarke 1866 reference ellipsoid | $a = 6\,378\,206.4\ \mathrm{m}$, $b = 6\,356\,583.8\ \mathrm{m}$ |
| `dromic.FAI_SPHERE` | FAI Earth sphere ($f = 0$, Clenshaw-free) | $a = 6\,371\,000.0\ \mathrm{m}$, $f = 0$ |
| `dromic.MARS` | IAU Mars reference ellipsoid | $a = 3\,396\,190.0\ \mathrm{m}$, $b = 3\,376\,200.0\ \mathrm{m}$ |
| `dromic.MOON` | IAU lunar reference sphere ($f = 0$, Clenshaw-free) | $a = 1\,737\,400.0\ \mathrm{m}$, $f = 0$ |

---

## GIS Coordinate Interop

::: dromic.from_lonlat
::: dromic.to_lonlat
::: dromic.to_geoarrow
::: dromic.GeoArrowPointArray

---

## Backend, Threading & Configuration

### Type Aliases & Metadata

- **`dromic.RhumbBackend`**: `Literal["numpy", "numba", "rust"]`
- **`dromic.GeodesicBackend`**: `Literal["numpy", "pyproj", "rust"]`
- **`dromic.__version__`**: Package semantic version string (e.g., `"0.8.0"`).

::: dromic.set_backend
::: dromic.get_backend
::: dromic.backend
::: dromic.set_rhumb_backend
::: dromic.get_rhumb_backend
::: dromic.rhumb_backend
::: dromic.set_geodesic_backend
::: dromic.get_geodesic_backend
::: dromic.geodesic_backend
::: dromic.set_rhumb_threads
::: dromic.get_rhumb_threads
::: dromic.set_geodesic_threads
::: dromic.get_geodesic_threads
::: dromic.set_numba_parallel
::: dromic.get_numba_parallel

---

## Direct Rust Scalars (`dromic.rust`)

Requires `pip install "dromic[rust]"`. Exposes **39 direct `METH_FASTCALL` scalar entrypoints** (`~92–408 ns` for rhumb/geodesic scalars plus differential inverse, nearest-on-path, and loxodrome–orthodrome intersections) and SIMD ISA diagnostics (`cpu_isa()`), with zero `pyproj` import.

::: dromic.rust
    options:
      show_root_heading: false
      members:
        - pack_ellipsoid

See [Conventions & Recipes (`dromic.rust` table)](conventions.md#dromicrust-direct-meth_fastcall-submodule-39-exports) for the complete 39-export signature reference.

---

## Numba Device Kernels (`dromic.numba`)

Requires `pip install "dromic[numba]"`. Exposes **15 `@numba.njit(fastmath=False)`-callable device functions** for zero-FFI inlining inside user Numba loops.

::: dromic.numba
    options:
      show_root_heading: false
      members:
        - pack_ellipsoid

See [Conventions & Recipes (`dromic.numba` table)](conventions.md#dromicnumba-njit-callable-device-submodule-15-exports) for the complete 15-export signature reference.
