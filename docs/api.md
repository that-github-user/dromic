---
title: API Reference
description: Complete searchable API reference for all 124 Python exports of dromic, plus direct-scalar Rust SIMD (dromic.rust) and Numba GPU/CPU kernels (dromic.numba).
---

# API Reference

Complete searchable reference for all **124 public exports** of `dromic`, plus the optional direct-scalar accelerator modules [`dromic.rust`](#direct-rust-scalars-dromicrust) (**58 exports**) and [`dromic.numba`](#numba-device-kernels-dromicnumba) (**15 exports**). See [Conventions & Recipes](conventions.md) for coordinate ordering, broadcasting, `out=` buffers, `MaskedArray`, arrays of PyTorch, JAX, and other libraries, and GIS / GeoArrow interoperability rules.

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
::: dromic.geodesic_intersections_within
::: dromic.geodesic_segment_intersect
::: dromic.geodesic_rhumb_intersect
::: dromic.geodesic_rhumb_intersect_scalar
::: dromic.geodesic_rhumb_intersect_next
::: dromic.geodesic_rhumb_intersect_next_scalar
::: dromic.geodesic_rhumb_intersections_within
::: dromic.geodesic_rhumb_segment_intersect
::: dromic.geodesic_rhumb_segment_intersect_scalar
::: dromic.geodesic_rhumb_segment_intersections
::: dromic.rhumb_intersect
::: dromic.rhumb_intersect_scalar
::: dromic.rhumb_segment_intersect
::: dromic.rhumb_segment_intersect_scalar
::: dromic.rhumb_segment_intersections

### Rhumb–Rhumb Intersection Semantics

In unwrapped ellipsoidal Mercator coordinates $(\Lambda, \psi)$, every non-polar rhumb line with constant azimuth $\alpha$ is a straight line with unit tangent $(\sin\alpha, \cos\alpha)$. The crossing therefore has a closed form there, and two finite sums give its latitude and the lengths on the ellipsoid ([derivation](derivation.md), Section 6.2).

- **Sheet selection (`rhumb_intersect`)**: Because longitude wraps modulo $2\pi$, two non-parallel oblique (or meridian–oblique) rhumb lines intersect on an infinite discrete family of sheets $k \in \mathbb{Z}$. `rhumb_intersect` returns the primary crossing minimizing $|s_1| + |s_2|$ (breaking exact equal-weight ties $|\cos\alpha_1| = |\cos\alpha_2|$ by minimizing $\max(|s_1|, |s_2|)$, then higher latitude). The time is the same for any number of revolutions.
- **Meridians and parallels**:
    - A meridian ($\sin\alpha = 0$) and a parallel ($\cos\alpha = 0$) cross at the point $(\phi_{\text{par}}, \lambda_{\text{mer}})$, whose coordinates are returned without rounding errors.
    - A parallel and an oblique line cross at a unique latitude crossing.
    - Two distinct non-opposite meridians ($0^\circ < |\Delta\lambda| < 180^\circ$) intersect transversely at both poles ($\pm 90^\circ$); `rhumb_intersect` returns the closer pole minimizing $|s_1| + |s_2|$.
- **Parallel or coincident lines**: Same-azimuth or antiparallel oblique loxodromes ($|\sin(\alpha_2 - \alpha_1)| \le 10^{-12}$), same or distinct parallels, and identical or opposite ($180^\circ$) meridians return `(nan, nan, nan, nan)` (or empty arrays for `rhumb_segment_intersections`).
- **Pole limits**: When the nearest crossing of non-parallel oblique (or meridian–oblique) lines is closer to a pole than IEEE-754 float64 latitudes can show (about one nanometer), its latitude is $\pm 90^\circ$. The longitude is that of the meridian if one of the lines is a meridian, and `0` otherwise. The lengths remain finite, because a rhumb line reaches the pole after a finite length.
- **Finite segments (`rhumb_segment_intersect` / `rhumb_segment_intersections`)**: Each finite shortest rhumb segment spans $|\Delta\lambda| \le 180^\circ$. Two such segments can intersect `0`, `1`, or `2` times (for example, opposing $180^\circ$ eastward oblique segments meeting at both endpoints across the antimeridian, or two pole-to-pole meridians meeting at both poles). `rhumb_segment_intersect` returns the first crossing (smallest $s_1 \ge 0$) with full NumPy broadcasting; `rhumb_segment_intersections` returns all crossings sorted by ascending $s_1$ as four 1-D `float64` arrays `(lats, lons, s1, s2)`. A common end point of two segments is reported once, at any angle above the limit for parallel lines.

---

## 3-D Earth Coordinates, Local Frames & Line-of-Sight

Closed-form Vermeille (2011) `LLA <-> ECEF` (sub-nanometer globally from core to deep space, smooth across the equator in PyTorch & JAX), local tangent frames (`ENU` / `NED` / `AER`), exact ellipsoidal line-of-sight clearance, ray–ellipsoid pierce points, and exact closed-form geometric horizon.

::: dromic.geodetic_to_ecef
::: dromic.geodetic_to_ecef_scalar
::: dromic.ecef_to_geodetic
::: dromic.ecef_to_geodetic_scalar
::: dromic.ecef_to_enu
::: dromic.ecef_to_enu_scalar
::: dromic.enu_to_ecef
::: dromic.enu_to_ecef_scalar
::: dromic.geodetic_to_enu
::: dromic.geodetic_to_enu_scalar
::: dromic.enu_to_geodetic
::: dromic.enu_to_geodetic_scalar
::: dromic.geodetic_to_ned
::: dromic.geodetic_to_ned_scalar
::: dromic.ned_to_geodetic
::: dromic.ned_to_geodetic_scalar
::: dromic.geodetic_to_aer
::: dromic.geodetic_to_aer_scalar
::: dromic.aer_to_geodetic
::: dromic.aer_to_geodetic_scalar
::: dromic.geodetic_line_of_sight
::: dromic.geodetic_line_of_sight_scalar
::: dromic.ray_ellipsoid_intersect
::: dromic.ray_ellipsoid_intersect_scalar
::: dromic.geodetic_horizon
::: dromic.geodetic_horizon_scalar

---

## Riemannian Statistics & Closest Point of Approach

Exact WGS84 intrinsic statistics (`geodesic_mean` via Riemannian Newton with curvature Hessian `m12`/`M21`, `geodesic_median` via Vardi–Zhang modified Weiszfeld + Riemannian Newton, `geodesic_enclosing_circle` via deterministic active-set minimax over exact 2-point midpoints and 3-point geodesic circumcenters) and exact moving-track Closest Point of Approach (`geodesic_cpa`, `rhumb_cpa`).

::: dromic.geodesic_mean
::: dromic.geodesic_median
::: dromic.geodesic_enclosing_circle
::: dromic.geodesic_cpa
::: dromic.geodesic_cpa_scalar
::: dromic.rhumb_cpa
::: dromic.rhumb_cpa_scalar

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
::: dromic.from_geoarrow
::: dromic.from_wkb
::: dromic.from_geo_interface
::: dromic.GeoArrowPointArray
::: dromic.GeoArrowGeometries
::: dromic.PolygonCoords

---

## Backend, Threading & Configuration

### Type Aliases & Metadata

- **`dromic.RhumbBackend`**: `Literal["numpy", "numba", "rust"]`
- **`dromic.GeodesicBackend`**: `Literal["numpy", "pyproj", "rust"]`
- **`dromic.__version__`**: Package semantic version string (e.g., `"1.0.0"`).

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

Requires `pip install "dromic[rust]"`. Exposes **58 direct `METH_FASTCALL` scalar entrypoints** (`~92–408 ns` for rhumb/geodesic scalars plus 3-D Earth ECEF/ENU/NED/AER/LOS/ray/horizon, CPA, differential inverse, nearest-on-path, rhumb–rhumb, geodesic–geodesic, and loxodrome–orthodrome intersections) and SIMD ISA diagnostics (`cpu_isa()`), with zero `pyproj` import.

::: dromic.rust
    options:
      show_root_heading: false
      members:
        - pack_ellipsoid

See [Conventions & Recipes (`dromic.rust` table)](conventions.md#dromicrust-direct-meth_fastcall-submodule-58-exports) for the complete `dromic.rust` signature reference.

---

## Numba Device Kernels (`dromic.numba`)

Requires `pip install "dromic[numba]"`. Exposes **15 `@numba.njit(fastmath=False)`-callable device functions** for zero-FFI inlining inside user Numba loops.

::: dromic.numba
    options:
      show_root_heading: false
      members:
        - pack_ellipsoid

See [Conventions & Recipes (`dromic.numba` table)](conventions.md#dromicnumba-njit-callable-device-submodule-15-exports) for the complete 15-export signature reference.
