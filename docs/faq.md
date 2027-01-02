---
title: FAQ
description: Frequently asked questions about dromic — WGS84 vs. Haversine speed, pyproj/GeographicLib/pymap3d comparisons, 3-D Earth frames (ECEF/ENU/NED/AER/LOS), Riemannian statistics & CPA, backends, Rust/WASM/PyTorch/JAX autodiff, geodesic–loxodrome crossings, Karney's conjecture, and Lean 4 formal verification.
---

# Frequently Asked Questions

Quick answers to the most common questions about `dromic` (`v1.2.0`), its geometry, performance, backends, and machine-checked proofs. For deeper details, see [Conventions & Recipes](conventions.md), [Accuracy & Benchmarks](accuracy.md), and the [Research](two-geodesics.md) pages.

---

## General & Comparisons

### What does "dromic" mean?

`dromic` is a portmanteau of **orthodromic** (geodesic — shortest-path navigation on the ellipsoid) and **loxodromic** (rhumb-line — constant-compass-bearing navigation).

*(Disambiguation: this project is a scientific geodesy library for Python and Rust. It is unrelated to Philippine DSWD DROMIC disaster reports or the R package DRomics.)*

### When should I use `dromic` instead of `pyproj`, `geographiclib`, `PyGeodesy`, or Haversine?

| If you need… | Recommended tool |
| :--- | :--- |
| Nanometer-accurate WGS84 or custom-ellipsoid distances, bearings, areas, distance matrices, cross-track, or intersections at `22–952 M/s` with **no C/PROJ dependency** | **`dromic`** (add `dromic[rust]` for maximum CPU speed) |
| High-throughput 3-D Earth transforms (`LLA <-> ECEF <-> ENU/NED/AER`), exact line-of-sight/horizon, or WGS84 Riemannian mean/median/enclosing circle/CPA | **`dromic`** (`70–142 M/s` SIMD, `5.6x–7.8x` vs `pyproj`, zero `pyproj`/`pymap3d`) |
| GPU execution or exact automatic differentiation (`PyTorch`, `JAX`, Array API) across geodesics, rhumb lines, 3-D frames, cross-track, and intersections | **`dromic`** |
| Exact ellipsoidal **geodesic–loxodrome**, **rhumb–rhumb**, or search-free **two-geodesic** intersections | **`dromic`** |
| Full CRS / EPSG coordinate reference system projections (UTM, Web Mercator, datum shifts, NADCON/NTv2 grids) | **`pyproj` / PROJ** (pair it with `dromic` via `from_lonlat` / `to_lonlat` if you need both) |

Compared to `geographiclib` and `PyGeodesy`, `dromic` matches Karney's `<= 15 nm` IEEE-754 precision floor while running vectorized across arrays in NumPy, multi-ISA Rust SIMD, or PyTorch/JAX (`10^4x–10^5x` faster on large batches). Compared to spherical Haversine, `dromic` eliminates up to `37.9 km` of global error while running faster.

### How can exact WGS84 geodesics be faster than Haversine?

Vectorized NumPy Haversine evaluates spherical trigonometry one scalar `libm` call at a time on a single thread while allocating several temporary arrays per call (`~16–21 M/s`).

With `dromic[rust]`, `dromic` executes Karney's sixth-order ellipsoidal series and bounded-domain Remez/Estrin transcendentals in fused `AVX-512` (8-lane), `AVX2+FMA` (4-lane), or `NEON` (2-lane) SIMD registers with Rayon threading and zero intermediate heap allocations. On WGS84, that reaches **`151–306 M/s`** for exact geodesics and **`952 M/s`** for rhumb lines — beating single-threaded NumPy Haversine even on one CPU core, while reducing maximum global error from **`37.9 km` to `<= 15 nanometers`**.

### Why does `dromic` use `(lat, lon)` instead of `(lon, lat)`?

`dromic` follows the geodesy and navigation standard (`geographiclib`, `PyGeodesy`, `geopy`, ISO 6709), where latitude comes first, angles are in degrees, distances are in meters, and azimuths are clockwise from North in `[0, 360)`.

To interoperate with `(x=lon, y=lat)` ecosystems (GeoJSON, Shapely, GeoPandas, GeoArrow, Polars) with **zero extra dependencies**, use:

- `dromic.from_lonlat(coords)` / `dromic.to_lonlat(coords)` — supports `(..., 2)` arrays, `MaskedArray`, `__geo_interface__`, and Arrow C Data streams (`__arrow_c_array__` / `__arrow_c_stream__`).
- `dromic.to_geoarrow(coords)` / `dromic.from_geoarrow(...)` / `dromic.from_wkb(...)` — zero-`pyarrow` GeoArrow and WKB interop.
- `order="lonlat"` directly on `geodesic_cdist`, `geodesic_pdist`, `rhumb_cdist`, and `rhumb_pdist`.
- Direct 1-D Polars/PyArrow columns passed straight into `geodesic_*` and `rhumb_*` (zero-copy for null-free `float64`).

See [Conventions & Recipes](conventions.md#ecosystem-interop-recipes-geoarrow-polars-pyarrow-geopandas-shapely-pandas-xarray-pytorch) for copy-paste examples.

---

## Installation, Backends & Ecosystem

### Should I install `dromic` or `dromic[rust]`?

- **`pip install dromic`** installs a **100% pure-Python `py3-none-any` wheel** whose only runtime dependency is `numpy>=2.0` (a 1-package CycloneDX SBOM, no C compiler, no `PROJ`). Every single API — rhumb lines, Karney geodesics, polygons, intersections, spatial queries, PyTorch/JAX Array API, and GeoArrow — works out of the box. Best for air-gapped environments, minimal containers, Pyodide, or GPU/autodiff workloads.
- **`pip install "dromic[rust]"`** adds the companion `dromic-rs` prebuilt wheel (multi-ISA SIMD + Rayon, `1.7 ms` cold start). It **auto-activates on import** and accelerates all CPU workloads by `10x–482x` with zero code changes and zero `pyproj` import.

Optional extras `dromic[numba]` (for inlining `dromic.numba` device kernels inside your own `@numba.njit` loops with zero FFI overhead) and `dromic[pyproj]` (optional PROJ C backend/oracle) are also available.

### How do I check or switch backends, and are results deterministic across CPUs and threads?

```python
import dromic

print(dromic.get_backend())       # "rust" if dromic[rust] is installed, else "numpy"
print(dromic.rust.cpu_isa())      # e.g. "avx512", "avx2", "neon", or "scalar" (requires dromic[rust])

with dromic.backend("numpy"):     # thread/task-scoped override via contextvars
    d = dromic.geodesic_distance(36.85, -76.29, 50.80, -1.09)
```

You can also set `DROMIC_BACKEND=numpy|rust|numba|auto` at startup, or pin a host-supported SIMD level with `DROMIC_SIMD=scalar|neon|avx2|avx512`.

In the Rust engine, results are **bit-identical (`0 ULP`)** across ISAs (`scalar == neon == avx2 == avx512`) and between single-threaded and multi-threaded Rayon execution (`1T == MT`), and `pdist` guarantees exact symmetry (`mat[i, j] == mat[j, i]`). For `os.fork()`-safe single-threaded execution that never spawns Rayon worker threads, pass `parallel=False` to `set_backend` / `backend(...)` or `threads=1` per call.

### Does `dromic` work with Rust (`no_std`), WebAssembly, PyTorch, JAX, or free-threaded Python?

Yes across all five:

- **Rust (`#![no_std]`):** Depend directly on [`dromic-core`](https://crates.io/crates/dromic-core) on crates.io ([docs.rs](https://docs.rs/dromic-core/)). Supports `no_std` + `libm`/`alloc`, with `#![deny(unsafe_code)]` outside SIMD intrinsics.
- **WebAssembly:** `dromic-core` compiles cleanly to `wasm32-unknown-unknown` — powering the live 60 FPS [3D Crossing Explorer](explorer.md) right in your browser.
- **PyTorch & JAX (Python Array API 2023.12):** Pass PyTorch tensors or JAX arrays directly to `{rhumb,geodesic}_{inverse,direct,distance,azimuth,cdist,pdist,leg_lengths,path_length,intermediate}`, 3-D Earth transforms (`LLA <-> ECEF <-> ENU/NED/AER`, `geodetic_line_of_sight`, `ray_ellipsoid_intersect`, `geodetic_horizon`), `{geodesic,rhumb}_cross_track` (`clamp=False`/`True`), `{geodesic,rhumb}_[segment_]intersect`, and `geodesic_rhumb_*` intersections (plus matching `Ellipsoid` methods). Runs on CPU or GPU with exact WGS84 first derivatives and zero-`NaN` VJPs at poles, equator, and coincident points. Enable `jax_enable_x64=True` in JAX for full nanometer `float64` precision.
- **Free-threaded Python (`3.14t` / `3.15t`):** Core `dromic` is pure Python with thread-safe immutable backend snapshots, and `dromic-rs` declares `#[pymodule(gil_used = false)]` with dedicated free-threaded wheels (`cp314t`, `cp315-abi3t`).

### How does `dromic` handle `NaN`, invalid latitudes, masked arrays, or nulls in batches?

`dromic` **never raises exceptions or emits floating-point warnings on domain values inside a batch**:

- Any lane with `|lat| > 90°`, `NaN`, or `±Inf` produces `NaN` in that lane's output without affecting valid lanes.
- `np.ma.MaskedArray` masked entries and nullable Arrow / Polars values are converted deterministically to `NaN`.
- Non-intersecting or collinear segment pairs return `(nan, nan, nan, nan)` in single-hit APIs (`*_intersect`, `*_segment_intersect`, `*_intersect_next`) and empty `(0,)` `float64` arrays in multi-hit APIs (`*_intersections_within`, `*_segment_intersections`).

---

## 3-D Earth Frames, Statistics & Autodiff

### How do `dromic`'s 3-D Earth transforms (`ECEF`, `ENU`, `NED`, `AER`) and line-of-sight compare to `pyproj` or `pymap3d`?

`dromic` implements **zero-iteration Vermeille (2011) closed-form `ecef_to_geodetic`** with cancellation-free polar, near-surface, and inner-evolute branches, alongside `geodetic_to_ecef`, `geodetic_to_enu` / `enu_to_geodetic`, `geodetic_to_ned` / `ned_to_geodetic`, `geodetic_to_aer` / `aer_to_geodetic`, `geodetic_line_of_sight`, `ray_ellipsoid_intersect`, and `geodetic_horizon` (on WGS84 and custom `Ellipsoid`s):

- **Speed & accuracy:** On `dromic[rust]` (`AVX2+FMA`), `geodetic_to_ecef` runs at **`142.4 M/s`** (`7.8x` faster than `pyproj`), `geodetic_to_enu` at **`141.1 M/s`**, and `ecef_to_geodetic` at **`70.3 M/s`** (`5.6x` faster than `pyproj`) with **`5.46 nm` max global round-trip error** (including poles, underground/evolute points, and deep-space altitudes) and **`0-ULP` cross-ISA determinism** (`scalar == avx2 == avx512 == neon`).
- **Zero extra dependencies & autodiff:** Unlike `pyproj` (requires `PROJ` C) or `pymap3d` (pure Python/NumPy without SIMD or custom VJPs), all 3-D transforms work out of the box in pure NumPy, Rust SIMD, `#![no_std]` `dromic-core`, WebAssembly, and PyTorch/JAX with smooth, zero-`NaN` gradients.
- **Live visualization:** You can sweep observer altitude and watch exact WGS84 ellipsoidal occlusion, clearance height, and horizon footprints update at 60 FPS in the [3D Explorer](explorer.md) (`3D Horizon & LOS` preset).

### Which functions support PyTorch and JAX automatic differentiation?

Both **PyTorch** (`autograd`, `torch.func`, `torch.compile`) and **JAX** (`jax.grad`, `jax.jacrev`, `jax.jit`, `jax.vmap`) are supported natively via exact analytical / implicit-function-theorem VJPs — with **zero `NaN`s** at poles, along the equator, or at coincident endpoints:

- **Geodesics & rhumb lines:** `inverse`, `direct`, `distance`, `azimuth`, `cdist`, `pdist`, `leg_lengths`, `path_length`, `intermediate` (WGS84 and `Ellipsoid`).
- **Intersections & cross-track:** `geodesic_intersect`, `geodesic_segment_intersect`, `rhumb_intersect`, `rhumb_segment_intersect`, `geodesic_rhumb_intersect`, `geodesic_rhumb_intersect_next`, `geodesic_rhumb_segment_intersect`, `geodesic_cross_track`, and `rhumb_cross_track` (both unbounded `clamp=False` and clamped segment `clamp=True`).
- **3-D Earth frames & visibility:** `geodetic_to_ecef`, `ecef_to_geodetic`, `geodetic_to_enu` / `enu_to_geodetic`, `geodetic_to_ned` / `ned_to_geodetic`, `geodetic_to_aer` / `aer_to_geodetic`, `geodetic_line_of_sight`, `ray_ellipsoid_intersect`, and `geodetic_horizon`.

For full nanometer precision in JAX, enable 64-bit mode with `jax.config.update("jax_enable_x64", True)`.

### How do `geodesic_mean`, `geodesic_median`, `geodesic_enclosing_circle`, and CPA work on WGS84?

Naive Euclidean averaging of `(lat, lon)` fails across the antimeridian, distorts high latitudes, and ignores Earth's ellipsoidal curvature. `dromic` solves all four directly on the WGS84 Riemannian manifold (pure NumPy and compiled Rust):

- **`geodesic_mean` (Fréchet / Karcher mean):** Minimizes $\sum_i w_i\, d_{\text{WGS84}}(x, p_i)^2$ via safeguarded Riemannian Newton using exact Karney reduced-length curvature ($M_{21}/m_{12}$), driving the tangent gradient norm below $10^{-8}\text{ m}$ (`1.05 ms` for `M = 1,000` points in Rust).
- **`geodesic_median` (L1 geometric median):** Minimizes $\sum_i w_i\, d_{\text{WGS84}}(x, p_i)$ via Vardi–Zhang modified Weiszfeld + Riemannian Newton with exact KKT vertex optimality (`1.21 ms` for `M = 1,000`).
- **`geodesic_enclosing_circle`:** Computes the smallest WGS84 geodesic circle covering a hemispheric point set via deterministic active-set minimax over exact 2-point midpoints and 3-point geodesic circumcenters (`0.43 ms` for `M = 1,000`).
- **`geodesic_cpa` / `rhumb_cpa` (Closest Point of Approach):** Computes the exact time, minimum WGS84 separation, and craft positions `(t_cpa, dist_m, lat1, lon1, lat2, lon2)` for constant-speed geodesic or rhumb-line tracks using the exact first-variation closing-speed derivative $D'(t) = -v_1\cos(\theta_1 - \gamma_1) + v_2\cos(\theta_2 - \gamma_2)$ (`22.8 µs/pair` in Rust). Try it live in the [3D Explorer](explorer.md) (`Closest Approach` preset).

---

## Ellipsoids, Geometry & Intersections

### What is the difference between a geodesic (orthodrome) and a rhumb line (loxodrome)?

- A **geodesic (orthodrome)** is the locally shortest path on the ellipsoid (the ellipsoidal generalization of a great circle). Its compass heading changes continuously along the route unless it travels along the equator or a meridian.
- A **rhumb line (loxodrome)** crosses every meridian at a constant compass azimuth. On a Mercator map it is a straight line, but on the globe any oblique rhumb line spirals endlessly around the poles — reaching each pole in **finite arc length** despite wrapping infinitely many times in longitude.

Finding exact crossings between the two arises in maritime and aviation corridor routing, airspace/FIR/EEZ boundary checks (many treaty and airspace boundaries follow rhumb lines or parallels while aircraft and ships follow geodesics), and satellite ground-track geometry.

### How many times can a geodesic and a rhumb line cross?

- **Finite shortest segments:** At most **3 times** globally on any ellipsoid with `f < 1` (and at most **2 times** if both curves stay within one hemisphere). You can see a classic 3-crossing pair immediately in the [3D Explorer](explorer.md) (`3 Crossings` preset).
- **Unbounded curves:** Infinitely many times whenever the rhumb line spirals across the geodesic's latitude band $[-\phi_{\max}, +\phi_{\max}]$, or when the geodesic repeatedly winds around the ellipsoid across an oblique rhumb line. Even when the closest crossing lies `847` or `8.4 million` wraps down a tight spiral, `dromic` locates it in **`O(1)` time** (sub-microsecond) without marching around the loops.

### In the 3D Explorer's "Full Orbit" preset, why are there 4 crossings, and why don't #1 and #4 coincide on WGS84?

On a **Sphere** (`f = 0`), a great circle is closed: after one full `360°` revolution (`~40,030 km`), the geodesic returns to the exact starting point, so crossing `#4` coincides with crossing `#1` (one full orbit later in arc length `s_g`).

On an **oblate ellipsoid** like **WGS84** (`f ≈ 1/298.257`), a non-equatorial, non-meridional geodesic **does not close** after one revolution. Equatorial flattening causes the ascending node to precess westward by roughly $2\pi f \sin\alpha_0$ per orbit (about `~1.2°` of longitude, or `~130 km` at the equator). Crossing `#4` therefore lands slightly offset from `#1` — a real geometric property of ellipsoidal geodesics that you can watch disappear when switching the Explorer between `WGS84` and `Sphere`.

### Why don't `dromic`'s intersection solvers need iteration?

- **Geodesic–loxodrome (`geodesic_rhumb_*`):** Using Clairaut's invariant, the geodesic is split into monotone latitude pieces where at most one crossing per longitude sheet can exist. On each piece, the crossing is computed directly as a rational quotient of 16 fixed samples (guaranteed error `< 1e-16 rad`, even at tangencies). On Earth-like ellipsoids (`v1.1.0`), the Rust SIMD solver selects the winning piece in `binary32` using interval-proved rounding margins and then evaluates a single fourth-order Taylor quotient in `binary64` — reaching **`73 ns`** closest crossing and **`53 ns`** next crossing on one AVX-512 core (`0.48 nm` median error). See the [Loxodrome–Orthodrome Research Companion](loxodrome-orthodrome.md).
- **Two geodesics (`geodesic_intersections_within`, `v1.2.0`):** On oblate ellipsoids, two hemisphere passes cross if and only if their equatorial endpoints interlace. Encoding pass longitudes modulo $2^{64}$ enumerates every crossing without search or duplicate pruning, and two evaluations on the auxiliary sphere pinpoint each intersection to machine precision — taking **`1.5 µs` vs. `50 µs` in GeographicLib** for all crossings within `60,000 km`. See [Two Geodesics & Karney's Conjecture](two-geodesics.md).

### Which ellipsoids are supported, and why does the Explorer's Karney Conjecture demo go up to `b/a = 2.5`?

`dromic` ships **7 built-in presets** (`WGS84`, `GRS80`, `NAD83`, `CLARKE1866`, `FAI_SPHERE`, `MARS`, `MOON`) and accepts any custom `Ellipsoid(a, f)` (oblate, spherical, or prolate) with **`|f| <= 0.01`**:

- `Ellipsoid` methods cover `rhumb_*`, `geodesic_*`, `*_polygon_area_perimeter`, `rhumb_intersect*`, `rhumb_segment_intersect*`, and all five `geodesic_rhumb_*` intersection functions across the full `|f| <= 0.01` domain (and `dromic-core` exposes the same in Rust).
- Top-level two-geodesic intersection functions (`geodesic_intersect`, `geodesic_segment_intersect`, `geodesic_intersections_within`) are specialized for WGS84 in `v1.2.0`.
- Because Karney's conjecture only breaks for strongly prolate ellipsoids (`f < -1`, i.e., `b/a > 2.0`), the [3D Explorer's](explorer.md) **Karney Conjecture** preset runs a dedicated 16-point Gauss–Legendre Clairaut geodesic integrator compiled into WebAssembly specifically to visualize arbitrary flattenings smoothly from `WGS84` up through `b/a = 2.5` (`f = -3/2`).

### What does "Max Curve Gap (nm)" mean in the Explorer and benchmarks?

When `dromic` returns a crossing `(lat, lon, s_g, s_r)`, **curve gap** is the residual distance (in **nanometers**, `1 nm = 10⁻⁹ m`) between the point reached by stepping `s_g` along the geodesic and the point reached by stepping `s_r` along the rhumb line (or equivalently, the orthogonal distance of the reported point from both curves). On WGS84, typical crossings have a **`0.48 nm` median** position error and **`<= 15 nm`** curve gap across random, near-polar, tangential, and multi-million-wrap spirals.

---

## Proofs, Accuracy & Citation

### What is Karney's conjecture, and what did `dromic` prove?

In *"Geodesic intersections"* (2024), Charles Karney conjectured that whenever two segments of distinct geodesics intersect — and each segment is the unique shortest path between its endpoints — their intersection is strictly the crossing closest to their midpoints.

In `v1.2.0` ([DOI `10.5281/zenodo.25857906`](https://doi.org/10.5281/zenodo.25857906)), we proved the sharp necessary and sufficient condition on ellipsoids of revolution:

- **True for all `-1 <= f < 1` (`b <= 2a`):** follows from a cut-point sum inequality ($\Delta_1 + \Delta_2 \ge c_1 + c_2$), which also proves Karney's empirical $2\pi b$ minimum crossing spacing on oblate ellipsoids.
- **False for every `f < -1` (`b > 2a`):** explicit unique-shortest-path counterexamples exist (such as `b/a = 2.5`, interactive in the [3D Explorer](explorer.md)).
- **Triaxial extension:** a comparison argument via Toponogov's and Klingenberg's theorems extends the bound to triaxial ellipsoids whose longest-to-shortest axis ratio is at most $\sqrt{2}$.

See the full summary on [Two Geodesics & Karney's Conjecture](two-geodesics.md).

### What is machine-checked in Lean 4 and AnTT — and what isn't?

We separate formal proof claims clearly from numerical testing:

- **Machine-checked in Lean 4 ([`paper/lean/`](https://github.com/that-github-user/dromic/tree/main/paper/lean), Mathlib 4.33.0):** All ellipsoid-of-revolution theorems of the two-geodesics paper — including `Crossings.karney_iff` (both the proof for `-1 <= f < 1` and the counterexample for `f < -1`), the $2\pi b$ oblate spacing theorem, the integer pass-interlacing and small-angle bounds, and the solver's decision rules (`Program.lean`) — verified from elementary definitions with **`0` `sorry`s** and Lean's three standard axioms only.
- **Machine-checked in AnTT ([`paper/formal/`](https://github.com/that-github-user/dromic/tree/main/paper/formal), `7,791` definitions and proofs):** The analytical theorems of the geodesic–loxodrome and one-evaluation manuscripts (including Lemma 2 on shortest paths; note that AnTT is a research preview without an independent third-party audit, and Theorem 12(c) of the companion theory paper is proved by hand).
- **Interval-arithmetic verification:** The `binary32` selection margins in the one-evaluation solver are verified by outward-rounded interval arithmetic across `8.6 million` boxes (`paper/margin_bound.py`).
- **What is *not* formally proved:** That the compiled Rust/Python source code refines the formal specifications line-for-line, and IEEE-754 rounding error bounds for the two-geodesic solver. Those layers are instead backed by extensive independent oracle testing: `601 million` search decisions, `1.2 million` partition-free enumerations, `199,571` independent 128-bit two-geodesic problems (`384,489` crossings), GeographicLib/PROJ differential suites, and an 84-digit ODE oracle.

### How do I cite `dromic` or its research papers?

All four manuscripts have permanent Zenodo DOIs (and full BibTeX entries are provided on their companion pages):

- **Software & algorithm series (Concept / All Versions):** [`10.5281/zenodo.25254503`](https://doi.org/10.5281/zenodo.25254503)
- **Two Geodesics & Proof of Karney's Conjecture (`v1.2.0`):** [`10.5281/zenodo.25857906`](https://doi.org/10.5281/zenodo.25857906) · [Companion & BibTeX](two-geodesics.md#4-citation)
- **One-Evaluation Geodesic–Loxodrome Solver (`v1.1.0`):** [`10.5281/zenodo.25778655`](https://doi.org/10.5281/zenodo.25778655) · [Companion & BibTeX](loxodrome-orthodrome.md)
- **Iteration-Free Loxodrome–Orthodrome Algorithm (`v1.0.0`):** [`10.5281/zenodo.25741545`](https://doi.org/10.5281/zenodo.25741545) · [Companion](loxodrome-orthodrome.md)
- **Companion Theory (Exact Counts & Absence of Closed Form):** [`10.5281/zenodo.25741087`](https://doi.org/10.5281/zenodo.25741087)
