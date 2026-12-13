# Changelog

All notable changes to `dromic` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.0] - 2026-12-13

### Added
- **Native Pure-Rust + Multi-ISA SIMD Karney (2013) Geodesic Engine (`dromic-core::geodesic`, `dromic-rs` ABI v2):**
  - Complete MIT-licensed GeographicLib v2.4 Karney (2013) solver supporting WGS84, arbitrary oblate/prolate `Ellipsoid` (`|f| <= 0.01`), Clenshaw-free spherical (`f == 0`) fast paths, `Astroid` near-antipodal cubic starter, 36-`float64` `GeodLineState` (`GeodesicLine`, `geodesic_intermediate`), 106-bit Dekker/Shewchuk `PolygonArea` (`geodesic_polygon_area_perimeter`), streaming `geodesic_cdist`, `0-ULP` symmetric `geodesic_pdist`, `geodesic_leg_lengths`/`path_length`, and `RhumbPointTable.{within_radius,nearest_k}(..., metric="geodesic")`.
  - Branchless SIMD Karney direct and lockstep masked Newton inverse (`AVX-512` / `AVX2+FMA` / `NEON` / `Scalar`) verified to `<= 15 nanometers` max WGS84 error vs `pyproj.Geod` across 1,200,000 stratified pairs with `0-ULP` `1T == MT` and cross-ISA determinism, plus full symbolic `fractions.Fraction` verification of all 8 Karney order-6 rational tables (`A1m1`, `A2m1`, `C1`, `C1p`, `C2`, `A3`, `C3`, `C4`) in `scripts/derive_coeffs.py --check`.
- **Fused Native Rust Geometry Solvers (`dromic-core::geometry`):**
  - Moved `geodesic_intersect`, `geodesic_segment_intersect`, `geodesic_cross_track` (with new `threads=` support), `rhumb_cross_track`, `geodesic_nearest_on_path`, and full-solver `rhumb_nearest_on_path` into cache-resident Rayon kernels preserving all B2/B3/B4 edge-case invariants and provable zero-false-pruning Schur-Bow ECEF prefiltering.
- **Geodesic Backend Controls, Zero-`pyproj` Mode, `backend("auto")` & Zero-Dep GIS `(lon, lat)` Interop:**
  - Added `GeodesicBackend`, `set_geodesic_backend`, `get_geodesic_backend`, `geodesic_backend` (`contextvars`), opt-in `"auto"` backend resolution (`set_backend("auto")` / `with backend("auto"):` / `DROMIC_BACKEND=auto`), `from_lonlat` / `to_lonlat` (supporting `(..., 2)` arrays, `MaskedArray`, Array API tensors, and `__geo_interface__` `Point`/`MultiPoint`/`LineString`/`Polygon` with zero dependency on `shapely`), and `order="latlon"|"lonlat"` on `{rhumb,geodesic}_{cdist,pdist}` (`dromic.__all__` -> **67** exports; `dromic.rust.__all__` -> **30** direct `METH_FASTCALL` exports).
  - Under `"rust"` mode, **zero `pyproj` import** occurs across every geodesic, line, polygon, geometry, and spatial query API, while default `import dromic` preserves `"numpy"` / `"pyproj"` lazy imports and `100%` pure-Python `py3-none-any` wheel purity.
- **Hosted Documentation Site (`mkdocs.yml`, `.github/workflows/docs.yml`):**
  - Added MkDocs Material site with MathJax v3 / Arithmatex equation rendering and strict GitHub Pages CI deployment (`https://that-github-user.github.io/dromic/`).

### Performance
- **Same-formula Karney (2013) geodesics & fused geometry on 32-core AMD64 (`avx2+fma`) vs `pyproj.Geod` C:**
  - `geodesic_inverse` (`10M`): **`78.4–80.3 ns/pair` (`6.3x` 1T)** / **`6.4–6.6 ns/pair` (`152–156 Mpairs/s`, `76.8x` vs 1T C, `11.4x` vs 8T C)**.
  - `geodesic_direct` (`10M`): **`32.3–33.4 ns/pair` (`5.6x` 1T)** / **`3.2–3.3 ns/pair` (`306–314 Mpairs/s`, `57.7x` vs 1T C, `9.3x` vs 8T C)**.
  - `geodesic_distance` (`1M`): **`6.6 ns/pair` (`151 Mpairs/s`, `77.3x` vs 1T C, `7.1x` faster than 1T NumPy spherical Haversine with `<= 15 nanometers` exact WGS84 accuracy)**.
  - `geodesic_pdist(1k, cond)` **`2.76–2.97 ns/cell` (`337–362 M/s`)**, `geodesic_cdist(1k x 1k)` **`5.27–5.37 ns/cell` (`186–190 M/s`)**, `geodesic_cross_track(10k)` **`56x`**, `geodesic_intersect(10k)` **`15x–18x`**, `geodesic_segment_intersect(10k)` **`21x–23x`**, `geodesic_nearest_on_path` **`40x–57x`**, `rhumb_nearest_on_path` **`46x–56x`**, and `RhumbPointTable(100k)` geodesic spatial queries **`22–57 µs`**.

## [0.5.0] - 2026-12-12

### Added
- **Optional Rust multi-ISA SIMD + Rayon companion accelerator (`dromic[rust]` / `dromic-rs`):**
  - Pure-Rust `dromic-core` library crate (zero external C/C++ dependencies, `#![deny(unsafe_code)]` enforced outside `simd/arch/`) and PyO3 0.30 + `rust-numpy` 0.30 companion extension `dromic-rs` (`#[pymodule(gil_used = false)]` for free-threaded Python `3.14t`), while keeping core `dromic` a 100% pure-Python `py3-none-any` wheel with its 3-package CycloneDX 1.5 runtime SBOM untouched.
  - Runtime CPUID-dispatched multi-ISA SIMD transcendentals (`AVX-512` 8-lane, `AVX2+FMA` 4-lane, `ARM NEON` 2-lane, `Scalar` 1-lane) verified to `<= 0.583 ULP` (`<= 25 nanometers` max WGS84 rhumb distance error and `<= 30 nanometers` max direct position error across 1,200,000 stratified pairs), with masked exact scalar IEEE 754 fallback on poles, antimeridian, `[0, 360)` and `±DBL_MAX` longitudes, direct pole landing/overshoot, and invalid lanes, plus reproducible 80-digit Remez coefficient verification (`scripts/derive_simd_coeffs.py --check`) and extended stdlib-only `scripts/derive_coeffs.py --check` coverage for `rust/crates/dromic-core/src/constants.rs`.
  - Unified backend control (`set_backend`, `get_backend`, `backend` `contextvars` context manager, `RhumbBackend = Literal["numpy", "numba", "rust"]`, and opt-in `DROMIC_BACKEND` environment variable; `dromic.__all__` expanded to **61** exports) alongside direct `METH_FASTCALL` scalar callables and `cpu_isa()` in `dromic.rust` (**16** exports).
  - Full Rust acceleration with zero-copy `float64` / SIMD-widened `float32` views, broadcast hoisting, alias-safe `out=` buffers, lazy fork-safe Rayon pooling (`parallel=False` / `threads=1` inline with zero Rayon initialization), and 11/17/29-`float64` ABI interoperability across top-level rhumb functions, custom `Ellipsoid` (including Clenshaw-free spherical fast paths), `RhumbLine`, `RhumbPoint`, `RhumbPointTable` (`*_edges`, `*_from`, symmetric `pdist`, `cdist`, SIMD ECEF `within_radius`, heap `nearest_k`), and Rayon-parallelized Schur-Bow ECEF prefiltering for `rhumb_nearest_on_path`.
  - Dedicated Rust CI (`.github/workflows/rust-ci.yml`: `cargo fmt`, `cargo clippy -D warnings`, `cargo-deny`, multi-ISA `scalar`/`avx2`/`avx512`/`neon` tests, cross-platform wheels & parity matrix, Rust benchmarks) and independent `dromic-rs-v*` multi-platform wheel/sdist release pipeline (`.github/workflows/rust-release.yml`: `manylinux_2_28`, `musllinux_1_2`, `macos`, `windows` `abi3` + `cp314t` wheels, `SOURCE_DATE_EPOCH`, `--remap-path-prefix`, `cargo auditable`, CycloneDX 1.5 `sbom-rust.cdx.json`, PEP 740 / SLSA provenance, PyPI OIDC Trusted Publishing), plus optional `rust` (`1T` and Rayon) benchmark reporting in `benchmarks/bench_dromic.py`.

### Fixed
- **macOS ARM64 `pyproj.Geod` coincident-point FMA drift:** Added a lazy one-time probe in `dromic._geodesic._ensure_pyproj()` that clamps exact coincident-point distances to `0.0` only on platforms where PROJ's clang-compiled wheel returns `~1.4e-10 m` instead of `0.0` (zero runtime overhead on Windows and Linux).

## [0.4.0] - 2026-12-12

### Added
- **Finite geodesic segment intersection (`geodesic_segment_intersect`):** Scalar and NumPy-broadcast array solver with `threads=` support, midpoint seeding (limiting tangent displacement to `<= L/2`), 2-seed near-antipodal ambiguity fallback, `[-1e-6 m, len + 1e-6 m]` segment bounds (clamped into `[0, len]` at exact endpoints), and `NaN` contract for misses, degenerate legs, and collinear/overlapping segments (`6.11 µs` scalar; `26.03 ms` for `N = 10,000` at `threads=8`).
- **Rhumb polyline nearest point (`rhumb_nearest_on_path`):** Scalar and broadcast array query support using exact `rhumb_leg_lengths` with the Prolate-Spheroid Sagitta Theorem for provable zero-false-pruning 3-D ECEF chord prefiltering (even on spiraling polar loxodromes), scanning a `5,000`-leg polyline in `0.640 ms` per query.
- **Spatial queries & full matrix/multi-threaded API on `RhumbPointTable`:** Added lazy thread-safe `(V, 3)` ECEF chord-prefiltered `within_radius(lat, lon, radius_m, *, metric="rhumb"|"geodesic")` (`50 µs` on `V = 100,000` in Numba) and `nearest_k(lat, lon, k, *, metric="rhumb"|"geodesic")` (`0.287 ms` for `k = 16` on `V = 100,000`), hoisted `azimuth_from`, pairwise `pdist` (`1.68 ms` for `V = 1,000` condensed Numba) and `cdist` (`AoS` `< 250k` / `SoA` `>= 250k` cells), and pooled `threads=` across all `*_edges`, `*_from`, `pdist`, and `cdist` methods.
- **Custom-ellipsoid `@njit` device kernels (`dromic.numba`, 15 exports):** Added `pack_ellipsoid(ellipsoid)` (read-only 29-`float64` parameter buffer) plus `rhumb_inverse_ellipsoid_scalar`, `rhumb_direct_ellipsoid_scalar`, `rhumb_distance_ellipsoid_scalar`, and `rhumb_azimuth_ellipsoid_scalar` (all `@numba.njit(fastmath=False, cache=True)`), expanding `dromic.__all__` to **58** and `dromic.numba.__all__` to **15** exports.
- **Extended Array API (`__array_namespace__`, 2023.12):** Added native pure-functional Array API support to `rhumb_cdist`, `rhumb_pdist`, `rhumb_leg_lengths`, `rhumb_path_length` (0-D tensor, zero host sync), `rhumb_intermediate(n_points=...)` (`max_del_s=` raises `TypeError`), and `Ellipsoid.rhumb_{inverse,direct,distance,azimuth}`.

### Performance
- **AVX2 micro-tiled (`TILE=128`) Numba rhumb kernels (`_rhumb_numba.py`):** Pure-math tile helpers (`@njit(fastmath=False, error_model="numpy", cache=True)`, `0` `inline="always"`, `0` FMA, `0 ULP` parity, `[0, 360)` skip guard, dynamic `prange` chunks) + fast matched 1-D C-contiguous `float64` dispatch lift 32-core `rhumb_distance` to **`4.01 ns/pair` (`249 Mpairs/s`, `11.62x` faster than textbook 1T NumPy Haversine)** and `rhumb_inverse` to **`5.23 ns/pair` (`191 Mpairs/s`, `93.60x` vs raw C)** (`54.1–54.5 ns/pair` 1T AVX2 distance; `69.6–69.8 ns/pair` 1T AVX2 inverse).
- **Persistent lazy shared thread pool (`src/dromic/_pool.py`):** Shared bounded `ThreadPoolExecutor` (`max_workers = min(32, max(8, cpu_count))`) shared by pure-NumPy rhumb and geodesic threading keeps TLS workspaces warm across calls, runs slice `0` inline on the caller thread, prevents nested-pool deadlocks via a TLS worker tag, resets safely across `os.fork()`, shuts down on `atexit`/`sys.is_finalizing()`, and cancels + awaits futures on exception so `out=` is never mutated after raise. Pure-NumPy `rhumb_distance(threads=8)` reaches **`43.86 ns/pair` (`1.06x` faster than textbook 1T NumPy Haversine with zero Numba)**.
- **Full-speed custom `Ellipsoid` engines:** Added 16K-tiled & Clenshaw-free spherical (`f == 0`) NumPy engines (`out=`, `threads=`) and packed 29-`float64` Numba scalar/batch engines (`_EllipsoidBundle` free-threading safe) plus bound WGS84 dispatch globals (`GRS80`/`MARS` `5.66–5.70 ns/pair` 32c Numba, `49.5–49.8 ns/pair` 8T NumPy; `FAI_SPHERE` **`20.7 ns/pair` (`48.3 Mpairs/s`)** pure NumPy 8T / **`4.33 ns/pair` (`231 Mpairs/s`)** 32c Numba).
- **Vectorized batch geometry & provable ECEF prefiltering:**
  - Vectorized `geodesic_intersect` with `threads=` (`16.82 µs` scalar; `13.30 ms` for `N = 10,000` at `threads=8`, `1.33 µs/pair`).
  - Vectorized active-lane compressed `rhumb_cross_track` with `threads=` (`16.73 ms` Numba 8T / `22.24 ms` NumPy 8T for `N = 10,000` hoisted, `0 ULP` parity).
  - Upgraded `geodesic_nearest_on_path` to support scalar & broadcast query arrays with provable **Schur's Bow Lemma (1921) / Prolate-Spheroid Sagitta** ECEF chord prefiltering (`0.354 ms` single query against `5,000` legs, `0` false pruning).
  - Streaming row-strip `geodesic_pdist` (`M >= 256`, zero `triu_indices` allocation; `M = 1,000` `34.82 ms`, `M = 4,000` `523.50 ms` at `threads=8`) and row-tiled `geodesic_cdist` (`66.45 ms` for `1,000 x 1,000` at `threads=8`).
  - Hoisted per-endpoint trig/Clenshaw and 0-D constants in `_rhumb_array_api.py`.

### Changed
- **Lowered default multi-threading thresholds & tile-aligned rhumb chunking:** `set_rhumb_threads` default threshold lowered from `131,072` to **`32,768`** using **`16,384`-element tile-aligned chunks** (`0 ULP` parity); `set_geodesic_threads` default threshold lowered from `65,536` to **`16,384`** (`geodesic_direct` reaches `3.11x` at `N = 16,384`; `rhumb_inverse` NP 8T reaches `7.49x` vs raw C at `N = 32,768`).
- **Tuned tiny-1D pure-Python `math` thresholds:** Raised 1-D pure-Python `math` thresholds to `N <= 50` (inverse/distance/azimuth) and `N <= 60` (direct) to minimize NumPy overhead on small arrays.

### Fixed
- **B1 — Reverse-mode autodiff `NaN` gradient trap in `_rhumb_array_api.py`:** Guarded singular azimuth inputs `azi_sing = (pole_any & ~same_pole) | ((psi12 == 0) & (lam12 == 0))` before `xp.atan2`, eliminating `NaN` gradients on valid polar and coincident pairs.
- **B2 — Polar anchor drop in `rhumb_cross_track`:** Fixed `position_scalar` returning `(-90.0, nan)` at oblique spiral poles (which silently dropped endpoints when checking only `isfinite(lat)`) via exact meridional pole bounds, a `1e-12 rad` rectifying pullback on oblique spirals, and checking both `isfinite(lat) and isfinite(lon)`.
- **B3 — Polar coincident-point collinearity miss in `geodesic_intersect`:** Replaced `abs(sin(az2 - az1))` with uniform 3-D plane-normal collinearity check `||n1 x n2|| <= 1e-12`, fixing false failures at `lat = ±90°` when `lon1 != lon2`.
- **B4 — Float64 roundoff-floor iteration waste in `geodesic_intersect`:** Replaced the hard `d_last <= 1e-9` stopping check (which spun all 32 iterations on ~12.6% of inputs at the `2–6 nanometer` float64 Geod floor near `10 Mm`) with a scale-aware convergence gate `max(1e-9, 2e-15 * (|s1| + |s2|))` plus stagnation exit.

## [0.3.0] - 2026-12-11

### Added
- **Public `dromic.numba` `@njit`-callable device submodule (10 exports):** Exposes `rhumb_inverse_scalar`, `rhumb_direct_scalar`, `rhumb_distance_scalar`, `rhumb_azimuth_scalar`, `pack_rhumb_line`, `pack_rhumb_point`, `rhumb_line_position_packed`, `rhumb_point_inverse_packed`, `rhumb_point_distance_packed`, and `rhumb_point_azimuth_packed` (all `@numba.njit(fastmath=False, cache=True)`) for direct zero-FFI composition inside user `@njit` simulations and graph planners (`5.1x–36x` faster than Python-to-JIT FFI).
- **Zero-dependency Python Array API (`__array_namespace__`, 2023.12):** Pure functional `_rhumb_array_api.py` automatically dispatches non-NumPy Array API tensors (JAX `jit`/`grad`, PyTorch CPU/CUDA/MPS, CuPy, Dask, `array-api-strict`) on `rhumb_inverse`, `rhumb_direct`, `rhumb_distance`, and `rhumb_azimuth` with `0 ns` overhead on NumPy/Numba, dtype-scaled `float32`/`float64` zonal thresholds, `xp.trunc` large-longitude reduction, and double-`where` `NaN`-free autodiff guards.
- **Pairwise distance matrices (`rhumb_cdist`, `rhumb_pdist`, `geodesic_cdist`, `geodesic_pdist`):** `(M, 2) x (N, 2)` `(lat, lon)` matrices and symmetric upper-triangle `pdist` (`condensed=False/True`, `out=`, `threads=`), exploiting bitwise distance symmetry (`1.55x–2.25x` faster, up to `667 M effective cells/s` in Numba, `2x` less RAM when condensed, with exact odd-`M` middle-row handling).
- **Indexed graph vertex table (`RhumbPointTable(lats, lons)`):** Immutable packed `(V, 11)` read-only `.state` array with `distance_edges`, `inverse_edges`, `azimuth_edges`, `distance_from`, and `inverse_from` (`4.1x` faster than Numba `prange` gather copies at `201.6 M edges/s`, `5.3x–14.7x` faster on `1 -> K` neighbor relaxation, directly consumable by `dromic.numba`).
- **Custom reference ellipsoids (`Ellipsoid(a, f)`, `Ellipsoid.from_inv_f`) & 7 presets (`WGS84`, `GRS80`, `NAD83`, `CLARKE1866`, `FAI_SPHERE`, `MARS`, `MOON`):** Method-based API (`0.0 ns` regression on top-level WGS84 hot paths), nanometer-exact for all `|f| <= 0.01` (`1/100`), with an exact `f == 0` spherical fast path (`4.76x` faster scalar).
- **GIL-free multi-threaded pure-NumPy rhumb (`get_rhumb_threads`, `set_rhumb_threads`, `threads=`):** Adaptive `65,536`-element threaded chunks (`default (1, 131_072)`) deliver up to `3.19x` (`41.3 Mpairs/s`, `0 ULP`) speedup on pure NumPy with zero Numba dependency.
- **Geometric navigation primitives:** Segment-clamped `geodesic_cross_track(..., clamp=True)` (with trans-oceanic `min(d1, d2)` endpoint safeguard), `geodesic_nearest_on_path(lats, lons, lat3, lon3)`, `rhumb_cross_track` / `rhumb_cross_track_scalar` (analytic zonal + pole-bounded Newton/secant), and `geodesic_intersect(lat1, lon1, azi1, lat2, lon2, azi2)` (3-D spherical seed + step-clamped 2-D tangent Newton with `<= 1e-6 m` residual gate, `1,132x` faster than `PyGeodesy Intersector`).
- **Researcher extras (`dromic[verify]` & `dromic[bench]`):** Split verification (`pytest`, `hypothesis`, `pygeodesy`) and benchmarking (`pytest`, `pytest-benchmark`, `pygeodesy`) extras out of `dromic[dev]` in `pyproject.toml`, and added Python `3.14` to `.github/workflows/ci.yml`.

### Changed
- **Lazy `pyproj` import:** Deferred `import pyproj` inside `_geodesic.py` and `_lines.py` until first geodesic call while keeping `pyproj` a mandatory runtime dependency, cutting rhumb-only `import dromic` latency roughly in half (`~104 ms -> ~50 ms`).
- **Decoupled standalone CLI benchmarks:** Lazy-guarded `import pytest` in `benchmarks/bench_dromic.py` so standalone `python benchmarks/bench_dromic.py` runs without `pytest` installed, and expanded `dromic.__all__` to 56 public exports.

### Fixed
- **Free-threading torn-read race in `_lines.py`:** Replaced 6 mutable `_LINES_NB_*` module globals with an immutable `_LinesBundle` swapped atomically under `_BACKEND_LOCK`, eliminating a reproduced `20.8%` torn `(kernel, parallel, threshold)` snapshot race under concurrent backend switching and ensuring Python 3.13t/3.14t (`Py_GIL_DISABLED`) safety.
- **Missing broadcast hoisting in `rhumb_distance_numpy` & `rhumb_azimuth_numpy`:** Backported `1 -> K`, `K -> 1`, and `(M, 1) x (1, K)` hoisting (previously only in `rhumb_inverse_numpy`), fixing a `1.69x` matrix performance regression (`95.1 -> 56.3 ns/cell`).
- **Missing Numba hook on `RhumbPoint.azimuth_to`:** Wired `rhumb_point_azimuth_packed_numba` into `RhumbPoint.azimuth_to` (`2.85x` faster under Numba backend).
- **Silent `np.ma.MaskedArray` mask drop:** Promotion (`_math.py` / `__init__.py`) now converts masked `MaskedArray` elements to `NaN` via `np.ma.filled(..., np.nan)` instead of silently computing on hidden underlying values, and spelled out the remaining abbreviated nanometer comments in `_rhumb_numpy.py` and `_rhumb_scalar.py`.

## [0.2.0] - 2026-12-07

### Added
- **Packed-state Numba kernels for stateful primitives (`RhumbLine` & `RhumbPoint`):** Lazy read-only 1-D `float64` state buffers (`_nb_state`, excluded from `__reduce__`) paired with 2-argument `@numba.njit(fastmath=False, cache=True)` kernels (`rhumb_line_pos_packed_numba`, `rhumb_line_pos_array_packed_numba`, `rhumb_point_inverse_packed_numba`, `rhumb_point_distance_packed_numba`), cutting Numba dispatch overhead by `33%–41%` while preserving all legacy 19/20-argument exports.
- **4-argument 1-D allocating serial Numba loops:** Eliminates pre-allocation & wrapper overhead on small C-contiguous 1-D `float64`/`float32` batches (`N = 10` to `511`), cutting `N = 10` Numba latency by `30%–33%` and `N = 100` by `15%–25%`.
- **Vectorized batch `geodesic_cross_track` (`N >= 8`):** Evaluates spherical-Newton and secant iterations over batch `pyproj.Geod.fwd`/`inv` calls for both hoisted single-leg and general multi-leg arrays, with exact scalar fallback on polar (`|lat| > 88°`), far (`s13 >= 4,500 km`), or unconverged lanes.
- **Native Linux `aarch64` CI benchmarks & explicit `dromic` chart branding:** Added 4-vCPU ARM64 (`ubuntu-24.04-arm`) scaling tables to `docs/accuracy.md`, prefixed every `dromic` engine curve/bar with `dromic` and every external reference with `Baseline:` across both SVG charts and `benchmarks/bench_dromic.py`, and added an **"Engines shown in the charts"** guide to `README.md`.

### Changed
- **Lowered default Numba `parallel_threshold` from `2,048` to `512`:** Activates multi-core `numba.prange` earlier (cutting `N = 1,000` AMD64 latency by `59%` inverse / `73%` direct), guarded dynamically by `numba.get_num_threads() > 1` so single-threaded Numba runtimes stay strictly on the serial fast path.
- **Faster pure-Python `math` scalar & tiny-1D rhumb kernels (`_rhumb_scalar.py`):** Default-bound `LOAD_FAST` math helpers/constants, 3-way sign-preserving latitude trig, chord pole-bound `atan2` skip in `rhumb_direct_scalar_math`, and zero-copy `memoryview` tiny-1D batch loops (`-9%` to `-17%` at `N = 1..10`).
- **Faster pure-NumPy rhumb batches (`_rhumb_numpy.py`):** Replaced generator-based workspace context manager with zero-allocation `_WorkspaceLease`, bound `np.minimum.reduce` / `np.maximum.reduce` directly, added strict `(-180, 180)` longitude-difference fast paths, and added chord pole-bound & `zero_mu` fast paths in direct rhumb (`-14%` to `-20%` across `N = 100..10M` direct).
- **Faster geodesic scalar & 1T batch paths (`_geodesic.py`):** Inlined scalar `float` fast paths in `geodesic_distance`/`geodesic_azimuth`, tuned tiny-1D `memoryview` thresholds (`12` inverse / `10` direct), and enabled zero-input-copy `1T` `pyproj.Geod(..., inplace=False)` execution with canonical `NaN` masking on invalid `fwd` lanes (`-10%` to `-15%` at `N = 100..1,000`).

## [0.1.0] - 2026-12-06

### Added
- **37 public exports (`dromic.__all__`)** providing unified scalar and vectorized WGS84 rhumb line (loxodrome) and ellipsoidal geodesic (orthodrome) calculations with consistent latitude-first `(lat, lon)` signatures, `[0, 360)` clockwise forward azimuths, exact `[-180, 180)` longitude wrapping up to `±DBL_MAX`, canonical `+0.0`, and batch `NaN` isolation:
  - **Core inverse/direct & reduction solvers:** `rhumb_inverse`, `rhumb_direct`, `rhumb_distance`, `rhumb_azimuth`, `geodesic_inverse`, `geodesic_direct`, `geodesic_distance`, `geodesic_azimuth`, `geodesic_cross_track`, and dedicated zero-dispatch `*_scalar` variants.
  - **Polylines, interpolation & polygon geometry:** `rhumb_intermediate`, `geodesic_intermediate`, `rhumb_leg_lengths`, `rhumb_path_length`, `geodesic_leg_lengths`, `geodesic_path_length`, and `geodesic_polygon_area_perimeter`.
  - **Immutable stateful value-type primitives:** `RhumbLine`, `GeodesicLine`, and `RhumbPoint` with `.from_inverse(...)`, `.sample_uniform(...)`, value `__eq__`/`__hash__`/`__repr__`, compact `__reduce__` pickling, and automatic Numba dispatch on `RhumbLine` and `RhumbPoint`.
  - **Backend & concurrency controls:** `rhumb_backend(...)` (`contextvars`-scoped context manager), `get_rhumb_backend` / `set_rhumb_backend`, `get_numba_parallel` / `set_numba_parallel`, and `get_geodesic_threads` / `set_geodesic_threads`.
- **Three coordinated WGS84 rhumb engines** ported from GeographicLib v2.4 (Karney 2024 6th-order auxiliary-latitude series and divided-difference Clenshaw recurrences):
  - Pure-Python stdlib `math` scalar and tiny-batch (`N <= 40`, tiny `1 -> K` / `K -> 1` fan-outs) kernels.
  - Thread-local (`threading.local`) L2-cache-tiled (`16,384`-element) scratch-reusing NumPy backend with zero-copy `float32`/strided AoS staging, aliasing-safe `out=` buffers, and broadcast hoisting across `1 -> K`, `K -> 1`, `(M, 1) x (1, K)`, and batched `(..., M, 1) x (..., 1, K)` shapes.
  - Optional lazy-imported `dromic[numba]` backend (`fastmath=False, cache=True`) with multi-core `numba.prange` (default `parallel=True, threshold=2,048`).
- **Public `pyproj.Geod`-backed WGS84 geodesics** with `memoryview` tiny-1D fast paths, 32K tiled scratch memory reduction (~67% lower output memory for `geodesic_distance` and `geodesic_azimuth`), aliasing-safe `out=` buffers, GIL-free multi-threaded `threads=` execution, and safeguarded Newton/secant signed `geodesic_cross_track`.
- **Validation & supply-chain assurance:**
  - Verified against 1,200,000 stratified global pairs (`p99` rhumb error `7.45 nanometers` inverse / `12.38 nanometers` direct; `0 ULP` geodesic parity with `pyproj.Geod`), committed `PyGeodesy` + 60-digit exact `Decimal` fixtures, exact symbolic `Fraction` coefficient verification (`scripts/derive_coeffs.py --check`), and 5,000 Hypothesis property tests.
  - Pure-Python `py3-none-any` wheel, PEP 561 `py.typed`, SHA-256 hash-pinned runtime lockfiles (`lock-runtime.txt` for Python 3.12+, `lock-py311-runtime.txt` for Python 3.11), reproducible CycloneDX 1.5 SBOM generation, and OIDC PyPI Trusted Publishing with PEP 740 attestations.
