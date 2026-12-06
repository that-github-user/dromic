# Changelog

All notable changes to `dromic` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
