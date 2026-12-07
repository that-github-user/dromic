# Mathematical Derivation & Code Mapping

This document maps every equation and execution kernel in `dromic` to its source module and upstream reference.

## Primary References

1. **GeographicLib v2.4** (MIT License, Copyright Charles F. F. Karney):
   * `src/AuxLatitude.cpp` — 6th-order auxiliary latitude series coefficients and Clenshaw conversion.
   * `src/DAuxLatitude.cpp` — divided differences of auxiliary latitudes and `DClenshaw`.
   * `src/Rhumb.cpp` — `Rhumb::GenInverse` and `RhumbLine::GenPosition`.
   * `include/GeographicLib/AuxAngle.hpp` — normalized 2D `(y, x) = (sin, cos)` angle representation.
   * `include/GeographicLib/Math.hpp` — `sincosd`, `atan2d`, `AngDiff`.
2. **[Karney2024a]** C. F. F. Karney, *"On auxiliary latitudes,"* Survey Review 56(395), 165–180 (2024), `arXiv:2212.05818`.
3. **[Karney2024b]** C. F. F. Karney, *"The area of rhumb polygons,"* Stud. Geophys. Geod. 68, 99–120 (2024), `arXiv:2303.03219`.
4. **[Karney2013]** C. F. F. Karney, *"Algorithms for geodesics,"* J. Geodesy 87(1), 43–55 (2013) — wrapped via public `pyproj.Geod(ellps="WGS84")` in `src/dromic/_geodesic.py` and `src/dromic/_lines.py`.

---

## 1. WGS84 Parameters & $O(n^6)$ Series (`src/dromic/_constants.py`)

With semi-major axis $a = 6378137.0\text{ m}$ and inverse flattening $1/f = 298.257223563$:

* Third flattening [Karney2024a, Eq. (4)]: $n = \frac{f}{2 - f} \approx 0.0016792203863837047$.
* Rectifying radius [Karney2024a, Eq. (24)]:

```math
R_q = \frac{a}{1 + n}\left(1 + \frac{n^2}{4} + \frac{n^4}{64} + \frac{n^6}{256} + \frac{25 n^8}{16384}\right) \approx 6367449.145823415\text{ m}
```

* Because $a n^7 \approx 0.24\text{ pm} \ll 1\text{ nanometer}$ ($10^{-9}\text{ m}$, not nautical miles; reserve `nmi` for nautical miles), order $L = 6$ achieves full IEEE 754 `float64` precision on WGS84 without elliptic integrals or Newton iterations.
* All six rational coefficient triangles (`C_CHI_PHI`, `C_PHI_CHI`, `C_MU_PHI`, `C_PHI_MU`, `C_MU_CHI`, `C_CHI_MU`) are stored as exact `fractions.Fraction` polynomials and independently re-derived and verified in pure Python stdlib by `python -O scripts/derive_coeffs.py --check`.

## 2. Degree-Exact Arithmetic (`src/dromic/_math.py`)

* `sincosd_lat(lat_deg)` / `_sincosd_lat_scalar`: For $|\phi| > 45^\circ$, evaluates exact co-latitude $(90^\circ - |\phi|)\frac{\pi}{180}$ so $\cos(\pm 90^\circ) = 0.0$ exactly and near-polar co-latitudes retain all 53 mantissa bits.
* `sincosd(deg)` / `_sincosd_scalar`: Full 4-quadrant degree reduction (`GeographicLib::Math::sincosd`) for arbitrary azimuths, guaranteeing exact `0` and `±1` at cardinal courses (`0°`, `90°`, `180°`, `270°`).
* `atan2d(y, x)` / `_atan2d_scalar`: Octant-reduced degree `atan2` (`Math::atan2d`).
* `ang_diff(lon1, lon2)`: GeographicLib 2.0+ `Math::AngDiff` using IEEE round-half-to-even remainder `rem360_ieee` and Knuth's error-free `two_sum`.
* `wrap_lon180(deg)` / `wrap_lon180_scalar`: Exact `[-180, 180)` normalization preserving all 53 mantissa bits for inputs already in `[-180, 180)` (canonicalizing `-0.0 -> +0.0`), falling back to exact IEEE 754 `remainder(..., 360.0)` up to `±DBL_MAX` (`r >= 180 -> -180`, non-finite -> `NaN`). In direct rhumb longitude additions, both `lon1` and `dlon_deg` are reduced before `base_lon + dlon_deg` so huge offsets never lose precision.

## 3. `AuxAngle`, Clenshaw, and $2 \times 2$ `DClenshaw` (`src/dromic/_auxlat.py`)

* **`convert_aux(coeffs, y, x)`** ([Karney2024a, Section 6, Eqs. (38)–(43)]):
  Evaluates $\Delta\eta = 2 x y \, b_1$ via Clenshaw recurrence on $u = 2(x - y)(x + y)$, then rotates $(y, x)$ by $(\sin\Delta\eta, \cos\Delta\eta)$. Because $|\Delta\eta| \le 2n \approx 3.36 \times 10^{-3}\text{ rad}$ on WGS84, degree-5/4 small-angle polynomials in $(\Delta\eta)^2$ match `sin`/`cos` to $< 0.01\text{ ULP}$ without transcendental calls. Retaining the explicit factor $x = \cos\eta$ in $\Delta\eta$ preserves all 53 bits of $\cos\zeta$ right up to the poles.
* **`dclenshaw_sin6` / `dclenshaw_sin6_pair`** ([Karney2024b, Appendix B]; `DAuxLatitude.cpp`):
  Evaluates $\Delta[S](\eta_1, \eta_2) = \frac{S(\eta_2) - S(\eta_1)}{\eta_2 - \eta_1}$ using the exact midpoint/difference product rules $\overline{AB} = \bar{A}\bar{B} + \frac{d^2}{4}(\Delta A)(\Delta B)$ and $\Delta(AB) = \bar{A}(\Delta B) + (\Delta A)\bar{B}$, with algebraic $\mathrm{dsinc}(d) = \sin(d)/d$ (degree-6 polynomial for $|d| < 0.05$, $(y_2 x_1 - y_1 x_2)/d$ for $|d| \ge 0.05$). Smoothly reduces to the exact derivative at $d = 0$.

## 4. Inverse Rhumb Kernel (`src/dromic/_rhumb_numpy.py::rhumb_inverse_numpy`)

Ported from `Rhumb::GenInverse` ([Karney2024b, Section 2, Eqs. (7)–(12)]):

1. Subtract coordinates before trigonometry: $\phi_{12} = (\text{lat}_2 - \text{lat}_1)\frac{\pi}{180}$, and compute $\lambda_{12} = \Delta\lambda \cdot \frac{\pi}{180}$ where $\Delta\lambda$ is evaluated via `ang_diff(lon1, lon2)`.
2. Compute geodetic unit vectors $(y_{\phi i}, x_{\phi i})$ via `sincosd_lat(lat_i)` and conformal cosines $x_{\chi i} = \cos\chi_i$ via `convert_aux_cos(C_CHI_PHI, y, x)`.
3. Compute both $\chi_{12} = \phi_{12}(1 + \Delta[S_{\chi\phi}])$ and $\mu_{12} = \phi_{12}(1 + \Delta[S_{\mu\phi}])$ in a single shared `dclenshaw_sin6_pair` call.
4. Compute the cancellation-free isometric difference (using $\sinh\psi_i = \tan\chi_i$, $\cosh\psi_i = 1/x_{\chi i}$):

```math
\psi_{12} = \mathrm{asinh}\left(\left(\frac{1}{x_{\chi 1}} + \frac{1}{x_{\chi 2}}\right)\tan\left(\frac{\chi_{12}}{2}\right)\right)
```

5. Course: $\alpha_{12} = \mathrm{wrap360}(\mathrm{atan2d}(\lambda_{12}, \psi_{12}))$.
6. Distance $s_{12}$:
   * Exact or subnormal zonal ($|\phi_{12}| < 10^{-100}$ or $\psi_{12} = 0$ or same pole): exact parallel arc $s_{12} = \frac{a \, x_{\phi 1}}{\sqrt{1 - e^2 y_{\phi 1}^2}}|\lambda_{12}|$ (guards against IEEE 754 subnormal precision loss in $\mu_{12}/\psi_{12}$).
   * Polar endpoint ($|\psi_{12}| = \infty$): $s_{12} = R_q |\mu_{12}|$ (avoids $\infty \cdot 0$).
   * General non-zonal: $s_{12} = R_q \, \mathrm{hypot}(\lambda_{12}, \psi_{12}) \left|\frac{\mu_{12}}{\psi_{12}}\right|$.
7. **Specialized reduction kernels:** `rhumb_distance` skips `atan2d`/`wrap360` (and skips the conformal/isometric series on meridional/polar scalar legs), `rhumb_azimuth` skips the rectifying series and distance, and `rhumb_leg_lengths` / `rhumb_path_length` hoist per-vertex trig and series once per vertex instead of twice per leg.

## 5. Direct Rhumb Kernel (`src/dromic/_rhumb_numpy.py::rhumb_direct_numpy`)

Ported from `RhumbLine::GenPosition` ([Karney2024b, Section 2, Eq. (13)]):

1. Compute $(s_{\alpha}, c_{\alpha}) = \mathrm{sincosd}(\text{azi})$, $(y_{\phi 1}, x_{\phi 1})$ via `sincosd_lat(lat1)`, $(y_{\mu 1}, x_{\mu 1})$ via `convert_aux(C_MU_PHI, y, x)`, and $\mu_{12} = \frac{s_{12} c_\alpha}{R_q}$.
2. Single-`atan2` co-latitude distance to poles: $\theta_\mu = \mathrm{atan2}(x_{\mu 1}, |y_{\mu 1}|)$, testing overshoot against `POLE_EPS = 4 * eps`.
3. Rotate $(y_{\mu 1}, x_{\mu 1})$ by $\mu_{12}$, restore unit norm with 1-step Newton-Raphson (`1.5 - 0.5*(x^2 + y^2)`), and convert $\mu_2 \to \phi_2$ via `C_PHI_MU` (preserving exact `lat2 = lat1` when $\mu_{12} = 0$).
4. Compute conformal cosines $x_{\chi 1}, x_{\chi 2}$ via `C_CHI_MU`, $\chi_{12} = \mu_{12}(1 + \Delta[S_{\chi\mu}])$, $\psi_{12} = \mathrm{asinh}((1/x_{\chi 1} + 1/x_{\chi 2})\tan(\chi_{12}/2))$, and $\lambda_{12} = \psi_{12}(s_\alpha / c_\alpha)$ (with exact parallel arc for $\mu_{12} = 0$, zero change for $s_{12} = 0$ or $s_\alpha = 0$, and `NaN` for polar spirals), then combine with pre-wrapped `lon1` and reduced `dlon_deg` into `[-180, 180)`.

## 6. Geodesic Kernels & Cross-Track Projection (`src/dromic/_geodesic.py`)

All geodesic geometry delegates strictly to public `pyproj.Geod(ellps="WGS84")` methods (`inv`, `fwd`, `inv_intermediate`, `fwd_intermediate`, `line_lengths`, `line_length`, `polygon_area_perimeter`):

* **Batch & multi-threaded execution:** `geodesic_inverse`, `geodesic_direct`, `geodesic_distance`, and `geodesic_azimuth` support `out=` preallocated buffers (with input-output aliasing protection), a `memoryview` tiny-1D fast path (`1 <= N <= 12` inverse / `1 <= N <= 10` direct), zero-input-copy `1T` `pyproj.Geod(..., inplace=False)` fast paths with canonical `NaN` masking on invalid `fwd` lanes, 32,768-element tiled scratch discarding of unused outputs in `geodesic_distance` / `geodesic_azimuth` (~67% lower output memory), and optional GIL-free `ThreadPoolExecutor` chunking via `set_geodesic_threads(workers, *, threshold=65_536)` or per-call `threads=`.
* **Geodesic cross-track (`geodesic_cross_track` / `geodesic_cross_track_scalar`):** Solves for the closest intercept $P(s^*)$ along the infinite geodesic line through `(lat1, lon1) -> (lat2, lon2)` using only public `Geod.inv` and `Geod.fwd`:
  1. Initializes $s_0$ via spherical projection $R\,\mathrm{atan2}(\sin(s_{13}/R)\cos\Delta\alpha_{13}, \cos(s_{13}/R))$ for near queries ($s_{13} < 5{,}000\text{ km}$), plus an 8-point global scan over $s \in [-20{,}000\text{ km}, +20{,}000\text{ km}]$ whenever $s_{13} \ge 5{,}000\text{ km}$ or distance fails to decrease (eliminating antipodal-maximum traps).
  2. Refines $s^*$ via safeguarded spherical-Newton + secant/bisection on the Gauss-Lemma stationarity condition $f(s) = \cos(\alpha_{P(s)\to P_3} - \alpha_{\text{line}}(s)) = -dr/ds$ until $|\Delta s| \le 10^{-10}\text{ m}$, signing `xtd` positive to starboard/right and negative to port/left. For batches of `N >= 8`, `_cross_track_batch_newton` executes vectorized spherical-Newton/secant iterations over batch `Geod.fwd`/`Geod.inv` calls and falls back to the exact scalar solver on polar (`|lat| > 88°`), far (`s13 >= 4,500 km`), or unconverged lanes.

## 7. Scalar Fast Paths, Stateful Primitives, Cache Tiling & Optional Numba Backend

* **Scalar & tiny-1D fast paths (`src/dromic/_rhumb_scalar.py`):** Pure-Python stdlib `math` scalar, tiny-1D (`N <= 40`), tiny `1 -> K` / `K -> 1` fan-out (`K <= 48`), and tiny polyline (`M <= 48`) kernels implement the exact same GeographicLib v2.4 / Karney (2024) equations while bypassing NumPy array and ufunc dispatch overhead.
* **Stateful precomputed routing primitives (`src/dromic/_lines.py`):** Immutable value objects (`__eq__`, `__hash__`, `__repr__`, compact `__reduce__` pickling) `RhumbLine`, `GeodesicLine`, and `RhumbPoint` precompute waypoint/origin trigonometry and auxiliary latitudes once for repeated single-calc and `.sample_uniform(...)` trajectory queries (with `.from_inverse(...)` constructors and automatic Numba dispatch on `RhumbLine`/`RhumbPoint`).
* **Thread-local cache-tiled scratch pool, `float32`/AoS staging & broadcast hoisting (`src/dromic/_rhumb_numpy.py`):** For batches exceeding `16,384` pairs (`128 KB` per `float64` array), `_rhumb_numpy.py` tiles execution in `16,384`-element slices over a `threading.local` preallocated, cache-line-padded scratch workspace pool (with re-entrancy fallback) so live intermediates remain resident in L2/L3 cache without OS allocator churn. `float32` and strided AoS inputs stage directly per tile without full upfront `float64` allocation. Broadcast hoisting lifts invariant trigonometry and auxiliary-latitude conversions outside the inner batch loop for `1 -> K`, `K -> 1`, `(M, 1) x (1, K)`, `(1, K) x (M, 1)`, and batched `(..., M, 1) x (..., 1, K)` grids.
* **Optional lazy Numba backend (`src/dromic/_rhumb_numba.py`):** Imported lazily via `set_rhumb_backend("numba")` or scoped `with rhumb_backend("numba"):` (`contextvars`), implementing the exact same scalar equations in fused `@numba.njit(fastmath=False, cache=True)` loops (default LLVM inlining, zero `inline="always"` for fast cold JIT) with 4-arg 1-D allocating serial kernels, register-level `float32`/strided widening, full broadcast hoisting, packed read-only `_nb_state` `RhumbLine`/`RhumbPoint` JIT kernels, and multi-core `numba.prange` above `parallel_threshold` (default `512`, guarded dynamically by `numba.get_num_threads() > 1`).
