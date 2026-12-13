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
4. **[Karney2013]** C. F. F. Karney, *"Algorithms for geodesics,"* J. Geodesy 87(1), 43–55 (2013) — wrapped via public `pyproj.Geod` in `src/dromic/_geodesic.py`, `src/dromic/_ellipsoid.py`, and `src/dromic/_lines.py`.

---

## 1. WGS84 Parameters, Custom Ellipsoids & $O(n^6)$ Series (`src/dromic/_constants.py`, `src/dromic/_ellipsoid.py`)

With semi-major axis $a$ and flattening $f$ (WGS84: $a = 6378137.0\text{ m}$, $1/f = 298.257223563$):

* Third flattening [Karney2024a, Eq. (4)]: $n = \frac{f}{2 - f}$ (`0.0016792203863837047` on WGS84).
* Rectifying radius [Karney2024a, Eq. (24)]:

```math
R_q = \frac{a}{1 + n}\left(1 + \frac{n^2}{4} + \frac{n^4}{64} + \frac{n^6}{256} + \frac{25 n^8}{16384}\right) \approx 6367449.145823415\text{ m (WGS84)}
```

* Because $a n^7 \approx 0.24\text{ pm} \ll 1\text{ nanometer}$ ($10^{-9}\text{ m}$, not nautical miles; reserve `nmi` for nautical miles), order $L = 6$ achieves full IEEE 754 `float64` precision on WGS84 without elliptic integrals or Newton iterations.
* All six rational coefficient triangles (`C_CHI_PHI`, `C_PHI_CHI`, `C_MU_PHI`, `C_PHI_MU`, `C_MU_CHI`, `C_CHI_MU`) are stored as exact `fractions.Fraction` polynomials in `_constants.py` and independently re-derived and verified in pure Python stdlib by `python -O scripts/derive_coeffs.py --check`.
* **Arbitrary Ellipsoids (`src/dromic/_ellipsoid.py`):** `Ellipsoid(a, f)` evaluates the six rational coefficient triangles via `_eval_horner_n(table, n)` and computes $R_q$, $e^2 = f(2 - f)$, and lazy `pyproj.Geod(a=a, f=f)` once at construction (`|f| <= 0.01`, where $O(n^6)$ truncation stays within `<= 68.9 nanometers` across all oblate, spherical, and prolate bodies; larger `|f|` raises `ValueError`). When `f == 0` (`is_sphere=True`, e.g., `FAI_SPHERE`, `MOON`), $\chi = \mu = \phi$ and $R_q = a$, so Clenshaw series disappear completely and rhumb solvers take an exact spherical shortcut (`psi12 = asinh((1/cos(phi1) + 1/cos(phi2)) * tan(phi12 / 2))`, zero Clenshaw passes, with two-stage `_add_lon_wrap180` longitude reduction in direct rhumb). Batch `Ellipsoid.rhumb_*` calls support `out=` and `threads=` over 16K-tiled & Clenshaw-free spherical NumPy engines (`_rhumb_numpy.py`), packed 29-`float64` Numba scalar/batch engines (`_rhumb_numba.py` + `dromic.numba.pack_ellipsoid`), and Array API dispatch (`_rhumb_array_api.py`). `WGS84` methods dispatch directly through bound module-level WGS84 entrypoints with zero repeated import overhead.

## 2. Degree-Exact Arithmetic (`src/dromic/_math.py`)

* `sincosd_lat(lat_deg)` / `_sincosd_lat_scalar`: For $|\phi| > 45^\circ$, evaluates exact co-latitude $(90^\circ - |\phi|)\frac{\pi}{180}$ so $\cos(\pm 90^\circ) = 0.0$ exactly and near-polar co-latitudes retain all 53 mantissa bits.
* `sincosd(deg)` / `_sincosd_scalar`: Full 4-quadrant degree reduction (`GeographicLib::Math::sincosd`) for arbitrary azimuths, guaranteeing exact `0` and `±1` at cardinal courses (`0°`, `90°`, `180°`, `270°`).
* `atan2d(y, x)` / `_atan2d_scalar`: Octant-reduced degree `atan2` (`Math::atan2d`).
* `ang_diff(lon1, lon2)`: GeographicLib 2.0+ `Math::AngDiff` using IEEE round-half-to-even remainder `rem360_ieee` and Knuth's error-free `two_sum`.
* `wrap_lon180(deg)` / `wrap_lon180_scalar`: Exact `[-180, 180)` normalization preserving all 53 mantissa bits for inputs already in `[-180, 180)` (canonicalizing `-0.0 -> +0.0`), falling back to exact IEEE 754 `remainder(..., 360.0)` up to `±DBL_MAX` (`r >= 180 -> -180`, non-finite -> `NaN`). In direct rhumb longitude additions, both `lon1` and `dlon_deg` are reduced before `base_lon + dlon_deg` so huge offsets never lose precision.
* `MaskedArray` promotion: Inputs of type `np.ma.MaskedArray` are filled with `np.nan` before promotion so masked lanes propagate deterministically as `NaN`.

## 3. `AuxAngle`, Clenshaw, and $2 \times 2$ `DClenshaw` (`src/dromic/_auxlat.py`)

* **`convert_aux(coeffs, y, x)`** ([Karney2024a, Section 6, Eqs. (38)–(43)]):
  Evaluates $\Delta\eta = 2 x y \, b_1$ via Clenshaw recurrence on $u = 2(x - y)(x + y)$, then rotates $(y, x)$ by $(\sin\Delta\eta, \cos\Delta\eta)$. Because $|\Delta\eta| \le 2n \approx 3.36 \times 10^{-3}\text{ rad}$ on WGS84, degree-5/4 small-angle polynomials in $(\Delta\eta)^2$ match `sin`/`cos` to $< 0.01\text{ ULP}$ without transcendental calls. Retaining the explicit factor $x = \cos\eta$ in $\Delta\eta$ preserves all 53 bits of $\cos\zeta$ right up to the poles.
* **`dclenshaw_sin6` / `dclenshaw_sin6_pair`** ([Karney2024b, Appendix B]; `DAuxLatitude.cpp`):
  Evaluates $\Delta[S](\eta_1, \eta_2) = \frac{S(\eta_2) - S(\eta_1)}{\eta_2 - \eta_1}$ using the exact midpoint/difference product rules $\overline{AB} = \bar{A}\bar{B} + \frac{d^2}{4}(\Delta A)(\Delta B)$ and $\Delta(AB) = \bar{A}(\Delta B) + (\Delta A)\bar{B}$, with algebraic $\mathrm{dsinc}(d) = \sin(d)/d$ (degree-6 polynomial for $|d| < 0.05$, $(y_2 x_1 - y_1 x_2)/d$ for $|d| \ge 0.05$). Smoothly reduces to the exact derivative at $d = 0$.

## 4. Inverse & Direct Rhumb Kernels (`src/dromic/_rhumb_numpy.py`)

### Inverse (`rhumb_inverse_numpy`, ported from `Rhumb::GenInverse`, [Karney2024b, Eqs. (7)–(12)])

1. Subtract coordinates before trigonometry: $\phi_{12} = (\text{lat}_2 - \text{lat}_1)\frac{\pi}{180}$, $\lambda_{12} = \Delta\lambda \cdot \frac{\pi}{180}$ via `ang_diff(lon1, lon2)`.
2. Geodetic unit vectors $(y_{\phi i}, x_{\phi i}) = \mathrm{sincosd\_lat}(\text{lat}_i)$ and conformal cosines $x_{\chi i} = \cos\chi_i$ via `convert_aux_cos(C_CHI_PHI, y, x)`.
3. Shared `dclenshaw_sin6_pair` gives $\chi_{12} = \phi_{12}(1 + \Delta[S_{\chi\phi}])$ and $\mu_{12} = \phi_{12}(1 + \Delta[S_{\mu\phi}])$.
4. Cancellation-free isometric difference: $\psi_{12} = \mathrm{asinh}((1/x_{\chi 1} + 1/x_{\chi 2})\tan(\chi_{12}/2))$.
5. Course $\alpha_{12} = \mathrm{wrap360}(\mathrm{atan2d}(\lambda_{12}, \psi_{12}))$ and distance $s_{12}$: exact parallel arc for zonal/subnormal ($|\phi_{12}| < 10^{-100}$ or $\psi_{12} = 0$), $R_q |\mu_{12}|$ for polar endpoints, and $R_q\,\mathrm{hypot}(\lambda_{12}, \psi_{12})|\mu_{12}/\psi_{12}|$ otherwise.
6. Specialized reductions: `rhumb_distance` and `rhumb_azimuth` share full `1 -> K`, `K -> 1`, and `(M, 1) x (1, K)` broadcast hoisting; `rhumb_leg_lengths` / `rhumb_path_length` hoist per-vertex trig once per vertex; `rhumb_cdist` / symmetric upper-triangle `rhumb_pdist` exploit verified bitwise distance symmetry $s(p, q) = s(q, p)$ (with balanced row-pairing and explicit odd-$M$ middle-row handling).

### Direct (`rhumb_direct_numpy`, ported from `RhumbLine::GenPosition`, [Karney2024b, Eq. (13)])

1. $(s_{\alpha}, c_{\alpha}) = \mathrm{sincosd}(\text{azi})$, $(y_{\phi 1}, x_{\phi 1}) = \mathrm{sincosd\_lat}(\text{lat}_1)$, $(y_{\mu 1}, x_{\mu 1})$ via `C_MU_PHI`, $\mu_{12} = s_{12} c_\alpha / R_q$.
2. Co-latitude pole-overshoot check against `POLE_EPS = 4 * eps` (with fast chord bound skipping `atan2` on interior legs).
3. Rotate $(y_{\mu 1}, x_{\mu 1})$ by $\mu_{12}$, renormalize via 1-step Newton-Raphson, convert $\mu_2 \to \phi_2$ via `C_PHI_MU`, evaluate $\chi_{12}, \psi_{12}, \lambda_{12}$ via `C_CHI_MU`, and wrap pre-reduced `base_lon + dlon_deg` into `[-180, 180)`.

## 5. Geodesic Kernels, Cross-Track & Line Intersection (`src/dromic/_geodesic.py`, `src/dromic/_lines.py`)

All geodesic geometry delegates strictly to public `pyproj.Geod` methods (`inv`, `fwd`, `inv_intermediate`, `fwd_intermediate`, `line_lengths`, `line_length`, `polygon_area_perimeter`), imported lazily on first geodesic call:

* **Batch, matrix & multi-threaded execution:** `geodesic_{inverse,direct,distance,azimuth}` and `geodesic_{cdist,pdist}` support `out=` buffers (aliasing-safe), tiny-1D `memoryview` fast paths (`1 <= N <= 12` inv / `10` dir), 32K scratch discarding (~67% lower memory on `distance`/`azimuth`), streaming row-strip `geodesic_pdist` (`M >= 256`, zero `triu_indices` index materialization, `2.0x–2.25x` faster), row-tiled `geodesic_cdist`, and GIL-free execution over the shared persistent thread pool (`dromic._pool.run_in_pool`) via `set_geodesic_threads(workers, *, threshold=16_384)` or `threads=`.
* **Geodesic cross-track & segment clamping (`geodesic_cross_track`):**
  1. Initializes $s_0 = R\,\mathrm{atan2}(\sin(s_{13}/R)\cos\Delta\alpha_{13}, \cos(s_{13}/R))$ for near queries ($s_{13} < 5{,}000\text{ km}$), plus an 8-point global scan over $[-20{,}000\text{ km}, +20{,}000\text{ km}]$ whenever $s_{13} \ge 5{,}000\text{ km}$ or distance fails to decrease.
  2. Refines $s^*$ via safeguarded spherical-Newton + secant/bisection on the Gauss-Lemma stationarity condition $f(s) = \cos(\alpha_{P(s)\to P_3} - \alpha_{\text{line}}(s)) = -dr/ds$ until $|\Delta s| \le 10^{-10}\text{ m}$ (vectorized across batch `Geod.fwd`/`inv` calls for `N >= 8` with exact scalar fallback on polar/far/unconverged lanes).
  3. **Segment clamping (`clamp=True`):** Whenever $s^* < 0$ or $s^* > s_{12}$, evaluates both endpoint distances and selects $\min(d(P_1, P_3), d(P_2, P_3))$ (signed consistently with the leg orientation), preventing trans-oceanic wraparound errors on segments exceeding $10{,}000\text{ km}$.
* **3-D ECEF Chord-Sagitta Prefiltering (`geodesic_nearest_on_path`, `rhumb_nearest_on_path`, `RhumbPointTable.{within_radius,nearest_k}`):**
  * **Prolate-Spheroid Sagitta Theorem (zero false pruning):** Any smooth surface leg of length $L$ connecting 3-D ECEF endpoints $\mathbf{a}, \mathbf{b}$ (Euclidean chord $c = \|\mathbf{b} - \mathbf{a}\|_2$) satisfies $\|\mathbf{p} - \mathbf{a}\|_2 + \|\mathbf{p} - \mathbf{b}\|_2 \le L$ for every point $\mathbf{p}$ on the leg because Euclidean distance never exceeds arc length. Every point $\mathbf{p}$ therefore lies inside the prolate spheroid with foci $\mathbf{a}, \mathbf{b}$ and semi-minor axis $\delta(L, c) = \frac{1}{2}\sqrt{\max(0, L^2 - c^2)}$. Consequently, the Euclidean distance from $\mathbf{p}$ to the 3-D chord segment $\overline{\mathbf{a}\mathbf{b}}$ is at most $\delta(L, c)$, giving the provable lower bound $d_{\text{surf}}(Q, \text{leg}) \ge d_{\text{ECEF}}(Q, \text{leg}) \ge \max(0, d_{\text{ECEF}}(Q, \overline{\mathbf{a}\mathbf{b}}) - \delta(L, c))$.
  * **Geodesic polyline (`geodesic_nearest_on_path`):** By **Schur's Bow Lemma (1921)**, a WGS84 geodesic of chord $c \le 12.5\text{ Mm}$ has curvature bounded above by $1 / R_{\min}$ where $R_{\min} = b^2 / a \approx 6{,}335{,}439.327\text{ m}$, so its arc length is strictly bounded by $L \le 2 R_{\min}\arcsin(c / (2 R_{\min}))$. This provides a tight closed-form $\delta(L, c)$ without calling `Geod.inv` on pruned legs (legs with $c > 12.5\text{ Mm}$ conservatively keep $\delta = +\infty$).
  * **Rhumb polyline (`rhumb_nearest_on_path`):** Exact leg lengths $L_k$ are evaluated once via `rhumb_leg_lengths`, yielding exact prolate-spheroid sagitta bounds $\delta(L_k, c_k)$ directly with zero false pruning even on spiraling polar loxodromes. Both `*_nearest_on_path` functions accept scalar or NumPy-broadcast query arrays `(lat3, lon3)`.
  * **Spatial point queries (`RhumbPointTable.within_radius`, `nearest_k`):** Lazily caches `(V, 3)` WGS84 ECEF coordinates computed from `table.state[:, 3]` ($\cos\phi$) and prunes candidates via the universal chord lower bound $\|P - Q\|_{\text{ECEF}} \le d_{\text{geod}}(P, Q) \le d_{\text{rhumb}}(P, Q)$ (`0` false negatives for both `metric="rhumb"` and `metric="geodesic"`).
* **Geodesic line & segment intersection (`geodesic_intersect`, `geodesic_segment_intersect`):**
  1. Computes spherical great-circle plane normals $\mathbf{n}_1, \mathbf{n}_2$ in 3-D ECEF unit coordinates; rejects collinear/coincident tracks uniformly via $\|\mathbf{n}_1 \times \mathbf{n}_2\| \le 10^{-12}$ (exact even at poles with differing longitudes). Evaluates both antipodal candidate seeds $\pm(\mathbf{n}_1 \times \mathbf{n}_2)$ and picks the primary branch minimizing $|s_1| + |s_2|$.
  2. Refines $(s_1, s_2)$ by step-clamped 2-D tangent-plane Newton iteration over public `Geod.fwd`/`Geod.inv` (solving the $2 \times 2$ local ENU Jacobian built from course vectors $(\sin\alpha_i, \cos\alpha_i)$) with a scale-aware convergence gate $\max(10^{-9}\text{ m}, 2 \times 10^{-15}(|s_1| + |s_2|))$ and stagnation exit (avoiding wasted iterations at the `2–6 nanometer` float64 Geod roundoff floor around $10\text{ Mm}$), followed by a strict post-loop `residual <= 1e-6 m` gate. Vectorized across NumPy-broadcast arrays with `threads=` support (`0 ULP` parity).
  3. **`geodesic_segment_intersect`** seeds each segment $P_1 \to P_2$ and $P_3 \to P_4$ at its geodesic midpoint (halving tangent displacement), applies a 2-seed fallback when near-antipodal segments leave the primary crossing ambiguous, accepts crossings within $[-10^{-6}\text{ m}, L + 10^{-6}\text{ m}]$ of both segments (clamping exact endpoints into $[0, L]$), and returns `NaN` for missing, degenerate, or collinear/overlapping segments.
* **Rhumb cross-track (`src/dromic/_lines.py::rhumb_cross_track`):**
  * Minimizes true WGS84 geodesic distance from $P_3$ to $P(s)$ along `RhumbLine(lat1, lon1, azi)` bounded strictly to the polar termination interval and primary spiral arm $|\Delta\lambda| \le 180^\circ$, using exact meridional pole bounds and a $10^{-12}\text{ rad}$ rectifying pullback on oblique spirals so endpoints remain finite (`lon` never drops to `NaN` at a spiral pole).
  * Exact zonal parallels ($\cos\alpha = 0$) take an analytic closed-form intercept at `lon3`; oblique and meridional tracks refine the Gauss-Lemma orthogonality condition $f(s) = \cos(\alpha_{\text{geod}}(P(s)\to P_3) - \alpha_{\text{rhumb}}) = 0$ via safeguarded secant/Newton with a fast `N = 1` scalar path and active-lane compressed vectorized batch execution (`threads=` parallelizes the `_GEOD_INV` stage with `0 ULP` parity), plus the `min(d1, d2)` `clamp=True` endpoint rule.

## 6. Execution Engines: Scalar, Stateful/Graph, Pooled NumPy, Numba & Array API

* **Scalar & tiny-batch fast paths (`src/dromic/_rhumb_scalar.py`):** Pure-Python stdlib `math` kernels for `N = 1`, tiny-1D (`N <= 50` inv/dist/azi, `N <= 60` dir), tiny fan-outs (`K <= 48`), and tiny polylines (`M <= 48`).
* **Stateful primitives & indexed graph table (`src/dromic/_lines.py`):** Immutable `RhumbLine`, `GeodesicLine`, `RhumbPoint`, and `RhumbPointTable` (packed read-only `(V, 11)` `.state` array + lazy thread-safe `(V, 3)` ECEF cache for `*_edges`, hoisted `distance_from`/`inverse_from`/`azimuth_from`, `pdist`, `cdist` using AoS below `250,000` cells and SoA above, `within_radius`, and `nearest_k`, all with pooled `threads=` support). Dispatches Numba hooks via atomic immutable `_LinesBundle` and `_EllipsoidBundle` snapshots under `_BACKEND_LOCK` (safe under `Py_GIL_DISABLED`).
* **Thread-local cache-tiled NumPy & persistent shared thread pool (`src/dromic/_rhumb_numpy.py`, `src/dromic/_pool.py`):** Uses zero-generator `_WorkspaceLease` over a `threading.local()` 16K scratch pool for 1T batches (`float32`/AoS tiled staging + full broadcast hoisting across `inv`, `dist`, `azi`, `dir`, plus custom `Ellipsoid` 16K-tiled & Clenshaw-free spherical paths). Multi-threaded pure NumPy (`set_rhumb_threads` default threshold `32,768`, `_MIN_THREAD_WORK_ITEMS = 16,384`) dispatches `16,384`-element tile-aligned chunks (`0 ULP` parity) onto the shared lazy bounded `ThreadPoolExecutor` (`dromic._pool.run_in_pool`, `max_workers = min(32, max(8, cpu_count))`), which executes slice `0` inline on the caller thread, keeps TLS workspaces warm across calls, blocks re-entrant deadlocks via a TLS worker tag, resets safely across `os.fork()`, shuts down on `atexit`/`sys.is_finalizing()`, and cancels + waits for in-flight futures before propagating exceptions.
* **Optional lazy Numba backend & `dromic.numba` (`src/dromic/_rhumb_numba.py`, `src/dromic/numba.py`):** Fused `@numba.njit(fastmath=False, cache=True)` kernels with `TILE=128` AVX2 micro-tiled pure-math helpers (`_tile_clenshaw_avx2`, `_tile_dist_fin_avx2` using `error_model="numpy"`, zero `inline="always"`, zero FMA, `[0, 360)` skip guard, dynamic `prange` chunks, `0 ULP` parity), fast matched 1-D C-contiguous `float64` dispatch, register-level `float32`/strided widening, full broadcast hoisting, packed 29-`float64` custom `Ellipsoid` kernels, packed stateful/graph kernels, `numba.prange` at `threshold = 512`, and **15 public `@njit`-callable device exports** in `dromic.numba`.
* **Zero-dependency Python Array API (`src/dromic/_rhumb_array_api.py`):** Pure functional Array API 2023.12 implementation covering `rhumb_{inverse,direct,distance,azimuth}`, `rhumb_{cdist,pdist,leg_lengths,path_length,intermediate}` (`n_points=`), and `Ellipsoid.rhumb_*` (zero `out=`, zero in-place ops, zero host syncs, hoisted per-endpoint trig/Clenshaw + 0-D constants). Uses `xp.trunc`-based `fmod` emulation for large longitudes, dtype-scaled zonal thresholds (`smallest_normal * 1e4` for `float32`/`float64`), and double-`where` safe denominators plus an explicit `azi_sing = (pole_any & ~same_pole) | ((psi12 == 0) & (lam12 == 0))` guard before `xp.atan2` so reverse-mode autodiff (`jax.grad`, `torch.autograd`) produces zero `NaN` gradients on singular polar, zonal, and coincident inputs.
