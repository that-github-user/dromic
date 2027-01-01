---
title: Ellipsoidal Loxodrome–Orthodrome Intersections
description: Research companion and PDFs for iteration-free and one-evaluation ellipsoidal geodesic–loxodrome and two-geodesic intersection algorithms in dromic v1.2.0, machine-checked via AnTT and Lean 4 and validated against GeographicLib and an 84-digit ODE oracle.
---

# Ellipsoidal Loxodrome–Orthodrome Intersections

*Web companion to the research series: "All Crossings of a Geodesic and a Loxodrome on the Ellipsoid, without Iteration" ([**DOI `10.5281/zenodo.25741545`**](https://doi.org/10.5281/zenodo.25741545) · [All Versions `10.5281/zenodo.25254503`](https://doi.org/10.5281/zenodo.25254503); v1 archived at [`10.5281/zenodo.25254504`](https://doi.org/10.5281/zenodo.25254504) · [**Download PDF**](https://that-github-user.github.io/dromic/paper/loxodrome_orthodrome_intersection.pdf) · [`paper/loxodrome_orthodrome_intersection.tex`](https://github.com/that-github-user/dromic/blob/main/paper/loxodrome_orthodrome_intersection.tex) · [`paper/references.bib`](https://github.com/that-github-user/dromic/blob/main/paper/references.bib)), its companion theory paper "Crossings of a Loxodrome and a Geodesic: Exact Count, Uniform Approximation, and the Absence of a Closed Form" ([**DOI `10.5281/zenodo.25741087`**](https://doi.org/10.5281/zenodo.25741087) · [**Download PDF**](https://that-github-user.github.io/dromic/paper/loxodrome_geodesic_crossings.pdf) · [`paper/theory/loxodrome_geodesic_crossings.tex`](https://github.com/that-github-user/dromic/blob/main/paper/theory/loxodrome_geodesic_crossings.tex)), "Crossings of a Geodesic and a Loxodrome from One Evaluation" ([**DOI `10.5281/zenodo.25778655`**](https://doi.org/10.5281/zenodo.25778655) · [**Download PDF**](https://that-github-user.github.io/dromic/paper/one_evaluation.pdf) · [`paper/one_evaluation.tex`](https://github.com/that-github-user/dromic/blob/main/paper/one_evaluation.tex)), and "Geodesic Intersections on an Ellipsoid of Revolution: Proof of a Conjecture of Karney" ([**DOI `10.5281/zenodo.25857906`**](https://doi.org/10.5281/zenodo.25857906) · [**Download PDF**](https://that-github-user.github.io/dromic/paper/two_geodesics.pdf) · [`paper/two_geodesics.tex`](https://github.com/that-github-user/dromic/blob/main/paper/two_geodesics.tex)); December 2026–January 2027, `dromic v1.2.0`, validated via an independent `pyproj.Geod` (PROJ's C port of GeographicLib) partition-free enumerator and an 84-digit composite Gauss–Legendre ODE oracle in [`paper/results.json`](https://github.com/that-github-user/dromic/blob/main/paper/results.json).*

!!! abstract "Summary of Main Results"
    We formulate, prove, and validate a provably complete algorithm that computes intersections between an ellipsoidal geodesic (orthodrome) and a rhumb line (loxodrome) on an oblate, spherical, or prolate ellipsoid of revolution **without iterative root finding**. It covers finite segments (`geodesic_rhumb_segment_intersect`, `geodesic_rhumb_segment_intersections`), unbounded closest crossings under Karney's proximity objective $J = \lvert s_g \rvert + \lvert s_r \rvert$ (`geodesic_rhumb_intersect`), forward next-crossing queries (`geodesic_rhumb_intersect_next`), and bounded arc-length enumeration (`geodesic_rhumb_intersections_within`). A rule on integers names the Mercator sheet of every candidate in advance, and each crossing is then the **quotient of two finite sums over 16 points of the geodesic** that are known in advance. On the ellipsoids of the Earth the geodesic between the end points of a segment needs no iteration, either. In most cases one geodesic at an explicit place gives its length and its azimuth. We establish **eight analytical results** (geometric theorems for $f < 1$, and quantitative constants, order-6 series, and the error bounds of the computed crossings for $\lvert f \rvert \le 0.01$). Validated across **6 ellipsoids** (WGS84, GRS80, Mars, Sphere, Oblate $+0.01$, Prolate $-0.01$) against **PROJ's C port of GeographicLib** and an **84-digit composite Gauss–Legendre ODE oracle**, the `#![no_std]` Rust (`dromic-core` on [crates.io](https://crates.io/crates/dromic-core)) and pure-Python/NumPy implementations achieve:

    - **`1,216,218` random pairs against an enumeration that uses none of the theorems (`0` missed, `0` false crossings):** [`paper/enumeration_test.py`](https://github.com/that-github-user/dromic/blob/main/paper/enumeration_test.py) shares no code and no series with `dromic` and covers lines, loxodromes along a meridian, segments of all sizes, long segments across the equator, and ranges. It compares in both directions, and the places and lengths must agree to `1 µm` across the curves.
    - **`264,760` further tests (`0` failures):** residual checks on `100,000` WGS84 unbounded pairs ($\le 12.08\ \mathrm{nanometers}$ geodesic / $\le 12.84\ \mathrm{nanometers}$ rhumb), `100,000` WGS84 segments (`0.545%` hit rate, $\le 3.23\ \mathrm{nanometers}$), and `30,000` Sphere / Oblate $+0.01$ / Prolate $-0.01$ pairs ($\le 12.84\ \mathrm{nanometers}$); **`0 / 7,000` unconditional 512-bin partition-free segment root-count mismatches**; **`0 / 11,180` suboptimal unbounded returns** (`4,843` random $3\pi$ pairs with at most `0.79 µm` excess in $J$, `5,837` window-edge pairs with `0.96 µm`, `500` exact-meridian pairs with `0.65 µm`); **`0` dropped or skipped crossings** across `5,000` random `next`, `2,500` random `within` (`2,786` hits), `2,700` near-polar `within`/`next` (`14,098` polar hits down to `6.33 cm`, `5,123` roots checked), `4,000` near-polar shallow-rhumb (`3,271` non-saturated lines / `3,095,317` independent roots checked), `500` exact-meridian over-pole `within` cases (`52,594` crossings verified down to **`20 µm`** from either pole), and `1,013` tight-spiral `next`/`within` cases down to $\epsilon_{\mathrm{deg}} = 10^{-13\,\circ}$ (`0.8–2.1 µs` Rust / `110–132 µs` Python per `next` query); and **`0 / 500` exceptions, `NaN`s, or failures** on prolate ($f = -0.01$) tight spirals.
    - **Proved error bound instead of a stopping rule:** for $\lvert f \rvert \le 0.01$, 16 samples keep the error of the quotient below $10^{-16}$ rad for all geodesics and all loxodromes, tangencies included. For $\lvert f \rvert \le 1/290$, which includes all reference ellipsoids in current use for the Earth, the bound is `2.5e-17 rad` (`0.16 nanometers`), and the largest error in `165,600` tests in 40-digit arithmetic was `1.8e-19 rad`. A proof assistant has verified both bounds. The geodesic between two points has a bound of its own, `0.02 nanometers` for all pairs of points and $0 < f \le 1/290$.
    - **True errors on WGS84:** `16,500` crossings of all query types, computed again in 45-digit arithmetic, have a median position error of `0.44–1.03 nanometers`. Rounding the exact crossings to `binary64` already causes `0.36 nanometers`.
    - **Equatorial triple-root & 84-digit ODE validation:** near-origin ($0.5\text{--}0.64\ \mathrm{km}$) `3 / 3` triple-root recovery down to $\eta = 10^{-13}\ \mathrm{rad}$ (`14.04 m` span, single root within `2.31–4.18 m` at $\eta = 0$), Earth-scale ($3{,}185.5\ \mathrm{km}$) `3 / 3` recovery down to $\eta = 10^{-10}\ \mathrm{rad}$ (`441.4 m` span, consistent with the `36–79 m` conditioning limit of Proposition 3(b)), and **`98 / 98` held-out 84-digit ODE counts** across 6 ellipsoids ($\le 5.02\ \mathrm{nanometers}$ segment gap, $\le 4.94\ \mathrm{nanometers}$ unbounded gap).
    - **Multiplicity-2 tangency & `20-nanometer` backward-error snap band:** `2 / 2` root recovery across `13 / 13` positive offsets down to $\Delta\phi_{\mathrm{deg}} = 10^{-12\,\circ}$ (`111 nanometers` clearance) with orthogonal gap `0.32–2.53 nanometers` and tangential position error `2.68 mm` (parallel) / `4.19 mm` (oblique) tracking the $\Delta\phi^{-1/2}$ ($\delta^{-1/2}$) conditioning law, plus a sharp `20-nanometer` backward-error snap transition (`>= +5 nanometers -> 2 roots`, `[-15, 0] nanometers -> 1 snapped hit`, `<= -25 nanometers -> 0 roots`). Next to `20,000` random contacts all crossings lie within `5.3 nanometers` (Rust) or `4.4 nanometers` (Python) of both curves ([`paper/contact_gap.py`](https://github.com/that-github-user/dromic/blob/main/paper/contact_gap.py)).
    - **Earth-scale near-polar sweep (`168 / 168` pass, `0` anomalies):** geodesics from $30^\circ\mathrm{N}$ ($s_g \approx 6{,}597\text{--}6{,}687\ \mathrm{km}$) and all four rhumb families ($s_r$ up to $14{,}713\ \mathrm{km}$) that intersect down to `110–135 µm` from the North Pole stay within **`4.80 nanometers`** orthogonal curve gap and **`0.83 nanometers`** surface position error, and exact-meridian segments within `1.79 nanometers`, across WGS84, Oblate $+0.01$, and Prolate $-0.01$.
    - **Constant cost on tightly wound spirals:** the closest crossing takes **`0.3–0.5 µs`** (Rust, one core) for one wrap and for `8.46 million` wraps ($k^* = -8{,}463{,}548$, $3.133 \times 10^{11}\ \mathrm{km}$) alike. All `14 / 14` spirals across 4 geometries are globally optimal with $\le 1.04\ \mathrm{nanometers}$ perpendicular error, and complete enumerations of up to `2,412,717` crossings confirm the result.
    - **Verified batch throughput on one core:** **`35.00 million`** global segments per second (`0.545%` hits), **`4.83 million`** overlapping segments per second (`50.25%` hits), and **`3.01 million`** unbounded lines per second (`100%` hits), with `0-ULP` identical results in single-threaded and multi-threaded runs.
    - **One evaluation per crossing (after the manuscript):** on ellipsoids like the Earth the compiled solver finds the closest or the next crossing in single precision and evaluates both curves once in double precision. In batches it is `2` to `10` times as fast as the proved manuscript solver described here, `4.5` times for random lines, with slightly smaller errors ([Section 2](#one-evaluation-per-crossing)).

---

## Quickstart

Install core pure-Python `dromic` (`numpy` only, zero `pyproj` required) or add the optional Rust SIMD/Rayon backend (`pip install "dromic[rust]"`), then run all five loxodrome–orthodrome query modes directly on WGS84:

```python
import numpy as np
import dromic

# 1. All 0–3 crossings between a finite geodesic segment and a finite rhumb segment
#    (trans-equatorial S-curve: 3 strictly interior crossings!)
lats, lons, s_geod, s_rhumb = dromic.geodesic_rhumb_segment_intersections(
    -45.0, -70.0, 45.0, 70.0,   # geodesic segment endpoints (lat, lon)
    -50.0, -70.0, 50.0, 70.0,   # rhumb segment endpoints (lat, lon)
)
# -> 3 crossings: (-40.7447°, -53.9922°), (0.0000°, 0.0000°), (+40.7447°, +53.9922°)

# Self-verify that geodesic_direct(s_geod) and rhumb_direct(s_rhumb) meet to the nanometer
azi_g, _, _ = dromic.geodesic_inverse(-45.0, -70.0, 45.0, 70.0)
azi_r, _ = dromic.rhumb_inverse(-50.0, -70.0, 50.0, 70.0)
g_lat, g_lon, _ = dromic.geodesic_direct(-45.0, -70.0, azi_g, s_geod)
r_lat, r_lon = dromic.rhumb_direct(-50.0, -70.0, azi_r, s_rhumb)
max_gap_nanometers = float(np.max(dromic.geodesic_distance(g_lat, g_lon, r_lat, r_lon))) * 1e9
# -> 3.58 nanometers

# 2. First segment crossing (supports full NumPy array broadcasting & multi-threading)
lat1, lon1, sg1, sr1 = dromic.geodesic_rhumb_segment_intersect(
    -45.0, -70.0, 45.0, 70.0, -50.0, -70.0, 50.0, 70.0
)
# -> (-40.7447°, -53.9922°), s_geod = 1,387.92 km

# 3. Unbounded globally closest crossing minimizing |s_g| + |s_r|
#    (same time for one wrap and for millions of wraps, by the first-integer rule of Theorem 6)
lat_c, lon_c, sg_c, sr_c = dromic.geodesic_rhumb_intersect(
    0.0, 0.0, 70.0,      # geodesic origin & azimuth (stays within [-20°, +20°])
    25.0, 0.0, 90.001,   # tight rhumb spiral wrapping ~847 times before 20°N
)
# -> (20.0566°, 88.3492°), s_geod = 9,844.1 km, s_rhumb = 31,364,746 km

# 4. Forward next crossing (s_geod >= s_geod_min) and bounded arc-length enumeration
lat_n, lon_n, sg_n, sr_n = dromic.geodesic_rhumb_intersect_next(
    0.0, 0.0, 45.0, 10.0, 0.0, 90.0, s_geod_min=0.0
)  # -> (10.0000°, 10.0879°), s_geod = 1,572.01 km

w_lats, w_lons, w_sg, w_sr = dromic.geodesic_rhumb_intersections_within(
    0.0, 0.0, 45.0, 10.0, 0.0, 90.0, s_geod_max=45_000_000.0
)  # -> all 3 crossings inside 45,000 km, sorted by ascending s_geod
```

In Rust (`dromic-core` on [crates.io](https://crates.io/crates/dromic-core), `#![no_std]` + `libm`-compatible):

```rust
use dromic_core::geometry::{
    geodesic_rhumb_intersect_scalar, geodesic_rhumb_segment_intersections_scalar,
};

let hits = geodesic_rhumb_segment_intersections_scalar(
    -45.0, -70.0, 45.0, 70.0, -50.0, -70.0, 50.0, 70.0,
);
assert_eq!(hits.len(), 3);

let (lat, lon, sg, sr) = geodesic_rhumb_intersect_scalar(0.0, 0.0, 70.0, 25.0, 0.0, 90.001);
assert!(lat.is_finite() && lon.is_finite() && sg > 0.0 && sr > 0.0);
```

---

## 1. Conformal Geometry, Notation, and Pole-Safe Isometric Latitude

All analytical angles ($\phi, \beta, \chi, \mu, \lambda, \Lambda, \alpha_g, \alpha_r, \alpha_0, \sigma, \epsilon, \delta$) are in **radians** throughout; degree quantities carry the subscript $\mathrm{deg}$ (e.g., $\phi_{\mathrm{deg}}$, $\Delta\phi_{\mathrm{deg}}$, $\delta_{\mathrm{deg}}$, $\epsilon_{\mathrm{deg}}$). The table below mirrors Table 1 of the manuscript and aligns with the repository-wide notation in [Mathematical Derivation](derivation.md) and [Conventions & Recipes](conventions.md).

| Symbol | Definition |
| :--- | :--- |
| $\mathcal{E}(a, f)$ | Ellipsoid of revolution with equatorial semi-axis $a > 0$ and flattening $f \in (-1, 1)$ |
| $b, e^2, e'^2, e, \tilde{e}, n$ | Polar semi-axis $a(1-f)$, first/second squared eccentricities $f(2-f)$ and $e^2/(1-e^2)$, $e = \sqrt{e^2}$ ($f > 0$), $\tilde{e} = \sqrt{-e^2}$ ($f < 0$), and third flattening $n = f/(2-f)$ |
| $\phi, \beta, \chi, \mu, \psi$ | Geodetic, reduced (parametric), conformal, rectifying, and Mercator isometric latitudes |
| $\lambda, \Lambda$ | Wrapped longitude in $(-\pi, \pi]$ and continuous unwrapped longitude in $\mathbb{R}$ ($\Lambda_g, \Lambda_r$) |
| $\alpha_g, \alpha_r, \alpha_0$ | Clockwise azimuth from true North along geodesic $\gamma_g$, loxodrome $\gamma_r$, and equator ($\alpha_0 \in [-\tfrac{\pi}{2}, \tfrac{\pi}{2}]$) |
| $\sigma, \sigma_1, \sigma_{12}$ | Auxiliary-sphere arc length from northward equatorial crossing ($\sigma = \sigma_1 + \sigma_{12}$) |
| $M(\phi), N(\phi), R_\parallel(\phi)$ | Meridional radius, prime-vertical radius, and parallel circle radius $a\cos\beta$ |
| $m(\phi), R_q, \bar{R}$ | Meridional arc length from the equator, rectifying radius, and divided-difference mean parallel radius $m_{12}/\psi_{12}$ |
| $k \in \mathbb{Z}, k_{\mathrm{geod}}$ | Unwrapped Mercator sheet wrap integer and Karney's auxiliary-sphere parameter ($k_{\mathrm{geod}}^2 = e'^2\cos^2\alpha_0$) |
| $F_k(\sigma_{12}), K(\sigma)$ | Mercator sheet residual on sheet $k$ and continuous sheet coordinate $F_0(\sigma)/(2\pi\cos\alpha_r)$ |
| $q, \theta_c, \mathcal{C}$ | Clairaut ratio $\tan\alpha_0\cot\alpha_r$, critical angle $\arccos(q)$, and interior critical points |
| $\mathcal{D}$ | Division points of the geodesic between which both $K$ and $J$ are monotone (Theorem 6) |
| $T, G, \xi$ | Tangent $\lvert\tan\alpha_r\rvert$, sheet coordinate relative to a node times $2\pi$, and root of the cubic equation $\frac{1}{3}\xi^3 - \zeta\xi = G$ |
| $v, z, x$ | Arc from a vertex, stretched coordinate with $\tan\frac{v}{2} = \tan\frac{\lvert\alpha_0\rvert}{2}\sinh z$, and coordinate $\tanh\frac{z - z_0}{2}$ of a window with center $z_0$ |
| $Y, S$ | Separating function ($G$ or $\xi$) and number of samples per window ($16$) |
| $s_g, s_r, J$ | Signed geodesic arc length, signed loxodrome arc length, and proximity objective $\lvert s_g \rvert + \lvert s_r \rvert$ |
| $\epsilon, \delta$ | Bearing clearance $\lvert\tfrac{\pi}{2} - \lvert\alpha_r\rvert\rvert = \arcsin\lvert\cos\alpha_r\rvert$ from due East/West; normal tangency clearance $\delta > 0$ (Prop. 3) or polar clearance $\delta = \tfrac{\pi}{2} - \phi_{\max}$ (Exp. 3) |
| $\tau_{\mathrm{snap}}, \tau_{\mathrm{seg}}, \tau_{\mathrm{next}}, \tau_{\mathrm{dedup}}$ | Backward-error tangency snap ($20\ \mathrm{nanometers}$), segment/window ($10^{-6}\ \mathrm{m}$), forward `next` ($3 \cdot 10^{-8}\ \mathrm{m}$), and deduplication ($10^{-5}\ \mathrm{m}$) tolerances |

Orienting $\sigma = 0$ at the northward equatorial crossing puts $\alpha_0 \in [-\tfrac{\pi}{2}, \tfrac{\pi}{2}]$ ($\cos\alpha_0 \ge 0$), covering both eastward ($\sin\alpha_0 > 0$) and westward ($\sin\alpha_0 < 0$) geodesics uniformly. On $\mathcal{E}(a, f)$ ($f < 1$ for all geometric theorems; $\lvert f \rvert \le 0.01$ in the order-6 solver), the parallel circle radius satisfies across oblate, spherical, and prolate bodies:

$$
R_\parallel(\phi) = \frac{a \cos\phi}{\sqrt{1 - e^2 \sin^2\phi}} = a \cos\beta
\tag{1}
$$

where $\tan\beta = (1 - f)\tan\phi$. Along any smooth curve parameterized by arc length $s$ with clockwise azimuth $\alpha$ from true North, the isometric latitude $\psi(\phi)$ satisfies $d\psi/d\phi = M(\phi)/R_\parallel(\phi)$, making $(\Lambda, \psi)$ strictly conformal:

$$
\frac{d\psi}{ds} = \frac{\cos\alpha}{R_\parallel(\phi)}, \qquad \frac{d\Lambda}{ds} = \frac{\sin\alpha}{R_\parallel(\phi)}
\tag{2}
$$

Rather than truncating $\psi(\phi)$ via the order-6 conformal series $C_{\chi\phi}$ (whose $O(n^7)$ remainder reaches $\approx 9.5\ \mathrm{nanometers}$ at $\lvert f \rvert = 0.01$ and amplifies to $33\text{--}36\ \mathrm{nanometers}$ along shallow $7^\circ$ crossings), `dromic` evaluates $\psi(\phi)$ in exact closed form from quadrant-exact $(\sin\phi, \cos\phi)$:

$$
\psi(\phi) = \operatorname{asinh}\!\left(\frac{\sin\phi}{\cos\phi}\right) +
\begin{cases}
-e \operatorname{atanh}(e\sin\phi), & f > 0\ (e = \sqrt{e^2}) \\
0, & f = 0 \\
+\tilde{e} \arctan(\tilde{e}\sin\phi), & f < 0\ (\tilde{e} = \sqrt{-e^2})
\end{cases}
\tag{3}
$$

Tracking the geodesic's **unwrapped** longitude $\Lambda_g(\sigma_{12}) \in \mathbb{R}$ continuously in Karney's auxiliary-sphere arc $\sigma_{12}$ removes all $\pm 180^\circ$ branch cuts. Every intersection on sheet $k \in \mathbb{Z}$ is a zero of the uniformly non-singular Mercator sheet residual:

$$
F_k(\sigma_{12}) = \cos\alpha_r\bigl(\Lambda_g(\sigma_{12}) - \lambda_{r,0} - 2\pi k\bigr) - \sin\alpha_r\bigl(\psi_g(\sigma_{12}) - \psi_{r,0}\bigr) = 0
\tag{4}
$$

---

## 2. Main Analytical Results

Every geometric result (Theorems 1, 2, 4 and Proposition 3) holds for arbitrary oblate, spherical, and prolate ellipsoids, that is for all $f < 1$. The constants of Theorem 5, Theorem 6(c), and Theorem 8 are stated for moderate planetary flattenings $\lvert f \rvert \le 0.01$. A proof assistant has verified the central parts of Theorems 1, 2, and 6, Proposition 7, and the error bounds of Theorem 8. [`paper/formal`](https://github.com/that-github-user/dromic/tree/main/paper/formal) contains the proofs and describes what they cover.

### Result 1 — Theorem 1: Clairaut Critical-Point Partitioning

For any non-meridian, non-equatorial geodesic ($\sin\alpha_0 \neq 0$, $\cos\alpha_0 > 0$, eastward or westward) and any loxodrome azimuth $\alpha_r$ on sheet $k \in \mathbb{Z}$, differentiating Eq. (4) via Eq. (2) gives $dF_k/ds_g = \sin(\alpha_g - \alpha_r)/R_\parallel(\phi_g)$, whence:

$$
\frac{dF_k}{d\sigma} = \frac{\sqrt{1 - e^2\cos^2\beta}}{\cos^2\beta}\bigl(\sin\alpha_0\cos\alpha_r - \cos\alpha_0\sin\alpha_r\cos\sigma\bigr)
\tag{5}
$$

Because the prefactor is strictly positive everywhere ($\cos\beta \ge \lvert\sin\alpha_0\rvert > 0$), the stationary points of $F_k$ are **independent of both flattening $f$ and sheet index $k$** (for $\sin\alpha_r \neq 0$):

$$
\frac{dF_k}{d\sigma} = 0 \iff \cos\sigma = q \equiv \tan\alpha_0 \cot\alpha_r
\tag{6}
$$

- If $\lvert q \rvert \ge 1$ (or $\sin\alpha_r = 0$), $F_k$ is monotone on $\mathbb{R}$ and admits at most one root per sheet $k$.
- If $\lvert q \rvert < 1$, partitioning $[\sigma_{\mathrm{lo}}, \sigma_{\mathrm{hi}}]$ at $\mathcal{C} = \{2\pi m \pm \theta_c - \sigma_1 : m \in \mathbb{Z}\} \cap (\sigma_{\mathrm{lo}}, \sigma_{\mathrm{hi}})$ — evaluating $\theta_c = \operatorname{atan2}(\sqrt{(1-q)(1+q)}, q)$ via Dekker error-free product transformation near $q = \pm 1$ (Remark 1, preserving full precision down to $1 - \lvert q \rvert \sim 10^{-15}$) — yields strictly monotone subintervals where every simple root is uniquely bracketed and every multiplicity-2 tangency lies at a critical point. Because the sheet shift $-2\pi k\cos\alpha_r$ is independent of $\sigma_{12}$, sheet-0 values $F_0(\sigma_j)$ are computed once and reused across all sheets $k$.

### Result 2 — Theorem 2: Sharp Three-Crossing Bound for Shortest Segments

From the classical ellipsoidal azimuth rates $d\alpha_g/ds_g = \sin\phi\sin\alpha_g / R_\parallel(\phi)$ and $d\alpha_g/d\Lambda_g = \sin\phi$ (Sjöberg 2002, eq. 18c), differentiating $d\psi_g/d\Lambda_g = \cot\alpha_g$ yields the flattening-independent Mercator concavity identity:

$$
\frac{d^2\psi_g}{d\Lambda_g^2} = -\frac{\sin\phi}{\sin^2\alpha_g}
\tag{7}
$$

For any non-collinear shortest geodesic segment ($\sigma_{12} \le \pi$, $\lvert\Delta\Lambda_g\rvert \le \pi$) and shortest loxodrome segment ($\lvert\Delta\Lambda_r\rvert \le \pi$), their longitude arcs $A, B \subset \mathbb{S}^1$ satisfy either $A \cup B \neq \mathbb{S}^1$ (lifting $A \cap B$ to a single compact interval on one Mercator sheet with at most one interior equatorial inflection, whence Rolle's theorem limits roots to **at most 3**, or **at most 2** within a single hemisphere) or $A \cup B = \mathbb{S}^1$ (complementary semicircles intersecting only at their **2** boundary meridians). At an equatorial node $\Lambda_0$, $g'''(\Lambda_0) = -\cos\alpha_0/[(1 - e^2)\sin^3\alpha_0] < 0$, proving sharpness of the 3-crossing bound on **every** ellipsoid $\mathcal{E}(a, f)$ with $f < 1$.

![WGS84 trajectories on an orthographic globe and unwrapped Mercator plane showing 3-root S-curve inflection, 2-root northern arch, and 0-root disjoint parallel](assets/paper_fig1_multi_root_geometry.svg)

*Figure 1: WGS84 trajectories on (a) an orthographic globe and (b) the unwrapped Mercator plane $(\Lambda, \psi)$, illustrating the 3-root trans-equatorial S-curve inflection (Theorem 2), the 2-root northern arch intersecting parallel $36^\circ\mathrm{N}$, and the 0-root disjoint parallel $55^\circ\mathrm{N}$.*

### Result 3 — Proposition 3: Local Multiplicity-2 Tangency & Multiplicity-3 Inflection Conditioning

1. **(a) Multiplicity-2 tangency ($\phi^* \neq 0, \lvert q \rvert < 1$):** The relative surface curvature is minus the loxodrome's geodesic curvature, $\kappa_{\mathrm{rel}} = -\kappa_g(\gamma_r) = \sin\phi^*\sin\alpha_r / R_\parallel(\phi^*) \neq 0$. Displacing $\gamma_r$ into the concave side by normal clearance $\delta > 0$ splits the double root by $\Delta s = 2\sqrt{2\delta/\lvert\kappa_{\mathrm{rel}}\rvert} + O(\delta)$ at grazing angle $\theta = \sqrt{2\delta\lvert\kappa_{\mathrm{rel}}\rvert} + O(\delta)$, inducing tangential sensitivity $\delta s_{\mathrm{tang}} \approx \delta_{\mathrm{eval}}/\sqrt{2\delta\lvert\kappa_{\mathrm{rel}}\rvert} \propto \delta^{-1/2}$ ($\propto \Delta\phi^{-1/2}$). At exact tangency ($\delta = 0$), IEEE 754 `binary64` input rounding ($\sim 0.04\text{--}0.5\ \mathrm{nanometers}$) either creates a sub-nanometer miss or splits the problem into two real roots separated by $O((a\,\varepsilon_m)^{1/2}) \approx 3\text{--}15\ \mathrm{cm}$ on Earth.
2. **(b) Multiplicity-3 equatorial inflection ($\phi^* = 0, q = \pm 1$):** At $\alpha_r = \alpha_0$, $y_\perp'''(0) = \sin\alpha_0\cos\alpha_0 / [a^2(1 - e^2)] \neq 0$. Rotating $\alpha_r = \alpha_0 + \eta$ ($\eta > 0$) creates three crossings at $s = 0$ and $s_\pm = \pm a\sqrt{6(1 - e^2)\eta/(\sin\alpha_0\cos\alpha_0)}$, with cubic S-wave extrema $\lvert y_\perp(s_c)\rvert = \tfrac{2}{3}\eta\lvert s_c\rvert$ at $s_c = \pm s_+/\sqrt{3}$. At exact $\eta = 0$, orthogonal noise $\delta_{\mathrm{eval}}$ shifts roots cubically by $(6\delta_{\mathrm{eval}}/\lvert y_\perp'''(0)\rvert)^{1/3}$: **`36–79 m` on Earth-scale endpoints** ($\delta_{\mathrm{eval}} \in [0.1, 1]\ \mathrm{nanometers}$, where $\lvert y_\perp(s_c)\rvert \le 0.27\ \mathrm{nanometers}$ drops below curve noise for $\eta \le 10^{-11}\ \mathrm{rad}$), falling to **`1.7–2.9 m` only for near-origin inputs** where $\delta_{\mathrm{eval}} \sim 10^{-14}\ \mathrm{m}$.
3. **Backward-error tangency snap band ($\tau_{\mathrm{snap}} = 20\ \mathrm{nanometers}$):** At a critical point $\sigma_c \in \mathcal{C}$ where $K$ does not reach the nearest integer $k$, Algorithm 1 accepts a tangent crossing if and only if $d_\perp(\sigma_c) = \lvert F_k(\sigma_c)\rvert R_\parallel(\phi_g(\sigma_c)) \le 20\ \mathrm{nanometers}$, guaranteeing backward error $\le 20\ \mathrm{nanometers}$ and zero false positives on misses wider than $20\ \mathrm{nanometers}$.

![Multiplicity-2 tangency bifurcation surface error vs transverse offset for parallel vertex tangency and oblique Clairaut tangency](assets/paper_fig2_tangency_bifurcation.svg)

*Figure 2: Multiplicity-2 tangency bifurcation (Proposition 3(a)) for (a) parallel vertex tangency ($55^\circ\mathrm{N}$) and (b) oblique Clairaut tangency ($\alpha_{r,\mathrm{deg}} = 45^\circ$). The proposed solver holds the orthogonal curve gap at `0.19–2.26 nanometers` while recovering `2 / 2` roots along the $\Delta\phi^{-1/2}$ conditioning envelope (`2.68 mm` parallel, `0.88 mm` oblique at $10^{-12\,\circ}$). Five-start damped Newton stalls into `3–5` unconverged points below $10^{-9\,\circ}$ (up to `8.0 mm`), whereas 64-bin Grid+Golden+Brent recovers `2 / 2` roots across all positive offsets.*

### Result 4 — Theorem 4: Polar Dichotomy

1. **(a) Exact meridian accumulation ($\sin\alpha_0 = 0$):** By the finite-length property of loxodromes, an oblique loxodrome ($\sin\alpha_r \neq 0, \cos\alpha_r \neq 0$) reaches either pole $P_\pm = (\pm\tfrac{\pi}{2}, \cdot)$ in finite arc length $\lvert s_r(P_\pm)\rvert = \lvert m(\pm\tfrac{\pi}{2}) - m(\phi_{r,0})\rvert/\lvert\cos\alpha_r\rvert \le [m(\tfrac{\pi}{2}) + \lvert m(\phi_{r,0})\rvert]/\lvert\cos\alpha_r\rvert$, intersecting a polar meridian countably infinitely many times within finite arc length, whereas any compact polar-free meridian segment ($\max\lvert\phi\rvert < \tfrac{\pi}{2}$) meets $\gamma_r$ only finitely often. In bounded over-pole enumeration (`geodesic_rhumb_intersections_within`), the solver partitions the window chronologically at every pole passage into half-meridian sub-arcs down to the $\tau_{\mathrm{dedup}} = 10\ \mu\mathrm{m}$ polar deduplication cutoff (verified down to **`20 µm`** from either pole, including the pole itself); in unbounded mode, crossings with $\lvert\psi_k\rvert > 40$ (within `0.79 nanometers` of $\pm 90^\circ$) snap directly to $(\pm 90^\circ, \lambda_m)$ with exact finite arc lengths.
2. **(b) Near-polar uniform finiteness ($\sin\alpha_0 \neq 0$):** Every non-meridian geodesic obeys $\lvert\beta\rvert \le \tfrac{\pi}{2} - \lvert\alpha_0\rvert < \tfrac{\pi}{2}$ and $\lvert\psi_g(\sigma)\rvert \le \psi(\phi_{\max}) < \infty$ uniformly on $\mathbb{R}$, where $\tan\phi_{\max} = (1 - f)^{-1}\lvert\cot\alpha_0\rvert$, ensuring finitely many intersections on every compact arc interval and uniform conditioning via Eq. (3).

![Earth-scale near-polar position error vs polar clearance and worst-case error by regime separating near-polar curve gap from exact-meridian position error](assets/paper_fig3_near_polar_accuracy.svg)

*Figure 3: Earth-scale near-polar conditioning (Theorem 4; $30^\circ\mathrm{N}$ geodesics, $45^\circ\mathrm{N}$ loxodromes, hitting `110–135 µm` from the North Pole at $\delta_{\mathrm{deg}} = 10^{-9\,\circ}$). (a) Maximum surface position error across all four loxodrome families vs. polar clearance $\delta_{\mathrm{deg}} = 90^\circ - \phi_{\max,\mathrm{deg}}$, at most `0.76 nanometers`. (b) Worst-case error by regime across all `168 / 168` evaluations, separated by the dashed divider into **near-polar orthogonal curve gap** (at most `6.66 nanometers`) above and **exact-meridian position error** (at most `1.79 nanometers`) below.*

### Result 5 — Theorem 5: Global Existence and a Stopping Bound

A search within one revolution of the geodesic, from $\sigma_{12} = -\pi$ to $\pi$, can miss the global minimizer of $J = \lvert s_g \rvert + \lvert s_r \rvert$. It does so in `270` of `5,837` test cases in which the loxodrome starts slightly beyond half a revolution (Experiment 1B). For any **non-meridian, non-equatorial geodesic ($\sin\alpha_0 \neq 0, \cos\alpha_0 > 0$) paired with any non-parallel loxodrome ($\cos\alpha_r \neq 0$)** on $\mathcal{E}(a, f)$ with $\lvert f \rvert \le 0.01$ *(exact meridians, equatorial geodesics, and parallels are solved by closed-form analytical handlers)*, two full revolutions $[-2\pi, 2\pi]$ contain at least one intersection by the intermediate value theorem. Once any candidate with cost $J_{\mathrm{best}}$ is found, every strictly better crossing satisfies:

$$
\lvert s_g(\sigma) \rvert < J_{\mathrm{best}} - s_{r,\min}, \qquad s_{r,\min} \equiv \max\!\left(0,\; \frac{m(\lvert\phi_{r,0}\rvert) - m(\phi_{\max})}{\lvert\cos\alpha_r\rvert}\right)
\tag{8}
$$

A search that proceeds from $\sigma_{12} = 0$ in both directions may therefore stop on each side as soon as $\lvert s_g \rvert \ge J_{\mathrm{best}} - s_{r,\min}$. It then has found the global minimizer of $J$ over all $\mathbb{R} \times \mathbb{Z}$.

### Result 6 — Theorem 6: The First-Integer Rule

A tightly wound loxodrome has $\Theta(\cot\epsilon)$ candidate sheets, and a search that visits them one by one has this cost even if it starts at the entry sheet. No such search is necessary. The loxodrome arc length $s_r = (m(\phi_g(\sigma)) - m(\phi_{r,0}))/\cos\alpha_r$ is the same on every sheet, so $J$ is a function of the position $\sigma$ on the geodesic alone, and the crossings are the points at which the sheet coordinate $K(\sigma) = F_0(\sigma)/(2\pi\cos\alpha_r)$ is an integer.

Let $\mathcal{D}$ be the set of all arcs with $\sigma_{12} = 0$, with $\phi_g(\sigma) = \phi_{r,0}$, or with $\lvert\cos\sigma\rvert = \lvert q \rvert$ (if $\lvert q \rvert < 1$). Then for every non-parallel loxodrome and $f < 1$:

1. **Both $K$ and $J$ are strictly monotone between consecutive points of $\mathcal{D}$**, because $dJ/ds_g = \pm 1 \pm \cos\alpha_g/\cos\alpha_r$ can vanish only where $\lvert\cot\alpha_g\rvert = \lvert\cot\alpha_r\rvert$, which reads $\lvert\cos\sigma\rvert = \lvert q \rvert$.
2. **Each piece $[\sigma_a, \sigma_b]$ with $J(\sigma_a) \le J(\sigma_b)$ has a single candidate sheet**, the first integer after $K(\sigma_a)$ in the direction of $K(\sigma_b)$:

$$
k_{\mathrm{first}} =
\begin{cases}
\lceil K(\sigma_a) \rceil, & K(\sigma_b) > K(\sigma_a) \\
\lfloor K(\sigma_a) \rfloor, & K(\sigma_b) < K(\sigma_a)
\end{cases}
\tag{9}
$$

3. **The number of pieces is bounded for all loxodromes at once.** For $\lvert f \rvert \le 0.01$ the closest crossing satisfies $J \le s_{r,\min} + 6.3\,\pi a$, and at most $44$ pieces can contain it.

The rule needs no scan, no margin, and no switch between loosely and tightly wound loxodromes.

![Time per pair with the first-integer rule for wrap counts up to 8.46 million vs time for the enumeration of all crossings in the search window, and verified batch throughput up to 100,000 pairs](assets/paper_fig4_spiral_and_throughput.svg)

*Figure 4: (a) Time per pair for the closest crossing on tightly wound spirals with the first-integer rule (Rust: `0.3–0.5 µs` for all bearings from $\epsilon_{\mathrm{deg}} = 1^\circ$ to $10^{-7\,\circ}$) and time for the enumeration of all crossings in the search window (`2,412,717` crossings and `260 ms` at $\epsilon_{\mathrm{deg}} = 10^{-5\,\circ}$); (b) verified batch throughput across $N = 1 \dots 100{,}000$ pairs on 32 threads for global random segments (`0.545%` hits, **`151.63 M/s`**), overlapping segments (`50.25%` hits, **`42.62 M/s`**), unbounded lines (`100%` hits, **`30.89 M/s`**), the interpreted Python loop (`10,600/s`), and PROJ + 64-bin Brent (`5,940/s`).*

### Result 7 — Proposition 7 & Theorem 8: Crossings from Fixed Samples

Theorem 6 leaves equations $K(\sigma) = k$ with known integers $k$, each on a piece where $K$ is strictly monotone. No bracket is iterated. The arc $v_*$ of the crossing from the vertex is the quotient of two sums over 16 points in a window of the geodesic that contains the crossing:

$$
v_* \approx \left.\sum_{j=1}^{16} \frac{w_j\,v_j}{Y_j - Y_*} \right/ \sum_{j=1}^{16} \frac{w_j}{Y_j - Y_*},
\qquad w_j = (-1)^j\sin\theta_j, \quad \theta_j = \frac{(2j - 1)\pi}{32}
\tag{10}
$$

- **The points are known in advance.** They are Chebyshev points in $x = \tanh\frac{z - z_0}{2}$, where $\tan\frac{v}{2} = \tan\frac{\lvert\alpha_0\rvert}{2}\sinh z$ and $z_0$ is the center of a window of length at most $0.45$ in $z$. This coordinate keeps all singular points away from the window, also for geodesics that pass a pole at a distance of micrometers. An enumeration uses fixed windows, whose samples serve all crossings. For single crossings the window is centered at the critical point if there is one nearby, so that no sample is close to it.
- **The function $Y$ separates the crossings.** Let $G(\sigma) = 2\pi(K(\sigma) - K_{\mathrm{node}})$. For $\lvert\tan\alpha_r\rvert \le T_0 = \frac{2}{\pi}\operatorname{atanh}(\sin\lvert\alpha_0\rvert)$ we take $Y = G$. Otherwise $Y = \xi$ is the root of $\frac{1}{3}\xi^3 - \zeta\xi = G$, where $\zeta$ is chosen such that the cubic polynomial has the same critical values as $G$. The root is explicit, it increases through all three crossings, and it passes smoothly through tangencies and through the triple contact at the equator.
- **The value $Y_*$ is known in advance**, because $G = 2\pi(k - K_{\mathrm{node}})$ on sheet $k$.

Proposition 7 is a finite form of the residue theorem and bounds the error of such a quotient. With it, Theorem 8 states that **for $\lvert f \rvert \le 0.01$ the error of Eq. (10) is less than $10^{-16}$ rad for every geodesic that is neither a meridian nor the equator, every loxodrome that is not a parallel, and each of their crossings, tangencies included**. For $\lvert f \rvert \le 1/290$, which includes all reference ellipsoids in current use for the Earth, the bound is `2.5e-17 rad`, which corresponds to `0.16 nanometers`. The proof uses that $Y$ is real only at real points, which the companion theory paper establishes. By the maximum principle such a function comes close to $Y_*$ only in the vicinity of the crossing, and this bounds the error for all pairs of curves at once. A proof assistant has verified both bounds. The largest error in `165,600` tests in 40-digit arithmetic was `1.8e-19 rad` ([`paper/sample_error.py`](https://github.com/that-github-user/dromic/blob/main/paper/sample_error.py)).

A crossing thus takes 16 evaluations of the geodesic and two sums. No derivative, starting value, or stopping rule is involved.

### Result 8 — Theorem 9: A Step That Certifies Itself

The 16 points need not be different. If the samples merge at one place $z_0$, the two sums become residues, and the quotient turns into $z_0 + h_{S-2}/h_{S-1}$ with the Taylor coefficients $h_n$ of $1/(G - G_*)$ at $z_0$. Such quotients go back to König (1884), and their simplest case $S = 2$ is Newton's step. An iteration repeats the step until the result no longer changes. The compiled solver takes **one step with $S = 7$ and knows its error before it takes it**:

- **One evaluation.** The start $z_0$ comes from the same quotient, with five samples that merge at each end of the piece, where the curves are known in closed form. The geodesic is evaluated at $z_0$ only, and recurrences give the Taylor coefficients.
- **Two checks.** If $\lvert G_* - G(z_0)\rvert \le 0.0014\,\lvert G'(z_0)\rvert$ and $512\,\lvert G_* - G(z_0)\rvert \le \lvert G(z_0) - G_{\mathrm{end}}\rvert$, where $G_{\mathrm{end}}$ are the critical values at the ends of the piece, the error of the arc is less than `9e-18 rad`, or `0.06 nanometers` on the Earth. This holds for every geodesic, every loxodrome, and every ellipsoid with $\lvert f\rvert \le 0.01$. A proof assistant has verified the whole theorem.
- **A fallback.** If a check fails, which happened for `8` of `335,325` crossings in our lists, the 16 samples of Eq. (10) take over. The NumPy version uses them throughout.

In the same solver, this step is `1.4–1.7` times as fast as Newton's method and `1.4–2.1` times as fast as 16 samples. The median and the 99% quantile of its position error are the smallest on all five lists of the test. For `5,464` further crossings at angles between `1e-5` and `0.1` rad, the medians of its errors across the curves are `0.20–0.22 nanometers`, against `0.24–0.26 nanometers` with Newton's method ([`paper/newton_steps.py`](https://github.com/that-github-user/dromic/blob/main/paper/newton_steps.py)).

### Eight Pairs at Once

The first-integer rule and Theorem 9 need the same operations for every pair of curves, so the compiled solver assigns one pair to each lane of a vector register (eight with AVX-512, four with AVX2). It computes the constants of all geodesics, then the first integers on all pieces with lower bounds of $J$, and then the crossings for the candidate with the smallest bound and for all others whose bound is below the best $J$ found so far. An iterative solver with a stopping test would have to wait for the slowest pair in each register. Meridians, parallels, contacts, segments with a shared end point, and the few crossings that fail a check of Theorem 9 go to the scalar version of the solver, which uses Eq. (10). A single query runs through the same operations in one lane, so batches and single queries agree to the last bit.

### One Evaluation per Crossing

*This section describes a single-precision front end added on top of the proved solver of the manuscript. All numbers in Section 3 belong to the proved solver of the manuscript, which now treats the pairs that fail the checks below. A follow-up manuscript, "Crossings of a Geodesic and a Loxodrome from One Evaluation in Double Precision" ([**DOI `10.5281/zenodo.25778655`**](https://doi.org/10.5281/zenodo.25778655) · [**Download PDF**](https://that-github-user.github.io/dromic/paper/one_evaluation.pdf) · [`paper/one_evaluation.tex`](https://github.com/that-github-user/dromic/blob/main/paper/one_evaluation.tex)), contains the theorems, their proofs, and the experiments.*

On ellipsoids like the Earth, WGS84 included, the search needs only a few correct digits, and one evaluation of both curves supplies all others:

- **Two candidates.** Among all crossings that the geodesic reaches within half a revolution, only two can be the closest: the first one that the loxodrome reaches in each of its two directions. Their latitudes are next to the latitude of its start, one above and one below. This follows from the triangle inequality, because the geodesic is a shortest path up to half a revolution (Theorem 14 of the [derivation](derivation.md), Section 6.3.11).
- **Search in single precision.** The pieces of Theorem 6, their first integers, and the place of the crossing are computed in `binary32`, where a vector register holds twice as many pairs. One revolution of the geodesic has at most eight pieces, and half a revolution to each side of the start is sufficient. Theorem 22 names the only two exceptions, and the solver recognizes both. The next crossing lies on one of three pieces (Theorem 13).
- **One evaluation in double precision.** Let $E$ be the distance of the geodesic from the loxodrome on the Mercator map, and let $c_j$ be the Taylor coefficients of $1/E$ at the place $\sigma_0$ from single precision. The crossing is $\sigma_0 + c_2/c_3$ with an error of at most $\delta^4/\rho^3$ (Theorem 11), where $\delta \approx 10^{-6}$ rad is the size of the step and $\rho \approx 0.1$. This error is about $10^{-5}$ nanometers. The latitude, the longitude, and both lengths come from the same evaluation.
- **Checks.** A result counts only if the place from single precision certainly belongs to the chosen crossing (Theorem 17), if the step is small enough for a proved error below 0.02 nanometers (Theorem 21), if no other crossing comes within the rounding errors of single precision, and if neither exception of Theorem 22 is near. Theorem 16 says how much closer a crossing can be that these errors hide, and Theorem 18 shows that no closer crossing is missed (Theorem 23 for the next one). About 0.7 % of random pairs fail a check, and the solver described above takes over.
- **Proved rounding errors.** A program that computes with intervals covers all lines and proves the bounds of the rounding errors in single precision that these checks use ([`paper/margin_bound.py`](https://github.com/that-github-user/dromic/blob/main/paper/margin_bound.py)). The same holds for the test that excludes pairs of segments.
- **Loxodromes close to a parallel.** They wind around the Earth up to billions of times, and single precision cannot count the turns. Within `0.115` degrees of a parallel the solver therefore measures everything from the vertex of the geodesic, where the equation of the crossing has small terms and a closed inverse on the sphere (Theorem 15). Four candidates are left, or a single one if the loxodrome starts north of the geodesic, and Theorem 19 shows when one of them is the closest crossing. The time does not depend on the number of turns. Parallels themselves are treated in the same way, also for the next crossing.
- **Segments.** In batches of pairs of segments single precision excludes most pairs that do not cross. It uses that the image of a geodesic on the unit sphere stays close to a great circle (66 m for 1,000 km, with proof in Section 6.2 of the derivation), and a similar bound for a loxodrome. For the other pairs of a geodesic and a loxodrome, one evaluation decides (Theorem 20). For segments of the same kind the results do not change.

The results have the same bits for all instruction sets, for single calls and batches, and for any number of threads.

| Time per pair | AVX-512: `v0.9.0` | before | now | AVX2: `v0.9.0` | before | now |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Closest crossing**, random lines | `10,513` | `325` | **`73`** | `11,025` | `513` | **`116`** |
| … geodesic near a pole | `45,802` | `475` | **`238`** | `44,842` | `769` | **`354`** |
| … tightly wound loxodrome | `107,158` | `744` | **`237`** | `103,322` | `934` | **`328`** |
| … loxodrome within 0.003 degrees of a parallel | `124,606` | `755` | **`94`** | `139,111` | `936` | **`157`** |
| … parallel | `4,906` | `783` | **`101`** | `5,232` | `901` | **`145`** |
| … random lines, one single pair | `10,572` | `1,681` | **`755`** | `10,969` | `1,602` | **`760`** |
| **Next crossing**, random lines | `4,963` | `223` | **`53`** | `4,796` | `288` | **`80`** |
| … parallel | `2,997` | `541` | **`54`** | `2,997` | `630` | **`71`** |
| … random lines, one single pair | `5,022` | `1,081` | **`668`** | `5,286` | `1,035` | **`669`** |
| **Local segments** | `2,320` | `194` | **`30`** | `2,286` | `231` | **`39`** |
| **Distant segments** | `1,714` | `43` | **`8.1`** | `1,801` | `42` | **`10`** |
| Local segments, two geodesics | `4,114` | `78` | **`32`** | `4,232` | `118` | **`44`** |
| Distant segments, two geodesics | `4,444` | `82` | **`6.0`** | `4,151` | `122` | **`8.5`** |
| Local segments, two rhumb lines | `1,344` | `22` | **`11`** | `1,394` | `30` | **`15`** |
| Distant segments, two rhumb lines | `1,372` | `11` | **`3.1`** | `1,403` | `12` | **`3.8`** |

*(Nanoseconds per pair for batches of `65,536` pairs on one core of an Intel Xeon at 2.10 GHz, best of several runs ([`paper/one_evaluation.py`](https://github.com/that-github-user/dromic/blob/main/paper/one_evaluation.py)). "Before" is the proved solver of the manuscript with all its improvements. The geodesics near a pole start within 1 degree of a meridian, and the tightly wound loxodromes keep within 1 degree of a parallel, half of them within 0.003 degrees. The next crossings are counted from places between -10,000 and 30,000 km along the geodesic. Local segments have a length of up to about 1,400 km, and 23 % of these pairs cross. The rows for one single pair contain the call from Python. Distant segments lie anywhere on the Earth and span up to 35 degrees.)*

Errors on WGS84 in nanometers, against a solution in quadruple precision from the same inputs (median / 99 %). The follow-up manuscript uses other random pairs, so its values differ slightly:

| | Position, before | now | $s_g$, before | now | $s_r$, before | now |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Closest crossing, random lines | `0.60` / `3.6` | `0.50` / `2.7` | `0.71` / `4.2` | `0.45` / `2.8` | `0.57` / `6.7` | `0.38` / `4.1` |
| … geodesic near a pole | `45,802` | `475` | **`238`** | `44,842` | `769` | **`354`** |
| … loxodrome starts within a degree of a pole | `1.1` / `15` | `0.81` / `10` | `1.3` / `15` | `0.84` / `10` | `1.4` / `70` | `0.85` / `42` |
| … loxodrome is a parallel | | | `1.0` / `5.7` | `0.39` / `2.2` | `0.99` / `7.3` | `0.36` / `2.4` |
| Next crossing, random lines | `0.63` / `3.8` | `0.51` / `2.7` | `1.3` / `7.4` | `0.89` / `4.2` | `0.72` / `32` | `0.47` / `20` |
| … loxodrome is a parallel | | | `2.0` / `11` | `0.80` / `4.1` | `1.1` / `7.1` | `0.51` / `3.3` |
| Local segments | `0.49` / `2.2` | `0.42` / `2.0` | `0.17` / `2.2` | `0.14` / `1.8` | `0.19` / `2.1` | `0.15` / `1.8` |
| Segments of several thousand km | `0.50` / `1.6` | `0.53` / `1.8` | `0.27` / `1.2` | `0.26` / `1.1` | `0.32` / `1.4` | `0.32` / `1.5` |

Some lines gain less or nothing, because the solver above computes their crossings: geodesics that follow a meridian or the equator or pass a pole within a few meters, loxodromes that nearly touch the geodesic, and next crossings of loxodromes within about 0.005 degrees of a parallel. The solver above also computes 12 % of the closest crossings for bearings between 0.115 and 1 degree from a parallel.

### Derivatives of a Crossing

A crossing has no closed form, but its derivatives have one in terms of the crossing. Let $\theta = \alpha_r - \alpha_g$ be the angle at the crossing, and let $\mathbf{t}_g$ and $\mathbf{t}_r$ be the unit vectors along both curves there. If small changes of the given numbers move the curves across themselves by $w_g$ and $w_r$ to the right, the crossing moves by $(w_g\,\mathbf{t}_r - w_r\,\mathbf{t}_g)/\sin\theta$. The reduced length and the scale of the geodesic give $w_g$, and lengths in the Mercator plane give $w_r$ ([derivation](derivation.md), Section 6.3.10, with proof). PyTorch tensors obtain their gradients in this way.

### Key Numerical Safeguards in Algorithm 1

- **Differences without cancellation:** near a tangency the solver replaces $\xi_j - \xi_*$ by the divided difference of the cubic polynomial, $1/(\xi_j - \xi_*) = [\frac{1}{3}(\xi_j^2 + \xi_j\xi_* + \xi_*^2) - \zeta]/(G_j - G_*)$, and measures $G_j$ and $G_*$ from the same nearby reference point (vertex, node, or critical point).
- **Compensated sheet arithmetic (Remark 2):** whole turns are removed first with Dekker's error-free product, $(p_{\mathrm{hi}}, p_{\mathrm{lo}}) = \operatorname{ErrorFreeProd}(m - 2k, \pi_{\mathrm{hi}})$, before any other term of $\Delta\Lambda_k$ is added. Plain `binary64` $2\pi k$ would shift the longitude by `1.24 mm` at $k^* = -846{,}355$ and by `12.42 mm` at $k^* = -8{,}463{,}548$. The compensated form leaves at most `2.31 ULP` in $s_r$.
- **$\ell_2$-optimal polar arc-length branch switch and residual test:** signed $s_r$ comes from the latitude branch $R_q\mu_{12}/\cos\alpha_r$ whenever $\bar{R} \ge 2 R_\parallel(\phi_2)\sin^2\alpha_r$ (else from the divided-difference branch $\bar{R}\Delta\Lambda_k/\sin\alpha_r$), which eliminates near-polar noise amplification even on shallow spirals. Every crossing is then checked once against the closed-form equation of the loxodrome, $\lvert\cos\alpha_r\Delta\Lambda_k - \sin\alpha_r\psi_{12}\rvert R_\parallel(\phi_2) \le \max(10^{-6}\ \mathrm{m}, 10^{-13} J)$.
- **Exact boundaries for `next` / `within`:** the first sheet follows from $K$ at $\sigma_{\mathrm{eff}} = \max(\mathrm{lo}, \sigma(s_{\min} - \tau))$, moved only by a bound of its rounding error. This avoids pre-window sheets down to $\epsilon_{\mathrm{deg}} = 10^{-13\,\circ}$ (`1.27e7` crossings/m).
- **Early rejection of segments:** longitude is monotone along both curves, so segments with disjoint longitude ranges have no crossing and need no further computation. The test uses a margin of $0.06^\circ$ and is left out near the poles. If the geodesic passes no vertex between its end points, the latitude ranges are compared as well.
- **Shared end points of segments:** an end point that both segments share exactly is recorded first, and its computed copy is recognized by its sheet and by the piece between two critical points on which it lies. Rounding thus cannot remove such a crossing or report it twice, however shallow the angle is.
- **Prolate ($f < 0$) inverse radicand clamp:** clamping $\max((\cos\alpha_1\cos\beta_1)^2 + (\Delta\beta)^2, 0)$ eliminates domain errors and `NaN` returns on 1-ULP latitude pairs at $f = -0.01$ (and automatically rescues upstream PROJ C `NaN` edge cases when the optional `pyproj` backend is active).

### Geodesics Given by Their End Points

A finite segment is given by two points, so the azimuth and the length of its geodesic come first. This is the inverse problem of geodesy. Vincenty (1975) solves it by a fixed-point iteration and Karney (2013) by Newton's method. On the ellipsoids of the Earth `dromic` solves it with one geodesic, or two next to the antipode, **without iteration and for all pairs of points**. The unknown is the difference $\omega$ of the longitudes on the auxiliary sphere, and the equation is

$$
\lambda(\omega) = \omega - e^2\sin\lvert\alpha_0\rvert\int\frac{d\sigma}{1 + \sqrt{1 - e^2\cos^2\beta}} = \lambda_{12},
\tag{11}
$$

where the integral extends over the arc between the two points and $\sin\lvert\alpha_0\rvert$ is an elementary function of $\omega$.

- **One geodesic for the length.** The first terms of the expansion of $\omega - \lambda_{12}$ in powers of $e^2$ give an approximation $\omega_0$ in closed form. The geodesic for $\omega_0$ misses the given longitude only by $\delta = \lambda_{12} - \lambda(\omega_0) = O(e^6)$. By the first variation of the arc length, the length then changes by $a\,\delta\sin\lvert\alpha_0\rvert$ plus a small term with $\delta^2$, so the equation is not solved for the length at all.
- **The same geodesic for the azimuth.** The slope of $\lambda(\omega)$ has a closed form, the reduced length of the geodesic divided by $a\sin\sigma_{12}$. A step with this slope, and a small correction for the curvature of $\lambda$, leads from $\omega_0$ to the solution.
- **Two geodesics next to the antipode.** If the arc is longer than about $159^\circ$ and the second point lies near the antipode of the first one, a small change of $\lambda_{12}$ can turn the geodesic by a large angle. The solver then starts at the solution of the astroid's equation of degree four and takes two such steps.
- **Proved error bound.** For $0 < f \le 1/290$ and all pairs of points, the geodesic passes the second point at a distance of less than `0.02 nanometers` in exact arithmetic, and the error of its length is less than `0.07 nanometers`. The companion theory paper contains the proof, and [`paper/inverse_bound.py`](https://github.com/that-github-user/dromic/blob/main/paper/inverse_bound.py) proves its inequalities in ball arithmetic. Experiment 6 measures the rounding errors.
- **Proved bound with all rounding errors.** On WGS84 every distance that the Rust engine returns is correct to `8.5 nanometers` and has a relative error below $2.5 \times 10^{-15}$, for all pairs of points. The proof evaluates the source code of the solver with intervals instead of numbers ([`paper/rounding_bound.py`](https://github.com/that-github-user/dromic/blob/main/paper/rounding_bound.py), [derivation](derivation.md), Section 5.4). Section 4 of [Accuracy & Benchmarks](accuracy.md) compares the bound with measured errors.

All functions of the NumPy and Rust engines that need the geodesic between two points use these formulas ([derivation](derivation.md), Section 5.4). For all other flattenings the solver uses Karney's method, whose Newton steps are then the only iteration in a segment query. Lines given by a point and an azimuth need neither.

---

## 3. Experimental Validation Summary

Validated via (1) an independent `pyproj.Geod` (**PROJ's C port of GeographicLib**) + standalone Brent + **unconditional partition-free** enumerator (`paper/differential_test.py`) and (2) an independent 84-digit composite 32-point Gauss–Legendre ODE oracle with expanding-horizon search (`paper/high_precision_oracle.py`; GL32 vs. GL64 $1.2 \times 10^{-76}\ \mathrm{m}$ and $0.0\ \mathrm{rad}$; raw Decimal vs. 60-digit rhumb oracle $7.91 \times 10^{-30}\ \mathrm{m}$ meridional arc / $4.33 \times 10^{-59}\ \mathrm{rad}$ $\psi$; $3.57\ \mathrm{nanometers}$ vs. `pyproj.Geod`) on Python `3.12.16`, `dromic 1.0.0`, Windows 11, 24-core computer (Intel Core i9-14900KF). Across all differential, partition-free, optimality, adversarial, held-out ODE, polar, and spiral suites (**`264,760` tests across 6 ellipsoids**), both Rust and pure-Python backends record **`0` failures**. A third reference, the enumeration in `paper/enumeration_test.py`, uses none of the theorems and shares no code with `dromic`. It confirms the number and the places of all crossings in **`1,216,218` random pairs**.

### Experiment 1A & 1B: Independent Differential, Unconditional Partition-Free, `next`/`within` & Adversarial Suites

| Suite | Check Scope | Ellipsoid | Pairs / Cases | Key Metric / Histogram | Failures |
| :--- | :--- | :--- | ---: | :--- | :---: |
| **1A: Unbounded random** | Residual | WGS84 | `100,000` | `12.08` (geod) / `12.84` (rhumb) nanometers | **0** |
| **1A: Segment random** | Residual + bounds | WGS84 | `100,000` | `0.545%` hits; `3.23 nanometers` (geod) | **0** |
| **1A: Unbounded random** | Residual | Sphere / $\pm 0.01$ | `30,000` | `8.48–11.08` / `10.07–12.84 nanometers` | **0** |
| **1A: Partition-free seg (rand)** | Count + pos (512-bin) | WGS84 | `5,000` | `{0: 4,133, 1: 861, 2: 6, 3: 0}`; `44.37 nanometers` | **0 mismatch** |
| **1A: Partition-free seg (multi)** | Count + pos (512-bin) | WGS84 | `2,000` | `{0: 534, 1: 680, 2: 640, 3: 146}`; `1085.2 nanometers` | **0 mismatch** |
| **1A: Deep $3\pi$ unb enum** | Global $J$ | WGS84 | `4,843` | `0.79 µm` max $J$ excess | **0 subopt / 0 empty** |
| **1A: Random `next`** | Enum + parity | WGS84 | `5,000` | `2,000` enum; `17.40 / 9.92 nanometers` | **0 fail / 0 parity** |
| **1A: Random `within`** | Count + parity (uncond.) | WGS84 | `2,500` | `2,786` hits (`182` polar-32k) | **0 mismatch / 0 parity** |
| **1B: Window-edge targeted** | Global $J$ | WGS84 / $\pm 0.01$ | `5,837` | `0.96 µm` max $J$ excess | **0 missed / 0 empty** |
| **1B: Near-polar `within`/`next`** | Polar roots | WGS84 | `2,700` | `14,098` polar hits ($\ge 6.33\ \mathrm{cm}$); `5,123` checked | **0 dropped / 0 parity** |
| **1B: Near-polar shallow rhumbs** | Polar roots | WGS84 | `4,000` | $\lvert\cos\alpha_r\rvert \in [10^{-4}, 10^{-2}]$; `3,271` lines / `3,095,317` roots | **0 dropped / 0 parity** |
| **1B: Exact meridian `within`** | Over-pole ($> 20\ \mu\mathrm{m}$) | WGS84 | `500` | `250` gen + `250` shallow; `52,594` hits | **0 miss / 0 spur / 0 par** |
| **1B: Tight-spiral `next`/`within`** | Skips + Brent | WGS84 | `1,013` | $\epsilon_{\mathrm{deg}} \in [10^{-13}, 10^{-1}]^\circ$; `995` Brent; `0.8–2.1 µs` | **0 skip / 0 fail / 0 par** |
| **1B: Exact meridian unb** | Global $J$ | WGS84 | `500` | Incl. `0.14-nanometer` polar opt; `0.65 µm` exc | **0 Rust / 0 NumPy** |
| **1B: Prolate tight spirals** | Residual | Prolate $-0.01$ | `500` | $\epsilon_{\mathrm{deg}} \in [10^{-7}, 2]^\circ$ | **0 exc / 0 `NaN` / 0 fail** |
| **1B: Triple-root ($q \to 1$)** | Near-orig / Earth | WGS84 / Sphere | `21` | `3/3` to $10^{-13}$ (`0.6 km`), $10^{-10}$ (`3,185.5 km`) | Prop. 3(b) |
| **1B: Endpoints / near-merid** | Exact / res | WGS84 | `19` | `5/5` ep/collinear; `14/14` $\le 1.06\ \mathrm{nanometers}$ | **0** |

### Experiment 1C: Held-Out 84-Digit ODE Across 6 Ellipsoids (`98 / 98`, `0` Partition-Free Mismatches)

| Ellipsoid | Backend | Root Counts | Seg Max Gap | Seg Max Pos | Unb Max Gap | Unb Max Pos ($0.5^\circ$ cross) | Min Seg Angle |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **WGS84** ($1/298.26$) | Rust | **14 / 14** | `4.34 nanometers` | `19.66 nanometers` | `3.97 nanometers` | `6.63 nanometers` | `7.00°` |
| **WGS84** ($1/298.26$) | NumPy | **14 / 14** | `5.02 nanometers` | `13.12 nanometers` | `2.78 nanometers` | `66.28 nanometers` | `7.00°` |
| **GRS80** ($1/298.26$) | NumPy | **14 / 14** | `4.40 nanometers` | `21.13 nanometers` | `1.19 nanometers` | `42.96 nanometers` | `7.00°` |
| **Mars** ($1/169.89$) | NumPy | **14 / 14** | `1.30 nanometers` | `3.27 nanometers` | `1.37 nanometers` | `7.44 nanometers` | `7.02°` |
| **Sphere** ($f = 0$) | NumPy | **14 / 14** | `2.06 nanometers` | `8.50 nanometers` | `3.15 nanometers` | `1.59 nanometers` | `6.96°` |
| **Oblate** ($+0.01$) | NumPy | **14 / 14** | `3.31 nanometers` | `14.43 nanometers` | `4.94 nanometers` | `16.96 nanometers` | `7.06°` |
| **Prolate** ($-0.01$) | NumPy | **14 / 14** | `3.78 nanometers` | `17.53 nanometers` | `4.50 nanometers` | `32.37 nanometers` | `6.34°` |

*(Normal-angle unbounded crossings and all spherical cases agree with the 84-digit ODE oracle within `0.3–3.3 nanometers`. The largest unbounded tangential errors, `6.6–66.3 nanometers`, occur on the non-spherical ellipsoids for the $0.5^\circ$ grazing window-edge crossing at $s_g = 21{,}109.5\ \mathrm{km}$, where $1/\sin 0.5^\circ \approx 115\times$ amplifies sub-nanometer orthogonal noise.)*

### Experiment 2: Multiplicity-2 Tangency vs. Fair Baselines (Matched `20-nanometer` Tolerance)

- **Positive offsets (`13 / 13` in both parallel and oblique $45^\circ$ sweeps):** `dromic` Rust and NumPy recover `2 / 2` roots with orthogonal gap `0.32–2.53 nanometers` and tangential position error `2.68 mm` (parallel) / `4.19 mm` (oblique) at $\Delta\phi_{\mathrm{deg}} = 10^{-12\,\circ}$. Fair 5-start damped Newton (asymmetric seeds, matched `20-nanometer` gap tolerance and deduplication) finds both roots down to $10^{-9\,\circ}$ and stalls below, returning `3–5` unconverged roots (up to `4.1 mm` error). The 64-bin Grid+Golden+Brent baseline also recovers `2 / 2` roots across all `13 / 13` positive offsets with comparable conditioning-limited position error.
- **Exact tangency ($\Delta\phi = 0$) & fine snap-band sweep (`+111` to `-111 nanometers`):** All offsets `>= +5 nanometers` return `2` roots (`<= 1.46 nanometers` gap), `[-15, 0] nanometers` snap `1` hit (`0.29, 5.03, 15.32 nanometers` gap), and misses `<= -25 nanometers` return `0` roots. At oblique $\Delta\phi = 0$, `binary64` rounding of the input splits the curves into 2 roots `4.27 cm` apart with a clearance of only `0.04 nanometers`, which is below the rounding error of the residual. There both versions return one tangent hit (gaps of 0.32 and 0.61 nanometers), which strictly satisfies the `20-nanometer` backward-error guarantee.
- **Random contacts:** `10,000` oblique loxodromes and `10,000` parallels next to random contacts on WGS84 overlap with the geodesic by up to `1 mm` or miss it by up to `40 nanometers`. In 45-digit arithmetic, all crossings lie within `5.3 nanometers` (Rust) or `4.4 nanometers` (Python) of both curves. One contact takes the place of two crossings, or the reverse, only for overlaps or misses of up to `3.4 nanometers`, and the limit of `20 nanometers` is exact to `1.8 nanometers` ([`paper/contact_gap.py`](https://github.com/that-github-user/dromic/blob/main/paper/contact_gap.py)).

### Experiment 3: Earth-Scale Near-Polar Conditioning (`168 / 168` Pass, `0` Anomalies)

- **Earth-scale near-polar sweep ($30^\circ\mathrm{N}$ geodesic origin, $45^\circ\mathrm{N}$ rhumb origin, $s_g = 6{,}597\text{--}6{,}687\ \mathrm{km}$, $s_r$ up to $14{,}713\ \mathrm{km}$, all 4 rhumb regimes genuinely hitting `110–135 µm` from the North Pole):** max orthogonal curve gap **`4.80 nanometers`** (`3.49` oblique $35^\circ$, `4.80` oblique $70^\circ$, `2.37` parallel, `3.21` meridian). The surface position error is at most **`0.83 nanometers`** (`0.76` oblique $35^\circ$, `0.83` oblique $70^\circ$, `0.03` parallel, `0.71` meridian) and does not grow toward the pole.
- **Exact meridian geodesic segments (including over-the-pole traversals):** max surface position error **`0.91 nanometers`** (WGS84), **`1.39 nanometers`** (Oblate $+0.01$), **`1.79 nanometers`** (Prolate $-0.01$).

### Experiment 4: Tightly Wound Spirals (`14 / 14` Optimal)

| $\epsilon_{\mathrm{deg}}$ | Optimal $k^*$ | Signed $s_r$ (km) | $s_r$ Error (ULP) | Perp Gap | Rust (First Integer) | Crossings in the Window | Their Enumeration |
| :---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `1e0` | `-1` | `4.287e+04` | `0.64` | `0.37 nanometers` | `0.35 µs` | `12` | `4.80 µs` |
| `1e-1` | `-9` | `3.406e+05` | `0.13` | `0.00 nanometers` | `0.53 µs` | `221` | `25.7 µs` |
| `1e-2` | `-85` | `3.155e+06` | `0.23` | `0.09 nanometers` | `0.53 µs` | `1,958` | `197 µs` |
| `1e-3` | `-847` | `3.136e+07` | `1.62` | `0.14 nanometers` | `0.53 µs` | `28,214` | `2.78 ms` |
| `1e-4` | `-8,464` | `3.133e+08` | `0.49` | `0.22 nanometers` | `0.53 µs` | `216,811` | `23.0 ms` |
| `1e-5` | `-84,636` | `3.133e+09` | `0.21` | `0.02 nanometers` | `0.53 µs` | `2,412,717` | `260 ms` |
| `1e-6` | `-846,355` | `3.133e+10` | `1.31` | `0.11 nanometers` | `0.34 µs` | | |
| `1e-7` | `-8,463,548` | `3.133e+11` | `0.77` | `0.43 nanometers` | `0.34 µs` | | |

*(The enumeration visits all crossings with $\lvert s_g \rvert \le J_{\mathrm{best}} - s_{r,\min}$ with the same compiled code and thus checks the first-integer rule completely. Rust needs `0.3–0.5 µs` per pair for all bearings and NumPy `195–250 µs`. Across all `14 / 14` cases and both backends, the perpendicular error stays $\le 1.04\ \mathrm{nanometers}$. For `80,000` pairs on four ellipsoids the solver examined `9.1` pieces on average and at most `26`.)*

### Experiment 5: Verified Batch Throughput Scaling (24-core computer (Intel Core i9-14900KF))

| Workload (`N = 100,000`) | Hit Fraction | Rust 1T | Rust MT (32 threads) | MT / 1T | Python 1T Loop | Rust 1T vs. Py 1T |
| :--- | :---: | ---: | ---: | :---: | ---: | :---: |
| **Unbounded lines** | `100.0%` | `33.22 ms` (`3.01 M/s`) | **`3.24 ms` (`30.89 M/s`)** | `10.3x` | `16,304 ms` | `491x` |
| **Overlapping segments** | `50.25%` | `20.72 ms` (`4.83 M/s`) | **`2.35 ms` (`42.62 M/s`)** | `8.8x` | `9,393 ms` | `453x` |
| **Global random segments** | `0.545%` | `2.86 ms` (`35.00 M/s`) | **`0.66 ms` (`151.63 M/s`)** | `4.3x` | `640 ms` | `224x` |

*(The scan with `pyproj.Geod` + 64-bin Brent, which runs in a Python loop, takes `168 µs/pair` = `5,940 pairs/s` on `50.25%`-hit segments. Results are `0-ULP` identical between `1T` and `MT`.)*

Time per pair of segments for geodesics of different lengths (`100,000` pairs, one core). Beyond the flattening 1/290 the solver computes the geodesic between two points by Karney's method, so the last two columns compare both methods:

| Median length of the geodesic | Hits | WGS84 | $f = 1/291$, explicit steps | $f = 1/289$, Karney's method |
| :--- | :---: | ---: | ---: | ---: |
| 3,900 km | `50%` | **`0.20 µs`** | `0.21 µs` | `0.25 µs` |
| 40 km | `50%` | **`0.20 µs`** | `0.20 µs` | `0.23 µs` |
| 400 m | `50%` | **`0.20 µs`** | `0.20 µs` | `0.96 µs` |
| 4.0 m | `50%` | **`0.24 µs`** | `0.24 µs` | `0.96 µs` |
| nearly antipodal | `49%` | **`0.23 µs`** | `0.24 µs` | `1.46 µs` |

### Experiment 6: True Errors on WGS84 (`16,500` Crossings)

| Query | Crossings | Position (median / 99 %) | $s_g$ | $s_r$ |
| :--- | ---: | ---: | ---: | ---: |
| Closest crossing (`geodesic_rhumb_intersect`) | `2,000` | `0.61` / `3.25` | `0.73` / `3.95` | `0.57` / `6.80` |
| … geodesic near a pole | `2,000` | `0.44` / `1.51` | `0.56` / `2.72` | `0.39` / `3.14` |
| … loxodrome within 1° of a parallel | `2,000` | `0.68` / `5.4e3` | `0.79` / `5.4e3` | `0.83` / `5.9e7` |
| Next crossing (`geodesic_rhumb_intersect_next`) | `2,000` | `0.64` / `3.54` | `1.35` / `7.10` | `0.74` / `35.9` |
| All crossings in a window (`geodesic_rhumb_intersections_within`) | `2,000` | `1.03` / `8.07` | `1.14` / `7.75` | `1.51` / `108.6` |
| Segments up to 1,000 km (`geodesic_rhumb_segment_intersect`) | `2,000` | `0.47` / `1.77` | `0.16` / `1.65` | `0.18` / `1.63` |
| Segments up to 10 km | `2,000` | `0.47` / `1.86` | `0.14` / `1.65` | `0.17` / `1.64` |
| Segments up to 100 m | `2,000` | `0.45` / `1.81` | `0.14` / `1.88` | `0.17` / `1.62` |
| Segments, geodesic nearly antipodal | `500` | `0.47` / `3.49` | `0.34` / `3.54` | `0.20` / `3.58` |

*(Errors of the compiled solver in nanometers against crossings that were computed again from the same `binary64` inputs in 45-digit arithmetic, [`paper/wgs84_accuracy.py`](https://github.com/that-github-user/dromic/blob/main/paper/wgs84_accuracy.py). After rounding to `binary64`, the exact position has a median error of `0.36 nanometers`. On tightly wound loxodromes the largest errors are much greater, because the curves can meet at a very small angle and because $s_r$ contains the error of the latitude multiplied by $1/\lvert\cos\alpha_r\rvert$.)*

The computed geodesic between two points alone, followed in 45-digit arithmetic from the first point, has the following largest distances from the exact one in nanometers (median / 99 % / largest, for `dromic` and for the C version of GeographicLib, [`paper/inverse_accuracy.py`](https://github.com/that-github-user/dromic/blob/main/paper/inverse_accuracy.py)). For nearly antipodal points a small displacement at the second point moves the middle of the geodesic by about 100 times as much:

| Points (`1,000` pairs each) | Explicit steps (`dromic`) | Karney's method (GeographicLib) |
| :--- | ---: | ---: |
| Anywhere on the Earth | `0.90` / `3.2` / `3.7` | `1.1` / `4.3` / `8.8` |
| 1,000 km apart | `0.18` / `0.50` / `0.66` | `0.39` / `1.5` / `1.9` |
| 100 km apart | `0.019` / `0.051` / `0.059` | `0.37` / `1.7` / `2.1` |
| 10 km apart | `1.6e-3` / `5.3e-3` / `6.4e-3` | `0.34` / `1.5` / `1.7` |
| 100 m apart | `1.9e-5` / `5.5e-5` / `6.3e-5` | `0.37` / `1.7` / `2.4` |
| 1 m apart | `1.7e-7` / `5.3e-7` / `6.1e-7` | `0.34` / `1.6` / `2.3` |
| Nearly antipodal | `1.3` / `3.5` / `4.1` | `6.3` / `96` / `189` |

The derivatives of crossings were tested in the same way ([`paper/crossing_slopes_accuracy.py`](https://github.com/that-github-user/dromic/blob/main/paper/crossing_slopes_accuracy.py)). For `1,000` crossings of each kind, the gradients of the compiled engine have a median relative error of at most `3.8e-16` for lines and `8.0e-16` for segments up to 1,000 km. [Accuracy & Benchmarks](accuracy.md) contains the complete table.

---

## 4. Software Interface Correspondence (Python & Rust)

All five mathematical query modes are exposed identically across core pure-Python/NumPy `dromic`, direct `METH_FASTCALL` scalars in `dromic.rust`, and the standalone `#![no_std]` + `libm`-compatible [`dromic-core`](https://crates.io/crates/dromic-core) crate (`dromic_core::geometry`):

| Query Regime | Public Python API (`dromic` + `_scalar`) | Direct `dromic.rust` Scalar | `dromic-core::geometry` (Rust, WGS84 & `_ellipsoid`) | Conventions & Tolerances |
| :--- | :--- | :--- | :--- | :--- |
| **Unbounded closest ($\min J$)** | `geodesic_rhumb_intersect`<br>`geodesic_rhumb_intersect_scalar` | `geodesic_rhumb_intersect_scalar` | `geodesic_rhumb_intersect[_ellipsoid]_{scalar,batch}` | Minimizes $\lvert s_g\rvert + \lvert s_r\rvert$; collinear $\to$ `NaN` |
| **Segment closest crossing** | `geodesic_rhumb_segment_intersect`<br>`geodesic_rhumb_segment_intersect_scalar` | `geodesic_rhumb_segment_intersect_scalar` | `geodesic_rhumb_segment_intersect[_ellipsoid]_{scalar,batch}` | $\tau_{\mathrm{seg}} = 10^{-6}\ \mathrm{m}$; $\tau_{\mathrm{snap}} = 20\ \mathrm{nanometers}$ |
| **Segment all crossings ($0\text{--}3$)** | `geodesic_rhumb_segment_intersections` | `geodesic_rhumb_segment_intersections_scalar` | `geodesic_rhumb_segment_intersections[_ellipsoid]_scalar` | Sorted by ascending $s_g$; collinear $\to$ empty |
| **Forward next ($s_g \ge s_{\min}$)** | `geodesic_rhumb_intersect_next`<br>`geodesic_rhumb_intersect_next_scalar` | `geodesic_rhumb_intersect_next_scalar` | `geodesic_rhumb_intersect_next[_ellipsoid]_{scalar,batch}` | $\tau_{\mathrm{next}} = 3 \cdot 10^{-8}\ \mathrm{m}$; same time for all bearings |
| **Bounded enumeration** | `geodesic_rhumb_intersections_within` | `geodesic_rhumb_intersections_within_scalar` | `geodesic_rhumb_intersections_within[_ellipsoid]_{into,scalar}` | $[s_{g,\min}, s_{g,\max}]$, optional $s_{r,\max}$, `max_hits = 1,024`; $20\ \mu\mathrm{m}$ verified polar cutoff |

---

## 5. Reproducibility and Citation

Every table and vector figure can be reproduced verbatim from a clean checkout:

```bash
pip install "dromic[rust]" pyproj mpmath python-flint torch
python paper/enumeration_test.py    # completeness against an enumeration without the theorems
python paper/differential_test.py   # full differential & adversarial suites alone
python paper/run_experiments.py --rounds 4  # regenerates paper/results.json
bash paper/formal/check.sh RATTLE   # machine check of the proofs, see paper/formal/README.md
python paper/inverse_bound.py       # proof of the bound for the geodesic between two points
python paper/rounding_bound.py      # proof of the bound with all rounding errors, needs a Rust compiler
python paper/margin_bound.py        # proof of the margins of single precision for crossings, needs a Rust compiler
python paper/theorem_tests.py       # numerical tests of the theorems behind the decisions, takes a few minutes
python paper/sample_error.py        # error of the quotient in 40-digit arithmetic
python paper/merged_error.py        # error of the single step in 50-digit arithmetic
python paper/newton_steps.py        # the single step against Newton's method, needs a Rust compiler
python paper/cost_bound.py          # number of pieces (Theorem 6)
python paper/wgs84_accuracy.py      # true errors on WGS84 (Experiment 6)
python paper/contact_gap.py         # distance from both curves next to random contacts (Experiment 2)
python paper/inverse_accuracy.py    # true errors of the geodesic between two points (Experiment 6)
python paper/crossing_slopes_accuracy.py  # true errors of the derivatives (Experiment 6)
python paper/gradient_times.py      # times of the derivatives, needs PyTorch
python paper/geographiclib_comparison.py  # needs GeographicLib and compilers for C++ and Rust, see the script
python paper/one_evaluation.py      # one evaluation per crossing against the solver of the manuscript, needs a Rust compiler
python paper/generate_tables.py     # tables and measured numbers of the manuscript
python paper/generate_figures.py    # regenerates PDFs and synchronized SVGs in docs/assets/
python paper/generate_docs.py       # measured numbers of the README and of these pages
```

The times depend on the computer. One command measures all of them again and then writes the tables, the figures, and the numbers of the manuscript and of these pages:

```bash
python -m pip install -e . ./rust/crates/dromic-py pyproj geographiclib mpmath torch
python paper/measure_times.py       # add --geographiclib="-march=native -lGeographicLib" for this library
```

To cite the manuscripts or software:

```bibtex
@misc{dromic2026algorithm,
  author       = {that-github-user},
  title        = {All Crossings of a Geodesic and a Loxodrome on the Ellipsoid, without Iteration},
  month        = dec,
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25741545},
  url          = {https://doi.org/10.5281/zenodo.25741545},
  note         = {Concept DOI 10.5281/zenodo.25254503; reference implementation in dromic v1.0.0 (MIT License)}
}

@misc{dromic2026theory,
  author       = {that-github-user},
  title        = {Crossings of a Loxodrome and a Geodesic: Exact Count, Uniform Approximation, and the Absence of a Closed Form},
  month        = dec,
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25741087},
  url          = {https://doi.org/10.5281/zenodo.25741087}
}

@misc{dromic2026oneeval,
  author       = {that-github-user},
  title        = {Crossings of a Geodesic and a Loxodrome from One Evaluation in Double Precision},
  month        = dec,
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25778655},
  url          = {https://doi.org/10.5281/zenodo.25778655},
  note         = {Reference implementation in dromic v1.1.0 (MIT License)}
}

@misc{dromic2027karney,
  author       = {that-github-user},
  title        = {Geodesic Intersections on an Ellipsoid of Revolution: Proof of a Conjecture of Karney},
  month        = jan,
  year         = {2027},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25857906},
  url          = {https://doi.org/10.5281/zenodo.25857906},
  note         = {Machine-checked in Lean 4; reference implementation in dromic v1.2.0 (MIT License)}
}
```

### Related Documentation

- [Mathematical Derivation & GeographicLib Provenance](derivation.md) — Unified notation, auxiliary-latitude, Karney (2013) geodesic, Karney (2024b) rhumb-polygon, and loxodrome–orthodrome derivations.
- [Conventions & Recipes](conventions.md) — Backend selection, prolate fallback, edge-case contracts, and GeoArrow / Array API recipes.
- [API Reference](api.md) — Signatures for all 91 `dromic` exports including all five `geodesic_rhumb_*` APIs and `dromic.rust`.
- [Accuracy & Benchmark Report](accuracy.md) — Complete 1.2M-pair WGS84, cross-ISA, and loxodrome–orthodrome verification tables.
