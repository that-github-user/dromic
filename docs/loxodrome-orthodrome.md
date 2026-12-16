# Ellipsoidal Loxodrome–Orthodrome Intersections

*Web companion to the standalone research manuscript ([**DOI `10.5281/zenodo.25254504`**](https://doi.org/10.5281/zenodo.25254504) · [**Download PDF**](https://that-github-user.github.io/dromic/paper/loxodrome_orthodrome_intersection.pdf) · [`paper/loxodrome_orthodrome_intersection.tex`](https://github.com/that-github-user/dromic/blob/main/paper/loxodrome_orthodrome_intersection.tex) · [`paper/references.bib`](https://github.com/that-github-user/dromic/blob/main/paper/references.bib); December 15, 2026, `dromic v0.7.0`, validated via an independent `pyproj.Geod` — PROJ's C port of GeographicLib — partition-free enumerator and an 84-digit composite Gauss–Legendre ODE oracle in [`paper/results.json`](https://github.com/that-github-user/dromic/blob/main/paper/results.json)).*

!!! abstract "Summary of Main Results"
    We formulate, prove, and validate a provably complete, globally convergent algorithm for computing intersections between an ellipsoidal geodesic (orthodrome) and a rhumb line (loxodrome) on an oblate, spherical, or prolate ellipsoid of revolution, unifying finite segments (`geodesic_rhumb_segment_intersect`, `geodesic_rhumb_segment_intersections`), unbounded closest crossings under Karney's proximity objective $J = \lvert s_g \rvert + \lvert s_r \rvert$ (`geodesic_rhumb_intersect`), forward next-crossing queries (`geodesic_rhumb_intersect_next`), and bounded arc-length enumeration (`geodesic_rhumb_intersections_within`). We establish **six analytical results** (all geometric theorems for $\lvert f \rvert < 1$; quantitative shell/spiral constants and order-6 series for $\lvert f \rvert \le 0.01$, explicitly preserving exact-meridian, equatorial, and parallel exclusions for global optimality). Validated across **6 ellipsoids** (WGS84, GRS80, Mars, Sphere, Oblate $+0.01$, Prolate $-0.01$) against **PROJ's C port of GeographicLib** and an **84-digit composite Gauss–Legendre ODE oracle**, the dual `#![no_std]` Rust (`dromic-core` on [crates.io](https://crates.io/crates/dromic-core)) and pure-Python/NumPy implementation achieves:

    - **Over `264,000` (`264,713`) independent validation tests (`0` failures):** Residual checks on `100,000` WGS84 unbounded pairs ($\le 12.66\ \mathrm{nanometers}$ geodesic / $\le 12.84\ \mathrm{nanometers}$ rhumb), `100,000` WGS84 segments (`0.545%` hit rate, $\le 2.94\ \mathrm{nanometers}$), and `30,000` Sphere / Oblate $+0.01$ / Prolate $-0.01$ pairs ($\le 16.90\ \mathrm{nanometers}$); **`0 / 7,000` unconditional 512-bin partition-free segment root-count mismatches** (`{0: 4,667, 1: 1,541, 2: 646, 3: 146}`); **`0 / 11,180` suboptimal unbounded returns** (`4,843` random $3\pi$ with `0.79 µm` max $J$ excess, `5,837` window-edge with `0.34–0.78 µm`, `500` exact-meridian with `0.65 µm`); **`0` dropped or skipped crossings** across `5,000` random `next`, `2,500` random `within` (`2,786` hits), `2,700` near-polar `within`/`next` (`14,098` polar hits down to `6.33 cm`, `5,123` roots checked), `4,000` near-polar shallow-rhumb (`3,271` non-saturated lines / `3,095,317` independent roots checked), `500` exact-meridian over-pole `within` cases (`52,594` crossings verified down to **`20 µm`** from either pole, `0` missed / `0` spurious), and `1,013` tight-spiral `next`/`within` cases down to $\epsilon_{\mathrm{deg}} = 10^{-13\,\circ}$ ($O(1)$ latency `2.6–6.9 µs` Rust / `109–340 µs` Python); and **`0 / 500` exceptions, `NaN`s, or failures** on prolate ($f = -0.01$) tight spirals.
    - **Equatorial triple-root & 84-digit ODE validation:** Near-origin ($0.5\text{--}0.64\ \mathrm{km}$) `3 / 3` triple-root recovery down to $\eta = 10^{-13}\ \mathrm{rad}$ (`14.01 m` span; single root within `1.72–2.88 m` at $\eta = 0$) versus Earth-scale ($3{,}185.5\ \mathrm{km}$) `3 / 3` recovery down to $\eta = 10^{-10}\ \mathrm{rad}$ (`441.1 m` span, matching Proposition 3(b)'s `36–79 m` cubic noise floor below $\eta = 10^{-11}\ \mathrm{rad}$), plus **`98 / 98` held-out 84-digit ODE counts** across 6 ellipsoids ($\le 5.92\ \mathrm{nanometers}$ segment gap, $\le 11.75\ \mathrm{nanometers}$ unbounded gap).
    - **Multiplicity-2 tangency & `20-nanometer` backward-error snap band:** `2 / 2` root recovery across `13 / 13` positive offsets down to $\Delta\phi_{\mathrm{deg}} = 10^{-12\,\circ}$ (`111 nanometers` clearance) with orthogonal gap `0.10–2.06 nanometers` and tangential position error `0.71 mm` (parallel) / `1.82 mm` (oblique) tracking the $\Delta\phi^{-1/2}$ ($\delta^{-1/2}$) conditioning law, plus a sharp `20-nanometer` backward-error snap transition (`>= +5 nanometers -> 2 roots`, `[-15, 0] nanometers -> 1 snapped hit`, `<= -25 nanometers -> 0 roots`).
    - **Earth-scale near-polar sweep (`168 / 168` pass, `0` anomalies):** Geodesics from $30^\circ\mathrm{N}$ ($s_g \approx 6{,}597\text{--}6{,}687\ \mathrm{km}$) and all four rhumb families (including oblique $35^\circ$ and $70^\circ$ from $45^\circ\mathrm{N}$, $s_r$ up to $14{,}713\ \mathrm{km}$) genuinely intersecting `110–135 µm` from the North Pole stay within **`4.87 nanometers`** orthogonal curve gap; the WGS84 4-family position-error envelope peaks at **`13.19 nanometers`** on oblique $70^\circ$ ($\delta_{\mathrm{deg}} = 10^{-4\,\circ}$, `12.5 m` from the pole) before dropping to **`0.54 nanometers`** at $\delta_{\mathrm{deg}} = 10^{-9\,\circ}$ (meridian at `112 µm`, with oblique $70^\circ$ at **`0.23 nanometers`** and `125 µm`), while exact-meridian segments stay $\le 1.79\ \mathrm{nanometers}$ across WGS84, Oblate $+0.01$, and Prolate $-0.01$.
    - **`14 / 14` globally optimal tightly wound spirals** across 4 geometries up to $k^* = -8{,}463{,}548$ (**`8.46 million` wraps**, $3.133 \times 10^{11}\ \mathrm{km}$, $\le 0.70\ \mathrm{nanometers}$ perpendicular error across both backends, all `14 / 14` flagged `optimal: true`) in **$O(1)$ time** (`90.0 µs` Rust / `3.34 ms` Python at `84,636` wraps — **`252x` faster** than directly timed naive scan and **`1,873x` faster** than directly timed entry-band scan, **100% directly timed with zero extrapolation**).
    - **Verified parallel batch throughput (32-core AMD64):** **`15.69 M/s`** global segments (`0.545%` hits), **`11.04 M/s`** overlapping segments (`50.25%` hits; `1T` Rust is **`121x` faster** and pure-Python `dromic` is **`2.1x` faster** than `pyproj.Geod` + 64-bin Brent at `173.1 µs/pair`), and **`3.09 M/s`** unbounded lines (`100%` hits).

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
# -> 2.79 nanometers

# 2. First segment crossing (supports full NumPy array broadcasting & multi-threading)
lat1, lon1, sg1, sr1 = dromic.geodesic_rhumb_segment_intersect(
    -45.0, -70.0, 45.0, 70.0, -50.0, -70.0, 50.0, 70.0
)
# -> (-40.7447°, -53.9922°), s_geod = 1,387.92 km

# 3. Unbounded globally closest crossing minimizing |s_g| + |s_r|
#    (handles tightly wound spirals in O(1) time via Theorem 6's four-anchor bound)
lat_c, lon_c, sg_c, sr_c = dromic.geodesic_rhumb_intersect(
    0.0, 0.0, 70.0,      # geodesic origin & azimuth (stays within [-20°, +20°])
    25.0, 0.0, 90.001,   # tight rhumb spiral wrapping ~847 times before 20°N
)
# -> (20.0566°, 88.3492°), s_geod = 9,844.1 km, s_rhumb = 31,364,750 km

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
| $q, \theta_c, \mathcal{C}$ | Clairaut ratio $\tan\alpha_0\cot\alpha_r$, critical angle $\arccos(q)$, and interior critical knots |
| $s_g, s_r, J$ | Signed geodesic arc length, signed loxodrome arc length, and proximity objective $\lvert s_g \rvert + \lvert s_r \rvert$ |
| $\epsilon, \delta$ | Bearing clearance $\lvert\tfrac{\pi}{2} - \lvert\alpha_r\rvert\rvert = \arcsin\lvert\cos\alpha_r\rvert$ from due East/West; normal tangency clearance $\delta > 0$ (Prop. 3) or polar clearance $\delta = \tfrac{\pi}{2} - \phi_{\max}$ (Exp. 3) |
| $\tau_{\mathrm{snap}}, \tau_{\mathrm{seg}}, \tau_{\mathrm{next}}, \tau_{\mathrm{dedup}}$ | Backward-error tangency snap ($20\ \mathrm{nanometers}$), segment/window ($10^{-6}\ \mathrm{m}$), forward `next` ($10^{-9}\ \mathrm{m}$), and deduplication ($10^{-5}\ \mathrm{m}$) tolerances |

Orienting $\sigma = 0$ at the northward equatorial crossing puts $\alpha_0 \in [-\tfrac{\pi}{2}, \tfrac{\pi}{2}]$ ($\cos\alpha_0 \ge 0$), covering both eastward ($\sin\alpha_0 > 0$) and westward ($\sin\alpha_0 < 0$) geodesics uniformly. On $\mathcal{E}(a, f)$ ($\lvert f \rvert < 1$ for all geometric theorems; $\lvert f \rvert \le 0.01$ in the order-6 solver), the parallel circle radius satisfies across oblate, spherical, and prolate bodies:

$$
R_\parallel(\phi) = \frac{a \cos\phi}{\sqrt{1 - e^2 \sin^2\phi}} = a \cos\beta
\tag{1}
$$

where $\tan\beta = (1 - f)\tan\phi$. Along any smooth curve parameterized by arc length $s$ with clockwise azimuth $\alpha$ from true North, the isometric latitude $\psi(\phi)$ satisfies $d\psi/d\phi = M(\phi)/R_\parallel(\phi)$, making $(\Lambda, \psi)$ strictly conformal:

$$
\frac{d\psi}{ds} = \frac{\cos\alpha}{R_\parallel(\phi)}, \qquad \frac{d\Lambda}{ds} = \frac{\sin\alpha}{R_\parallel(\phi)}
\tag{2}
$$

Rather than truncating $\psi(\phi)$ via the order-6 conformal series $C_{\chi\phi}$ (whose $O(n^7)$ remainder reaches $\approx 11.3\ \mathrm{nanometers}$ at $\lvert f \rvert = 0.01$ and amplifies to $33\text{--}36\ \mathrm{nanometers}$ along shallow $7^\circ$ crossings), `dromic v0.7.0` evaluates $\psi(\phi)$ in exact closed form from quadrant-exact $(\sin\phi, \cos\phi)$:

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

## 2. Six Main Analytical Results

Every geometric result (Theorems 1, 2, 4 and Proposition 3) holds for arbitrary oblate, spherical, and prolate ellipsoids with $\lvert f \rvert < 1$. Theorems 5 and 6 specialize quantitative shell and spiral bounds to moderate planetary flattenings $\lvert f \rvert \le 0.01$.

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
- If $\lvert q \rvert < 1$, partitioning $[\sigma_{\mathrm{lo}}, \sigma_{\mathrm{hi}}]$ at $\mathcal{C} = \{2\pi m \pm \theta_c - \sigma_1 : m \in \mathbb{Z}\} \cap (\sigma_{\mathrm{lo}}, \sigma_{\mathrm{hi}})$ — evaluating $\theta_c = \operatorname{atan2}(\sqrt{(1-q)(1+q)}, q)$ via Dekker error-free product transformation near $q = \pm 1$ (Remark 1, preserving full precision down to $1 - \lvert q \rvert \sim 10^{-15}$) — yields strictly monotone subintervals where every simple root is uniquely bracketed and every multiplicity-2 tangency lies at a knot. Because the sheet shift $-2\pi k\cos\alpha_r$ is independent of $\sigma_{12}$, sheet-0 values $F_0(\sigma_j)$ are computed once and reused across all sheets $k$.

### Result 2 — Theorem 2: Sharp Three-Crossing Bound for Shortest Segments

From the classical ellipsoidal azimuth rates $d\alpha_g/ds_g = \sin\phi\sin\alpha_g / R_\parallel(\phi)$ and $d\alpha_g/d\Lambda_g = \sin\phi$ (Sjöberg 2002, eq. 18c), differentiating $d\psi_g/d\Lambda_g = \cot\alpha_g$ yields the flattening-independent Mercator concavity identity:

$$
\frac{d^2\psi_g}{d\Lambda_g^2} = -\frac{\sin\phi}{\sin^2\alpha_g}
\tag{7}
$$

For any non-collinear shortest geodesic segment ($\sigma_{12} \le \pi$, $\lvert\Delta\Lambda_g\rvert \le \pi$) and shortest loxodrome segment ($\lvert\Delta\Lambda_r\rvert \le \pi$), their longitude arcs $A, B \subset \mathbb{S}^1$ satisfy either $A \cup B \neq \mathbb{S}^1$ (lifting $A \cap B$ to a single compact interval on one Mercator sheet with at most one interior equatorial inflection, whence Rolle's theorem limits roots to **at most 3**, or **at most 2** within a single hemisphere) or $A \cup B = \mathbb{S}^1$ (complementary semicircles intersecting only at their **2** boundary meridians). At an equatorial node $\Lambda_0$, $g'''(\Lambda_0) = -\cos\alpha_0/[(1 - e^2)\sin^3\alpha_0] < 0$, proving sharpness of the 3-crossing bound on **every** ellipsoid $\mathcal{E}(a, f)$ with $\lvert f \rvert < 1$.

![WGS84 trajectories on an orthographic globe and unwrapped Mercator plane showing 3-root S-curve inflection, 2-root northern arch, and 0-root disjoint parallel](assets/paper_fig1_multi_root_geometry.svg)

*Figure 1: WGS84 trajectories on (a) an orthographic globe and (b) the unwrapped Mercator plane $(\Lambda, \psi)$, illustrating the 3-root trans-equatorial S-curve inflection (Theorem 2), the 2-root northern arch intersecting parallel $36^\circ\mathrm{N}$, and the 0-root disjoint parallel $55^\circ\mathrm{N}$.*

### Result 3 — Proposition 3: Local Multiplicity-2 Tangency & Multiplicity-3 Inflection Conditioning

1. **(a) Multiplicity-2 tangency ($\phi^* \neq 0, \lvert q \rvert < 1$):** The relative surface curvature is minus the loxodrome's geodesic curvature, $\kappa_{\mathrm{rel}} = -\kappa_g(\gamma_r) = \sin\phi^*\sin\alpha_r / R_\parallel(\phi^*) \neq 0$. Displacing $\gamma_r$ into the concave side by normal clearance $\delta > 0$ splits the double root by $\Delta s = 2\sqrt{2\delta/\lvert\kappa_{\mathrm{rel}}\rvert} + O(\delta)$ at grazing angle $\theta = \sqrt{2\delta\lvert\kappa_{\mathrm{rel}}\rvert} + O(\delta)$, inducing tangential sensitivity $\delta s_{\mathrm{tang}} \approx \delta_{\mathrm{eval}}/\sqrt{2\delta\lvert\kappa_{\mathrm{rel}}\rvert} \propto \delta^{-1/2}$ ($\propto \Delta\phi^{-1/2}$). At exact tangency ($\delta = 0$), IEEE 754 `binary64` input rounding ($\sim 0.04\text{--}0.5\ \mathrm{nanometers}$) either creates a sub-nanometer miss or splits the problem into two real roots separated by $O((a\,\varepsilon_m)^{1/2}) \approx 3\text{--}15\ \mathrm{cm}$ on Earth.
2. **(b) Multiplicity-3 equatorial inflection ($\phi^* = 0, q = \pm 1$):** At $\alpha_r = \alpha_0$, $y_\perp'''(0) = \sin\alpha_0\cos\alpha_0 / [a^2(1 - e^2)] \neq 0$. Rotating $\alpha_r = \alpha_0 + \eta$ ($\eta > 0$) creates three crossings at $s = 0$ and $s_\pm = \pm a\sqrt{6(1 - e^2)\eta/(\sin\alpha_0\cos\alpha_0)}$, with cubic S-wave extrema $\lvert y_\perp(s_c)\rvert = \tfrac{2}{3}\eta\lvert s_c\rvert$ at $s_c = \pm s_+/\sqrt{3}$. At exact $\eta = 0$, orthogonal noise $\delta_{\mathrm{eval}}$ shifts roots cubically by $(6\delta_{\mathrm{eval}}/\lvert y_\perp'''(0)\rvert)^{1/3}$: **`36–79 m` on Earth-scale endpoints** ($\delta_{\mathrm{eval}} \in [0.1, 1]\ \mathrm{nanometers}$, where $\lvert y_\perp(s_c)\rvert \le 0.27\ \mathrm{nanometers}$ drops below curve noise for $\eta \le 10^{-11}\ \mathrm{rad}$), falling to **`1.7–2.9 m` only for near-origin inputs** where $\delta_{\mathrm{eval}} \sim 10^{-14}\ \mathrm{m}$.
3. **Backward-error tangency snap band ($\tau_{\mathrm{snap}} = 20\ \mathrm{nanometers}$):** At any same-sign critical knot $\sigma_c \in \mathcal{C}$, Algorithm 1 accepts a tangent crossing if and only if $d_\perp(\sigma_c) = \lvert F_k(\sigma_c)\rvert R_\parallel(\phi_g(\sigma_c)) \le 20\ \mathrm{nanometers}$, guaranteeing backward error $\le 20\ \mathrm{nanometers}$ and zero false positives on misses wider than $20\ \mathrm{nanometers}$.

![Multiplicity-2 tangency bifurcation surface error vs transverse offset for parallel vertex tangency and oblique Clairaut tangency](assets/paper_fig2_tangency_bifurcation.svg)

*Figure 2: Multiplicity-2 tangency bifurcation (Proposition 3(a)) for (a) parallel vertex tangency ($55^\circ\mathrm{N}$) and (b) oblique Clairaut tangency ($\alpha_{r,\mathrm{deg}} = 45^\circ$). The Clairaut-partitioned solver holds orthogonal curve gap at `0.10–2.06 nanometers` while recovering `2 / 2` roots along the $\Delta\phi^{-1/2}$ conditioning envelope (`0.71 mm` parallel, `1.82 mm` oblique at $10^{-12\,\circ}$). Five-start damped Newton stalls into `3–5` unconverged points below $10^{-8\,\circ}$ (up to `4.5–7.5 mm`), whereas 64-bin Grid+Golden+Brent recovers `2 / 2` roots across all positive offsets at `121x` higher runtime than single-threaded Rust (`2.1x` vs. pure Python).*

### Result 4 — Theorem 4: Polar Dichotomy

1. **(a) Exact meridian accumulation ($\sin\alpha_0 = 0$):** By the finite-length property of loxodromes, an oblique loxodrome ($\sin\alpha_r \neq 0, \cos\alpha_r \neq 0$) reaches either pole $P_\pm = (\pm\tfrac{\pi}{2}, \cdot)$ in finite arc length $\lvert s_r(P_\pm)\rvert = \lvert m(\pm\tfrac{\pi}{2}) - m(\phi_{r,0})\rvert/\lvert\cos\alpha_r\rvert \le [m(\tfrac{\pi}{2}) + \lvert m(\phi_{r,0})\rvert]/\lvert\cos\alpha_r\rvert$, intersecting a polar meridian countably infinitely many times within finite arc length, whereas any compact polar-free meridian segment ($\max\lvert\phi\rvert < \tfrac{\pi}{2}$) meets $\gamma_r$ only finitely often. In bounded over-pole enumeration (`geodesic_rhumb_intersections_within`), the solver partitions the window chronologically at every pole passage into half-meridian sub-arcs down to the $\tau_{\mathrm{dedup}} = 10\ \mu\mathrm{m}$ polar deduplication cutoff (verified down to **`20 µm`** from either pole, including the pole itself); in unbounded mode, crossings with $\lvert\psi_k\rvert > 40$ (within `0.79 nanometers` of $\pm 90^\circ$) snap directly to $(\pm 90^\circ, \lambda_m)$ with exact finite arc lengths.
2. **(b) Near-polar uniform finiteness ($\sin\alpha_0 \neq 0$):** Every non-meridian geodesic obeys $\lvert\beta\rvert \le \tfrac{\pi}{2} - \lvert\alpha_0\rvert < \tfrac{\pi}{2}$ and $\lvert\psi_g(\sigma)\rvert \le \psi(\phi_{\max}) < \infty$ uniformly on $\mathbb{R}$, where $\tan\phi_{\max} = (1 - f)^{-1}\lvert\cot\alpha_0\rvert$, ensuring finitely many intersections on every compact arc interval and uniform conditioning via Eq. (3).

![Earth-scale near-polar position error vs polar clearance and worst-case error by regime separating near-polar curve gap from exact-meridian position error](assets/paper_fig3_near_polar_accuracy.svg)

*Figure 3: Earth-scale near-polar conditioning (Theorem 4; $30^\circ\mathrm{N}$ geodesics, $45^\circ\mathrm{N}$ loxodromes, hitting `110–135 µm` from the North Pole at $\delta_{\mathrm{deg}} = 10^{-9\,\circ}$). (a) Maximum surface position error across all four loxodrome families vs. polar clearance $\delta_{\mathrm{deg}} = 90^\circ - \phi_{\max,\mathrm{deg}}$: the WGS84 4-family envelope peaks at `13.19 nanometers` on oblique $70^\circ$ ($\delta_{\mathrm{deg}} = 10^{-4\,\circ}$, `12.5 m` from the pole, transient shallow crossing) before dropping to **`0.54 nanometers`** at $\delta_{\mathrm{deg}} = 10^{-9\,\circ}$ (attained on the meridian at `112 µm`, while oblique $70^\circ$ drops to **`0.23 nanometers`** at `125 µm`); Oblate ($+0.01$) stays $\le 1.79\ \mathrm{nanometers}$ and Prolate ($-0.01$) stays $\le 1.96\ \mathrm{nanometers}$. (b) Worst-case error by regime across all `168 / 168` evaluations, separated by the dashed divider into **near-polar orthogonal curve gap** (`1.73–4.87 nanometers`) above and **exact-meridian position error** (`0.79–1.79 nanometers`) below.*

### Result 5 — Theorem 5: Global Existence and Certified Expanding-Shell Optimality

Fixed single-revolution search windows (such as $[-\pi - 0.15, \pi + 0.15]$) fail on nearly half of shallow window-edge unbounded geometries, missing the global minimizer of $J = \lvert s_g \rvert + \lvert s_r \rvert$ or returning empty. For any **non-meridian, non-equatorial geodesic ($\sin\alpha_0 \neq 0, \cos\alpha_0 > 0$) paired with any non-parallel loxodrome ($\cos\alpha_r \neq 0$)** on $\mathcal{E}(a, f)$ with $\lvert f \rvert \le 0.01$ *(exact meridians, equatorial geodesics, and parallels are excluded from shell expansion and solved by closed-form analytical handlers)*, two full revolutions $[-2\pi, 2\pi]$ unconditionally guarantee at least one intersection by the intermediate value theorem, and once any candidate with cost $J_{\mathrm{best}}$ is found, every strictly better crossing satisfies:

$$
\lvert s_g(\sigma) \rvert < J_{\mathrm{best}} - s_{r,\min}, \qquad s_{r,\min} \equiv \max\!\left(0,\; \frac{m(\lvert\phi_{r,0}\rvert) - m(\phi_{\max})}{\lvert\cos\alpha_r\rvert}\right)
\tag{8}
$$

Starting from $[-\pi, \pi]$ and expanding shells symmetrically by $\pi$ until both sides satisfy $\lvert s_g \rvert \ge J_{\mathrm{best}} - s_{r,\min}$ terminates finitely and certifies the global minimizer of $J$ over all $\mathbb{R} \times \mathbb{Z}$.

### Result 6 — Theorem 6 & Remark 2: Non-Asymptotic $O(1)$ Four-Anchor Sheet Selection and 106-Bit Sheet Arithmetic

For any non-meridian, non-equatorial geodesic ($\sin\alpha_0 \neq 0, \cos\alpha_0 > 0$) and oblique loxodrome ($\sin\alpha_r \neq 0, \cos\alpha_r \neq 0$) on $\lvert f \rvert \le 0.01$, along any Clairaut-monotone subinterval $[\mathrm{lo}, \mathrm{hi}]$, smooth stationary points of $J$ satisfy $\lvert\cos\alpha_g(\sigma_{\mathrm{opt}})\rvert = \sin\epsilon$ ($\lvert\cos\sigma_{\mathrm{opt}}\rvert = \lvert\tan\alpha_0\rvert\tan\epsilon$). Between the nearest geodesic vertex (or separating subinterval endpoint) $\sigma_a$ and $\sigma_{\mathrm{opt}}$, $\lvert\cot\alpha_g(\sigma)\rvert \le 1/\lvert\tan\alpha_r\rvert$ monotonically, canceling $\lvert\tan\alpha_r\rvert$ identically and establishing the **non-asymptotic** bound for **every** $\epsilon \in (0, \tfrac{\pi}{2})$:

$$
\bigl\lvert K(\sigma_{\mathrm{opt}}) - K(\sigma_a) \bigr\rvert \le \frac{\lvert\Lambda_{\mathrm{opt}} - \Lambda_a\rvert}{\pi} < \frac{1 + \lvert f \rvert(1 + \lvert f \rvert/2)}{2} \le 0.505025 \implies \bigl\lvert k^* - \operatorname{round}(K(\sigma_a)) \bigr\rvert \le 2
\tag{9}
$$

Evaluating a constant-size candidate set around four anchor families (same-latitude crossings $\phi_g = \phi_{r,0}$, geodesic vertices $\sigma_v$, geodesic origin $\sigma_{12} = 0$, and subinterval endpoints; implemented with a $\pm 4$ margin, $2\times$ the proven bound, whenever $> 24$ sheets traverse a subinterval) locates the globally optimal sheet $k^*$ in **$O(1)$ time** instead of $\Theta(\cot\epsilon)$. Sequential 106-bit Dekker `ErrorFreeProd` subtraction (Remark 2), $F_k(\sigma) = (F_0(\sigma) - s_{\mathrm{hi}}) - s_{\mathrm{lo}}$ and $\Delta\Lambda_k = ((\Lambda_g - \lambda_{r,0}) - \tau_{\mathrm{lo}} k) - \tau_{\mathrm{hi}} k$, eliminates longitudinal `binary64` drift (`1.24 mm` at $k^* = -846{,}355$, `12.42 mm` at $k^* = -8{,}463{,}548$) down to `0.21–1.69 ULP`.

![Directly timed O(1) four-anchor spiral latency up to 84,636 wraps vs linear scans and verified batch throughput scaling up to 100,000 pairs](assets/paper_fig4_spiral_and_throughput.svg)

*Figure 4: (a) 100% directly timed $O(1)$ four-anchor spiral latency (zero extrapolation) up to `84,636` wraps ($\epsilon_{\mathrm{deg}} = 10^{-5\,\circ}$: compiled `90.0 µs`, Python `3.34 ms`) versus naive $k = 0 \dots k^*$ scanning (`22.68 ms`, **`252x`** slower) and entry-band scanning (`168.57 ms` across `645,780` sheets, **`1,873x`** slower); (b) verified batch throughput across $N = 1 \dots 100{,}000$ pairs for global random segments (`0.545%` hits, **`15.69 M/s`**), overlapping segments (`50.25%` hits, **`11.04 M/s`**), unbounded lines (`100%` hits, **`3.09 M/s`**), interpreted Python 1T (`12.2k/s`), and PROJ + 64-bin Brent (`5.78k/s`).*

### Key Numerical Safeguards in Algorithm 1

- **$\ell_2$-optimal polar arc-length branch switch & fallback:** Evaluates signed $s_r$ via the latitude branch $R_q\mu_{12}/\cos\alpha_r$ whenever $\bar{R} \ge 2 R_\parallel(\phi_2)\sin^2\alpha_r$ (else divided-difference $\bar{R}\Delta\Lambda_k/\sin\alpha_r$), eliminating near-polar noise amplification even on shallow spirals, backed by the 106-bit perpendicular Mercator gate ($d_\perp \le 10^{-6}\ \mathrm{m}$ and $\lvert s_r\cos\alpha_r - m_{12}\rvert \le 10^{-6}\ \mathrm{m}$).
- **Prolate ($f < 0$) inverse radicand clamp:** Clamping $\max((\cos\alpha_1\cos\beta_1)^2 + (\Delta\beta)^2, 0)$ eliminates domain errors and `NaN` returns on 1-ULP latitude pairs at $f = -0.01$ (and automatically rescues upstream PROJ C `NaN` edge cases when the optional `pyproj` backend is active).
- **$O(1)$ exact boundary anchoring for `next` / `within` & multi-wrap polish guard:** Anchoring directly at $\sigma_{\mathrm{eff}} = \max(\mathrm{lo}, \sigma(s_{\min} - \tau))$ avoids pre-window sheet solves down to $\epsilon_{\mathrm{deg}} = 10^{-13\,\circ}$ (`1.27e7` crossings/m); bypassing 2-D tangent-plane polish for $\lvert s_r\rvert > 2 \times 10^7\ \mathrm{m}$ preserves sub-nanometer 106-bit perpendicular accuracy on multi-wrap spirals.

---

## 3. Experimental Validation Summary

Validated via (1) an independent `pyproj.Geod` (**PROJ's C port of GeographicLib**) + standalone Brent + **unconditional partition-free** enumerator (`paper/differential_test.py`) and (2) an independent 84-digit composite 32-point Gauss–Legendre ODE oracle with expanding-horizon search (`paper/high_precision_oracle.py`; GL32 vs. GL64 $1.2 \times 10^{-76}\ \mathrm{m}$ and $0.0\ \mathrm{rad}$; raw Decimal vs. 60-digit rhumb oracle $7.91 \times 10^{-30}\ \mathrm{m}$ meridional arc / $4.33 \times 10^{-59}\ \mathrm{rad}$ $\psi$; $3.57\ \mathrm{nanometers}$ vs. `pyproj.Geod`) on Python `3.12.16`, `dromic 0.7.0`, Windows 11, 32-core AMD64 (`avx2+fma`). Across all differential, partition-free, optimality, adversarial, held-out ODE, polar, and spiral suites (**`264,713` tests — over `264,000` — across 6 ellipsoids**), both Rust and pure-Python backends record **`0` failures**.

### Experiment 1A & 1B: Independent Differential, Unconditional Partition-Free, `next`/`within` & Adversarial Suites

| Suite | Check Scope | Ellipsoid | Pairs / Cases | Key Metric / Histogram | Failures |
| :--- | :--- | :--- | ---: | :--- | :---: |
| **1A: Unbounded random** | Residual | WGS84 | `100,000` | `12.66` (geod) / `12.84` (rhumb) nanometers | **0** |
| **1A: Segment random** | Residual + bounds | WGS84 | `100,000` | `0.545%` hits; `2.94 nanometers` (geod) | **0** |
| **1A: Unbounded random** | Residual | Sphere / $\pm 0.01$ | `30,000` | `6.98–9.98` / `12.82–16.90 nanometers` | **0** |
| **1A: Partition-free seg (rand)** | Count + pos (512-bin) | WGS84 | `5,000` | `{0: 4,133, 1: 861, 2: 6, 3: 0}`; `44.97 nanometers` | **0 mismatch** |
| **1A: Partition-free seg (multi)** | Count + pos (512-bin) | WGS84 | `2,000` | `{0: 534, 1: 680, 2: 640, 3: 146}`; `379.0 nanometers` | **0 mismatch** |
| **1A: Deep $3\pi$ unb enum** | Global $J$ | WGS84 | `4,843` | `0.79 µm` max $J$ excess | **0 subopt / 0 empty** |
| **1A: Random `next`** | Enum + parity | WGS84 | `5,000` | `2,000` enum; `13.08 / 12.37 nanometers` | **0 fail / 0 parity** |
| **1A: Random `within`** | Count + parity (uncond.) | WGS84 | `2,500` | `2,786` hits (`182` polar-32k; `2` coarse miss) | **0 mismatch / 0 parity** |
| **1B: Window-edge targeted** | Global $J$ | WGS84 / $\pm 0.01$ | `5,837` | `0.34–0.78 µm` max $J$ excess | **0 missed / 0 empty** |
| **1B: Near-polar `within`/`next`** | Polar roots | WGS84 | `2,700` | `14,098` polar hits ($\ge 6.33\ \mathrm{cm}$); `5,123` checked | **0 dropped / 0 parity** |
| **1B: Near-polar shallow rhumbs** | Polar roots | WGS84 | `4,000` | $\lvert\cos\alpha_r\rvert \in [10^{-4}, 10^{-2}]$; `3,271` lines / `3.10M` roots | **0 dropped / 0 parity** |
| **1B: Exact meridian `within`** | Over-pole ($> 20\ \mu\mathrm{m}$) | WGS84 | `500` | `250` gen + `250` shallow; `52,594` hits | **0 miss / 0 spur / 0 par** |
| **1B: Tight-spiral `next`/`within`** | $O(1)$ + Brent | WGS84 | `1,013` | $\epsilon_{\mathrm{deg}} \in [10^{-13}, 10^{-1}]^\circ$; `995` Brent; `2.6–6.9 µs` | **0 skip / 0 fail / 0 par** |
| **1B: Exact meridian unb** | Global $J$ | WGS84 | `500` | Incl. `0.14-nanometer` polar opt; `0.65 µm` exc | **0 Rust / 0 NumPy** |
| **1B: Prolate tight spirals** | Residual | Prolate $-0.01$ | `500` | $\epsilon_{\mathrm{deg}} \in [10^{-7}, 2]^\circ$ | **0 exc / 0 `NaN` / 0 fail** |
| **1B: Triple-root ($q \to 1$)** | Near-orig / Earth | WGS84 / Sphere | `21 cases` | `3/3` to $10^{-13}$ (`0.6 km`), $10^{-10}$ (`3,185.5 km`) | Prop. 3(b) |
| **1B: Endpoints / near-merid** | Exact / res | WGS84 | `19 cases` | `5/5` ep/collinear; `14/14` $\le 0.20\ \mathrm{nanometers}$ | **0** |

### Experiment 1C: Held-Out 84-Digit ODE Across 6 Ellipsoids (`98 / 98`, `0` Partition-Free Mismatches)

| Ellipsoid | Backend | Root Counts | Seg Max Gap | Seg Max Pos | Unb Max Gap | Unb Max Pos ($0.5^\circ$ cross) | Min Seg Angle |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **WGS84** ($1/298.26$) | Rust | **14 / 14** | `3.14 nanometers` | `23.14 nanometers` | `4.29 nanometers` | `80.17 nanometers` | `7.00°` |
| **WGS84** ($1/298.26$) | NumPy | **14 / 14** | `2.95 nanometers` | `23.00 nanometers` | `4.29 nanometers` | `71.74 nanometers` | `7.00°` |
| **GRS80** ($1/298.26$) | NumPy | **14 / 14** | `4.47 nanometers` | `24.18 nanometers` | `3.58 nanometers` | `88.54 nanometers` | `7.00°` |
| **Mars** ($1/169.89$) | NumPy | **14 / 14** | `1.92 nanometers` | `3.37 nanometers` | `2.50 nanometers` | `95.36 nanometers` | `7.02°` |
| **Sphere** ($f = 0$) | NumPy | **14 / 14** | `2.54 nanometers` | `17.27 nanometers` | `11.75 nanometers` | `95.59 nanometers` | `6.96°` |
| **Oblate** ($+0.01$) | NumPy | **14 / 14** | `5.18 nanometers` | `13.01 nanometers` | `4.24 nanometers` | `88.02 nanometers` | `7.06°` |
| **Prolate** ($-0.01$) | NumPy | **14 / 14** | `5.92 nanometers` | `6.68 nanometers` | `6.19 nanometers` | `10.02 nanometers` | `6.34°` |

*(Normal-angle unbounded crossings agree with the 84-digit ODE oracle within `0.2–6.9 nanometers`; peak unbounded tangential errors `71.7–95.6 nanometers` occur solely on the $0.5^\circ$ grazing window-edge crossing at $s_g = 21{,}109.5\ \mathrm{km}$, where $1/\sin 0.5^\circ \approx 115\times$ amplifies sub-nanometer orthogonal noise.)*

### Experiment 2: Multiplicity-2 Tangency vs. Fair Baselines (Matched `20-nanometer` Tolerance)

- **Positive offsets (`13 / 13` in both parallel and oblique $45^\circ$ sweeps):** `dromic` Rust and NumPy recover `2 / 2` roots with orthogonal gap `0.10–2.06 nanometers` and tangential position error `0.71 mm` (parallel) / `1.82 mm` (oblique) at $\Delta\phi_{\mathrm{deg}} = 10^{-12\,\circ}$. Fair 5-start damped Newton (asymmetric seeds, matched `20-nanometer` gap tolerance and deduplication) stalls below $10^{-8\,\circ}$, returning `3–5` unconverged roots (`4.5–7.5 mm` error). The 64-bin Grid+Golden+Brent baseline also recovers `2 / 2` roots across all `13 / 13` positive offsets with comparable conditioning-limited position error, at `121x` higher runtime cost than single-threaded Rust (`2.1x` vs. pure-Python `dromic`).
- **Exact tangency ($\Delta\phi = 0$) & fine snap-band sweep (`+111` to `-111 nanometers`):** All offsets `>= +5 nanometers` return `2` roots (`<= 1.01 nanometers` gap), `[-15, 0] nanometers` snap `1` hit (`0.33, 5.06, 15.32 nanometers` gap), and misses `<= -25 nanometers` return `0` roots. At oblique $\Delta\phi = 0$ (where `binary64` rounding splits the curves into 2 roots `4.27 cm` apart), FMA Rust snaps `1` midpoint hit (`0.61 nanometers` gap, `21.35 mm` pos) while non-FMA NumPy brackets both (`0.39 nanometers` gap, `18.14 mm` pos); both strictly satisfy the `20-nanometer` backward-error guarantee.

### Experiment 3: Earth-Scale Near-Polar Conditioning (`168 / 168` Pass, `0` Anomalies)

- **Earth-scale near-polar sweep ($30^\circ\mathrm{N}$ geodesic origin, $45^\circ\mathrm{N}$ rhumb origin, $s_g = 6{,}597\text{--}6{,}687\ \mathrm{km}$, $s_r$ up to $14{,}713\ \mathrm{km}$, all 4 rhumb regimes genuinely hitting `110–135 µm` from the North Pole):** max orthogonal curve gap **`4.87 nanometers`** (`2.78` oblique $35^\circ$, `4.87` oblique $70^\circ$, `1.73` parallel, `2.34` meridian); WGS84 4-family surface position-error envelope peaks at **`13.19 nanometers`** on oblique $70^\circ$ ($\delta_{\mathrm{deg}} = 10^{-4\,\circ}$, `12.5 m` from the pole along a `14,669 km` rhumb crossing) and drops to **`0.54 nanometers`** at $\delta_{\mathrm{deg}} = 10^{-9\,\circ}$ (meridian at `112 µm`, while oblique $70^\circ$ drops to **`0.23 nanometers`** at `125 µm`). Across all other families and ellipsoids, max position error stays $\le 2.14\ \mathrm{nanometers}$ (`2.14` oblique $35^\circ$, `1.09` parallel, `1.79` meridian / Oblate $+0.01$, `1.96` Prolate $-0.01$).
- **Exact meridian geodesic segments (including over-the-pole traversals):** max surface position error **`0.79 nanometers`** (WGS84), **`1.39 nanometers`** (Oblate $+0.01$), **`1.79 nanometers`** (Prolate $-0.01$).

### Experiment 4: Tightly Wound Spirals (`14 / 14` Optimal, 100% Directly Timed)

| $\epsilon_{\mathrm{deg}}$ | Optimal $k^*$ | Signed $s_r$ (km) | $s_r$ Error (ULP) | Perp Gap | Rust $O(1)$ | Naive Scan | Entry-Band Scan |
| :---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `1e0` | `-1` | `4.287e4` | `1.64` | `0.37 nanometers` | `17.4 µs` | `2.0 µs` (`0.1x`) | `2.6 µs` (`0.1x`) |
| `1e-1` | `-9` | `3.406e5` | `1.13` | `0.00 nanometers` | `65.3 µs` | `3.6 µs` (`0.1x`) | `17.1 µs` (`0.3x`) |
| `1e-2` | `-85` | `3.155e6` | `0.23` | `0.31 nanometers` | `51.8 µs` | `23.6 µs` (`0.5x`) | `173.9 µs` (`3.4x`) |
| `1e-3` | `-847` | `3.136e7` | `0.38` | `0.14 nanometers` | `75.5 µs` | `228.1 µs` (`3.0x`) | `1,735 µs` (`23.0x`) |
| `1e-4` | `-8,464` | `3.133e8` | `0.51` | `0.18 nanometers` | `89.2 µs` | `2,227 µs` (`25.0x`) | `17,535 µs` (`197x`) |
| `1e-5` | **`-84,636`** | **`3.133e9`** | **`0.21`** | **`0.41 nanometers`** | **`90.0 µs`** | **`22,675 µs` (`252x`)** | **`168,571 µs` (`1,873x`)** |
| `1e-6` | `-846,355` | `3.133e10` | `1.69` | `0.51 nanometers` | — | *106-bit avoids `1.24 mm` plain-f64 lon drift (`optimal: true`)* | — |
| `1e-7` | `-8,463,548` | `3.133e11` | `0.77` | `0.36 nanometers` | — | *106-bit avoids `12.42 mm` plain-f64 lon drift (`optimal: true`)* | — |

*(Even the pure-Python $O(1)$ implementation at `3.34 ms` outperforms both compiled linear scans at `84,636` wraps by `6.8x` and `50x`. Across all `14 / 14` cases and both backends, perpendicular error stays $\le 0.70\ \mathrm{nanometers}$ — `0.70 nanometers` in NumPy at WGS84 `1e-2 deg`, `0.64–0.68 nanometers` on `in_band_antimeridian` $k^* = 1$, `0.04–0.23 nanometers` on Oblate $+0.01$, and `0.33–0.59 nanometers` on Prolate $-0.01$ — with all `14 / 14` verified `optimal: true` against the 84-digit oracle.)*

### Experiment 5: Verified Batch Throughput Scaling (32-Core AMD64 `avx2+fma`)

| Workload (`N = 100,000`) | Hit Fraction | Rust 1T | Rust MT (32c) | MT / 1T | Python 1T Loop | Rust 1T vs. Py 1T |
| :--- | :---: | ---: | ---: | :---: | ---: | :---: |
| **Unbounded lines** | `100.0%` | `569.56 ms` (`0.18 M/s`) | **`32.36 ms` (`3.09 M/s`)** | `17.6x` | `21,950 ms` | `38.5x` |
| **Overlapping segments** | `50.25%` | `142.56 ms` (`0.70 M/s`) | **`9.06 ms` (`11.04 M/s`)** | `15.7x` | `8,164 ms` | `57.3x` |
| **Global random segments** | `0.545%` | `85.28 ms` (`1.17 M/s`) | **`6.37 ms` (`15.69 M/s`)** | `13.4x` | `5,293 ms` | `62.1x` |

*(Independent `pyproj.Geod` + 64-bin Brent reference: `173.1 µs/pair` = `5.78k pairs/s` — **`121x` slower** than single-threaded Rust and **`2.1x` slower** than pure-Python `dromic` on `50.25%`-hit segments; `0-ULP` bit-identical determinism between `1T` and `MT`.)*

---

## 4. Software Interface Correspondence (Python & Rust)

All five mathematical query modes are exposed identically across core pure-Python/NumPy `dromic`, direct `METH_FASTCALL` scalars in `dromic.rust`, and the standalone `#![no_std]` + `libm`-compatible [`dromic-core`](https://crates.io/crates/dromic-core) crate (`dromic_core::geometry`):

| Query Regime | Public Python API (`dromic` + `_scalar`) | Direct `dromic.rust` Scalar | `dromic-core::geometry` (Rust, WGS84 & `_ellipsoid`) | Conventions & Tolerances |
| :--- | :--- | :--- | :--- | :--- |
| **Unbounded closest ($\min J$)** | `geodesic_rhumb_intersect`<br>`geodesic_rhumb_intersect_scalar` | `geodesic_rhumb_intersect_scalar` | `geodesic_rhumb_intersect[_ellipsoid]_{scalar,batch}` | Minimizes $\lvert s_g\rvert + \lvert s_r\rvert$; collinear $\to$ `NaN` |
| **Segment closest crossing** | `geodesic_rhumb_segment_intersect`<br>`geodesic_rhumb_segment_intersect_scalar` | `geodesic_rhumb_segment_intersect_scalar` | `geodesic_rhumb_segment_intersect[_ellipsoid]_{scalar,batch}` | $\tau_{\mathrm{seg}} = 10^{-6}\ \mathrm{m}$; $\tau_{\mathrm{snap}} = 20\ \mathrm{nanometers}$ |
| **Segment all crossings ($0\text{--}3$)** | `geodesic_rhumb_segment_intersections` | `geodesic_rhumb_segment_intersections_scalar` | `geodesic_rhumb_segment_intersections[_ellipsoid]_scalar` | Sorted by ascending $s_g$; collinear $\to$ empty |
| **Forward next ($s_g \ge s_{\min}$)** | `geodesic_rhumb_intersect_next`<br>`geodesic_rhumb_intersect_next_scalar` | `geodesic_rhumb_intersect_next_scalar` | `geodesic_rhumb_intersect_next[_ellipsoid]_{scalar,batch}` | $\tau_{\mathrm{next}} = 10^{-9}\ \mathrm{m}$; $O(1)$ boundary anchor |
| **Bounded enumeration** | `geodesic_rhumb_intersections_within` | `geodesic_rhumb_intersections_within_scalar` | `geodesic_rhumb_intersections_within[_ellipsoid]_{into,scalar}` | $[s_{g,\min}, s_{g,\max}]$, optional $s_{r,\max}$, `max_hits = 1,024`; $20\ \mu\mathrm{m}$ verified polar cutoff |

---

## 5. Reproducibility and Citation

Every table and vector figure can be reproduced verbatim from a clean checkout:

```bash
pip install "dromic[rust]" pyproj
python paper/differential_test.py   # full differential & adversarial suites (~200 s)
python paper/run_experiments.py     # regenerates paper/results.json (~315 s)
python paper/generate_figures.py    # regenerates PDFs and synchronized SVGs in docs/assets/
```

To cite the manuscript or software:

```bibtex
@misc{dromic2026loxodrome,
  author       = {that-github-user},
  title        = {Ellipsoidal Loxodrome--Orthodrome Intersections via Clairaut Critical-Point Partitioning and Unwrapped Mercator Coordinates},
  month        = dec,
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25254504},
  url          = {https://doi.org/10.5281/zenodo.25254504},
  note         = {Version 1.0; reference implementation in dromic v0.7.0 (MIT License)}
}
```

### Related Documentation

- [Mathematical Derivation & GeographicLib Provenance](derivation.md) — Unified notation, auxiliary-latitude, Karney (2013) geodesic, Karney (2024b) rhumb-polygon, and loxodrome–orthodrome derivations.
- [Conventions & Recipes](conventions.md) — Backend selection, prolate fallback, edge-case contracts, and GeoArrow / Array API recipes.
- [API Reference](api.md) — Signatures for all 77 `dromic` exports including all five `geodesic_rhumb_*` APIs and `dromic.rust`.
- [Accuracy & Benchmark Report](accuracy.md) — Complete 1.2M-pair WGS84, cross-ISA, and loxodrome–orthodrome verification tables.
