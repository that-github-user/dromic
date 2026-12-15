# Ellipsoidal Loxodrome–Orthodrome Intersections

*Web companion to the standalone manuscript ([**Download PDF**](https://that-github-user.github.io/dromic/paper/loxodrome_orthodrome_intersection.pdf) · [`paper/loxodrome_orthodrome_intersection.tex`](https://github.com/that-github-user/dromic/blob/main/paper/loxodrome_orthodrome_intersection.tex) · [`paper/references.bib`](https://github.com/that-github-user/dromic/blob/main/paper/references.bib); `dromic 0.7.0`, validated via an independent `pyproj.Geod` partition-free enumerator and an 84-digit Gauss–Legendre ODE oracle in [`paper/results.json`](https://github.com/that-github-user/dromic/blob/main/paper/results.json)).*

!!! abstract "Summary of Main Results"
    We formulate, prove, and validate a globally convergent algorithm for computing intersections between a geodesic (orthodrome) and a rhumb line (loxodrome) on an oblate, spherical, or prolate ellipsoid of revolution, covering finite segments, unbounded lines under Karney's proximity objective $\lvert s_g \rvert + \lvert s_r \rvert$, forward next-crossing queries (`geodesic_rhumb_intersect_next`), and bounded arc-length enumeration (`geodesic_rhumb_intersections_within`). Validated against an independent `pyproj.Geod` (PROJ's C port of GeographicLib) unconditional partition-free enumerator and an 84-digit composite Gauss–Legendre ODE oracle across 6 ellipsoids, the dual `#![no_std]` Rust (`dromic-core`) and pure-Python/NumPy implementation achieves:

    - **Independent differential suite (`0` failures):** Residual checks on `100,000` WGS84 unbounded pairs ($\le 12.66\ \mathrm{nanometers}$ geodesic / $\le 12.84\ \mathrm{nanometers}$ rhumb), `100,000` WGS84 segments (`0.545%` hit rate, $\le 2.94\ \mathrm{nanometers}$), and `30,000` Sphere / Oblate $+0.01$ / Prolate $-0.01$ pairs ($\le 16.90\ \mathrm{nanometers}$); **`0 / 7,000` unconditional 512-bin partition-free segment root-count mismatches** (`{0: 4,667, 1: 1,541, 2: 646, 3: 146}`); **`0 / 11,180` suboptimal unbounded returns** (`4,843` random $3\pi$ with `0.79 µm` max $J$ excess, `5,837` window-edge, `500` exact-meridian); **`0` dropped or skipped crossings** across `5,000` random `next`, `2,500` random `within`, `2,700` near-polar `within`/`next` (`14,098` polar hits down to `6.3 cm`, `5,123` roots checked), `4,000` near-polar shallow-rhumb (`3,271` non-saturated lines / `3,095,317` independent roots checked), `500` exact-meridian over-pole `within` cases (`52,594` crossings down to `20 µm` from either pole, `0` spurious), and `1,013` tight-spiral `next`/`within` cases down to $\epsilon_{\mathrm{deg}} = 10^{-13\,\circ}$ (`O(1)` latency `2.6–6.9 µs` Rust / `109–340 µs` Python); and **`0 / 500` exceptions or failures** on prolate tight spirals.
    - **Equatorial triple-root & 84-digit ODE validation:** Near-origin ($0.5\text{--}0.64\ \mathrm{km}$) `3 / 3` triple-root recovery down to $\eta = 10^{-13}\ \mathrm{rad}$ (`14.01 m` span; `3 / 3` down to $10^{-10}\ \mathrm{rad}$ at $3{,}185\ \mathrm{km}$ Earth-scale endpoints, matching Proposition 3(b)'s $36\text{--}79\ \mathrm{m}$ cubic noise floor) plus **`98 / 98` held-out 84-digit ODE counts** across 6 ellipsoids ($\le 11.75\ \mathrm{nanometers}$ max orthogonal gap).
    - **Multiplicity-2 tangency & backward-error snap band:** `2 / 2` root recovery across `13 / 13` positive offsets down to $\Delta\phi_{\mathrm{deg}} = 10^{-12\,\circ}$ (`111 nanometers` clearance) with orthogonal gap $0.10\text{--}2.06\ \mathrm{nanometers}$ and tangential position error $0.71\text{--}1.82\ \mathrm{mm}$ matching the $\delta^{-1/2}$ conditioning law, plus a verified `20-nanometer` backward-error snap transition (`>= +5 nanometers -> 2 roots`, `-15..0 -> 1 snapped hit`, `<= -25 -> 0 roots`).
    - **Earth-scale near-polar sweep (`168 / 168` pass, `0` anomalies):** Geodesics from $30^\circ\mathrm{N}$ ($s_g \approx 6{,}597\text{--}6{,}687\ \mathrm{km}$) and all four rhumb families (including oblique $35^\circ$ and $70^\circ$ from $45^\circ\mathrm{N}$, $s_r$ up to $14{,}713\ \mathrm{km}$) genuinely intersecting `110–135 µm` from the North Pole stay within **`4.87 nanometers`** orthogonal curve gap and **`13.19 nanometers`** max position error (at $\delta_{\mathrm{deg}} = 10^{-4\,\circ}$, `12.5 m` from the pole; `0.23 nanometers` at `125 µm`, and $\le 2.14\ \mathrm{nanometers}$ across oblique $35^\circ$, parallel, meridian, Oblate $+0.01$, and Prolate $-0.01$).
    - **`14 / 14` globally optimal tightly wound spirals** across 4 geometries up to $k^* = -8{,}463{,}548$ wraps ($3.133 \times 10^{11}\ \mathrm{km}$, $\le 0.70\ \mathrm{nanometers}$ perpendicular error across both backends, all `14 / 14` explicitly flagged `optimal: true`) in **$O(1)$ time** (`90.0 µs` at `84,636` wraps — **`252x` faster** than directly timed naive scan and **`1,873x` faster** than directly timed entry-sheet full-band scan, zero extrapolation).
    - **Verified batch throughput (32-core AMD64):** **`15.69 M/s`** global segments (`0.55%` hits), **`11.04 M/s`** overlapping segments (`50.25%` hits; `1T` Rust is **`121x` faster** and pure-Python `dromic` is **`2.1x` faster** than `pyproj.Geod` + 64-bin Brent), and **`3.09 M/s`** unbounded lines (`100%` hits).

---

## 1. Conformal Geometry and Pole-Safe Isometric Latitude

Internal analytical angles ($\phi, \beta, \lambda, \Lambda_g, \alpha, \sigma$) are in **radians** throughout; degree quantities carry the subscript $\mathrm{deg}$. We reserve $k \in \mathbb{Z}$ for the Mercator sheet wrap integer and write $k_{\mathrm{geod}}^2 = e'^2 \cos^2\alpha_0$ for Karney's auxiliary-sphere parameter. Orienting $\sigma = 0$ at the northward equatorial crossing puts $\alpha_0 \in [-\tfrac{\pi}{2}, \tfrac{\pi}{2}]$ ($\cos\alpha_0 \ge 0$), covering both eastward ($\sin\alpha_0 > 0$) and westward ($\sin\alpha_0 < 0$) geodesics uniformly.

On an ellipsoid of revolution $\mathcal{E}(a, f)$ ($\lvert f \rvert < 1$ for all geometric theorems; $\lvert f \rvert \le 0.01$ in the order-6 solver), the parallel circle radius satisfies across oblate, spherical, and prolate bodies:

$$
R_\parallel(\phi) = \frac{a \cos\phi}{\sqrt{1 - e^2 \sin^2\phi}} = a \cos\beta
\tag{1}
$$

where $\tan\beta = (1 - f)\tan\phi$. Along any smooth curve parameterized by arc length $s$ with clockwise azimuth $\alpha$ from true North, the isometric latitude $\psi(\phi)$ satisfies $d\psi/d\phi = M(\phi)/R_\parallel(\phi)$, making $(\Lambda, \psi)$ strictly conformal:

$$
\frac{d\psi}{ds} = \frac{\cos\alpha}{R_\parallel(\phi)}, \qquad \frac{d\Lambda}{ds} = \frac{\sin\alpha}{R_\parallel(\phi)}
\tag{2}
$$

Rather than truncating $\psi(\phi)$ via the order-6 conformal series $C_{\chi\phi}$ (whose $O(n^7)$ remainder reaches $\approx 11.3\ \mathrm{nanometers}$ at $\lvert f \rvert = 0.01$), `dromic 0.7.0` evaluates $\psi(\phi)$ in closed form from quadrant-exact $(\sin\phi, \cos\phi)$:

$$
\psi(\phi) = \operatorname{asinh}\!\left(\frac{\sin\phi}{\cos\phi}\right) +
\begin{cases}
-e \operatorname{atanh}(e\sin\phi), & f > 0\ (e = \sqrt{e^2}) \\
0, & f = 0 \\
+\tilde{e} \arctan(\tilde{e}\sin\phi), & f < 0\ (\tilde{e} = \sqrt{-e^2})
\end{cases}
\tag{3}
$$

Tracking the geodesic's **unwrapped** longitude $\Lambda_g(\sigma_{12}) \in \mathbb{R}$ continuously in Karney's auxiliary-sphere arc $\sigma_{12}$ removes all $\pm 180^\circ$ branch cuts. Every intersection on sheet $k \in \mathbb{Z}$ is a root of the uniformly non-singular residual:

$$
F_k(\sigma_{12}) = \cos\alpha_r\bigl(\Lambda_g(\sigma_{12}) - \lambda_{r,0} - 2\pi k\bigr) - \sin\alpha_r\bigl(\psi_g(\sigma_{12}) - \psi_{r,0}\bigr) = 0
\tag{4}
$$

---

## 2. Main Theoretical Results

### Theorem 1: Clairaut Critical-Point Partitioning

For any non-meridian, non-equatorial geodesic ($\sin\alpha_0 \neq 0$, $\cos\alpha_0 > 0$, eastward or westward) and any rhumb azimuth $\alpha_r$ on sheet $k \in \mathbb{Z}$:

$$
\frac{dF_k}{d\sigma} = \frac{\sqrt{1 - e^2\cos^2\beta}}{\cos^2\beta}\bigl(\sin\alpha_0\cos\alpha_r - \cos\alpha_0\sin\alpha_r\cos\sigma\bigr)
\tag{5}
$$

Because the prefactor is strictly positive everywhere ($\cos\beta \ge \lvert\sin\alpha_0\rvert > 0$), the stationary points of $F_k$ are **independent of both flattening $f$ and sheet index $k$**:

$$
\frac{dF_k}{d\sigma} = 0 \iff \cos\sigma = q = \tan\alpha_0 \cot\alpha_r
\tag{6}
$$

- If $\lvert q \rvert \ge 1$ (or $\sin\alpha_r = 0$), $F_k$ is monotone on $\mathbb{R}$ and admits at most one root per sheet $k$.
- If $\lvert q \rvert < 1$, partitioning $[\sigma_{\mathrm{lo}}, \sigma_{\mathrm{hi}}]$ at $\sigma = 2\pi m \pm \theta_c$ (computing $\theta_c = \operatorname{atan2}(\sqrt{(1-q)(1+q)}, q)$ via exact Dekker `TwoProd` near $q = \pm 1$) yields strictly monotone subintervals where every simple root is uniquely bracketed and every multiplicity-2 tangency lies at a knot.

### Theorem 2: Sharp Three-Crossing Bound for Shortest Segments

From the classical ellipsoidal azimuth rates $d\alpha_g/ds_g = \sin\phi\sin\alpha_g / R_\parallel(\phi)$ and $d\alpha_g/d\Lambda_g = \sin\phi$ (Sjöberg 2002, eq. 18c), differentiating $d\psi_g/d\Lambda_g = \cot\alpha_g$ yields the flattening-independent Mercator concavity law:

$$
\frac{d^2\psi_g}{d\Lambda_g^2} = -\frac{\sin\phi}{\sin^2\alpha_g}
\tag{7}
$$

For any non-collinear shortest geodesic segment ($\sigma_{12} \le \pi$, $\lvert\Delta\Lambda_g\rvert \le \pi$) and shortest rhumb segment ($\lvert\Delta\Lambda_r\rvert \le \pi$), their longitude arcs $A, B \subset \mathbb{S}^1$ satisfy either $A \cup B \neq \mathbb{S}^1$ (lifting $A \cap B$ to a single interval on one Mercator sheet with at most one interior equatorial inflection, whence Rolle's theorem limits roots to **at most 3**, or **at most 2** in one hemisphere) or $A \cup B = \mathbb{S}^1$ (complementary semicircles meeting only at their **2** boundary meridians). At an equatorial crossing $\Lambda_0$, $g'''(\Lambda_0) = -\cos\alpha_0/[(1 - e^2)\sin^3\alpha_0] < 0$, proving sharpness of the 3-root bound for **every** $\lvert f \rvert < 1$.

![Ellipsoidal geodesic curvature and 0, 1, 2, and 3-root geometry on orthographic globe and unwrapped Mercator plane](assets/paper_fig1_multi_root_geometry.svg)

### Proposition 3: Local Multiplicity-2 Tangency and Multiplicity-3 Inflection Conditioning

1. **Multiplicity-2 tangency ($\phi^* \neq 0, \lvert q \rvert < 1$):** The relative surface curvature is minus the loxodrome's geodesic curvature, $\kappa_{\mathrm{rel}} = -\kappa_g(\gamma_r) = \sin\phi^*\sin\alpha_r / R_\parallel(\phi^*) \neq 0$. A transverse clearance $\delta > 0$ into the concave side splits the double root by $\Delta s = 2\sqrt{2\delta/\lvert\kappa_{\mathrm{rel}}\rvert} + O(\delta)$ at grazing angle $\theta = \sqrt{2\delta\lvert\kappa_{\mathrm{rel}}\rvert} + O(\delta)$, giving tangential sensitivity $\delta s_{\mathrm{tang}} \approx \delta_{\mathrm{eval}}/\sqrt{2\delta\lvert\kappa_{\mathrm{rel}}\rvert} \propto \delta^{-1/2}$.
2. **Multiplicity-3 equatorial inflection ($\phi^* = 0, q = \pm 1$):** At $\alpha_r = \alpha_0$, $y_\perp'''(0) = \sin\alpha_0\cos\alpha_0 / [a^2(1 - e^2)] \neq 0$. Rotating $\alpha_r = \alpha_0 + \eta$ ($\eta > 0$) yields 3 crossings at $s = 0$ and $s_\pm = \pm a\sqrt{6(1 - e^2)\eta/(\sin\alpha_0\cos\alpha_0)}$; at exact $\eta = 0$, orthogonal noise $\delta_{\mathrm{eval}} \in [0.1, 1]\ \mathrm{nanometers}$ gives cubic sensitivity $(6\delta_{\mathrm{eval}}/\lvert y_\perp'''(0)\rvert)^{1/3} \approx 36\text{--}79\ \mathrm{m}$ on Earth (and $1.7\text{--}2.9\ \mathrm{m}$ only for near-origin inputs where $\delta_{\mathrm{eval}} \sim 10^{-14}\ \mathrm{m}$).
3. **Backward-error tangency snap (`20 nanometers`):** At a same-sign critical knot $\sigma_c \in \mathcal{C}$, `dromic` accepts a tangent hit iff $d_\perp(\sigma_c) \le 20\ \mathrm{nanometers}$, guaranteeing backward error $\le 20\ \mathrm{nanometers}$ and zero false positives on misses $> 20\ \mathrm{nanometers}$.

![Multiplicity-2 tangency bifurcation error in unified meters versus offset comparing Clairaut-Mercator with fair baselines](assets/paper_fig2_tangency_bifurcation.svg)

### Theorem 4: Polar Dichotomy

1. **Exact meridian geodesics ($\sin\alpha_0 = 0$):** By the finite-length property of loxodromes, an oblique rhumb line reaches a pole $P_\pm$ in finite arc length $\lvert s_r(P_\pm)\rvert = \lvert m(\pm\tfrac{\pi}{2}) - m(\phi_{r,0})\rvert/\lvert\cos\alpha_r\rvert \le [m(\tfrac{\pi}{2}) + \lvert m(\phi_{r,0})\rvert]/\lvert\cos\alpha_r\rvert$, intersecting a polar meridian infinitely often while any polar-free meridian segment has finitely many crossings.
2. **Non-meridian geodesics ($\sin\alpha_0 \neq 0$):** Clairaut's law bounds $\lvert\beta\rvert \le \tfrac{\pi}{2} - \lvert\alpha_0\rvert < \tfrac{\pi}{2}$ and $\lvert\psi_g(\sigma)\rvert \le \psi(\phi_{\max}) < \infty$ uniformly on $\mathbb{R}$, ensuring finitely many intersections over every compact arc interval and uniform numerical conditioning via Eq. (3).

![Earth-scale near-polar conditioning from mid-latitude origins down to 111 micrometers from the North Pole](assets/paper_fig3_near_polar_accuracy.svg)

### Theorem 5: Global Existence and Certified Expanding-Shell Optimality

Fixed single-revolution search windows (such as $[-\pi - 0.15, \pi + 0.15]$) can miss the global minimizer of $J = \lvert s_g \rvert + \lvert s_r \rvert$ or return empty when a rhumb origin lies just past the window with a shallow crossing. For $\lvert f \rvert \le 0.01$, two full revolutions $[-2\pi, 2\pi]$ guarantee at least one intersection by the intermediate value theorem, and once any candidate with cost $J_{\mathrm{best}}$ is found, every strictly better intersection must satisfy:

$$
\lvert s_g(\sigma) \rvert < J_{\mathrm{best}} - s_{r,\min}, \qquad s_{r,\min} = \max\!\left(0,\; \frac{m(\lvert\phi_{r,0}\rvert) - m(\phi_{\max})}{\lvert\cos\alpha_r\rvert}\right)
\tag{8}
$$

Expanding shells symmetrically by $\pi$ until both sides satisfy $\lvert s_g \rvert \ge J_{\mathrm{best}} - s_{r,\min}$ terminates finitely and certifies global optimality over all $\sigma \in \mathbb{R}$ and $k \in \mathbb{Z}$.

### Theorem 6: Non-Asymptotic $O(1)$ Four-Anchor Optimal Sheet Selection

Along any Clairaut-monotone subinterval $[\mathrm{lo}, \mathrm{hi}]$, smooth stationary points of $J$ satisfy $\lvert\cos\alpha_g(\sigma_{\mathrm{opt}})\rvert = \sin\epsilon$ ($\lvert\cos\sigma_{\mathrm{opt}}\rvert = \lvert\tan\alpha_0\rvert\tan\epsilon$). Between the nearest vertex (or separating endpoint) $\sigma_a$ and $\sigma_{\mathrm{opt}}$, $\lvert\cot\alpha_g(\sigma)\rvert \le 1/\lvert\tan\alpha_r\rvert$ monotonically, canceling $\lvert\tan\alpha_r\rvert$ identically and giving the **non-asymptotic** bound for all $\epsilon \in (0, \tfrac{\pi}{2})$:

$$
\bigl\lvert K(\sigma_{\mathrm{opt}}) - K(\sigma_a) \bigr\rvert \le \frac{\lvert\Lambda_{\mathrm{opt}} - \Lambda_a\rvert}{\pi} < \frac{1 + \lvert f \rvert(1 + \lvert f \rvert/2)}{2} \le 0.505025 \implies \bigl\lvert k^* - \operatorname{round}(K(\sigma_a)) \bigr\rvert \le 2
\tag{9}
$$

Evaluating a constant-size candidate set around four anchor families (same-latitude crossings $\phi_g = \phi_{r,0}$, geodesic vertices $\sigma_v$, geodesic origin $\sigma_{12} = 0$, and subinterval endpoints; using $\pm 4$ margin in `dromic`) finds the globally optimal wrap $k^*$ in **$O(1)$ time** instead of $\Theta(\cot\epsilon)$. Sequential 106-bit Dekker `TwoProd` subtraction `(F_0 - s_hi) - s_lo` and `((lam_g - lam_r0) - tau_lo * k) - tau_hi * k` eliminates longitudinal drift (`1.24–12.42 mm` at $k^* = -8.46\times 10^5\text{--}-8.46\times 10^6$) down to `0.21–1.69 ULP`.

![Directly timed O(1) tightly wound spiral latency versus linear scans and verified batch throughput scaling](assets/paper_fig4_spiral_and_throughput.svg)

---

## 3. Experimental Validation Summary

Validated via (1) an independent `pyproj.Geod` (PROJ's C port of GeographicLib) + standalone Brent + **unconditional partition-free** enumerator (`paper/differential_test.py`) and (2) an independent 84-digit composite 32-point Gauss–Legendre ODE oracle with expanding-horizon search (`paper/high_precision_oracle.py`; GL32 vs GL64 $1.2 \times 10^{-76}\ \mathrm{m}$; raw Decimal vs 60-digit rhumb oracle $7.91 \times 10^{-30}\ \mathrm{m}$ meridian arc / $4.33 \times 10^{-59}\ \mathrm{rad}$ $\psi$; $3.57\ \mathrm{nanometers}$ vs `pyproj.Geod`) on Python `3.12.16`, `dromic 0.7.0`, Windows 11, 32-core AMD64 (`avx2+fma`).

### Experiment 1A & 1B: Independent Differential, Unconditional Partition-Free, `next`/`within` & Adversarial Suites

| Suite | Check Scope | Ellipsoid | Pairs / Cases | Key Metric / Histogram | Failures |
| :--- | :--- | :--- | ---: | :--- | :---: |
| **1A: Unbounded random** | Residual | WGS84 | `100,000` | `12.66` (geod) / `12.84` (rhumb) nanometers | **0** |
| **1A: Segment random** | Residual + bounds | WGS84 | `100,000` | `0.545%` hits; `2.94 nanometers` (geod) | **0** |
| **1A: Unbounded random** | Residual | Sphere / $\pm 0.01$ | `30,000` | `6.98–9.98` / `12.82–16.90 nanometers` | **0** |
| **1A: Partition-free seg (rand)** | Count + pos (512-bin) | WGS84 | `5,000` | `{0: 4133, 1: 861, 2: 6, 3: 0}`; `44.97 nanometers` | **0 mismatch** |
| **1A: Partition-free seg (multi)** | Count + pos (512-bin) | WGS84 | `2,000` | `{0: 534, 1: 680, 2: 640, 3: 146}` | **0 mismatch** |
| **1A: Deep $3\pi$ unb enum** | Global $J$ | WGS84 | `4,843` | `0.79 µm` max $J$ excess | **0 subopt / 0 empty** |
| **1A: Random `next`** | Enum + parity | WGS84 | `5,000` | `2,000` enum; `13.08 / 12.37 nanometers` | **0 fail / 0 parity** |
| **1A: Random `within`** | Count + parity (uncond.) | WGS84 | `2,500` | `2,786` hits (`182` polar-32k; `2` coarse miss) | **0 mismatch / 0 parity** |
| **1B: Window-edge targeted** | Global $J$ | WGS84 / $\pm 0.01$ | `5,837` | `0.34–0.78 µm` max $J$ excess | **0 missed / 0 empty** |
| **1B: Near-polar `within`/`next`** | Polar roots | WGS84 | `2,700` | `14,098` polar hits ($\ge 6.3\ \mathrm{cm}$); `5,123` checked | **0 dropped / 0 parity** |
| **1B: Near-polar shallow rhumbs** | Polar roots | WGS84 | `4,000` | $\lvert\cos\alpha_r\rvert \in [10^{-4}, 10^{-2}]$; `3,271` lines / `3.10M` roots | **0 dropped / 0 parity** |
| **1B: Exact meridian `within`** | Over-pole ($> 20\ \mu\mathrm{m}$) | WGS84 | `500` | `250` gen + `250` shallow; `52,594` hits | **0 miss / 0 spur / 0 par** |
| **1B: Tight-spiral `next`/`within`** | $O(1)$ + Brent | WGS84 | `1,013` | $\epsilon \in [10^{-13}, 10^{-1}]^\circ$; `995` Brent; `2.6–6.9 µs` | **0 skip / 0 fail / 0 par** |
| **1B: Exact meridian unb** | Global $J$ | WGS84 | `500` | Incl. `0.14-nanometer` polar opt; `0.65 µm` exc | **0 Rust / 0 NumPy** |
| **1B: Prolate tight spirals** | Residual | Prolate $-0.01$ | `500` | $\epsilon \in [10^{-7}, 2]^\circ$ | **0 exc / 0 `NaN` / 0 fail** |
| **1B: Triple-root ($q \to 1$)** | Near-orig / Earth | WGS84 / Sphere | `21 cases` | `3/3` to $10^{-13}$ (`0.6 km`), $10^{-10}$ (`3,185 km`) | Prop. 3(b) |
| **1B: Endpoints / near-merid** | Exact / res | WGS84 | `19 cases` | `5/5` ep/collinear; `14/14` $\le 0.20\ \mathrm{nanometers}$ | **0** |

### Experiment 1C: Held-Out 84-Digit ODE Across 6 Ellipsoids (`98 / 98`, `0` Partition-Free Mismatches)

| Ellipsoid | Backend | Root Counts | Seg Max Gap | Seg Max Pos | Unb Max Gap | Unb Max Pos (0.5° cross) | Min Seg Angle |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **WGS84** ($1/298.26$) | Rust | **14 / 14** | `3.14 nanometers` | `23.14 nanometers` | `4.29 nanometers` | `80.17 nanometers` | `7.00°` |
| **WGS84** ($1/298.26$) | NumPy | **14 / 14** | `2.95 nanometers` | `23.00 nanometers` | `4.29 nanometers` | `71.74 nanometers` | `7.00°` |
| **GRS80** ($1/298.26$) | NumPy | **14 / 14** | `4.47 nanometers` | `24.18 nanometers` | `3.58 nanometers` | `88.54 nanometers` | `7.00°` |
| **Mars** ($1/169.89$) | NumPy | **14 / 14** | `1.92 nanometers` | `3.37 nanometers` | `2.50 nanometers` | `95.36 nanometers` | `7.02°` |
| **Sphere** ($f = 0$) | NumPy | **14 / 14** | `2.54 nanometers` | `17.27 nanometers` | `11.75 nanometers` | `95.59 nanometers` | `6.96°` |
| **Oblate** ($+0.01$) | NumPy | **14 / 14** | `5.18 nanometers` | `13.01 nanometers` | `4.24 nanometers` | `88.02 nanometers` | `7.06°` |
| **Prolate** ($-0.01$) | NumPy | **14 / 14** | `5.92 nanometers` | `6.68 nanometers` | `6.19 nanometers` | `10.02 nanometers` | `6.34°` |

### Experiment 2: Multiplicity-2 Tangency vs. Fair Baselines (Matched `20-nanometer` Tolerance)

- **Positive offsets (`13 / 13` in both parallel and oblique $45^\circ$ sweeps):** `dromic` Rust and NumPy recover `2 / 2` roots with orthogonal gap `0.10–2.06 nanometers` and tangential position error `0.71 mm` (parallel) / `1.82 mm` (oblique) at $\Delta\phi_{\mathrm{deg}} = 10^{-12\,\circ}$. Fair 5-start Newton (asymmetric seeds, matched `20-nanometer` gap tolerance, deduplication) still stalls below $10^{-8\,\circ}$ returning `3–5` unconverged roots (`4.5–7.5 mm` error). 64-bin Grid+Golden+Brent also recovers `2 / 2` roots across all positive offsets with comparable conditioning-limited position error, at `121x` higher runtime cost than single-threaded Rust (`2.1x` vs. pure-Python `dromic`).
- **Exact tangency ($\Delta\phi = 0$) & fine snap-band sweep (`+111` to `-111 nanometers`):** All offsets `>= +5 nanometers` return `2` roots (`<= 1.01 nanometers` gap), `0` to `-15 nanometers` snap `1` hit (`0.33, 5.06, 15.32 nanometers` gap), and misses `<= -25 nanometers` return `0` roots. At oblique $\Delta\phi = 0$ (where `binary64` rounding splits the curves into 2 roots `4.27 cm` apart), FMA Rust snaps `1` midpoint hit (`0.61 nanometers` gap, `21.35 mm` pos) while non-FMA NumPy brackets both (`0.39 nanometers` gap, `18.14 mm` pos); both satisfy the `20-nanometer` backward-error guarantee.

### Experiment 3: Earth-Scale Near-Polar Conditioning (`168 / 168` Pass, `0` Anomalies)

- **Earth-scale near-polar sweep ($30^\circ\mathrm{N}$ geodesic origin, $45^\circ\mathrm{N}$ rhumb origin, $s_g = 6{,}597\text{--}6{,}687\ \mathrm{km}$, $s_r$ up to $14{,}713\ \mathrm{km}$, all 4 rhumb regimes genuinely hitting `110–135 µm` from the North Pole):** max orthogonal curve gap **`4.87 nanometers`** (`2.78` oblique $35^\circ$, `4.87` oblique $70^\circ$, `1.73` parallel, `2.34` meridian); max surface position error **`13.19 nanometers`** on WGS84 oblique $70^\circ$ (at $\delta_{\mathrm{deg}} = 10^{-4\,\circ}$, `12.5 m` from the pole along a `14,669 km` rhumb crossing; `0.23 nanometers` at `125 µm`), **`2.14 nanometers`** on oblique $35^\circ$, **`1.09 nanometers`** on parallel, **`1.79 nanometers`** on meridian / Oblate $+0.01$, and **`1.96 nanometers`** on Prolate $-0.01$.
- **Exact meridian geodesic segments (including over-the-pole):** max position error **`0.79 nanometers`** (WGS84), **`1.39 nanometers`** (Oblate $+0.01$), **`1.79 nanometers`** (Prolate $-0.01$).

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

*(Across all 14 cases and both backends, perpendicular error stays $\le 0.70\ \mathrm{nanometers}$ — `0.70 nanometers` in NumPy at WGS84 `1e-2 deg`, `0.64–0.68 nanometers` on `in_band_antimeridian` $k^* = 1$, `0.04–0.23 nanometers` on `Oblate +0.01`, and `0.33–0.59 nanometers` on `Prolate -0.01` — all `14 / 14` explicitly flagged `optimal: true`.)*

### Experiment 5: Verified Batch Throughput Scaling (32-Core AMD64 `avx2+fma`)

| Workload (`N = 100,000`) | Hit Fraction | Rust 1T | Rust MT (32c) | MT / 1T | Python 1T Loop | Rust 1T vs Py 1T |
| :--- | :---: | ---: | ---: | :---: | ---: | :---: |
| **Unbounded lines** | `100.0%` | `569.56 ms` (`0.18 M/s`) | **`32.36 ms` (`3.09 M/s`)** | `17.6x` | `21,950 ms` | `38.5x` |
| **Overlapping segments** | `50.25%` | `142.56 ms` (`0.70 M/s`) | **`9.06 ms` (`11.04 M/s`)** | `15.7x` | `8,164 ms` | `57.3x` |
| **Global random segments** | `0.545%` | `85.28 ms` (`1.17 M/s`) | **`6.37 ms` (`15.69 M/s`)** | `13.4x` | `5,293 ms` | `62.1x` |

*(Independent `pyproj.Geod` + 64-bin Brent reference: `173.1 µs/pair` = `5.78k pairs/s` — **`121x` slower** than single-threaded Rust and **`2.1x` slower** than pure-Python `dromic` on `50.25%`-hit segments.)*

---

## 4. Reproducibility and Citation

Every table and vector figure can be reproduced verbatim from a clean checkout:

```bash
pip install "dromic[rust]" pyproj
python paper/differential_test.py   # full differential & adversarial suites (~200 s)
python paper/run_experiments.py     # regenerates paper/results.json (~315 s)
python paper/generate_figures.py    # regenerates all 4 SVGs in docs/assets/
```

To cite the manuscript or software:

```bibtex
@misc{dromic2026loxodrome,
  author       = {that-github-user},
  title        = {Ellipsoidal Loxodrome--Orthodrome Intersections via Clairaut Critical-Point Partitioning and Unwrapped Mercator Coordinates},
  year         = {2026},
  howpublished = {\url{https://github.com/that-github-user/dromic/blob/main/paper/loxodrome_orthodrome_intersection.tex}},
  note         = {Reference implementation in dromic 0.7.0 (MIT License)}
}
```

### Related Documentation

- [Mathematical Derivation & GeographicLib Provenance](derivation.md) — Auxiliary-latitude, Karney (2013) geodesic, and Karney (2024b) rhumb-polygon derivation.
- [API Reference](api.md) — Signatures for `geodesic_rhumb_intersect`, `geodesic_rhumb_intersect_next`, `geodesic_rhumb_intersections_within`, `geodesic_rhumb_segment_intersect`, and `geodesic_rhumb_segment_intersections`.
- [Accuracy & Benchmark Report](accuracy.md) — Complete 1.2M-pair WGS84 and cross-ISA benchmark tables.
