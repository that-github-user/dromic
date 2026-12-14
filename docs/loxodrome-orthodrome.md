# Exact Ellipsoidal Loxodrome–Orthodrome Intersections

*Web companion to the standalone manuscript ([**Download PDF**](https://that-github-user.github.io/dromic/paper/loxodrome_orthodrome_intersection.pdf) · [`paper/loxodrome_orthodrome_intersection.tex`](https://github.com/that-github-user/dromic/blob/main/paper/loxodrome_orthodrome_intersection.tex) · [`paper/references.bib`](https://github.com/that-github-user/dromic/blob/main/paper/references.bib); `dromic 0.7.0`, verified against an independent 84-digit Gauss–Legendre ODE oracle in [`paper/results.json`](https://github.com/that-github-user/dromic/blob/main/paper/results.json)).*

!!! abstract "Summary of Main Results"
    We formulate and prove a globally convergent algorithm for computing all intersections between a geodesic (orthodrome) and a rhumb line (loxodrome) on an arbitrary oblate, spherical, or prolate ellipsoid of revolution ($\lvert f \rvert \le 0.01$), supporting both finite segments and unbounded lines minimizing Karney's proximity objective $\lvert s_g \rvert + \lvert s_r \rvert$. Validated against an independent 84-digit composite Gauss–Legendre ODE oracle across 6 ellipsoids, the dual `#![no_std]` Rust (`dromic-core`) and pure-Python/NumPy implementation achieves:

    - **$98/98$ exact multi-root counts** across 6 ellipsoids (`WGS84`, `GRS80`, `Mars`, `Sphere`, `Oblate +0.01`, `Prolate -0.01`) with orthogonal curve cross-gap $\le 5.95\ \mathrm{nanometers}$.
    - **$2/2$ merging-root recovery on $13/13$ tangency offsets** down to $\Delta\phi_{\mathrm{deg}} = 10^{-12\,\circ}$ ($111\ \mathrm{nanometers}$ clearance) with orthogonal curve gap $0.10\text{--}2.06\ \mathrm{nanometers}$ and **$0$ false positives** on genuine $111\ \mathrm{nanometers}$ misses (where 5-start Naive Newton errs by up to $31.6\ \mathrm{m}$ and hallucinates $5$ bogus roots).
    - **$168/168$ near-polar and exact-meridian evaluations** down to $\delta_{\mathrm{deg}} = 10^{-9\,\circ}$ ($111\ \mu\mathrm{m}$ from the North Pole) with worst-case error **$1.523\ \mathrm{nanometers}$** and $0$ anomalies.
    - **$12/12$ globally optimal tightly wound spirals** up to $k^* = -84{,}636$ wraps ($3.133 \times 10^9\ \mathrm{km}$, $0.21\ \mathrm{ULP}$ arc-length accuracy, $0.41\ \mathrm{nanometers}$ perpendicular error) in **$O(1)$ time** ($59.8\ \mu\mathrm{s}$ in Rust, **$532\times$ faster** than brute-force sheet scanning).
    - **$18.22\ \mathrm{million\ segment\ pairs/s}$** ($897\times$ over NumPy 1T) and **$2.72\ \mathrm{million\ unbounded\ pairs/s}$** ($678\times$ over NumPy 1T) at $N = 100{,}000$ on 32-core AMD64.

---

## 1. Conformal Geometry and Pole-Safe Isometric Latitude

Internal analytical angles ($\phi, \beta, \lambda, \Lambda_g, \alpha, \sigma$) are in **radians** throughout; degree quantities carry the explicit subscript $\mathrm{deg}$. We reserve $k \in \mathbb{Z}$ for the Mercator sheet wrap integer and write $k_{\mathrm{geod}}^2 = e'^2 \cos^2\alpha_0$ for Karney's auxiliary-sphere parameter so the two never clash.

On an ellipsoid of revolution $\mathcal{E}(a, f)$ with semi-minor axis $b = a(1 - f)$ and squared first eccentricity $e^2 = f(2 - f)$, the meridional radius $M(\phi)$ and parallel circle radius $R_\parallel(\phi)$ satisfy the universal identity across oblate, spherical, and prolate bodies:

$$
R_\parallel(\phi) = \frac{a \cos\phi}{\sqrt{1 - e^2 \sin^2\phi}} = a \cos\beta
\tag{1}
$$

where $\tan\beta = (1 - f)\tan\phi$ is the reduced (parametric) latitude. Along any smooth curve parameterized by arc length $s$ with clockwise azimuth $\alpha$ from true North, the isometric latitude $\psi(\phi)$ satisfies $d\psi/d\phi = M(\phi)/R_\parallel(\phi)$, making the unwrapped Mercator plane $(\Lambda, \psi)$ strictly conformal:

$$
\frac{d\psi}{ds} = \frac{\cos\alpha}{R_\parallel(\phi)}
\tag{2a}
$$

$$
\frac{d\Lambda}{ds} = \frac{\sin\alpha}{R_\parallel(\phi)}
\tag{2b}
$$

Rather than truncating $\psi(\phi)$ via the order-6 conformal series $C_{\chi\phi}$ (whose $O(n^7)$ remainder reaches $\approx 11.3\ \mathrm{nanometers}$ at $\lvert f \rvert = 0.01$), `dromic 0.7.0` evaluates $\psi(\phi)$ in exact closed form from quadrant-exact $(\sin\phi, \cos\phi)$:

$$
\psi(\phi) = \operatorname{asinh}\!\left(\frac{\sin\phi}{\cos\phi}\right) - e \operatorname{atanh}(e\sin\phi) \qquad (f > 0,\; e = \sqrt{e^2})
\tag{3a}
$$

$$
\psi(\phi) = \operatorname{asinh}\!\left(\frac{\sin\phi}{\cos\phi}\right) + \tilde{e} \arctan(\tilde{e}\sin\phi) \qquad (f < 0,\; \tilde{e} = \sqrt{-e^2})
\tag{3b}
$$

with $\psi(\phi) = \operatorname{asinh}(\sin\phi/\cos\phi)$ on the sphere ($f = 0$). Using $\operatorname{asinh}(\sin\phi/\cos\phi)$ avoids polar argument cancellation as $\lvert\phi\rvert \to \pi/2$ and eliminates the $O(n^7)$ floor completely across all $\lvert f \rvert \le 0.01$.

Tracking the geodesic's **unwrapped** longitude $\Lambda_g(\sigma_{12}) \in \mathbb{R}$ as a continuous function of Karney's auxiliary-sphere arc $\sigma_{12}$ removes all $\pm 180^\circ$ branch cuts. Every intersection on Mercator sheet $k \in \mathbb{Z}$ is a root of the uniformly non-singular residual:

$$
F_k(\sigma_{12}) = \cos\alpha_r\bigl(\Lambda_g(\sigma_{12}) - \lambda_{r,0} - 2\pi k\bigr) - \sin\alpha_r\bigl(\psi_g(\sigma_{12}) - \psi_{r,0}\bigr) = 0
\tag{4}
$$

---

## 2. Five Foundational Theorems

### Theorem 1: Clairaut Critical-Point Partitioning and Global Completeness

For any non-meridian, non-equatorial geodesic ($\sin\alpha_0 > 0$, $\cos\alpha_0 > 0$) and any rhumb azimuth $\alpha_r$ on sheet $k \in \mathbb{Z}$, differentiating Eq. (4) via Eqs. (1)–(2) and Clairaut's sphere relations ($\cos\beta\sin\alpha_g = \sin\alpha_0$, $\cos\beta\cos\alpha_g = \cos\alpha_0\cos\sigma$) yields the exact derivatives:

$$
\frac{dF_k}{ds_g} = \frac{\sin(\alpha_g - \alpha_r)}{R_\parallel(\phi_g)} = \frac{\sin\alpha_0\cos\alpha_r - \cos\alpha_0\sin\alpha_r\cos\sigma}{a\cos^2\beta}
\tag{5a}
$$

$$
\frac{dF_k}{d\sigma} = \frac{b\sqrt{1 + k_{\mathrm{geod}}^2\sin^2\sigma}}{a\cos^2\beta}\bigl(\sin\alpha_0\cos\alpha_r - \cos\alpha_0\sin\alpha_r\cos\sigma\bigr)
\tag{5b}
$$

Because the prefactor in Eq. (5b) is strictly positive everywhere away from the poles ($\cos\beta \ge \sin\alpha_0 > 0$), the stationary points of $F_k$ are **independent of both flattening $f$ and sheet index $k$**:

$$
\frac{dF_k}{d\sigma} = 0 \iff \cos\sigma = q = \tan\alpha_0 \cot\alpha_r
\tag{6}
$$

- If $\lvert q \rvert \ge 1$, $dF_k/d\sigma$ never changes sign, so $F_k$ is monotone on $\mathbb{R}$ and admits at most one root per sheet $k$.
- If $\lvert q \rvert < 1$, partitioning any compact interval $[\sigma_{\mathrm{lo}}, \sigma_{\mathrm{hi}}]$ at the finite set of interior critical points $\sigma = 2\pi m \pm \arccos(q)$ ($m \in \mathbb{Z}$) guarantees strict monotonicity of $F_k$ on every subinterval. Every simple root is uniquely bracketed by an opposite-sign subinterval, and every multiplicity-2 tangency root must lie directly on a partition knot.

### Theorem 2: Exact Ellipsoidal Mercator Curvature and the Sharp 3-Root Bound

Differentiating $R_\parallel(\phi)$ gives $dR_\parallel/d\phi = -M(\phi)\sin\phi$ identically across oblate, spherical, and prolate ellipsoids. Differentiating Clairaut's law $R_\parallel(\phi)\sin\alpha_g = a\sin\alpha_0$ and dividing by $d\Lambda_g/ds_g = \sin\alpha_g / R_\parallel(\phi)$ cancels both $\sin\alpha_g$ and $R_\parallel(\phi)$ identically:

$$
\frac{d\alpha_g}{ds_g} = \frac{\sin\phi\sin\alpha_g}{R_\parallel(\phi)}
\tag{7a}
$$

$$
\frac{d\alpha_g}{d\Lambda_g} = \sin\phi
\tag{7b}
$$

$$
\frac{d^2\psi_g}{d\Lambda_g^2} = -\frac{\sin\phi}{\sin^2\alpha_g}
\tag{7c}
$$

Consequently, every non-meridian ellipsoidal geodesic is strictly concave in the northern hemisphere ($\phi > 0$), strictly convex in the southern hemisphere ($\phi < 0$), and inflects solely at the equator ($\phi = 0$). For any non-collinear shortest geodesic segment ($\sigma_{12} \le \pi$, $\lvert\Delta\Lambda_g\rvert < \pi$) and shortest rhumb segment ($\lvert\Delta\Lambda_r\rvert \le \pi$), the longitude arcs sum to $< 2\pi$ on $\mathbb{S}^1$ so their overlap is a single connected interval on one Mercator sheet containing at most one interior equatorial inflection. By **Rolle's theorem**, $\psi_g(\Lambda) - \psi_r(\Lambda)$ admits **at most 3 distinct intersections** (at most 2 within a single hemisphere), and this bound is **sharp** across all ellipsoids with $\lvert f \rvert \le 0.01$.

![Ellipsoidal geodesic curvature and 0, 1, 2, and 3-root geometry on orthographic globe and unwrapped Mercator plane](assets/paper_fig1_multi_root_geometry.svg)

### Theorem 3: Multiplicity-2 Tangency Bifurcation and Wilkinson Conditioning

At a non-equatorial Clairaut tangency point $p^* = (\phi^*, \lambda^*)$ where $\alpha_g = \alpha_r$, the relative surface curvature between the geodesic ($\kappa_g = 0$) and the constant-azimuth loxodrome is:

$$
\kappa_{\mathrm{rel}} = \frac{\sin\phi^*\sin\alpha_r}{R_\parallel(\phi^*)} = \frac{\tan\phi^*\sin\alpha_r}{N(\phi^*)}
\tag{8}
$$

Displacing the rhumb line transversely into the concave side of the geodesic by normal surface clearance $\delta > 0$ splits the double root into two simple roots separated along the geodesic by:

$$
\Delta s = s_+ - s_- = 2\sqrt{\frac{2\delta}{\lvert\kappa_{\mathrm{rel}}\rvert}} + O(\delta)
\tag{9}
$$

meeting at grazing crossing angle $\theta = \sqrt{2\delta\lvert\kappa_{\mathrm{rel}}\rvert} + O(\delta)$. Under IEEE 754 `binary64` curve-evaluation noise $\delta_{\mathrm{eval}}$ ($\sim 0.1\text{--}2\ \mathrm{nanometers}$), tangential root position sensitivity obeys Wilkinson's inverse-square-root law:

$$
\delta s_{\mathrm{tang}} \approx \frac{\delta_{\mathrm{eval}}}{\sin\theta} \approx \frac{\delta_{\mathrm{eval}}}{\sqrt{2\delta\lvert\kappa_{\mathrm{rel}}\rvert}} \propto \delta^{-1/2}
\tag{10}
$$

while the orthogonal curve cross-gap stays uniformly $O(\delta_{\mathrm{eval}})$. Furthermore, rounding exact tangency endpoints ($\delta = 0$) to `binary64` perturbs normal clearance by $\sim \tfrac{1}{2}\operatorname{ulp}(a) \sim 0.04\text{--}0.5\ \mathrm{nanometers}$, which physically splits the rounded `binary64` problem into two roots separated by $3\text{--}15\ \mathrm{cm}$ (directly observed as $4.27\ \mathrm{cm}$ in Experiment 2b). Partitioning at $\sigma_c \in \mathcal{C}$ turns the ill-conditioned double-root search into two strictly monotone single-root brackets, and snapping a same-sign critical knot only when $d_\perp(\sigma_c) \le 20\ \mathrm{nanometers}$ eliminates false positives at genuine sub-micrometer misses.

![Multiplicity-2 tangency bifurcation error versus offset comparing Clairaut-Mercator and Naive Newton](assets/paper_fig2_tangency_bifurcation.svg)

### Theorem 4: Polar Accumulation versus Near-Polar Finiteness

A sharp topological dichotomy separates exact meridians from non-meridian geodesics against an oblique rhumb line ($\sin\alpha_r \neq 0$, $\cos\alpha_r \neq 0$):

1. **Exact meridian geodesics ($\sin\alpha_0 = 0$):** Passing through a pole produces a countably infinite sequence of intersections accumulating at the pole within finite rhumb arc length $\lvert s_r \rvert \le m(\pi/2)/\lvert\cos\alpha_r\rvert$, whereas any compact polar-free meridian segment has finitely many hits.
2. **Non-meridian geodesics ($\sin\alpha_0 > 0$):** Clairaut's relation bounds $\lvert\beta\rvert \le \tfrac{\pi}{2} - \alpha_0 < \tfrac{\pi}{2}$ and $\lvert\psi_g\rvert \le \psi(\phi_{\max}) < \infty$ uniformly on $\mathbb{R}$. Evaluating Eq. (3) from quadrant-exact $(\sin\phi, \cos\phi)$ keeps the Mercator residual uniformly well-conditioned down to sub-millimeter polar clearance ($\delta_{\mathrm{deg}} = 10^{-9\,\circ} \approx 111\ \mu\mathrm{m}$).

![Near-polar conditioning down to 111 micrometers from the North Pole across ellipsoids](assets/paper_fig3_near_polar_accuracy.svg)

### Theorem 5: Constant-Time Optimal Sheet Selection for Tightly Wound Spirals

When an unbounded rhumb line has near-parallel azimuth $\epsilon = \lvert\tfrac{\pi}{2} - \alpha_r\rvert \ll 1$ and originates outside the geodesic latitude band ($\lvert\phi_{r,0}\rvert > \phi_{\max}$), the globally closest intersection minimizing $J(s_g, s_r) = \lvert s_g \rvert + \lvert s_r \rvert$ occurs at wrap index $\lvert k^* \rvert = \Theta(\cot\epsilon)$ (e.g., $k^* = -84{,}636$ at $\epsilon_{\mathrm{deg}} = 10^{-5\,\circ}$).

Because smooth stationary points of $J(\sigma)$ satisfy $\lvert\cos\alpha_g\rvert = \lvert\cos\alpha_r\rvert = \sin\epsilon$, they lie at $\sigma_{\mathrm{opt}} = \sigma_v + \delta\sigma$ within $\delta\sigma = O(\epsilon)$ of a geodesic vertex $\sigma_v = \pm\tfrac{\pi}{2} + 2\pi m$. At the vertex $\psi_g'(\sigma_v) = 0$, so $\psi_g(\sigma_v + \delta\sigma) - \psi_g(\sigma_v) = O(\epsilon^2)$, and the continuous sheet index $K(\sigma) = F_0(\sigma)/(2\pi\cos\alpha_r)$ exhibits exact quadratic vertex cancellation:

$$
K(\sigma_v + \delta\sigma) - K(\sigma_v) = O(\epsilon) + \Theta(\epsilon^{-1})\cdot O(\epsilon^2) = O(\epsilon)
\tag{11}
$$

Consequently, evaluating an $O(1)$-cardinality candidate set around four anchor families — (1) same-latitude crossings $\phi_g = \phi_{r,0}$ (where $\cos\alpha_r$ cancels identically), (2) geodesic vertices $\sigma_2 = \pm\tfrac{\pi}{2} + 2\pi m$, (3) the geodesic origin $\sigma_{12} = 0$, and (4) Clairaut subinterval endpoints — provably contains the globally optimal wrap $k^*$ in **$O(1)$ time** instead of $\Theta(\cot\epsilon)$. Splitting $2\pi = \tau_{\mathrm{hi}} + \tau_{\mathrm{lo}}$ (`TWO_PI_HI + TWO_PI_LO`) preserves 106-bit longitudinal phase accuracy up to $\lvert k \rvert \le 4.5 \times 10^{15}$.

![Constant-time tightly wound spiral latency versus brute-force scan and batch throughput scaling](assets/paper_fig4_spiral_and_throughput.svg)

---

## 3. Experimental Validation Summary (84-Digit ODE Oracle)

All five experiments were validated against an independent 84-digit `decimal.Decimal` composite 32-point Gauss–Legendre ODE oracle (`paper/high_precision_oracle.py`, zero shared series with `dromic`; 32-pt vs. 64-pt self-consistency $1.2 \times 10^{-76}\ \mathrm{m}$ arc length and $0.0\ \mathrm{rad}$ longitude; $0.0\ \mathrm{nanometers}$ vs. independent 60-digit rhumb oracle; $3.57\ \mathrm{nanometers}$ vs. `pyproj.Geod` across 4 ellipsoids) on Python `3.12.16`, `dromic 0.7.0`, Windows 11, 32-core AMD64 (`avx2+fma`).

### Experiment 1: Multi-Root Completeness Across 6 Ellipsoids

| Ellipsoid | Backend | Exact Root Counts | Segment Max Pos Error | Segment Max Orthogonal Gap | Unbounded Max Pos Error | Shallowest Crossing |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **WGS84** ($1/298.26$) | Rust | **14 / 14** | `18.16 nanometers` | **`5.19 nanometers`** | `1.93 nanometers` | `7.00°` |
| **WGS84** ($1/298.26$) | NumPy | **14 / 14** | `18.16 nanometers` | **`2.95 nanometers`** | `2.79 nanometers` | `7.00°` |
| **GRS80** ($1/298.26$) | NumPy | **14 / 14** | `24.18 nanometers` | **`4.47 nanometers`** | `3.66 nanometers` | `7.00°` |
| **Mars** ($1/169.89$) | NumPy | **14 / 14** | `6.40 nanometers` | **`1.92 nanometers`** | `1.93 nanometers` | `7.02°` |
| **Sphere** ($f = 0$) | NumPy | **14 / 14** | `17.27 nanometers` | **`3.46 nanometers`** | `3.73 nanometers` | `6.96°` |
| **Oblate** ($f = +0.01$) | NumPy | **14 / 14** | `4.17 nanometers` | **`5.95 nanometers`** | `1.96 nanometers` | `7.06°` |
| **Prolate** ($f = -0.01$) | NumPy | **14 / 14** | `6.68 nanometers` | **`5.92 nanometers`** | `3.04 nanometers` | `6.87°` |

### Experiment 2: Multiplicity-2 Tangency Bifurcation (WGS84)

| Regime & Offset $\Delta\phi_{\mathrm{deg}}$ | Oracle $n$ | Root Sep. $\Delta s$ | `dromic` Rust | `dromic` Rust Gap | `dromic` Rust Pos | Naive Newton 1-Start | Naive Newton 5-Start |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Parallel $+10^{0}$ | 2 | `2,010.9 km` | **2 / 2** | `0.29 nanometers` | `0.62 nanometers` | `n = 0` (`F'=0` stall) | `n = 2`, `3.67 nanometers` |
| Parallel $+10^{-4}$ | 2 | `19.97 km` | **2 / 2** | `0.70 nanometers` | `304 nanometers` | `n = 0` (`F'=0` stall) | `n = 4`, `0.638 mm` |
| Parallel $+10^{-9}$ | 2 | `63.14 m` | **2 / 2** | `0.64 nanometers` | `0.086 mm` | `n = 1`, `31.57 m` | `n = 5`, **`31.57 m`** |
| Parallel $+10^{-12}$ | 2 | `1.996 m` | **2 / 2** | `0.23 nanometers` | `0.707 mm` | `n = 1`, `0.998 m` | `n = 5`, `3.59 m` |
| Parallel $-10^{-12}$ (miss) | 0 | — | **0 / 0** | `0.00 nanometers` | **0 false pos.** | `n = 1` (bogus) | `n = 5` (bogus) |
| Oblique $45^\circ$, $+10^{0}$ | 2 | `2,367.2 km` | **2 / 2** | `0.67 nanometers` | `3.11 nanometers` | `n = 1`, `5.11 nanometers` | `n = 2`, `2.69 µm` |
| Oblique $45^\circ$, $+10^{-12}$ | 2 | `2.344 m` | **2 / 2** | `0.91 nanometers` | `4.01 mm` | `n = 1`, `1.17 m` | `n = 5`, **`7.07 m`** |
| Oblique $45^\circ$, $0.0$ (rounded) | 2 | `4.27 cm` | `1` (NP: `2`) | `0.15 nanometers` | `21.3 mm` | `n = 1`, `21.3 mm` | `n = 5`, **`8.16 m`** |
| Oblique $45^\circ$, $-10^{-12}$ (miss) | 0 | — | **0 / 0** | `0.00 nanometers` | **0 false pos.** | `n = 1` (bogus) | `n = 5` (bogus) |

### Experiment 3: Near-Polar Conditioning (`168 / 168` Pass, `0` Anomalies)

- **Near-polar unbounded sweep ($\delta_{\mathrm{deg}} = 10^0 \to 10^{-9\,\circ}$, `111 km` down to `111 µm`, 160 evaluations):** max error **`0.780 nanometers`** on WGS84 (`0.000` diff between Rust and NumPy; `0.634 nanometers` at `111 µm`), **`0.807 nanometers`** on Oblate ($f = +0.01$), and **`0.775 nanometers`** on Prolate ($f = -0.01$).
- **Exact meridian geodesic segments (including over-the-pole, 8 evaluations):** max error **`0.594 nanometers`** (WGS84), **`1.479 nanometers`** (Oblate $+0.01$), and **`1.523 nanometers`** (Prolate $-0.01$).

### Experiment 4: Tightly Wound Out-of-Band Spirals (`12 / 12` Globally Optimal)

| $\epsilon_{\mathrm{deg}}$ | Optimal Sheet $k^*$ | Signed $s_r$ (km) | $s_r$ Error (ULP) | Perp Curve Error | Rust $O(1)$ | Brute-Force Scan | Speedup |
| :---: | :---: | ---: | :---: | :---: | ---: | ---: | :---: |
| `1e0` | `-1` | `42,867.3` | `1.64` | `0.37 nanometers` | `24.3 µs` | `3.1 µs` | `0.13x` |
| `1e-1` | `-9` | `340,599.3` | `0.13` | `0.41 nanometers` | `43.1 µs` | `5.0 µs` | `0.12x` |
| `1e-2` | `-85` | `3,154,825.2` | `0.23` | `0.49 nanometers` | `39.9 µs` | `31.8 µs` | `0.80x` |
| `1e-3` | `-847` | `31,363,702.2` | `1.62` | `0.25 nanometers` | `50.1 µs` | `315.1 µs` | `6.3x` |
| `1e-4` | `-8,464` | `313,337,386.8` | `0.51` | `1.00 nanometers` | `63.2 µs` | `3,092.3 µs` | `48.9x` |
| `1e-5` | **`-84,636`** | **`3,133,148,565.9`** | **`0.21`** | **`0.41 nanometers`** | **`59.8 µs`** | **`31,815.0 µs`** | **`532x`** |

### Experiment 5: Batch Throughput Scaling (32-Core AMD64 `avx2+fma`)

| Batch Size $N$ | Unbounded Rust 1T | Unbounded Rust MT | Unbounded NumPy 1T | Unb Speedup | Segment Rust 1T | Segment Rust MT | Segment NumPy 1T | Seg Speedup |
| ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| `1` | `0.0023 ms` | `0.0023 ms` | `0.091 ms` | `39.7x` | `0.0010 ms` | `0.0010 ms` | `0.044 ms` | `43.8x` |
| `10` | `0.0947 ms` | `0.0942 ms` | `4.072 ms` | `43.2x` | `0.0086 ms` | `0.0084 ms` | `0.497 ms` | `59.2x` |
| `100` | `0.6285 ms` | `0.6266 ms` | `23.920 ms` | `38.2x` | `0.0715 ms` | `0.0715 ms` | `4.841 ms` | `67.7x` |
| `1,000` | `6.3907 ms` | `0.9282 ms` | `238.541 ms` | `257.0x` | `0.7959 ms` | `0.0914 ms` | `48.226 ms` | `527.6x` |
| `10,000` | `63.762 ms` | `4.8086 ms` | `2,397.59 ms` | `498.6x` | `8.7470 ms` | `0.7804 ms` | `520.117 ms` | `666.5x` |
| `100,000` | `678.13 ms` | **`36.801 ms` (`2.72 M/s`)** | `24,960.2 ms` | **`678x`** | `81.832 ms` | **`5.4884 ms` (`18.22 M/s`)** | `4,921.67 ms` | **`897x`** |

### Pre-Release Hardening Ablation

Independent 84-digit ODE validation directly drove two production hardenings in `dromic 0.7.0`:

1. **Exact closed-form isometric latitude Eqs. (3a)–(3b):** Eliminated the `~11.3 nanometers` $O(n^7)$ truncation residual of the order-6 $C_{\chi\phi}$ series at $\lvert f \rvert = 0.01$, improving Experiment 1 worst-case position error by **`8.6x`** on Oblate (`35.68` $\to$ `4.17 nanometers`) and **`5.0x`** on Prolate (`33.10` $\to$ `6.68 nanometers`).
2. **`20 nanometers` tangency snap ceiling (`TANGENT_SNAP_TOL_M`):** Tightening the critical-knot snap from `1,000 nanometers` to `20 nanometers` eliminated false positives on genuine `111 nanometers` misses ($\Delta\phi_{\mathrm{deg}} = -10^{-12\,\circ}$) while staying $> 50\times$ above true `binary64` tangency noise (`0.15–1.5 nanometers`).

---

## 4. Reproducibility and Citation

Every number, table, and vector figure can be reproduced verbatim from a clean checkout:

```bash
pip install "dromic[rust]"
python paper/run_experiments.py      # regenerates paper/results.json (~175 s)
python paper/generate_figures.py     # regenerates all 4 SVGs in docs/assets/
```

To cite the manuscript or software:

```bibtex
@misc{dromic2026loxodrome,
  author       = {{dromic contributors}},
  title        = {Exact Ellipsoidal Loxodrome--Orthodrome Intersections via Clairaut Critical-Point Partitioning and Unwrapped Mercator Coordinates},
  year         = {2026},
  howpublished = {\url{https://github.com/that-github-user/dromic/blob/main/paper/loxodrome_orthodrome_intersection.tex}},
  note         = {Reference implementation in dromic 0.7.0 (MIT License)}
}
```

### Related Documentation

- [Mathematical Derivation & GeographicLib Provenance](derivation.md) — Full auxiliary-latitude, Karney (2013) geodesic, and Karney (2024b) rhumb-polygon derivation.
- [API Reference](api.md) — Signatures for `geodesic_rhumb_intersect`, `geodesic_rhumb_segment_intersect`, and `geodesic_rhumb_segment_intersections`.
- [Accuracy & Benchmark Report](accuracy.md) — Complete 1.2M-pair WGS84 and cross-ISA benchmark tables.
