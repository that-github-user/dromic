---
title: Mathematical Formulation & Derivation
description: Mathematical formulation of sixth-order ellipsoidal rhumb-line, Karney geodesic, polygon area, and loxodrome–orthodrome intersection solvers in dromic.
---

# Mathematical Formulation and Algorithmic Derivation

This document presents the mathematical formulation of the ellipsoidal rhumb-line (loxodrome), geodesic (orthodrome), and spatial geometry solvers implemented in `dromic` (`v1.2.0`), together with their numerical conditioning guarantees, attribution of classical versus original results, and module-level provenance. All $O(n^6)$ series coefficients are derived symbolically from first principles in exact rational arithmetic (`fractions.Fraction`) and verified bit-for-bit against both Python and Rust implementations by `scripts/derive_coeffs.py --check`. For the complete proofs, experimental suites, and machine-checked verification companions, see the [Two Geodesics & Karney's Conjecture Companion](two-geodesics.md) ([PDF](https://that-github-user.github.io/dromic/paper/two_geodesics.pdf) · [Lean 4](https://github.com/that-github-user/dromic/tree/main/paper/lean)) and the [Loxodrome–Orthodrome Web Companion](loxodrome-orthodrome.md) ([PDF](https://that-github-user.github.io/dromic/paper/loxodrome_orthodrome_intersection.pdf) · [`paper/loxodrome_orthodrome_intersection.tex`](https://github.com/that-github-user/dromic/blob/main/paper/loxodrome_orthodrome_intersection.tex)) [13].

## Scope and Contributions

### Classical Foundations

Sections 1–5.1, 6.3, and 6.4 build explicitly upon established classical and modern geodetic theory:

- **Auxiliary-sphere geodesic invariants and azimuth rates:** Clairaut's ellipsoidal geodesic invariant $\cos\beta\sin\alpha_g = \sin\alpha_0$ and the classical ellipsoidal azimuth-rate identity $d\alpha_g / d\Lambda_g = \sin\phi$ (Sjöberg [5, Eq. (18c)], [6–7]).
- **Loxodrome geometry:** Finite polar arc length and geodesic curvature $\kappa_g(\gamma_r) = -\sin\phi\sin\alpha_r / R_\parallel(\phi)$ of ellipsoidal loxodromes (Snyder [9], Alexander [8]).
- **Sixth-order series and compensated algorithms:** Karney's sixth-order auxiliary-latitude series and `AuxAngle` unit-vector representation (Karney 2024a [1]), sixth-order rhumb-area Fourier integrals and $2 \times 2$ divided-difference Clenshaw recurrences (Karney 2024b [2]), order-6 ellipsoidal geodesic integral tables, near-antipodal `Astroid` starter, and 106-bit polygon-area accumulation (Karney 2013 [3]), the proximity objective $J(s_g, s_r) = \lvert s_g \rvert + \lvert s_r \rvert$ (Karney 2024c [10]), and GeographicLib v2.4 [11].
- **Error-free arithmetic and bounded-curvature geometry:** Dekker's error-free floating-point transformations [12] and Schur's Bow Lemma [4].

### Original Contributions in `dromic`

Within that foundation, `dromic` contributes seven original applied-mathematical and algorithmic developments documented in Sections 5.1–5.6, 6, and 7:

1. **Ellipsoidal Loxodrome–Orthodrome Intersection Theory and a Unified Four-Mode Solver without Newton Steps (Section 6.3, [13]):** Eight analytical results. These are flattening- and sheet-independent Clairaut critical-point partitioning (Theorem 1 and Remark 1), the sharp $\le 3$ crossing bound for shortest segments and its local cubic equatorial-inflection sharpness proof for all $f < 1$ (Theorem 2(b)–(c)), local quadratic tangency-splitting and cubic equatorial-inflection conditioning laws paired with $20\ \mathrm{nanometers}$ backward-error snap-band semantics (Proposition 3), the polar dichotomy between exact-meridian accumulation and near-polar uniform finiteness (Theorem 4), global existence with a stopping bound that certifies the closest crossing for $\lvert f \rvert \le 0.01$ with explicit meridian, equatorial, and parallel exclusions (Theorem 5), the first-integer rule that leaves one candidate sheet on each piece of the geodesic and at most $44$ pieces for every loxodrome (Theorem 6), and crossings as quotients of two finite sums over $16$ points of the geodesic with an error below $10^{-16}$ rad for all geodesics and all loxodromes (Proposition 7 and Theorem 8), and a single step from one point of the geodesic whose error two checks prove to be below $9 \times 10^{-18}$ rad before the step is taken (Theorem 9). Together with compensated sheet arithmetic (Remark 2) and exact $\ell_2$-optimal near-polar arc-length switching they cover finite segments, unbounded closest crossings, forward next-crossing queries, and bounded arc-length enumeration. The derivatives of every crossing with respect to all given numbers are closed formulas of the crossing (Theorem 10). On ellipsoids like the Earth the search for the closest crossing ends after half a revolution, with two exceptions (Theorem 12), and a single evaluation of both curves turns a place with five correct digits into the crossing (Theorem 11). These results and Theorems 13 to 16 were added after [13].
2. **Geodesic between Two Points without Iteration (Section 5.4):** For all flattenings $0 < f \le 1/290$, WGS84 included, one geodesic at an explicit place next to the solution gives the length and both azimuths. Pairs next to the antipode need a second geodesic. In exact arithmetic the errors of the longitude and of the length are below $3 \times 10^{-18}$ rad and $3 \times 10^{-18}$ (relative) for one geodesic, and below $10^{-18}$ rad and $10^{-21}$ for two geodesics, which serve all pairs of points.
3. **Crossings of Two Curves of the Same Kind and Distances from Curves (Sections 6.1 and 6.2):** For two geodesics, and for the distance from a geodesic or a loxodrome, there is one equation in one unknown whose slope has a closed form. For two geodesics two samples are enough, and for $0 < f \le 1/290$ the errors of both lengths are below $4 \times 10^{-23}\,a$ in exact arithmetic, however small the angle is. All crossings within given lengths follow from a comparison of integers, because two passes through a hemisphere cross if and only if their ends interlace on the equator (Theorem 25). The distance between two crossings has a sharp bound, which proves a conjecture of Karney [10] on the crossing of two segments for all ellipsoids with $b \le 2a$ (Theorem 27). For all longer ones it is false (Theorem 28). Two or three geodesics give the nearest point of a geodesic, and two give that of a loxodrome, except next to the poles of these curves. Two loxodromes cross at a point with a closed form in the Mercator plane. A rule selects the nearest crossing among any number of revolutions, and two sums of six terms lead back to WGS84 with an error below $2.2 \times 10^{-18}$ rad. In lists of segments, great circles close to the geodesics show which pairs are apart before any geodesic is computed.
4. **Lockstep Cross-ISA SIMD and Horner/Clenshaw Fusion for Karney (2013) Geodesics (Section 5.2):** Combining a fused reduced-length Clenshaw series $D_l(\varepsilon) = A_1 C_{1l}(\varepsilon) - A_2 C_{2l}(\varepsilon)$, trigonometric-free homogeneous unit-vector Newton rotations, paired Montgomery batch inversion, and 80-digit-verified minimax transcendentals ($\le 0.583\ \mathrm{ULP}$) yields $0\ \mathrm{ULP}$ bit-identity across `Scalar`, `NEON`, `AVX2+FMA`, and `AVX-512` at `float64` precision.
5. **Pure-Functional Differentiable Array API Geodesic and Rhumb Solvers (Sections 5.3, 5.5, 5.6, and 7):** Strictly functional Python Array API 2023.12 engines, which serve JAX and, through an adapter, PyTorch. For $0 < f \le 1/290$, WGS84 included, one formula with two geodesics serves all pairs of points without iteration, and its derivatives come from the last geodesic alone. In exact arithmetic the error of the longitude is below $10^{-18}$ rad and the relative error of the length is below $10^{-21}$. On spheres the same geodesic follows in closed form. Flattenings below $0$ and above $1/290$ use Karney (2013) with a branchless closed-form Cardano/trigonometric `Astroid` cubic resolvent and a fixed-count 12-iteration masked Newton with division-free bisection safeguards. Double-`where` singular and state-sanitization VJP guards prevent `NaN` in reverse-mode automatic differentiation there. The formulas for rhumb lines and for the direct problems need no special cases, so that their derivatives are exact for parallels, meridians, and the equator, too. For PyTorch tensors in main memory the NumPy and Rust engines supply all results together with exact slopes in closed form.
6. **Zero-False-Pruning Ellipsoidal Polyline Bounds (Section 6.4):** Synthesizing the exact 3-D prolate-spheroid locus of a rectifiable curve of length $L$ with Schur's Bow Lemma ($R_{\min} = b^2 / a$) yields a closed-form ECEF sagitta lower bound for geodesic polylines (without invoking geodesic inverse solvers on pruned legs) and an exact leg-length sagitta bound for spiraling polar rhumb polylines.
7. **Edge-Case Safeguards for Ellipsoidal Geodesics and Derived Geometry (Sections 5.1, 6.1–6.2):** Prolate ($f < 0$) inverse radicand clamping in $\Lambda_{12}$ (eliminating 1-ULP domain `NaN`s) and exact Clenshaw-free spherical ($f = 0$) fast paths; an explicit nearest-point rule for cross-track distances from long segments and a $10^{-12}\ \mathrm{rad}$ oblique-spiral polar pullback; and great-circle collinearity rejection (invariant to polar longitude degeneracy) for geodesic intersections.

---

## Notation and Reference Quantities

All symbols below are unified across this document, [Conventions & Recipes](conventions.md), [Accuracy & Benchmarks](accuracy.md), [Loxodrome–Orthodrome Intersections](loxodrome-orthodrome.md), and Table 1 of the standalone manuscript [13]. Internal analytical angles ($\phi, \beta, \chi, \mu, \xi, \lambda, \Lambda, \alpha_g, \alpha_r, \alpha_0, \sigma, \omega$) are expressed in **radians** throughout; degree-valued API inputs and outputs carry the subscript $\mathrm{deg}$ (e.g., $\phi_{\mathrm{deg}}, \lambda_{\mathrm{deg}}, \alpha_{\mathrm{deg}}, \Delta\lambda_{\mathrm{deg}}$).

| Symbol | Definition | WGS84 Value / Domain |
| :--- | :--- | :--- |
| $\mathcal{E}(a, f)$ | Ellipsoid of revolution with equatorial semi-major axis $a > 0$ and flattening $f$ | $a = 6\,378\,137.0\ \mathrm{m}$, $1/f = 298.257223563$; $f < 1$ (theorems), $\lvert f \rvert \le 0.01$ (order-6 solvers) |
| $b$ | Polar semi-minor axis, $b = a(1 - f)$ | $b \approx 6\,356\,752.314245\ \mathrm{m}$ |
| $e,\; e',\; \tilde{e}$ | First eccentricity ($e^2 = f(2 - f)$), second eccentricity ($e'^2 = e^2 / (1 - e^2)$), and prolate parameter $\tilde{e} = \sqrt{-e^2}$ ($f < 0$) | $e^2 \approx 6.69437999014 \times 10^{-3}$ |
| $n$ | Third flattening, $n = f / (2 - f)$ | $n \approx 1.67922038638 \times 10^{-3}$ |
| $R_q$ | Rectifying radius of the meridian ellipse | $R_q \approx 6\,367\,449.145823415\ \mathrm{m}$ |
| $M(\phi),\; N(\phi),\; R_\parallel(\phi)$ | Meridional radius of curvature, prime-vertical radius of curvature, and parallel circle radius $N(\phi)\cos\phi = a\cos\beta$ | meters ($\mathrm{m}$) |
| $m(\phi),\; \Delta m_{12},\; \bar{R}$ | Meridional arc length from the equator ($R_q\mu(\phi)$), meridional arc increment $m(\phi_2) - m(\phi_1) = R_q\mu_{12}$ (Sec. 6.3.9; written $m_{12}$ in [13]), and divided-difference mean parallel radius $R_q\lvert\mu_{12}/\psi_{12}\rvert = \Delta m_{12}/\psi_{12}$ | meters ($\mathrm{m}$) |
| $c^2,\; A_0$ | Authalic radius squared and total ellipsoid surface area $4\pi c^2$ | $c^2 \approx 4.0589732499 \times 10^{13}\ \mathrm{m}^2$, $A_0 \approx 5.1006562172 \times 10^{14}\ \mathrm{m}^2$ |
| $R_1,\; R_{\min}$ | IUGG mean radius $(2a + b)/3$ and polar radius of curvature $b^2/a$ | $R_1 \approx 6\,371\,008.7714\ \mathrm{m}$, $R_{\min} \approx 6\,335\,439.327\ \mathrm{m}$ |
| $\phi,\; \beta,\; \chi,\; \mu,\; \xi$ | Geodetic, parametric (reduced), conformal, rectifying, and authalic latitudes | $[-\pi/2,\; +\pi/2]\ \mathrm{rad}$ |
| $\psi$ | Mercator isometric latitude, $\psi = \operatorname{asinh}(\tan\chi)$ (exact closed form in Section 6.3) | $(-\infty,\; +\infty)$ |
| $(y_\eta,\; x_\eta)$ | Unit-vector (`AuxAngle`) representation $(\sin\eta,\; \cos\eta)$ of latitude $\eta$ | $y_\eta^2 + x_\eta^2 = 1$, $x_\eta \ge 0$ |
| $\lambda,\; \lambda_{12},\; \Lambda$ | Wrapped longitude, shortest longitude increment, and continuous unwrapped longitude ($\Lambda_g, \Lambda_r$ along geodesic and loxodrome) | $\lambda \in [-\pi,\; \pi)$ (`dromic` outputs; $(-\pi, \pi]$ in Karney `AngNormalize`), $\Lambda \in \mathbb{R}$ |
| $\alpha_g,\; \alpha_r,\; \alpha_0$ | Clockwise azimuth from true North along geodesic $\gamma_g$, loxodrome $\gamma_r$, and northward equatorial crossing | $\alpha_g, \alpha_r \in [0,\; 2\pi)$ (or $(-\pi, \pi]$), $\alpha_0 \in [-\pi/2,\; \pi/2]$ |
| $\alpha,\; \alpha_{12},\; \alpha_1,\; \alpha_2$ | General single-curve forward azimuth and segment endpoint azimuths | $[0,\; 2\pi)\ \mathrm{rad}$ |
| $\sigma,\; \sigma_1,\; \sigma_{12},\; \omega$ | Auxiliary-sphere arc length from northward equatorial crossing, initial arc, arc increment, and spherical longitude | $\sigma, \sigma_{12} \in \mathbb{R}$ |
| $k,\; k_{\mathrm{geod}}^2,\; \varepsilon$ | Unwrapped Mercator sheet wrap index ($k \in \mathbb{Z}$), Karney's auxiliary parameter $e'^2\cos^2\alpha_0$, and Karney expansion parameter | $k \in \mathbb{Z}$, $\lvert \varepsilon \rvert \ll 1$ |
| $F_k(\sigma_{12}),\; K(\sigma)$ | Mercator sheet residual on sheet $k$ and continuous sheet coordinate $F_0(\sigma) / (2\pi\cos\alpha_r)$ | $\mathbb{R}$ |
| $q,\; \theta_c,\; \mathcal{C}$ | Clairaut ratio $\tan\alpha_0\cot\alpha_r$, critical angle $\arccos(q) \in (0, \pi)$, and set of interior critical points | $q \in \mathbb{R}$, $\mathcal{C} \subset (\sigma_{\mathrm{lo}}, \sigma_{\mathrm{hi}})$ |
| $s,\; s_{12},\; s_g,\; s_r,\; m_{12},\; L,\; J$ | Arc length, leg length, signed geodesic/loxodrome arc lengths, geodesic reduced length $m_{12}$ (Sec. 5, e.g., Eq. (25b); distinct from meridional arc increment $\Delta m_{12}$), segment length, and proximity objective $J = \lvert s_g \rvert + \lvert s_r \rvert$ | meters ($\mathrm{m}$) |
| $S_{12}$ | Signed ellipsoidal area under a geodesic or rhumb segment | square meters ($\mathrm{m}^2$) |
| $\epsilon$ | Loxodrome bearing clearance from due East/West, $\epsilon = \lvert\pi/2 - \lvert\alpha_r\rvert\rvert = \arcsin\lvert\cos\alpha_r\rvert$ | $(0,\; \pi/2]\ \mathrm{rad}$ |
| $\delta$ | Normal tangency clearance ($\delta > 0$, meters) or polar clearance ($\phi_{\max,\mathrm{deg}} = 90^\circ - \delta_{\mathrm{deg}}$) | $> 0$ |
| $\tau_{\mathrm{snap}},\; \tau_{\mathrm{seg}},\; \tau_{\mathrm{next}},\; \tau_{\mathrm{dedup}}$ | Backward-error tangency snap ($20\ \mathrm{nanometers}$), segment/within endpoint ($10^{-6}\ \mathrm{m}$), next-crossing ($3 \cdot 10^{-8}\ \mathrm{m}$), and deduplication ($10^{-5}\ \mathrm{m}$) tolerances | meters ($\mathrm{m}$) |
| $\varepsilon_m$ | IEEE 754 binary64 machine epsilon | $2^{-52} \approx 2.220446 \times 10^{-16}$ |

---

## 1. Reference Ellipsoid Geometry and Sixth-Order Series

An ellipsoid of revolution $\mathcal{E}(a, f)$ is parameterized by its equatorial semi-major axis $a > 0$ and flattening $f$ ($f < 1$ for all geometric theorems in Section 6.3, and $\lvert f \rvert \le 0.01$ in the order-6 numerical solvers, encompassing oblate $f > 0$, spherical $f = 0$, and prolate $f < 0$ bodies). Following Karney [1], the derived ellipsoid parameters and principal curvature radii are:

$$
n = \frac{f}{2 - f}
\tag{1a}
$$

$$
b = a(1 - f)
\tag{1b}
$$

$$
e^2 = f(2 - f)
\tag{1c}
$$

$$
e'^2 = \frac{e^2}{1 - e^2}
\tag{1d}
$$

$$
M(\phi) = \frac{a(1 - e^2)}{(1 - e^2\sin^2\phi)^{3/2}}
\tag{1e}
$$

$$
N(\phi) = \frac{a}{(1 - e^2\sin^2\phi)^{1/2}}
\tag{1f}
$$

$$
R_\parallel(\phi) = N(\phi)\cos\phi = a\cos\beta
\tag{1g}
$$

where the parametric (reduced) latitude $\beta$ satisfies $\tan\beta = (1 - f)\tan\phi$. The identity $R_\parallel(\phi) = a\cos\beta$ in Eq. (1g) holds identically across oblate, spherical, and prolate ellipsoids.

The third flattening $n$ yields symmetric series expansions for both oblate ($f > 0$) and prolate ($f < 0$) ellipsoids. The rectifying radius $R_q$, defined such that the quarter-meridian arc length equals $(\pi/2) R_q$, is evaluated to $O(n^8)$ [1, Eq. (24)]:

$$
R_q = \frac{a}{1 + n}\left(1 + \frac{n^2}{4} + \frac{n^4}{64} + \frac{n^6}{256} + \frac{25\,n^8}{16384}\right)
\tag{2}
$$

Any conversion between auxiliary latitudes $\eta \in \{\phi, \chi, \mu\}$ and $\zeta \in \{\phi, \chi, \mu\}$ admits a rapidly convergent odd sine perturbation $S_{\zeta\eta}(\eta)$ of truncation order $6$:

$$
\zeta(\eta) = \eta + S_{\zeta\eta}(\eta) = \eta + \sum_{l=1}^{6} C_{\zeta\eta,\,l}(n)\,\sin(2l\eta)
\tag{3a}
$$

$$
C_{\zeta\eta,\,l}(n) = \sum_{j=l}^{6} c_{\zeta\eta,\,l,j}\,n^j
\tag{3b}
$$

where the six rational coefficient triangles $c_{\zeta\eta,\,l,j} \in \mathbb{Q}$ correspond to the six ordered pairs $(\chi,\phi)$, $(\phi,\chi)$, $(\mu,\phi)$, $(\phi,\mu)$, $(\mu,\chi)$, and $(\chi,\mu)$.

**Truncation Error and Spherical Limit.** On WGS84, $a n^7 \approx 0.24\ \mathrm{picometers} \ll 1\ \mathrm{nanometer}$ ($10^{-9}\ \mathrm{m}$), so sixth-order truncation lies more than four orders of magnitude below a single IEEE 754 `float64` unit in the last place (ULP) at planetary distances ($1\ \mathrm{ULP} \approx 3.73\ \mathrm{nanometers}$ at $20\,000\ \mathrm{km}$), eliminating elliptic integrals and iterative inversions entirely. Across arbitrary ellipsoids with $\lvert f \rvert \le 0.01$, $O(n^6)$ truncation remains bounded within $68.9\ \mathrm{nanometers}$ for standard rhumb/geodesic conversions (and for loxodrome–orthodrome intersections, the closed-form isometric latitude in Section 6.3.1 removes the $9.5\ \mathrm{nanometers}$ $C_{\chi\phi}$ truncation floor completely). In the exact spherical limit ($f = 0$), all coefficients vanish identically ($\beta = \chi = \mu = \xi = \phi$ and $R_q = c = a$), and both rhumb and geodesic solvers dispatch to exact Clenshaw-free spherical paths.

---

## 2. Degree-Exact Trigonometry and Error-Free Angle Reduction

Standard radian conversion $\phi_{\mathrm{deg}} \mapsto \phi_{\mathrm{deg}} \cdot (\pi/180)$ loses up to 11 significand bits near the poles ($\lvert \phi_{\mathrm{deg}} \rvert \to 90^\circ$) because $\pi/2$ is inexact in binary floating-point. To retain full 53-bit precision up to the poles and exact symmetries at cardinal bearings, `dromic` adopts the degree-exact primitives of GeographicLib [1, 11].

### 2.1 Co-Latitude Folding (`sincosd_lat`)

For $\phi_{\mathrm{deg}} \in [-90^\circ, 90^\circ]$, latitudes with $\lvert \phi_{\mathrm{deg}} \rvert > 45^\circ$ are evaluated through exact co-latitude reduction, defining the operator $\operatorname{sincosd}_{\mathrm{lat}}(\phi_{\mathrm{deg}}) = (\sin\phi,\; \cos\phi)$:

$$
(\sin\phi,\; \cos\phi) =
\begin{cases}
\bigl(\sin(\phi_{\mathrm{deg}}\,\pi/180),\; \cos(\phi_{\mathrm{deg}}\,\pi/180)\bigr), & \lvert \phi_{\mathrm{deg}} \rvert \le 45^\circ, \\[6pt]
\bigl(\operatorname{sgn}(\phi_{\mathrm{deg}})\cos\theta,\; \sin\theta\bigr), & \lvert \phi_{\mathrm{deg}} \rvert > 45^\circ,
\end{cases}
\tag{4}
$$

where $\theta = (90^\circ - \lvert \phi_{\mathrm{deg}} \rvert)(\pi/180)$ is the co-latitude in radians. This guarantees $\cos(\pm 90^\circ) = 0$ identically and preserves all 53 mantissa bits of $\cos\phi$ down to $(90 - 10^{-10})^\circ$.

### 2.2 Four-Quadrant Azimuth Reduction and Octant `atan2d`

Arbitrary bearings $\alpha_{\mathrm{deg}}$ are reduced modulo $360^\circ$ into $[-45^\circ, 45^\circ]$ with quadrant tracking ($\operatorname{sincosd}(\alpha_{\mathrm{deg}})$) so cardinal bearings ($0^\circ, 90^\circ, 180^\circ, 270^\circ$) yield exact $0$ and $\pm 1$. Inverse tangents $\operatorname{atan2d}(y, x)$ are folded into the first octant $[0^\circ, 45^\circ]$ before scaling by $180/\pi$, eliminating axis asymmetries.

### 2.3 Error-Free Angular Difference (`AngDiff`) and Exact Wrapping

Shortest degree-valued longitude differences $\Delta\lambda_{\mathrm{deg}} \in [-180^\circ, 180^\circ]$ are computed via IEEE 754 round-half-to-even remainder $\operatorname{rem}_{360}(x) \in [-180^\circ, 180^\circ]$ combined with Knuth's error-free $\operatorname{TwoSum}$ transformation [1]:

$$
(w,\; t) = \operatorname{TwoSum}\!\bigl(\operatorname{rem}_{360}(\lambda_{2,\mathrm{deg}}),\; -\operatorname{rem}_{360}(\lambda_{1,\mathrm{deg}})\bigr)
\tag{5a}
$$

$$
\Delta\lambda_{\mathrm{deg}} = \operatorname{rem}_{360}(w) + t
\tag{5b}
$$

Output longitudes are normalized by $\operatorname{wrap}_{180}$ into $[-180^\circ, 180^\circ)$ (canonicalizing $-0.0 \mapsto +0.0$), preserving all 53 significand bits for inputs already in $[-180^\circ, 180^\circ)$ and remaining exact up to $\pm 1.797 \times 10^{308}$ (`±DBL_MAX`). In direct rhumb longitude updates, both $\lambda_{1,\mathrm{deg}}$ and the longitude increment are reduced prior to summation to prevent catastrophic cancellation under multi-revolution offsets.

---

## 3. Normalized Auxiliary Angles, Clenshaw Summation, and Divided-Difference Clenshaw

### 3.1 Unit-Vector Auxiliary Conversion

Rather than storing scalar latitudes $\eta$, intermediate conversions represent every auxiliary latitude as a normalized two-dimensional vector $(y_\eta, x_\eta) = (\sin\eta, \cos\eta)$ (`AuxAngle` [1, Section 6, Eqs. (38)–(43)]). Writing $C_l \equiv C_{\zeta\eta,\,l}(n)$ for brevity, the Clenshaw recurrence parameter $u$, backward recurrence iterates $b_j$, and sine-series perturbation $\Delta\eta = S_{\zeta\eta}(\eta)$ are evaluated as:

$$
u = 2\cos(2\eta) = 2(x_\eta - y_\eta)(x_\eta + y_\eta)
\tag{6a}
$$

$$
b_5 = u\,C_6 + C_5
\tag{6b}
$$

$$
b_4 = u\,b_5 + (C_4 - C_6)
\tag{6c}
$$

$$
b_j = u\,b_{j+1} - b_{j+2} + C_j \qquad (j = 3, 2, 1)
\tag{6d}
$$

$$
\Delta\eta = (2\,x_\eta y_\eta)\,b_1 = \sum_{l=1}^{6} C_l\sin(2l\eta)
\tag{6e}
$$

Because Eq. (6e) retains the explicit factor $x_\eta = \cos\eta$, polar underflow is avoided. On WGS84, $\lvert \Delta\eta \rvert \le 2n \approx 3.36 \times 10^{-3}\ \mathrm{rad}$, so $(\sin\Delta\eta, \cos\Delta\eta)$ are evaluated to $< 0.01\ \mathrm{ULP}$ by degree-5/4 Taylor polynomials in $(\Delta\eta)^2$ without transcendental calls, followed by the orthogonal rotation to $(y_\zeta, x_\zeta)$:

$$
y_\zeta = y_\eta\cos\Delta\eta + x_\eta\sin\Delta\eta
\tag{7a}
$$

$$
x_\zeta = x_\eta\cos\Delta\eta - y_\eta\sin\Delta\eta
\tag{7b}
$$

### 3.2 Divided-Difference Clenshaw Recurrence (`DClenshaw`)

For closely spaced latitudes ($\eta_2 \approx \eta_1$), directly subtracting $S_{\zeta\eta}(\eta_2) - S_{\zeta\eta}(\eta_1)$ suffers severe cancellation. Following Karney [2, Appendix B], `dromic` evaluates the divided difference of $S(\eta) \equiv S_{\zeta\eta}(\eta)$:

$$
\Delta[S](\eta_1, \eta_2) = \frac{S(\eta_2) - S(\eta_1)}{\eta_2 - \eta_1} = \sum_{l=1}^{6} C_l\,\frac{\sin(2l\eta_2) - \sin(2l\eta_1)}{\eta_2 - \eta_1}
\tag{8}
$$

via a $2 \times 2$ matrix Clenshaw recurrence operating on mean and divided-difference pairs $(\bar{A}, \Delta A)$. Letting $h = \eta_2 - \eta_1$ denote the latitude difference, the product rules are exact:

$$
\overline{AB} = \bar{A}\bar{B} + \frac{h^2}{4}(\Delta A)(\Delta B)
\tag{9a}
$$

$$
\Delta(AB) = \bar{A}(\Delta B) + (\Delta A)\bar{B}
\tag{9b}
$$

The base factor $\operatorname{dsinc}(h) = \sin(h)/h$ is evaluated algebraically as $(y_{\eta 2} x_{\eta 1} - y_{\eta 1} x_{\eta 2})/h$ for $\lvert h \rvert \ge 0.05$ and by its sixth-order Maclaurin polynomial $1 - h^2/6 + h^4/120 - h^6/5040$ for $\lvert h \rvert < 0.05$, transitioning smoothly to the exact derivative $S'(\eta_1)$ as $h \to 0$. The same $2 \times 2$ matrix recurrence evaluates even-cosine divided differences $\Delta[C](\eta_1, \eta_2)$ for rhumb polygon areas (Section 4.3) by finalizing with $(\bar{u}\,\Delta b_1 + (\Delta u)\,\bar{b}_1)/2 - \Delta b_2$.

---

## 4. Ellipsoidal Rhumb-Line (Loxodrome) Solvers

A rhumb line (loxodrome) maintains a constant azimuth $\alpha_{12}$ with respect to all meridians, obeying $d\Lambda / d\psi = \tan\alpha_{12}$ and $ds = R_q\,\sec\alpha_{12}\,d\mu$.

### 4.1 Inverse Problem

Given endpoints $(\phi_{1,\mathrm{deg}}, \lambda_{1,\mathrm{deg}})$ and $(\phi_{2,\mathrm{deg}}, \lambda_{2,\mathrm{deg}})$, the inverse formulation [2, Eqs. (7)–(12)] proceeds without cancellation at all scales.

**Step 1 — Pre-Trigonometric Coordinate Differences.** Subtract degree coordinates prior to trigonometry and convert to radians (using Eqs. (5a)–(5b) for $\Delta\lambda_{\mathrm{deg}}$):

$$
\phi_{12} = (\phi_{2,\mathrm{deg}} - \phi_{1,\mathrm{deg}})\frac{\pi}{180}
\tag{10a}
$$

$$
\lambda_{12} = \Delta\lambda_{\mathrm{deg}}\frac{\pi}{180}
\tag{10b}
$$

**Step 2 — Conformal Cosines and Shared Divided-Difference Clenshaw.** Evaluate $(y_{\phi i}, x_{\phi i}) = \operatorname{sincosd}_{\mathrm{lat}}(\phi_{i,\mathrm{deg}})$ via Eq. (4) and $x_{\chi i} = \cos\chi_i$ via Eqs. (6a)–(7b). A shared $2 \times 2$ `DClenshaw` pass (Eqs. (8)–(9b)) over $(\phi_1, \phi_2)$ yields both conformal and rectifying latitude differences simultaneously:

$$
\chi_{12} = \phi_{12}\bigl(1 + \Delta[S_{\chi\phi}](\phi_1, \phi_2)\bigr)
\tag{11a}
$$

$$
\mu_{12} = \phi_{12}\bigl(1 + \Delta[S_{\mu\phi}](\phi_1, \phi_2)\bigr)
\tag{11b}
$$

**Step 3 — Cancellation-Free Isometric Latitude Difference.** Using the identity $\sinh(\psi_2 - \psi_1) = (\sec\chi_1 + \sec\chi_2)\tan(\chi_{12}/2)$ avoids subtracting diverging logarithms near the poles and nearly equal values near the equator:

$$
\psi_{12} = \operatorname{asinh}\!\left(\left(\frac{1}{x_{\chi 1}} + \frac{1}{x_{\chi 2}}\right)\tan\frac{\chi_{12}}{2}\right)
\tag{12}
$$

In the spherical limit ($f = 0$), Eq. (12) reduces directly to $\chi_{12} = \mu_{12} = \phi_{12}$ and $x_{\chi i} = x_{\phi i}$.

**Step 4 — Azimuth and Piecewise-Exact Distance.** With parallel radius $R_\parallel(\phi_1) = a\,x_{\phi 1} / \sqrt{1 - e^2 y_{\phi 1}^2}$ from Eq. (1g), the degree-valued course $\alpha_{12,\mathrm{deg}} \in [0^\circ, 360^\circ)$ and surface distance $s_{12}$ separate into exact parallel, polar, and general oblique branches:

$$
\alpha_{12,\mathrm{deg}} = \operatorname{atan2d}(\lambda_{12},\; \psi_{12}) \bmod 360^\circ
\tag{13a}
$$

$$
s_{12} =
\begin{cases}
R_\parallel(\phi_1)\,\lvert \lambda_{12} \rvert, & \lvert \phi_{12} \rvert < 10^{-100} \;\text{ or }\; \psi_{12} = 0 \quad \text{(parallel)}, \\[8pt]
R_q\,\lvert \mu_{12} \rvert, & x_{\phi 1} = 0 \;\text{ or }\; x_{\phi 2} = 0 \quad \text{(polar endpoint)}, \\[8pt]
R_q\,\sqrt{\lambda_{12}^2 + \psi_{12}^2}\,\left\lvert \dfrac{\mu_{12}}{\psi_{12}} \right\rvert, & \text{otherwise}.
\end{cases}
\tag{13b}
$$

### 4.2 Direct Problem

Given origin $(\phi_{1,\mathrm{deg}}, \lambda_{1,\mathrm{deg}})$, course $\alpha_{\mathrm{deg}}$, and signed distance $s_{12}$ [2, Eq. (13)]:

**Step 1 — Rectifying Increment.** Compute $(s_\alpha, c_\alpha) = \operatorname{sincosd}(\alpha_{\mathrm{deg}})$, $(y_{\phi 1}, x_{\phi 1}) = \operatorname{sincosd}_{\mathrm{lat}}(\phi_{1,\mathrm{deg}})$ via Eq. (4), and $(y_{\mu 1}, x_{\mu 1})$ via $C_{\mu\phi}$. The rectifying latitude increment is:

$$
\mu_{12} = \frac{s_{12}\,c_\alpha}{R_q}
\tag{14}
$$

**Step 2 — Pole-Overshoot Guard.** With $\mu_1 = \operatorname{atan2}(y_{\mu 1}, x_{\mu 1})$, compare $\mu_2 = \mu_1 + \mu_{12}$ against the polar tolerance $\pi/2 + 4\varepsilon_m$ (using a fast interior chord bound to bypass `atan2` on non-polar legs). Legs with $\lvert \mu_2 \rvert > \pi/2 + 4\varepsilon_m$ return $(\mathrm{NaN}, \mathrm{NaN})$. Landings within $4\varepsilon_m$ ($\approx 5.65\ \mathrm{nanometers}$) clamp to $\phi_{2,\mathrm{deg}} = \pm 90^\circ$, preserving $\lambda_{2,\mathrm{deg}} = \operatorname{wrap}_{180}(\lambda_{1,\mathrm{deg}})$ on meridians ($s_\alpha = 0$) and returning $\lambda_{2,\mathrm{deg}} = \mathrm{NaN}$ on oblique polar spirals.

**Step 3 — Destination Latitude and Longitude.** Rotate $(y_{\mu 1}, x_{\mu 1})$ by $(\sin\mu_{12}, \cos\mu_{12})$ with one-step Newton renormalization $(y_{\mu 2}, x_{\mu 2}) \mapsto (y_{\mu 2}, x_{\mu 2})(3 - y_{\mu 2}^2 - x_{\mu 2}^2)/2$, convert $\mu_2 \to \phi_2$ via $C_{\phi\mu}$ and $\mu_i \to \chi_i$ via $C_{\chi\mu}$, evaluate $\chi_{12} = \mu_{12}(1 + \Delta[S_{\chi\mu}](\mu_1, \mu_2))$ and $\psi_{12}$ via Eq. (12), and update longitude via:

$$
\lambda_{12} =
\begin{cases}
\dfrac{s_{12}\,s_\alpha}{R_\parallel(\phi_1)}, & c_\alpha = 0 \;\text{ or }\; \lvert \mu_{12} \rvert < 10^{-100}, \\[10pt]
\dfrac{s_{12}\,s_\alpha}{R_q}\,\dfrac{\psi_{12}}{\mu_{12}}, & \text{otherwise},
\end{cases}
\tag{15a}
$$

$$
\lambda_{2,\mathrm{deg}} = \operatorname{wrap}_{180}\!\left(\operatorname{wrap}_{180}(\lambda_{1,\mathrm{deg}}) + \operatorname{wrap}_{180}\!\left(\lambda_{12}\frac{180}{\pi}\right)\right)
\tag{15b}
$$

### 4.3 Karney (2024b) Ellipsoidal Rhumb Polygon Area and Perimeter

To compute the exact signed area and perimeter of a closed ellipsoidal polygon whose edges are rhumb segments (`rhumb_polygon_area_perimeter`), `dromic` implements Karney's sixth-order Fourier-integral formulation [2] across WGS84, exact spheres ($f = 0$), and arbitrary oblate or prolate ellipsoids ($\lvert f \rvert \le 0.01$).

**Authalic Radius and Surface Area.** The authalic radius squared $c^2$ and total ellipsoid area $A_0$ satisfy:

$$
c^2 =
\begin{cases}
\dfrac{1}{2}\!\left(a^2 + b^2\,\dfrac{\operatorname{atanh}(e)}{e}\right), & f > 0 \quad (e = \sqrt{e^2},\ \text{oblate}), \\[10pt]
a^2, & f = 0 \quad \text{(sphere)}, \\[6pt]
\dfrac{1}{2}\!\left(a^2 + b^2\,\dfrac{\arctan(\tilde{e})}{\tilde{e}}\right), & f < 0 \quad (\tilde{e} = \sqrt{-e^2},\ \text{prolate}),
\end{cases}
\tag{16a}
$$

$$
A_0 = 4\pi c^2
\tag{16b}
$$

**Mean Authalic Sine Along a Rhumb Segment.** By definition of the authalic latitude $\xi$, the area element is $dA = c^2\,d(\sin\xi)\,d\lambda$. Because $d\lambda / d\psi = \lambda_{12} / \psi_{12}$ is constant along any oblique rhumb edge from $(\phi_1, \lambda_1)$ to $(\phi_2, \lambda_2)$ with shortest longitude increment $\lambda_{12} \in (-\pi, \pi]$, the signed area $S_{12}$ between the equator and the rhumb segment integrates exactly to:

$$
S_{12} = c^2 \int_{\lambda_1}^{\lambda_2} \sin\xi\bigl(\phi(\lambda)\bigr)\,d\lambda = c^2\,\lambda_{12}\,\langle \sin\xi \rangle_{12}
\tag{17a}
$$

$$
\langle \sin\xi \rangle_{12} = \frac{1}{\psi_2 - \psi_1}\int_{\psi_1}^{\psi_2} \sin\xi(\psi)\,d\psi = \frac{P(\psi_2) - P(\psi_1)}{\psi_2 - \psi_1}
\tag{17b}
$$

where the antiderivative $P(\psi)$ satisfies $dP / d\psi = \sin\xi(\psi)$.

**Sixth-Order Fourier Integral Expansion.** Observing that $d(\ln\cosh\psi)/d\psi = \tanh\psi = \sin\chi$ (and $\ln\cosh\psi = \ln\sec\chi$), Karney [2] decomposes $P(\psi)$ into its exact spherical antiderivative plus a rapidly convergent even cosine series in conformal latitude $\chi$:

$$
P(\psi) = \ln\cosh\psi + \sum_{l=1}^{6} R_l(n)\,\cos(2l\chi)
\tag{18a}
$$

$$
R_l(n) = \sum_{j=l}^{6} r_{l,j}\,n^j \qquad (l = 1, \dots, 6)
\tag{18b}
$$

with leading term $R_1(n) = -(1/3)n + (22/45)n^2 - (356/945)n^3 + \dots$. Every rational entry $r_{l,j} \in \mathbb{Q}$ in `RHUMB_AREA_R_EXACT` is derived symbolically from first principles in `scripts/derive_coeffs.py --check` and verified bit-for-bit against both Python (`src/dromic/_rhumb_area.py`) and Rust (`rust/crates/dromic-core/src/rhumb/polygon.rs`).

**Cancellation-Free Divided-Difference Evaluation.** Applying Eq. (17b) to Eq. (18a) splits $\langle \sin\xi \rangle_{12}$ into a spherical divided difference $p_0(\psi_1, \psi_2)$ and an ellipsoidal even-cosine divided difference:

$$
\langle \sin\xi \rangle_{12} = p_0(\psi_1, \psi_2) + \frac{\chi_{12}}{\psi_{12}}\,\Delta[C_R](\chi_1, \chi_2)
\tag{19a}
$$

Letting $\bar{\psi} = (\psi_1 + \psi_2)/2$ and $h_\psi = \psi_{12}/2$, the hyperbolic identity $\ln\cosh(\bar{\psi} + h_\psi) - \ln\cosh(\bar{\psi} - h_\psi) = 2\operatorname{atanh}(\tanh\bar{\psi}\tanh h_\psi)$ eliminates cancellation for both closely spaced latitudes ($h_\psi \to 0$) and equator-symmetric edges ($\bar{\psi} \to 0$):

$$
p_0(\psi_1, \psi_2) = \frac{\operatorname{atanh}\!\bigl(\tanh\bar{\psi}\,\tanh h_\psi\bigr)}{h_\psi}
\tag{19b}
$$

with exact limit $p_0(\psi_1, \psi_1) = \sin\chi_1$ on parallels ($\psi_{12} = 0$). Whenever both $\lvert \bar{\psi} \rvert$ and $\lvert h_\psi \rvert$ are large (so $\lvert \tanh\bar{\psi}\tanh h_\psi \rvert$ approaches $1$), overflow is avoided via the exact asymptotic splitting:

$$
\ln\cosh\psi = \lvert \psi \rvert + \ln\!\bigl(1 + e^{-2\lvert \psi \rvert}\bigr) - \ln 2
\tag{19c}
$$

evaluated with `log1p(exp(-2 * |psi|))`. The ellipsoidal even-cosine divided difference is:

$$
\Delta[C_R](\chi_1, \chi_2) = \sum_{l=1}^{6} R_l(n)\,\frac{\cos(2l\chi_2) - \cos(2l\chi_1)}{\chi_{12}}
\tag{19d}
$$

and is evaluated by the even-cosine $2 \times 2$ divided-difference Clenshaw recurrence (`dclenshaw_cos6`, Section 3.2), transitioning smoothly on parallels ($\psi_{12} = 0$, where $\lim_{\psi_{12}\to 0} \chi_{12}/\psi_{12} = \cos\chi_1$) to its exact derivative limit. In the spherical limit ($f = 0$), $R_l \equiv 0$ and the Clenshaw pass is skipped identically.

**Polar Conditioning, Compensated Accumulation, and Winding Parity.**
- *Pole-touching edges* ($\cos\chi_1 = 0$ or $\cos\chi_2 = 0$) carry exact polar lune contributions ($\langle \sin\xi \rangle_{12} = \pm 1$, or $0$ for pole-to-pole edges). For single-hemisphere high-latitude closed polygons (all $\phi_{i,\mathrm{deg}} > 45^\circ$ or all $\phi_{i,\mathrm{deg}} < -45^\circ$), the Python kernel shifts the integrand directly by $s_{\mathrm{shift}} = \pm 1$ using $p_0(\psi_1, \psi_2) - s_{\mathrm{shift}}$ expressed in $\operatorname{expm1}(-2\lvert\psi_{12}\rvert)$ and $\cos^2\chi / (1 + \lvert\sin\chi\rvert)^2$, avoiding 14-digit cancellation against $\pm 2\pi c^2$.
- *Compensated summation and winding parity:* Edge areas $S_{12}$ and rhumb lengths $s_{12}$ are summed in 106-bit Dekker/Shewchuk error-free `Accumulator` arithmetic [12], while prime-meridian ($\lambda = 0$) transits count enclosure parity. For unshifted polygons with odd transit count, Karney's hemisphere adjustment $\pm A_0/2$ is applied before reducing modulo $A_0$ and negating for counter-clockwise positive area in $(-A_0/2,\; A_0/2]$ (matching `geodesic_polygon_area_perimeter` conventions: $M \le 1 \mapsto (0, 0)$, $M = 2 \mapsto (0, 2s_{12})$, invalid vertex $\mapsto (\mathrm{NaN}, \mathrm{NaN})$). Across global, tiny ($0.5\ \mathrm{m}^2$), antimeridian, polar-cap, and custom-ellipsoid polygons, areas match 65-digit Gauss-Legendre quadrature to $< 10^{-2}\ \mathrm{m}^2$.

---

## 5. Ellipsoidal Geodesic (Orthodrome) Solver

`dromic` provides three interchangeable Karney (2013) [3] CPU geodesic backends plus a pure-functional Array API engine:

1. **Pure-Python / NumPy (`get_geodesic_backend() == "numpy"`):** Zero-`pyproj` exact scalar `math` and L2-tiled (`TILE = 16_384`) vectorized NumPy implementation (`src/dromic/_geodesic_numpy.py`), active by default whenever neither `dromic-rs` nor optional `pyproj` is installed (or explicitly via `set_backend("numpy")` / `set_geodesic_backend("numpy")`).
2. **Optional `pyproj.Geod` (`"pyproj"`):** Strictly optional backend/reference delegating to public `pyproj.Geod` methods (PROJ's C port of GeographicLib, lazily imported on first geodesic call when selected or auto-selected as fallback without `dromic-rs`), with automatic native fallback on prolate ($f < 0$) edge cases where upstream PROJ can emit `NaN` on non-FMA x86-64 hosts.
3. **Optional Native Rust Multi-ISA SIMD (`"rust"`):** Automatically active on import whenever `dromic-rs` is installed, executing all geodesic, polygon, matrix, and spatial queries natively in pure Rust SIMD with zero `pyproj` import.
4. **Python Array API (`src/dromic/_geodesic_array_api.py`):** Pure functions for arrays of JAX, `array-api-strict`, and other libraries with `__array_namespace__`, and for PyTorch tensors on other devices or with derivatives (Sections 5.3, 5.5, and 5.6).

For $0 < f \le 1/290$, which includes WGS84, the geodesic between two points follows without iteration, by Section 5.4 in the NumPy and Rust engines and by Section 5.5 in the Array API engine. On WGS84 the Rust engine also has a formula of its own for the direct problem (Section 5.4). Sections 5.1 and 5.2 describe Karney's series, which serve the direct problem in all other cases, and his Newton iteration for the inverse problem, which serves all other flattenings.

### 5.1 Auxiliary-Sphere Mapping, Order-6 Integral Series, and Prolate/Spherical Safeguards

Every geodetic latitude $\phi_i$ maps to its parametric (reduced) latitude $\beta_i$ via $\tan\beta_i = (1 - f)\tan\phi_i$, and every geodesic satisfies Clairaut's invariant $\sin\alpha_0 = \cos\beta_1\sin\alpha_1 = \cos\beta_2\sin\alpha_2$. The equatorial expansion parameters $k_{\mathrm{geod}}^2$ and $\varepsilon$ are:

$$
k_{\mathrm{geod}}^2 = e'^2\cos^2\alpha_0
\tag{20a}
$$

$$
\varepsilon = \frac{\sqrt{1 + k_{\mathrm{geod}}^2} - 1}{\sqrt{1 + k_{\mathrm{geod}}^2} + 1}
\tag{20b}
$$

Ellipsoidal arc length $s$, reduced length $m_{12}$ (via $I_1 - I_2$), longitude $\lambda$, and geodesic area $S_{12}$ (via $I_4$) are governed by Karney's four sixth-order trigonometric series [3, Eqs. (15)–(24), (58)–(63)]:

$$
\frac{s}{b} = I_1(\sigma) = A_1\left(\sigma + \sum_{l=1}^{6} C_{1l}(\varepsilon)\sin(2l\sigma)\right)
\tag{21a}
$$

$$
A_1 - 1 = \frac{\varepsilon + \tfrac{1}{4}\varepsilon^2 + \tfrac{1}{64}\varepsilon^4 + \tfrac{1}{256}\varepsilon^6}{1 - \varepsilon}
\tag{21b}
$$

$$
I_2(\sigma) = A_2\left(\sigma + \sum_{l=1}^{6} C_{2l}(\varepsilon)\sin(2l\sigma)\right)
\tag{21c}
$$

$$
A_2 - 1 = \frac{-\varepsilon - \tfrac{3}{4}\varepsilon^2 - \tfrac{7}{64}\varepsilon^4 - \tfrac{11}{256}\varepsilon^6}{1 + \varepsilon}
\tag{21d}
$$

$$
I_3(\sigma) = A_3(n,\varepsilon)\left(\sigma + \sum_{l=1}^{5} C_{3l}(n,\varepsilon)\sin(2l\sigma)\right)
\tag{21e}
$$

$$
\lambda = \omega - f\sin\alpha_0\,I_3(\sigma)
\tag{21f}
$$

$$
I_4(\sigma) = \sum_{l=0}^{5} C_{4l}(n,\varepsilon)\cos\bigl((2l + 1)\sigma\bigr)
\tag{21g}
$$

For the direct problem, $\sigma$ is recovered non-iteratively from $\tau = s / (b A_1)$ by the reverted sixth-order series:

$$
\sigma = \tau + \sum_{l=1}^{6} C'_{1l}(\varepsilon)\sin(2l\tau)
\tag{22}
$$

All eight exact rational coefficient tables ($A_1 - 1$, $A_2 - 1$, $C_1$, $C'_1$, $C_2$, $A_3$, $A_3$-factored $C_3$, and $C_4$) are symbolically derived from first principles and verified bit-for-bit against `src/dromic/_geodesic_numpy.py` and `rust/crates/dromic-core/src/geodesic/constants.rs` by `scripts/derive_coeffs.py --check`.

**Exact Spherical Fast Path ($f = 0$).** When $f = 0$ (`is_sphere == True`), $e^2 = e'^2 = n = \varepsilon = 0$, $b = a$, $c^2 = a^2$, $\beta = \phi$, $A_1 = A_2 = A_3 = 1$, and all Clenshaw tables $C_1, C'_1, C_2, C_3, C_4$ vanish identically. Both `src/dromic/_geodesic_numpy.py` and `dromic-core` dispatch directly to Clenshaw-free spherical trigonometry ($s = a\sigma_{12}$, $\lambda_{12} = \omega_{12}$), eliminating unnecessary series loops while maintaining machine-precision agreement.

**Prolate ($f < 0$) Inverse Radicand Clamp in $\Lambda_{12}$.** Inside Karney's inverse longitude residual evaluation $\Lambda_{12}(\alpha_1)$ (`_lambda12_scalar` in `src/dromic/_geodesic_numpy.py` and `lambda12` in `dromic-core/src/geodesic/scalar.rs`), recovering $\cos\alpha_2$ from Clairaut's invariant when two points differ by a single ULP in latitude can yield a tiny negative radicand ($-O(\varepsilon_m)$) on prolate ellipsoids ($f < 0$) if left unclamped. Evaluating $\Delta_{\beta^2} = \cos^2\beta_2 - \cos^2\beta_1 = \sin^2\beta_1 - \sin^2\beta_2$ in cancellation-free factored form and clamping the radicand at zero eliminates square-root domain errors and spurious `NaN`s:

$$
\Delta_{\beta^2} =
\begin{cases}
(\cos\beta_2 - \cos\beta_1)(\cos\beta_1 + \cos\beta_2), & \cos\beta_1 < -\sin\beta_1, \\[6pt]
(\sin\beta_1 - \sin\beta_2)(\sin\beta_1 + \sin\beta_2), & \text{otherwise},
\end{cases}
\tag{23a}
$$

$$
\cos\alpha_2 = \frac{\sqrt{\max\!\bigl((\cos\alpha_1\cos\beta_1)^2 + \Delta_{\beta^2},\; 0\bigr)}}{\cos\beta_2}
\tag{23b}
$$

In vectorized `_geodesic_numpy.py`, prolate meridian lanes whose reduced length becomes negative past a conjugate point ($\sigma_{12} \ge 1$ and $m_{12}/b < 0$) route seamlessly to the exact scalar Karney fallback.

**Near-Antipodal Inverse Convergence (`Astroid`).** For near-antipodal pairs where the spherical starter fails, the solver finds the positive real root $\kappa$ of Karney's depressed quartic $\kappa^4 + 2\kappa^3 - (x_a^2 + y_a^2 - 1)\kappa^2 - 2y_a^2\kappa - y_a^2 = 0$ in reduced astroid coordinates $(x_a, y_a)$ analytically via its cubic resolvent [3, Section 5] to initialize Newton iteration on $\lambda_{12}(\alpha_1)$, guaranteeing machine-precision convergence across all antipodal geometries.

**Polygon Area Accumulation.** `GeodPolygonArea` (both Rust and pure-NumPy) accumulates both the ellipsoidal area terms (from Eq. (21g)) and spherical excess terms using 106-bit Dekker/Shewchuk error-free `Accumulator` arithmetic [12], preventing catastrophic cancellation on small or high-vertex polygons.

### 5.2 Multi-ISA SIMD Reformulation and Transcendental Error Envelope

The native Rust engine compiles portable vector kernels for `AVX-512` (8-lane), `AVX2+FMA` (4-lane), `ARM NEON` (2-lane), and `Scalar` (1-lane) using identical FMA arithmetic so results are bit-identical ($0\ \mathrm{ULP}$) across ISAs and between single-threaded and multi-core Rayon runs.

**Bounded-Domain Remez/Estrin Transcendentals.** `sincos`, `tan`, `ln`, `asinh`, and `atan2` operate on folded bounded domains using 80-digit-verified minimax polynomials (`scripts/derive_simd_coeffs.py --check`), achieving $\le 0.583\ \mathrm{ULP}$ max error across $1\,048\,576$-point sweeps against a 106-bit double-double oracle.

**Branchless SIMD Geodesic Direct.** On WGS84 the end point follows from a single place of the geodesic (Section 5.4, Eq. (27kb)). For other ellipsoids the kernel evaluates FMA Clenshaw recurrences on $C_1, C'_1, C_2, C_3$ without lane branching. Both versions fall back per lane to the exact scalar kernel only when $\lvert \lambda_{1,\mathrm{deg}} \rvert > 360^\circ$, $\lvert \alpha_{1,\mathrm{deg}} \rvert > 360^\circ$, $s_{12} = 0$, $\lvert s_{12} \rvert > 4b$, the end lies next to a pole, or inputs are non-finite. The version for other ellipsoids also does so for $\lvert \phi_{1,\mathrm{deg}} \rvert > 89.9^\circ$.

**Lockstep Masked-Newton SIMD Geodesic Inverse.** Fast-path lanes ($\sin\sigma_{12} \ge 10^{-4}$, non-antipodal, non-polar, non-equatorial) execute a lockstep masked Newton loop on the longitude residual $v = \lambda_{12}(\alpha_1) - \lambda_{12}^{\mathrm{target}}$ (with seamless masked scalar `Astroid` fallback on excluded lanes). Two algebraic reductions eliminate redundant Clenshaw work and transcendental calls inside the iteration:

**Fused Reduced-Length Clenshaw Series.** Evaluating $J_{12} = I_1(\sigma_2) - I_1(\sigma_1) - (I_2(\sigma_2) - I_2(\sigma_1))$ for $m_{12}$ combines Eqs. (21a) and (21c) into a single sixth-order Clenshaw series with coefficients:

$$
D_l(\varepsilon) = A_1\,C_{1l}(\varepsilon) - A_2\,C_{2l}(\varepsilon) \qquad (l = 1, \dots, 6)
\tag{24}
$$

halving the Clenshaw work per Newton step while paired `atan2` calls share a single SIMD division via two-way Montgomery batch inversion.

**Homogeneous Trigonometric-Free Newton Rotation.** Writing the Newton increment $\Delta\alpha_1 = p / q$ in homogeneous numerator/denominator form eliminates `sin`/`cos` and division from the angle update:

$$
p = -v\cos\beta_2\cos\alpha_2
\tag{25a}
$$

$$
q = (1 - f)\frac{m_{12}}{b}
\tag{25b}
$$

$$
(\sin\alpha_1,\; \cos\alpha_1) \;\leftarrow\; \frac{\bigl(q\sin\alpha_1 + p\cos\alpha_1,\; q\cos\alpha_1 - p\sin\alpha_1\bigr)}{\sqrt{(q\sin\alpha_1 + p\cos\alpha_1)^2 + (q\cos\alpha_1 - p\sin\alpha_1)^2}}
\tag{25c}
$$

Active lanes retire as soon as $\lvert v \rvert \le 10^{-13}$ and $\lvert p \rvert \le 10^{-12} q$ (or $\lvert v \rvert \le 10^{-10}$ and $\lvert p \rvert \le 10^{-10} q$ away from near-antipodal turning points where $\cos\beta_2\cos\alpha_2$ is well-conditioned), typically converging in 2–3 iterations.

### 5.3 Pure-Functional Differentiable Array API Geodesic Formulation

To support JIT-compiled accelerators (JAX, PyTorch) and exact reverse-mode automatic differentiation without host synchronization (`.item()`), in-place mutation, or data-dependent control flow, `src/dromic/_geodesic_array_api.py` reformulates Karney (2013) [3] strictly within Python Array API 2023.12 primitives.

The direct problem is solved this way for all ellipsoids. For $0 < f \le 1/290$, WGS84 included, the geodesic between two points comes from the two geodesics of Section 5.5 instead. On spheres the place of the last geodesic is known, so one is enough. The start and the Newton steps below serve only the flattenings below $0$ and above $1/290$.

**Branchless Closed-Form Astroid Cubic Resolvent.** For near-antipodal lanes ($\cos\sigma_{12}^{(0)} < 0$ and $\sin\sigma_{12}^{(0)} < 6\lvert n \rvert\pi\cos^2\beta_1$), Karney's depressed quartic in astroid coordinates $(x_a, y_a)$ is solved across all lanes simultaneously via its cubic resolvent parameters:

$$
r_a = \frac{x_a^2 + y_a^2 - 1}{6}
\tag{26a}
$$

$$
s_a = \frac{x_a^2\,y_a^2}{4}
\tag{26b}
$$

$$
D_a = s_a\bigl(s_a + 2r_a^3\bigr)
\tag{26c}
$$

The maximal real resolvent root $u_a$ blends the Cardano real cube-root branch ($D_a \ge 0$) and trigonometric *casus irreducibilis* branch ($D_a < 0$) without host branching:

$$
u_a =
\begin{cases}
r_a + t_a + \dfrac{r_a^2}{t_a}, & D_a \ge 0, \\[10pt]
r_a + 2r_a\cos\!\left(\dfrac{1}{3}\operatorname{atan2}\!\bigl(\sqrt{-D_a},\; -(s_a + r_a^3)\bigr)\right), & D_a < 0,
\end{cases}
\tag{26d}
$$

where $t_a = \operatorname{cbrt}(s_a + r_a^3 + \operatorname{sgn}(s_a + r_a^3)\sqrt{D_a})$ is evaluated via `xp.pow` when exposed or a 6-step Halley cube-root iteration $t \leftarrow t(t^3 + 2\lvert x \rvert)/(2t^3 + \lvert x \rvert)$ for strict Array API 2023.12 portability. With $v_a = \sqrt{u_a^2 + y_a^2}$, $uv_a = u_a + v_a$ stabilized as $y_a^2 / (v_a - u_a)$ for $u_a < 0$, and $w_a = (uv_a - y_a^2)/(2v_a)$, the positive quartic root is recovered as:

$$
\kappa = \frac{uv_a}{\sqrt{uv_a + w_a^2} + w_a}
\tag{26e}
$$

**Fixed-Count Masked Newton with Bisection Safeguard.** All oblique lanes execute a fixed unrolled schedule of **12 masked Karney Newton iterations** (`_NEWTON_ITERS = 12`). Bracket updates compare slopes without division via cross-products ($\cos\alpha_1\sin\alpha_{1b} > \cos\alpha_{1b}\sin\alpha_1$), falling back branchlessly to normalized bisection midpoints $(\sin\alpha_{1a} + \sin\alpha_{1b},\; \cos\alpha_{1a} + \cos\alpha_{1b})/2$ whenever a Newton step leaves $(0, \pi)$ or fails derivative positivity.

**Double-`where` Reverse-Mode VJP Guards and State Sanitization.** Under reverse-mode automatic differentiation (`jax.grad`, `torch.autograd`), a naive single `where(m, 0, f(x))` still evaluates the Jacobian of the untaken branch $f(x)$, turning $0 \times \infty$ into `NaN` at singular operands. Every singular primitive therefore masks *both* the inner argument and the outer result:

$$
\operatorname{safeSqrt}(v) = \operatorname{where}\!\Bigl(v \le 0,\; 0,\; \sqrt{\operatorname{where}(v \le 0,\; 1,\; v)}\Bigr)
\tag{27a}
$$

$$
\operatorname{safeDiv}(a, b) = \operatorname{where}\!\Bigl(b = 0,\; 0,\; \frac{a}{\operatorname{where}(b = 0,\; 1,\; b)}\Bigr)
\tag{27b}
$$

$$
\operatorname{safeAtan2}(y, x) = \operatorname{where}\!\Bigl(z,\; 0,\; \operatorname{atan2}\!\bigl(\operatorname{where}(z, 0, y),\; \operatorname{where}(z, 1, x)\bigr)\Bigr)
\tag{27c}
$$

where $z \equiv (y = 0 \land x = 0)$, with analogous double-`where` guards on `hypot`, vector normalization, and `cbrt`. In addition, non-antipodal lanes are sanitized to $O(1)$ dummy coordinates before entering the `Astroid` block (preventing $1/\cos^2\beta_1$ polar overflow), and non-oblique lanes (coincident, polar, meridian, equatorial, and short-line) are substituted with a well-conditioned oblique dummy pair before entering the 12-iteration Newton loop. Across WGS84, spherical, oblate, and prolate ellipsoids ($\lvert f \rvert \le 0.01$), the Array API engine achieves $\le 15\ \mathrm{nanometers}$ distance accuracy in `float64` with zero `NaN` or `Inf` gradients across all singular regimes in both `float64` and `float32`.

### 5.4 Geodesic between Two Points without Iteration (Original)

For all flattenings $0 < f \le 1/290$, which include WGS84, GRS80, and all other reference ellipsoids in current use for the Earth, the Rust and NumPy engines solve the inverse problem without iteration (`dromic-core/src/geodesic/inverse_samples.rs`, `src/dromic/_inverse_samples.py`). The Array API engine uses the related formula of Section 5.5, and Karney's method serves all other flattenings. The companion theory paper contains the proofs of this section, and `paper/inverse_bound.py` proves their inequalities in ball arithmetic.

**One unknown angle.** Let $\beta_1, \beta_2$ be the reduced latitudes of the points, $\lambda_{12} \in [0, \pi]$ the difference of their longitudes, and $\omega \in [0, \pi]$ the difference of the longitudes on the auxiliary sphere. All other quantities are elementary functions of $\omega$, among them

$$
\cos\sigma_{12} = \sin\beta_1\sin\beta_2 + b\cos\omega, \qquad
S = \sin\alpha_0 = \frac{b\sin\omega}{\sin\sigma_{12}}, \qquad
b = \cos\beta_1\cos\beta_2
\tag{27d}
$$

With $w = \sqrt{1 - e^2\cos^2\beta}$ and integrals over the arc between the points, the difference of the longitudes on the ellipsoid and the length are

$$
\lambda(\omega) = \omega - \Gamma(\omega), \qquad
\Gamma(\omega) = e^2 S\int\frac{d\sigma}{1 + w}, \qquad
s(\omega) = a\int w\,d\sigma
\tag{27e}
$$

and the inverse problem is the equation $\lambda(\omega) = \lambda_{12}$.

**One geodesic for the length.** Let $\varepsilon = e^2/2$, $q = S\sigma_{12}$, and $K = S\int\cos^2\beta\,d\sigma$ as functions of $\omega$, with primes for derivatives by $\omega$. The first terms of the expansion of $\omega - \lambda_{12}$ in powers of $e^2$ have a closed form at $\omega = \lambda_{12}$,

$$
v_0 = \varepsilon\left(q + \tfrac12\varepsilon K\right)\left(1 + \varepsilon q' + \varepsilon^2\left(q'^2 + \tfrac12 q q''\right)\right)
\tag{27f}
$$

The arc for $\omega_0 = \lambda_{12} + v_0$ misses the given longitude only by $\delta = \lambda_{12} - \lambda(\omega_0) = \Gamma(\omega_0) - v_0 = O(e^6)$. If the second point moves along its parallel, the length changes at the rate $ds/d\lambda = aS$, by the first variation of the arc length and Clairaut's relation. Hence

$$
s_{12} \approx a\left(\int\left(w + \frac{e^2S^2}{1 + w}\right)d\sigma - Sv_0 + \tfrac12 S'\left(1 + \varepsilon q'\right)\delta^2\right)
\tag{27g}
$$

where all quantities except for $q'$ belong to $\omega_0$. The equation $\lambda(\omega) = \lambda_{12}$ is not solved for the length.

**The same geodesic for the azimuths.** The azimuths depend on $\omega$ itself, and here the slope of $\lambda(\omega)$ is needed. If the geodesic turns about the first point, its end moves by the reduced length $m_{12}$ per unit of the angle on the ellipsoid and by $\sin\sigma_{12}$ on the auxiliary sphere. Both displacements are divided by the same factor if the end point returns to its parallel. The slope is therefore

$$
\lambda'(\omega) = \frac{m_{12}}{a\sin\sigma_{12}}
\tag{27h}
$$

and Taylor's formula at $\omega_0$ gives the solution

$$
\omega \approx \omega_0 + \tau + \frac{\varepsilon q''}{2\lambda'}\,\tau^2, \qquad
\tau = \frac{\delta}{\lambda'}
\tag{27i}
$$

where $\varepsilon q''$ is the leading term of the second derivative of $\Gamma$. One geodesic thus gives the length and both azimuths.

**Two geodesics next to the antipode.** Pairs with $16\,(1 + \cos\sigma_{12}) < b$ at $\omega = \lambda_{12}$, whose arcs are longer than $159^\circ$, start at the center of Eq. (27m), which solves the astroid's equation of degree four [3]. The step of Eq. (27n) leads from there to the place of a second geodesic, and the same step gives the results. If the latitudes are opposite and the points lie almost at two consecutive vertices of a geodesic, $\lambda(\omega)$ is stationary at the solution, and rounding errors could make a step arbitrarily large. A step of more than $1/512$ of the distance from the antipode is therefore left out. The place is then as accurate as the input allows.

**Error bound.** For all pairs of points and all $0 < f \le 1/290$ the results satisfy

$$
\lvert\lambda(\omega) - \lambda_{12}\rvert < 3 \times 10^{-18}, \qquad
\lvert\Delta s_{12}\rvert < 3 \times 10^{-18}\,s_{12}
\tag{27j}
$$

in exact arithmetic. On the Earth the geodesic thus passes the second point at less than `0.02 nanometers`, and the error of the length is less than `0.07 nanometers`.

**Evaluation in binary64.** The integrands of Eq. (27e) depend on $\sin^2\beta$ alone. Polynomials in $\sin^2\beta$ of degree five replace them, degree two suffices for the slope, and a recurrence gives the integrals of the powers. With these polynomials both errors stay below $10^{-17}$ for all pairs, as the same script proves. All small differences are formed without cancellation, for example

$$
\sin(\beta_2 - \beta_1) = \frac{(1 - f)\sin(\phi_2 - \phi_1)}{\sqrt{(1 - e^2\sin^2\phi_1)(1 - e^2\sin^2\phi_2)}}
\tag{27k}
$$

so that short geodesics have small relative errors, too. If $\lambda_{12} > 90^\circ$, the antipode of the second point takes its place in these formulas. For points farther apart, with $\lvert\cos\omega\rvert < 1/2$, the Rust engine computes the azimuths from the cosine of $\lambda_{12}$ itself, whose rounding error is smaller there. The formulas are symmetric in the two points, which makes distance matrices exactly symmetric. Every pair needs the same operations, except for those next to the antipode, so that all lanes of a vector register finish at the same time. Reduced length, geodesic scales, and the area under the geodesic follow from the computed arc.

**Proved bound with all rounding errors.** The bounds above hold in exact arithmetic. For the distance of the Rust engine on WGS84 the rounding errors are bounded, too. If the latitudes are at most $90^\circ$ and the longitudes at most $360^\circ$ in absolute value, every computed distance $\bar s_{12}$ satisfies

$$
\lvert\bar s_{12} - s_{12}\rvert < 8.5\ \text{nanometers} \quad\text{and}\quad \lvert\bar s_{12} - s_{12}\rvert < 2.5 \times 10^{-15}\,s_{12}
\tag{27ka}
$$

Only distances below $10^{-35}$ m are left out, for which the engine returns zero. The proof is about the program itself (`paper/rounding_bound.py`). The error of the result is a weighted sum of the rounding errors of all operations, and the weights are derivatives of the result. The Rust program in `paper/rounding_bound/` compiles the source code of the solver with a number type that stands for a whole interval, so one run bounds all weights for a box of pairs of points at once. The boxes are divided until each of them satisfies Eq. (27ka). About 8.3 million boxes cover all pairs, which takes about 20 minutes on two processor cores. The same script compares the declared errors of the elementary functions, one million audited pairs, and 5,000 exact lengths with the assumptions of the proof. The bound belongs to these operations in this order, so the script has to run again after every change of them.

**The end point of a geodesic from one place.** The direct problem asks for the arc $\sigma$ with $s = a\,I(\sigma)$, where $I$ is the integral of $w$ over the arc. Eq. (22) solves this equation by a series for the inverse function. On WGS84 the Rust engine needs a single place instead (`dromic-core/src/geodesic/direct_sample.rs`). Let $u$ be the arc for which a circle with the mean value of $w$ has the length $s$. It differs from $\sigma$ by less than 0.0017. All derivatives of the inverse function at $I(u)$ have closed forms, because $w^2$ is a linear function of $\sin^2\beta$. With $p_1 = w'/w$ and $p_2 = w''/w$ at $u$, Taylor's formula gives

$$
\sigma = u + q - \frac{p_1}{2}\,q^2 + \left(\frac{p_1^2}{2} - \frac{p_2}{6}\right)q^3 + p_1\left(\frac16 + \frac{13}{24}\,p_2\right)q^4, \qquad
q = \frac{s/a - I(u)}{w(u)}
\tag{27kb}
$$

with an error below $10^{-17}$ for all lengths up to $4b$ (`paper/inverse_bound.py`), which is less than `0.07 nanometers` on the Earth. The longitude follows from Eq. (27e). The defect $s/a - I(u)$ contains only small terms, so the arc has hardly any rounding error of its own. The latitude, the longitude, and the azimuth of the end point are arctangents that share one division, and each of them is rounded only once at the end. The same formula gives the points of a prepared line (`GeodesicLine`, `geodesic_intermediate`), for which everything that belongs to the start is computed once.

### 5.5 One Formula for All Pairs of Points (Original)

GPUs and compilers such as XLA treat all elements of an array alike, so they would have to evaluate both cases of Section 5.4 for every pair. The Array API version (`src/dromic/_inverse_array_api.py`) therefore uses one formula with the same operations for all pairs of points and all $0 < f \le 1/290$. It consists of two geodesics. The companion theory paper contains the proof, the proof assistant AnTT has verified it, and `paper/inverse_bound.py` computes its numbers in ball arithmetic.

**The first place.** Let $\omega_*$ be the solution of $\lambda(\omega) = \lambda_{12}$. An explicit center $\omega_{\mathrm{c}}$ approximates it, and a scale $W$ measures its distance from $\omega_*$, which is less than $0.0053\,W$. For most pairs the first terms of Eq. (27f) are sufficient,

$$
\omega_{\mathrm{c}} = \lambda_{12} + v_1, \qquad
v_1 = \varepsilon q\,(1 + \varepsilon q'), \qquad
W = 2v_1
\tag{27l}
$$

If $\lambda_{12} > 90^\circ$ and $8\sin^2\sigma_{12} < b^2$ at $\omega = \lambda_{12}$, the second point lies next to the antipode of the first one. Let $\hat\lambda = \pi - \lambda_{12}$ and $g = \lvert\sin\beta_1 + \sin\beta_2\rvert / b$, let $\varpi$ be the longitude that is missing after half a revolution for $\sin\alpha_0 = \sqrt b$, and let $z$ be the positive root of the astroid's equation [3] $z^4 + 2z^3 + (1 - x^2 - y^2)z^2 - 2y^2z - y^2 = 0$ with $x = \hat\lambda/\varpi$ and $y = (1 - \varepsilon b)\,g/\varpi$. Then

$$
\omega_{\mathrm{c}} = \pi - \hat\omega_{\mathrm{c}}, \qquad
\hat\omega_{\mathrm{c}} = \frac{\hat\lambda\,z}{(1 - \varepsilon b)(1 + z)}, \qquad
W = \tfrac14\sqrt{\hat\omega_{\mathrm{c}}^2 + g^2}
\tag{27m}
$$

**One step.** The geodesic that belongs to a place $\bar\omega$ misses the longitude $\delta = \lambda_{12} - \lambda(\bar\omega)$. With the slope (27h), Taylor's formula at $\bar\omega$ gives the results,

$$
s_{12} \approx a\left(\int\left(w + \frac{e^2S^2}{1 + w}\right)d\sigma + S\,(\lambda_{12} - \bar\omega) + \frac{S'}{2\lambda'}\,\delta^2\right), \qquad
\omega \approx \bar\omega + \theta + \frac{\varepsilon q''}{2\lambda'}\,\theta^2, \quad \theta = \frac{\delta}{\lambda'}
\tag{27n}
$$

**Two geodesics.** The step (27n) from $\bar\omega = \omega_{\mathrm{c}}$ gives a better place. A second step from there gives the results. This resembles Newton's method, but the start is explicit, there are two steps for every pair of points, and the error is known in advance. A small error of the first geodesic only changes the place of the second one, so a polynomial with a relative error of $2 \times 10^{-12}$ gives its arc. In the second step the code uses the second derivative of $\Gamma$ with nine digits in place of its leading term $\varepsilon q''$.

**Error bound.** For all pairs of points the second step meets the given longitude to within $10^{-18}$ rad in exact arithmetic, and the relative error of the length is below $10^{-21}$. The place of the last geodesic may be rounded, because its error enters only in the third order.

**Four samples instead of the first geodesic.** The first version of this formula took the place from four Chebyshev points $\omega_{\mathrm{c}} + Wt_j$ as the quotient of two sums of Proposition 7,

$$
\bar\omega = \omega_{\mathrm{c}} + W\,\frac{\sum_j w_j t_j / F(\omega_{\mathrm{c}} + W t_j)}{\sum_j w_j / F(\omega_{\mathrm{c}} + W t_j)}, \qquad
t_j = \frac{\cos\chi_j}{128}, \quad w_j = (-1)^j\sin\chi_j, \quad \chi_j = \frac{(2j - 1)\pi}{8}, \quad 1 \le j \le 4
\tag{27o}
$$

with $F(\omega) = \lambda_{12} - \lambda(\omega)$. This place satisfies $\lvert\bar\omega - \omega_*\rvert < 3.1 \times 10^{-10}\,W$, and one step from it has errors below $10^{-24}$ rad and $10^{-30}$. One geodesic with its slope takes less time than four samples, and its accuracy is sufficient for double precision.

**Points at two vertices.** For opposite latitudes and the longitudes of two consecutive vertices, $m_{12}$ and $\lambda'$ are zero at the solution. Rounding errors could then make $\theta$ arbitrarily large. A step of more than $1/512$ of the distance from the antipode is left out. The results are those for a latitude that differs from the given one by less than half a unit in the last place.

**Derivatives.** The error of the length in Eq. (27n) is of the third order in $\bar\omega - \omega_*$. For a fixed place, Eq. (27n) therefore has the derivatives of the exact solution, except for terms of the second order. Automatic differentiation treats $\bar\omega$ as a constant, so that only the last geodesic takes part. The code makes the place constant by rounding it through integers, which needs no function outside of the standard. The factors of $\delta^2$ and $\theta^2$ are constants for the same reason. First derivatives are exact to rounding errors, and so are the second derivatives of the length for most pairs of points. Those of the azimuths have about as many correct digits as the curvature. Section 4 of [Accuracy & Benchmarks](accuracy.md) contains the measured errors.

### 5.6 Derivatives

Methods that improve a path or a model in small steps need the derivatives of lengths, azimuths, and end points with respect to the coordinates. Automatic differentiation of the Array API versions supplies them. For PyTorch tensors in main memory, the NumPy and Rust engines supply them in closed form, together with the results.

**Slopes of a geodesic between two points.** Let $M(\phi) = a(1 - e^2)(1 - e^2\sin^2\phi)^{-3/2}$ be the radius of curvature of the meridian. Let $m_{12}$ be the reduced length of the geodesic, and let $M_{12}$ and $M_{21}$ be its scales [3]. The radius of the parallel through point $i$ is $a\cos\beta_i$. Closed forms for all slopes then follow from classical results. The first variation of the length and Clairaut's relation give

$$
\frac{\partial s_{12}}{\partial\phi_1} = -M(\phi_1)\cos\alpha_1, \qquad
\frac{\partial s_{12}}{\partial\phi_2} = M(\phi_2)\cos\alpha_2, \qquad
\frac{\partial s_{12}}{\partial\lambda_2} = a\cos\beta_1\sin\alpha_1
\tag{27p}
$$

If one end of the geodesic moves by a small distance $d$ across it, the azimuth at the other end turns by $d/m_{12}$. The azimuth at the moved end turns by this times the scale $M_{12}$ (first point) or $M_{21}$ (second point), if the end moves along a meridian, where north keeps its direction. For shifts along parallels the first statement is sufficient, because all results depend on the difference of the longitudes alone. Hence

$$
\begin{aligned}
\frac{\partial\alpha_1}{\partial\phi_1} &= \frac{M_{12}M(\phi_1)\sin\alpha_1}{m_{12}}, &
\frac{\partial\alpha_1}{\partial\phi_2} &= -\frac{M(\phi_2)\sin\alpha_2}{m_{12}}, &
\frac{\partial\alpha_1}{\partial\lambda_2} &= \frac{a\cos\beta_2\cos\alpha_2}{m_{12}}, \\
\frac{\partial\alpha_2}{\partial\phi_1} &= \frac{M(\phi_1)\sin\alpha_1}{m_{12}}, &
\frac{\partial\alpha_2}{\partial\phi_2} &= -\frac{M_{21}M(\phi_2)\sin\alpha_2}{m_{12}}, &
\frac{\partial\alpha_2}{\partial\lambda_2} &= \frac{a\cos\beta_1\cos\alpha_1}{m_{12}}
\end{aligned}
\tag{27q}
$$

The derivatives with respect to $\lambda_1$ are the opposite of those with respect to $\lambda_2$. All terms on the right belong to the solution of Section 5.4, and none of them is a small difference of large terms. The formulas hold for all ellipsoids. On spheres and for $f < 0$ or $f > 1/290$ the engines take the same quantities from their other solutions of the inverse problem.

**Slopes of the end of a geodesic.** The same quantities give the slopes of the direct problem. If the start moves to the north by a small distance $d$, the direction of north does not turn. The end moves by $d\cos\alpha_1$ along the geodesic, and by $d\,M_{12}\sin\alpha_1$ to its left. If the azimuth $\alpha_1$ grows by a small angle $\delta$, the end moves by $m_{12}\,\delta$ to the right. The components of these motions to the north and to the east are the slopes of the latitude and of the longitude,

$$
\begin{aligned}
\frac{\partial\phi_2}{\partial\phi_1} &= \frac{M(\phi_1)}{M(\phi_2)}\bigl(\cos\alpha_1\cos\alpha_2 + M_{12}\sin\alpha_1\sin\alpha_2\bigr), &
\frac{\partial\phi_2}{\partial\alpha_1} &= -\frac{m_{12}\sin\alpha_2}{M(\phi_2)}, &
\frac{\partial\phi_2}{\partial s_{12}} &= \frac{\cos\alpha_2}{M(\phi_2)}, \\
\frac{\partial\lambda_2}{\partial\phi_1} &= \frac{M(\phi_1)}{a\cos\beta_2}\bigl(\cos\alpha_1\sin\alpha_2 - M_{12}\sin\alpha_1\cos\alpha_2\bigr), &
\frac{\partial\lambda_2}{\partial\alpha_1} &= \frac{m_{12}\cos\alpha_2}{a\cos\beta_2}, &
\frac{\partial\lambda_2}{\partial s_{12}} &= \frac{\sin\alpha_2}{a\cos\beta_2}
\end{aligned}
\tag{27r}
$$

The azimuth at the end turns with the geodesic, and with the direction of north, which turns by $\sin\phi_2$ times the change of the longitude:

$$
\frac{\partial\alpha_2}{\partial\phi_1} = -M(\phi_1)\sin\alpha_1\frac{\partial M_{12}}{\partial s_{12}} + \sin\phi_2\frac{\partial\lambda_2}{\partial\phi_1}, \qquad
\frac{\partial\alpha_2}{\partial\alpha_1} = M_{21} + \sin\phi_2\frac{\partial\lambda_2}{\partial\alpha_1}, \qquad
\frac{\partial\alpha_2}{\partial s_{12}} = \sin\phi_2\frac{\partial\lambda_2}{\partial s_{12}}
\tag{27s}
$$

With $w_i = \sqrt{1 + k^2\sin^2\sigma_i}$ and Karney's integral $J_{12} = \int_{\sigma_1}^{\sigma_2} k^2\sin^2\sigma\,(1 + k^2\sin^2\sigma)^{-1/2}\,d\sigma$ [3], the derivative of the scale is

$$
\frac{\partial M_{12}}{\partial s_{12}} = -\frac{w_1\cos\sigma_1\sin\sigma_2 - w_2\sin\sigma_1\cos\sigma_2 - J_{12}\sin\sigma_1\sin\sigma_2}{b\,w_1 w_2}
$$

The direct problem computes the arcs $\sigma_1$ and $\sigma_2$ anyway, so the slopes cost only a few operations more. They hold for all ellipsoids and for all lengths.

**Formulas without special cases.** Automatic differentiation follows the operations that a program carries out. If a program replaces the azimuth between two points of the same latitude by the constant $90^\circ$, the value is right, but its derivative becomes zero. The Array API versions of the rhumb lines and of the direct problems therefore use formulas that need no such replacement.

For a rhumb line let $q = \chi_{12}/\psi_{12}$. This is the mean of $\cos\chi$ along the line with respect to the isometric latitude. With the harmonic mean $h$ of $\cos\chi_1$ and $\cos\chi_2$, Eq. (12) gives

$$
\sinh\psi_{12} = \frac{2}{h}\tan\frac{\chi_{12}}{2}, \qquad
q = h\,\frac{\chi_{12}/2}{\tan(\chi_{12}/2)}\,\frac{\sinh\psi_{12}}{\psi_{12}}
\tag{27t}
$$

Both fractions are smooth, and short power series give them for small differences. The azimuth and the length are

$$
\alpha_{12} = \operatorname{atan2}(q\,\lambda_{12},\; \chi_{12}), \qquad
s_{12} = R_q\,\frac{\mu_{12}}{\chi_{12}}\sqrt{\chi_{12}^2 + (q\,\lambda_{12})^2}
\tag{27u}
$$

and the direct problem has the solution

$$
\mu_{12} = \frac{s_{12}\cos\alpha_{12}}{R_q}, \qquad
\phi_2 = \phi_1 + \mu_{12}\,\frac{\phi_{12}}{\mu_{12}}, \qquad
\lambda_{12} = \frac{s_{12}\sin\alpha_{12}}{R_q}\,\frac{\chi_{12}}{\mu_{12}}\,\frac{1}{q}
\tag{27v}
$$

The quotients of the differences $\phi_{12}$, $\chi_{12}$, and $\mu_{12}$ follow from divided differences (Eq. (8)), which are smooth for equal latitudes, too. Parallels, meridians, and the equator are therefore ordinary cases of these formulas.

For the direct problem of geodesics let $(y, x) = (\sin\beta, \cos\beta\cos\alpha) = \cos\alpha_0\,(\sin\sigma, \cos\sigma)$. The parameter $\epsilon$ of the series in Section 5.1 contains the factor $\cos^2\alpha_0$, so each term $\epsilon^l\sin 2l\sigma$ is a polynomial in $x$ and $y$. The arcs $\sigma_1$ and $\sigma_2$ from the node have no meaning for the equator, and the solution does not need them. The longitude on the auxiliary sphere follows from the arc $\sigma_{12}$ between the points,

$$
\omega_{12} = \operatorname{atan2}\bigl(\sin\alpha_1\sin\sigma_{12},\; \cos\beta_1\cos\sigma_{12} - \sin\beta_1\cos\alpha_1\sin\sigma_{12}\bigr)
\tag{27w}
$$

**Slopes of rhumb lines.** The azimuth and the length of a rhumb line depend on the latitudes through $\psi_{12}$ and $\mu_{12}$. In Mercator's map of a sphere with radius $1$, the line is straight and has the length $L_{12} = \sqrt{\psi_{12}^2 + \lambda_{12}^2}$. On the ellipsoid it is $R_{12}$ times as long, with the mean radius

$$
R_{12} = R_q\,\frac{\mu_{12}}{\psi_{12}} = R_q\,\frac{\mu_{12}}{\chi_{12}}\,q
$$

Because of $R_q\,d\mu = R_\parallel\,d\psi$, this is the mean of the radius $R_\parallel$ of the parallels along the line with respect to the isometric latitude. It lies between the radii $r_i = R_\parallel(\phi_i)$ at both ends. The quotient rule gives its slopes for $\psi_1$ and $\psi_2$,

$$
D_1 = \frac{\partial R_{12}}{\partial\psi_1} = \frac{R_{12} - r_1}{\psi_{12}}, \qquad
D_2 = \frac{\partial R_{12}}{\partial\psi_2} = \frac{r_2 - R_{12}}{\psi_{12}}
\tag{27x}
$$

All slopes of the inverse problem follow from $s_{12} = R_{12}L_{12}$ and $\tan\alpha_{12} = \lambda_{12}/\psi_{12}$,

$$
\begin{aligned}
\frac{\partial s_{12}}{\partial\psi_1} &= \frac{D_1\lambda_{12}^2 - r_1\psi_{12}}{L_{12}}, &
\frac{\partial s_{12}}{\partial\psi_2} &= \frac{D_2\lambda_{12}^2 + r_2\psi_{12}}{L_{12}}, &
\frac{\partial s_{12}}{\partial\lambda_2} &= \frac{R_{12}\lambda_{12}}{L_{12}}, \\
\frac{\partial\alpha_{12}}{\partial\psi_1} &= \frac{\lambda_{12}}{L_{12}^2}, &
\frac{\partial\alpha_{12}}{\partial\psi_2} &= -\frac{\lambda_{12}}{L_{12}^2}, &
\frac{\partial\alpha_{12}}{\partial\lambda_2} &= \frac{\psi_{12}}{L_{12}^2}
\end{aligned}
\tag{27y}
$$

In the direct problem, the length and the azimuth give $R_q\,\mu_{12} = s_{12}\cos\alpha_{12}$ and $\lambda_{12} = \psi_{12}\tan\alpha_{12}$. The first relation leads to the slopes of the latitude, and the second one to those of the longitude,

$$
\begin{aligned}
\frac{\partial\phi_2}{\partial\phi_1} &= \frac{M(\phi_1)}{M(\phi_2)}, &
\frac{\partial\phi_2}{\partial\alpha_{12}} &= -\frac{s_{12}\sin\alpha_{12}}{M(\phi_2)}, &
\frac{\partial\phi_2}{\partial s_{12}} &= \frac{\cos\alpha_{12}}{M(\phi_2)}, \\
\frac{\partial\lambda_2}{\partial\psi_1} &= -\frac{\lambda_{12}(D_1 + D_2)}{r_2}, &
\frac{\partial\lambda_2}{\partial\alpha_{12}} &= \psi_{12} + \frac{\lambda_{12}^2 D_2}{r_2}, &
\frac{\partial\lambda_2}{\partial s_{12}} &= \frac{\sin\alpha_{12}}{r_2}
\end{aligned}
\tag{27z}
$$

The slopes for the latitudes themselves are $\partial/\partial\phi_i = \bigl(M(\phi_i)/r_i\bigr)\,\partial/\partial\psi_i$. For equal latitudes, $D_1$ and $D_2$ have the limit $-\tfrac{1}{2}\,r_1\sin\phi_1$. No other term contains a division by $\psi_{12}$ or $\lambda_{12}$ alone, so the formulas hold for parallels, meridians, and the equator, too.

For nearly equal latitudes, Eq. (27x) divides a small difference by a small number, which costs digits. The engines therefore split the quotients. Let $p(\chi) = \sum_{l=1}^{6} 2l\,C_{\mu\chi,\,l}\cos 2l\chi$, so that $R_\parallel = R_q\,(1 + p)\cos\chi$, and let $P = \mu_{12}/\chi_{12} - 1$. Then

$$
\frac{D_1}{R_q} = \bigl(1 + p(\chi_1)\bigr)\frac{q - \cos\chi_1}{\psi_{12}} + q^2\,\frac{P - p(\chi_1)}{\chi_{12}}, \qquad
\frac{D_2}{R_q} = \bigl(1 + p(\chi_2)\bigr)\frac{\cos\chi_2 - q}{\psi_{12}} + q^2\,\frac{p(\chi_2) - P}{\chi_{12}}
$$

The first quotients are those of the sphere. Let $A$ and $B$ be the two fractions in Eq. (27t), so that $q = hAB$. The definition of $h$ and the first part of Eq. (27t) give

$$
\frac{h - \cos\chi_1}{\psi_{12}} = -E\cos\chi_1, \qquad
\frac{\cos\chi_2 - h}{\psi_{12}} = -E\cos\chi_2, \qquad
E = \frac{hB}{2}\,\frac{\sin\chi_1 + \sin\chi_2}{\cos\chi_1 + \cos\chi_2}
$$

The rest, $(q - h)/\psi_{12} = h\,(AB - 1)/\psi_{12}$, and the last quotients are smooth functions of $\psi_{12}$ and $\chi_{12}$. For small differences, power series give them without any loss of digits.

Some slopes do not exist. The engines return zero for coincident points, for the longitude at the end of a rhumb line that starts at a pole, and for lines of the direct problems that end exactly at a pole. Section 4 of [Accuracy & Benchmarks](accuracy.md) contains the measured errors of all these derivatives. Section 6.3.10 combines them into the derivatives of a crossing.

---

## 6. Derived Geometric and Spatial Algorithms

### 6.1 Signed Cross-Track and Along-Track Distance

Given a reference track $P_1 \to P_2$ of length $s_{12}$ (initial azimuth $\alpha_{12}$) and a query point $P_3$ (at geodesic distance $s_{13}$ and azimuth $\alpha_{13}$ from $P_1$), the signed cross-track distance $d_{\mathrm{xt}}$ (positive to starboard/right, negative to port/left) and along-track intercept $s^*$ minimize the true WGS84 geodesic distance $r(s) = d_{\mathrm{geod}}(P(s), P_3)$ along the track $P(s)$. By Gauss's Lemma, an interior minimizer satisfies orthogonality between the local track azimuth $\alpha_{\mathrm{track}}(s)$ and the geodesic azimuth from $P(s)$ to $P_3$:

$$
f(s) = \cos\!\bigl(\alpha_{\mathrm{geod}}(P(s) \to P_3) - \alpha_{\mathrm{track}}(s)\bigr) = -\frac{dr}{ds} = 0
\tag{28}
$$

The nearest point of the track, the *foot*, comes from a fixed number of geodesics in the Rust and NumPy engines, without iteration (`dromic-core/src/geometry/{geodesic_foot,rhumb_foot}.rs`, `src/dromic/{_geodesic_foot,_rhumb_foot}.py`). The companion theory paper contains the proofs of the slopes below.

**Geodesic Cross-Track (`geodesic_cross_track`).** On the auxiliary sphere the track is a great circle, and the path to $P_3$ is the perpendicular from a point to this circle. Let $\omega$ be the difference of the longitudes of $P_3$ and $P_1$ on the sphere, $\sigma$ the arc from $P_1$ to the foot, and $\chi$ the arc from the foot to $P_3$, positive to the right. Let $\beta$ be the reduced latitude of the foot and $\alpha$ the azimuth of the track there. With $S = \cos\beta\sin\alpha$ and $g = \cos\beta\cos\alpha$, all these quantities are elementary functions of $\omega$. The longitudes on the ellipsoid differ by

$$
\lambda(\omega) = \omega - \Gamma(\omega), \qquad
\Gamma(\omega) = e^2\left(S\int_0^\sigma\frac{d\sigma}{1 + w} + g\int_0^\chi\frac{d\chi}{1 + w}\right), \qquad
w = \sqrt{1 - e^2\cos^2\beta}
\tag{29a}
$$

and the foot is the solution of $\lambda(\omega) = \lambda_{13}$. The slopes have closed forms,

$$
\frac{d\lambda}{d\omega} = \frac{M\,w}{\cos\chi}, \qquad
\frac{d\,d_{\mathrm{xt}}}{d\lambda} = a\,g
\tag{29b}
$$

with the geodesic scale $M$ of the perpendicular at $P_3$ and with $w$ at the foot. The first sample belongs to $\omega = \lambda_{13}$. Its value, its slope, and the leading term of the curvature give the position $\omega_0$ of the second sample. The first and the second variation then close the gap $\delta = \Gamma(\omega_0) - (\omega_0 - \lambda_{13})$ that is left. If $P_3$ is close to a pole of the great circle, a quarter of a revolution away from the track, a third sample is taken. Next to the focal points of the track the nearest point jumps, and there the distance itself is sampled at a fixed number of points. In the tests with 40 digits the errors of the two and three samples are below `0.1 nanometers`. The foot lies within half a revolution of $P_1$ in both directions.

**Rhumb Cross-Track (`rhumb_cross_track`).** Exact parallels ($\cos\alpha_{12} = 0$) admit the closed-form intercept $\lambda = \lambda_3$. Every other loxodrome is a straight line in the Mercator plane, and the distance $p$ of $P_3$ from this line follows from the coordinates alone. Let $\alpha_r$ be its azimuth, and let $\chi$ be the arc of the perpendicular on the auxiliary sphere. The reduced latitude $\beta$ of the foot and the difference $\omega$ of the longitudes on the sphere are elementary functions of $\chi$, and therefore

$$
p(\chi) = \cos\alpha_r\left(\omega - e^2\cos\beta\cos\alpha_r\int_0^\chi\frac{d\chi}{1 + w}\right) - \sin\alpha_r\,(\psi_3 - \psi), \qquad
\frac{d\,d_{\mathrm{xt}}}{dp} = a\cos\beta
\tag{29c}
$$

Two geodesics give the foot. The first one belongs to an arc $\chi_0$ that approximates the solution to a few digits. For $\lvert p\rvert \le 0.4$ it is a polynomial in $p$, and for larger distances the foot on the sphere gives it. This foot is a zero of an entire function along the line,

$$
\operatorname{Re}\bigl(e^{-i\alpha_r}\sinh(\psi + i(\lambda - \lambda_3))\bigr) = \cos\alpha_r\sinh\psi_3
\tag{29d}
$$

and six samples of this function give it. The gap $\delta_0 = p - p(\chi_0)$, with the slope and the curvature of $p(\chi)$ up to small terms, leads to the arc $\chi_1$ of the second geodesic. The gap $\delta = p - p(\chi_1)$ that is left there is smaller than $6 \times 10^{-9}$. Eq. (29c) removes it from the distance. Along the loxodrome, the foot moves in the Mercator plane at the rate

$$
\frac{dt}{dp} = \frac{m\cos\alpha_r\sin\beta}{wM\cos\beta + m\sin\alpha_r\sin\beta}
\tag{29e}
$$

where $am$ is the reduced length of the perpendicular and $M$ its geodesic scale. Since $\delta$ is known, every result has its own bound: the distance changes by at most $\tfrac14a\sqrt{1 + (dt/dp)^2}\,\delta^2/\sqrt{1 - e^2}$ beyond the first order, which is less than `0.06 nanometers`. Points with a larger gap, next to the places where two feet merge, are treated by a fixed number of samples of the distance itself. An oblique loxodrome passes $P_3$ once per revolution. The turns next to the segment count, which means that the longitude of $P_3$ lies at most half a revolution before $P_1$ or behind $P_2$. Only if a pole is nearer than the feet on these turns, all turns count. Oblique loxodromes end $10^{-12}\ \mathrm{rad}$ (6 micrometers) before the poles, so that the longitudes of their end points remain finite.

**Segment Clamping (`clamp=True`).** The result belongs to the nearest point of the segment itself. If the foot lies outside $[0, s_{12}]$, this is the nearer end point, $\min(d_{\mathrm{geod}}(P_1, P_3),\; d_{\mathrm{geod}}(P_2, P_3))$, which avoids errors on segments longer than $10\,000\ \mathrm{km}$. On long loxodromes an end point can also be nearer than a foot between the end points, so all three distances are compared.

### 6.2 Intersection of Two Geodesics and of Two Rhumb Lines

Let two geodesics pass through $P_1$ and $P_2$ with the azimuths $\alpha_1$ and $\alpha_2$. Their great circles on the auxiliary sphere have unit normal vectors $\mathbf{n}_1$ and $\mathbf{n}_2$. Collinear or coincident tracks are rejected uniformly (including polar tracks with distinct longitudes) whenever:

$$
\lVert \mathbf{n}_1 \times \mathbf{n}_2 \rVert_2 \le 10^{-12}
\tag{30}
$$

**One equation for one angle.** Let $\omega$ be the difference of the longitudes of $P_2$ and $P_1$ on the auxiliary sphere. The crossing of the great circles is an elementary function of $\omega$. Let $\beta$ be its reduced latitude, let $\gamma_1$ and $\gamma_2$ be the azimuths of the two geodesics there, and let $\sigma_1$ and $\sigma_2$ be the arcs from $P_1$ and $P_2$. We write $S_i = \cos\beta_i\sin\alpha_i$, $g_i = \cos\beta\cos\gamma_i$, and $\nu = \sin(\gamma_1 - \gamma_2)$. Both geodesics reach the crossing at the same longitude if $\lambda(\omega) = \lambda_{12}$ with

$$
\lambda(\omega) = \omega - \Gamma(\omega), \qquad
\Gamma(\omega) = e^2\left(S_1\int_0^{\sigma_1}\frac{d\sigma}{1 + w} - S_2\int_0^{\sigma_2}\frac{d\sigma}{1 + w}\right), \qquad
s_i = a\int_0^{\sigma_i} w\,d\sigma
\tag{31a}
$$

If the second geodesic turns about the axis, the sphere and the ellipsoid have the same angles at the crossing, lengths differ there by the factor $w$, and the parallel has the radius $a\cos\beta$ on both. This gives the slopes

$$
\frac{d\lambda}{d\omega} = w, \qquad
\frac{ds_1}{d\lambda} = \frac{a\,g_2}{\nu}, \qquad
\frac{ds_2}{d\lambda} = \frac{a\,g_1}{\nu}
\tag{31b}
$$

with $w$ at the crossing. The first of them lies between $1 - f$ and $1$ for every angle between the geodesics.

**Two samples.** The sample at $\omega = \lambda_{12}$ gives the position $\omega_0 = \lambda_{12} + v_0$ of the second one with $v_0 = \Gamma/w - w'\Gamma^2/(2w^3)$ and $w' = e^2\sin\beta\,g_1g_2/(w\nu)$. There the gap $\delta = \Gamma(\omega_0) - v_0$ is left, and the lengths are

$$
s_1 + \frac{a\,g_2}{\nu}\,\delta - \frac{a\sin\beta\,(2g_1 + S_2\nu)}{2w\nu^2}\,\delta^2, \qquad
s_2 + \frac{a\,g_1}{\nu}\,\delta - \frac{a\sin\beta\,(2g_2 - S_1\nu)}{2w\nu^2}\,\delta^2
\tag{31c}
$$

where all quantities belong to $\omega_0$. Let $\kappa = \lvert\nu\rvert / \sqrt{1 - \tfrac12(S_1^2 + S_2^2)}$. If $\lvert\Gamma\rvert \le \kappa/32$ at the first sample, the errors of both lengths are below $4 \times 10^{-23}\,a$ in exact arithmetic for all $0 < f \le 1/290$ (companion theory paper, Theorem 37). If this condition fails, both longitudes count from the points where the geodesics cross the equator. Then it holds for every pair of geodesics, however small the angle is (Theorem 26).

**Nearest crossing.** Two geodesics cross again and again. A crossing with

$$
\lvert s_1 \rvert + \lvert s_2 \rvert \le \pi b
\tag{32}
$$

is the nearest one (Theorem 27). If neither of the two opposite crossings of the great circles satisfies this, Section 6.2.1 gives the nearest crossing.

**Small angles.** A small angle makes the place of the crossing uncertain, but both lengths have to lead to the same point. If the sine of the angle is smaller than the distance of the given points on the sphere, the second length is therefore adapted to the first one. Next to a pole, points can be close to each other in spite of very different longitudes. For this reason the same happens if the sine is smaller than an eighth of $\sin\sigma_1$.

**Finite segments (`geodesic_segment_intersect`).** The geodesics through the end points follow from Section 5.4. Crossings within $[-10^{-6}\ \mathrm{m},\; L + 10^{-6}\ \mathrm{m}]$ of both segments are accepted, and lengths are clamped into $[0, L]$. Segments that meet only after the longer way around the Earth are covered as well. If the segments are almost parallel or almost half of the circumference long, the passes of Section 6.2.1 show the crossing. Missed, degenerate, or overlapping segments return $\mathrm{NaN}$.

**Lists of segments (Original).** Most pairs of a long list do not cross. The Rust engine excludes nearly all of these pairs in binary32 before it computes a geodesic, and the results do not change. The test draws both geodesics on the unit sphere with the same geodetic latitudes and longitudes.

**Theorem (Geodesics Next to Great Circles).** *(a) The image of a geodesic with $0 < f < 1$ has the geodesic curvature*

$$
\kappa = \frac{e^2 (1 - e^2)(1 - e^2\sin^2\alpha_0)\,\sin\alpha_0\sin\phi}{\bigl(1 - e^2\bigl[(1 - e^2\sin^2\alpha_0)\sin^2\phi + (2 - e^2)\sin^2\alpha_0\bigr]\bigr)^{3/2}}, \qquad
\lvert\kappa\rvert \le \kappa_0 = \frac{e^2}{2(1 - e^2)}
\tag{31d}
$$

*(b) An image of the length $\ell < \pi$ stays within $\delta = \kappa_0\,(1/\cos\frac{\ell}{2} - 1)$ of the great circle through its ends. (c) Two segments with the values $\delta_1$ and $\delta_2$ do not meet if both ends of one of them lie on the same side of the great circle of the other one, farther than $\delta_1 + \delta_2$ from it. All distances are measured perpendicular to the plane of the great circle. The bound $\kappa_0$ is attained at the latitude of 45 degrees by a geodesic that runs eastward.*

*Proof.* A curve on the unit sphere with the azimuth $\alpha''$ and the curvature $\kappa$ satisfies $d(\cos\phi\sin\alpha'')/d\phi = \kappa\cos\phi$. For the image $\tan\alpha'' = (M/N)\tan\alpha$, and Clairaut's equation is $\cos\phi\sin\alpha = W\sin\alpha_0$ with $W^2 = 1 - e^2\sin^2\phi$. Hence $\cos\phi\sin\alpha'' = (1 - e^2)\sin\alpha_0/\sqrt{Q}$, where $Q$ is the expression in the outer parentheses of Eq. (31d), and the derivative gives $\kappa$. For the bound let $m = M/N = (1 - e^2)/W^2 \le 1$ and $q^2 = \cos^2\alpha + m^2\sin^2\alpha$. Then $Q = W^2 q^2$ and $1 - e^2\sin^2\alpha_0 = \cos^2\alpha + m\sin^2\alpha$. Because of $q \ge m$ and $q^2 \ge m\,(\cos^2\alpha + m\sin^2\alpha)$ we have $Q^{3/2} \ge (1 - e^2)^2\,(1 - e^2\sin^2\alpha_0)/W$, hence $\lvert\kappa\rvert \le e^2\cos\phi\,\lvert\sin\phi\sin\alpha\rvert/(1 - e^2) \le \kappa_0$. For $\alpha = 90°$ and $\phi = 45°$ all of these are equalities.

For (b), let $\mathbf{n}$ be the normal vector of the plane through the center and the two ends, and let $y = \mathbf{n}\cdot\mathbf{x}$ along the image $\mathbf{x}(t)$ with the arc length $t$. A curve on the unit sphere satisfies $\mathbf{x}'' = -\mathbf{x} - \kappa\,\mathbf{x}\times\mathbf{x}'$, so $\lvert y'' + y\rvert \le \kappa_0$, and $y = 0$ at both ends. The function $\eta = \kappa_0\,(\cos(t - \frac{\ell}{2})/\cos\frac{\ell}{2} - 1)$ satisfies $\eta'' + \eta = -\kappa_0$ and has the same zeros. Then $\eta \pm y$ is concave in the sense of $u'' + u \le 0$ and vanishes at both ends, so it is not negative for $\ell < \pi$.

For (c), let $\mathbf{n}$ now belong to the great circle of the one segment, and let $z = \mathbf{n}\cdot\mathbf{x}$ along the image of the other one, whose length is $\ell$. For a suitable sign of $\mathbf{n}$ both end values of $z$ are at least some $c > \delta_1 + \delta_2$. Let $\zeta$ be the solution of $\zeta'' + \zeta = 0$ with the same end values. Its values satisfy $\zeta \ge c\cos(t - \frac{\ell}{2})/\cos\frac{\ell}{2} \ge c$. The argument for (b) applies to $z - \zeta$ and shows that $z$ is at least $c$ minus the $\delta$ of the other segment. This is more than the $\delta$ of the one segment, whose image stays within $\lvert\mathbf{n}\cdot\mathbf{x}\rvert \le \delta$. $\blacksquare$

On WGS84 $\kappa_0 = 0.0034$, and $\delta$ is only 66 m for a segment of 1,000 km. The software uses $\kappa_0 = 0.0035$ together with the arc between the ends in place of $\ell$, which is shorter by less than 0.04 % for all segments that it treats in this way (up to 148 degrees). For two rhumb segments the same test is exact on the Mercator map, where both are straight, and only rounding errors matter. In binary32 these errors are at most $1.5 \times 10^{-5}\,(1 + 1/\cos\phi)$ times the sum of all coordinate differences between the ends, where $\phi$ is the highest of the four latitudes. For rhumb segments a term is added that grows with the difference of the isometric latitudes. `paper/margin_bound.py` proves both margins, and the software adds them to $\delta_1 + \delta_2$. Pairs that the test does not exclude go to the full solver (`dromic-core/src/geometry/segment_filter.rs`).

Parts (b) and (c) hold for any two curves with bounds of their curvature, and so the test also separates a geodesic from a rhumb segment. Along the image of a rhumb line $\tan\alpha'' = (M/N)\tan\alpha$ with the constant $\alpha$. The equation $\kappa = d(\sin\alpha'')/d\phi - \tan\phi\sin\alpha''$ then gives

$$
\lvert\kappa\rvert \le \tan\lvert\phi\rvert + \frac{2}{\sqrt{27}}\,\frac{e^2}{1 - e^2} \le \tan\lvert\phi\rvert + 0.003 \qquad (f \le 1/290) .
\tag{31e}
$$

The latitude is monotone along the segment, so its largest value belongs to one of the ends. The length $\ell$ of the image is at most 1.0001 times that of the hypotenuse with the legs $\lvert\phi_2 - \phi_1\rvert$ and $\cos\phi_w\,\lvert\lambda_2 - \lambda_1\rvert$, where $\phi_w$ is the latitude of the segment next to the equator, because $M/N$ varies by less than $e^2$. The software uses $1/\cos\frac{\ell}{2} - 1 \le \frac{\ell^2}{8}/(1 - \frac{5}{48}\ell^2)$, whose series has the larger coefficients, and it applies the test up to $\ell^2 = 2.5$. The margin of the rounding errors is the one of two geodesics.

**Two rhumb lines (`rhumb_intersect`).** In the Mercator plane with the coordinates $(\lambda, \psi)$ rhumb lines are straight, so their crossings need no equation there. Let the rhumb lines pass through $P_1$ and $P_2$ with the azimuths $\alpha_1$ and $\alpha_2$, let $\Psi = \psi_2 - \psi_1$, and let $\Lambda = \lambda_2 - \lambda_1 + 2\pi k$ with $k \in \mathbb{Z}$. Each number $k$ of additional revolutions belongs to one crossing. The ways from $P_1$ and $P_2$ to it have the lengths

$$
t_1 = \frac{\Lambda\cos\alpha_2 - \Psi\sin\alpha_2}{\sin(\alpha_1 - \alpha_2)}, \qquad
t_2 = \frac{\Lambda\cos\alpha_1 - \Psi\sin\alpha_1}{\sin(\alpha_1 - \alpha_2)}
\tag{32a}
$$

in this plane. Rhumb lines with $\lvert\sin(\alpha_1 - \alpha_2)\rvert \le 10^{-12}$ do not cross, apart from two meridians, which meet at the poles.

**Back to the ellipsoid.** On the way from $P_1$ the isometric latitude changes by $x = t_1\cos\alpha_1$. For $x \ge 0$ the conformal latitude $\chi$ changes by

$$
2\arctan\frac{c\,E}{u\,E + u + v}, \qquad
E = e^{x} - 1, \quad c = \cos\phi_1, \quad u = c\,e^{\psi_1}, \quad v = c\,e^{-\psi_1}
\tag{32b}
$$

For $x < 0$ the numbers $u$ and $v$ change places, and $E$ belongs to $\lvert x\rvert$. All terms are positive, so nothing cancels. The geodetic latitude and the length of the meridian follow from the series of Section 1 in $\sin 2k\chi$,

$$
\phi = \chi + \sum_{k=1}^{6} C_{\phi\chi,\,k}\sin 2k\chi, \qquad
s_1 = \frac{R_q}{\cos\alpha_1}\left[\chi + \sum_{k=1}^{6} C_{\mu\chi,\,k}\sin 2k\chi\right]_{P_1}^{X}
\tag{32c}
$$

where $X$ is the crossing. The differences of the sines are products, $\sin 2k\chi - \sin 2k\chi_1 = 2\cos k(\chi + \chi_1)\sin k(\chi - \chi_1)$, so both sums are accurate for points close to each other. On WGS84 the six terms have an error below $2.2 \times 10^{-18}$ rad (`0.02 nanometers`) for the latitude, and the relative error of the lengths is below $6 \times 10^{-19}$ in exact arithmetic for all pairs of rhumb lines (companion theory paper, Proposition 38, with a proof in ball arithmetic by `paper/inverse_bound.py`). Other ellipsoids with $\lvert f\rvert \le 0.01$ take eight terms. For a parallel the software replaces $\cos\alpha = 0$ by $10^{-25}$, which does not change any digit. There is no iteration and no test of convergence.

**Nearest crossing.** Let $\lvert\cos\alpha_1\rvert \le \lvert\cos\alpha_2\rvert$. As a function of the length of the meridian, $\lvert s_1\rvert + \lvert s_2\rvert$ is convex, and it is smallest at $P_1$. The crossing would be $P_1$ for the real number of revolutions

$$
k_0 = \frac{\Psi\tan\alpha_2 - (\lambda_2 - \lambda_1)}{2\pi}
\tag{32d}
$$

so only $\lfloor k_0\rfloor$ and $\lceil k_0\rceil$ are compared. The time does not depend on the number of revolutions. If $\lvert\cos\alpha_1\rvert = \lvert\cos\alpha_2\rvert$, all crossings between the parallels of $P_1$ and $P_2$ have the same sum, and the one in the middle is returned.

**Small angles.** If $\lvert\sin(\alpha_1 - \alpha_2)\rvert < 1/8$, the longer way follows from the shorter one, for example $t_2 = t_1\cos(\alpha_1 - \alpha_2) - (\Lambda\sin\alpha_2 + \Psi\cos\alpha_2)$, so both lengths lead to the same point.

**Rhumb segments (`rhumb_segment_intersect`, `rhumb_segment_intersections`).** The differences of the coordinates in the Mercator plane give the azimuths of both segments. A segment covers at most half a revolution, so only two numbers $k$ are possible, or a third one for two half revolutions that touch each other. The ways (32a) show whether a crossing lies on both segments before anything is computed on the ellipsoid. Crossings are accepted up to $10^{-6}\ \mathrm{m}$ beyond the ends, and lengths are clamped. A common end of two segments is a crossing for every angle above the limit.

#### 6.2.1 All Crossings of Two Geodesics (Original)

Karney [10] lists the crossings within a given distance by a search. It starts an iteration from many places and removes the crossings that it finds twice. The way of a geodesic through the two hemispheres shows without a search which crossings exist, and two samples lead to each of them. This gives `geodesic_intersections_within`. It also proves two statements that [10] obtains from numerical samples, the smallest distance between two crossings and the conjecture that the crossing of two segments is the one closest to their midpoints. Both hold for all ellipsoids whose polar axis is at most twice as long as the equatorial one, and the conjecture is false for all longer ones. The manuscript `paper/two_geodesics.tex` contains them, too.

**Passes.** Let $0 \le f < 1$, let $\sigma$ be the arc on the auxiliary sphere from a northward crossing of the equator, and let $S = \lvert\sin\alpha_0\rvert$ and $C = \cos\alpha_0$ with the azimuth $\alpha_0$ there. With $\sin\beta = C\sin\sigma$, $D = \cos^2\beta$, and $w = \sqrt{1 - e^2D}$ the longitudes $\omega$ on the sphere and $\lambda$ on the ellipsoid and the length satisfy

$$
d\omega = \frac{S}{D}\,d\sigma, \qquad d\lambda = w\,d\omega, \qquad ds = a\,w\,d\sigma, \qquad 1 - f \le w \le 1 .
\tag{32e}
$$

A *pass* is the part of a geodesic between two successive crossings of the equator. It has the arc $\pi$ and lies in one hemisphere, with a vertex in the middle. Its longitude and its length are

$$
P = \pi - e^2S\int_0^{\pi}\frac{d\sigma}{1 + w}, \qquad H = a\int_0^{\pi}w\,d\sigma .
\tag{32f}
$$

The direction of travel does not change the crossings, so let both geodesics run eastward, and let $S_1 \le S_2$. Geodesic 1 is the steeper one, and geodesic 2 is the flatter one. At the same $\sigma$ the flatter geodesic has the larger $D$ and the smaller $w$. Hence $\pi(1 - f) \le P_2 \le P_1 \le \pi$ and $\pi b \le H_2 \le H_1$.

**Equal latitudes.** All results rest on one comparison. Let $S_1 < S_2$. While geodesic 2 travels, let geodesic 1 move on the half revolution between two of its vertices such that both always have the same latitude. This is possible because geodesic 1 reaches higher latitudes. Since $C_i^2\cos^2\sigma_i = D - S_i^2$,

$$
\frac{d\sigma_1}{d\sigma_2} = z = \frac{C_2\cos\sigma_2}{C_1\cos\sigma_1}, \qquad \lvert z\rvert < 1 ,
\tag{32g}
$$

and both geodesics have the same $D$ and $w$. By Eq. (32e) the differences $\omega_2 - \omega_1$ and $\lambda_2 - \lambda_1$ grow, and so do $s_2 - s_1$ and $s_2 + s_1$.

**Theorem 24 (One Crossing for Every Pair of Integers).** *Let $f < 1$ and $0 < S_1 < S_2$, and let the longitudes be followed along both geodesics from two given points. Each half revolution of geodesic 1 between two vertices has exactly one crossing with $\lambda_2 - \lambda_1 = 2\pi k$ for every integer $k$. There are no other crossings.*

*Proof.* On this half revolution there is exactly one point with the latitude of a given point of geodesic 2. While geodesic 2 runs through all its arcs, $\lambda_2 - \lambda_1$ grows by $2P_2$ in every revolution, so it takes every value exactly once. $\blacksquare$

**Theorem 25 (Which Passes Cross).** *Let $0 \le f < 1$ and $0 < S_1 < S_2 < 1$. Let a pass of each geodesic lie in the same hemisphere, and let $x$ be the longitude where the pass of geodesic 2 starts as seen from the start of the other one, $0 \le x < 2\pi$. The passes cross once in the first half of the pass of geodesic 1 if $x \ge 2\pi - P_2$, they cross once in its second half if $P_1 - P_2 \le x < P_1$, and otherwise they do not cross. A crossing on the equator counts for the pass of geodesic 2 that ends there. If the passes do not cross and $f \le 1/3$, the pass of geodesic 1 crosses the passes of geodesic 2 one revolution earlier and one revolution later.*

*Proof.* We follow geodesic 2 along its pass and compare equal latitudes. If geodesic 1 moves on the first half of its pass, it starts and ends at the start of this pass, and $\lambda_2 - \lambda_1$ grows from $x$ to $x + P_2$. If it moves on the second half, it starts and ends at the end of the pass, and the difference grows from $x - P_1$ to $x - P_1 + P_2$. The passes cross where the difference is a multiple of $2\pi$. Because of $P_2 \le P_1 \le \pi$ this can only be $2\pi$ in the first case and $0$ in the second one. The last statement follows if $x \pm 2P_2$ takes the place of $x$, because $3P_2 \ge 3\pi(1 - f) \ge 2\pi$. $\blacksquare$

The passes cross, in other words, if and only if their ends interlace on the equator. The values of $x$ without a crossing cover only $2\pi - 2P_2 \le 2\pi f$ of the $2\pi$. Two passes through the same hemisphere therefore nearly always cross on the Earth.

**Theorem 26 (Small Angles).** *Let $0 \le f < 1$, and let all longitudes count from the starts of two passes through the same hemisphere. For two points of these passes with the same latitude let $\Gamma = (\omega_2 - \omega_1) - (\lambda_2 - \lambda_1)$, let $\theta$ be the angle between both great circles after one of them has been turned about the axis until the two points coincide, and let $\kappa = \sin\theta / \sqrt{1 - \tfrac12(S_1^2 + S_2^2)}$ as in Section 6.2. Then*

$$
\lvert\Gamma\rvert \le \pi f\kappa .
\tag{32h}
$$

On WGS84 $\pi f = 0.0105 < 1/32$. Two samples therefore lead to every crossing, however small the angle is.

*Proof.* Let first $S_1 < S_2$. By Eq. (32g) the difference $\int h\,d\omega_2 - \int h\,d\omega_1$ grows along the pass of geodesic 2 for every function $h(\beta) \ge 0$. We insert $h = 1 - w$ and $h = w - (1 - f)$ and write $\Omega = \omega_2 - \omega_1$ and $\Gamma_i = \pi - P_i$. With geodesic 1 on the first half of its pass both differences start at $0$, so $0 \le \Gamma \le f\,\Omega$ and $\Gamma \le \Gamma_2$. On the second half the values at the ends give $-\Gamma_1 \le \Gamma \le \Gamma_2 - \Gamma_1$ and $f\,\Omega \le \Gamma$ with $\Omega \le 0$. By Eq. (32f)

$$
\Gamma_2 - \Gamma_1 = e^2\int_0^{\pi}\Bigl(\frac{S_2 - S_1}{1 + w_2} + \frac{S_1\,(w_1 - w_2)}{(1 + w_1)(1 + w_2)}\Bigr)\,d\sigma .
$$

The first fraction is at most $(S_2 - S_1)/(2 - f)$, because $w_2 \ge 1 - f$. For the second one we use that $w_1^2 - w_2^2 = e^2(S_2^2 - S_1^2)\sin^2\sigma$ and $w_1^2 \ge e^2(1 - S_1^2)\sin^2\sigma \ge e^2(1 - S_1S_2)\sin^2\sigma$. With $S_1(S_1 + S_2) \le 2S_1S_2$ and $2w_1^2 \le (1 + w_1)(w_1 + w_2)$ it is at most $(S_2 - S_1)\,S_1S_2/((2 - f)(1 - S_1S_2))$. Because of $e^2 = f\,(2 - f)$ this gives

$$
\Gamma_i \le \pi f S_i, \qquad \Gamma_2 - \Gamma_1 \le \frac{\pi f\,(S_2 - S_1)}{1 - S_1S_2} .
\tag{32i}
$$

It is therefore sufficient to show for $X = \sin^2(\Omega/2)$ that (a) $\kappa \ge \sqrt X \ge \lvert\Omega\rvert/\pi$ if $X \le \tfrac12$, (b) $\kappa \ge S_2$ if $X \ge \tfrac12$, and (c) $\kappa \ge (S_2 - S_1)/(1 - S_1S_2)$ in all cases. After a turn by $\Omega$ the planes of the great circles have $\cos\theta = S_1S_2 + C_1C_2\cos\Omega$. With $p = C_1C_2$, $A = 1 - S_1S_2 - p$, and $B = 1 + S_1S_2 - p$ this gives

$$
\sin^2\theta = (A + 2pX)\bigl(B + 2p\,(1 - X)\bigr), \qquad q^2 = 1 - \tfrac12(S_1^2 + S_2^2) = p + \tfrac12AB, \qquad (S_2 - S_1)^2 = A\,(2 - B) .
\tag{32j}
$$

For (a) we find $\sin^2\theta - Xq^2 = AB\,(1 - \tfrac12X) + p\,\bigl(2A(1 - X)^2 + 2BX^2 + X(3 - 4X)\bigr) \ge 0$. For (b) and (c) we use that $\sin^2\theta$ is a concave function of $X$. At $X = \tfrac12$ and $X = 1$ it has the values $1 - S_1^2S_2^2$ and $(S_1C_2 + C_1S_2)^2$. Both are at least $S_2^2q^2$, because the differences are at least $1 - S_2^2 + \tfrac12S_2^2(S_2^2 - S_1^2)$ and $S_1^2(1 - S_2^2) + \tfrac12S_2^2(S_2^2 - S_1^2)$. At $X = 0$ and $X = 1$ the values are $A(2 - A)$ and $B(2 - B)$, and the first one is not larger, because $A \le B$ and $A + B \le 2$. Since $q^2 \le 1 - S_1S_2$ and $p \le 1 - S_1S_2$,

$$
\frac{\kappa^2}{(S_2 - S_1)^2} \ge \frac{2 - A}{(2 - B)(1 - S_1S_2)} = \frac{1 + S_1S_2 + p}{(1 - S_1S_2 + p)(1 - S_1S_2)} \ge \frac{1}{(1 - S_1S_2)^2} .
$$

For $S_1 = S_2$ the statement follows by continuity. $\blacksquare$

**Cut points.** Let a geodesic start in a point $Q$, and let $c$ be the length up to its *cut point*, the last point up to which it is a shortest path from $Q$. For $f \ge 0$ this is half a revolution, $c = H$, by Theorem 14. For $f < 0$ it is the place where the longitude has changed by $\pi$ (Itoh and Kiyohara 2004, Sinclair and Tanaka 2007), and for a meridian the limit of these places for the geodesics close to it.

**Theorem 27 (Distance between Two Crossings).** *Let $-1 \le f < 1$, and let $\Delta_1$ and $\Delta_2$ be the lengths from a crossing $Q$ to another crossing of two different geodesics, measured along both of them. Let $c_1$ and $c_2$ be the lengths from $Q$ to the cut points of both geodesics in these directions. Then*

$$
\Delta_1 + \Delta_2 \ge c_1 + c_2 .
\tag{32k}
$$

*For $f \ge 0$ this is $H_1 + H_2 \ge 2\pi b$. The distance of a crossing from two points, one on each geodesic, shall be the sum $\lvert s_1\rvert + \lvert s_2\rvert$ of the lengths from there, and $c_{\min}$ shall be the smallest length $c$ on the ellipsoid. (a) A crossing with a distance of at most $c_{\min}$ is therefore a closest one. (b) If two segments cross and each of them is the only shortest path between its ends, this crossing is closer to their midpoints than every other crossing of both geodesics.*

*Proof for $f \ge 0$.* We need one more inequality. If $S_1 \le S_2$, then

$$
H_1 \le H_2 + a S_2\,(\pi - P_2) .
\tag{32l}
$$

If the start of a pass stays fixed and $S$ grows, its end moves along the equator. The geodesic meets the equator there at an angle whose cosine is $S$, so the first variation of the length gives $dH/dS = a\,S\,dP/dS$. Since $P$ does not grow with $S$, the integral from $S_1$ to $S_2$ is $H_1 - H_2 \le aS_2(P_1 - P_2) \le aS_2(\pi - P_2)$.

Let $S_1 < S_2$. We use the numbers of Theorem 24. Let geodesic 2 have the arc $t$ while geodesic 1 moves between two of its vertices at the same latitude, and let $L = \lambda_2 - \lambda_1$. If geodesic 1 goes $n$ half revolutions forward and geodesic 2 goes $n$ half revolutions back, their latitudes stay equal, and the crossings are the solutions of $L(t) = 2\pi k + n(P_1 + P_2) + \text{const}$. From $Q$ to the other crossing let $n$ grow by $m$ and $k$ by $j$, with $m > 0$, or $m = 0$ and $j > 0$. Let $r$ and $\ell$ be the changes of $s_1$ and $s_2$ at equal latitudes. The lengths from $Q$ are then $x_1 = mH_1 + r$ and $x_2 = \ell - mH_2$.

1. For $m = 1, 2$ and $j \ge 0$ the function $L$ grows by at least $2mP_2$, so $t$ grows by at least $m$ revolutions. Since $s_2 + s_1$ grows, $\ell + r \ge 2mH_2$ and $x_1 + x_2 \ge m(H_1 + H_2)$.
2. For $m = 1, 2$ and $j < 0$ it grows by at most $m(P_1 + P_2) - 2\pi \le 2(m - 1)P_2$, and $s_2 - s_1$ grows, too. Hence $\ell - r \le 2(m - 1)H_2$ and $x_1 - x_2 \ge mH_1 + (2 - m)H_2 \ge H_1 + H_2$.
3. For $m \ge 3$ we have $\lvert r\rvert \le H_1$ and $\lvert x_1\rvert \ge 2H_1$.
4. For $m = 0$ and $j \ge 1$ it grows by at least $2\pi$. One revolution accounts for $2P_2$, on which $s_2$ grows by $2H_2$. For the rest we use $dL/dt < 2wS_2/D \le 2w/S_2$, so $s_2$ grows by at least $\tfrac12aS_2$ times as much as $L$. With Eq. (32l) this gives $x_2 \ge 2H_2 + aS_2(\pi - P_2) \ge H_1 + H_2$.

If $S_1 = S_2$, or if a geodesic is a meridian or the equator, Eq. (32k) follows by continuity, because a crossing at an angle other than $0$ moves continuously with the azimuths. Part (a) is the triangle inequality on both geodesics. For part (b) let the segments reach from the crossing in the direction of the other one by $q_1$ and $q_2$. The other crossing is farther from the midpoints by at least $\Delta_1 + \Delta_2 - q_1 - q_2$, and $q_i \le c_i$. Both distances can only agree if $q_i = c_i = H_i$, so that each segment leads from $Q$ to a cut point. Half a revolution and its mirror image, which starts with the azimuth $\pi - \alpha$ instead of $\alpha$, have the same ends and the same length. They are different unless $Q$ is a vertex. If $Q$ is a vertex of both geodesics but not a pole, then both are the same. Two meridians through a pole $Q$ meet at the other pole, and no segment between the poles is the only shortest path.

*Proof for $-1 \le f < 0$.* We may assume that geodesic 1 ends before its cut point, because otherwise nothing remains to be shown. The way from $Q$ along geodesic 1 to the other crossing and back along geodesic 2 to its cut point is not shorter than $c_2$, hence $\Delta_1 + \Delta_2 \ge 2c_2$. Let therefore $c_1 > c_2$. We turn geodesic 2 about $Q$. In the beginning it is the mirror image of geodesic 1, both meet in their cut points, and both sides of Eq. (32k) agree. While geodesic 2 turns into its place, the crossing moves along geodesic 1. By the first variation of the length the difference $\Delta_1 + \Delta_2 - c_1 - c_2$ does not fall if the geodesic curvatures of the two circles around $Q$ that belong to both ways satisfy $k_1 + k_2 \le 0$ on geodesic 2 between its cut point and the crossing.

Let $a = 1$, $\varepsilon = b^2 - 1$, $D = \cos^2\beta$, and $w^2 = 1 + \varepsilon D$. Let $\lambda$ be the change of longitude from $Q$, and let $J$ be the distance between neighboring geodesics from $Q$, divided by the angle between them. With the angle $\psi$ between a geodesic and the parallel, $\cos\psi = S/\sqrt D$, and $g = \sin\beta/w$ the function $y = J/\sqrt D$ and the geodesic curvature $k$ of the circle around $Q$ satisfy

$$
\frac{d^2y}{d\lambda^2} = -\frac{1 + 2\varepsilon D - \varepsilon D^2}{w^4}\,y , \qquad
\sqrt D\,k = \frac{\cos\psi}{y}\frac{dy}{d\lambda} + g\sin\psi .
$$

The factor of $y$ lies between $\tfrac14$ and $1$ if and only if $b \le 2$. Up to the first conjugate point Sturm's comparison therefore gives $\tfrac1y\,dy/d\lambda \le \tfrac12\cot\tfrac\lambda2$. If the way with the change of longitude below $\pi$ has the smaller $S$, and if the other way descends where its longitude has changed by $\pi$, then both ways meet in the southern hemisphere, and this bound alone gives $k_1 + k_2 \le 0$. If it has the larger $S$, we need the stronger bound $S\,k \le \tfrac12\cot\tfrac\lambda2$. It holds along both geodesics, also after they have passed close to a pole. The bound is an equality on the equator for $b = 2$. There the two ways to a point have the lengths $s$ and $2\pi - s$, and in general

$$
k_1 + k_2 = \frac{\sin(2\pi/b)}{b\,\sin(s/b)\,\sin((2\pi - s)/b)} ,
$$

which is not positive exactly for $b \le 2$. Appendix A of the manuscript `paper/two_geodesics.tex` contains the complete proof.

The shortest way to a cut point belongs to a meridian that leads from the reduced latitude $\beta_0$ over the pole to the same latitude. Its length is

$$
c_{\min} = 2\int_{\beta_0}^{\pi/2} w\,d\beta , \qquad
\tan\beta_0 = \varepsilon\int_{\beta_0}^{\pi/2}\frac{d\beta}{1 + w} .
\tag{32m}
$$

$\blacksquare$

**Other surfaces.** Eq. (32k) is not limited to ellipsoids of revolution. *Let the curvature of a complete surface be at least $\kappa > 0$, and let two different geodesics lead from $Q$ to $R$. If $\Delta_1 + \Delta_2 \ge \pi/\sqrt\kappa$, then Eq. (32k) holds. This is always the case if their cut points are at least $\pi/(2\sqrt\kappa)$ away from $Q$.*

Let $\kappa = 1$, and let geodesic 1 be the one that ends before its cut point. If there is none, both statements are clear. Then geodesic 1 is the only shortest path from $Q$ to $R$, so $\Delta_1 < \Delta_2$ and $\Delta_2 > c_2$. Let $Z_1$ and $Z_2$ be the cut points, $v = c_1 - \Delta_1$ the length from $R$ ahead to $Z_1$, and $u = \Delta_2 - c_2$ the length from $R$ back to $Z_2$. We have to show $v \le u$. No shortest path is longer than $\pi$, by Toponogov's theorem for two opposite directions, so let $u < \pi$.

The way from $Q$ over $R$ to $Z_2$ is not shorter than $c_2$, hence $\Delta_1 + \Delta_2 \ge 2c_2$. This proves the last statement. For the first one we choose $\rho_1 \le \Delta_1$ and $\rho_2 \le \Delta_2$ with $\rho_1 + \rho_2 = \pi$. Let $P_1$ and $P_2$ be the points of both geodesics at these lengths before $R$, and let $\chi$ be the angle in $R$ between the direction to $Z_1$ and the direction back along geodesic 2. Toponogov's theorem [17; 19, Chapter 2] compares two geodesics from $R$ with two great circles of the same lengths and the same angle. If the first geodesic is a shortest path and the second one is not longer than $\pi$, their ends are not farther apart than those of the great circles.

Let $m(t)$ be the distance between the ends of two great circles with the lengths $\rho_1$ and $t$ and the angle $\pi - \chi$. If the first one continues beyond the common start by $\rho_2 = \pi - \rho_1$, it arrives at the point opposite to its end. For the lengths $\rho_2$ and $t$ and the angle $\chi$ the distance is therefore $\pi - m(t)$. Hence $P_1$ and $Z_2$ are at most $m(u)$ apart, and $Z_1$ and $P_2$ at most $\pi - m(v)$. The ways from $Q$ over $P_1$ to $Z_2$ and over $P_2$ to $Z_1$ give

$$
\Delta_2 - u = c_2 \le \Delta_1 - \rho_1 + m(u) , \qquad \Delta_1 + v = c_1 \le \Delta_2 - \rho_2 + \pi - m(v) .
$$

The sum is $v + m(v) \le u + m(u)$. The function $t + m(t)$ is strictly increasing, because $\rho_1 \le \Delta_1 < c_1 \le \pi$, and the end of the second great circle then moves straight to the end of the first one only if both have the same tangent. In this case the geodesics would not be different. Hence $v \le u$. $\blacksquare$

By a theorem of Klingenberg [18; 19, Chapter 5] every geodesic on a closed surface in space with a curvature between $\kappa$ and $4\kappa$ is a shortest path up to the length $\pi/(2\sqrt\kappa)$ at least. Eq. (32k) and part (b) therefore hold on all these surfaces, for instance on every triaxial ellipsoid whose longest axis is at most $\sqrt2$ times as long as the shortest one.

Karney found $2\pi b$ as the smallest distance from random samples of at least $10^6$ cases, and he stated part (b) as a conjecture for $\tfrac45 \le b/a \le \tfrac54$ [10, Sections 3 and 5]. Theorem 27 proves both. For two geodesics with the azimuths $\alpha_0$ and $\pi - \alpha_0$ on the equator of an oblate ellipsoid both sides of Eq. (32k) agree.

**Theorem 28 (Limit).** *For every $f < -1$, that is, for $b > 2a$, there are two segments that cross, each of them the only shortest path between its ends, such that another crossing of their geodesics is closer to their midpoints.*

*Proof.* Let $a = 1$ and $\nu = 1/b$. Close to the equator geodesics are oscillations $\beta = \delta x\sin\nu\lambda$ with the length $\lambda + \tfrac14\delta^2x^2b\sin2\nu\lambda$, up to higher orders of $\delta$. Two of them start in a point of the equator, one to the east with $x_1 = \sin\nu(\pi + \theta)$ and one to the west with $x_2 = \sin\nu(\pi - \theta)$. They meet after the longitudes $\pi - \theta$ and $\pi + \theta$, and

$$
\Delta_1 + \Delta_2 - c_1 - c_2 = -2b\,\sin\nu\pi\,\cos^3\nu\pi\,\sin^2\nu\theta\;\delta^2 + O(\delta^3) ,
\tag{32n}
$$

which is negative for $\nu < \tfrac12$. Segments from the common start that end just before the cut points violate part (b). $\blacksquare$

Part (b) of Theorem 27 is therefore true if and only if $b \le 2a$. The script `paper/two_geodesics.py` tests all theorems of this section numerically, and also every step of the proof for prolate ellipsoids.

*Example.* For $b = 2.5a$ two segments start at the latitude 15°, one with the azimuth 120° and the length $3.9a$, the other one with the azimuth -70° and the length $2.65a$. Both are the only shortest paths between their ends. Their start has the distance $3.275a$ from the midpoints, but another crossing of their geodesics has only $3.135a$.

**All crossings in two ranges of lengths.** The software writes longitudes as integers with $2^{64}$ for a revolution. The pass $m_2$ of geodesic 2 starts at $x_0 + m_2P_2 - m_1P_1$ as seen from the pass $m_1$ of geodesic 1, and such sums have no rounding errors. If the rounded lengths of the passes contradict $P_2 \le P_1$, which can happen for two geodesics next to the equator, the software uses the same value for both. The intervals of Theorem 25 then fit together without gaps: for all integers $P_2 \le P_1$, each pair of numbers $(n, k)$ of Theorem 24 belongs to exactly one pair of passes. If rounding errors of $x_0$, $P_1$, and $P_2$ move a crossing across the equator, one pair of passes loses it, and the next pair receives it. They can therefore neither lose a crossing nor find it twice, as long as all passes are visited that can receive one. An error $\epsilon$ of a longitude moves a crossing next to the equator by up to $a\epsilon/\sin\theta$, which is many meters if the angle $\theta$ between the geodesics is very small. The software therefore extends both ranges by $(4 \times 10^{-8}\ \mathrm{m} + 10^{-17}\,s_{\max})/\sin\theta$ when it chooses the passes, but by at most one pass, and it compares the crossings with the given ranges afterwards. If the sum $\lvert s_1\rvert + \lvert s_2\rvert$ is limited, too (`sum_max`), each pass of geodesic 1 leaves only a part of the passes of geodesic 2. Up to eight crossings are computed at a time.

**The closest crossing.** Every crossing that satisfies part (a) of Theorem 27 with $c_{\min} = \pi b$ is the closest one, however it was found. The software tries the two samples from the given points first. If this is not sufficient, the great circles show which of the neighboring passes contains the closest crossing. By Eq. (32k) the crossing there is the closest one if its way is at most $\tfrac12(H_1 + H_2)$. In the rare cases in which it is longer, all pairs among the passes of both points and their neighbors are compared. They contain every crossing whose way is shorter than those that leave these passes.

These pairs of passes are solved without the test of Theorem 25. If the passes do not cross, the two samples lead to a crossing on the passes next to them, which does no harm. Only the half of the pass of geodesic 1 has to be known. It is the first one if $\sin\bigl(x - \tfrac12(P_1 - P_2)\bigr) < 0$, that is, if the middle of the pass of geodesic 2 lies to the west of the middle of the other one. By Theorem 25 this is right for all passes that cross. The starts of the passes would give the same answer, but at a crossing on the equator, where $x = 0$, any rounding error could change it. The middles are safe there, because the argument is not close to a multiple of $\pi$.

**Two segments.** The software tries the two samples from the first points of the segments first. The great circles cross at two opposite points. A crossing on both segments lies ahead of both first points, so the software follows the point for which the sum of $\sin\sigma_1$ and $\sin\sigma_2$ is positive. If both arcs are close to $0$ or $\pi$, the sum of their cosines decides. On the ellipsoid this choice can be wrong, because the crossing of the great circles moves when $\omega$ changes. The next theorem shows when it is right.

Let the geodesics cross on both segments. The great circles cross there for some longitude $\omega_*$. If they never coincide while $\omega$ changes from $\omega_*$ to $\lambda_{12}$, their crossing moves to one of the two opposite points, and we say that the crossing of the segments *belongs* to this point. Let $L_i \le \pi$ be the arcs of the segments, let $C_i = \sqrt{1 - S_i^2}$, and let

$$
m = \max(C_1, C_2)\,f\,\bigl(\lvert S_1\rvert L_1 + \lvert S_2\rvert L_2\bigr) .
\tag{32o}
$$

For a crossing of the great circles after the arcs $\sigma_i$ we use the four numbers

$$
\sin\theta\,\sin\sigma_i \qquad\text{and}\qquad \sin\theta\,\cos\bigl(\sigma_i - \tfrac12L_i\bigr), \qquad i = 1, 2 .
\tag{32p}
$$

They show whether the point lies ahead of the start of segment $i$, and whether it lies on the side of its middle.

**Theorem 29 (Choice for Two Segments).** *Let $0 \le f < 1$ and $\omega = \lambda_{12}$. In both cases below, the great circles do not coincide while $\omega$ changes from $\omega_*$ to $\lambda_{12}$, so any crossing of both segments belongs to one of the two opposite points. (a) If one of the four numbers is less than $-m$, no crossing of both segments belongs to this point. (b) If one of them is larger than $m$, no crossing of both segments belongs to the opposite point. If one belongs to this point, its arcs remain in the interval $-\tfrac12\pi < \sigma_i < L_i + \tfrac12\pi$ while $\omega$ changes to $\lambda_{12}$.*

*Proof.* Let the geodesics cross after the arcs $\tau_i \in [0, L_i]$. Because of $e^2/(1 + w) \le e^2/(2 - f) = f$ we have $\lvert\omega_* - \lambda_{12}\rvert = \lvert\Gamma(\omega_*)\rvert \le B$ with $B = f\,(\lvert S_1\rvert L_1 + \lvert S_2\rvert L_2)$. Let $M = \max(C_1, C_2)$, so that $m = MB$. The vectors $\sin\theta\,(\cos\sigma_i, \sin\sigma_i)$ are $\mathbf{n}_1 \times \mathbf{n}_2$ as seen from both great circles. As seen from the first one, only $\mathbf{n}_2$ turns about the axis, so its vector changes by at most $C_2$ for each unit of $\omega$, and the other one by at most $C_1$. Every number $\sin\theta\,\cos(\sigma_i - \psi)$ with a fixed $\psi$ therefore changes by at most $M$ for each unit. If the great circles coincide on the way, all these numbers vanish there and lie between $-m$ and $m$ at $\lambda_{12}$, so neither (a) nor (b) applies. If $L_i - \tfrac12\pi \le \psi \le \tfrac12\pi$, it is not negative at $\omega_*$, and hence it is at least $-m$ at $\lambda_{12}$. The four numbers belong to $\psi = \tfrac12\pi$ and $\psi = \tfrac12L_i$. This proves (a).

The opposite point has the same numbers with the other sign, so (a) excludes it in the case (b). Suppose that an arc $\sigma_j$ leaves the interval, and let $\omega'$ be the longitude where it reaches $-\tfrac12\pi$ or $L_j + \tfrac12\pi$. We take $\psi = \tfrac12\pi$ in the first case and $\psi = L_j - \tfrac12\pi$ in the second one. The number $\sin\theta\,\cos(\sigma_j - \psi)$ is $-\sin\theta$ at $\omega'$ and not negative at $\omega_*$, so $\sin\theta \le M\lvert\omega' - \omega_*\rvert$ at $\omega'$. None of the four numbers is larger than $\sin\theta$ there, and on the rest of the way they grow by at most $M\lvert\lambda_{12} - \omega'\rvert$. All of them are therefore at most $MB = m$ at $\lambda_{12}$, which contradicts the assumption. $\blacksquare$

The software evaluates $\Gamma$ with arcs between $-\pi$ and $\pi$. By (b) they are the right ones if $\sigma_i \ge L_i - \tfrac32\pi$. The result of the two samples counts if the theorem excludes the opposite point, and if it also excludes this point or if both arcs satisfy this condition. On the Earth $m$ is at most $0.014$, so the theorem decides nearly always. Version 1.1.0 followed the same point without such a test. It missed some crossings of two segments that run in opposite directions and meet at an angle below 5°, more than $13\,000\ \mathrm{km}$ away from both first points.

If the theorem does not decide, if the angle is too small for two samples, or if a segment is longer than $19\,300\ \mathrm{km}$, the software uses the passes. A segment that is shorter than a pass touches at most two of them, so two pairs of passes through the same hemisphere are left. If a segment starts on the equator, to within half a millimeter, these are the passes on both sides of its start. This matters if the other geodesic is the equator, which rounding errors can move to either side. By Theorem 27 at most one crossing lies on both segments, unless they have both ends in common. If the segments share exactly one end, this is therefore their crossing. The software compares the coordinates of the ends and returns such an end as it is given, because at angles below about $10^{-3}$ radians rounding errors could place it outside of the segments. Only for segments of half a revolution, to within a millimeter, it goes through all pairs of passes.

Theorems 24 to 29 are machine-checked for all $f$ for which they are stated here. Lean 4 has verified them for all geodesics, starting from the definition of a geodesic and of the length of a curve (`paper/lean`). Part (b) of Theorem 27 is true if and only if $f \ge -1$. Lean has also verified the places of the cut points, the smallest distance between two crossings, and the comparison for surfaces with a curvature of at least $\kappa$, the last one from Toponogov's theorem on. The file `Program.lean` contains the decisions of the software in the form in which the source code makes them: the test for two passes in 64-bit integers, that no crossing is lost or found twice, the half of the pass, the passes that a segment touches, the bounds for the closest crossing, and Theorem 29. What remains are the rounding errors. The script `paper/independent_check.py` compares the results with a second program in 128-bit arithmetic, which solves the equation of Theorem 24 for all pairs of integers. Its problems include many special positions. The proof assistant AnTT has verified Theorems 24 to 27 independently for $f \ge 0$ and $0 < S_1 < S_2 < 1$, Theorem 26 for $f \le \tfrac12$ and also for $S_1 = S_2$, with another proof of Theorem 27 (`paper/formal`).

### 6.3 Ellipsoidal Loxodrome–Orthodrome Intersection Theory and Unified Solver

Unlike two shortest geodesic segments (which cross at most once in their interior), an ellipsoidal geodesic (orthodrome) $\gamma_g$ and a loxodrome (rhumb line) $\gamma_r$ can intersect **0, 1, 2, or 3 times** across an equatorial inflection, graze with quadratic or cubic degeneracy, accumulate infinitely near a pole on an exact meridian, or wind across millions of helical sheets as $\alpha_r \to \pm 90^\circ$. `dromic` unifies all four query regimes—finite segments (`geodesic_rhumb_segment_intersect`, `geodesic_rhumb_segment_intersections`), unbounded closest crossings (`geodesic_rhumb_intersect`), forward next-crossing queries (`geodesic_rhumb_intersect_next`), and bounded arc-length enumeration (`geodesic_rhumb_intersections_within`)—via the theory developed in full in [Loxodrome–Orthodrome Intersections](loxodrome-orthodrome.md) and the companion manuscript ([PDF](https://that-github-user.github.io/dromic/paper/loxodrome_orthodrome_intersection.pdf)) [13]. All geometric theorems (Theorems 1, 2, 4 and Proposition 3) hold for arbitrary oblate, spherical, and prolate ellipsoids with $f < 1$; the constants of Theorem 5, Theorem 6(c), and Theorem 8 are stated for $\lvert f \rvert \le 0.01$.

#### 6.3.1 Conformal Mercator Geometry, Pole-Safe Closed-Form Isometric Latitude, and Unwrapped Sheet Residual

Along any smooth surface curve $(\phi(s), \Lambda(s))$ parameterized by arc length $s$ with clockwise azimuth $\alpha$ from true North, $ds\cos\alpha = M(\phi)\,d\phi$ and $ds\sin\alpha = R_\parallel(\phi)\,d\Lambda$. Defining the Mercator isometric latitude $\psi(\phi)$ by:

$$
\frac{d\psi}{d\phi} = \frac{M(\phi)}{R_\parallel(\phi)} = \frac{1 - e^2}{(1 - e^2\sin^2\phi)\cos\phi}
\tag{33a}
$$

renders the unwrapped Mercator plane $(\Lambda, \psi)$ strictly conformal:

$$
\frac{d\psi}{ds} = \frac{\cos\alpha}{R_\parallel(\phi)}
\tag{33b}
$$

$$
\frac{d\Lambda}{ds} = \frac{\sin\alpha}{R_\parallel(\phi)}
\tag{33c}
$$

Although Karney's order-6 conformal series $C_{\chi\phi}$ [1] achieves sub-nanometer accuracy on WGS84, its $O(n^7)$ remainder reaches $\approx 9.5\ \mathrm{nanometers}$ at $\lvert f \rvert = 0.01$, amplifying to $33\text{--}36\ \mathrm{nanometers}$ along shallow $7^\circ$ crossings. The loxodrome–orthodrome solver therefore evaluates $\psi(\phi)$ in exact closed form from quadrant-exact $(\sin\phi, \cos\phi)$ (Eq. (4)):

$$
\psi(\phi) = \operatorname{asinh}\!\left(\frac{\sin\phi}{\cos\phi}\right) +
\begin{cases}
-\,e\,\operatorname{atanh}(e\sin\phi), & f > 0 \quad (e = \sqrt{e^2}), \\[4pt]
0, & f = 0, \\[4pt]
+\,\tilde{e}\,\arctan(\tilde{e}\sin\phi), & f < 0 \quad (\tilde{e} = \sqrt{-e^2}).
\end{cases}
\tag{34}
$$

Writing the spherical term as $\operatorname{asinh}(\sin\phi / \cos\phi)$ preserves all 53 significand bits of $\cos\phi = \sin(\pi/2 - \lvert\phi\rvert)$ arbitrarily close to the poles while eliminating the $O(n^7)$ truncation floor completely (reducing $\lvert f \rvert = 0.01$ shallow-crossing position errors to $6.7\text{--}13.0\ \mathrm{nanometers}$).

Following Karney [3] (see also Sjöberg [7]), we orient $\gamma_g$ through $(\phi_{g,0}, \lambda_{g,0})$ at azimuth $\alpha_{g,0}$ so that $\sigma = 0$ is its northward equatorial crossing ($\cos\alpha_0 \ge 0$, $\alpha_0 \in [-\pi/2, \pi/2]$, covering eastward $\sin\alpha_0 > 0$ and westward $\sin\alpha_0 < 0$ uniformly). With $\sigma = \sigma_1 + \sigma_{12}$, Clairaut's auxiliary-sphere relations and the strictly positive geodesic arc-length rate hold everywhere:

$$
\cos\beta\sin\alpha_g = \sin\alpha_0
\tag{35a}
$$

$$
\cos\beta\cos\alpha_g = \cos\alpha_0\cos\sigma
\tag{35b}
$$

$$
\sin\beta = \cos\alpha_0\sin\sigma
\tag{35c}
$$

$$
\frac{ds_g}{d\sigma} = b\sqrt{1 + k_{\mathrm{geod}}^2\sin^2\sigma} = a\sqrt{1 - e^2\cos^2\beta} > 0
\tag{35d}
$$

Tracking the **unwrapped** geodesic longitude $\Lambda_g(\sigma_{12}) \in \mathbb{R}$ removes all $\pm 180^\circ$ branch cuts. A loxodrome $\gamma_r$ through $(\phi_{r,0}, \lambda_{r,0})$ at constant azimuth $\alpha_r$ lifts to a countable family of parallel straight lines indexed by sheet wrap integer $k \in \mathbb{Z}$, so every intersection on sheet $k$ is a zero of the uniformly non-singular **Mercator sheet residual**:

$$
F_k(\sigma_{12}) = \cos\alpha_r\bigl(\Lambda_g(\sigma_{12}) - \lambda_{r,0} - 2\pi k\bigr) - \sin\alpha_r\bigl(\psi_g(\sigma_{12}) - \psi_{r,0}\bigr) = 0
\tag{36}
$$

where $\psi_{r,0} = \psi(\phi_{r,0})$ and $\psi_g(\sigma_{12}) = \psi(\phi_g(\sigma_{12}))$. Because $\cos\alpha_r$ and $\sin\alpha_r$ never vanish simultaneously, Eq. (36) has no $\tan/\cot$ singularities on parallels or meridians.

#### 6.3.2 Theorem 1: Clairaut Critical-Point Partitioning and Remark 1 (Original)

**Theorem 1 (Flattening- and Sheet-Independent Clairaut Critical-Point Partitioning [13]).** *Let $\gamma_g$ be any non-meridian, non-equatorial geodesic ($\sin\alpha_0 \neq 0$, $\cos\alpha_0 > 0$) on $\mathcal{E}(a, f)$ with $f < 1$, and let $\gamma_r$ be any loxodrome with azimuth $\alpha_r$ on sheet $k \in \mathbb{Z}$. Differentiating Eq. (36) via Eqs. (1g), (33b)–(33c), and (35a)–(35d) yields:*

$$
\frac{dF_k}{ds_g} = \frac{\sin(\alpha_g - \alpha_r)}{R_\parallel(\phi_g)} = \frac{\sin\alpha_0\cos\alpha_r - \cos\alpha_0\sin\alpha_r\cos\sigma}{a\cos^2\beta}
\tag{37a}
$$

$$
\frac{dF_k}{d\sigma} = \frac{\sqrt{1 - e^2\cos^2\beta}}{\cos^2\beta}\bigl(\sin\alpha_0\cos\alpha_r - \cos\alpha_0\sin\alpha_r\cos\sigma\bigr)
\tag{37b}
$$

*Because $\cos\beta \ge \lvert\sin\alpha_0\rvert > 0$ and $1 - e^2\cos^2\beta > 0$ everywhere for $f < 1$, the prefactor in Eq. (37b) is strictly positive. Geometrically, $dF_k/d\sigma = 0 \iff \sin(\alpha_g(\sigma) - \alpha_r) = 0$ (local tangent alignment $\alpha_g \equiv \alpha_r \pmod{\pi}$, where Clairaut's relation Eq. (35a) yields $\cos\beta = \lvert\sin\alpha_0 / \sin\alpha_r\rvert$). Algebraically, for $\sin\alpha_r \neq 0$, the stationary points of $F_k$ are independent of both flattening $f$ and sheet index $k$:*

$$
\frac{dF_k}{d\sigma} = 0 \iff \cos\sigma = q \equiv \tan\alpha_0\cot\alpha_r
\tag{38a}
$$

**(a) Monotone regime.** *If $\lvert q \rvert \ge 1$ (or $\sin\alpha_r = 0$), $dF_k/d\sigma$ never changes sign; $F_k$ is monotone on $\mathbb{R}$ and admits at most one root per sheet $k$.*

**(b) Partitioned regime.** *If $\lvert q \rvert < 1$, let $\theta_c = \arccos(q) \in (0, \pi)$. Partitioning any compact interval $[\sigma_{\mathrm{lo}}, \sigma_{\mathrm{hi}}]$ at the finite set of interior critical points:*

$$
\mathcal{C} = \bigl\{\, 2\pi m \pm \theta_c - \sigma_1 \;:\; m \in \mathbb{Z} \,\bigr\} \cap (\sigma_{\mathrm{lo}}, \sigma_{\mathrm{hi}})
\tag{38b}
$$

*produces subintervals on each of which $F_k$ is strictly monotone. Every simple zero of $F_k$ on $[\sigma_{\mathrm{lo}}, \sigma_{\mathrm{hi}}]$ is uniquely bracketed by an opposite-sign subinterval, and every multiplicity-2 tangency zero occurs at a point of $\mathcal{C}$ (or at a domain boundary).* $\square$

**Remark 1 (Sheet Independence and Cancellation-Free Critical Angle [13]).** Because the sheet offset $-2\pi k\cos\alpha_r$ is independent of $\sigma_{12}$, the partition $\mathcal{C}$ and sheet-0 values $F_0(\sigma_j)$ are evaluated once and shifted across arbitrary sheets via $F_k(\sigma_j) = F_0(\sigma_j) - 2\pi k\cos\alpha_r$. As $\lvert q \rvert \to 1$, direct $\arccos(q)$ loses up to half its significant bits in $1 - q^2$; evaluating the complements using Dekker's error-free product transformation [12] and extracting $\theta_c$ via $\operatorname{atan2}$ preserves full binary64 precision down to $1 - \lvert q \rvert \sim 10^{-15}$:

$$
1 \mp q = \frac{\cos\alpha_0\sin\alpha_r \mp \sin\alpha_0\cos\alpha_r}{\cos\alpha_0\sin\alpha_r}
\tag{39a}
$$

$$
\theta_c = \operatorname{atan2}\!\left(\sqrt{(1 - q)(1 + q)},\; q\right)
\tag{39b}
$$

#### 6.3.3 Theorem 2: Ellipsoidal Mercator Curvature and Sharp Three-Crossing Bound (Classical Part (a) [5]; Original Parts (b)–(c))

**Theorem 2 (Sharp Three-Crossing Bound for Shortest Segments [13]).** *Let $\mathcal{E}(a, f)$ be any ellipsoid of revolution with $f < 1$.*

**(a) Flattening-independent Mercator concavity.** Differentiating $R_\parallel(\phi) = a\cos\phi\,(1 - e^2\sin^2\phi)^{-1/2}$ gives $dR_\parallel / d\phi = -M(\phi)\sin\phi$. Differentiating Clairaut's identity $R_\parallel(\phi)\sin\alpha_g = a\sin\alpha_0$ yields the classical ellipsoidal azimuth rates (Sjöberg [5, Eq. (18c)]):

$$
\frac{d\alpha_g}{ds_g} = \frac{\sin\phi\sin\alpha_g}{R_\parallel(\phi)}
\tag{40a}
$$

$$
\frac{d\alpha_g}{d\Lambda_g} = \sin\phi
\tag{40b}
$$

Differentiating $d\psi_g / d\Lambda_g = \cot\alpha_g$ (from Eqs. (33b)–(33c)) with respect to $\Lambda_g$ yields the flattening-independent Mercator concavity identity:

$$
\frac{d^2\psi_g}{d\Lambda_g^2} = -\csc^2\alpha_g\,\frac{d\alpha_g}{d\Lambda_g} = -\frac{\sin\phi}{\sin^2\alpha_g}
\tag{40c}
$$

Hence $\psi_g(\Lambda_g)$ is strictly concave for $\phi > 0$, strictly convex for $\phi < 0$, and inflects solely at the equator ($\phi = 0$), regardless of flattening or eastward/westward orientation.

**(b) Sharp upper bound.** Let $\Gamma_g$ be a non-degenerate shortest geodesic segment ($\sigma_{12} \le \pi$, $\lvert\Delta\Lambda_g\rvert \le \pi$) and $\Gamma_r$ a non-degenerate shortest loxodrome segment ($\lvert\Delta\Lambda_r\rvert \le \pi$) that are not collinear. Then $\Gamma_g$ and $\Gamma_r$ intersect in **at most $3$ distinct points** (and **at most $2$** if $\Gamma_g$ contains no interior equatorial crossing). *Proof sketch:* The bounds $\sigma_{12} \le \pi$ and $\lvert\Delta\Lambda_g\rvert \le \pi$ hold for every $f < 1$, because the geodesics that leave the same point with the azimuths $\pi - \alpha$ and $-\alpha$ meet the first one there after the same length. Degenerate meridian/equatorial segments cross a non-collinear shortest segment at most once (or twice at shared antipodal endpoints). For general segments, let $A = \pi_\Lambda(\Gamma_g)$ and $B = \pi_\Lambda(\Gamma_r)$ be their closed longitude arcs on $\mathbb{S}^1$ ($\lvert A \rvert, \lvert B \rvert \le \pi$). If $A \cup B \neq \mathbb{S}^1$, cutting $\mathbb{S}^1$ at any omitted meridian embeds $I = A \cap B$ as a single compact interval on one Mercator sheet where $h(\Lambda) = \psi_g(\Lambda) - \psi_r(\Lambda)$ satisfies $h''(\Lambda) = -\sin\phi / \sin^2\alpha_g$; since $\sigma_{12} \le \pi$, $\sin\beta = \cos\alpha_0\sin\sigma$ vanishes at most once in $\operatorname{int}(I)$, so Rolle's theorem forbids $\ge 4$ roots ($\ge 3$ without an interior equatorial crossing). If $A \cup B = \mathbb{S}^1$, then $\lvert A \rvert = \lvert B \rvert = \pi$ with disjoint interiors, so $A$ and $B$ meet only on their two boundary meridians ($\le 2$ roots). In `#![no_std]` Rust (`dromic-core`), `SegmentIntersections` allocates stack capacity `MAX_SEGMENT_HITS = 6` ($2\times$ the sharp bound).

**(c) Sharpness for every $f < 1$.** Choose a geodesic crossing the equator at $(0, \Lambda_0)$ with $\alpha_0 \in (0, \pi/2)$ and write $g(\Lambda) \equiv \psi_g(\Lambda)$. Then $g(\Lambda_0) = 0$, $g'(\Lambda_0) = \cot\alpha_0$, $g''(\Lambda_0) = 0$ by Eq. (40c), and using $d\phi / d\psi\rvert_{\phi=0} = R_\parallel(0)/M(0) = (1 - e^2)^{-1}$:

$$
g'''(\Lambda_0) = \left.\frac{d}{d\Lambda}\!\left(-\frac{\sin\phi}{\sin^2\alpha_g}\right)\right|_{\phi=0} = -\frac{\cos\alpha_0}{(1 - e^2)\sin^3\alpha_0} < 0
\tag{41}
$$

Pairing $\gamma_g$ with a loxodrome through $(0, \Lambda_0)$ of Mercator slope $m = \cot\alpha_0 - \eta$ for sufficiently small $\eta > 0$ produces $h(\Lambda) = \eta(\Lambda - \Lambda_0) + (1/6)\,g'''(\Lambda_0)(\Lambda - \Lambda_0)^3 + O((\Lambda - \Lambda_0)^4)$, yielding three distinct interior crossings at $\Lambda_0$ and $\Lambda_\pm = \Lambda_0 \pm \sqrt{6\eta / \lvert g'''(\Lambda_0)\rvert} + O(\eta)$ inside arbitrarily short segments. $\square$

#### 6.3.4 Proposition 3: Local Tangency-Splitting and Inflection Conditioning, and `20 nanometers` Snap Band (Classical Curvature [5, 8]; Original Conditioning Analysis)

**Proposition 3 (Local Multiplicity-2 and Multiplicity-3 Conditioning [13]).** *Let $\gamma_g$ and $\gamma_r$ meet tangentially ($\alpha_g = \alpha_r$, $\sin\alpha_r \neq 0$) at $p^* = (\phi^*, \lambda^*)$ on $\mathcal{E}(a, f)$ with $f < 1$, and let $y_\perp(s)$ denote the signed orthogonal surface distance from $\gamma_g(s)$ to $\gamma_r$ near $s = s^*$ (so $y_\perp'(s) = \sin(\alpha_g(s) - \alpha_r) + O(y_\perp)$, where the last term does not contribute to the derivatives below).*

**(a) Multiplicity-2 tangency ($\phi^* \neq 0$, $\lvert q \rvert < 1$).** Because a geodesic has zero geodesic curvature while the loxodrome has classical geodesic curvature $\kappa_g(\gamma_r) = -\sin\phi^*\sin\alpha_r / R_\parallel(\phi^*)$ [5, 8], their relative surface curvature is:

$$
\kappa_{\mathrm{rel}} \equiv y_\perp''(s^*) = -\kappa_g(\gamma_r) = \frac{\sin\phi^*\sin\alpha_r}{R_\parallel(\phi^*)} = \frac{\tan\phi^*\sin\alpha_r}{N(\phi^*)} \neq 0
\tag{42a}
$$

Displacing $\gamma_r$ into the concave side of $\gamma_g$ by a small normal clearance $\delta > 0$ ($\delta \ll R_\parallel(\phi^*)$, proportional to latitude offset $\Delta\phi$) splits the double root into two simple crossings separated by $\Delta s$ and meeting at grazing angle $\theta$:

$$
\Delta s = 2\sqrt{\frac{2\delta}{\lvert\kappa_{\mathrm{rel}}\rvert}} + O(\delta)
\tag{42b}
$$

$$
\theta = \lvert\alpha_g - \alpha_r\rvert = \sqrt{2\delta\lvert\kappa_{\mathrm{rel}}\rvert} + O(\delta)
\tag{42c}
$$

Consequently, an orthogonal curve-evaluation perturbation $\delta_{\mathrm{eval}}$ induces a tangential root shift scaling as $\delta^{-1/2}$ ($\Delta\phi^{-1/2}$):

$$
\delta s_{\mathrm{tang}} \approx \frac{\delta_{\mathrm{eval}}}{\sin\theta} \approx \frac{\delta_{\mathrm{eval}}}{\sqrt{2\delta\lvert\kappa_{\mathrm{rel}}\rvert}}
\tag{42d}
$$

At exact tangency ($\delta = 0$), IEEE 754 `float64` input rounding $\delta_{\mathrm{in}} \sim 0.04\text{--}0.5\ \mathrm{nanometers}$ either leaves a sub-nanometer miss or splits the problem into two roots separated by $O((a\varepsilon_m)^{1/2}) \approx 3\text{--}15\ \mathrm{cm}$ on Earth (observed: $4.27\ \mathrm{cm}$ on oblique $45^\circ$ tangency).

**(b) Multiplicity-3 equatorial inflection ($\phi^* = 0$, $q = \pm 1$).** When $\alpha_r = \alpha_0$ on the equator, $y_\perp(s^*) = y_\perp'(s^*) = y_\perp''(s^*) = 0$ while the third derivative is strictly nonzero:

$$
y_\perp'''(s^*) = \left.\frac{d}{ds}\!\left(\frac{\sin\phi\sin\alpha_g}{R_\parallel(\phi)}\right)\right|_{\phi=0} = \frac{\sin\alpha_0\cos\alpha_0}{a^2(1 - e^2)} \neq 0
\tag{43a}
$$

Rotating $\alpha_r = \alpha_0 + \eta$ for small $\eta > 0$ yields three simple crossings at $s^* = 0$ and $s_\pm$, with local cubic S-wave extrema at the Clairaut critical points $s_c = \pm s_+ / \sqrt{3}$:

$$
s_\pm = \pm\,a\sqrt{\frac{6(1 - e^2)\,\eta}{\sin\alpha_0\cos\alpha_0}} + O(\eta^{3/2})
\tag{43b}
$$

$$
\lvert y_\perp(s_c)\rvert = \frac{2}{3}\,\eta\,\lvert s_c\rvert
\tag{43c}
$$

For Earth-scale segments, $\lvert y_\perp(s_c)\rvert \propto \eta^{3/2}$ drops to $0.27\ \mathrm{nanometers}$ at $\eta = 10^{-11}\ \mathrm{rad}$—below binary64 curve-evaluation noise. At exact multiplicity 3 ($\eta = 0$), equating $\lvert y_\perp'''(s^*)\rvert(\delta s)^3 / 6 = \delta_{\mathrm{eval}}$ produces the cubic tangential sensitivity law:

$$
\delta s_{\mathrm{tang}} \approx \left(\frac{6\delta_{\mathrm{eval}}}{\lvert y_\perp'''(s^*)\rvert}\right)^{1/3} = O\!\bigl((a^2\delta_{\mathrm{eval}})^{1/3}\bigr)
\tag{43d}
$$

On Earth at $\alpha_0 = 45^\circ$, Eq. (43d) evaluates to $36\text{--}79\ \mathrm{m}$ under Earth-scale binary64 noise $\delta_{\mathrm{eval}} \in [0.1, 1]\ \mathrm{nanometers}$ (dropping to $1.7\text{--}2.9\ \mathrm{m}$ for near-origin segments where $\delta_{\mathrm{eval}} \sim 10^{-14}\ \mathrm{m}$).

**(c) Backward-Error Tangency Snap Band ($\tau_{\mathrm{snap}} = 20\ \mathrm{nanometers}$).** Because root cardinality at $\delta = 0$ is ill-posed under finite-precision input rounding, `dromic` enforces a strict backward-error criterion at every critical point $\sigma_c \in \mathcal{C}$ where $K$ does not reach the nearest integer $k$, accepting a tangent hit if and only if:

$$
d_\perp(\sigma_c) = \lvert F_k(\sigma_c)\rvert\,R_\parallel\bigl(\phi_g(\sigma_c)\bigr) \le \tau_{\mathrm{snap}} = 20\ \mathrm{nanometers}
\tag{44}
$$

Every accepted tangency therefore constitutes an exact intersection under a surface perturbation of at most $20\ \mathrm{nanometers}$, while genuine misses wider than $20\ \mathrm{nanometers}$ produce zero false positives (verified across $+111$ to $-111\ \mathrm{nanometers}$: offsets $\ge +5\ \mathrm{nanometers}$ resolve $2$ roots, $[-15, 0]\ \mathrm{nanometers}$ snap $1$ hit, and misses $\le -25\ \mathrm{nanometers}$ return $0$ hits).

#### 6.3.5 Theorem 4: Polar Dichotomy (Classical Finite-Length Loxodrome [8, 9]; Original Dichotomy & Cutoff Formulation)

**Theorem 4 (Polar Dichotomy [13]).** *Let $\gamma_r$ be an oblique loxodrome ($\sin\alpha_r \neq 0$, $\cos\alpha_r \neq 0$) on $\mathcal{E}(a, f)$ with $f < 1$, let $\gamma_g$ be a geodesic with equatorial azimuth $\alpha_0$, and define the meridional arc length from the equator by:*

$$
m(\phi) = \int_0^\phi M(u)\,du = R_q\,\mu(\phi)
\tag{45a}
$$

**(a) Exact meridian accumulation ($\sin\alpha_0 = 0$).** By the classical finite-length property of loxodromes [8, 9], $\gamma_r$ reaches either pole $P_\pm = (\pm\pi/2, \cdot)$ in finite arc length:

$$
\lvert s_r(P_\pm)\rvert = \frac{\lvert m(\pm\pi/2) - m(\phi_{r,0})\rvert}{\lvert\cos\alpha_r\rvert} \le \frac{m(\pi/2) + \lvert m(\phi_{r,0})\rvert}{\lvert\cos\alpha_r\rvert}
\tag{45b}
$$

Because $\psi(\phi) \to \pm\infty$ as $\phi \to \pm\pi/2$, the unwrapped loxodrome longitude $\Lambda_r(\phi) = \lambda_{r,0} + \tan\alpha_r(\psi(\phi) - \psi_{r,0})$ crosses any polar meridian $\lambda_g + 2\pi k$ infinitely often inside the finite arc length of Eq. (45b), whereas any compact polar-free meridian segment ($\max\lvert\phi\rvert < \pi/2$) admits only finitely many intersections. In `dromic`, exact-meridian crossings with $\lvert\psi_k\rvert > 40$ or within $0.79\ \mathrm{nanometers}$ ($0.5\ \mathrm{ULP}$ of $90^\circ$) of a pole snap to $(\pm 90^\circ, \lambda_m)$ with exact finite arc lengths $s_g, s_r$; over-pole bounded meridian windows partition chronologically at each pole passage into half-meridian sub-arcs and enumerate in ascending $s_g$ down to the deduplication cutoff $\tau_{\mathrm{dedup}} = 10\ \mu\mathrm{m}$ (verified down to $20\ \mu\mathrm{m}$ from either pole across $52\,594$ crossings with zero misses or spurious hits).

**(b) Near-polar uniform finiteness ($\sin\alpha_0 \neq 0$).** Every non-meridian geodesic obeys $\lvert\beta\rvert \le \pi/2 - \lvert\alpha_0\rvert < \pi/2$ and $\lvert\phi\rvert \le \phi_{\max} < \pi/2$, where the vertex latitude $\phi_{\max}$ satisfies:

$$
\tan\phi_{\max} = (1 - f)^{-1}\lvert\cot\alpha_0\rvert
\tag{45c}
$$

Hence $\lvert\psi_g(\sigma)\rvert \le \psi(\phi_{\max}) < \infty$ uniformly for all $\sigma \in \mathbb{R}$, guaranteeing finitely many intersections across all sheets $k \in \mathbb{Z}$ over every compact interval $[\sigma_{\mathrm{lo}}, \sigma_{\mathrm{hi}}]$ and uniform numerical conditioning via Eq. (34). $\square$

#### 6.3.6 Theorem 5: Global Existence and a Stopping Bound (Original)

Restricting unbounded intersection search under Karney's proximity objective $J(s_g, s_r) = \lvert s_g \rvert + \lvert s_r \rvert$ [10] to a fixed single-revolution window (such as $[-\pi - 0.15, \pi + 0.15]$) can miss the global minimizer or return empty whenever the loxodrome origin lies slightly past the window at a shallow crossing angle.

**Theorem 5 (Global Existence and Stopping Bound [13]).** *Let $\gamma_g$ be any **non-meridian, non-equatorial** geodesic ($\sin\alpha_0 \neq 0$, $\cos\alpha_0 > 0$) and $\gamma_r$ any **non-parallel** loxodrome ($\cos\alpha_r \neq 0$) on $\mathcal{E}(a, f)$ with $\lvert f \rvert \le 0.01$. (Geodesics along a meridian or the equator, and parallels, are excluded here and have analytical handlers of their own, since e.g. a parallel outside $[-\phi_{\max}, \phi_{\max}]$ is disjoint and collinear meridians or equatorial tracks overlap identically.) Define the minimum loxodrome arc length to the geodesic latitude band $[-\phi_{\max}, \phi_{\max}]$:*

$$
s_{r,\min} = \max\!\left(0,\; \frac{m(\lvert\phi_{r,0}\rvert) - m(\phi_{\max})}{\lvert\cos\alpha_r\rvert}\right)
\tag{46a}
$$

**(a) Existence within two revolutions.** Since $\phi_g(\sigma + 2\pi) = \phi_g(\sigma)$ by Eq. (35c), one full auxiliary revolution shifts $F_0$ purely in longitude by $F_0(\sigma + 2\pi) - F_0(\sigma) = \cos\alpha_r\,\Delta\Lambda_{2\pi}$, where:

$$
\Delta\Lambda_{2\pi} = \Lambda_g(\sigma + 2\pi) - \Lambda_g(\sigma) = \operatorname{sgn}(\sin\alpha_0)\left[2\pi - \int_0^{2\pi} \frac{e^2\lvert\sin\alpha_0\rvert}{1 + \sqrt{1 - e^2\cos^2\beta}}\,du\right]
\tag{46b}
$$

For $\lvert f \rvert \le 0.01$, $\lvert e^2 \rvert \le 0.0201$ implies $\lvert\Delta\Lambda_{2\pi}\rvert \ge 2\pi(1 - 0.0102) > 1.97\pi$. Over $[-2\pi, 2\pi]$, $\lvert F_0(2\pi) - F_0(-2\pi)\rvert = 2\lvert\Delta\Lambda_{2\pi}\cos\alpha_r\rvert > 3.94\pi\lvert\cos\alpha_r\rvert > 2\pi\lvert\cos\alpha_r\rvert$, so $K([-2\pi, 2\pi])$ has width $> 1.97 > 1$ and contains at least one integer sheet $k \in \mathbb{Z}$, certifying at least one root by the intermediate value theorem.

**(b) Certified stopping bound.** Every intersection lies on $\gamma_g$ ($\lvert\phi\rvert \le \phi_{\max}$), so $\lvert s_r \rvert \ge s_{r,\min}$. Given any candidate crossing with objective $J_{\mathrm{best}} = \lvert s_g^* \rvert + \lvert s_r^* \rvert$, every strictly better intersection $(\sigma, k) \in \mathbb{R} \times \mathbb{Z}$ must satisfy:

$$
\lvert s_g(\sigma) \rvert < J_{\mathrm{best}} - s_{r,\min}
\tag{46c}
$$

A search that proceeds from $\sigma_{12} = 0$ in both directions may therefore stop on each side as soon as $\lvert s_g(\sigma) \rvert \ge J_{\mathrm{best}} - s_{r,\min}$. By part (a) it has a finite $J_{\mathrm{best}}$ within two revolutions, and since $ds_g / d\sigma \ge b\min(1, (1 + \lvert e'^2\rvert)^{-1/2}) > 0$ by Eq. (35d), it ends after finitely many revolutions with the global minimizer of $J$ over all $\mathbb{R} \times \mathbb{Z}$. $\square$

#### 6.3.7 Theorem 6 and Remark 2: The First-Integer Rule and Compensated Sheet Arithmetic (Original)

When the bearing clearance $\epsilon = \lvert\pi/2 - \lvert\alpha_r\rvert\rvert = \arcsin\lvert\cos\alpha_r\rvert$ is small, an unbounded loxodrome winds tightly around the ellipsoid. If $\lvert\phi_{r,0}\rvert > \phi_{\max}$, both the entry wrap index and the width of the geodesic latitude band scale as $\Theta(\cot\epsilon)$:

$$
\lvert k^* \rvert = \frac{\lvert\psi(\phi_{\max}) - \psi(\phi_{r,0})\rvert}{2\pi}\cot\epsilon + O(1) = \Theta(\cot\epsilon)
\tag{47a}
$$

(for example, $645\,780$ consecutive sheets span $[-20^\circ, 20^\circ]$ at $\epsilon_{\mathrm{deg}} = 10^{-5\,\circ}$, so even jumping directly to the entry sheet and scanning across the band costs $\Theta(\cot\epsilon)$). No such scan is necessary. The signed loxodrome arc length

$$
s_r = \frac{m(\phi_g(\sigma)) - m(\phi_{r,0})}{\cos\alpha_r}
\tag{47b}
$$

is the same on every sheet, so $J$ is a function of the position $\sigma$ on the geodesic alone, and the crossings are the points at which the sheet coordinate $K(\sigma) = F_0(\sigma)/(2\pi\cos\alpha_r)$ is an integer.

**Theorem 6 (First-Integer Rule [13]).** *Let $\gamma_g$ be a non-meridian, non-equatorial geodesic ($\sin\alpha_0 \neq 0$, $\cos\alpha_0 > 0$) and $\gamma_r$ a non-parallel loxodrome ($\cos\alpha_r \neq 0$) with $\lvert\phi_{r,0}\rvert < \pi/2$ on $\mathcal{E}(a, f)$ with $f < 1$. Let $\mathcal{D}$ be the set of all arcs at which $\sigma_{12} = 0$, or $\phi_g(\sigma) = \phi_{r,0}$, or $\lvert\cos\sigma\rvert = \lvert q \rvert$ in the case $\sin\alpha_r \neq 0$, $\lvert q \rvert < 1$. These arcs divide the geodesic into pieces.*

**(a) Monotone pieces.** *Between two consecutive points of $\mathcal{D}$, both $K(\sigma)$ and $J(\sigma)$ are strictly monotone.* For $K$ this is Theorem 1. For $J$, Eq. (47b) with $dm(\phi_g)/ds_g = \cos\alpha_g$ gives

$$
\frac{dJ}{ds_g} = \operatorname{sgn}(s_g) + \operatorname{sgn}(s_r)\,\frac{\cos\alpha_g}{\cos\alpha_r}
\tag{47c}
$$

The signs change only at points of $\mathcal{D}$. Between them $dJ/ds_g = 0$ requires $\lvert\cot\alpha_g\rvert = \lvert\cot\alpha_r\rvert$. With $\cot\alpha_g = \cot\alpha_0\cos\sigma$ from Eq. (35a)–(35c), this reads $\lvert\cos\sigma\rvert = \lvert q \rvert$.

**(b) One candidate per piece.** *Let $\sigma_a$ and $\sigma_b$ be the ends of a piece, named so that $J(\sigma_a) \le J(\sigma_b)$. The best crossing on the piece lies on the sheet*

$$
k_{\mathrm{first}} =
\begin{cases}
\lceil K(\sigma_a) \rceil, & K(\sigma_b) > K(\sigma_a) \\[6pt]
\lfloor K(\sigma_a) \rfloor, & K(\sigma_b) < K(\sigma_a)
\end{cases}
\tag{47d}
$$

*provided that this integer lies between $K(\sigma_a)$ and $K(\sigma_b)$. Otherwise the piece contains no crossing.* The crossings on a piece follow each other in the order of the integers, and $J$ increases from $\sigma_a$ to $\sigma_b$, so the first one is the best one.

**(c) Bounded number of pieces.** *If $\lvert f \rvert \le 0.01$, the closest crossing satisfies*

$$
J \le s_{r,\min} + 6.3\,\pi a
\tag{47e}
$$

*and at most $44$ pieces can contain it. This bound is the same for all loxodromes.* The proof [13] considers the half revolutions on which longitude and isometric latitude contribute to $K$ with the same sign. There $K$ changes by at least $1/(2\pi a)$ per unit length, so an integer is reached soon after the point where the loxodrome is closest to the band. $\square$

**Remark 2 (Compensated Sheet Arithmetic [13]).** The wrap index $k$ enters the computation through $G_* = 2\pi(k - K_{\mathrm{node}})$ (Section 6.3.8) and through the longitude difference $\Delta\Lambda_k = \Lambda_g - \lambda_{r,0} - 2\pi k$ of the crossing. For large $\lvert k \rvert$ both are small differences of large numbers. Let $m_h \in \mathbb{Z}$ count the half revolutions of the geodesic, so that $\Lambda_g = m_h\pi + \Lambda_g'$ with a bounded remainder $\Lambda_g'$, and split $\pi = \pi_{\mathrm{hi}} + \pi_{\mathrm{lo}}$ with $\pi_{\mathrm{hi}} = \mathrm{fl}(\pi)$. Whole turns are removed with Dekker's error-free product transformation [12] before any other term is added:

$$
(p_{\mathrm{hi}},\; p_{\mathrm{lo}}) = \operatorname{ErrorFreeProd}(m_h - 2k,\; \pi_{\mathrm{hi}})
\tag{48a}
$$

$$
\Delta\Lambda_k = \bigl[p_{\mathrm{hi}} + (\Lambda_g' - \lambda_{r,0})\bigr] + \bigl[p_{\mathrm{lo}} + (m_h - 2k)\,\pi_{\mathrm{lo}}\bigr]
\tag{48b}
$$

The low-order part is added last, because a sum such as $\mathrm{fl}(p_{\mathrm{hi}} + p_{\mathrm{lo}})$ would discard it. Whereas $\cos\alpha_r = O(1/k)$ cancels the growth of $k$ in the perpendicular residual $F_k$, uncompensated binary64 $2\pi k$ incurs `1.24 mm` of longitudinal drift at $k^* = -846\,355$ and `12.42 mm` at $k^* = -8\,463\,548$ wraps. Eq. (48b) eliminates this drift, retaining `0.13–1.62 ULP` signed arc-length accuracy and $\le 1.04\ \mathrm{nanometers}$ perpendicular error through $8.46 \times 10^6$ wraps.

#### 6.3.8 Proposition 7, Theorem 8, and Theorem 9: Crossings from Fixed Samples (Original)

Theorem 6 leaves equations $K(\sigma) = k$ with known integers $k$, each on a piece where $K$ is strictly monotone. `dromic` does not iterate on these brackets. It evaluates the geodesic at 16 points that are known in advance and writes the crossing as a quotient of two sums over these points.

**Proposition 7 (Quotient of Two Sums [13]).** *Let $0 < c < 1$, $x_j = c\cos\theta_j$, $w_j = (-1)^j\sin\theta_j$, and $\theta_j = (2j - 1)\pi/(2S)$ for $j = 1, \dots, S$. Let $Y$ and $Z$ be analytic on and inside the ellipse with foci $\pm c$ whose semi-axes add up to $c/r$ ($0 < r < 1$), and suppose that $Y$ takes the value $Y_*$ there only once, at a point $x_* \in [-c, c]$ with $Y'(x_*) \neq 0$. Then*

$$
\frac{\sum_j w_j\,Z(x_j)/(Y(x_j) - Y_*)}{\sum_j w_j/(Y(x_j) - Y_*)} = Z(x_*) + O(r^S)
\tag{48c}
$$

*with an explicit constant.* The proof applies the residue theorem to $H(x)/[(Y(x) - Y_*)P(x)]$, where $P$ is the Chebyshev polynomial of degree $S$ on $[-c, c]$. For $Z(x) = x$ the quotient is one step of the root finder of Opitz (1958) and Larkin (1981), who iterate with better and better points. Here the points stay where they are, and the accuracy comes from their number.

**Coordinate.** Let $v \in [0, \pi/2]$ be the arc from the nearest vertex. All quarter turns of a geodesic are mirror images or translates of each other, so one set of points serves all of them. The coordinate $z$ with

$$
\tan\frac{v}{2} = \tan\frac{\lvert\alpha_0\rvert}{2}\,\sinh z, \qquad 0 \le z \le \ell_0 = \ln\cot\frac{\lvert\alpha_0\rvert}{4}
\tag{48d}
$$

keeps the singular points of $\Lambda_g$ and $\psi_g$ at the distance $\pi/2$ from the real axis for every $\alpha_0$, also for geodesics that almost meet a pole. A window is an interval of length $\ell \le 0.45$ in $z$, and $x = \tanh\frac{z - z_0}{2}$ maps the window with the center $z_0$ to $[-c, c]$. For every query, the solver divides the quarter turn into $\lceil \ell_0/0.45 \rceil$ equal windows, whose samples serve all crossings on that quarter turn.

**Separating function.** Let $G(\sigma) = 2\pi(K(\sigma) - K_{\mathrm{node}})$ be the sheet coordinate relative to the node of the current revolution (with $\sin\alpha_0 > 0$ and $T = \tan\alpha_r \ge 0$ after a reflection, where $T = 0$ is a loxodrome along a meridian), and let $G_c = \lvert G \rvert$ at the critical points $\cos\sigma_c = q$, which are imaginary for $q > 1$. There the solver evaluates the same closed forms and series with hyperbolic functions. It uses

$$
Y = \begin{cases} G, & T \le T_0 = \frac{2}{\pi}\operatorname{atanh}(\sin\alpha_0) \\[4pt] \xi, & T > T_0 \end{cases}
\qquad \text{with} \qquad \frac{\xi^3}{3} - \zeta\,\xi = G, \quad \zeta = \pm\left(\frac{3G_c}{2}\right)^{2/3}
\tag{48e}
$$

with the positive sign for $q \le 1$ and the negative sign for $q > 1$. The cubic polynomial has the same critical values as $G$. Its root $\xi(\sigma)$ is explicit (a sine, a hyperbolic cosine, or a hyperbolic sine of one third of an arc), increases along the whole revolution, and thus separates the up to three crossings of a sheet. At a triple contact $\zeta = 0$ and $\xi = (3G)^{1/3}$.

**Crossing.** On sheet $k$ the value $G_* = 2\pi(k - K_{\mathrm{node}})$ is known, and with it $Y_*$ and the window. With $S = 16$ and $Z = v$, the arc of the crossing is

$$
v_* \approx \left.\sum_{j=1}^{16} \frac{w_j\,v_j}{Y_j - Y_*} \right/ \sum_{j=1}^{16} \frac{w_j}{Y_j - Y_*}
\tag{48f}
$$

**Theorem 8 (Crossings from Fixed Samples [13]).** *Let $\lvert f \rvert \le 0.01$. For every geodesic with $0 < \lvert\alpha_0\rvert < \pi/2$, every loxodrome that is not a parallel, each of their crossings, tangencies included, and every window of length $\ell \le 0.45$ that contains the crossing, the error of Eq. (48f) is less than $10^{-16}$ rad.* The proof uses that $Y$ takes real values only at real points of a disc $\lvert x \rvert < R$, with $R = 0.86$ for $\lvert f \rvert \le 0.01$ and $R = 0.915$ for $\lvert f \rvert \le 1/290$. By the maximum principle and Schwarz's lemma, such a function comes close to $Y_*$ only in the vicinity of the crossing, and this bounds the constant in Eq. (48c) for all geodesics and all loxodromes at once. The resulting bounds are `5.9e-17 rad` for $\lvert f \rvert \le 0.01$ and `2.5e-17 rad` (`0.16 nanometers`) for $\lvert f \rvert \le 1/290$, which includes all reference ellipsoids in current use for the Earth. A proof assistant has verified both bounds (`paper/formal`). $\square$

The largest error in `165,600` tests in 40-digit arithmetic was `1.8e-19 rad` (`paper/sample_error.py`).

In binary64, the differences of the roots near a tangency come from the divided difference of the cubic polynomial,

$$
\frac{1}{\xi_j - \xi_*} = \frac{\tfrac13\bigl(\xi_j^2 + \xi_j\xi_* + \xi_*^2\bigr) - \zeta}{G_j - G_*}
\tag{48g}
$$

and $G_j$ and $G_*$ are measured from the same nearby reference point (vertex, node, or critical point), so that their common part cancels before anything is rounded.

**Samples that merge.** The samples of Eq. (48c) need not be different. If $S$ of them move to one place $z_0$, the two sums become residues, and the quotient contains only the Taylor series at this place:

$$
z_* \approx z_0 + \frac{h_{S-2}}{h_{S-1}}, \qquad \frac{1}{Y(z) - Y_*} = \sum_{n=0}^{\infty} h_n (z - z_0)^n
\tag{48h}
$$

Such quotients go back to König (1884). For $S = 2$ the formula is Newton's step and for $S = 3$ Halley's. An iteration repeats a step until the result no longer changes. `dromic` takes one step with $S = 7$, whose error is known before the step is taken.

**Theorem 9 (A Step That Certifies Itself [13]).** *(a) Let $F$ be analytic for $\lvert z - z_0\rvert < r_1$ with a real $z_0$, let $\operatorname{Im} F(z)$ have the sign of $\operatorname{Im} z$, and let $0 < r < r_1$. If $4\lvert F_* - F(z_0)\rvert < r F'(z_0)$, then $F$ takes the real value $F_*$ at exactly one point $z_*$ with $\lvert z_* - z_0\rvert < r$. This point is real, and $\nu = \lvert z_* - z_0\rvert / r$ satisfies $\nu/(1 + \nu)^2 \le \lvert F_* - F(z_0)\rvert/(r F'(z_0))$. (b) If $\nu < 1/6$, the error of Eq. (48h) for $Y = F$ is at most $4 r \nu^S/(1 - 6\nu)$. (c) Let $f \le 0.01$ and $T > 0$, and regard $G$ as a function of the coordinate $z$ of Eq. (48d). If a place $z_0$ satisfies*

$$
\lvert G_* - G(z_0)\rvert \le 0.0014\,\lvert G'(z_0)\rvert \quad\text{and}\quad 512\,\lvert G_* - G(z_0)\rvert \le \lvert G(z_0) - G_{\mathrm{end}}\rvert
\tag{48i}
$$

*for the values $G_{\mathrm{end}}$ of $G$ at the critical points that bound the monotone piece with $z_0$ (for $\pm i G_c$ if $q \ge 1$), then there is a crossing next to $z_0$, and seven samples that merge at $z_0$ give its arc with an error of less than `9e-18 rad`. For $0 \le T \le T_0$ and $\lvert f\rvert \le 0.01$ the first condition is sufficient.* The proof applies Carathéodory's inequality to a function with a positive real part, and a proof assistant has verified the whole theorem (`paper/formal`). $\square$

**How the Rust solver uses it.** A crossing lies between two arcs at which the curves are known in closed form, namely a node, a vertex, or a critical point. Five samples merge at each of them, which gives the place $z_0$. The solver evaluates the geodesic there, tests Eq. (48i) and the sign of $G'(z_0)$, and takes the step with $S = 7$. The Taylor coefficients follow from the rate

$$
\frac{dG}{dz} = -(1 + \gamma)\,w\,\frac{1 + \gamma\sinh^2 z - (1 - \gamma)\,T\sinh z}{\cosh z\,(1 + \gamma^2\sinh^2 z)}, \qquad \gamma = \tan^2\frac{\alpha_0}{2}, \quad w = \sqrt{1 - e^2\cos^2\beta}
\tag{48j}
$$

by divisions of power series, without elementary functions. Terms of $w$ beyond the third order are left out, which changes the arc by at most `2.5e-18 rad` on WGS84 (`paper/merged_error.py`). If a check fails, Eq. (48f) takes over. The NumPy engine and the Array API engine use Eq. (48f) throughout.

**Geodesics given by their end points.** A finite segment needs the azimuth and the length of the geodesic between two points first. For $0 < f \le 1/290$, which includes WGS84, Section 5.4 computes them from one geodesic, or from two next to the antipode, so that segment queries contain no iteration at all. For all other flattenings the solver uses Karney's method.

**Execution in vector units.** (Section 6.3.11 describes a faster method that comes first on ellipsoids like the Earth.) Theorems 6 and 9 need the same operations for every pair of curves, whereas an iterative solver with a stopping test has to wait for the slowest pair in a register. `dromic-core::geometry::lockstep` therefore assigns one pair to each lane, eight with AVX-512 and four with AVX2, and carries out three stages for all of them together: constants and arcs of the geodesic, first integers with lower bounds of $J$ on all pieces, and the step of Theorem 9 for the candidate with the smallest bound and for all others whose bound is below the best $J$. Pairs that need a special treatment (meridians, parallels, contacts, shared end points) and crossings that fail a check of Eq. (48i) go to the scalar solver, which uses Eq. (48f). Next to a triple crossing its result can miss the loxodrome by some micrometers. The quotient of two Taylor coefficients of $1/F$ at this place then corrects it. A single query runs through the same operations in one lane, so its result agrees with that of a batch to the last bit.

#### 6.3.9 Condition-Number-Optimal Signed Rhumb Arc Length, Ordered Query Modes, and Numerical Safeguards

**Exact $\ell_2$-Optimal Loxodrome Arc-Length Switch and Polar Gate.** At a crossing latitude $\phi_2$ with `DClenshaw` meridional arc increment $\Delta m_{12} = m(\phi_2) - m(\phi_{r,0}) = R_q\mu_{12}$ (denoted $m_{12}$ in [13], distinct from Karney's geodesic reduced length $m_{12}$ in Section 5), exact isometric difference $\psi_{12}$, and compensated unwrapped longitude offset $\Delta\Lambda_k$ (Eq. (48b)), two algebraically exact branches evaluate $s_r$ [2]:

$$
s_{r,\phi} = \frac{R_q\,\mu_{12}}{\cos\alpha_r}
\tag{49a}
$$

$$
s_{r,\lambda} = \frac{\bar{R}\,\Delta\Lambda_k}{\sin\alpha_r}
\tag{49b}
$$

$$
\bar{R} = R_q\left\lvert\frac{\mu_{12}}{\psi_{12}}\right\rvert = \frac{\Delta m_{12}}{\psi_{12}}
\tag{49c}
$$

(with midpoint radius $\bar{R} = (R_\parallel(\phi_{r,0}) + R_\parallel(\phi_2))/2$ on exact parallels $\cos\alpha_r = 0$ or $\lvert\phi_{12}\rvert < 10^{-12}$). Under surface perturbations $(\delta_{\mathrm{lat}}, \delta_{\mathrm{lon}})$ at $\phi_2$, $\delta s_{r,\phi} = \delta_{\mathrm{lat}}/\cos\alpha_r$ has gradient norm $1/\lvert\cos\alpha_r\rvert$, whereas differentiating Eq. (49b) using $\Delta\Lambda_k / \psi_{12} = \tan\alpha_r$ gives:

$$
\delta s_{r,\lambda} = \frac{1 - \bar{R}/R_\parallel(\phi_2)}{\cos\alpha_r}\,\delta_{\mathrm{lat}} + \frac{\bar{R}}{R_\parallel(\phi_2)\sin\alpha_r}\,\delta_{\mathrm{lon}}
\tag{49d}
$$

Comparing the squared Euclidean gradient norms $\lVert\nabla s_{r,\phi}\rVert_2^2 \le \lVert\nabla s_{r,\lambda}\rVert_2^2$ yields the exact $\ell_2$-optimal criterion—select the latitude branch Eq. (49a) whenever:

$$
\bar{R} \ge 2\,R_\parallel(\phi_2)\sin^2\alpha_r
\tag{49e}
$$

(or whenever $\psi_{12}$ is non-finite). At mid-latitudes ($\bar{R} \approx R_\parallel(\phi_2)$), Eq. (49e) reduces to $\lvert\cos\alpha_r\rvert \ge \lvert\sin\alpha_r\rvert$; near a pole ($R_\parallel(\phi_2) \ll \bar{R}$), it prevents both longitude-noise amplification ($\bar{R}/R_\parallel$) and latitude-through-$\psi_{12}$ amplification ($\lvert\bar{R}/R_\parallel - 1\rvert/\lvert\cos\alpha_r\rvert$), even on nearly parallel loxodromes.

**Residual Test, Shared End Points, and Degenerate Handlers.** Every crossing is checked once against the closed-form equation of the loxodrome and accepted if $\lvert\cos\alpha_r\,\Delta\Lambda_k - \sin\alpha_r\,\psi_{12}\rvert\,R_\parallel(\phi_2) \le \max(10^{-6}\ \mathrm{m},\; 10^{-13}(\lvert s_g\rvert + \lvert s_r\rvert))$. This test does not evaluate the loxodrome at $s_r$, where on multi-wrap spirals the quantization $\operatorname{ulp}(s_r)\lvert\tan\alpha_r\rvert$ would exceed the residual by many orders of magnitude. Segments with disjoint longitude ranges, or with disjoint latitude ranges and no vertex in between, are rejected before anything else, because both coordinates are then monotone along both curves. Segment bounds enforce $[-\tau_{\mathrm{seg}}, L + \tau_{\mathrm{seg}}]$ ($\tau_{\mathrm{seg}} = 10^{-6}\ \mathrm{m}$, clamped to $[0, L]$). End points that both segments share exactly are recorded first, and their computed copies are recognized by their sheet and by the piece between two critical points on which they lie. Remaining duplicates within $\tau_{\mathrm{dedup}} = 10^{-5}\ \mathrm{m}$, which arise next to the poles on exact meridians, are merged. Geodesics with $\cos\alpha_0 \le 10^{-15}$ (equatorial) or $\lvert\sin\alpha_0\rvert \le 10^{-15}$ (meridional) and parallels dispatch to closed-form analytical handlers, returning `NaN` (single-crossing) or empty results (multi-crossing) on collinear overlaps. The crossings with a parallel satisfy $\sin\sigma = \sin\beta_{r,0}/\cos\alpha_0$. For them $\cos\sigma$ comes from $\cos^2\alpha_0 - \sin^2\beta_{r,0} = \cos^2\beta_{r,0} - \sin^2\alpha_0$ with the smaller terms, so that the gap keeps its digits for geodesics close to the equator, too. The geodesic between the end points of a segment needs no iteration, either (Section 5.4). Only for flattenings outside of $0 \le f \le 1/290$ the solver uses Karney's algorithm (Section 5.1), whose Newton steps are then the only iteration in a segment query.

**Ordered Forward Next-Crossing and Bounded Arc-Length Queries.** The Clairaut partition of Theorem 1 directly powers two ordered trajectory query modes without pre-window sheet blowup:

**Forward Next-Crossing Query (`geodesic_rhumb_intersect_next`, $s_g \ge s_{\min}$, $\tau_{\mathrm{next}} = 3 \cdot 10^{-8}\ \mathrm{m}$).** Follows the pieces between consecutive nodes, vertices, and critical points in the direction of travel. The order along the geodesic takes the place of $J$ in Theorem 6, and the first integer after the effective lower boundary names the only candidate:

$$
\sigma_{\mathrm{eff}} = \max\!\bigl(\mathrm{lo},\; \sigma(s_{\min} - \tau_{\mathrm{next}})\bigr)
\tag{51a}
$$

$$
k_{\mathrm{first}} =
\begin{cases}
\lceil K(\sigma_{\mathrm{eff}})\rceil, & K \text{ strictly increasing on } [\mathrm{lo}, \mathrm{hi}], \\[6pt]
\lfloor K(\sigma_{\mathrm{eff}})\rfloor, & K \text{ strictly decreasing on } [\mathrm{lo}, \mathrm{hi}].
\end{cases}
\tag{51b}
$$

Both $\sigma_{\mathrm{eff}}$ and $K(\sigma_{\mathrm{eff}})$ are moved by a bound of their rounding errors, so that no crossing at the boundary is lost. At most a few additional sheets result. Operating across $\lvert K \rvert \le 4.5 \times 10^{15}$ (down to $\epsilon_{\mathrm{deg}} = 10^{-13\,\circ}$, $1.27 \times 10^7$ crossings/m) with a $1\ \mathrm{nanometer}$ tie-break, the query takes the same time for all bearings (`0.8–2.1 µs` compiled, `110–132 µs` Python).

**Bounded Arc-Length Enumeration (`geodesic_rhumb_intersections_within`, window $[s_{g,\min}, s_{g,\max}]$, optional $\lvert s_r \rvert \le s_{r,\max}$, $N_{\max} = 1\,024$).** Steps monotonically in ascending $s_g$ between window-clamped sheet coordinates:

$$
K_{\mathrm{lo}} = K\!\Bigl(\max\bigl(\mathrm{lo},\; \sigma(s_{g,\min} - \tau_{\mathrm{seg}})\bigr)\Bigr)
\tag{51c}
$$

$$
K_{\mathrm{hi}} = K\!\Bigl(\min\bigl(\mathrm{hi},\; \sigma(s_{g,\max} + \tau_{\mathrm{seg}})\bigr)\Bigr)
\tag{51d}
$$

intersected with any $s_{r,\max}$ longitude bounds (and chronologically split at pole passages on over-pole meridians per Theorem 4(a)).

**Independent Verification Summary (`paper/results.json`).** Cross-checked across six ellipsoids against both PROJ's C port of GeographicLib (with an unconditional 512-bin partition-free enumerator) and an 84-digit composite 32-point Gauss–Legendre ODE oracle (`paper/high_precision_oracle.py`), both Rust and pure-Python/NumPy implementations record **zero failures across `264,760` test cases**. An enumeration that uses none of the theorems (`paper/enumeration_test.py`) confirms all crossings in **`1,216,218` further random pairs**. (The test cases include $100\,000$ WGS84 unbounded pairs within `12.08 nanometers` geodesic / `12.84 nanometers` rhumb gap, $0/7\,000$ partition-free segment count mismatches, `0/11,180` suboptimal unbounded returns, $98/98$ held-out 84-digit ODE counts, $168/168$ Earth-scale near-polar tests down to $110\text{--}135\ \mu\mathrm{m}$ from the North Pole with $\le 4.80\ \mathrm{nanometers}$ gap and $\le 0.83\ \mathrm{nanometers}$ position error, and $14/14$ globally optimal tight spirals through $k^* = -8\,463\,548$ wraps with $\le 1.04\ \mathrm{nanometers}$ perpendicular error in `0.3–0.5 µs` per pair). Full experimental tables and figures appear in [Loxodrome–Orthodrome Intersections](loxodrome-orthodrome.md) and [Accuracy & Benchmarks](accuracy.md).

#### 6.3.10 Theorem 10: How a Crossing Moves (Original)

Theorem 8 computes a crossing from the numbers that describe both curves. Fitting a route or propagating measurement errors also requires the derivatives, which tell how the crossing moves if these numbers change a little. The crossing itself has no closed form, but its derivatives have one in terms of the crossing.

Let $X$ be a crossing that is not a pole, and let $\theta = \alpha_r - \alpha_g$ be the angle there from the geodesic to the loxodrome. The unit vectors $\mathbf{t}_g$ and $\mathbf{t}_r$ point along the two curves at $X$. We denote the start of the geodesic by $P$ and that of the loxodrome by $Q$. The signed lengths up to $X$ are $s_g$ and $s_r$. In Mercator's map of a sphere with radius $1$ the loxodrome is straight and has the signed length $L = s_r/R_{12}$ up to $X$, with the mean radius $R_{12}$ of Section 5.6. As there, $M(\phi)$ is the radius of curvature of the meridian, $m_{PX}$ is the reduced length of the geodesic from $P$ to $X$, and $M_{PX}$ is its scale.

**Theorem 10 (Motion of a Crossing).** *Let $\sin\theta \neq 0$, and let the given numbers change by small amounts. Let $w_g$ and $w_r$ be the distances by which the two curves move across themselves at $X$, positive to the right. To first order, the following statements hold.*

**(a) Position.** *The crossing moves by*

$$
\delta X = \frac{w_g\,\mathbf{t}_r - w_r\,\mathbf{t}_g}{\sin\theta}
\tag{51e}
$$

**(b) Curves given by a point and an azimuth.** *The two distances are*

$$
\begin{aligned}
w_g &= R_\parallel(\phi_X)\cos\alpha_g\,\delta\lambda_{g,0} - M_{PX}\,M(\phi_{g,0})\sin\alpha_{g,0}\,\delta\phi_{g,0} + m_{PX}\,\delta\alpha_{g,0}, \\
w_r &= R_\parallel(\phi_X)\bigl(\cos\alpha_r\,\delta\lambda_{r,0} - \sin\alpha_r\,\delta\psi_{r,0} + L\,\delta\alpha_r\bigr)
\end{aligned}
\tag{51f}
$$

**(c) Curves given by two points.** *Let $v_1$ and $v_2$ be the distances by which the two points move across the curve, positive to its right. The curve then behaves like a lever,*

$$
w_g = \frac{m_{X2}\,v_1 + m_{1X}\,v_2}{m_{12}}, \qquad
\frac{w_r}{R_\parallel(\phi_X)} = \frac{L_{X2}}{L_{12}}\,\frac{v_1}{R_\parallel(\phi_1)} + \frac{L_{1X}}{L_{12}}\,\frac{v_2}{R_\parallel(\phi_2)}
\tag{51g}
$$

**(d) Lengths.** *Let $\delta E_g$ and $\delta E_r$ be the motions of the ends of both curves for constant lengths $s_g$ and $s_r$, which Eqs. (27r) and (27z) contain. The lengths up to the crossing change by*

$$
\delta s_g = \mathbf{t}_g \cdot (\delta X - \delta E_g), \qquad
\delta s_r = \mathbf{t}_r \cdot (\delta X - \delta E_r)
\tag{51h}
$$

*Proof.* The crossing is the common end of both curves, so that $\delta X = \delta E_g + \mathbf{t}_g\,\delta s_g = \delta E_r + \mathbf{t}_r\,\delta s_r$. The components along the curves are Eq. (51h). Let $\mathbf{n}_g$ and $\mathbf{n}_r$ be the unit vectors to the right of the curves. The components across the curves are $\mathbf{n}_g \cdot \delta X = w_g$ and $\mathbf{n}_r \cdot \delta X = w_r$. These two numbers determine $\delta X$, and Eq. (51e) has the right components because $\mathbf{n}_g \cdot \mathbf{t}_r = \sin\theta$ and $\mathbf{n}_r \cdot \mathbf{t}_g = -\sin\theta$.

For (b), Section 5.6 gives the two terms of $w_g$ for the latitude and the azimuth. A change of $\lambda_{g,0}$ turns the whole geodesic about the axis and moves $X$ by $R_\parallel(\phi_X)\,\delta\lambda_{g,0}$ to the east. Mercator's map enlarges all lengths at $X$ by the factor $1/R_\parallel(\phi_X)$ (Eqs. (33b) and (33c)). The loxodrome is a straight line there. If its start moves, the line moves across itself by $\cos\alpha_r\,\delta\lambda_{r,0} - \sin\alpha_r\,\delta\psi_{r,0}$. If its bearing grows by $\delta\alpha_r$, the point at the distance $L$ moves by $L\,\delta\alpha_r$ to the right.

For (c), the distance $y$ between neighboring geodesics satisfies $y'' + \mathcal{K}y = 0$ along the geodesic, where $\mathcal{K}$ is the Gaussian curvature. As functions of $X$, both reduced lengths in Eq. (51g) solve this equation, so the right side solves it, too. It has the values $v_1$ and $v_2$ at the two points, as required. The distance between two neighboring straight lines is a linear function of the length, which gives the second formula. $\blacksquare$

Part (a) is familiar from navigation, where an error of one position line moves the fix along the other one by the error divided by the sine of the angle between them. The reduced length and the scale of geodesics are classical, too [3]. We have not found the derivatives for a loxodrome and a geodesic in the literature. Eq. (51e) holds for any two curves, so that (b) and (c) also cover the crossings of two geodesics and of two loxodromes.

**Consequences.** If both curves move across themselves by at most $\epsilon$, the crossing moves by at most $\epsilon/\sin(\theta'/2)$, where $\theta' \le \pi/2$ is the angle between the two lines at $X$. For independent random errors with the standard deviations $\varsigma_g$ and $\varsigma_r$ of $w_g$ and $w_r$, the position has the covariance matrix

$$
\operatorname{Cov}(\delta X) = \frac{\varsigma_g^2\,\mathbf{t}_r\mathbf{t}_r^{\mathsf{T}} + \varsigma_r^2\,\mathbf{t}_g\mathbf{t}_g^{\mathsf{T}}}{\sin^2\theta}
\tag{51i}
$$

If $X$ is conjugate to $P$, so that $m_{PX} = 0$, the azimuth of the geodesic has no influence of first order on the crossing. Every further derivative of Eq. (51e) adds the factor $1/\sin^2\theta$ at most, because $\theta$ itself changes with $\delta X$. The derivatives of order $n$ are therefore smooth functions of the crossing divided by $\sin^{2n-1}\theta$, in agreement with the square roots in Proposition 3(a).

**Corollary (A Safe Range).** *Let the loxodrome turn about the axis by the angle $\delta$, while the geodesic stays where it is. Then*

$$
\frac{d\cos\theta}{d\delta} = -\sin\phi_X\sin\alpha_g\cos\alpha_r
\tag{51j}
$$

*and the crossing persists as long as $\lvert\delta\rvert < (1 - \lvert\cos\theta\rvert)/\lvert\cos\alpha_r\rvert$, where $\theta$ belongs to $\delta = 0$.*

*Proof.* The crossing moves by $-R_\parallel(\phi_X)\cos\alpha_r\,\delta/\sin\theta$ along the geodesic. The azimuth of a geodesic changes at the rate $\sin\phi\sin\alpha_g/R_\parallel(\phi)$ per unit of length. Hence $\theta$ changes by $\sin\phi_X\sin\alpha_g\cos\alpha_r\,\delta/\sin\theta$, and this is Eq. (51j). Its right side has at most the absolute value $\lvert\cos\alpha_r\rvert$, so $\lvert\cos\theta\rvert$ stays below $1$ in the stated range. On a meridian the angle is constant. All other geodesics keep a distance from the poles, and the crossing then moves with a bounded speed as long as $\lvert\cos\theta\rvert$ stays below a number less than $1$. $\blacksquare$

The angle $\theta$ changes infinitely fast at a contact, but its cosine does not. A method that shifts a loxodrome in steps can use the corollary to see how far a step may go before the crossing can disappear. A change $\delta\psi_{r,0}$ of the start has the same effect as $\delta = -\tan\alpha_r\,\delta\psi_{r,0}$.

**Evaluation.** The engines evaluate Theorem 10 in closed form, with one direct problem for each curve (`src/dromic/_crossing_slopes.py`, `dromic-core/src/geometry/crossing_slopes.rs`). For Eq. (51h) they use the components of the motions along the curves,

$$
\begin{aligned}
\mathbf{t}_g \cdot \delta E_g &= M(\phi_{g,0})\cos\alpha_{g,0}\,\delta\phi_{g,0} + R_\parallel(\phi_{g,0})\sin\alpha_{g,0}\,\delta\lambda_{g,0}, \\
\mathbf{t}_r \cdot \delta E_r &= \bigl(R_\parallel(\phi_{r,0})\cos\alpha_r - (D_1 + D_2)\,L\sin^2\alpha_r\bigr)\,\delta\psi_{r,0} + R_\parallel(\phi_X)\sin\alpha_r\,\delta\lambda_{r,0} + D_2 L^2\sin\alpha_r\,\delta\alpha_r
\end{aligned}
\tag{51k}
$$

with $D_1$ and $D_2$ from Eq. (27x). Nothing is divided by $\cos\alpha_r$ or $\sin\alpha_r$ alone, so parallels and meridians are ordinary cases. The way in which a solver finds the crossing does not matter. If the curves are given by end points, the slopes of the azimuths between these points (Eqs. (27q) and (27y)) complete the chain rule.

For derivatives of gradients, PyTorch needs the same result in its operations. Let the gradient of a function with respect to the position be the vector $\mathbf{c}$, and let $c_g$ and $c_r$ be its derivatives with respect to the lengths. The vector $\mathbf{p}$ with

$$
\mathbf{p} \cdot \mathbf{t}_g = -(\mathbf{c} \cdot \mathbf{t}_g + c_g), \qquad \mathbf{p} \cdot \mathbf{t}_r = c_r
\tag{51l}
$$

turns the change of the function into $(\mathbf{c} + \mathbf{p}) \cdot \delta E_g - \mathbf{p} \cdot \delta E_r$. The gradients with respect to the given numbers are thus those of two direct problems, whose formulas PyTorch can differentiate again (`src/dromic/_torch_crossings.py`).

The slopes do not exist at contacts, at poles, and for missing crossings. The engines return zero there. Section 4 of [Accuracy & Benchmarks](accuracy.md) contains the measured errors of all other slopes.

#### 6.3.11 Theorems 11 to 23: One Evaluation per Crossing (Original)

On ellipsoids like the Earth ($0 < f \le 1/290$ and an equatorial radius between 6,300 and 6,500 km) the Rust engine computes nearly all closest and next crossings and crossings of segments from a single evaluation of both curves in binary64. Everything that comes before, above all the choice of the piece and of the sheet, happens in binary32, where a register holds twice as many pairs. Thirteen theorems make this possible. The first one says that a place with five correct digits is good enough. Theorems 12 to 16 limit the search, Theorem 17 bounds the error of a place, and Theorems 18 to 23 collect what a result needs to count. A follow-up manuscript (`paper/one_evaluation.tex`, [DOI `10.5281/zenodo.25778655`](https://doi.org/10.5281/zenodo.25778655)) contains the same theorems under other numbers, together with the experiments. The proof assistant AnTT has verified all of them, together with the fact that a geodesic is a shortest path up to half a revolution, which Theorems 14, 15, and 19 use (`paper/formal/README.md`).

**Theorem 11 (One Evaluation).** *Let $E$ be analytic for $\lvert t\rvert \le \rho$ with $E'(0) \neq 0$, and suppose that*

$$
\lvert E''(t)\rvert \le \frac{\lvert E'(0)\rvert}{2\rho} \quad (\lvert t\rvert \le \rho), \qquad
0 < \lvert E(0)\rvert \le \frac{\rho}{4}\,\lvert E'(0)\rvert
\tag{51m}
$$

*Then $E$ has exactly one zero $\delta$ with $\lvert\delta\rvert \le \rho$. Let $c_j$ be the Taylor coefficients of $1/E$ at $0$. The quotient $\hat\delta = c_2/c_3$ satisfies*

$$
\lvert\hat\delta - \delta\rvert \le \frac{\delta^4}{\rho^3}
\tag{51n}
$$

*Proof.* Taylor's formula gives $E(t) = E(0) + E'(0)\,t + R(t)$ with $\lvert R(t)\rvert \le \lvert E'(0)\rvert\,\lvert t\rvert^2/(4\rho)$. For $\lvert t\rvert = \rho$ we have $\lvert E(0)\rvert + \lvert R(t)\rvert \le \frac12\rho\,\lvert E'(0)\rvert < \lvert E'(0)\,t\rvert$, so there is exactly one zero by Rouché's theorem. From $E(\delta) = 0$ we get $\lvert\delta\rvert\,(1 - \lvert\delta\rvert/(4\rho)) \le \rho/4$, hence $\lvert\delta\rvert \le \rho/3$. Let $E(t) = (t - \delta)H(t)$ and $h = H(\delta) = E'(\delta)$. By Eq. (51m) $\lvert H\rvert \ge \frac12\lvert E'(0)\rvert$ and $\lvert H'\rvert \le \lvert E'(0)\rvert/(4\rho)$. The function $1/E(t) - 1/(h\,(t - \delta)) = (h - H(t))/((t - \delta)\,h\,H(t))$ is therefore analytic and at most $1/(2\rho\lvert h\rvert)$, and Cauchy's estimate bounds its coefficients by $1/(2\lvert h\rvert\rho^{j+1})$. The geometric series of $1/(h\,(t - \delta))$ then gives $c_j = -(1 - \varepsilon_j)/(h\,\delta^{j+1})$ with $\lvert\varepsilon_j\rvert \le \frac12 q^{j+1}$ and $q = \lvert\delta\rvert/\rho \le \frac13$. Hence $\lvert\hat\delta - \delta\rvert \le \lvert\delta\rvert\,(\lvert\varepsilon_2\rvert + \lvert\varepsilon_3\rvert)/(1 - \lvert\varepsilon_3\rvert) \le q^3\lvert\delta\rvert$. $\blacksquare$

The quotient is the step (48h) with $S = 4$, known as Householder's step of third order. It is taken once. We apply it to the distance of the geodesic from the loxodrome on the Mercator map,

$$
E(\sigma) = \cos\alpha_r\,\bigl(\Lambda_g(\sigma) - \lambda_{r,0} - 2\pi k\bigr) - \sin\alpha_r\,\bigl(\psi_g(\sigma) - \psi_{r,0}\bigr), \qquad
\frac{dE}{d\sigma} = \frac{w\,(\sin\alpha_0\cos\alpha_r - \cos\alpha_0\sin\alpha_r\cos\sigma)}{\cos^2\beta}
\tag{51o}
$$

with $w = \sqrt{1 - e^2\cos^2\beta}$. All further derivatives are elementary functions of $\sin\sigma$ and $\cos\sigma$, which the value of $E$ needs anyway. A place from binary32 is about $10^{-6}$ rad away from the crossing. With $\rho = 0.1$ the bound (51n) is then $10^{-21}$ rad, or $10^{-5}$ nanometers on the Earth. Nothing that happened before the evaluation can reach the digits of the result. The latitude, the longitude, and both lengths follow from the same evaluation by Taylor's formula. What remains are the rounding errors of this evaluation. The engine keeps the digits that its sums lose, and it computes latitudes and longitudes as differences from the starts of both curves.

**Theorem 12 (Half a Revolution).** *Let $0 \le f < 1$ and $\sin\alpha_0 > 0$, and let $L$ be the length of one revolution of the geodesic. (a) There is a constant $\gamma$ with $0 \le \gamma \le f$ and $K(s + L) = K(s) + 1 - \gamma$ for all $s$. (b) Let $s^* = L/2 + \tau$ with $\tau > 0$ be a crossing with $K(s^*) = k$. We start at $s^* - L$ and follow the geodesic in the direction in which $K$ decreases. If $K$ reaches $k - 1$ at a place $s'$ before it changes its direction, if $\lvert dJ/dK\rvert \le Q$ on the way, and if $2\min(\tau, L/2) > \gamma Q$, then $s'$ is a crossing with $J(s') < J(s^*)$.*

*Proof.* Let $\omega$ be the longitude on the auxiliary sphere. In one revolution $\omega$ grows by $2\pi$ and $\psi_g$ returns to its value, so

$$
2\pi\gamma = \int (1 - w)\,d\omega = \sin\alpha_0\int_0^{2\pi}\frac{e^2}{1 + w}\,d\sigma
\tag{51p}
$$

because $\cos^2\beta\,d\omega = \sin\alpha_0\,d\sigma$. The integrand is at most $f$, since $w \ge 1 - f$ and $e^2 = f(2 - f)$. This proves (a). For (b), the latitude at $s^\circ = s^* - L$ is the same as at $s^*$, and $K(s^\circ) = k - 1 + \gamma$. The way along the geodesic is shorter by $2\min(\tau, L/2)$, so $J(s^\circ) = J(s^*) - 2\min(\tau, L/2)$. On the way to $s'$ the sheet coordinate changes by $\gamma$ and $J$ by at most $\gamma Q$. $\blacksquare$

The same holds behind the start. On the sphere $\gamma = 0$, and the closest crossing is never more than half a revolution away. On the Earth this needs one of two coincidences. Either $K$ changes its direction within $\gamma \le 1/298$ of the sheet, or the crossing lies within $\gamma Q/2$ of the place opposite to the start. Theorem 22 says how the values of $K$ reveal both of them.

**Theorem 13 (Next Crossing).** *Let $0 \le f < \frac12$, $\sin\alpha_0 > 0$, and $\cos\alpha_r \neq 0$. (a) In one revolution of the geodesic $K$ changes its direction at most twice. The revolution from any place $s_{\min}$ on therefore consists of at most three pieces on which $K$ is strictly monotone. (b) If this revolution contains a crossing, the next one is the first integer that $K$ reaches on the first piece that contains an integer. (c) If it contains none, $K(s_{\min})$ lies above an integer by less than $\gamma$, and the next crossing lies in the following revolution.*

*Proof.* By Theorem 1 $K$ changes its direction only where $\alpha_g \equiv \alpha_r \pmod \pi$. Since $\sin\alpha_g > 0$, this fixes the sign of $\cos\alpha_g$ and with it the rising or the falling half of the revolution. On each half the geodesic has a given $\lvert\cos\alpha_g\rvert$ at most twice, which proves (a), and (b) follows. For (c), $K$ stays between two consecutive integers $k$ and $k + 1$. By Theorem 12(a) it grows by $1 - \gamma$, so $k < K(s_{\min}) < k + \gamma$. After a second revolution its value exceeds $k + 2 - 2\gamma > k + 1$, so it has passed $k + 1$. $\blacksquare$

**Theorem 14 (Two Candidates).** *Let $0 \le f < 1$ and $0 < \sin\alpha_0 < 1$. Let $P$ be a crossing, and let the geodesic make at most half a revolution between its start and $P$. Then $J(P) \le J(Q)$ for every crossing $Q$ that the loxodrome reaches after $P$ in the same direction. The closest of all crossings within half a revolution is therefore the first one that the loxodrome reaches in one of its two directions.*

*Proof.* We first show that an arc of a geodesic of at most half a revolution is a shortest path. This follows from known results on cut loci [14, 15], and a comparison with the sphere proves it with calculus alone. Let $a = 1$, $y = \sin\beta$, and $D = \cos^2\beta$, so that $ds^2 = w^2\,dy^2/D + D\,d\lambda^2$. For $0 \le S \le 1$ let

$$
V_S(y) = \int_0^y \frac{w}{D}\,\sqrt{\max(0,\, D - S^2)}\;dy .
\tag{51q1}
$$

This odd function does not decrease, and it is constant outside of the band $D \ge S^2$. Inside of the band every path satisfies $ds \ge S\,\lvert d\lambda\rvert + \lvert dV_S\rvert$ by the Cauchy–Schwarz inequality, with equality along the geodesics with $\sin\alpha_0 = S$. Let a path of the length $\ell$ lead from $y_1$ to $y_2$ and change its longitude by $\Delta\lambda$, and let $S$ be the cosine of its highest latitude on either side of the equator. It touches an edge of this band, so

$$
\ell \ge S\,\lvert\Delta\lambda\rvert + 2\,V_S(1) - \lvert V_S(y_1) + V_S(y_2)\rvert .
\tag{51q2}
$$

Let the geodesic with $T = \sin\alpha_0$ lead from the arc $\sigma_1$ to the arc $\sigma_2 \le \sigma_1 + \pi$. Its longitude grows by $\Lambda \le \pi$, because $w \le 1$, so $\lvert\Delta\lambda\rvert \ge \Lambda$ for every path between the same points. If no vertex lies between both arcs and $S \ge T$, the inequality for the band with $T$ in place of $S$ gives $\ell \ge T\Lambda + \lvert V_T(y_2) - V_T(y_1)\rvert$, which is the length of the geodesic. Otherwise let the vertex be the northern one at $\pi/2$, and let $\sigma_2' = \pi - \sigma_2$. Both $\sigma_1$ and $\sigma_2'$ lie in $[-\pi/2, \pi/2]$, and their sum is not negative. By (51q2) it is sufficient that $r(\sigma_1) + r(\sigma_2') \le 0$ for

$$
r(\sigma) = \int_\sigma^{\pi/2} w\Bigl(1 - \frac{ST}{D}\Bigr)\,d\sigma - V_S(1) + V_S(\cos\alpha_0\sin\sigma) = \int_y^1 \frac{w}{D}\,q\,dy, \qquad q = \frac{D - ST}{\sqrt{D - T^2}} - \sqrt{D - S^2} .
\tag{51q3}
$$

Each term of $q$ is left out if its root is not real. For $S < T$ the integrand over $\sigma$ is positive, so the same inequality with $\sigma_2' = \sigma_2$ covers an arc without a vertex, after a reflection if $\sigma_1 + \sigma_2 < 0$. Let $D^* = T\max(S, T)$. We have $q \ge 0$ for $D > D^*$ and $q \le 0$ for $D < D^*$, where $(D - ST)^2 - (D - S^2)(D - T^2) = D\,(S - T)^2$ settles the case with both terms. The factor $w$ decreases when $D$ grows, so $w\,q \le w(D^*)\,q$ and $r \le w(D^*)\,r_0$ with the function $r_0$ of the sphere. The rate of $r_0$ is even in $\sigma$, and $r_0(0) = 0$, because both parts are $(1 - S)\,\pi/2$. Hence $r_0$ is odd. It does not increase in the band $D \ge S^2$, which contains both ends, and therefore $r_0(\sigma_2') \le r_0(-\sigma_1) = -r_0(\sigma_1)$. This proves the claim. Half a revolution is the exact limit, because there the geodesic meets the one with the azimuth $\pi - \alpha$ at its start, which has the same length.

Now let $d$ be the distance on the ellipsoid, $G$ the start of the geodesic, and $\ell$ the length of the loxodrome from $P$ to $Q$. The way to $P$ along the geodesic is a shortest path, so the triangle inequality gives

$$
\lvert s_g(P)\rvert = d(G, P) \le d(G, Q) + d(Q, P) \le \lvert s_g(Q)\rvert + \ell .
\tag{51q}
$$

We add $\lvert s_r(P)\rvert$ on both sides and use $\lvert s_r(Q)\rvert = \lvert s_r(P)\rvert + \ell$. $\blacksquare$

The proof uses nothing about the loxodrome. The latitude changes in one direction along a loxodrome with $\cos\alpha_r \neq 0$, so the two candidates are the crossings whose latitudes are next to $\phi_{r,0}$ from above and from below.

**Theorem 15 (Loxodromes Close to a Parallel).** *Let $0 \le f \le 1/290$, $u = \lvert\cot\alpha_r\rvert$, $c_0 = \cos\alpha_0$, and $0 < u \le c_0/10$. Let the loxodrome start on the northern hemisphere or on the equator, let $\psi_V$ be the isometric latitude of a northern vertex $V$ of the geodesic, and let $\sigma$ and $\Lambda$ be the arc and the longitude from $V$. We write $\mathrm{fall}(\sigma) = \psi_V - \psi_g(\sigma)$.*

*(a) The crossings are the solutions of*

$$
\mathrm{fall}(\sigma) \pm u\,\Lambda(\sigma) = \psi_V - \psi_{r,0} - u\,(\Lambda_V + 2\pi k),
\tag{51r}
$$

*where $\Lambda_V$ is the longitude of $V$ from the loxodrome's start, counted in the direction in which the loxodrome climbs. The sign is positive if this is the direction of the geodesic, and negative otherwise. On the sphere the inverse of $\mathrm{fall}$ is*

$$
\tan^2\frac{\sigma}{2} = \frac{\kappa\,(E - 1)}{1 - \kappa^2 E}, \qquad E = e^{2\,\mathrm{fall}}, \quad \kappa = \tan^2\frac{\alpha_0}{2}.
\tag{51s}
$$

*(b) If the geodesic does not reach the parallel of the loxodrome's start ($\psi_V < \psi_{r,0}$), the closest crossing within half a revolution is the one with the highest latitude. In the revolution around $V$ it lies on the first sheet that the loxodrome reaches there. It lies on the side of $V$ from which the loxodrome comes if the right side of Eq. (51r) is not negative for this sheet.*

*(c) If the geodesic reaches this parallel, the closest crossing within half a revolution is the highest one below the parallel or the lowest one above it. Each of them belongs to the first integer that $K$ reaches from one of the places on the parallel.*

*(d) Next to $V$ the left side of Eq. (51r) falls below 0 by less than $0.503\,u^2/c_0$, which is about $0.08\,u/c_0$ of a turn.*

*Proof.* On the loxodrome $\psi - \psi_{r,0}$ is $u$ times the longitude that it has covered in the direction in which it climbs. We insert $\psi_g = \psi_V - \mathrm{fall}$ and obtain (51r). On the sphere $\sin\phi = c_0\cos\sigma$, so $e^{2\psi} = (1 + c_0\cos\sigma)/(1 - c_0\cos\sigma)$ and $e^{2\psi_V} = 1/\kappa$. With $q = \tan^2(\sigma/2)$ we get $\kappa E = (\kappa + q)/(1 + \kappa q)$, which is (51s). In (b) all crossings lie below the start of the loxodrome, which reaches them in the order of their latitudes. The first statement follows from Theorem 14, and so does the first part of (c). For the other two statements of (b) let $c_1$ and $c_2 \ge c_1 + 2\pi u$ be the right sides of Eq. (51r) for two sheets, and let $\lvert\Lambda\rvert \le \pi$. A crossing of the first sheet has $\mathrm{fall} \le c_1 + \pi u \le c_2 - \pi u$, and one of the second sheet has $\mathrm{fall} \ge c_2 - \pi u$. Within one sheet let $c \ge 0$. A crossing with $\pm\Lambda < 0$ has $\mathrm{fall} = c + u\lvert\Lambda\rvert \ge c$, and there is one with $\pm\Lambda \ge 0$ and $\mathrm{fall} \le c$, because $\mathrm{fall}$ is the same on both sides of $V$ and the left side of Eq. (51r) rises from 0 at $V$ on this side. The latitude is monotone on the rising and on the falling half of a revolution, so the crossing next to the parallel on either half is the first integer that $K$ reaches from there. For (d) we compare with the sphere. There $\sinh\psi = \sinh\psi_V\cos\omega$ along a great circle, hence $\lvert d\psi/d\omega\rvert \ge c_0\lvert\sin\omega\rvert$ and $\mathrm{fall} \ge c_0\,(1 - \cos\omega)$. On the ellipsoid $d\psi = w\,d\psi_{\mathrm{sphere}}$ and $d\Lambda = w\,d\omega$ with $1 - f \le w \le 1$. The largest value of $u\,\Lambda - \mathrm{fall}$ is therefore at most the largest one of $u\,\omega - (1 - f)\,c_0\,(1 - \cos\omega)$, which lies at $\sin\omega = v = u/((1 - f)\,c_0)$ and equals $(1 - f)\,c_0\,(v\arcsin v - 1 + \sqrt{1 - v^2}) \le 0.501\,u^2/((1 - f)\,c_0)$. $\blacksquare$

A parallel is the case $u = 0$. The geodesic then meets it at the same distance before and behind $V$, or not at all.

**Theorem 16 (What a Rounding Error Can Hide).** *Let $0 \le f \le 1/40$ and $q = \lvert\tan\alpha_r\rvert\cos\alpha_0$. Let $K$ be monotone on an interval of the geodesic with the arc $y \le \pi$, and let $2\pi K$ change by $\eta$ from one end to the other. Then*

$$
\eta \ge \frac{q\,y^3}{28}, \qquad \eta \ge (1 - f)\,(\sin\alpha_0 - q)\,y,
\tag{51t}
$$

*and $J$ changes by at most $a\,\bigl((1 + \sqrt2)\,y + \sqrt2\,\eta\bigr)$.*

*Proof.* Along the arc $\sigma$ from the node we have $2\pi\,dK/d\sigma = w\,(\sin\alpha_0 \mp q\cos\sigma)/\cos^2\beta$ with $1 - f \le w \le 1$. The parentheses do not change their sign on the interval, which gives the second bound, and $\eta \ge (1 - f)\,q \int \lvert c - \cos\sigma\rvert\,d\sigma$ with a constant $c$. A shift by $\pi$ exchanges both signs, so let $c \ge \cos\sigma$. Let $h = y/2$ and let $m$ be the middle of the interval, with $0 \le m \le \pi$ by symmetry. The integral is $2hc - 2\sin h\cos m$. If $m \le h$, the interval contains the largest value of the cosine, hence $c \ge 1$, and the integral is at least $\Phi = 2\,(h - \sin h)$. Otherwise $c \ge \cos(m - h)$, and the integral is at least $F(m) = 2h\cos(m - h) - 2\sin h\cos m$. We have $F(h) = 2h - \sin 2h \ge \Phi$ and $F(\pi) = 2\,(\sin h - h\cos h) \ge \Phi$, where the last step is $\tan(h/2) \ge h/2$. $F$ is a sine wave in $m$ and positive at both ends of an interval shorter than $\pi$. It is therefore positive and concave in between, and $F \ge \Phi$ everywhere. Since $(h - \sin h)/h^3$ decreases, $\Phi \ge (\pi - 2)\,(y/\pi)^3 \ge y^3/27.2$ for $y \le \pi$, which gives the first bound. The length of the geodesic changes by at most $a\,y$. The loxodrome covers the way $\int r\,\lvert d\psi_g\rvert/\lvert\cos\alpha_r\rvert$, where $r$ is the radius of the parallels. This is at most $a\,y/\lvert\cos\alpha_r\rvert$, and because of $\tan\alpha_r\,d\psi_g = d\lambda_g - 2\pi\,dK$ also at most $a\,(y + \eta)/\lvert\sin\alpha_r\rvert$. One of the two denominators is at least $1/\sqrt2$. $\blacksquare$

Binary32 knows $K$ at the ends of a piece up to some error $\varepsilon$. It can miss a crossing only where $K$ differs from the value at an end by less than $\varepsilon$. Theorem 16 with $\eta = 2\pi\varepsilon$ bounds how much smaller $J$ can be there. It matters most next to the equator, where a geodesic and a loxodrome can keep almost the same direction over thousands of kilometers. The same bound covers the two exceptions of Theorem 12, with $\eta = 2\pi(\gamma + 2\varepsilon)$ next to a critical point.

**Theorem 17 (Error of a Place).** *Let $0 \le f \le 1/290$ and $u = \lvert\tan\alpha_r\rvert$. Let $\chi$ be the arc of the geodesic from one of its vertices, and $D = \cos^2\beta = \sin^2\alpha_0 + \cos^2\alpha_0\sin^2\chi$. Up to its sign and a constant, $2\pi K$ is a function $H$ with*

$$
\frac{dH}{d\chi} = w\,F, \qquad F = \frac{\sin\alpha_0 - u\cos\alpha_0\sin\chi}{D}, \qquad w = \sqrt{1 - e^2 D} .
\tag{51u}
$$

*(a) Let $\delta$ be a step from $\chi_0$ with $\nu = \lvert\delta\rvert/\sqrt{D(\chi_0)} \le \frac12$, and let $T$ be the integral of the first five terms of Taylor's series of $F$ at $\chi_0$ over this step. Then*

$$
\lvert H(\chi_0 + \delta) - H(\chi_0) - w(\chi_0)\,T\rvert \le (1 + u)\,(0.36\,\nu^6 + 0.0052\,\delta^2) .
\tag{51v}
$$

*(b) Let $\lvert H(\chi_1) - H^*\rvert \le \eta \le 0.0075\,(1 + u)$ and $D(\chi_1)\,H'(\chi_1)^2 \ge 4.8\,(1 + u)\,\eta$. Then $H$ takes the value $H^*$ exactly once for $\lvert\chi - \chi_1\rvert \le 2\eta/\lvert H'(\chi_1)\rvert$, and it is monotone there.*

*Proof.* Let $\sinh a = \tan\alpha_0$ and $\zeta = \chi - ia$. Then $D = \cos^2\alpha_0\,\lvert\sin\zeta\rvert^2$ and $F = \operatorname{Im}\cot\zeta - u\operatorname{Re}\csc\zeta$. For $j \ge 1$ the derivatives of order $j$ of $\cot$ and $\csc$ are $\pm p_j(\cos\zeta)/\sin^{j+1}\zeta$ with polynomials $p_j$ of at most the degree $j$ that have nonnegative coefficients and $p_j(1) = j!$. Because of $\lvert\sin\zeta\rvert = \sqrt D/\cos\alpha_0$ and $\lvert\cos\zeta\rvert \le 1/\cos\alpha_0$ the Taylor coefficients of order $j$ of both functions are at most $D^{-(j+1)/2}$, and those of $F$ are at most $(1 + u)\,D^{-(j+1)/2}$. For $\nu \le \frac12$ the integral of the geometric series from $j = 5$ on is at most $(1 + u)\,\nu^6/3$, which is less than the first term of Eq. (51v). With $j = 1$ we also get $\lvert F'\rvert \le (1 + u)/D$, and $\lvert F\rvert \le (1 + u)/\sqrt D$ follows from $\sin\alpha_0 \le \sqrt D$ and $\cos\alpha_0\,\lvert\sin\chi\rvert \le \sqrt D$. For the second term we note that $\sqrt D$ changes by at most 1 for each radian. Hence $\lvert(w - w(\chi_0))\,F\rvert = e^2\,\lvert D - D(\chi_0)\rvert\,\lvert F\rvert/(w + w(\chi_0)) \le \frac32 e^2\,(1 + u)\,\lvert\chi - \chi_0\rvert/(1 - f)$, and the integral of this is at most $0.0052\,(1 + u)\,\delta^2$.

For (b) let $D_1 = D(\chi_1)$ and $h = 2\eta/\lvert H'(\chi_1)\rvert$. The condition gives $h^2 \le 0.00625\,D_1$, so $D \ge 0.848\,D_1$ for $\lvert\chi - \chi_1\rvert \le h$. There $\lvert H''\rvert \le (1 + u)\,(1/D + e^2/w) \le 1.19\,(1 + u)/D_1$, and $H'$ changes by at most $1.19\,(1 + u)\,h/D_1 < \frac12\lvert H'(\chi_1)\rvert$. The function $H$ is therefore monotone and changes by more than $\eta$ on both sides of $\chi_1$. $\blacksquare$

Neither the first place $\chi_0$ nor the step $\delta$ has to be good. Whatever they are, the kernel measures how far $H(\chi_0) + w(\chi_0)\,T$ is from $H^*$, adds the bound (51v) and the rounding errors, and has $\eta$. If the condition of (b) holds, the crossing exists, the sign of $H'$ tells on which side of the critical points it lies, and the error of its arc is at most $2\eta/\lvert H'(\chi_1)\rvert$. The error of $J$ is at most $(1 + 1/\lvert\cos\alpha_r\rvert)/(1 - f)$ polar radii for each radian. Otherwise the kernel treats the place as unknown. It does the same if this error and the rounding of the arc could change $K$ by half a turn, because binary64 takes the integer next to $K$.

**Search.** By Theorem 6, one revolution around the start of the geodesic has at most eight pieces, because its set $\mathcal{D}$ contains the start, at most two arcs on the parallel of the loxodrome's start, and at most four critical points. $K$ and $J$ at these places are closed formulas. The first integer of each piece names its candidate, and $J$ at its cheaper end is a lower bound. For random lines 1.4 candidates are left on average. The place of each follows from both ends of its piece, where the curves are known, and from one step as in Theorem 9 (`dromic-core/src/geometry/guess.rs`).

**Next crossings.** The value of $K$ at $s_{\min}$ and at the critical points around it name the first integer on each of the three pieces of Theorem 13. If $s_{\min}$ lies so close to a crossing that binary32 cannot decide on which side, a second evaluation in binary64 computes this crossing, and its length decides. This is the usual case for a query that starts at the result of another one. A crossing counts as the given place itself if its distance is at most `3e-8 m`, as in the solver of Section 6.3.8. A common start of both curves is a crossing without any computation (`dromic-core/src/geometry/{ahead,rhumb_geodesic}.rs`).

**Loxodromes close to a parallel.** For $\lvert\tan\alpha_r\rvert > 500$, or bearings within 0.115 degrees of a parallel, $K$ is too large for binary32. All terms of Eq. (51r), however, are small or known with their relative accuracy, and only the number of turns before the loxodrome comes within reach of the geodesic needs binary64. Eq. (51s) and one correction for the ellipsoid give the places of the four possible crossings of Theorem 15(c), or of the single one of Theorem 15(b), and Theorem 19 decides. The time does not depend on the number of turns. Parallels are treated in the same way, for closest and for next crossings, and also for geodesics along a meridian (`dromic-core/src/geometry/{parallels,parallel_guess}.rs`).

**Rounding errors.** The numbers in binary32 differ from the exact ones for two reasons, rounding and the terms of the ellipsoidal series that the kernels leave out. `paper/margin_bound.py` proves a bound of both for all lines that the general kernels accept and for all $f \le 1/290$. A Rust program compiles the source of the kernel with numbers that carry an interval of the exact value and bounds of their errors, and covers all lines with 8.6 million boxes. The errors of $\ln$, $\exp$, $\arctan$, $\sin$ and $\cos$ in binary32 enter with their largest values over all arguments. With the unit $\varrho = 1 + u\,(1 + (\lvert\psi_{r,0}\rvert + \psi_V)/8)$ the results are:

| Number | Proved | Used |
|---|---:|---:|
| $K$ at the ends of the pieces | $2.49 \times 10^{-6}\,\varrho$ | $2.6 \times 10^{-6}\,\varrho$ |
| $2\pi K$ at the place of a crossing | $1.97 \times 10^{-5}\,\varrho$ | $2.1 \times 10^{-5}\,\varrho$ |
| the Taylor polynomial in Eq. (51v) | $3.22 \times 10^{-5}\,\nu\varrho$ | $3.3 \times 10^{-5}\,\nu\varrho$ |
| arcs (rad) | $4.18 \times 10^{-6}$ | $4.5 \times 10^{-6}$ |
| $J$ in polar radii, for each unit of $J + 1 + 1/\lvert\cos\alpha_r\rvert$ | $6.50 \times 10^{-6}$ | $7 \times 10^{-6}$ |
| $K$ at $s_{\min}$, in addition to the first line | $9.2 \times 10^{-7}\,(1 + u)/\cos\beta$ | $1.0 \times 10^{-6}\,(1 + u)/\cos\beta$ |
| close to a parallel: longitudes in Eq. (51w) (rad) | $8.1 \times 10^{-6}$ | $1.0 \times 10^{-5}$ |
| close to a parallel: $\mathrm{fall}$, relative | $4.2 \times 10^{-6}$ | $4.5 \times 10^{-6}$ |
| close to a parallel: $J$ in polar radii, for each unit of $J + 1$ | $1.8 \times 10^{-5}$ | $2.0 \times 10^{-5}$ |

A million random lines stay below all these bounds. The script also proves the margins of the tests for segments in Section 6.2. The numbers in binary64 count as exact. In the general search their errors change $K$ and $J$ by far less than the difference between both columns. Close to a parallel they change the counted turns by about $10^{-6}$, whereas the kernel keeps $10^{-4}$ of a turn away from the limits in Theorem 19 (`paper/theorem_tests.py`).

The kernel receives $\cos^2\beta_{r,0} - \sin^2\alpha_0$ and $\sin^2\alpha_r - \sin^2\alpha_0$ from binary64, because binary32 would lose these differences next to a vertex and next to the equator. It sorts the start of the geodesic in among the other division points by arcs in binary32. If this order is wrong, both arcs agree up to about $10^{-6}$ rad. An integer that $K$ takes between them then belongs to more than one piece. If $K$ turns at one of them, it takes this integer again at most $2.6 \cdot 10^{-6}$ rad behind it. All these crossings have almost the same $J$, so the pair is left over. All other integers stay on their pieces, and $\varepsilon_J$ covers the change of $J$ at their ends, because the proved error at the division points is only $4.9 \cdot 10^{-6}$ units.

**Theorem 18 (What a Result Needs).** *Let $\varepsilon$ be a bound of the errors of $K$ at the ends of the eight pieces, let every computed $J$ be off by at most $\varepsilon_J$, and let $P$ be a crossing. If $J(P)$ lies below the following numbers by more than $\varepsilon_J$, then $P$ is the closest crossing.*

- *(1) For every piece whose computed values of $K$ contain an integer between them: the computed $J$ at its cheaper end. If the crossing of the first integer from this end is known by Theorem 17, its $J$ minus its error may take the place of this number. No number is needed if this crossing is $P$.*
- *(2) Every piece begins at its end with the smaller computed $J$. For every piece whose computed $K$ ends at most $\varepsilon$ short of an integer or begins at most $\varepsilon$ past one: the computed $J$ at this end, minus the change that Theorem 16 allows for $\eta = 2\pi\varepsilon$. If the computed values of $K$ at both ends of such a piece, or of a piece with an integer between them, differ by less than $2\varepsilon$, both ends count. For every piece on which $K$ can change by a whole turn while $J$ differs by at most $2\varepsilon_J$ at its ends: the computed $J$ at its cheaper end.*
- *(3) The length $\frac32 L$ plus the smallest $\lvert s_r\rvert$ that a crossing can have (Section 6.3.6). If the first exception of Theorem 22 can apply for values of $K$ with the error $\varepsilon$: also the computed $J(A')$ minus the change that Theorem 16 allows for $\eta = 2\pi\gamma$. If the second one can apply, by the computed $K$ at either of the two positions opposite to the start: also the computed $J(O)$ minus $2\pi\gamma\,(1 + \mu)\,a$.*

*Proof.* Let $Q$ be the closest crossing, suppose that $J(Q) < J(P)$, and first let $Q$ be at most half a revolution away. It lies on one of the eight pieces, on which $K$ and $J$ are monotone. Let $A$ be the end of this piece with the smaller computed $J$, and $B$ the other one. If the exact $J$ is smaller at $B$, the computed values differ by at most $2\varepsilon_J$. Then either (2) applies to this piece because $K$ can change by a whole turn, or $Q$ is the only crossing on it. We may therefore assume that $Q$ belongs to the first integer $k$ that $K$ reaches from $A$. Moreover $J(Q)$ is never below the computed $J$ at $A$ by more than $\varepsilon_J$, because $J$ is monotone. If $k$ is also the first integer by the computed values, $Q$ is $P$ or contradicts (1). If the computed values of the piece do not contain $k$, they begin just past $k$ at $A$ or end just short of it at $B$, by at most $\varepsilon$, and (2) applies to this end. At $A$ this is a contradiction, and at $B$ as well, because $J(Q)$ is at least $J(B)$ minus the change of Theorem 16. If rounding errors have exchanged the order of the values of $K$ at both ends, these differ by less than $2\varepsilon$, and (2) counts both ends. Otherwise the computed values contain an integer $k'$ before $k$, and $k'$ lies between the computed and the exact $K$ at $A$ or is the computed value. If $K$ turns at $A$, it does not take the value $k'$ between the turning points next to $A$. Theorem 17 then never confirms a crossing for $k'$, so (1) contains the computed $J$ at $A$, which is a contradiction. If $K$ passes $A$ without turning, this piece begins at $k'$, or the computed $K$ of the piece on the other side of $A$ is less than $\varepsilon$ short of $k'$ there. The computed values of that piece enclose $k'$ only if rounding has exchanged them, and then they differ by less than $2\varepsilon$. So (2) applies to $A$. If $A$ lies opposite to the start, there is no such piece, but the computed $K$ differs by at most $\varepsilon$ from $k'$ there, and (3) applies. Both are contradictions. If $Q$ is more than one and a half revolutions away, $J(Q)$ is at least the first number in (3). In between Theorem 22 applies, and the other two numbers in (3) bound $J(Q)$ from below, by Theorem 16 in the first case. $\blacksquare$

The engine computes the crossing itself in binary64, whose nearest sheet is the right one because the place is closer to its own sheet than to all others. It accepts the result if the numbers of Theorem 18 allow it, if the step $\hat\delta$ meets the conditions of Theorem 21, with $2 \cdot 10^{-5}$ in place of $3 \cdot 10^{-5}$ in the first one, and if both precisions agree in $J$ and in the direction of $K$. One pair of random lines in 140 fails a condition, and the solver of Section 6.3.8 takes over. The same holds for geodesics along a meridian or the equator or within about $10^{-4}$ degrees of them, and for next crossings of loxodromes within about 0.005 degrees of a parallel, except parallels, because the bound of the error of $K(s_{\min})$ must not exceed 0.05 (`dromic-core/src/geometry/{one_evaluation,ahead}.rs`). For closest crossings of loxodromes between 0.115 and 1 degree from a parallel the share is 12 %, since the errors of $J$ grow with $1/\lvert\cos\alpha_r\rvert$.

For the next crossing the argument is shorter, because no $J$ has to be compared (Theorem 23). A piece counts as empty only if its computed $K$ ends more than $\varepsilon$ short of the next integer. If no integer lies within the error of $K(s_{\min})$, the first integer ahead is then known. If one does, it belongs to a crossing on the same piece, provided that $K$ at both turning points around differs clearly, and binary64 decides on which side this crossing lies. If rounding puts $s_{\min}$ on the wrong side of a turning point, no integer lies between the values of $K$ at both places, and the conclusions are the same. An integer that the computed $K$ reaches and the exact one does not is never confirmed by Theorem 17.

**Theorem 19 (Crossings Close to a Parallel).** *Let $0 < f \le 1/290$ and $0 < u = \lvert\cot\alpha_r\rvert \le 1/500$, let $0 < \sin\alpha_0 < 1$, and let the loxodrome start on the northern hemisphere or on the equator. Let $V$ be the northern vertex next to the start of the geodesic. We look at the two half revolutions that begin at $V$ and measure on each of them the arc $y$ and the longitude $\Lambda \ge 0$ from $V$. Let $\varsigma = 1$ on the one along which the loxodrome climbs, and $\varsigma = -1$ on the other one. By Eq. (51r) the crossings on both of them are the solutions of*

$$
G(y) = \mathrm{fall}(y) + \varsigma\,u\,\Lambda(y) = T, \qquad \frac{dG}{dy} = \frac{w\,N}{D}, \qquad N = c_0\sin y + \varsigma\,u\sin\alpha_0, \quad D = \cos^2\beta .
\tag{51w}
$$

*The number $T$ falls by $2\pi u$ from one turn of the loxodrome to the next one in the direction in which it climbs. One revolution of the geodesic farther it differs by $2\pi\gamma u$ with $\gamma$ from Theorem 12.*

*(a) For $0 < T < G(\pi)$ there is exactly one solution, and $N > 0$ there. Let $N_0 > 0$ and $D_0$ be the values at a place $y_0$. If $h = 2\,\lvert G(y_0) - T\rvert\,D_0/((1 - f)\,N_0)$ satisfies $4c_0 h \le N_0$, the solution lies within $h$ of $y_0$.*

*(b) Among all crossings on one half revolution in one direction of the loxodrome, the first one that the loxodrome reaches has the smallest $\lvert s_r\rvert + \lvert s_g\rvert$ and also the smallest $\lvert s_r\rvert - \lvert s_g\rvert$.*

*(c) Let the geodesic reach the parallel of the loxodrome's start, let $20u < 0.9\,c_0 + \sin\beta_{r,0}$, and let both half revolutions be moved by whole revolutions such that the geodesic meets this parallel there at most half a revolution away from its start. The first crossings of (b) in both directions are four candidates. For each of them let either $T < -0.52\,u^2/c_0 - 2\pi\gamma u$, and then it does not exist, or $T > 2\pi\gamma u$, and let the condition of (a) hold at its place $P$ with $2\pi\gamma u$ instead of $\lvert G(y_0) - T\rvert$. Then every crossing $Q$ satisfies $J(Q) \ge L$, or for one of the candidates $P$ either $J(Q) \ge J(P)$ or $J(Q)$ is at least*

$$
L - \lvert s_g(P)\rvert + \max\bigl(\lvert s_r(P)\rvert - 2\pi\gamma a,\,0\bigr) - 2.01\,a h .
\tag{51x}
$$

*(d) Let the geodesic not pass above this parallel, and let $u \le 0.57\,c_0$. Let $T \ge 0$ be the isometric latitude by which the loxodrome passes below $V$ when it meets the longitude of $V$ for the first time at or below it, let $0 < T < \min(2\pi u - 0.52\,u^2/c_0 - 2\pi\gamma u,\ \psi_V)$, and let $P$ be the crossing with this $T$ and $\varsigma = 1$ at the arc $y$. It is the closest crossing if*

$$
2\,\lvert s_g(P)\rvert \le L - 2\pi\gamma a - 1.06\cdot 2\pi f a\cos^2\beta \qquad\text{and}\qquad 2\,\lvert s_g(P)\rvert \le 2L - a\Bigl(2y + \frac{T}{u}\Bigr) .
\tag{51y}
$$

*Proof.* We use $1/\lvert\sin\alpha_r\rvert \le 1 + 2 \times 10^{-6}$ without further mention. The proof of Theorem 15 needs $u \le c_0/10$ only for the number in part (d), and for $u \le 0.57\,c_0$ it gives $0.52\,u^2/c_0$. (a) If $\varsigma = 1$, $G$ rises on the whole half revolution. Otherwise it falls from 0, rises where $N > 0$, and falls again next to the southern vertex, which gives the first statement. For the second one, $N$ changes by at most $c_0 h \le N_0/4$ within $h$, and $\cos\beta$ by at most as much. Since $N_0 \le \sqrt{1 + u^2}\,\sqrt{D_0}$, this gives $D \le 1.57\,D_0$. The derivatives of $N$ and $D$ have the same sign on the half revolution, so $N$ is smaller than $N_0$ only where $D$ is smaller than $D_0$ and the other way around. Hence $N/D \ge \frac12 N_0/D_0$ in all cases, and $G$ takes the value $T$ within $h$.

(b) Let $Q$ be a later crossing than $P$, and let $\ell$ be the length of the loxodrome from $P$ to $Q$. The geodesic between them is a shortest path, as shown for Theorem 14. Hence $\bigl\lvert\lvert s_g(P)\rvert - \lvert s_g(Q)\rvert\bigr\rvert \le d(P, Q) \le \ell = \lvert s_r(Q)\rvert - \lvert s_r(P)\rvert$.

(c) The condition for $u$ keeps the numbers $T$ of all turns in question below $G(\pi)$. Every crossing $Q$ lies on one of the two half revolutions, or $j$ revolutions farther. For $j = 0$ part (b) names a candidate with $J(P) \le J(Q)$. For $\lvert j\rvert \ge 2$ the geodesic is at least one revolution long. For $j = \pm1$ let $Q'$ be the place with the same latitude on the half revolution itself, so that $\lvert s_g(Q)\rvert \ge L - \lvert s_g(Q')\rvert$. It is a crossing with a loxodrome that we have turned about the axis by $2\pi\gamma$. By (b) $\lvert s_r\rvert - \lvert s_g\rvert$ is smallest for the first crossing $P'$ with the turned loxodrome. Let $A$ be the place on the parallel. The loxodrome covers a longitude between 0 and $2\pi$ from its start to $A$, and it is the same turn for $P$ and $P'$ unless the turned start passes $A$. If it is, $P'$ is the solution for $T \pm 2\pi\gamma u$, which exists if and only if $P$ does, by Theorem 15(d). It is at most $h$ away from $P$. On the way there $G$ changes by $2\pi\gamma u$ in one direction, and $\lvert d\,\mathrm{fall}\rvert \le \lvert dG\rvert + u\,\lvert d\Lambda\rvert$. For such a change of the isometric latitude the loxodrome needs the length $r\,\lvert d\,\mathrm{fall}\rvert/(u\,\lvert\sin\alpha_r\rvert)$ with the radius $r \le a$ of the parallel, and $r\,\lvert d\Lambda\rvert \le a\,\lvert dy\rvert$ along the geodesic. The lengths of the loxodrome up to $P$ and $P'$ therefore differ by at most $2\pi\gamma a + 1.01\,ah$, and those of the geodesic by at most $ah$. This gives (51x).

If the turned start passes $A$, let $P$ be the candidate of this turn. The numbers $G(A)$ and $T$ differ by at most $2\pi\gamma u$, so $T$ is not below $-0.52\,u^2/c_0 - 2\pi\gamma u$ and $P$ exists. By (a) $A$ is at most $h$ away from $P$. The loxodrome has the length 0 at $A$, so the same estimate shows that the number (51x) for $P$ is at most $L - \lvert s_g(A)\rvert$. The turned loxodrome reaches the crossing of this turn in its other direction, where the estimate gives (51x) as before. In the direction of $P$ its first crossing $P'$ is now at least $1 - \gamma$ turns away from $A$, which means $\lvert G(P') - G(A)\rvert \ge 2\pi u\,(1 - \gamma)$. The longitudes of $A$ and $P'$ from $V$ lie between 0 and $\Lambda(\pi) = \pi\,(1 - \gamma)$. Their difference $\Delta\Lambda$ therefore satisfies $u\,\lvert\Delta\Lambda\rvert \le \pi u\,(1 - \gamma) \le \lvert\mathrm{fall}(P') - \mathrm{fall}(A)\rvert$. Hence the loxodrome that leads directly from $A$ to $P'$ is at least as steep as the given one. Between these two latitudes it is not longer, and the geodesic between $A$ and $P'$ is a shortest path, as in (b), and not longer either. This gives $\lvert s_g(P')\rvert - \lvert s_g(A)\rvert \le \lvert s_r(P')\rvert$. The value $L - \lvert s_g(P')\rvert + \lvert s_r(P')\rvert$ is thus at least $L - \lvert s_g(A)\rvert$, and at least the number (51x) for $P$.

(d) The loxodrome descends, and it reaches its crossings in the order of their values of $\mathrm{fall}$. On the turn before, the number $T - 2\pi u$ is too small for a crossing around $V$ and also one revolution farther. By Theorem 15(b) $P$ is therefore the first crossing around $V$. By (51y) it is at most half a revolution away, and Theorem 14 covers all crossings that the loxodrome reaches later. Let $Q$ be an earlier one, $j \ne 0$ revolutions farther, let $Q'$ be the place with the same latitude around $V$, and let $\Lambda_P$ and $\Lambda_{Q'}$ be the longitudes from $V$, counted positive on the side of $P$. For $j = \pm1$ the right side of Eq. (51w) is at least $T - 2\pi\gamma u$ at $Q'$. Therefore

$$
0 \le \mathrm{fall}(P) - \mathrm{fall}(Q') \le u\,(2\pi\gamma - \Lambda_P + \Lambda_{Q'}) .
\tag{51z}
$$

We have $\Lambda_{Q'} \le \Lambda_P$, because $\mathrm{fall}$ grows from $V$ on. So the loxodrome saves at most $2\pi\gamma$ of longitude on the way to $Q$, and the longitudes of $P$ and $Q'$ differ by at most $2\pi\gamma \le 2\pi f\sin\alpha_0$. Along the geodesic $d\Lambda/dy = w\sin\alpha_0/D$ with $w \ge 1 - f$. Because of $T < \psi_V$ the place $P$ lies on the northern hemisphere, so $D$ is largest at $P$ on this way. The arc between $P$ and $Q'$ is therefore at most $1.004 \cdot 2\pi f\cos^2\beta$. With $\lvert s_g(Q)\rvert \ge L - \lvert s_g(Q')\rvert$ the first condition of (51y) gives $J(Q) \ge J(P)$. For $\lvert j\rvert \ge 2$ we have $\lvert s_g(Q)\rvert \ge 2L - \lvert s_g(Q')\rvert$. Because of $\mathrm{fall}(Q') \le \mathrm{fall}(P) \le T$ the place $Q'$ is at most $2y$ of arc away from $P$, and the loxodrome saves at most $T/u$ of longitude, which gives the second condition. $\blacksquare$

The kernel computes the four numbers $T$ in binary32, one place for each of them from Eq. (51s), and the numbers $h$ for the distance from the equation and for $2\pi\gamma u$. For a loxodrome that starts north of the geodesic, binary64 counts the turns up to $V$. All conditions contain the rounding errors of the table. The crossing in binary64 is the one that is meant if $T > 0$ and if the evaluation shows $N > 0$. For a parallel $u = 0$, and (b) and (c) hold with $h = 0$. The solver of Section 6.3.8 gets 0.2 % of the random pairs whose geodesic reaches the parallel and 1.0 to 1.3 % of the others, or 2 % if the loxodrome makes fewer than $10^3$ turns for each radian of latitude. These shares do not grow up to $10^9$ turns.

**Theorem 20 (Segments of a Geodesic and a Loxodrome).** *Let $0 < f \le 1/290$, let the segment of the geodesic be shorter than half a revolution, and let $E$ be the function (51o) for the turn of the loxodrome whose segment has common longitudes with it. Let $N = \sin\alpha_0\cos\alpha_r - \cos\alpha_0\sin\alpha_r\cos\sigma$, which has the sign of $dE/d\sigma$. Let $N_1$ and $N_2$ be its values at both ends of the segment, and $N_0$ the one on the equator if the segment crosses it.*

*(a) If these numbers have the same sign, $E$ is strictly monotone on the segment, which has at most one common point with the loxodrome. If $E = 0$ at a place at most $10^{-3}$ rad beyond an end, if $N$ has the same sign there, and if $\lvert N\rvert \ge 10^{-6}$ at this end, there is no common point.*

*(b) Let $E$ have the sign $\varsigma$ at both ends, and let $\varsigma N$ nowhere change from negative to positive values along the segment. Then there is no common point.*

*(c) Let $E$ have the sign $\varsigma$ at both ends, and let $\varsigma N$ change once from negative to positive values. Let $\sigma_0$ be a place on the revolution around the segment, let $E$, its derivatives, and $\beta$ belong to this place, and let $\varkappa = \varsigma E'' > 0$. If*

$$
\lvert E'\rvert \le 0.06\,\varkappa\cos\beta\,\min(1, \varkappa\cos^2\beta) \qquad\text{and}\qquad \varsigma E > \frac{E'^2}{\varkappa},
\tag{51aa}
$$

*there is no common point.*

*Proof.* $N$ is a constant minus a multiple of $\cos\sigma$. Its extreme values lie on the equator, and in between it is monotone. Two or three values therefore show all changes of its sign. This gives the first statement of (a). For the second one we suppose that there is a common point as well. Between two zeros of $E$ at which $N$ has the same sign, $N$ changes its sign at least twice, and this happens beyond the end. An extreme value of the other sign then lies on the equator at most $10^{-3}$ rad from the end. It differs from the value at the end by at most $\frac12 \cdot 10^{-6}$, which is a contradiction. For (b), $\varsigma E$ would be at most 0 at a common point. It would have its smallest value between the ends, where $\varsigma N$ changes from negative to positive values.

For (c), $d\alpha_g/d\sigma = \tan\beta\sin\alpha_g$ and $d\beta/d\sigma = \cos\alpha_g$ give on the sphere

$$
E' = \frac{\sin(\alpha_g - \alpha_r)}{\cos\beta}, \qquad
E'' = \frac{\sin\beta\,\sin(2\alpha_g - \alpha_r)}{\cos^2\beta}, \qquad
E''' = \frac{2\sin^2\beta\,\sin(3\alpha_g - \alpha_r) + \cos^2\beta\cos\alpha_g\sin(2\alpha_g - \alpha_r)}{\cos^3\beta},
\tag{51ab}
$$

and hence $\lvert E'''\rvert \le (1 + \sin^2\beta)/\cos^3\beta$. On the ellipsoid $E'$ has the additional factor $w$. Its derivatives add at most $1.02\,e^2\,(1 + 2\sin^2\beta)/\cos\beta$, so that $\lvert E'''\rvert \le 2/\cos^3\beta$ in both cases. For $\lvert\sigma - \sigma_0\rvert \le 2\lvert E'\rvert/\varkappa \le 0.12\cos\beta(\sigma_0)$ the cosine of the latitude is at least $0.88\cos\beta(\sigma_0)$. The second derivative changes there by at most $0.24\,\varkappa/0.88^3 < \frac12\varkappa$, and $\varsigma E$ has its smallest value within this distance, which is at least $\varsigma E(\sigma_0) - E'(\sigma_0)^2/\varkappa > 0$. A sine wave changes from negative to positive values only once in a revolution. This is therefore the smallest value between the ends as well. $\blacksquare$

**Segments.** Four stages follow each other, and each of them passes on only the pairs that it cannot decide. (1) Segments with separate longitudes have no crossing. (2) The test of Section 6.2 excludes most of the other pairs that do not cross, in binary32. (3) $E$ and its rate at both ends of the geodesic give a place in binary32, which is the crossing if $E$ changes its sign and the place with the smallest $\lvert E\rvert$ otherwise. (4) The geodesic through the two points comes from one evaluation in binary64 of Section 5.4, whose starting value is known from stage 3. One evaluation at the place gives $E$ with its derivatives, Theorem 11 gives the crossing, and Theorem 20 decides. Of all numbers in binary32 only the signs of $E$ at both ends count, and for these the margin of two rhumb segments in Section 6.2 is valid. A crossing within the tolerance of an end, and an end that both segments share, go to the solver of Section 6.3.8. So do segments that end within 0.1 degrees of a pole, cover 179 degrees of longitude or more, or have common longitudes and latitudes more than 150 degrees apart, because binary32 loses the isometric latitudes there (`dromic-core/src/geometry/{segment_pairs,segment_filter,segment_guess,segment_lines,mixed_segments}.rs`).

**Accepted steps.** Theorem 11 needs a circle in which $E$ is almost linear. The engine does not look for its radius. Conditions on the Taylor coefficients of $E$ take its place, and they hold for every crossing that the engine returns from one evaluation. If they fail, the evaluation is repeated once from its result, and then the pair is left over.

**Theorem 21 (Accepted Steps).** *Let $0 < f \le 1/290$, let $e_0, e_1, \dots$ be the Taylor coefficients of the function (51o) at $\sigma_0$, and let $\beta$ be the reduced latitude of this place. Let $X = -e_0/e_1$ be Newton's step, $\hat\delta$ the quotient of Theorem 11, and $\xi = \lvert e_2X/e_1\rvert + \lvert e_3X^2/e_1\rvert$. If*

$$
\lvert\hat\delta\rvert \le 3 \cdot 10^{-5}\cos\beta, \qquad
\xi \le 10^{-2}, \qquad
\xi\,\lvert\hat\delta\rvert \le 6 \cdot 10^{-10}\cos\beta, \qquad
\lvert e_1\rvert\cos\beta \ge 10^{-9},
\tag{51ac}
$$

*then $E$ has exactly one zero $\sigma_0 + \delta$ with $\lvert\delta\rvert \le 2\lvert X\rvert$, and $\lvert e_1\rvert\,\lvert\hat\delta - \delta\rvert \le 2 \cdot 10^{-18}$.*

*Proof.* Let $D = \cos^2\beta$. With the notation in the proof of Theorem 17, $E'/w$ is a sum of $\operatorname{Im}\cot\zeta$ and $\operatorname{Re}\csc\zeta$ with the factors $\pm\cos\alpha_r$ and $\pm\sin\alpha_r$. The Taylor coefficients of order $j \ge 0$ of both functions are at most $D^{-(j+1)/2}$. For $\lvert t\rvert \le \sqrt D$ the function $D$ changes by at most $\sinh1\cosh1 < 1.82$ and $w$ therefore by less than $0.018$, so the coefficient of order $i \ge 1$ of $w$ is at most $0.018\,D^{-i/2}$ by Cauchy's estimate. The product gives

$$
\lvert e_j\rvert\,D^{j/2} \le \frac{\sqrt2\,(1 + 0.018\,(j - 1))}{j} \qquad (j \ge 2),
\tag{51ad}
$$

which is at most $0.72$, $0.49$, and $0.373$ for $j = 2$, $3$, and $j \ge 4$.

By Eq. (48h) $\hat\delta = X\,(1 + P)/(1 + 2P + Q)$ with $P = e_2X/e_1$ and $Q = e_3X^2/e_1$. Because of $\lvert P\rvert + \lvert Q\rvert = \xi \le 10^{-2}$ we have $\lvert X\rvert \le 1.011\,\lvert\hat\delta\rvert \le 3.04 \cdot 10^{-5}\sqrt D$. We write $E(\sigma_0 + t) = e_1\,(t - X + h(t))$. For $\lvert t\rvert \le 2\lvert X\rvert$

$$
\lvert h(t)\rvert \le 4\lvert PX\rvert + 8\lvert QX\rvert + \frac{0.374}{\lvert e_1\rvert}\Bigl(\frac{2\lvert X\rvert}{\sqrt D}\Bigr)^4 \le 0.081\,\lvert X\rvert .
$$

By Rouché's theorem there is exactly one zero $\delta$ in this circle. It satisfies $\lvert\delta - X\rvert = \lvert h(\delta)\rvert \le 0.081\,\lvert X\rvert$, and with this bound of $\lvert\delta\rvert$ the same estimate gives $\lvert\delta - X\rvert \le 0.013\,\lvert X\rvert$. Hence $\lvert\delta\rvert \le 1.025\,\lvert\hat\delta\rvert \le 3.08 \cdot 10^{-5}\sqrt D$. Now let $p = e_2\delta/e_1$, $q = e_3\delta^2/e_1$, let $r$ be the sum of the terms $e_j\delta^{j-1}/e_1$ with $j \ge 4$, and let $Z = p + q + r$. Then $X = \delta\,(1 + Z)$, and we obtain

$$
\hat\delta - \delta = \delta\,\frac{r + pZ^2 - qZ\,(2 + Z)}{1 + 2p\,(1 + Z) + q\,(1 + Z)^2} .
\tag{51ae}
$$

The last condition gives $\lvert r\rvert \le 1.1 \cdot 10^{-5}$, and $\lvert p\rvert + \lvert q\rvert \le 1.027\,\xi$, so $\lvert Z\rvert \le 0.0103$. With the third condition $\lvert\delta Z\rvert \le (1.053 \cdot 6 \cdot 10^{-10} + 3.4 \cdot 10^{-10})\sqrt D \le 9.8 \cdot 10^{-10}\sqrt D$. By Eq. (51ad) the three terms of the numerator, multiplied by $e_1\delta$, are therefore at most $3.4 \cdot 10^{-19}$, $7.0 \cdot 10^{-19}$, and $9.2 \cdot 10^{-19}$. The denominator is $1 + 2P + Q \ge 0.98$. $\blacksquare$

$E$ is the distance from the loxodrome on the Mercator map, whose unit is the radius of the parallel. In exact arithmetic the computed place is therefore closer than $1.3 \cdot 10^{-11}$ m to the loxodrome. Its distance from the crossing along the geodesic is at most this number divided by the sine of the angle between both curves. The program shortens the ellipsoidal series to polynomials of the degree 4 or 5 in $\sin^2\beta$, which moves a point of the geodesic by less than $10^{-10}$ m within half a revolution on WGS84. The second condition has a reason of its own. If $E$ has no zero nearby because the curves almost touch, there can be a place with $P = -1$, at which $\hat\delta = 0$ (`dromic-core/src/geometry/evaluation.rs`).

**The same crossing.** Binary32 confirms a crossing $P$ with Theorem 17(b), and binary64 yields a crossing $P'$ of the same sheet. A repeated evaluation counts only if it uses the same sheet as the first one. The engine returns $P'$ only if $K$ has the same direction at both, and this is sufficient for $P = P'$. Otherwise $K$ would turn twice between them. Let $2h$ be the distance between these turning points. If $h < 0.1$, they lie around the equator, and $K$ takes the value of the sheet between them as well. A comparison of the integrals of its rate shows that $P$ is at most $1.05\,h$ away from one of them, and that $\lvert H'\rvert\sqrt D \le 1.7\,uh^2$ at $P$ with $u = \lvert\tan\alpha_r\rvert$. In the kernel $\eta \ge 2.1 \cdot 10^{-5}\,(1 + u)$, so the condition of Theorem 17(b) gives at least $0.0046\,(1 + u)$ for the same number. Therefore $h \ge 0.052$, and the same integrals show that $P$ and $P'$ are at least $2.9\,h > 0.15$ rad apart. The error of the first place, however, is less than $0.08$ rad, and the evaluation is repeated only after a step of at most $0.05$ rad. For the crossing in Theorem 23(b) the same integrals and the distances between the computed values give at least $0.06$ rad between the given place and another crossing of this kind, which is more than one step. Close to a parallel each half revolution from $V$ contains one crossing (Theorem 19), and $K$ has different directions at both of them (`dromic-core/src/geometry/one_evaluation.rs`).

**The two exceptions.** Theorem 12 needs a bound of $\lvert dJ/dK\rvert$, which the kernel does not compute. The next theorem says instead which values of $K$ belong to a closest crossing beyond half a revolution.

**Theorem 22 (Exceptions).** *Let $0 < f \le 1/290$, and let the closest crossing $Q$ be between $L/2$ and $\frac32 L$ away from the start. Then one of two exceptions applies.*

- *(1) $K$ turns at a place $A$ of the revolution around the start, at most $\gamma$ before it reaches an integer. Let $A'$ lie one revolution after $A$ if $K$ has a minimum there, and one revolution before $A$ if it has a maximum. Between $A'$ and $Q$, $K$ is monotone and changes by less than $\gamma$.*
- *(2) Let $O$ be the place half a revolution after the start, let $r$ be the value of $\lvert\cos\alpha_g/\cos\alpha_r\rvert$ there, and let $\mu = \max\bigl(1,\,0.55\,(1 + r) + 0.0016\,\lvert\tan\alpha_r\rvert\bigr)$. Then*

$$
-\gamma\,(1 + \mu) \le K(O) - k' \le \gamma\,\mu
\tag{51af}
$$

*for an integer $k'$, and $J(Q) \ge J(O) - 2\pi\gamma\,(1 + \mu)\,a$.*

*Proof.* We measure lengths in units of $a$ and write $t = \lvert\tan\alpha_r\rvert$, $S = \lvert\sin\alpha_r\rvert$, $c = \cos\beta$, $c_* = \sin\alpha_0/S$, and $x = c_*/c$. Let $r = \lvert\cos\alpha_g/\cos\alpha_r\rvert$ now be a function of the place, and let $v$ be the rate at which $2\pi K$ changes along the geodesic. With $\sin\alpha_g = Sx$ we obtain

$$
r^2 = 1 + t^2\,(1 - x^2), \qquad v = \frac Sc\,\lvert x \pm r\rvert, \qquad \Bigl\lvert\frac{d\lvert s_r\rvert}{ds_g}\Bigr\rvert = r .
\tag{51ag}
$$

Where $r \ge 1$ we have $x \le 1$ and $(r - 1)/(r - x) = t^2(1 + x)/(t^2(1 + x) + 1 + r) \le S^2$, so that $\max(r - 1, 0) \le S c\,v \le v$. If we move away from the start, $J$ thus falls by at most as much as $2\pi K$ changes. By Eq. (51p) $\gamma \le f\sin\alpha_0$. On an arc $y \le \pi$ on which $K$ is monotone, $2\pi K$ changes by at least $(1 - f)\sin\alpha_0\,y^3/27.2$. With $p = t\cos\alpha_0$ this follows from the bound in the proof of Theorem 16 if $p \ge \sin\alpha_0$, and otherwise from $\int(\sin\alpha_0 \mp p\cos\sigma)\,d\sigma \ge 2\sin\alpha_0\,(h - \sin h)$ with $h = y/2$. An arc on which $K$ changes by only $\gamma$ in one direction is therefore shorter than $0.85$.

Let $Q$ lie on the sheet $k$ beyond $O$ in the direction of the geodesic. On the other side of the start the mirror image, with $-K$ in place of $K$, gives $-\gamma\mu \le K(O^\circ) - k'' \le \gamma\,(1 + \mu)$ for the place $O^\circ$ half a revolution before the start and an integer $k''$. Because of $K(O) = K(O^\circ) + 1 - \gamma$ and $J(O) = J(O^\circ)$ this is (51af) again. Let $Q^\circ$ be the place one revolution before $Q$, so that $K(Q^\circ) = k - 1 + \gamma$. We follow the geodesic from $Q^\circ$ in the direction in which $K$ decreases. Suppose that $K$ turns at a place $A$ before it reaches $k - 1$. Between $Q^\circ$ and $A$ it then changes by less than $\gamma$, and it does the same one revolution later, between $Q$ and $A'$. If $A$ belongs to the revolution around the start, this is (1). Otherwise one end of this revolution lies between $Q^\circ$ and $A$, and $K$ exceeds $k - 1$ there by less than $\gamma$. If this end is $O$, (51af) holds. The geodesic up to $Q$ is then longer than up to $O$ by almost one revolution, whereas both lengths of the loxodrome differ by less than 1, so $J(Q) > J(O)$. If it is the other end, $K(O)$ is larger by $1 - \gamma$ and lies between $k - \gamma$ and $k$. Then (51af) holds as well, $O$ lies between $Q$ and $A'$, and $J(Q) \ge J(O) - 2\pi\gamma$.

Now suppose that $K$ reaches $k - 1$ at $P$. Let $\tilde P$ be the place one revolution after $P$, so that $K(\tilde P) = k - \gamma$. If $O$ lies between $\tilde P$ and $Q$, the claim is clear. Otherwise both lie beyond $O$, at the distances $x_P$ and $x_Q$. Since $\lvert s_g(P)\rvert = \lvert L/2 - x_P\rvert$, $J(Q) \le J(P)$ reads $x_Q + \min(x_P, L - x_P) \le \lvert s_r(\tilde P)\rvert - \lvert s_r(Q)\rvert \le \int r\,ds_g$ with the integral over the way between $\tilde P$ and $Q$. This way is shorter than $0.85$, and the integral exceeds its length by at most $2\pi\gamma$, so the minimum is $x_P$. Let $N$ be the nearer one of both places, at the distance $m$ from $O$. Then $2m \le \int (r - 1)\,ds_g$.

For $S = 0$ we have $r \le 1$, so $m = 0$, and (51af) holds. For $S > 0$ we show that there is a number $c_+ \ge c_*$ with $\max(r - 1, 0) \le c_+v/S$ between $\tilde P$ and $Q$ and with $c^2 \ge 0.96\,c_+^2$ between $O$ and $N$. The first part implies $Sm \le \pi\gamma c_+ \le \pi f c_+\sin\alpha_0$. For each radian of the arc $c^2$ changes by at most $2c\,\lvert\sin\beta\cos\alpha_g\rvert \le 1$, so it changes by at most $0.011\,c_*c_+$ between $O$ and $N$, and $c^2 \ge 0.971\,c_+^2$ at $N$ is sufficient. Suppose first that $K$ grows with the longitude. Then $v = (S/c)(x \pm r)$, and the minus sign needs $r < x$ and hence $r < 1$. Let $c_+$ be the largest value of $c$ between $\tilde P$ and $Q$, at a place $Z$, where $r \ge 1$. Then $r - 1 \le r + x$ is the first part. Between $N$ and $Z$ the integral of $1 \pm r/x = vc^2/\sin\alpha_0$ is at most $2\pi f c_+^2$. If only the plus sign occurs, the arc is at most $0.02175\,c_+^2$. Otherwise the vertex lies between $N$ and $Z$. The quotient $r/x$ is proportional to the sine of the arc from there, at most 1 up to $N$, and at least 1 at $Z$. So $N$ is closer to the vertex than $Z$, whose arc $\chi_Z$ satisfies $\frac32\chi_Z \le \chi_Z + \tan(\chi_Z/2) \le 0.02175\,c_+^2$. In both cases $c^2 \ge 0.971\,c_+^2$ at $N$.

Now suppose that $K$ falls while the longitude grows. Then $v = (S/c)(r - x)$ with $r > 1 > x$ on the whole way. For $r \le 1 + x$ the product $(1 - x)(1 + x - r) \ge 0$ gives $r - 1 \le x\,(r - x) = c_*v/S$. If this holds everywhere, we take $c_+ = c_*$. Otherwise let $c_+$ be the largest value of $c$ on the way, at a place $Z$, where $r > 1 + x$ because $r - x$ grows with $c$. Then $r - 1 \le r - x \le c_+v/S$ for $r > 1 + x$. With $c\,\lvert\sin\beta\rvert \le \frac12$ and $\lvert\cos\alpha_g\rvert = r/\sqrt{1 + t^2}$ we obtain

$$
2\pi f\sin\alpha_0 \ge \int_N^Z v\,ds_g \ge 2\,(1 - f)\,S\sqrt{1 + t^2}\int \Bigl(1 - \frac xr\Bigr)\,dc, \qquad \frac xr = \frac{c_*}{\sqrt{(1 + t^2)\,c^2 - t^2c_*^2}} .
\tag{51ah}
$$

As a function of $c$, $1 - x/r$ is concave, vanishes for $c = c_*$, and exceeds $\frac12$ at $Z$, so its mean is at least $\frac14$, and $c$ grows by at most $0.0436\,c_*/\sqrt{1 + t^2}$ from $N$ to $Z$. At $Z$ the inequality $r > 1 + x$ means $(1 + t^2)(1 - x^2) > 1 + 2x$, hence $c_*/\sqrt{1 + t^2} = c_+x/\sqrt{1 + t^2} < 0.327\,c_+$ and $c \ge 0.9857\,c_+$ at $N$.

Between $O$ and $N$ we have $v \le (Src + \sin\alpha_0)/c^2$. On this way $c$ changes by less than 0.6 %, and the product $Src = t\cos\alpha_0\,\lvert\cos\sigma\rvert$ by at most $t\,\lvert\sin\beta\rvert \le 0.511\,t/c_+$ for each radian. With $Sm \le \pi\gamma c_+$, and once with $Sm \le \pi f c_+\sin\alpha_0$, the integral of $v$ over this way is at most $\pi\gamma\,(1.03\,r(O) + 1.042 + 0.0029\sqrt{1 + t^2}) \le 2\pi\gamma\mu$. Since $K(N)$ is $k - \gamma$ or $k$, this is (51af). On the whole way from $O$ to $Q$ the integral is at most $2\pi\gamma\,(1 + \mu)$, which bounds the fall of $J$. $\blacksquare$

**Theorem 23 (Choice of the Next Crossing).** *We extend the third piece of Theorem 13 up to the next turning point of $K$, and the first one without end if $K$ never turns. Let $K$ grow on the first piece, and otherwise replace $K$ by $-K$. Let $\varepsilon$ be a bound of the errors of the computed values of $K$ at the turning points, and $\varepsilon_0 > \varepsilon$ with $4\varepsilon_0 < 1$ one for $K(s_{\min})$.*

*(a) Let the computed $K(s_{\min})$ differ by more than $\varepsilon_0$ from all integers, and let $n$ be the next larger one. If $K$ takes the value $n$ on the first piece, this is the next crossing. Now let the computed $K$ end below $n - \varepsilon$ on this piece. If $K$ takes the value $n - 1$ on the second piece, this is the next crossing. Finally, let the computed $K$ also end above $n - 1 + \varepsilon$ on the second piece. If $K$ takes the value $n$ on the third piece, this is the next crossing.*

*(b) Let the computed $K(s_{\min})$ differ by at most $\varepsilon_0$ from the integer $n_0$, and by at least $2\varepsilon_0$ from the computed values at the two turning points next to $s_{\min}$. Then $K$ takes the value $n_0$ exactly once between these points. If this crossing lies at $s_{\min}$ or after it, it is the next one. If it lies before $s_{\min}$, (a) holds with $n = n_0 + 1$.*

*Proof.* (a) The exact $K(s_{\min})$ lies between $n - 1$ and $n$, so $n$ is the only integer that $K$ can reach first on the first piece. If the computed value at its end is below $n - \varepsilon$, the exact one is below $n$, and the piece contains no crossing. On the second piece $K$ falls from a value between $n - 1$ and $n$, so $n - 1$ comes first. If the exact value at its end is above $n - 1$, this piece contains no crossing either, and the third one is like the first one. (b) The exact $K$ grows from the turning point before $s_{\min}$ up to the one after it. Errors of $\varepsilon$ and $\varepsilon_0 > \varepsilon$ cannot exchange values that differ by $2\varepsilon_0$, so the computed values at both points are at most $n_0 - \varepsilon_0$ and at least $n_0 + \varepsilon_0$. The exact ones are therefore below and above $n_0$. If the crossing lies before $s_{\min}$, the exact $K(s_{\min})$ lies between $n_0$ and $n_0 + 2\varepsilon_0$. The rest is the proof of (a). $\blacksquare$

The script `paper/theorem_tests.py` compares both sides of Theorems 17 and 20 to 22 for random lines, and it takes the decisions of Theorems 18, 19, and 23 with artificial errors of $K$ and $J$.

**Same bits everywhere.** All functions in binary32 consist of operations that IEEE 754 rounds correctly, so the choice of the crossing and its digits do not depend on the instruction set, on the division into blocks, and on the number of threads.

### 6.4 Prolate-Spheroid Sagitta Theorem and Schur's Bow Lemma

To accelerate polyline nearest-leg queries (`geodesic_nearest_on_path`, `rhumb_nearest_on_path`) and indexed spatial searches (`RhumbPointTable`) with **provably zero false pruning**, `dromic` bounds surface distances strictly from below in 3-D ECEF space.

**Theorem (Prolate-Spheroid Sagitta Lower Bound).** *Let $\gamma$ be any rectifiable surface curve of arc length $L$ connecting 3-D ECEF endpoints $\mathbf{a}, \mathbf{b} \in \mathbb{R}^3$ with Euclidean chord length $c = \lVert \mathbf{b} - \mathbf{a} \rVert_2 \le L$. Because Euclidean distance never exceeds arc length, every point $\mathbf{p} \in \gamma$ satisfies:*

$$
\lVert \mathbf{p} - \mathbf{a} \rVert_2 + \lVert \mathbf{p} - \mathbf{b} \rVert_2 \le L
\tag{52}
$$

*Consequently, $\gamma$ lies entirely within the closed prolate spheroid of foci $\mathbf{a}, \mathbf{b}$ and semi-minor axis (sagitta bound) $\delta_{\mathrm{sag}}(L, c)$:*

$$
\delta_{\mathrm{sag}}(L, c) = \frac{1}{2}\sqrt{\max(0,\; L^2 - c^2)}
\tag{53}
$$

*Every point $\mathbf{p} \in \gamma$ therefore lies within Euclidean distance $\delta_{\mathrm{sag}}(L, c)$ of the straight 3-D chord segment $\overline{\mathbf{a}\mathbf{b}}$, yielding the exact lower bound for any query point $\mathbf{q} \in \mathbb{R}^3$:*

$$
d_{\mathrm{surf}}(\mathbf{q}, \gamma) \;\ge\; d_{\mathrm{ECEF}}(\mathbf{q}, \gamma) \;\ge\; \max\!\bigl(0,\; d_{\mathrm{ECEF}}(\mathbf{q}, \overline{\mathbf{a}\mathbf{b}}) - \delta_{\mathrm{sag}}(L, c)\bigr)
\tag{54}
$$

**Geodesic Polylines (Schur's Bow Lemma [4]).** On an oblate ellipsoid, every geodesic has spatial curvature bounded above by $\kappa_{\max} = 1 / R_{\min}$ where $R_{\min} = b^2 / a$ ($\approx 6\,335\,439.327\ \mathrm{m}$ on WGS84). By Schur's Bow Lemma, any geodesic leg with chord $c \le 12.5\ \mathrm{Mm}$ obeys:

$$
L \le 2 R_{\min}\arcsin\!\left(\frac{c}{2 R_{\min}}\right)
\tag{55}
$$

giving a closed-form sagitta bound $\delta_{\mathrm{sag}}(L, c)$ without invoking a geodesic inverse solver on pruned legs (legs with $c > 12.5\ \mathrm{Mm}$ conservatively retain $\delta_{\mathrm{sag}} = +\infty$).

**Rhumb Polylines.** Exact leg lengths $L_k$ are evaluated once via `rhumb_leg_lengths`, supplying exact prolate-spheroid sagitta bounds $\delta_{\mathrm{sag}}(L_k, c_k)$ directly with zero false pruning even on spiraling polar loxodromes.

**Point-Set Queries (`RhumbPointTable`).** Spatial queries (`within_radius`, `nearest_k`) prune candidates using the universal Euclidean chord lower bound $\lVert \mathbf{p} - \mathbf{q} \rVert_2 \le d_{\mathrm{geod}}(\mathbf{p}, \mathbf{q}) \le d_{\mathrm{rhumb}}(\mathbf{p}, \mathbf{q})$ before exact refinement.

---

## 7. Software Architecture and Module Mapping

| Mathematical Component | Python / NumPy / Array API (`numpy`-only core) | Optional Numba (`dromic[numba]`) | Optional Rust SIMD (`dromic[rust]` / `dromic-core`) | Verification Script / Gate |
| :--- | :--- | :--- | :--- | :--- |
| Ellipsoid constants & $O(n^6)$ tables | `src/dromic/_constants.py`, `_ellipsoid.py`, `_rhumb_area.py` | `_rhumb_numba.py` (packed 29-`f64`) | `dromic-core/src/constants.rs`, `geodesic/constants.rs`, `rhumb/polygon.rs` | `scripts/derive_coeffs.py --check` |
| Degree-exact trig & `AngDiff` | `src/dromic/_math.py` | `_rhumb_numba.py` | `dromic-core/src/math.rs`, `simd/math.rs` | `scripts/derive_simd_coeffs.py --check` |
| `AuxAngle`, Clenshaw & `DClenshaw` | `src/dromic/_auxlat.py`, `_rhumb_area.py` | `_rhumb_numba.py` (`TILE=128` AVX2) | `dromic-core/src/rhumb/{scalar,batch,polygon}.rs` | `tests/test_auxlat.py` |
| Rhumb inverse, direct, matrices, polygons | `src/dromic/_rhumb_numpy.py`, `_rhumb_scalar.py`, `_rhumb_array_api.py`, `_rhumb_slopes.py`, `_arrays.py`, `_torch.py`, `_rhumb_area.py` | `_rhumb_numba.py`, `dromic/numba.py` | `dromic-core/src/rhumb/{scalar,batch,slopes,matrix,polygon}.rs`, `dromic-core/src/with_slopes.rs` | `tests/test_oracle_scale.py` (1.2M pairs), `tests/test_rhumb_polygon.py`, `tests/test_line_slopes.py`, `tests/test_torch.py`, `paper/array_lines_accuracy.py` |
| Geodesic inverse, direct, lines, polygons | `src/dromic/_geodesic_numpy.py`, `_inverse_samples.py`, `_geodesic_array_api.py`, `_inverse_array_api.py`, `_arrays.py`, `_torch.py`, `_geodesic.py`, `_lines.py` (optional `pyproj.Geod`) | Delegates to active geodesic backend | `dromic-core/src/geodesic/{inverse_samples,scalar,simd,batch,direct_slopes,line,polygon,matrix}.rs`, `dromic-core/src/with_slopes.rs` | `tests/test_rust_geodesic.py` (1.2M pairs), `tests/test_geodesic_numpy_and_array_api.py`, `tests/test_inverse_samples.py`, `tests/test_geodesic_slopes.py`, `tests/test_line_slopes.py`, `tests/test_torch.py`, `paper/inverse_accuracy.py`, `paper/array_accuracy.py`, `paper/array_lines_accuracy.py` |
| Ellipsoidal loxodrome–orthodrome intersections (all 4 modes) | `src/dromic/_rhumb_geodesic_intersect.py`, `_crossing_samples.py`, `_crossing_slopes.py`, `_torch_crossings.py`, `_geodesic.py` | Delegates to active backend | `dromic-core/src/geometry/{rhumb_geodesic,crossing_samples,crossing_slopes,lockstep,one_evaluation,evaluation,guess,ahead,parallels,parallel_guess,mixed_segments,segment_pairs,segment_filter,segment_guess,segment_lines}.rs`, `simd/{single,math32}.rs` | `tests/test_rhumb_geodesic_intersect.py`, `tests/test_crossing_samples.py`, `tests/test_crossing_slopes.py`, `tests/test_torch_crossings.py`, `paper/crossing_slopes_accuracy.py`, `paper/differential_test.py`, `paper/run_experiments.py` (`264,760` cases) |
| Cross-track, intersections of geodesics and of rhumb lines & nearest-on-path | `src/dromic/{_geodesic_lines,_geodesic_crossings,_rhumb_lines,_geodesic_foot,_rhumb_foot}.py`, `_geodesic.py`, `_rhumb_intersect.py`, `_lines.py` | NumPy + active geodesic backend | `dromic-core/src/geometry/{geodesic_lines,geodesic_crossings,rhumb_lines,geodesic_foot,rhumb_foot,intersect,rhumb_rhumb,segment_filter,cross_track,nearest_path}.rs`, `nearest_rhumb.rs` | `tests/test_geometry_samples.py`, `tests/test_geodesic_intersections_within.py`, `paper/two_geodesics.py`, `tests/test_rhumb_lines.py`, `tests/test_rhumb_intersect.py`, `tests/test_v03_moat.py`, `tests/test_v04_moat.py`, `paper/geometry_accuracy.py` |
| `RhumbPointTable` & ECEF prefiltering | `src/dromic/_lines.py` | `_rhumb_numba.py` | `dromic-core/src/table.rs` | `tests/test_routing_lines.py` |
| Zero-dependency GeoArrow / Arrow C Data & Stream interop | `src/dromic/_interop.py` (`from_lonlat`, `to_lonlat`, `to_geoarrow`) | Shared Python interop | Zero-copy `float64` buffer extraction | `tests/test_geoarrow_interop.py`, `tests/test_v04_moat.py` |
| Concurrency & free-threading (`3.14t`/`3.15t`) | `src/dromic/_pool.py` (shared TLS pool, fork-safe) | `numba.prange` (`threshold=2048`) | Rayon (`gil_used = false`, fork-safe under `threads=1`) | `tests/test_rust_backend.py` |

### Execution Notes

- **Zero-Dependency Core & Standalone Rust Crate:** Core `dromic` (`v1.2.0`) requires only `numpy>=2.0` (all rhumb, geodesic, polygon, geodesic–geodesic and loxodrome–orthodrome intersection, and GeoArrow/Arrow C Data & Stream operations execute with zero `pyproj` dependency), while `dromic-core` is a standalone `#![no_std]` + `libm`-compatible Rust crate (`#![deny(unsafe_code)]` outside minimal `simd::arch` intrinsic wrappers).
- **Scalar and Tiny-Batch Fast Paths:** Pure-Python stdlib `math` kernels (`_rhumb_scalar.py`, `_geodesic_numpy.py`, `_rhumb_geodesic_intersect.py`) handle $N = 1$, tiny 1-D batches ($N \le 50$ inverse / $N \le 60$ direct), tiny fan-outs ($K \le 48$), and tiny polylines ($M \le 48$) without NumPy dispatch overhead; `dromic.rust` exposes direct `METH_FASTCALL` scalar entrypoints directly into `dromic-core`.
- **Cache-Tiled NumPy and Threading:** `_rhumb_numpy.py` and `_geodesic_numpy.py` process cache-friendly 16K tiles (with thread-local scratch buffers in `_rhumb_numpy.py`) and dispatch tile-aligned chunks over the shared lazy bounded `ThreadPoolExecutor` (`_pool.py`) with $0\ \mathrm{ULP}$ single- vs. multi-thread parity.
- **Python Array API (2023.12) and Reverse-Mode Autodiff:** Both `_rhumb_array_api.py` and `_geodesic_array_api.py` are 100% functional (zero in-place operations, zero host syncs), using one formula with two geodesics between two points on Earth-like ellipsoids (Section 5.5), and formulas without special cases for rhumb lines and for the direct problems (Section 5.6). Flattenings below $0$ and above $1/290$ use a branchless Cardano/trigonometric `Astroid` + 12-iteration masked Newton with double-`where` safe singular primitives and pre-loop state sanitization. `jax.grad` and `torch.autograd` produce zero `NaN` gradients on all singular inputs.
- **PyTorch (`_torch.py`):** Tensors in main memory share their memory with NumPy arrays, so the active engine computes the results, together with their slopes in closed form if a tensor needs gradients (Section 5.6). Everything else runs through the two modules above, for which `_torch.py` offers the operations of PyTorch under the names of the Array API standard. `dromic` never imports PyTorch itself. Crossings always come from the active engine, and `_torch_crossings.py` adds their derivatives (Section 6.3.10).
- **Atomic Lock-Free Backend Snapshots:** `_lines.py`, `_ellipsoid.py`, and `_geodesic.py` publish immutable `_BackendBundle`, `_LinesBundle`, `_EllipsoidBundle`, and `_GeodesicBundle` snapshots under `_BACKEND_LOCK`, keeping pure-NumPy, Numba, `pyproj`, and Rust hook dispatch thread-safe under free-threaded Python (`Py_GIL_DISABLED`).

---

## References

1. C. F. F. Karney, *"On auxiliary latitudes,"* Survey Review **56**(395), 165–180 (2024), [`doi:10.1080/00396265.2023.2217604`](https://doi.org/10.1080/00396265.2023.2217604), [`arXiv:2212.05818`](https://arxiv.org/abs/2212.05818).
2. C. F. F. Karney, *"The area of rhumb polygons,"* Studia Geophysica et Geodaetica **68**(3–4), 99–120 (2024), [`doi:10.1007/s11200-024-0709-z`](https://doi.org/10.1007/s11200-024-0709-z), [`arXiv:2303.03219`](https://arxiv.org/abs/2303.03219).
3. C. F. F. Karney, *"Algorithms for geodesics,"* Journal of Geodesy **87**(1), 43–55 (2013), [`doi:10.1007/s00190-012-0578-z`](https://doi.org/10.1007/s00190-012-0578-z).
4. A. Schur, *"Über die Schwarzsche Extremaleigenschaft des Kreises unter den Kurven konstanter Krümmung,"* Mathematische Annalen **83**, 143–148 (1921).
5. L. E. Sjöberg, *"Intersections on the sphere and ellipsoid,"* Journal of Geodesy **76**(2), 115–120 (2002), [`doi:10.1007/s00190-001-0230-9`](https://doi.org/10.1007/s00190-001-0230-9).
6. L. E. Sjöberg, *"Geodetic intersection on the ellipsoid,"* Journal of Geodesy **82**(9), 565–567 (2008), [`doi:10.1007/s00190-007-0204-7`](https://doi.org/10.1007/s00190-007-0204-7).
7. L. E. Sjöberg, *"Solutions to the ellipsoidal Clairaut constant and the inverse geodetic problem by numerical integration,"* Journal of Geodetic Science **2**(3), 162–171 (2012), [`doi:10.2478/v10156-011-0037-4`](https://doi.org/10.2478/v10156-011-0037-4).
8. J. Alexander, *"Loxodromes: A rhumb way to go,"* Mathematics Magazine **77**(5), 349–356 (2004), [`doi:10.1080/0025570X.2004.11953279`](https://doi.org/10.1080/0025570X.2004.11953279).
9. J. P. Snyder, *"Map Projections—A Working Manual,"* U.S. Geological Survey Professional Paper 1395, U.S. Government Printing Office, Washington, DC (1987).
10. C. F. F. Karney, *"Geodesic intersections,"* Journal of Surveying Engineering **150**(3), 04024005 (2024), [`doi:10.1061/JSUED2.SUENG-1483`](https://doi.org/10.1061/JSUED2.SUENG-1483), [`arXiv:2308.00495`](https://arxiv.org/abs/2308.00495).
11. C. F. F. Karney, *GeographicLib, Version 2.4* (2024), [`github.com/geographiclib/geographiclib`](https://github.com/geographiclib/geographiclib) (MIT License; `AuxAngle.hpp`, `AuxLatitude.cpp`, `DAuxLatitude.cpp`, `Math.hpp`, `Rhumb.cpp`, `Geodesic.cpp`, `geodesic.c`, `PolygonArea.cpp`).
12. T. J. Dekker, *"A floating-point technique for extending the available precision,"* Numerische Mathematik **18**(3), 224–242 (1971), [`doi:10.1007/BF01397083`](https://doi.org/10.1007/BF01397083).
13. that-github-user, *"All Crossings of a Geodesic and a Loxodrome on the Ellipsoid, without Iteration,"* Zenodo (December 28, 2026), [`doi:10.5281/zenodo.25741545`](https://doi.org/10.5281/zenodo.25741545) (Concept DOI [`10.5281/zenodo.25254503`](https://doi.org/10.5281/zenodo.25254503); v1 archived at [`10.5281/zenodo.25254504`](https://doi.org/10.5281/zenodo.25254504)), [`paper/loxodrome_orthodrome_intersection.tex`](https://github.com/that-github-user/dromic/blob/main/paper/loxodrome_orthodrome_intersection.tex) / [PDF](https://that-github-user.github.io/dromic/paper/loxodrome_orthodrome_intersection.pdf).
14. that-github-user, *"Crossings of a Loxodrome and a Geodesic: Exact Count, Uniform Approximation, and the Absence of a Closed Form,"* Zenodo (December 28, 2026), [`doi:10.5281/zenodo.25741087`](https://doi.org/10.5281/zenodo.25741087), [`paper/theory/loxodrome_geodesic_crossings.tex`](https://github.com/that-github-user/dromic/blob/main/paper/theory/loxodrome_geodesic_crossings.tex) / [PDF](https://that-github-user.github.io/dromic/paper/loxodrome_geodesic_crossings.pdf).
15. R. Sinclair and M. Tanaka, *"The cut locus of a two-sphere of revolution and Toponogov's comparison theorem,"* Tohoku Mathematical Journal **59**(3), 379–399 (2007).
16. J. Itoh and K. Kiyohara, *"The cut loci and the conjugate loci on ellipsoids,"* manuscripta mathematica **114**, 247–264 (2004), [`doi:10.1007/s00229-004-0455-z`](https://doi.org/10.1007/s00229-004-0455-z).
17. V. A. Toponogov, *"Riemann spaces with curvature bounded below"* (in Russian), Uspekhi Matematicheskikh Nauk **14**(1), 87–130 (1959).
18. W. Klingenberg, *"Contributions to Riemannian geometry in the large,"* Annals of Mathematics **69**(3), 654–666 (1959), [`doi:10.2307/1970029`](https://doi.org/10.2307/1970029).
19. J. Cheeger and D. G. Ebin, *Comparison Theorems in Riemannian Geometry*, North-Holland, Amsterdam (1975).
