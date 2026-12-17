# Mathematical Formulation and Algorithmic Derivation

This document presents the mathematical formulation of the ellipsoidal rhumb-line (loxodrome), geodesic (orthodrome), and spatial geometry solvers implemented in `dromic` (`v0.9.0`), together with their numerical conditioning guarantees, attribution of classical versus original results, and module-level provenance. All $O(n^6)$ series coefficients are derived symbolically from first principles in exact rational arithmetic (`fractions.Fraction`) and verified bit-for-bit against both Python and Rust implementations by `scripts/derive_coeffs.py --check`. For the complete proofs, five experimental suites, and native vector figures of the ellipsoidal loxodrome–orthodrome intersection framework (Section 6.3), see the [Loxodrome–Orthodrome Web Companion](loxodrome-orthodrome.md) and the companion research manuscript ([Download PDF](https://that-github-user.github.io/dromic/paper/loxodrome_orthodrome_intersection.pdf) · [`paper/loxodrome_orthodrome_intersection.tex`](https://github.com/that-github-user/dromic/blob/main/paper/loxodrome_orthodrome_intersection.tex)) [13].

## Scope and Contributions

### Classical Foundations

Sections 1–5.1, 6.3, and 6.4 build explicitly upon established classical and modern geodetic theory:

- **Auxiliary-sphere geodesic invariants and azimuth rates:** Clairaut's ellipsoidal geodesic invariant $\cos\beta\sin\alpha_g = \sin\alpha_0$ and the classical ellipsoidal azimuth-rate identity $d\alpha_g / d\Lambda_g = \sin\phi$ (Sjöberg [5, Eq. (18c)], [6–7]).
- **Loxodrome geometry:** Finite polar arc length and geodesic curvature $\kappa_g(\gamma_r) = -\sin\phi\sin\alpha_r / R_\parallel(\phi)$ of ellipsoidal loxodromes (Snyder [9], Alexander [8]).
- **Sixth-order series and compensated algorithms:** Karney's sixth-order auxiliary-latitude series and `AuxAngle` unit-vector representation (Karney 2024a [1]), sixth-order rhumb-area Fourier integrals and $2 \times 2$ divided-difference Clenshaw recurrences (Karney 2024b [2]), order-6 ellipsoidal geodesic integral tables, near-antipodal `Astroid` starter, and 106-bit polygon-area accumulation (Karney 2013 [3]), the proximity objective $J(s_g, s_r) = \lvert s_g \rvert + \lvert s_r \rvert$ (Karney 2024c [10]), and GeographicLib v2.4 [11].
- **Error-free arithmetic and bounded-curvature geometry:** Dekker's error-free floating-point transformations [12] and Schur's Bow Lemma [4].

### Original Contributions in `dromic`

Within that foundation, `dromic` contributes five original applied-mathematical and algorithmic developments documented in Sections 5.1–5.3, 6, and 7:

1. **Ellipsoidal Loxodrome–Orthodrome Intersection Theory and Unified Four-Mode Solver (Section 6.3, [13]):** Six analytical results—flattening- and sheet-independent Clairaut critical-point partitioning (Theorem 1 and Remark 1), the sharp $\le 3$ crossing bound for shortest segments and its local cubic equatorial-inflection sharpness proof for all $\lvert f \rvert < 1$ (Theorem 2(b)–(c)), local quadratic tangency-splitting and cubic equatorial-inflection conditioning laws paired with $20\ \mathrm{nanometers}$ backward-error snap-band semantics (Proposition 3), the polar dichotomy between exact-meridian accumulation and near-polar uniform finiteness (Theorem 4), certified expanding-shell global optimality for $\lvert s_g \rvert + \lvert s_r \rvert$ across moderate flattenings $\lvert f \rvert \le 0.01$ with explicit meridian, equatorial, and parallel exclusions (Theorem 5), and non-asymptotic four-anchor $O(1)$ optimal sheet selection ($\lvert K(\sigma_{\mathrm{opt}}) - K(\sigma_a)\rvert \le 0.505025$, unconditional $\pm 2$ integer bracket) combined with sequential 106-bit Dekker compensated sheet arithmetic certified to $8.46 \times 10^6$ wraps (Theorem 6 and Remark 2)—unified across finite segments, unbounded closest crossings, forward next-crossing queries, and bounded arc-length enumeration with exact $\ell_2$-optimal near-polar arc-length switching.
2. **Lockstep Cross-ISA SIMD and Horner/Clenshaw Fusion for Karney (2013) Geodesics (Section 5.2):** Combining a fused reduced-length Clenshaw series $D_l(\varepsilon) = A_1 C_{1l}(\varepsilon) - A_2 C_{2l}(\varepsilon)$, trigonometric-free homogeneous unit-vector Newton rotations, paired Montgomery batch inversion, and 80-digit-verified minimax transcendentals ($\le 0.583\ \mathrm{ULP}$) yields $0\ \mathrm{ULP}$ bit-identity across `Scalar`, `NEON`, `AVX2+FMA`, and `AVX-512` at `float64` precision.
3. **Pure-Functional Differentiable Array API Karney (2013) Geodesic and Rhumb Solvers (Sections 5.3 and 7):** Strictly functional Python Array API 2023.12 engines featuring a branchless closed-form Cardano/trigonometric `Astroid` cubic resolvent, fixed-count 12-iteration masked Karney Newton with division-free bisection safeguards, and double-`where` singular and state-sanitization VJP guards that guarantee zero `NaN` reverse-mode automatic-differentiation gradients across all coordinate singularities.
4. **Zero-False-Pruning Ellipsoidal Polyline Bounds (Section 6.4):** Synthesizing the exact 3-D prolate-spheroid locus of a rectifiable curve of length $L$ with Schur's Bow Lemma ($R_{\min} = b^2 / a$) yields a closed-form ECEF sagitta lower bound for geodesic polylines (without invoking geodesic inverse solvers on pruned legs) and an exact leg-length sagitta bound for spiraling polar rhumb polylines.
5. **Edge-Case Safeguards for Ellipsoidal Geodesics and Derived Geometry (Sections 5.1, 6.1–6.2):** Prolate ($f < 0$) inverse radicand clamping in $\Lambda_{12}$ (eliminating 1-ULP domain `NaN`s) and exact Clenshaw-free spherical ($f = 0$) fast paths; Gauss-Lemma cross-track stationarity with an explicit nearer-endpoint trans-oceanic clamping rule and a $10^{-12}\ \mathrm{rad}$ oblique-spiral polar pullback; and 3-D ECEF great-circle collinearity rejection (invariant to polar longitude degeneracy) paired with a roundoff-scaled tangent-plane Newton gate for geodesic intersections.

---

## Notation and Reference Quantities

All symbols below are unified across this document, [Conventions & Recipes](conventions.md), [Accuracy & Benchmarks](accuracy.md), [Loxodrome–Orthodrome Intersections](loxodrome-orthodrome.md), and Table 1 of the standalone manuscript [13]. Internal analytical angles ($\phi, \beta, \chi, \mu, \xi, \lambda, \Lambda, \alpha_g, \alpha_r, \alpha_0, \sigma, \omega$) are expressed in **radians** throughout; degree-valued API inputs and outputs carry the subscript $\mathrm{deg}$ (e.g., $\phi_{\mathrm{deg}}, \lambda_{\mathrm{deg}}, \alpha_{\mathrm{deg}}, \Delta\lambda_{\mathrm{deg}}$).

| Symbol | Definition | WGS84 Value / Domain |
| :--- | :--- | :--- |
| $\mathcal{E}(a, f)$ | Ellipsoid of revolution with equatorial semi-major axis $a > 0$ and flattening $f$ | $a = 6\,378\,137.0\ \mathrm{m}$, $1/f = 298.257223563$; $\lvert f \rvert < 1$ (theorems), $\lvert f \rvert \le 0.01$ (order-6 solvers) |
| $b$ | Polar semi-minor axis, $b = a(1 - f)$ | $b \approx 6\,356\,752.314245\ \mathrm{m}$ |
| $e,\; e',\; \tilde{e}$ | First eccentricity ($e^2 = f(2 - f)$), second eccentricity ($e'^2 = e^2 / (1 - e^2)$), and prolate parameter $\tilde{e} = \sqrt{-e^2}$ ($f < 0$) | $e^2 \approx 6.69437999014 \times 10^{-3}$ |
| $n$ | Third flattening, $n = f / (2 - f)$ | $n \approx 1.67922038638 \times 10^{-3}$ |
| $R_q$ | Rectifying radius of the meridian ellipse | $R_q \approx 6\,367\,449.145823415\ \mathrm{m}$ |
| $M(\phi),\; N(\phi),\; R_\parallel(\phi)$ | Meridional radius of curvature, prime-vertical radius of curvature, and parallel circle radius $N(\phi)\cos\phi = a\cos\beta$ | meters ($\mathrm{m}$) |
| $m(\phi),\; \Delta m_{12},\; \bar{R}$ | Meridional arc length from the equator ($R_q\mu(\phi)$), meridional arc increment $m(\phi_2) - m(\phi_1) = R_q\mu_{12}$ (Sec. 6.3.8; written $m_{12}$ in [13]), and divided-difference mean parallel radius $R_q\lvert\mu_{12}/\psi_{12}\rvert = \Delta m_{12}/\psi_{12}$ | meters ($\mathrm{m}$) |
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
| $q,\; \theta_c,\; \mathcal{C}$ | Clairaut ratio $\tan\alpha_0\cot\alpha_r$, critical angle $\arccos(q) \in (0, \pi)$, and set of interior critical knots | $q \in \mathbb{R}$, $\mathcal{C} \subset (\sigma_{\mathrm{lo}}, \sigma_{\mathrm{hi}})$ |
| $s,\; s_{12},\; s_g,\; s_r,\; m_{12},\; L,\; J$ | Arc length, leg length, signed geodesic/loxodrome arc lengths, geodesic reduced length $m_{12}$ (Sec. 5, e.g., Eq. (25b); distinct from meridional arc increment $\Delta m_{12}$), segment length, and proximity objective $J = \lvert s_g \rvert + \lvert s_r \rvert$ | meters ($\mathrm{m}$) |
| $S_{12}$ | Signed ellipsoidal area under a geodesic or rhumb segment | square meters ($\mathrm{m}^2$) |
| $\epsilon$ | Loxodrome bearing clearance from due East/West, $\epsilon = \lvert\pi/2 - \lvert\alpha_r\rvert\rvert = \arcsin\lvert\cos\alpha_r\rvert$ | $(0,\; \pi/2]\ \mathrm{rad}$ |
| $\delta$ | Normal tangency clearance ($\delta > 0$, meters) or polar clearance ($\phi_{\max,\mathrm{deg}} = 90^\circ - \delta_{\mathrm{deg}}$) | $> 0$ |
| $\tau_{\mathrm{snap}},\; \tau_{\mathrm{seg}},\; \tau_{\mathrm{next}},\; \tau_{\mathrm{dedup}}$ | Backward-error tangency snap ($20\ \mathrm{nanometers}$), segment/within endpoint ($10^{-6}\ \mathrm{m}$), next-crossing ($10^{-9}\ \mathrm{m}$), and deduplication ($10^{-5}\ \mathrm{m}$) tolerances | meters ($\mathrm{m}$) |
| $\varepsilon_m$ | IEEE 754 binary64 machine epsilon | $2^{-52} \approx 2.220446 \times 10^{-16}$ |

---

## 1. Reference Ellipsoid Geometry and Sixth-Order Series

An ellipsoid of revolution $\mathcal{E}(a, f)$ is parameterized by its equatorial semi-major axis $a > 0$ and flattening $f$ ($\lvert f \rvert < 1$ for all geometric theorems in Section 6.3, and $\lvert f \rvert \le 0.01$ in the order-6 numerical solvers, encompassing oblate $f > 0$, spherical $f = 0$, and prolate $f < 0$ bodies). Following Karney [1], the derived ellipsoid parameters and principal curvature radii are:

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

**Truncation Error and Spherical Limit.** On WGS84, $a n^7 \approx 0.24\ \mathrm{picometers} \ll 1\ \mathrm{nanometer}$ ($10^{-9}\ \mathrm{m}$), so sixth-order truncation lies more than four orders of magnitude below a single IEEE 754 `float64` unit in the last place (ULP) at planetary distances ($1\ \mathrm{ULP} \approx 3.73\ \mathrm{nanometers}$ at $20\,000\ \mathrm{km}$), eliminating elliptic integrals and iterative inversions entirely. Across arbitrary ellipsoids with $\lvert f \rvert \le 0.01$, $O(n^6)$ truncation remains bounded within $68.9\ \mathrm{nanometers}$ for standard rhumb/geodesic conversions (and for loxodrome–orthodrome intersections, the closed-form isometric latitude in Section 6.3.1 removes the $11.3\ \mathrm{nanometers}$ $C_{\chi\phi}$ truncation floor completely). In the exact spherical limit ($f = 0$), all coefficients vanish identically ($\beta = \chi = \mu = \xi = \phi$ and $R_q = c = a$), and both rhumb and geodesic solvers dispatch to exact Clenshaw-free spherical paths.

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
4. **Python Array API (`src/dromic/_geodesic_array_api.py`):** Automatic pure-functional dispatch for JAX, PyTorch, CuPy, Dask, and `array-api-strict` tensors (Section 5.3).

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

**Branchless SIMD Geodesic Direct.** Evaluates FMA Clenshaw recurrences on $C_1, C'_1, C_2, C_3$ without lane branching, falling back per-lane to the exact scalar kernel only when $\lvert \phi_{1,\mathrm{deg}} \rvert > 89.9^\circ$, $\lvert \lambda_{1,\mathrm{deg}} \rvert > 360^\circ$, $\lvert \alpha_{1,\mathrm{deg}} \rvert > 360^\circ$, $s_{12} = 0$, $\lvert s_{12} \rvert > 4b$, or inputs are non-finite.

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

To support JIT-compiled accelerators (JAX, PyTorch, CuPy, Dask) and exact reverse-mode automatic differentiation without host synchronization (`.item()`), in-place mutation, or data-dependent control flow, `src/dromic/_geodesic_array_api.py` reformulates Karney (2013) [3] strictly within Python Array API 2023.12 primitives.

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

---

## 6. Derived Geometric and Spatial Algorithms

### 6.1 Signed Cross-Track and Along-Track Distance

Given a reference track $P_1 \to P_2$ of length $s_{12}$ (initial azimuth $\alpha_{12}$) and a query point $P_3$ (at geodesic distance $s_{13}$ and azimuth $\alpha_{13}$ from $P_1$), the signed cross-track distance $d_{\mathrm{xt}}$ (positive to starboard/right, negative to port/left) and along-track intercept $s^*$ minimize the true WGS84 geodesic distance $r(s) = d_{\mathrm{geod}}(P(s), P_3)$ along the track $P(s)$. By Gauss's Lemma, an interior minimizer satisfies orthogonality between the local track azimuth $\alpha_{\mathrm{track}}(s)$ and the geodesic azimuth from $P(s)$ to $P_3$:

$$
f(s) = \cos\!\bigl(\alpha_{\mathrm{geod}}(P(s) \to P_3) - \alpha_{\mathrm{track}}(s)\bigr) = -\frac{dr}{ds} = 0
\tag{28}
$$

**Geodesic Cross-Track (`geodesic_cross_track`).** For near queries ($s_{13} < 5\,000\ \mathrm{km}$), iteration starts from the spherical projection using the IUGG mean radius $R_1 = (2a + b)/3$:

$$
s_0 = R_1\,\operatorname{atan2}\!\Bigl(\sin(s_{13}/R_1)\cos(\alpha_{13} - \alpha_{12}),\; \cos(s_{13}/R_1)\Bigr)
\tag{29}
$$

augmented by an 8-point global scan over $[-20\,000\ \mathrm{km},\; +20\,000\ \mathrm{km}]$ whenever $s_{13} \ge 5\,000\ \mathrm{km}$ or distance fails to decrease, then refined via safeguarded spherical-Newton and secant-bisection until $\lvert \Delta s \rvert \le 10^{-10}\ \mathrm{m}$.

**Rhumb Cross-Track (`rhumb_cross_track`).** Exact parallels ($\cos\alpha_{12} = 0$) admit the closed-form intercept $\lambda = \lambda_3$. Oblique and meridional loxodromes minimize $d_{\mathrm{geod}}(P(s), P_3)$ along `RhumbLine` bounded to the primary spiral arm ($\lvert \Delta\lambda_{\mathrm{deg}} \rvert \le 180^\circ$) and polar termination interval, applying a $10^{-12}\ \mathrm{rad}$ rectifying-latitude pullback at oblique spiral poles so endpoint longitudes remain finite.

**Trans-Oceanic Segment Clamping (`clamp=True`).** Whenever $s^* \notin [0, s_{12}]$, both endpoint geodesic distances are evaluated explicitly and the nearer endpoint $\min(d_{\mathrm{geod}}(P_1, P_3),\; d_{\mathrm{geod}}(P_2, P_3))$ is selected, preventing wraparound errors on segments exceeding $10\,000\ \mathrm{km}$.

### 6.2 Geodesic Line and Finite-Segment Intersection

Given two geodesic rays $(P_1, \alpha_1)$ and $(P_2, \alpha_2)$, unit normal vectors $\mathbf{n}_1, \mathbf{n}_2 \in \mathbb{S}^2$ to their osculating great-circle planes are constructed in 3-D Earth-Centered Earth-Fixed (ECEF) coordinates. Collinear or coincident tracks are rejected uniformly (including polar tracks with distinct longitudes) whenever:

$$
\lVert \mathbf{n}_1 \times \mathbf{n}_2 \rVert_2 \le 10^{-12}
\tag{30}
$$

Both antipodal spherical seeds $\pm(\mathbf{n}_1 \times \mathbf{n}_2)$ are evaluated and the primary branch minimizing $\lvert s_1 \rvert + \lvert s_2 \rvert$ is refined by step-clamped 2-D tangent-plane Newton iteration. Letting $Q_i(s_i)$ denote the point at signed arc length $s_i$ along geodesic $i$ with local forward azimuth $\alpha_i(s_i)$, the local East-North displacement vector $\mathbf{r} = (r_E, r_N)^{\top}$ between $Q_1(s_1)$ and $Q_2(s_2)$ satisfies:

$$
\begin{pmatrix}
\sin\alpha_1(s_1) & -\sin\alpha_2(s_2) \\
\cos\alpha_1(s_1) & -\cos\alpha_2(s_2)
\end{pmatrix}
\begin{pmatrix}
\Delta s_1 \\
\Delta s_2
\end{pmatrix}
=
-\begin{pmatrix}
r_E \\
r_N
\end{pmatrix}
\tag{31}
$$

Iteration terminates under the scale-aware convergence gate:

$$
\lVert \mathbf{r} \rVert_2 \le \max\!\bigl(10^{-9}\ \mathrm{m},\; 2 \times 10^{-15}(\lvert s_1 \rvert + \lvert s_2 \rvert)\bigr)
\tag{32}
$$

with stagnation exit at the `float64` geodesic roundoff floor (approximately $2$ to $6\ \mathrm{nanometers}$ at $10\ \mathrm{Mm}$) and a post-loop gate rejecting residuals $> 10^{-6}\ \mathrm{m}$. For finite segments (`geodesic_segment_intersect`), each segment $P_1 \to P_2$ and $P_3 \to P_4$ is seeded at its geodesic midpoint to halve tangent displacement, applies a 2-seed fallback for near-antipodal ambiguity, accepts crossings within $[-10^{-6}\ \mathrm{m},\; L + 10^{-6}\ \mathrm{m}]$ of both segments (clamping exact endpoints into $[0, L]$), and returns $\mathrm{NaN}$ for missed, degenerate, or overlapping segments.

### 6.3 Ellipsoidal Loxodrome–Orthodrome Intersection Theory and Unified Solver

Unlike two shortest geodesic segments (which cross at most once in their interior), an ellipsoidal geodesic (orthodrome) $\gamma_g$ and a loxodrome (rhumb line) $\gamma_r$ can intersect **0, 1, 2, or 3 times** across an equatorial inflection, graze with quadratic or cubic degeneracy, accumulate infinitely near a pole on an exact meridian, or wind across millions of helical sheets as $\alpha_r \to \pm 90^\circ$. `dromic` unifies all four query regimes—finite segments (`geodesic_rhumb_segment_intersect`, `geodesic_rhumb_segment_intersections`), unbounded closest crossings (`geodesic_rhumb_intersect`), forward next-crossing queries (`geodesic_rhumb_intersect_next`), and bounded arc-length enumeration (`geodesic_rhumb_intersections_within`)—via the theory developed in full in [Loxodrome–Orthodrome Intersections](loxodrome-orthodrome.md) and the companion manuscript ([PDF](https://that-github-user.github.io/dromic/paper/loxodrome_orthodrome_intersection.pdf)) [13]. All geometric theorems (Theorems 1, 2, 4 and Proposition 3) hold for arbitrary oblate, spherical, and prolate ellipsoids with $\lvert f \rvert < 1$; quantitative constants for finite-shell termination and constant-time spiral bounds (Theorems 5 and 6) specialize explicitly to $\lvert f \rvert \le 0.01$.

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

Although Karney's order-6 conformal series $C_{\chi\phi}$ [1] achieves sub-nanometer accuracy on WGS84, its $O(n^7)$ remainder reaches $\approx 11.3\ \mathrm{nanometers}$ at $\lvert f \rvert = 0.01$, amplifying to $33\text{--}36\ \mathrm{nanometers}$ along shallow $7^\circ$ crossings. The loxodrome–orthodrome solver therefore evaluates $\psi(\phi)$ in exact closed form from quadrant-exact $(\sin\phi, \cos\phi)$ (Eq. (4)):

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

**Theorem 1 (Flattening- and Sheet-Independent Clairaut Critical-Point Partitioning [13]).** *Let $\gamma_g$ be any non-meridian, non-equatorial geodesic ($\sin\alpha_0 \neq 0$, $\cos\alpha_0 > 0$) on $\mathcal{E}(a, f)$ with $\lvert f \rvert < 1$, and let $\gamma_r$ be any loxodrome with azimuth $\alpha_r$ on sheet $k \in \mathbb{Z}$. Differentiating Eq. (36) via Eqs. (1g), (33b)–(33c), and (35a)–(35d) yields:*

$$
\frac{dF_k}{ds_g} = \frac{\sin(\alpha_g - \alpha_r)}{R_\parallel(\phi_g)} = \frac{\sin\alpha_0\cos\alpha_r - \cos\alpha_0\sin\alpha_r\cos\sigma}{a\cos^2\beta}
\tag{37a}
$$

$$
\frac{dF_k}{d\sigma} = \frac{\sqrt{1 - e^2\cos^2\beta}}{\cos^2\beta}\bigl(\sin\alpha_0\cos\alpha_r - \cos\alpha_0\sin\alpha_r\cos\sigma\bigr)
\tag{37b}
$$

*Because $\cos\beta \ge \lvert\sin\alpha_0\rvert > 0$ and $1 - e^2\cos^2\beta > 0$ everywhere for $\lvert f \rvert < 1$, the prefactor in Eq. (37b) is strictly positive. Geometrically, $dF_k/d\sigma = 0 \iff \sin(\alpha_g(\sigma) - \alpha_r) = 0$ (local tangent alignment $\alpha_g \equiv \alpha_r \pmod{\pi}$, where Clairaut's relation Eq. (35a) yields $\cos\beta = \lvert\sin\alpha_0 / \sin\alpha_r\rvert$). Algebraically, for $\sin\alpha_r \neq 0$, the stationary points of $F_k$ are independent of both flattening $f$ and sheet index $k$:*

$$
\frac{dF_k}{d\sigma} = 0 \iff \cos\sigma = q \equiv \tan\alpha_0\cot\alpha_r
\tag{38a}
$$

**(a) Monotone regime.** *If $\lvert q \rvert \ge 1$ (or $\sin\alpha_r = 0$), $dF_k/d\sigma$ never changes sign; $F_k$ is monotone on $\mathbb{R}$ and admits at most one root per sheet $k$.*

**(b) Partitioned regime.** *If $\lvert q \rvert < 1$, let $\theta_c = \arccos(q) \in (0, \pi)$. Partitioning any compact interval $[\sigma_{\mathrm{lo}}, \sigma_{\mathrm{hi}}]$ at the finite set of interior critical knots:*

$$
\mathcal{C} = \bigl\{\, 2\pi m \pm \theta_c - \sigma_1 \;:\; m \in \mathbb{Z} \,\bigr\} \cap (\sigma_{\mathrm{lo}}, \sigma_{\mathrm{hi}})
\tag{38b}
$$

*produces subintervals on each of which $F_k$ is strictly monotone. Every simple zero of $F_k$ on $[\sigma_{\mathrm{lo}}, \sigma_{\mathrm{hi}}]$ is uniquely bracketed by an opposite-sign subinterval, and every multiplicity-2 tangency zero occurs at a knot in $\mathcal{C}$ (or at a domain boundary).* $\square$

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

**Theorem 2 (Sharp Three-Crossing Bound for Shortest Segments [13]).** *Let $\mathcal{E}(a, f)$ be any ellipsoid of revolution with $\lvert f \rvert < 1$.*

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

**(b) Sharp upper bound.** Let $\Gamma_g$ be a non-degenerate shortest geodesic segment ($\sigma_{12} \le \pi$, $\lvert\Delta\Lambda_g\rvert \le \pi$) and $\Gamma_r$ a non-degenerate shortest loxodrome segment ($\lvert\Delta\Lambda_r\rvert \le \pi$) that are not collinear. Then $\Gamma_g$ and $\Gamma_r$ intersect in **at most $3$ distinct points** (and **at most $2$** if $\Gamma_g$ contains no interior equatorial crossing). *Proof sketch:* Degenerate meridian/equatorial segments cross a non-collinear shortest segment at most once (or twice at shared antipodal endpoints). For general segments, let $A = \pi_\Lambda(\Gamma_g)$ and $B = \pi_\Lambda(\Gamma_r)$ be their closed longitude arcs on $\mathbb{S}^1$ ($\lvert A \rvert, \lvert B \rvert \le \pi$). If $A \cup B \neq \mathbb{S}^1$, cutting $\mathbb{S}^1$ at any omitted meridian embeds $I = A \cap B$ as a single compact interval on one Mercator sheet where $h(\Lambda) = \psi_g(\Lambda) - \psi_r(\Lambda)$ satisfies $h''(\Lambda) = -\sin\phi / \sin^2\alpha_g$; since $\sigma_{12} \le \pi$, $\sin\beta = \cos\alpha_0\sin\sigma$ vanishes at most once in $\operatorname{int}(I)$, so Rolle's theorem forbids $\ge 4$ roots ($\ge 3$ without an interior equatorial crossing). If $A \cup B = \mathbb{S}^1$, then $\lvert A \rvert = \lvert B \rvert = \pi$ with disjoint interiors, so $A$ and $B$ meet only on their two boundary meridians ($\le 2$ roots). In `#![no_std]` Rust (`dromic-core`), `SegmentIntersections` allocates stack capacity `MAX_SEGMENT_HITS = 6` ($2\times$ the sharp bound).

**(c) Sharpness for every $\lvert f \rvert < 1$.** Choose a geodesic crossing the equator at $(0, \Lambda_0)$ with $\alpha_0 \in (0, \pi/2)$ and write $g(\Lambda) \equiv \psi_g(\Lambda)$. Then $g(\Lambda_0) = 0$, $g'(\Lambda_0) = \cot\alpha_0$, $g''(\Lambda_0) = 0$ by Eq. (40c), and using $d\phi / d\psi\rvert_{\phi=0} = R_\parallel(0)/M(0) = (1 - e^2)^{-1}$:

$$
g'''(\Lambda_0) = \left.\frac{d}{d\Lambda}\!\left(-\frac{\sin\phi}{\sin^2\alpha_g}\right)\right|_{\phi=0} = -\frac{\cos\alpha_0}{(1 - e^2)\sin^3\alpha_0} < 0
\tag{41}
$$

Pairing $\gamma_g$ with a loxodrome through $(0, \Lambda_0)$ of Mercator slope $m = \cot\alpha_0 - \eta$ for sufficiently small $\eta > 0$ produces $h(\Lambda) = \eta(\Lambda - \Lambda_0) + (1/6)\,g'''(\Lambda_0)(\Lambda - \Lambda_0)^3 + O((\Lambda - \Lambda_0)^4)$, yielding three distinct interior crossings at $\Lambda_0$ and $\Lambda_\pm = \Lambda_0 \pm \sqrt{6\eta / \lvert g'''(\Lambda_0)\rvert} + O(\eta)$ inside arbitrarily short segments. $\square$

#### 6.3.4 Proposition 3: Local Tangency-Splitting and Inflection Conditioning, and `20 nanometers` Snap Band (Classical Curvature [5, 8]; Original Conditioning Analysis)

**Proposition 3 (Local Multiplicity-2 and Multiplicity-3 Conditioning [13]).** *Let $\gamma_g$ and $\gamma_r$ meet tangentially ($\alpha_g = \alpha_r$, $\sin\alpha_r \neq 0$) at $p^* = (\phi^*, \lambda^*)$ on $\mathcal{E}(a, f)$ with $\lvert f \rvert < 1$, and let $y_\perp(s)$ denote the signed orthogonal surface distance from $\gamma_g(s)$ to $\gamma_r$ near $s = s^*$ (so $y_\perp'(s) = \sin(\alpha_g(s) - \alpha_r)$).*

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

Rotating $\alpha_r = \alpha_0 + \eta$ for small $\eta > 0$ yields three simple crossings at $s^* = 0$ and $s_\pm$, with local cubic S-wave extrema at the Clairaut knots $s_c = \pm s_+ / \sqrt{3}$:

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

**(c) Backward-Error Tangency Snap Band ($\tau_{\mathrm{snap}} = 20\ \mathrm{nanometers}$).** Because root cardinality at $\delta = 0$ is ill-posed under finite-precision input rounding, `dromic` enforces a strict backward-error criterion at every same-sign critical knot $\sigma_c \in \mathcal{C}$, accepting a tangent hit if and only if:

$$
d_\perp(\sigma_c) = \lvert F_k(\sigma_c)\rvert\,R_\parallel\bigl(\phi_g(\sigma_c)\bigr) \le \tau_{\mathrm{snap}} = 20\ \mathrm{nanometers}
\tag{44}
$$

Every accepted tangency therefore constitutes an exact intersection under a surface perturbation of at most $20\ \mathrm{nanometers}$, while genuine misses wider than $20\ \mathrm{nanometers}$ produce zero false positives (verified across $+111$ to $-111\ \mathrm{nanometers}$: offsets $\ge +5\ \mathrm{nanometers}$ resolve $2$ roots, $[-15, 0]\ \mathrm{nanometers}$ snap $1$ hit, and misses $\le -25\ \mathrm{nanometers}$ return $0$ hits).

#### 6.3.5 Theorem 4: Polar Dichotomy (Classical Finite-Length Loxodrome [8, 9]; Original Dichotomy & Cutoff Formulation)

**Theorem 4 (Polar Dichotomy [13]).** *Let $\gamma_r$ be an oblique loxodrome ($\sin\alpha_r \neq 0$, $\cos\alpha_r \neq 0$) on $\mathcal{E}(a, f)$ with $\lvert f \rvert < 1$, let $\gamma_g$ be a geodesic with equatorial azimuth $\alpha_0$, and define the meridional arc length from the equator by:*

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

#### 6.3.6 Theorem 5: Global Existence and Certified Expanding-Shell Optimality (Original)

Restricting unbounded intersection search under Karney's proximity objective $J(s_g, s_r) = \lvert s_g \rvert + \lvert s_r \rvert$ [10] to a fixed single-revolution window (such as $[-\pi - 0.15, \pi + 0.15]$) can miss the global minimizer or return empty whenever the loxodrome origin lies slightly past the window at a shallow crossing angle.

**Theorem 5 (Global Existence and Certified Expanding-Shell Optimality [13]).** *Let $\gamma_g$ be any **non-meridian, non-equatorial** geodesic ($\sin\alpha_0 \neq 0$, $\cos\alpha_0 > 0$) and $\gamma_r$ any **non-parallel** loxodrome ($\cos\alpha_r \neq 0$) on $\mathcal{E}(a, f)$ with $\lvert f \rvert \le 0.01$. (Meridian, equatorial, and parallel degeneracies are explicitly excluded here and routed to closed-form analytical handlers, since e.g. a parallel outside $[-\phi_{\max}, \phi_{\max}]$ is disjoint and collinear meridians or equatorial tracks overlap identically.) Define the minimum loxodrome arc length to the geodesic latitude band $[-\phi_{\max}, \phi_{\max}]$:*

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

Starting from $[-\pi, \pi]$ and expanding $[\sigma_{\mathrm{lo}}, \sigma_{\mathrm{hi}}]$ by $\pi$ on any uncertified side until at least one crossing exists and both $s_g(\sigma_{\mathrm{lo}}) \le -(J_{\mathrm{best}} - s_{r,\min})$ and $s_g(\sigma_{\mathrm{hi}}) \ge +(J_{\mathrm{best}} - s_{r,\min})$ terminates in finitely many shells (since $ds_g / d\sigma \ge b\min(1, (1 + \lvert e'^2\rvert)^{-1/2}) > 0$ by Eq. (35d)) and certifies the global minimizer of $J$ over all $\mathbb{R} \times \mathbb{Z}$. $\square$

#### 6.3.7 Theorem 6 and Remark 2: Non-Asymptotic $O(1)$ Four-Anchor Optimal Sheet Selection and 106-Bit Compensated Sheet Wrapping (Original)

When the bearing clearance $\epsilon = \lvert\pi/2 - \lvert\alpha_r\rvert\rvert = \arcsin\lvert\cos\alpha_r\rvert$ is small, an unbounded loxodrome winds tightly around the ellipsoid. If $\lvert\phi_{r,0}\rvert > \phi_{\max}$, both the entry wrap index and the width of the geodesic latitude band scale as $\Theta(\cot\epsilon)$:

$$
\lvert k^* \rvert = \frac{\lvert\psi(\phi_{\max}) - \psi(\phi_{r,0})\rvert}{2\pi}\cot\epsilon + O(1) = \Theta(\cot\epsilon)
\tag{47a}
$$

(for example, $645\,780$ consecutive sheets span $[-20^\circ, 20^\circ]$ at $\epsilon_{\mathrm{deg}} = 10^{-5\,\circ}$, so even jumping directly to the entry sheet and scanning across the band costs $\Theta(\cot\epsilon)$).

**Theorem 6 (Non-Asymptotic $O(1)$ Four-Anchor Optimal Sheet Selection [13]).** *Let $\gamma_g$ be a non-meridian, non-equatorial geodesic ($\sin\alpha_0 \neq 0$, $\cos\alpha_0 > 0$) and $\gamma_r$ an oblique loxodrome ($\sin\alpha_r \neq 0$, $\cos\alpha_r \neq 0$) on $\mathcal{E}(a, f)$ with $\lvert f \rvert \le 0.01$. On any Clairaut-monotone subinterval $[\mathrm{lo}, \mathrm{hi}]$, the continuous sheet coordinate $K(\sigma) = F_0(\sigma)/(2\pi\cos\alpha_r)$ is strictly monotone. Smooth interior stationary points $\sigma_{\mathrm{opt}} \in (\mathrm{lo}, \mathrm{hi})$ of $J(\sigma)$ satisfy:*

$$
\left\lvert\frac{ds_r}{ds_g}\right\rvert = \frac{\lvert\cos\alpha_g(\sigma_{\mathrm{opt}})\rvert}{\lvert\cos\alpha_r\rvert} = 1 \iff \lvert\cos\sigma_{\mathrm{opt}}\rvert = \lvert\tan\alpha_0\rvert\tan\epsilon
\tag{47b}
$$

*Every such $\sigma_{\mathrm{opt}}$ either coincides with a Clairaut knot or lies within arc separation $<\pi/2$ of a geodesic vertex $\sigma_v = \pm\pi/2 + 2\pi m$ (with $\sigma_a = \sigma_v$ if $\sigma_v \in [\mathrm{lo}, \mathrm{hi}]$, else the separating subinterval endpoint). Along the closed arc between $\sigma_a$ and $\sigma_{\mathrm{opt}}$, $\lvert\cot\alpha_g(\sigma)\rvert \le \tan\epsilon = 1/\lvert\tan\alpha_r\rvert$ monotonically, canceling $\lvert\tan\alpha_r\rvert$ identically when integrating $d\psi_g / d\Lambda_g = \cot\alpha_g$ and combining the auxiliary-sphere excursion ($\lvert\omega_{\mathrm{opt}} - \omega_a\rvert < \pi/2$) with the ellipsoidal longitude correction ($\lvert\delta\Lambda_{\mathrm{ell}}\rvert \le (\pi/2)\lvert f \rvert(1 + \lvert f \rvert/2)$ uniformly for oblate, spherical, and prolate bodies):*

$$
\bigl\lvert K(\sigma_{\mathrm{opt}}) - K(\sigma_a)\bigr\rvert \le \frac{\lvert\Lambda_{\mathrm{opt}} - \Lambda_a\rvert}{\pi} < \frac{1 + \lvert f \rvert(1 + \lvert f \rvert/2)}{2} \le 0.505025 \qquad (\lvert f \rvert \le 0.01)
\tag{47c}
$$

*Partitioning $[K_{\min}, K_{\max}]$ at all kinks ($s_r = 0$ and $s_g = 0$) and stationary points makes $\tilde{J}(x) = J(K^{-1}(x))$ monotone on each sub-piece, so every integer minimizer $k^* \in \mathbb{Z}$ lies adjacent to an endpoint, kink, or stationary point. Combining Eq. (47c) with $\lvert K(\sigma_a) - \operatorname{round}(K(\sigma_a))\rvert \le 1/2$ gives $\lvert K(\sigma_{\mathrm{opt}}) - \operatorname{round}(K(\sigma_a))\rvert < 1.005025 < 2$, proving that for **every** $\epsilon \in (0, \pi/2)$ (non-asymptotically):*

$$
\bigl\lvert k^* - \operatorname{round}\bigl(K(\sigma_a)\bigr)\bigr\rvert \le 2
\tag{47d}
$$

*unconditionally around the $O(1)$-cardinality **four-anchor set** on $[\mathrm{lo}, \mathrm{hi}]$: (1) same-latitude crossings $\phi_g(\sigma) = \phi_{r,0}$ (where $K(\sigma) = (\Lambda_g(\sigma) - \lambda_{r,0})/(2\pi)$), (2) geodesic vertices $\sigma_v = \pm\pi/2 + 2\pi m$, (3) geodesic origin $\sigma_{12} = 0$, and (4) subinterval endpoints $\mathrm{lo}, \mathrm{hi}$ (including all Clairaut knots $\mathcal{C}$).* $\square$

In implementation, `dromic` scans sheets directly whenever the subinterval sheet span is $\le 24$ (purely a runtime crossover heuristic) and otherwise evaluates the four-anchor set with a conservative $\pm 4$ integer margin ($2\times$ the proven $\pm 2$ bracket of Eq. (47d)).

**Remark 2 (Sequential 106-Bit Compensated Sheet Arithmetic [13]).** At large $\lvert k \rvert$, splitting $2\pi = \tau_{\mathrm{hi}} + \tau_{\mathrm{lo}}$ ($\tau_{\mathrm{hi}} = \mathrm{fl}(2\pi)$, $\tau_{\mathrm{lo}} \approx 2.4492935982947064 \times 10^{-16}$) prevents precision loss only when the high and low components are subtracted *sequentially* after leading cancellation. Applying Dekker's error-free product transformation [12]:

$$
(p_{\mathrm{hi}},\; p_{\mathrm{lo}}) = \operatorname{ErrorFreeProd}(\tau_{\mathrm{hi}},\; \cos\alpha_r)
\tag{48a}
$$

$$
(s_{\mathrm{hi}},\; s_1) = \operatorname{ErrorFreeProd}(p_{\mathrm{hi}},\; k)
\tag{48b}
$$

$$
s_{\mathrm{lo}} = s_1 + (p_{\mathrm{lo}} + \tau_{\mathrm{lo}}\cos\alpha_r)\,k
\tag{48c}
$$

$$
F_k(\sigma) = \bigl(F_0(\sigma) - s_{\mathrm{hi}}\bigr) - s_{\mathrm{lo}}
\tag{48d}
$$

$$
\Delta\Lambda_k = \bigl((\Lambda_g - \lambda_{r,0}) - \tau_{\mathrm{lo}} k\bigr) - \tau_{\mathrm{hi}} k
\tag{48e}
$$

Whereas $\cos\alpha_r = O(1/k)$ cancels $k$-growth in the perpendicular residual $F_k$, uncompensated binary64 $2\pi k$ incurs $0.12\text{--}0.29\ \mathrm{mm}$ longitudinal drift at $k^* = -84\,636$, $1.24\ \mathrm{mm}$ at $k^* = -846\,355$, and $12.42\ \mathrm{mm}$ at $k^* = -8\,463\,548$ wraps; Eqs. (48a)–(48e) eliminate this drift completely, retaining $0.21\text{--}1.69\ \mathrm{ULP}$ signed arc-length accuracy and $\le 0.70\ \mathrm{nanometers}$ perpendicular error through $8.46 \times 10^6$ wraps.

#### 6.3.8 Condition-Number-Optimal Signed Rhumb Arc Length, Ordered Query Modes, and Numerical Safeguards

**Exact $\ell_2$-Optimal Loxodrome Arc-Length Switch and Polar Gate.** At a crossing latitude $\phi_2$ with `DClenshaw` meridional arc increment $\Delta m_{12} = m(\phi_2) - m(\phi_{r,0}) = R_q\mu_{12}$ (denoted $m_{12}$ in [13], distinct from Karney's geodesic reduced length $m_{12}$ in Section 5), exact isometric difference $\psi_{12}$, and 106-bit unwrapped longitude offset $\Delta\Lambda_k$ (Eq. (48e)), two algebraically exact branches evaluate $s_r$ [2]:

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

(or whenever $\psi_{12}$ is non-finite). At mid-latitudes ($\bar{R} \approx R_\parallel(\phi_2)$), Eq. (49e) reduces to $\lvert\cos\alpha_r\rvert \ge \lvert\sin\alpha_r\rvert$; near a pole ($R_\parallel(\phi_2) \ll \bar{R}$), it prevents both longitude-noise amplification ($\bar{R}/R_\parallel$) and latitude-through-$\psi_{12}$ amplification ($\lvert\bar{R}/R_\parallel - 1\rvert/\lvert\cos\alpha_r\rvert$), even on nearly parallel loxodromes. If forward loxodrome evaluation still exceeds the point-consistency threshold on extreme near-parallel polar crossings, candidate verification falls back to the exact 106-bit perpendicular Mercator clearance and meridional-arc consistency gate:

$$
d_\perp \le 10^{-6}\ \mathrm{m}
\tag{50a}
$$

$$
\lvert s_r\cos\alpha_r - \Delta m_{12}\rvert \le 10^{-6}\ \mathrm{m}
\tag{50b}
$$

**Root Refinement, Multi-Wrap Polish Guard, and Degenerate Handlers.** Opposite-sign brackets refine via secant-warm-started safeguarded Newton–bisection using Eq. (37b) until $\Delta\sigma \le 10^{-15}(1 + \lvert\sigma\rvert)$, with critical knots merged within $10^{-13}\ \mathrm{rad}$ ($\approx 0.64\ \mu\mathrm{m}$). Transverse crossings ($\lvert\sin(\alpha_g - \alpha_r)\rvert > 10^{-6}$) within half an equatorial circumference ($\lvert s_r \rvert \le 2 \times 10^7\ \mathrm{m}$) undergo 1–2 local East–North 2-D tangent-plane Newton steps; bypassing the 2-D polish beyond $2 \times 10^7\ \mathrm{m}$ prevents multi-wrap forward loxodrome quantization $\operatorname{ulp}(s_r)\lvert\tan\alpha_r\rvert$ from degrading sub-nanometer 106-bit Mercator roots. Segment bounds enforce $[-\tau_{\mathrm{seg}}, L + \tau_{\mathrm{seg}}]$ ($\tau_{\mathrm{seg}} = 10^{-6}\ \mathrm{m}$, clamped to $[0, L]$) with deduplication radius $\tau_{\mathrm{dedup}} = 10^{-5}\ \mathrm{m}$. Geodesics with $\cos\alpha_0 \le 10^{-15}$ (equatorial) or $\lvert\sin\alpha_0\rvert \le 10^{-15}$ (meridional) dispatch to closed-form analytical handlers, returning `NaN` (single-crossing) or empty results (multi-crossing) on collinear overlaps.

**Ordered Forward Next-Crossing and Bounded Arc-Length Queries.** The Clairaut partition of Theorem 1 directly powers two ordered trajectory query modes without pre-window sheet blowup:

**Forward Next-Crossing Query (`geodesic_rhumb_intersect_next`, $s_g \ge s_{\min}$, $\tau_{\mathrm{next}} = 10^{-9}\ \mathrm{m}$).** Marches forward in $\pi$-radian shells and anchors sheet selection at the effective lower boundary rather than the outer knot-discovery margin ($\sigma_{\mathrm{pad}} = 10^{-11}\ \mathrm{rad}$):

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

Operating across $\lvert K \rvert \le 4.5 \times 10^{15}$ (down to $\epsilon_{\mathrm{deg}} = 10^{-13\,\circ}$, $1.27 \times 10^7$ crossings/m) with a $1\ \mathrm{nanometer}$ tie-break and $O(\log\lvert\Delta k\rvert)$ integer-sheet safeguard yields flat $O(1)$ latency ($2.6\text{--}6.9\ \mu\mathrm{s}$ compiled; $109\text{--}340\ \mu\mathrm{s}$ Python).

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

**Independent Verification Summary (`paper/results.json`).** Cross-checked across six ellipsoids against both PROJ's C port of GeographicLib (with an unconditional 512-bin partition-free enumerator) and an 84-digit composite 32-point Gauss–Legendre ODE oracle (`paper/high_precision_oracle.py`), both Rust and pure-Python/NumPy implementations record **zero failures across $264\,713$ (over $264\,000$) test cases** (including $100\,000$ WGS84 unbounded pairs within $12.66\ \mathrm{nanometers}$ geodesic / $12.84\ \mathrm{nanometers}$ rhumb gap, $0/7\,000$ partition-free segment count mismatches, $0/11\,180$ suboptimal unbounded returns, $98/98$ held-out 84-digit ODE counts, $168/168$ Earth-scale near-polar tests down to $110\text{--}135\ \mu\mathrm{m}$ from the North Pole with $\le 4.87\ \mathrm{nanometers}$ gap and $0.54\ \mathrm{nanometers}$ WGS84 envelope at $\delta_{\mathrm{deg}} = 10^{-9\,\circ}$, and $14/14$ globally optimal tight spirals through $k^* = -8\,463\,548$ wraps with $\le 0.70\ \mathrm{nanometers}$ perpendicular error, $252\times\text{--}1\,873\times$ directly timed speedups at $84\,636$ wraps, and $3.09 / 11.04 / 15.69\ \mathrm{M\ pairs/s}$ 32-core batch throughput). Full experimental tables and figures appear in [Loxodrome–Orthodrome Intersections](loxodrome-orthodrome.md) and [Accuracy & Benchmarks](accuracy.md).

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
| Rhumb inverse, direct, matrices, polygons | `src/dromic/_rhumb_numpy.py`, `_rhumb_scalar.py`, `_rhumb_array_api.py`, `_rhumb_area.py` | `_rhumb_numba.py`, `dromic/numba.py` | `dromic-core/src/rhumb/{scalar,batch,matrix,polygon}.rs` | `tests/test_oracle_scale.py` (1.2M pairs), `tests/test_rhumb_polygon.py` |
| Geodesic inverse, direct, lines, polygons | `src/dromic/_geodesic_numpy.py`, `_geodesic_array_api.py`, `_geodesic.py`, `_lines.py` (optional `pyproj.Geod`) | Delegates to active geodesic backend | `dromic-core/src/geodesic/{scalar,simd,batch,line,polygon,matrix}.rs` | `tests/test_rust_geodesic.py` (1.2M pairs), `tests/test_geodesic_numpy_and_array_api.py` |
| Ellipsoidal loxodrome–orthodrome intersections (all 4 modes) | `src/dromic/_rhumb_geodesic_intersect.py`, `_geodesic.py` | Delegates to active backend | `dromic-core/src/geometry/rhumb_geodesic.rs` | `tests/test_rhumb_geodesic_intersect.py`, `paper/differential_test.py`, `paper/run_experiments.py` ($264\,713$ cases) |
| Cross-track, geodesic intersections & nearest-on-path | `src/dromic/_geodesic.py`, `_lines.py` | NumPy + active geodesic backend | `dromic-core/src/geometry/{intersect,cross_track,nearest_path}.rs`, `nearest_rhumb.rs` | `tests/test_v03_moat.py`, `tests/test_v04_moat.py` |
| `RhumbPointTable` & ECEF prefiltering | `src/dromic/_lines.py` | `_rhumb_numba.py` | `dromic-core/src/table.rs` | `tests/test_routing_lines.py` |
| Zero-dependency GeoArrow / Arrow C Data & Stream interop | `src/dromic/_interop.py` (`from_lonlat`, `to_lonlat`, `to_geoarrow`) | Shared Python interop | Zero-copy `float64` buffer extraction | `tests/test_geoarrow_interop.py`, `tests/test_v04_moat.py` |
| Concurrency & free-threading (`3.14t`/`3.15t`) | `src/dromic/_pool.py` (shared TLS pool, fork-safe) | `numba.prange` (`threshold=2048`) | Rayon (`gil_used = false`, fork-safe under `threads=1`) | `tests/test_rust_backend.py` |

### Execution Notes

- **Zero-Dependency Core & Standalone Rust Crate:** Core `dromic` (`v0.9.0`) requires only `numpy>=2.0` (all rhumb, Karney geodesic, polygon, loxodrome–orthodrome intersection, and GeoArrow/Arrow C Data & Stream operations execute with zero `pyproj` dependency), while `dromic-core` is a standalone `#![no_std]` + `libm`-compatible Rust crate (`#![deny(unsafe_code)]` outside minimal `simd::arch` intrinsic wrappers).
- **Scalar and Tiny-Batch Fast Paths:** Pure-Python stdlib `math` kernels (`_rhumb_scalar.py`, `_geodesic_numpy.py`, `_rhumb_geodesic_intersect.py`) handle $N = 1$, tiny 1-D batches ($N \le 50$ inverse / $N \le 60$ direct), tiny fan-outs ($K \le 48$), and tiny polylines ($M \le 48$) without NumPy dispatch overhead; `dromic.rust` exposes direct `METH_FASTCALL` scalar entrypoints directly into `dromic-core`.
- **Cache-Tiled NumPy and Threading:** `_rhumb_numpy.py` and `_geodesic_numpy.py` process cache-friendly 16K tiles (with thread-local scratch buffers in `_rhumb_numpy.py`) and dispatch tile-aligned chunks over the shared lazy bounded `ThreadPoolExecutor` (`_pool.py`) with $0\ \mathrm{ULP}$ single- vs. multi-thread parity.
- **Python Array API (2023.12) and Reverse-Mode Autodiff:** Both `_rhumb_array_api.py` and `_geodesic_array_api.py` are 100% functional (zero in-place operations, zero host syncs), using double-`where` safe singular primitives, branchless Cardano/trigonometric `Astroid` + 12-iteration masked Newton for geodesics, and pre-loop state sanitization so `jax.grad` and `torch.autograd` produce zero `NaN` gradients on all singular inputs.
- **Atomic Lock-Free Backend Snapshots:** `_lines.py`, `_ellipsoid.py`, and `_geodesic.py` publish immutable `_BackendBundle`, `_LinesBundle`, `_EllipsoidBundle`, and `_GeodesicBundle` snapshots under `_BACKEND_LOCK`, keeping pure-NumPy, Numba, `pyproj`, and Rust hook dispatch thread-safe under free-threaded Python (`Py_GIL_DISABLED`).

---

## References

1. C. F. F. Karney, *"On auxiliary latitudes,"* Survey Review **56**(395), 165–180 (2024), [`doi:10.1080/00396265.2023.2217604`](https://doi.org/10.1080/00396265.2023.2217604), [`arXiv:2212.05818`](https://arxiv.org/abs/2212.05818).
2. C. F. F. Karney, *"The area of rhumb polygons,"* Studia Geophysica et Geodaetica **68**(3–4), 99–120 (2024), [`doi:10.1007/s11200-024-0709-z`](https://doi.org/10.1007/s11200-024-0709-z), [`arXiv:2303.03219`](https://arxiv.org/abs/2303.03219).
3. C. F. F. Karney, *"Algorithms for geodesics,"* Journal of Geodesy **87**(1), 43–55 (2013), [`doi:10.1007/s00190-012-0578-z`](https://doi.org/10.1007/s00190-012-0578-z).
4. A. Schur, *"Über die Schwarzsche Extremaleigenschaft des Kreises unter den Kurven konstanter Krümmung,"* Mathematische Annalen **83**, 143–148 (1921).
5. L. E. Sjöberg, *"Intersections on the sphere and ellipsoid,"* Journal of Geodesy **76**(2), 115–120 (2002), [`doi:10.1007/s00190-001-0230-9`](https://doi.org/10.1007/s00190-001-0230-9).
6. L. E. Sjöberg, *"Geodetic intersection on the ellipsoid,"* Journal of Geodesy **82**(9), 565–567 (2008), [`doi:10.1007/s00190-007-0205-3`](https://doi.org/10.1007/s00190-007-0205-3).
7. L. E. Sjöberg, *"Solutions to the ellipsoidal Clairaut constant and the inverse geodetic problem by numerical integration,"* Journal of Geodetic Science **2**(3), 162–171 (2012), [`doi:10.2478/v10156-011-0037-4`](https://doi.org/10.2478/v10156-011-0037-4).
8. J. Alexander, *"Loxodromes: A rhumb way to go,"* Mathematics Magazine **77**(5), 349–356 (2004), [`doi:10.1080/0025570X.2004.11953279`](https://doi.org/10.1080/0025570X.2004.11953279).
9. J. P. Snyder, *"Map Projections—A Working Manual,"* U.S. Geological Survey Professional Paper 1395, U.S. Government Printing Office, Washington, DC (1987).
10. C. F. F. Karney, *"Geodesic intersections,"* Journal of Surveying Engineering **150**(3), 04024005 (2024), [`doi:10.1061/JSUED2.SUENG-1483`](https://doi.org/10.1061/JSUED2.SUENG-1483), [`arXiv:2308.00495`](https://arxiv.org/abs/2308.00495).
11. C. F. F. Karney, *GeographicLib, Version 2.4* (2024), [`github.com/geographiclib/geographiclib`](https://github.com/geographiclib/geographiclib) (MIT License; `AuxAngle.hpp`, `AuxLatitude.cpp`, `DAuxLatitude.cpp`, `Math.hpp`, `Rhumb.cpp`, `Geodesic.cpp`, `geodesic.c`, `PolygonArea.cpp`).
12. T. J. Dekker, *"A floating-point technique for extending the available precision,"* Numerische Mathematik **18**(3), 224–242 (1971), [`doi:10.1007/BF01397083`](https://doi.org/10.1007/BF01397083).
13. that-github-user, *"Ellipsoidal Loxodrome–Orthodrome Intersections via Clairaut Critical-Point Partitioning and Unwrapped Mercator Coordinates,"* Zenodo (December 15, 2026), [`doi:10.5281/zenodo.25254504`](https://doi.org/10.5281/zenodo.25254504), [`paper/loxodrome_orthodrome_intersection.tex`](https://github.com/that-github-user/dromic/blob/main/paper/loxodrome_orthodrome_intersection.tex) / [PDF](https://that-github-user.github.io/dromic/paper/loxodrome_orthodrome_intersection.pdf).
