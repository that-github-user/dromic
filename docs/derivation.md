# Mathematical Formulation and Algorithmic Derivation

This document presents the mathematical formulation of the ellipsoidal rhumb-line (loxodrome), geodesic (orthodrome), and spatial geometry solvers implemented in `dromic`, together with their numerical conditioning guarantees and module-level provenance. All series coefficients are derived symbolically from first principles in exact rational arithmetic (`fractions.Fraction`) and verified bit-for-bit against both Python and Rust implementations by `scripts/derive_coeffs.py --check`.

## Scope and Contributions

The foundational ellipsoidal rhumb-line, rhumb-polygon, and geodesic formulations in Sections 1–5.1 faithfully implement the sixth-order auxiliary-latitude series, divided-difference Clenshaw recurrences, sixth-order rhumb-area Fourier integrals, geodesic integral tables, near-antipodal `Astroid` starter, and 106-bit compensated polygon-area accumulation of Karney and GeographicLib v2.4 [1–3], together with Schur's Bow Lemma [4] for curves of bounded curvature.

Within that foundation, `dromic` contributes five applied-mathematical and algorithmic extensions documented in Sections 5.2, 5.3, 6, and 7:

1. **Exact Ellipsoidal Loxodrome–Orthodrome (Rhumb–Geodesic) Intersection via Mercator Curvature and Clairaut Critical-Point Partitioning (Section 6.3):** Establishing the exact ellipsoidal Mercator geodesic curvature identity and proving a sharp $\le 3$ crossing bound for non-collinear shortest finite segments across the equatorial inflection point; partitioning the search interval at exact closed-form Clairaut critical points $\cos\sigma = \tan\alpha_0\cot\alpha_r$ so the singularity-free sheet residual $F_k(s_g)$ is strictly monotone on every subinterval with exact analytical derivative $F_k'(s_g) = \sin(\alpha(s_g) - \alpha_r) / (a\cos\beta(s_g))$; and bounding tightly wound near-parallel spirals in $O(1)$ Mercator sheets.
2. **Pure-Functional Differentiable Array API Karney (2013) Geodesics and Rhumb Solvers (Sections 5.3 and 7):** Strictly functional Python Array API 2023.12 engines featuring a branchless closed-form Cardano/trigonometric `Astroid` cubic resolvent, fixed-count 12-iteration masked Karney Newton with division-free bisection safeguards, and double-`where` singular and state-sanitization VJP guards that guarantee zero `NaN` reverse-mode automatic-differentiation gradients across all coordinate singularities.
3. **Lockstep Cross-ISA SIMD Reformulation of Karney (2013) Geodesics (Section 5.2):** Combining a fused reduced-length Clenshaw series $D_l(\varepsilon) = A_1 C_{1l}(\varepsilon) - A_2 C_{2l}(\varepsilon)$, trigonometric-free homogeneous unit-vector Newton rotations, paired Montgomery batch inversion, and 80-digit-verified minimax transcendentals ($\le 0.583\ \mathrm{ULP}$) achieves $0\ \mathrm{ULP}$ bit-identity across `Scalar`, `NEON`, `AVX2+FMA`, and `AVX-512` at `float64` precision.
4. **Zero-False-Pruning Ellipsoidal Polyline Bounds (Section 6.4):** Synthesizing the exact 3-D prolate-spheroid locus of a rectifiable curve of length $L$ with Schur's Bow Lemma ($R_{\min} = b^2 / a$) yields a closed-form ECEF sagitta lower bound for geodesic polylines (without evaluating geodesic inverse distances on pruned legs) and an exact leg-length sagitta bound for spiraling polar rhumb polylines.
5. **Edge-Case Safeguards for Derived Ellipsoidal Geometry (Sections 6.1–6.2):** Combining Gauss-Lemma cross-track stationarity with an explicit nearer-endpoint trans-oceanic clamping rule and a $10^{-12}\ \mathrm{rad}$ oblique-spiral polar pullback, alongside 3-D ECEF great-circle collinearity rejection (invariant to polar longitude degeneracy) and a roundoff-scaled tangent-plane Newton gate for geodesic line and finite-segment intersections.

---

## Notation and Reference Quantities

Internal analytical quantities ($\phi, \beta, \chi, \mu, \xi, \lambda, \Lambda_g, \alpha, \sigma, \omega$) are expressed in **radians** throughout; degree-valued API inputs and outputs are distinguished explicitly by the subscript $\mathrm{deg}$ (e.g., $\phi_{\mathrm{deg}}, \lambda_{\mathrm{deg}}, \alpha_{\mathrm{deg}}, \Delta\lambda_{\mathrm{deg}}$).

| Symbol | Definition | WGS84 Value / Domain |
| :--- | :--- | :--- |
| $a,\; b$ | Equatorial semi-major axis and polar semi-minor axis | $a = 6\,378\,137.0\ \mathrm{m}$ |
| $f$ | Flattening of the reference ellipsoid of revolution | $1/f = 298.257223563$, $\lvert f \rvert \le 0.01$ |
| $e^2,\; e'^2$ | First and second squared eccentricities | $e^2 \approx 6.69437999014 \times 10^{-3}$ |
| $n$ | Third flattening | $n \approx 1.67922038638 \times 10^{-3}$ |
| $R_q$ | Rectifying radius of the meridian ellipse | $R_q \approx 6\,367\,449.145823415\ \mathrm{m}$ |
| $c^2,\; A_0$ | Authalic radius squared and total ellipsoid surface area $4\pi c^2$ | $c^2 \approx 4.0589732499 \times 10^{13}\ \mathrm{m}^2$, $A_0 \approx 5.1006562172 \times 10^{14}\ \mathrm{m}^2$ |
| $R_1,\; R_{\min}$ | IUGG mean radius $(2a + b)/3$ and polar radius of curvature $b^2/a$ | $R_1 \approx 6\,371\,008.7714\ \mathrm{m}$, $R_{\min} \approx 6\,335\,439.327\ \mathrm{m}$ |
| $\phi,\; \beta,\; \chi,\; \mu,\; \xi$ | Geodetic, parametric (reduced), conformal, rectifying, and authalic latitudes | $[-\pi/2,\; +\pi/2]\ \mathrm{rad}$ |
| $\psi$ | Isometric latitude, $\psi = \operatorname{asinh}(\tan\chi)$ | $(-\infty,\; +\infty)$ |
| $(y_\eta,\; x_\eta)$ | Unit-vector (`AuxAngle`) representation $(\sin\eta,\; \cos\eta)$ of latitude $\eta$ | $y_\eta^2 + x_\eta^2 = 1$, $x_\eta \ge 0$ |
| $\lambda,\; \lambda_{12},\; \Lambda_g$ | Wrapped longitude, shortest longitude difference, and unwrapped geodesic longitude | $\lambda \in [-\pi,\; \pi)$, $\lambda_{12} \in [-\pi,\; \pi]$, $\Lambda_g \in (-\infty,\; +\infty)$ |
| $\alpha,\; \alpha_0,\; \alpha_1,\; \alpha_2$ | Forward azimuth (clockwise from true North) and equatorial azimuth $\alpha_0$ | $[0,\; 2\pi)\ \mathrm{rad}$ |
| $\sigma,\; \omega$ | Spherical arc length and spherical longitude on the auxiliary sphere | $\sigma \in (-\infty,\; +\infty)\ \mathrm{rad}$ |
| $k_{\mathrm{geod}}^2,\; \varepsilon$ | Geodesic equatorial parameter $e'^2\cos^2\alpha_0$ and Karney expansion parameter | $\lvert \varepsilon \rvert \ll 1$ |
| $s,\; s_{12},\; s_g,\; s_r,\; m_{12},\; L$ | Ellipsoidal arc length, leg length, geodesic/rhumb arc lengths, reduced length, segment length | meters ($\mathrm{m}$) |
| $S_{12}$ | Signed ellipsoidal area under a geodesic or rhumb segment | square meters ($\mathrm{m}^2$) |
| $\varepsilon_m$ | IEEE 754 binary64 machine epsilon | $2^{-52} \approx 2.220446 \times 10^{-16}$ |

---

## 1. Reference Ellipsoid Geometry and Sixth-Order Series

An ellipsoid of revolution is parameterized by its equatorial radius $a > 0$ and flattening $f$ ($\lvert f \rvert \le 0.01$, encompassing oblate, spherical, and prolate bodies). Following Karney [1], the derived ellipsoid parameters are defined as:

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

The third flattening $n$ yields symmetric series expansions for both oblate ($f > 0$) and prolate ($f < 0$) ellipsoids. The rectifying radius $R_q$, defined such that the quarter-meridian arc length equals $\tfrac{\pi}{2} R_q$, is evaluated to $O(n^8)$ [1, Eq. (24)]:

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

**Truncation Error and Spherical Limit.** On WGS84, $a n^7 \approx 0.24\ \mathrm{picometers} \ll 1\ \mathrm{nanometer}$ ($10^{-9}\ \mathrm{m}$), so sixth-order truncation lies more than four orders of magnitude below a single IEEE 754 `float64` unit in the last place (ULP) at planetary distances ($1\ \mathrm{ULP} \approx 3.73\ \mathrm{nanometers}$ at $20\,000\ \mathrm{km}$), eliminating elliptic integrals and iterative inversions entirely. Across arbitrary ellipsoids with $\lvert f \rvert \le 0.01$, $O(n^6)$ truncation remains bounded within $68.9\ \mathrm{nanometers}$. In the exact spherical limit ($f = 0$), all coefficients vanish identically ($\chi = \mu = \xi = \phi$ and $R_q = c = a$), and both rhumb and geodesic solvers dispatch to exact Clenshaw-free spherical paths.

---

## 2. Degree-Exact Trigonometry and Error-Free Angle Reduction

Standard radian conversion $\phi_{\mathrm{deg}} \mapsto \phi_{\mathrm{deg}} \cdot \frac{\pi}{180}$ loses up to 11 significand bits near the poles ($\lvert \phi_{\mathrm{deg}} \rvert \to 90^\circ$) because $\pi/2$ is inexact in binary floating-point. To retain full 53-bit precision up to the poles and exact symmetries at cardinal bearings, `dromic` adopts the degree-exact primitives of GeographicLib [1].

### 2.1 Co-Latitude Folding (`sincosd_lat`)

For $\phi_{\mathrm{deg}} \in [-90^\circ, 90^\circ]$, latitudes with $\lvert \phi_{\mathrm{deg}} \rvert > 45^\circ$ are evaluated through exact co-latitude reduction, defining the operator $\operatorname{sincosd}_{\mathrm{lat}}(\phi_{\mathrm{deg}}) = (\sin\phi,\; \cos\phi)$:

$$
(\sin\phi,\; \cos\phi) =
\begin{cases}
\bigl(\sin(\phi_{\mathrm{deg}}\tfrac{\pi}{180}),\; \cos(\phi_{\mathrm{deg}}\tfrac{\pi}{180})\bigr), & \lvert \phi_{\mathrm{deg}} \rvert \le 45^\circ, \\[6pt]
\bigl(\operatorname{sgn}(\phi_{\mathrm{deg}})\cos\theta,\; \sin\theta\bigr), & \lvert \phi_{\mathrm{deg}} \rvert > 45^\circ,
\end{cases}
\tag{4}
$$

where $\theta = (90^\circ - \lvert \phi_{\mathrm{deg}} \rvert)\tfrac{\pi}{180}$ is the co-latitude in radians. This guarantees $\cos(\pm 90^\circ) = 0$ identically and preserves all 53 mantissa bits of $\cos\phi$ down to $(90 - 10^{-10})^\circ$.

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

The base factor $\operatorname{dsinc}(h) = \sin(h)/h$ is evaluated algebraically as $(y_{\eta 2} x_{\eta 1} - y_{\eta 1} x_{\eta 2})/h$ for $\lvert h \rvert \ge 0.05$ and by its sixth-order Maclaurin polynomial $1 - \tfrac{h^2}{6} + \tfrac{h^4}{120} - \tfrac{h^6}{5040}$ for $\lvert h \rvert < 0.05$, transitioning smoothly to the exact derivative $S'(\eta_1)$ as $h \to 0$. The same $2 \times 2$ matrix recurrence evaluates even-cosine divided differences $\Delta[C](\eta_1, \eta_2)$ for rhumb polygon areas (Section 4.3) by finalizing with $\tfrac{1}{2}(\bar{u}\,\Delta b_1 + (\Delta u)\,\bar{b}_1) - \Delta b_2$.

---

## 4. Ellipsoidal Rhumb-Line (Loxodrome) Solvers

A rhumb line (loxodrome) maintains a constant azimuth $\alpha_{12}$ with respect to all meridians, obeying $d\lambda / d\psi = \tan\alpha_{12}$ and $ds = R_q\,\sec\alpha_{12}\,d\mu$.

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

**Step 4 — Azimuth and Piecewise-Exact Distance.** The degree-valued course $\alpha_{12,\mathrm{deg}} \in [0^\circ, 360^\circ)$ and surface distance $s_{12}$ separate into exact parallel, polar, and general oblique branches:

$$
\alpha_{12,\mathrm{deg}} = \operatorname{atan2d}(\lambda_{12},\; \psi_{12}) \bmod 360^\circ
\tag{13a}
$$

$$
s_{12} =
\begin{cases}
\dfrac{a\,x_{\phi 1}}{\sqrt{1 - e^2 y_{\phi 1}^2}}\,\lvert \lambda_{12} \rvert, & \lvert \phi_{12} \rvert < 10^{-100} \;\text{ or }\; \psi_{12} = 0 \quad \text{(parallel)}, \\[10pt]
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

**Step 2 — Pole-Overshoot Guard.** With $\mu_1 = \operatorname{atan2}(y_{\mu 1}, x_{\mu 1})$, compare $\mu_2 = \mu_1 + \mu_{12}$ against the polar tolerance $\tfrac{\pi}{2} + 4\varepsilon_m$ (using a fast interior chord bound to bypass `atan2` on non-polar legs). Legs with $\lvert \mu_2 \rvert > \tfrac{\pi}{2} + 4\varepsilon_m$ return $(\mathrm{NaN}, \mathrm{NaN})$. Landings within $4\varepsilon_m$ ($\approx 5.65\ \mathrm{nanometers}$) clamp to $\phi_{2,\mathrm{deg}} = \pm 90^\circ$, preserving $\lambda_{2,\mathrm{deg}} = \operatorname{wrap}_{180}(\lambda_{1,\mathrm{deg}})$ on meridians ($s_\alpha = 0$) and returning $\lambda_{2,\mathrm{deg}} = \mathrm{NaN}$ on oblique polar spirals.

**Step 3 — Destination Latitude and Longitude.** Rotate $(y_{\mu 1}, x_{\mu 1})$ by $(\sin\mu_{12}, \cos\mu_{12})$ with one-step Newton renormalization $(y_{\mu 2}, x_{\mu 2}) \mapsto (y_{\mu 2}, x_{\mu 2})\bigl(\tfrac{3}{2} - \tfrac{1}{2}(y_{\mu 2}^2 + x_{\mu 2}^2)\bigr)$, convert $\mu_2 \to \phi_2$ via $C_{\phi\mu}$ and $\mu_i \to \chi_i$ via $C_{\chi\mu}$, evaluate $\chi_{12} = \mu_{12}(1 + \Delta[S_{\chi\mu}](\mu_1, \mu_2))$ and $\psi_{12}$ via Eq. (12), and update longitude via:

$$
\lambda_{12} =
\begin{cases}
\dfrac{s_{12}\,s_\alpha\,\sqrt{1 - e^2 y_{\phi 1}^2}}{a\,x_{\phi 1}}, & c_\alpha = 0 \;\text{ or }\; \lvert \mu_{12} \rvert < 10^{-100}, \\[10pt]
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
\dfrac{1}{2}\!\left(a^2 + b^2\,\dfrac{\operatorname{atanh}\sqrt{e^2}}{\sqrt{e^2}}\right), & f > 0 \quad \text{(oblate)}, \\[10pt]
a^2, & f = 0 \quad \text{(sphere)}, \\[6pt]
\dfrac{1}{2}\!\left(a^2 + b^2\,\dfrac{\arctan\sqrt{-e^2}}{\sqrt{-e^2}}\right), & f < 0 \quad \text{(prolate)},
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

**Sixth-Order Fourier Integral Expansion.** Observing that $\frac{d}{d\psi}\ln\cosh\psi = \tanh\psi = \sin\chi$ (and $\ln\cosh\psi = \ln\sec\chi$), Karney [2] decomposes $P(\psi)$ into its exact spherical antiderivative plus a rapidly convergent even cosine series in conformal latitude $\chi$:

$$
P(\psi) = \ln\cosh\psi + \sum_{l=1}^{6} R_l(n)\,\cos(2l\chi)
\tag{18a}
$$

$$
R_l(n) = \sum_{j=l}^{6} r_{l,j}\,n^j \qquad (l = 1, \dots, 6)
\tag{18b}
$$

with leading term $R_1(n) = -\tfrac{1}{3}n + \tfrac{22}{45}n^2 - \tfrac{356}{945}n^3 + \dots$. Every rational entry $r_{l,j} \in \mathbb{Q}$ in `RHUMB_AREA_R_EXACT` is derived symbolically from first principles in `scripts/derive_coeffs.py --check` and verified bit-for-bit against both Python (`src/dromic/_rhumb_area.py`) and Rust (`rust/crates/dromic-core/src/rhumb/polygon.rs`).

**Cancellation-Free Divided-Difference Evaluation.** Applying Eq. (17b) to Eq. (18a) splits $\langle \sin\xi \rangle_{12}$ into a spherical divided difference $p_0(\psi_1, \psi_2)$ and an ellipsoidal even-cosine divided difference:

$$
\langle \sin\xi \rangle_{12} = p_0(\psi_1, \psi_2) + \frac{\chi_{12}}{\psi_{12}}\,\Delta[C_R](\chi_1, \chi_2)
\tag{19a}
$$

Letting $\bar{\psi} = \tfrac{1}{2}(\psi_1 + \psi_2)$ and $\delta = \tfrac{1}{2}\psi_{12}$, the hyperbolic identity $\ln\cosh(\bar{\psi} + \delta) - \ln\cosh(\bar{\psi} - \delta) = 2\operatorname{atanh}(\tanh\bar{\psi}\tanh\delta)$ eliminates cancellation for both closely spaced latitudes ($\delta \to 0$) and equator-symmetric edges ($\bar{\psi} \to 0$):

$$
p_0(\psi_1, \psi_2) = \frac{\operatorname{atanh}\!\bigl(\tanh\bar{\psi}\,\tanh\delta\bigr)}{\delta}
\tag{19b}
$$

with exact limit $p_0(\psi_1, \psi_1) = \sin\chi_1$ on parallels ($\psi_{12} = 0$). Whenever both $\lvert \bar{\psi} \rvert$ and $\lvert \delta \rvert$ are large (so $\lvert \tanh\bar{\psi}\tanh\delta \rvert$ approaches $1$), overflow is avoided via the exact asymptotic splitting:

$$
\ln\cosh\psi = \lvert \psi \rvert + \ln\!\bigl(1 + e^{-2\lvert \psi \rvert}\bigr) - \ln 2
\tag{19c}
$$

evaluated with `log1p(exp(-2 * |psi|))`. The ellipsoidal correction $\Delta[C_R](\chi_1, \chi_2) = \sum_{l=1}^{6} R_l(n)\,\bigl(\cos(2l\chi_2) - \cos(2l\chi_1)\bigr) / \chi_{12}$ is evaluated by the even-cosine $2 \times 2$ divided-difference Clenshaw recurrence (`dclenshaw_cos6`, Section 3.2), transitioning smoothly on parallels ($\psi_{12} = 0$, where $\lim_{\psi_{12}\to 0} \chi_{12}/\psi_{12} = \cos\chi_1$) to $\cos\chi_1 \sum_{l=1}^{6} (-2l\,R_l(n))\sin(2l\chi_1)$. In the spherical limit ($f = 0$), $R_l \equiv 0$ and the Clenshaw pass is skipped identically.

**Polar Conditioning, Compensated Accumulation, and Winding Parity.**
- *Pole-touching edges* ($\cos\chi_1 = 0$ or $\cos\chi_2 = 0$) carry exact polar lune contributions ($\langle \sin\xi \rangle_{12} = \pm 1$, or $0$ for pole-to-pole edges). For single-hemisphere high-latitude closed polygons (all $\phi_{i,\mathrm{deg}} > 45^\circ$ or all $\phi_{i,\mathrm{deg}} < -45^\circ$), the Python kernel shifts the integrand directly by $s_{\mathrm{shift}} = \pm 1$ using $p_0(\psi_1, \psi_2) - s_{\mathrm{shift}}$ expressed in $\operatorname{expm1}(-2\lvert\psi_{12}\rvert)$ and $\cos^2\chi / (1 + \lvert\sin\chi\rvert)^2$, avoiding 14-digit cancellation against $\pm 2\pi c^2$.
- *Compensated summation and winding parity:* Edge areas $S_{12}$ and rhumb lengths $s_{12}$ are summed in 106-bit Dekker/Shewchuk error-free `Accumulator` arithmetic, while prime-meridian ($\lambda = 0$) transits count enclosure parity. For unshifted polygons with odd transit count, Karney's hemisphere adjustment $\pm\tfrac{1}{2}A_0$ is applied before reducing modulo $A_0$ and negating for counter-clockwise positive area in $(-A_0/2,\; A_0/2]$ (matching `geodesic_polygon_area_perimeter` conventions: $M \le 1 \mapsto (0, 0)$, $M = 2 \mapsto (0, 2s_{12})$, invalid vertex $\mapsto (\mathrm{NaN}, \mathrm{NaN})$). Across global, tiny ($0.5\ \mathrm{m}^2$), antimeridian, polar-cap, and custom-ellipsoid polygons, areas match 65-digit Gauss-Legendre quadrature to $< 10^{-2}\ \mathrm{m}^2$.

---

## 5. Ellipsoidal Geodesic (Orthodrome) Solver

`dromic` provides three interchangeable Karney (2013) [3] CPU geodesic backends plus a pure-functional Array API engine:
1. **Pure-Python / NumPy (`get_geodesic_backend() == "numpy"`):** Zero-`pyproj` exact scalar `math` and L2-tiled (`TILE = 16_384`) vectorized NumPy implementation (`src/dromic/_geodesic_numpy.py`), active by default whenever neither `dromic-rs` nor `pyproj` is installed (or explicitly via `set_backend("numpy")` / `set_geodesic_backend("numpy")`).
2. **Optional `pyproj.Geod` (`"pyproj"`):** Delegates strictly to public `pyproj.Geod` methods (GeographicLib C, lazily imported on first geodesic call) when `dromic[pyproj]` is installed.
3. **Optional Native Rust Multi-ISA SIMD (`"rust"`):** Automatically active on import whenever `dromic-rs` is installed, executing all geodesic, polygon, matrix, and spatial queries natively in pure Rust SIMD with zero `pyproj` import.
4. **Python Array API (`src/dromic/_geodesic_array_api.py`):** Automatic pure-functional dispatch for JAX, PyTorch, CuPy, Dask, and `array-api-strict` tensors (Section 5.3).

### 5.1 Auxiliary-Sphere Mapping and Order-6 Integral Series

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

All eight exact rational coefficient tables ($A_1 - 1$, $A_2 - 1$, $C_1$, $C'_1$, $C_2$, $A_3$, $A_3$-factored $C_3$, and $C_4$) are symbolically derived from first principles and verified bit-for-bit against `rust/crates/dromic-core/src/geodesic/constants.rs` by `scripts/derive_coeffs.py --check`.

- **Near-Antipodal Inverse Convergence (`Astroid`).** For near-antipodal pairs where the spherical starter fails, the solver finds the positive real root $\kappa$ of Karney's depressed quartic $\kappa^4 + 2\kappa^3 - (x_a^2 + y_a^2 - 1)\kappa^2 - 2y_a^2\kappa - y_a^2 = 0$ in reduced astroid coordinates $(x_a, y_a)$ analytically via its cubic resolvent [3, Section 5] to initialize Newton iteration on $\lambda_{12}(\alpha_1)$, guaranteeing machine-precision convergence across all antipodal geometries.
- **Polygon Area Accumulation.** `GeodPolygonArea` (both Rust and pure-NumPy) accumulates both the ellipsoidal area terms (from Eq. (21g)) and spherical excess terms using 106-bit Dekker/Shewchuk error-free `Accumulator` arithmetic, preventing catastrophic cancellation on small or high-vertex polygons.

### 5.2 Multi-ISA SIMD Reformulation and Transcendental Error Envelope

The native Rust engine compiles portable vector kernels for `AVX-512` (8-lane), `AVX2+FMA` (4-lane), `ARM NEON` (2-lane), and `Scalar` (1-lane) using identical FMA arithmetic so results are bit-identical ($0\ \mathrm{ULP}$) across ISAs and between single-threaded and multi-core Rayon runs.

**Bounded-Domain Remez/Estrin Transcendentals.** `sincos`, `tan`, `ln`, `asinh`, and `atan2` operate on folded bounded domains using 80-digit-verified minimax polynomials (`scripts/derive_simd_coeffs.py --check`), achieving $\le 0.583\ \mathrm{ULP}$ max error across $1\,048\,576$-point sweeps against a 106-bit double-double oracle.

**Branchless SIMD Geodesic Direct.** Evaluates FMA Clenshaw recurrences on $C_1, C'_1, C_2, C_3$ without lane branching, falling back per-lane to the exact scalar kernel only when $\lvert \phi_{1,\mathrm{deg}} \rvert > 89.9^\circ$, $\lvert \lambda_{1,\mathrm{deg}} \rvert > 360^\circ$, $\lvert \alpha_{1,\mathrm{deg}} \rvert > 360^\circ$, $s_{12} = 0$, $\lvert s_{12} \rvert > 4b$, or inputs are non-finite.

**Lockstep Masked-Newton SIMD Geodesic Inverse.** Fast-path lanes ($\sin\sigma_{12} \ge 10^{-4}$, non-antipodal, non-polar, non-equatorial) execute a lockstep masked Newton loop on the longitude residual $v = \lambda_{12}(\alpha_1) - \lambda_{12}^{\mathrm{target}}$ (with seamless masked scalar `Astroid` fallback on excluded lanes). Two algebraic reductions eliminate redundant Clenshaw work and transcendental calls inside the iteration:

**Fused Reduced-Length Clenshaw Series.** Evaluating $J_{12} = I_1(\sigma_2) - I_1(\sigma_1) - \bigl(I_2(\sigma_2) - I_2(\sigma_1)\bigr)$ for $m_{12}$ combines Eqs. (21a) and (21c) into a single sixth-order Clenshaw series with coefficients

$$
D_l(\varepsilon) = A_1\,C_{1l}(\varepsilon) - A_2\,C_{2l}(\varepsilon) \qquad (l = 1, \dots, 6)
\tag{23}
$$

halving the Clenshaw work per Newton step while paired `atan2` calls share a single SIMD division via two-way Montgomery batch inversion.

**Homogeneous Trigonometric-Free Newton Rotation.** Writing the Newton increment $\Delta\alpha_1 = p / q$ in homogeneous numerator/denominator form eliminates `sin`/`cos` and division from the angle update:

$$
p = -v\cos\beta_2\cos\alpha_2
\tag{24a}
$$

$$
q = (1 - f)\frac{m_{12}}{b}
\tag{24b}
$$

$$
(\sin\alpha_1,\; \cos\alpha_1) \;\leftarrow\; \frac{\bigl(q\sin\alpha_1 + p\cos\alpha_1,\; q\cos\alpha_1 - p\sin\alpha_1\bigr)}{\sqrt{(q\sin\alpha_1 + p\cos\alpha_1)^2 + (q\cos\alpha_1 - p\sin\alpha_1)^2}}
\tag{24c}
$$

Active lanes retire as soon as $\lvert v \rvert \le 10^{-13}$ and $\lvert p \rvert \le 10^{-12} q$ (or $\lvert v \rvert \le 10^{-10}$ and $\lvert p \rvert \le 10^{-10} q$ away from near-antipodal turning points where $\cos\beta_2\cos\alpha_2$ is well-conditioned), typically converging in 2–3 iterations.

### 5.3 Pure-Functional Differentiable Array API Geodesic Formulation

To support JIT-compiled accelerators (JAX, PyTorch, CuPy, Dask) and exact reverse-mode automatic differentiation without host synchronization (`.item()`), in-place mutation, or data-dependent control flow, `src/dromic/_geodesic_array_api.py` reformulates Karney (2013) [3] strictly within Python Array API 2023.12 primitives.

**Branchless Closed-Form Astroid Cubic Resolvent.** For near-antipodal lanes ($\cos\sigma_{12}^{(0)} < 0$ and $\sin\sigma_{12}^{(0)} < 6\lvert n \rvert\pi\cos^2\beta_1$), Karney's depressed quartic in astroid coordinates $(x_a, y_a)$ is solved across all lanes simultaneously via its cubic resolvent parameters:

$$
r_a = \frac{x_a^2 + y_a^2 - 1}{6}
\tag{25a}
$$

$$
s_a = \frac{x_a^2\,y_a^2}{4}
\tag{25b}
$$

$$
D_a = s_a\bigl(s_a + 2r_a^3\bigr)
\tag{25c}
$$

The maximal real resolvent root $u_a$ blends the Cardano real cube-root branch ($D_a \ge 0$) and trigonometric *casus irreducibilis* branch ($D_a < 0$) without host branching:

$$
u_a =
\begin{cases}
r_a + t_a + \dfrac{r_a^2}{t_a}, & D_a \ge 0, \\[10pt]
r_a + 2r_a\cos\!\left(\dfrac{1}{3}\operatorname{atan2}\!\bigl(\sqrt{-D_a},\; -(s_a + r_a^3)\bigr)\right), & D_a < 0,
\end{cases}
\tag{25d}
$$

where $t_a = \operatorname{cbrt}\!\bigl(s_a + r_a^3 + \operatorname{sgn}(s_a + r_a^3)\sqrt{D_a}\bigr)$ is evaluated via `xp.pow` when exposed or a 6-step Halley cube-root iteration $t \leftarrow t(t^3 + 2\lvert x \rvert)/(2t^3 + \lvert x \rvert)$ for strict Array API 2023.12 portability. With $v_a = \sqrt{u_a^2 + y_a^2}$, $u_a + v_a$ stabilized as $y_a^2 / (v_a - u_a)$ for $u_a < 0$, and $w_a = (uv_a - y_a^2)/(2v_a)$, the positive quartic root is recovered as:

$$
\kappa = \frac{uv_a}{\sqrt{uv_a + w_a^2} + w_a}
\tag{25e}
$$

**Fixed-Count Masked Newton with Bisection Safeguard.** All oblique lanes execute a fixed unrolled schedule of **12 masked Karney Newton iterations** (`_NEWTON_ITERS = 12`). Bracket updates compare slopes without division via cross-products ($\cos\alpha_1\sin\alpha_{1b} > \cos\alpha_{1b}\sin\alpha_1$), falling back branchlessly to normalized bisection midpoints $\tfrac{1}{2}(\sin\alpha_{1a} + \sin\alpha_{1b},\; \cos\alpha_{1a} + \cos\alpha_{1b})$ whenever a Newton step leaves $(0, \pi)$ or fails derivative positivity.

**Double-`where` Reverse-Mode VJP Guards and State Sanitization.** Under reverse-mode automatic differentiation (`jax.grad`, `torch.autograd`), a naive single `where(m, 0, f(x))` still evaluates the Jacobian of the untaken branch $f(x)$, turning $0 \times \infty$ into `NaN` at singular operands. Every singular primitive therefore masks *both* the inner argument and the outer result:

$$
\operatorname{safeSqrt}(v) = \operatorname{where}\!\Bigl(v \le 0,\; 0,\; \sqrt{\operatorname{where}(v \le 0,\; 1,\; v)}\Bigr)
\tag{26a}
$$

$$
\operatorname{safeDiv}(a, b) = \operatorname{where}\!\Bigl(b = 0,\; 0,\; \frac{a}{\operatorname{where}(b = 0,\; 1,\; b)}\Bigr)
\tag{26b}
$$

$$
\operatorname{safeAtan2}(y, x) = \operatorname{where}\!\Bigl(z,\; 0,\; \operatorname{atan2}\!\bigl(\operatorname{where}(z, 0, y),\; \operatorname{where}(z, 1, x)\bigr)\Bigr)
\tag{26c}
$$

where $z \equiv (y = 0 \land x = 0)$, with analogous double-`where` guards on `hypot`, vector normalization, and `cbrt`. In addition, non-antipodal lanes are sanitized to $O(1)$ dummy coordinates before entering the `Astroid` block (preventing $1/\cos^2\beta_1$ polar overflow), and non-oblique lanes (coincident, polar, meridian, equatorial, and short-line) are substituted with a well-conditioned oblique dummy pair before entering the 12-iteration Newton loop. Across WGS84, spherical, oblate, and prolate ellipsoids ($\lvert f \rvert \le 0.01$), the Array API engine achieves $\le 15\ \mathrm{nanometers}$ distance accuracy in `float64` with zero `NaN` or `Inf` gradients across all singular regimes in both `float64` and `float32`.

---

## 6. Derived Geometric and Spatial Algorithms

### 6.1 Signed Cross-Track and Along-Track Distance

Given a reference track $P_1 \to P_2$ of length $s_{12}$ (initial azimuth $\alpha_{12}$) and a query point $P_3$ (at geodesic distance $s_{13}$ and azimuth $\alpha_{13}$ from $P_1$), the signed cross-track distance $d_{\mathrm{xt}}$ (positive to starboard/right, negative to port/left) and along-track intercept $s^*$ minimize the true WGS84 geodesic distance $r(s) = d_{\mathrm{geod}}(P(s), P_3)$ along the track $P(s)$. By Gauss's Lemma, an interior minimizer satisfies orthogonality between the local track azimuth $\alpha_{\mathrm{track}}(s)$ and the geodesic azimuth from $P(s)$ to $P_3$:

$$
f(s) = \cos\!\bigl(\alpha_{\mathrm{geod}}(P(s) \to P_3) - \alpha_{\mathrm{track}}(s)\bigr) = -\frac{dr}{ds} = 0
\tag{27}
$$

**Geodesic Cross-Track (`geodesic_cross_track`).** For near queries ($s_{13} < 5\,000\ \mathrm{km}$), iteration starts from the spherical projection using the IUGG mean radius $R_1 = (2a + b)/3$:

$$
s_0 = R_1\,\operatorname{atan2}\!\Bigl(\sin(s_{13}/R_1)\cos(\alpha_{13} - \alpha_{12}),\; \cos(s_{13}/R_1)\Bigr)
\tag{28}
$$

augmented by an 8-point global scan over $[-20\,000\ \mathrm{km},\; +20\,000\ \mathrm{km}]$ whenever $s_{13} \ge 5\,000\ \mathrm{km}$ or distance fails to decrease, then refined via safeguarded spherical-Newton and secant-bisection until $\lvert \Delta s \rvert \le 10^{-10}\ \mathrm{m}$.

**Rhumb Cross-Track (`rhumb_cross_track`).** Exact parallels ($\cos\alpha_{12} = 0$) admit the closed-form intercept $\lambda = \lambda_3$. Oblique and meridional loxodromes minimize $d_{\mathrm{geod}}(P(s), P_3)$ along `RhumbLine` bounded to the primary spiral arm ($\lvert \Delta\lambda_{\mathrm{deg}} \rvert \le 180^\circ$) and polar termination interval, applying a $10^{-12}\ \mathrm{rad}$ rectifying-latitude pullback at oblique spiral poles so endpoint longitudes remain finite.

**Trans-Oceanic Segment Clamping (`clamp=True`).** Whenever $s^* \notin [0, s_{12}]$, both endpoint geodesic distances are evaluated explicitly and the nearer endpoint $\min\!\bigl(d_{\mathrm{geod}}(P_1, P_3),\; d_{\mathrm{geod}}(P_2, P_3)\bigr)$ is selected, preventing wraparound errors on segments exceeding $10\,000\ \mathrm{km}$.

### 6.2 Geodesic Line and Finite-Segment Intersection

Given two geodesic rays $(P_1, \alpha_1)$ and $(P_2, \alpha_2)$, unit normal vectors $\mathbf{n}_1, \mathbf{n}_2 \in \mathbb{S}^2$ to their osculating great-circle planes are constructed in 3-D Earth-Centered Earth-Fixed (ECEF) coordinates. Collinear or coincident tracks are rejected uniformly (including polar tracks with distinct longitudes) whenever:

$$
\lVert \mathbf{n}_1 \times \mathbf{n}_2 \rVert_2 \le 10^{-12}
\tag{29}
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
\tag{30}
$$

Iteration terminates under the scale-aware convergence gate:

$$
\lVert \mathbf{r} \rVert_2 \le \max\!\bigl(10^{-9}\ \mathrm{m},\; 2 \times 10^{-15}(\lvert s_1 \rvert + \lvert s_2 \rvert)\bigr)
\tag{31}
$$

with stagnation exit at the `float64` geodesic roundoff floor (approximately $2$ to $6\ \mathrm{nanometers}$ at $10\ \mathrm{Mm}$) and a post-loop gate rejecting residuals $> 10^{-6}\ \mathrm{m}$. For finite segments (`geodesic_segment_intersect`), each segment $P_1 \to P_2$ and $P_3 \to P_4$ is seeded at its geodesic midpoint to halve tangent displacement, applies a 2-seed fallback for near-antipodal ambiguity, accepts crossings within $[-10^{-6}\ \mathrm{m},\; L + 10^{-6}\ \mathrm{m}]$ of both segments (clamping exact endpoints into $[0, L]$), and returns $\mathrm{NaN}$ for missed, degenerate, or overlapping segments.

### 6.3 Ellipsoidal Loxodrome–Orthodrome (Rhumb–Geodesic) Intersection

Unlike two great circles (which intersect at most once in a hemisphere), an ellipsoidal geodesic (orthodrome) and a rhumb line (loxodrome) can intersect **0, 1, 2, or 3 times** even between two shortest finite segments (e.g., an oblique rhumb segment cutting across a trans-equatorial S-curve geodesic) and can wind through arbitrarily many revolutions when the rhumb bearing approaches $\pm 90^\circ$. `dromic` solves both unbounded (`geodesic_rhumb_intersect`) and finite-segment (`geodesic_rhumb_segment_intersect`, `geodesic_rhumb_segment_intersections`) problems on WGS84 and arbitrary ellipsoids ($\lvert f \rvert \le 0.01$) with provable completeness via **Mercator Geodesic Curvature and Clairaut Critical-Point Partitioning**.

**Unwrapped Mercator Parameterization and Exact Geodesic Curvature.** Parameterize a non-meridian, non-equatorial geodesic ($\sin\alpha_0 \neq 0$, $\cos\alpha_0 > 0$) by signed arc length $s_g$ (equivalently auxiliary-sphere arc $\sigma$ measured from its northward equatorial crossing) using `GeodLineState` with continuous **unwrapped** longitude $\Lambda_g(s_g) = \lambda_{g,0} + \Delta\lambda_g(s_g)$, eliminating all $\pm 180^\circ$ branch cuts. Because the parallel radius satisfies $\nu(\phi)\cos\phi = a\cos\phi / \sqrt{1 - e^2\sin^2\phi} = a\cos\beta$ identically on every oblate, spherical, and prolate ellipsoid, and $d\psi = \rho(\phi)\,d\phi / (\nu(\phi)\cos\phi)$, the exact coordinate rates in the conformal Mercator plane $(\Lambda, \psi)$ along the geodesic are:

$$
\frac{d\Lambda_g}{ds_g} = \frac{\sin\alpha(s_g)}{a\cos\beta(s_g)}
\tag{32a}
$$

$$
\frac{d\psi}{ds_g} = \frac{\cos\alpha(s_g)}{a\cos\beta(s_g)}
\tag{32b}
$$

Differentiating Clairaut's invariant $\cos\beta\sin\alpha = \sin\alpha_0$ with respect to $s_g$ and substituting $d\beta / ds_g = (d\beta / d\sigma)/(ds_g / d\sigma) = \cos\alpha / \bigl(a\sqrt{1 - e^2\cos^2\beta}\bigr)$ (where $ds_g / d\sigma = b\sqrt{1 + k_{\mathrm{geod}}^2\sin^2\sigma} = a\sqrt{1 - e^2\cos^2\beta}$) yields the exact **ellipsoidal geodesic azimuth turning rate**:

$$
\frac{d\alpha}{ds_g} = \frac{\sin\alpha_0\,\sin\beta}{a\cos^2\beta\sqrt{1 - e^2\cos^2\beta}}
\tag{33a}
$$

Because $d\Lambda_g / ds_g = \sin\alpha_0 / (a\cos^2\beta)$ never changes sign for $\sin\alpha_0 \neq 0$, the geodesic lifts to a smooth single-valued graph $\psi_g(\Lambda)$ in the Mercator plane with slope $d\psi_g / d\Lambda = \cot\alpha$ and exact second derivative:

$$
\frac{d^2\psi_g}{d\Lambda^2} = -\frac{\cos^2\beta\,\sin\beta}{\sin^2\alpha_0\sqrt{1 - e^2\cos^2\beta}}
\tag{33b}
$$

**Theorem (Sharp Finite-Segment Crossing Bound).** *Any non-collinear pair consisting of a shortest ellipsoidal geodesic segment $\gamma_g$ and a shortest ellipsoidal rhumb segment $\gamma_r$ intersects in at most $3$ distinct points (and at most $2$ points if $\gamma_g$ does not cross the equator in its interior).*

*Proof.* Every non-meridian, non-equatorial shortest geodesic segment spans auxiliary arc $\Delta\sigma \le \pi$, so $\sin\beta = \cos\alpha_0\sin\sigma$ has at most one interior zero (an equatorial crossing). On any single Mercator covering sheet, $\gamma_r$ is an affine line $\psi_r(\Lambda)$ whose second derivative vanishes identically, so the vertical gap $g(\Lambda) = \psi_g(\Lambda) - \psi_r(\Lambda)$ satisfies $g''(\Lambda) = \psi_g''(\Lambda)$ from Eq. (33b). Because $\cos^2\beta / (\sin^2\alpha_0\sqrt{1 - e^2\cos^2\beta}) > 0$ strictly, $\operatorname{sgn}(g''(\Lambda)) = -\operatorname{sgn}(\sin\beta)$:
- If $\gamma_g$ remains within one closed hemisphere, $g''$ has no interior sign change, so by Rolle's theorem $g'$ has at most $1$ zero and $g$ has at most $2$ roots.
- If $\gamma_g$ crosses the equator once in its interior, $g''$ has exactly one interior sign change (a unique equatorial inflection point), so by Rolle's theorem $g'$ has at most $2$ zeros and $g$ has at most $3$ roots.

Finally, because both shortest segments have unwrapped longitude span $\le \pi$, their projections onto the longitude circle $\mathbb{S}^1$ intersect either in the empty set, in a single closed arc lifting to a unique Mercator sheet (yielding $\le 3$ roots), or in the boundary complementary case at their two shared endpoints ($\le 2$ roots). $\square$

In `#![no_std]` Rust (`rust/crates/dromic-core/src/geometry/rhumb_geodesic.rs`), `SegmentIntersections` stores all roots sorted by ascending $s_g$ on the stack with capacity `MAX_SEGMENT_HITS = 6` (twice the sharp bound of $3$).

**Singularity-Free Mercator Sheet Residual and Clairaut Critical-Point Partitioning.** To represent the rhumb line $(\phi_r, \lambda_{r,0}, \alpha_r)$ on Mercator covering sheet $k \in \mathbb{Z}$ with zero $\tan / \cot$ singularities at meridians ($\sin\alpha_r = 0$) or parallels ($\cos\alpha_r = 0$), define the signed Mercator sheet residual:

$$
F_k(s_g) = \cos\alpha_r\bigl(\Lambda_g(s_g) - (\lambda_{r,0} + 2\pi k)\bigr) - \sin\alpha_r\bigl(\psi(\phi(s_g)) - \psi(\phi_r)\bigr)
\tag{34a}
$$

Applying Eqs. (32a)–(32b) gives the exact analytical arc-length derivative (independent of sheet index $k$):

$$
F_k'(s_g) = \frac{\sin\bigl(\alpha(s_g) - \alpha_r\bigr)}{a\cos\beta(s_g)}
\tag{34b}
$$

Converting to the auxiliary-sphere arc parameter $\sigma$ via $ds_g / d\sigma = a\sqrt{1 - e^2\cos^2\beta}$ (evaluated numerically as $a(1 - f)\sqrt{1 + k_{\mathrm{geod}}^2\sin^2\sigma}$ from `GeodLineState`) and substituting $\sin\alpha = \sin\alpha_0 / \cos\beta$, $\cos\alpha = \cos\alpha_0\cos\sigma / \cos\beta$ yields:

$$
\frac{dF_k}{d\sigma} = \frac{\sqrt{1 - e^2\cos^2\beta}}{\cos^2\beta}\bigl(\sin\alpha_0\cos\alpha_r - \cos\alpha_0\sin\alpha_r\cos\sigma\bigr)
\tag{34c}
$$

Because $\sqrt{1 - e^2\cos^2\beta} / \cos^2\beta > 0$ everywhere on a non-meridian geodesic, every critical point $dF_k / d\sigma = 0$ (where the geodesic and rhumb line share an exact local tangent azimuth $\alpha(\sigma) = \alpha_r$ or $\alpha_r + \pi$) satisfies the exact closed-form **Clairaut critical-point equation**:

$$
\cos\sigma = \tan\alpha_0\,\cot\alpha_r
\tag{35}
$$

- If $\lvert \tan\alpha_0\cot\alpha_r \rvert > 1$ (including exact meridional rhumbs $\sin\alpha_r = 0$), $F_k(\sigma)$ is **strictly monotone** across the entire search domain (zero critical points).
- Otherwise, setting $\theta_c = \arccos(\tan\alpha_0\cot\alpha_r) \in [0, \pi]$, the exact critical points are $\sigma_c = 2\pi m \pm \theta_c$ ($m \in \mathbb{Z}$, at most $2$ per $2\pi$ revolution). Partitioning the search interval $[\sigma_{\mathrm{lo}}, \sigma_{\mathrm{hi}}]$ at all interior critical points makes $F_k$ **provably strictly monotone on every subinterval**, so a sign change is both necessary and sufficient for a unique root on each subinterval, while evaluating $\lvert F_k(\sigma_c) \rvert\,a\cos\beta(\sigma_c) \le 10^{-6}\ \mathrm{m}$ at partition knots directly captures exact tangent grazings.

**Cancellation-Free Signed Rhumb Arc Length.** At any root $(\phi^*, \Lambda_g^*)$ on sheet $k$ with unwrapped longitude offset $\Delta\lambda_k = \Lambda_g^* - (\lambda_{r,0} + 2\pi k)$ and `DClenshaw` differences $(\mu_{12}, \psi_{12})$ from $\phi_r$ to $\phi^*$, the exact signed rhumb arc length $s_r$ avoids division by small trigonometric components across all azimuths:

$$
s_r =
\begin{cases}
\dfrac{R_q\,\mu_{12}}{\cos\alpha_r}, & \lvert \cos\alpha_r \rvert \ge \lvert \sin\alpha_r \rvert, \\[10pt]
\dfrac{\bar{r}_{\mathrm{par}}\,\Delta\lambda_k}{\sin\alpha_r}, & \lvert \cos\alpha_r \rvert < \lvert \sin\alpha_r \rvert \;\text{ and }\; (\lvert \phi_{12} \rvert < 10^{-12} \;\text{ or }\; \psi_{12} = 0), \\[10pt]
R_q\,\dfrac{\mu_{12}}{\psi_{12}}\,\dfrac{\Delta\lambda_k}{\sin\alpha_r}, & \text{otherwise},
\end{cases}
\tag{36}
$$

where $\bar{r}_{\mathrm{par}} = \tfrac{1}{2}\bigl(r_{\mathrm{par}}(\phi_r) + r_{\mathrm{par}}(\phi^*)\bigr)$ with $r_{\mathrm{par}}(\phi) = a\cos\phi / \sqrt{1 - e^2\sin^2\phi}$.

**O(1) Spiral Sheet Bounds, Root Refinement, and Corner Cases.**
- *Sheet selection without spiral blow-up:* Adjacent Mercator sheets shift the residual uniformly by $\Delta F = 2\pi\cos\alpha_r$, accumulated with double-double $2\pi = \mathrm{TAU}_{\mathrm{hi}} + \mathrm{TAU}_{\mathrm{lo}}$ to preserve 106-bit accuracy at large $\lvert k \rvert$. For finite rhumb segments spanning unwrapped longitudes $[\lambda_{r,\min}, \lambda_{r,\max}]$, exact longitude bounds select $k \in \bigl[\lfloor(\Lambda_{g,\min} - \lambda_{r,\max}) / (2\pi)\rfloor - 1,\; \lceil(\Lambda_{g,\max} - \lambda_{r,\min}) / (2\pi)\rceil + 1\bigr]$ in $O(1)$ without dividing by $\cos\alpha_r$. For unbounded rhumb lines, all bracketed sheets are tested directly whenever the sheet span $\lvert F_0(\sigma_{\mathrm{hi}}) - F_0(\sigma_{\mathrm{lo}}) \rvert / \lvert 2\pi\cos\alpha_r \rvert \le 24$; for tightly wound near-parallel spirals (e.g., $\alpha_{r,\mathrm{deg}} = 89.9999^\circ$), iterating thousands or millions of revolutions is avoided by testing a bounded $O(1)$ neighborhood ($\pm 4$ sheets) around four exact anchor families that contain the global minimum of $\lvert s_g \rvert + \lvert s_r \rvert$: (i) latitude-matching crossings $\sin\sigma_2 = \sin\beta_r / \cos\alpha_0$ (where $\psi = \psi_r$ cancels $\cos\alpha_r$ identically, yielding $k \approx \operatorname{rint}((\Lambda_g - \lambda_{r,0})/(2\pi))$ even as $\cos\alpha_r \to 0$), (ii) geodesic vertices $\sigma_2 = \pm\tfrac{\pi}{2} + 2\pi m$, (iii) geodesic origin $\sigma_{12} = 0$, and (iv) subinterval Clairaut knots ($\pm 2$ sheets).
- *Safeguarded Newton–bisection and 2-D tangent-plane polish:* Each sign-change bracket is refined using secant warm-start and analytical $dF_k / d\sigma$ (Eq. (34c)) with forced bisection every 8th step or on out-of-bracket steps until $\Delta\sigma \le 10^{-15}(1 + \lvert \sigma \rvert)$. Transverse hits ($\lvert \sin(\alpha_g - \alpha_r) \rvert > 10^{-6}$, $\lvert \phi_{\mathrm{deg}} \rvert < 89.999999^\circ$) then undergo up to $4$ iterations of direct 2-D tangent-plane Newton polish against `GeodLineState::position_scalar(s_g)` and `rhumb_direct_ellipsoid_scalar(..., s_r)` until surface distance residual $d_{\mathrm{res}} \le 10^{-10}\ \mathrm{m}$ (strict acceptance gate $d_{\mathrm{res}} \le \max(10^{-6}\ \mathrm{m},\; 10^{-13}(\lvert s_g \rvert + \lvert s_r \rvert))$), delivering $\le 15\ \mathrm{nanometers}$ surface residual globally.
- *Closed-form degenerate geodesics:* Equatorial geodesics ($\cos\alpha_0 \le 10^{-15}$) reject collinear/disjoint parallels ($\cos\alpha_r = 0$) and solve $s_r = -R_q\mu(\phi_r)/\cos\alpha_r$ and $s_g = \pm a\,\Delta\lambda$ in closed form. Meridian geodesics ($\lvert \sin\alpha_0 \rvert \le 10^{-15}$, including polar starts) reject collinear meridians, intersect distinct meridians at $\pm 90^\circ$, intersect parallels on both $\lambda_{\mathrm{fwd}}$ and $\lambda_{\mathrm{anti}}$, and intersect oblique rhumbs directly via $\psi_k = \psi_r + \cot\alpha_r(\Delta\lambda_0 + 2\pi k)$ inverted to geodetic latitude $\phi_k$ via $C_{\phi\chi}$.

### 6.4 Prolate-Spheroid Sagitta Theorem and Schur's Bow Lemma

To accelerate polyline nearest-leg queries (`geodesic_nearest_on_path`, `rhumb_nearest_on_path`) and indexed spatial searches (`RhumbPointTable`) with **provably zero false pruning**, `dromic` bounds surface distances strictly from below in 3-D ECEF space.

**Theorem (Prolate-Spheroid Sagitta Lower Bound).** *Let $\gamma$ be any rectifiable surface curve of arc length $L$ connecting 3-D ECEF endpoints $\mathbf{a}, \mathbf{b} \in \mathbb{R}^3$ with Euclidean chord length $c = \lVert \mathbf{b} - \mathbf{a} \rVert_2 \le L$. Because Euclidean distance never exceeds arc length, every point $\mathbf{p} \in \gamma$ satisfies:*

$$
\lVert \mathbf{p} - \mathbf{a} \rVert_2 + \lVert \mathbf{p} - \mathbf{b} \rVert_2 \le L
\tag{37}
$$

*Consequently, $\gamma$ lies entirely within the closed prolate spheroid of foci $\mathbf{a}, \mathbf{b}$ and semi-minor axis:*

$$
\delta(L, c) = \frac{1}{2}\sqrt{\max(0,\; L^2 - c^2)}
\tag{38}
$$

*Every point $\mathbf{p} \in \gamma$ therefore lies within Euclidean distance $\delta(L, c)$ of the straight 3-D chord segment $\overline{\mathbf{a}\mathbf{b}}$, yielding the exact lower bound for any query point $\mathbf{q} \in \mathbb{R}^3$:*

$$
d_{\mathrm{surf}}(\mathbf{q}, \gamma) \;\ge\; d_{\mathrm{ECEF}}(\mathbf{q}, \gamma) \;\ge\; \max\!\bigl(0,\; d_{\mathrm{ECEF}}(\mathbf{q}, \overline{\mathbf{a}\mathbf{b}}) - \delta(L, c)\bigr)
\tag{39}
$$

**Geodesic Polylines (Schur's Bow Lemma [4]).** On an oblate ellipsoid, every geodesic has spatial curvature bounded above by $\kappa_{\max} = 1 / R_{\min}$ where $R_{\min} = b^2 / a$ ($\approx 6\,335\,439.327\ \mathrm{m}$ on WGS84). By Schur's Bow Lemma, any geodesic leg with chord $c \le 12.5\ \mathrm{Mm}$ obeys:

$$
L \le 2 R_{\min}\arcsin\!\left(\frac{c}{2 R_{\min}}\right)
\tag{40}
$$

giving a closed-form sagitta bound $\delta(L, c)$ without invoking a geodesic inverse solver on pruned legs (legs with $c > 12.5\ \mathrm{Mm}$ conservatively retain $\delta = +\infty$).

**Rhumb Polylines.** Exact leg lengths $L_k$ are evaluated once via `rhumb_leg_lengths`, supplying exact prolate-spheroid sagitta bounds $\delta(L_k, c_k)$ directly with zero false pruning even on spiraling polar loxodromes.

**Point-Set Queries (`RhumbPointTable`).** Spatial queries (`within_radius`, `nearest_k`) prune candidates using the universal Euclidean chord lower bound $\lVert \mathbf{p} - \mathbf{q} \rVert_2 \le d_{\mathrm{geod}}(\mathbf{p}, \mathbf{q}) \le d_{\mathrm{rhumb}}(\mathbf{p}, \mathbf{q})$ before exact refinement.

---

## 7. Software Architecture and Module Mapping

| Mathematical Component | Python / NumPy / Array API (`numpy`-only core) | Optional Numba (`dromic[numba]`) | Optional Rust SIMD (`dromic[rust]` / `dromic-core`) | Verification Script / Gate |
| :--- | :--- | :--- | :--- | :--- |
| Ellipsoid constants & $O(n^6)$ tables | `src/dromic/_constants.py`, `_ellipsoid.py`, `_rhumb_area.py` | `_rhumb_numba.py` (packed 29-`f64`) | `dromic-core/src/constants.rs`, `geodesic/constants.rs`, `rhumb/polygon.rs` | `scripts/derive_coeffs.py --check` |
| Degree-exact trig & `AngDiff` | `src/dromic/_math.py` | `_rhumb_numba.py` | `dromic-core/src/math.rs`, `simd/math.rs` | `scripts/derive_simd_coeffs.py --check` |
| `AuxAngle`, Clenshaw & `DClenshaw` | `src/dromic/_auxlat.py`, `_rhumb_area.py` | `_rhumb_numba.py` (`TILE=128` AVX2) | `dromic-core/src/rhumb/{scalar,batch,polygon}.rs` | `tests/test_auxlat.py` |
| Rhumb inverse, direct, matrices, polygons | `src/dromic/_rhumb_numpy.py`, `_rhumb_scalar.py`, `_rhumb_array_api.py`, `_rhumb_area.py` | `_rhumb_numba.py`, `dromic/numba.py` | `dromic-core/src/rhumb/{scalar,batch,matrix,polygon}.rs` | `tests/test_oracle_scale.py` (1.2M pairs) |
| Geodesic inverse, direct, lines, polygons | `src/dromic/_geodesic_numpy.py`, `_geodesic_array_api.py`, `_geodesic.py`, `_lines.py` (optional `pyproj.Geod`) | Delegates to active geodesic backend | `dromic-core/src/geodesic/{scalar,simd,batch,line,polygon,matrix}.rs` | `tests/test_rust_geodesic.py` (1.2M pairs) |
| Cross-track, geodesic & rhumb–geodesic intersections, nearest-on-path | `src/dromic/_geodesic.py`, `_rhumb_geodesic_intersect.py`, `_lines.py` | NumPy + active geodesic backend | `dromic-core/src/geometry/{intersect,rhumb_geodesic,cross_track,nearest_path}.rs`, `nearest_rhumb.rs` | `tests/test_v03_moat.py`, `test_v04_moat.py` |
| `RhumbPointTable` & ECEF prefiltering | `src/dromic/_lines.py` | `_rhumb_numba.py` | `dromic-core/src/table.rs` | `tests/test_routing_lines.py` |
| Zero-dependency GeoArrow / Arrow C Data & Stream interop | `src/dromic/_interop.py` (`from_lonlat`, `to_lonlat`, `to_geoarrow`) | Shared Python interop | Zero-copy `float64` buffer extraction | `tests/test_v04_moat.py` |
| Concurrency & free-threading (`3.14t`) | `src/dromic/_pool.py` (shared TLS pool, fork-safe) | `numba.prange` (`threshold=512`) | Rayon (`gil_used = false`, fork-safe under `threads=1`) | `tests/test_rust_backend.py` |

### Execution Notes

- **Zero-Dependency Core & Standalone Rust Crate:** Core `dromic` requires only `numpy>=1.26` (all rhumb, Karney geodesic, polygon, intersection, and GeoArrow/Arrow C Data & Stream operations execute with zero `pyproj` dependency), while `dromic-core` is a standalone `#![no_std]` + `libm`-compatible Rust crate (`#![deny(unsafe_code)]` outside minimal `simd::arch` intrinsic wrappers).
- **Scalar and Tiny-Batch Fast Paths:** Pure-Python stdlib `math` kernels (`_rhumb_scalar.py`, `_geodesic_numpy.py`, `_rhumb_geodesic_intersect.py`) handle $N = 1$, tiny 1-D batches ($N \le 50$ inverse / $N \le 60$ direct), tiny fan-outs ($K \le 48$), and tiny polylines ($M \le 48$) without NumPy dispatch overhead; `dromic.rust` exposes direct `METH_FASTCALL` scalar entrypoints directly into `dromic-core`.
- **Cache-Tiled NumPy and Threading:** `_rhumb_numpy.py` and `_geodesic_numpy.py` process cache-friendly 16K tiles (with thread-local scratch buffers in `_rhumb_numpy.py`) and dispatch tile-aligned chunks over the shared lazy bounded `ThreadPoolExecutor` (`_pool.py`) with $0\ \mathrm{ULP}$ single- vs. multi-thread parity.
- **Python Array API (2023.12) and Reverse-Mode Autodiff:** Both `_rhumb_array_api.py` and `_geodesic_array_api.py` are 100% functional (zero in-place operations, zero host syncs), using double-`where` safe singular primitives, branchless Cardano/trigonometric `Astroid` + 12-iteration masked Newton for geodesics, and pre-loop state sanitization so `jax.grad` and `torch.autograd` produce zero `NaN` gradients on all singular inputs.
- **Atomic Lock-Free Backend Snapshots:** `_lines.py`, `_ellipsoid.py`, and `_geodesic.py` publish immutable `_BackendBundle`, `_LinesBundle`, `_EllipsoidBundle`, and `_GeodesicBundle` snapshots under `_BACKEND_LOCK`, keeping pure-NumPy, Numba, `pyproj`, and Rust hook dispatch thread-safe under free-threaded Python (`Py_GIL_DISABLED`).

---

## References

1. C. F. F. Karney, *"On auxiliary latitudes,"* Survey Review **56**(395), 165–180 (2024), [`arXiv:2212.05818`](https://arxiv.org/abs/2212.05818); GeographicLib v2.4 (`AuxAngle.hpp`, `AuxLatitude.cpp`, `DAuxLatitude.cpp`, `Math.hpp`, MIT License).
2. C. F. F. Karney, *"The area of rhumb polygons,"* Studia Geophysica et Geodaetica **68**, 99–120 (2024), [`arXiv:2303.03219`](https://arxiv.org/abs/2303.03219); GeographicLib v2.4 (`Rhumb.cpp`, MIT License).
3. C. F. F. Karney, *"Algorithms for geodesics,"* Journal of Geodesy **87**(1), 43–55 (2013), [`doi:10.1007/s00190-012-0578-z`](https://doi.org/10.1007/s00190-012-0578-z); GeographicLib v2.4 (`Geodesic.cpp`, `geodesic.c`, `PolygonArea.cpp`, MIT License).
4. A. Schur, *"Über die Schwarzsche Extremaleigenschaft des Kreises unter den Kurven konstanter Krümmung,"* Mathematische Annalen **83**, 143–148 (1921).
