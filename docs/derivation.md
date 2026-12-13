# Mathematical Formulation and Algorithmic Derivation

This document presents the mathematical formulation of the ellipsoidal rhumb-line (loxodrome), geodesic (orthodrome), and spatial geometry solvers implemented in `dromic`, together with their numerical conditioning guarantees and module-level provenance. All series coefficients are derived symbolically from first principles in exact rational arithmetic (`fractions.Fraction`) and verified bit-for-bit against both Python and Rust implementations by `scripts/derive_coeffs.py --check`.

---

## Notation and Reference Quantities

| Symbol | Definition | WGS84 Value / Domain |
| :--- | :--- | :--- |
| $a,\; b$ | Equatorial semi-major axis and polar semi-minor axis, $b = a(1 - f)$ | $a = 6\,378\,137.0\ \mathrm{m}$ |
| $f$ | Flattening of the reference ellipsoid of revolution | $1/f = 298.257223563$, $\lvert f \rvert \le 0.01$ |
| $e^2,\; e'^2$ | First and second squared eccentricities, $e^2 = f(2 - f)$, $e'^2 = e^2 / (1 - e^2)$ | $e^2 \approx 6.69437999014 \times 10^{-3}$ |
| $n$ | Third flattening, $n = f / (2 - f)$ | $n \approx 1.67922038638 \times 10^{-3}$ |
| $R_q$ | Rectifying radius of the meridian ellipse | $R_q \approx 6\,367\,449.145823415\ \mathrm{m}$ |
| $\phi,\; \beta,\; \chi,\; \mu$ | Geodetic, parametric (reduced), conformal, and rectifying latitudes | $[-\pi/2,\; +\pi/2]$ |
| $\psi$ | Isometric latitude, $\psi = \operatorname{asinh}(\tan\chi)$ | $(-\infty,\; +\infty)$ |
| $\lambda,\; \lambda_{12}$ | Longitude and shortest wrapped longitude difference | $\lambda \in [-180^\circ, 180^\circ)$ |
| $\alpha,\; \alpha_1,\; \alpha_2$ | Forward azimuth measured clockwise from true North | $[0^\circ, 360^\circ)$ |
| $\sigma,\; \omega$ | Spherical arc length and spherical longitude on the auxiliary sphere | $[0,\; \pi]$ |
| $s_{12}$ | Ellipsoidal surface arc length along a rhumb line or geodesic | meters ($\mathrm{m}$) |
| $\varepsilon_m$ | IEEE 754 binary64 machine epsilon | $2^{-52} \approx 2.220446 \times 10^{-16}$ |

---

## 1. Reference Ellipsoid Geometry and Sixth-Order Series

An ellipsoid of revolution is parameterized by its equatorial radius $a > 0$ and flattening $f$ ($\lvert f \rvert \le 0.01$, encompassing oblate, spherical, and prolate bodies). Following Karney [1], the third flattening $n$ provides symmetric series expansions for both oblate ($f > 0$) and prolate ($f < 0$) ellipsoids:

$$
n = \frac{f}{2 - f}, \qquad b = a(1 - f), \qquad e^2 = f(2 - f).
\tag{1}
$$

The rectifying radius $R_q$, defined such that the quarter-meridian length equals $\tfrac{\pi}{2} R_q$, is evaluated to $O(n^8)$ [1, Eq. (24)]:

$$
R_q = \frac{a}{1 + n}\left(1 + \frac{n^2}{4} + \frac{n^4}{64} + \frac{n^6}{256} + \frac{25\,n^8}{16384}\right).
\tag{2}
$$

Any conversion between auxiliary latitudes $\eta \in \{\phi, \chi, \mu\}$ and $\zeta \in \{\phi, \chi, \mu\}$ admits a rapidly convergent odd sine series of truncation order $L = 6$:

$$
\zeta(\eta) = \eta + \sum_{l=1}^{6} C_{\zeta\eta,\,l}(n)\,\sin(2l\eta), \qquad C_{\zeta\eta,\,l}(n) = \sum_{k=l}^{6} c_{\zeta\eta,\,l,k}\,n^k,
\tag{3}
$$

where the six rational coefficient triangles $c_{\zeta\eta,\,l,k} \in \mathbb{Q}$ correspond to the six ordered pairs $(\chi,\phi)$, $(\phi,\chi)$, $(\mu,\phi)$, $(\phi,\mu)$, $(\mu,\chi)$, and $(\chi,\mu)$.

**Truncation Error and Spherical Limit.** On WGS84, $a n^7 \approx 0.24\ \mathrm{picometers} \ll 1\ \mathrm{nanometer}$ ($10^{-9}\ \mathrm{m}$), so sixth-order truncation lies more than four orders of magnitude below a single IEEE 754 `float64` unit in the last place (ULP) at planetary distances ($1\ \mathrm{ULP} \approx 3.73\ \mathrm{nanometers}$ at $20\,000\ \mathrm{km}$), eliminating elliptic integrals and iterative inversions entirely. Across arbitrary ellipsoids with $\lvert f \rvert \le 0.01$, $O(n^6)$ truncation remains bounded within $68.9\ \mathrm{nanometers}$. In the exact spherical limit ($f = 0$), all coefficients vanish identically ($\chi = \mu = \phi$ and $R_q = a$), and both rhumb and geodesic solvers dispatch to exact Clenshaw-free spherical paths.

---

## 2. Degree-Exact Trigonometry and Error-Free Angle Reduction

Standard radian conversion $\phi \mapsto \phi_{\mathrm{deg}} \cdot \frac{\pi}{180}$ loses up to 11 significand bits near the poles ($\lvert \phi_{\mathrm{deg}} \rvert \to 90^\circ$) because $\pi/2$ is inexact in binary floating-point. To retain full 53-bit precision up to the poles and exact symmetries at cardinal bearings, `dromic` adopts the degree-exact primitives of GeographicLib [1]:

### 2.1 Co-Latitude Folding (`sincosd_lat`)

For $\phi_{\mathrm{deg}} \in [-90^\circ, 90^\circ]$, latitudes with $\lvert \phi_{\mathrm{deg}} \rvert > 45^\circ$ are evaluated through exact co-latitude reduction:

$$
(\sin\phi,\; \cos\phi) =
\begin{cases}
\bigl(\sin(\phi_{\mathrm{deg}}\tfrac{\pi}{180}),\; \cos(\phi_{\mathrm{deg}}\tfrac{\pi}{180})\bigr), & \lvert \phi_{\mathrm{deg}} \rvert \le 45^\circ, \\[6pt]
\bigl(\operatorname{sgn}(\phi_{\mathrm{deg}})\cos\theta,\; \sin\theta\bigr), \quad \theta = (90^\circ - \lvert \phi_{\mathrm{deg}} \rvert)\tfrac{\pi}{180}, & \lvert \phi_{\mathrm{deg}} \rvert > 45^\circ.
\end{cases}
\tag{4}
$$

This guarantees $\cos(\pm 90^\circ) = 0$ identically and preserves all 53 mantissa bits of $\cos\phi$ down to $(90 - 10^{-10})^\circ$.

### 2.2 Four-Quadrant Azimuth Reduction and Octant `atan2d`

Arbitrary bearings $\alpha_{\mathrm{deg}}$ are reduced modulo $360^\circ$ into $[-45^\circ, 45^\circ]$ with quadrant tracking so cardinal bearings ($0^\circ, 90^\circ, 180^\circ, 270^\circ$) yield exact $0$ and $\pm 1$. Inverse tangents are folded into the first octant $[0^\circ, 45^\circ]$ before scaling by $180/\pi$, eliminating axis asymmetries.

### 2.3 Error-Free Angular Difference (`AngDiff`) and Exact Wrapping

Shortest longitude differences $\Delta\lambda \in [-180^\circ, 180^\circ]$ are computed via IEEE 754 round-half-to-even remainder $\operatorname{rem}_{360}(x) \in [-180^\circ, 180^\circ]$ combined with Knuth's error-free $\operatorname{TwoSum}$ transformation [1]:

$$
(d,\; t) = \operatorname{TwoSum}\bigl(\operatorname{rem}_{360}(\lambda_2),\; -\operatorname{rem}_{360}(\lambda_1)\bigr), \qquad \Delta\lambda = \operatorname{rem}_{360}(d) + t.
\tag{5}
$$

Output longitudes are normalized into $[-180^\circ, 180^\circ)$ (canonicalizing $-0.0 \mapsto +0.0$), preserving all 53 significand bits for inputs already in $[-180^\circ, 180^\circ)$ and remaining exact up to $\pm 1.797 \times 10^{308}$ (`±DBL_MAX`). In direct rhumb longitude updates, both $\lambda_1$ and $\Delta\lambda$ are reduced prior to summation to prevent catastrophic cancellation under multi-revolution offsets.

---

## 3. Normalized Auxiliary Angles, Clenshaw Summation, and Divided-Difference Clenshaw

### 3.1 Unit-Vector Auxiliary Conversion

Rather than storing scalar latitudes $\eta$, intermediate conversions represent every auxiliary latitude as a normalized two-dimensional vector $(y_\eta, x_\eta) = (\sin\eta, \cos\eta)$ (`AuxAngle` [1, Section 6, Eqs. (38)–(43)]). Given $u = 2\cos(2\eta) = 2(x_\eta - y_\eta)(x_\eta + y_\eta)$, the backward Clenshaw recurrence

$$
\begin{aligned}
b_5 &= u\,C_6 + C_5, \qquad b_4 = u\,b_5 + (C_4 - C_6), \\
b_k &= u\,b_{k+1} - b_{k+2} + C_k \quad (k = 3, 2, 1), \\
\Delta\eta &= (2\,x_\eta y_\eta)\,b_1 = \sum_{l=1}^{6} C_l\sin(2l\eta)
\end{aligned}
\tag{6}
$$

retains the explicit factor $x_\eta = \cos\eta$, preventing polar underflow. Because $\lvert \Delta\eta \rvert \le 2n \approx 3.36 \times 10^{-3}\ \mathrm{rad}$ on WGS84, $(\sin\Delta\eta, \cos\Delta\eta)$ are evaluated to $< 0.01\ \mathrm{ULP}$ by degree-5/4 Taylor polynomials in $(\Delta\eta)^2$ without transcendental calls, followed by the orthogonal rotation:

$$
y_\zeta = y_\eta\cos\Delta\eta + x_\eta\sin\Delta\eta, \qquad x_\zeta = x_\eta\cos\Delta\eta - y_\eta\sin\Delta\eta.
\tag{7}
$$

### 3.2 Divided-Difference Clenshaw Recurrence (`DClenshaw`)

For closely spaced latitudes ($\eta_2 \approx \eta_1$), directly subtracting $S(\eta_2) - S(\eta_1)$ suffers severe cancellation. Following Karney [2, Appendix B], `dromic` evaluates the divided difference

$$
\Delta[S](\eta_1, \eta_2) = \frac{S(\eta_2) - S(\eta_1)}{\eta_2 - \eta_1} = \sum_{l=1}^{6} C_l\,\frac{\sin(2l\eta_2) - \sin(2l\eta_1)}{\eta_2 - \eta_1}
\tag{8}
$$

via a $2 \times 2$ matrix Clenshaw recurrence operating on mean and divided-difference pairs $(\bar{A}, \Delta A)$, where the product rules with half-step $d = \eta_2 - \eta_1$ are exact:

$$
\overline{AB} = \bar{A}\bar{B} + \frac{d^2}{4}(\Delta A)(\Delta B), \qquad \Delta(AB) = \bar{A}(\Delta B) + (\Delta A)\bar{B}.
\tag{9}
$$

The base factor $\operatorname{dsinc}(d) = \sin(d)/d$ is evaluated algebraically as $(y_2 x_1 - y_1 x_2)/d$ for $\lvert d \rvert \ge 0.05$ and by its sixth-order Maclaurin polynomial $1 - \tfrac{d^2}{6} + \tfrac{d^4}{120} - \tfrac{d^6}{5040}$ for $\lvert d \rvert < 0.05$, transitioning smoothly to the exact derivative $S'(\eta_1)$ as $d \to 0$.

---

## 4. Ellipsoidal Rhumb-Line (Loxodrome) Solvers

A rhumb line (loxodrome) maintains a constant azimuth $\alpha_{12}$ with respect to all meridians, obeying $d\lambda / d\psi = \tan\alpha_{12}$ and $ds = R_q\,\sec\alpha_{12}\,d\mu$.

### 4.1 Inverse Problem

Given endpoints $(\phi_1, \lambda_1)$ and $(\phi_2, \lambda_2)$, the inverse formulation [2, Eqs. (7)–(12)] proceeds without cancellation at all scales:

**Step 1 — Pre-Trigonometric Coordinate Differences.** Subtract coordinates in degrees before any trigonometric evaluation:

$$
\phi_{12} = (\phi_{2,\mathrm{deg}} - \phi_{1,\mathrm{deg}})\frac{\pi}{180}, \qquad \lambda_{12} = \Delta\lambda \cdot \frac{\pi}{180}.
\tag{10}
$$

**Step 2 — Conformal Cosines and Shared Divided-Difference Clenshaw.** Evaluate $(y_{\phi i}, x_{\phi i}) = \operatorname{sincosd}(\phi_i)$ via Eq. (4) and $x_{\chi i} = \cos\chi_i$ via Eqs. (6)–(7). A shared $2 \times 2$ `DClenshaw` pass over $(\phi_1, \phi_2)$ yields both the conformal and rectifying latitude differences simultaneously:

$$
\chi_{12} = \phi_{12}\bigl(1 + \Delta[S_{\chi\phi}](\phi_1, \phi_2)\bigr), \qquad \mu_{12} = \phi_{12}\bigl(1 + \Delta[S_{\mu\phi}](\phi_1, \phi_2)\bigr).
\tag{11}
$$

**Step 3 — Cancellation-Free Isometric Latitude Difference.** Using the identity $\sinh(\psi_2 - \psi_1) = (\sec\chi_1 + \sec\chi_2)\tan(\chi_{12}/2)$ avoids subtracting two diverging logarithms near the poles and two nearly equal values near the equator:

$$
\psi_{12} = \operatorname{asinh}\!\left(\left(\frac{1}{x_{\chi 1}} + \frac{1}{x_{\chi 2}}\right)\tan\frac{\chi_{12}}{2}\right).
\tag{12}
$$

In the spherical limit ($f = 0$), Eq. (12) reduces directly to $\chi_{12} = \mu_{12} = \phi_{12}$ and $x_{\chi i} = x_{\phi i}$.

**Step 4 — Azimuth and Piecewise-Exact Distance.** The course is $\alpha_{12} = \operatorname{atan2d}(\lambda_{12}, \psi_{12}) \bmod 360^\circ$, and the surface distance $s_{12}$ separates cleanly into exact parallel, polar, and general oblique branches:

$$
s_{12} =
\begin{cases}
\dfrac{a\,x_{\phi 1}}{\sqrt{1 - e^2 y_{\phi 1}^2}}\,\lvert \lambda_{12} \rvert, & \lvert \phi_{12} \rvert < 10^{-100} \;\text{ or }\; \psi_{12} = 0 \quad \text{(parallel)}, \\[10pt]
R_q\,\lvert \mu_{12} \rvert, & x_{\phi 1} = 0 \;\text{ or }\; x_{\phi 2} = 0 \quad \text{(polar endpoint)}, \\[8pt]
R_q\,\sqrt{\lambda_{12}^2 + \psi_{12}^2}\,\left\lvert \dfrac{\mu_{12}}{\psi_{12}} \right\rvert, & \text{otherwise}.
\end{cases}
\tag{13}
$$

### 4.2 Direct Problem

Given origin $(\phi_1, \lambda_1)$, azimuth $\alpha$, and signed distance $s_{12}$ [2, Eq. (13)]:

**Step 1 — Rectifying Increment.** Compute $(s_\alpha, c_\alpha) = \operatorname{sincosd}(\alpha)$, $(y_{\phi 1}, x_{\phi 1})$ via Eq. (4), and $(y_{\mu 1}, x_{\mu 1})$ via $C_{\mu\phi}$. The rectifying latitude increment is

$$
\mu_{12} = \frac{s_{12}\,c_\alpha}{R_q}.
\tag{14}
$$

**Step 2 — Pole-Overshoot Guard.** Compare $\mu_2 = \mu_1 + \mu_{12}$ against the polar tolerance $\tfrac{\pi}{2} + 4\varepsilon_m$ (using a fast interior chord bound to bypass `atan2` on non-polar legs). Legs with $\lvert \mu_2 \rvert > \tfrac{\pi}{2} + 4\varepsilon_m$ return $(\mathrm{NaN}, \mathrm{NaN})$. Landings within $4\varepsilon_m$ ($\approx 5.65\ \mathrm{nanometers}$) clamp to $\phi_2 = \pm 90^\circ$, preserving $\lambda_2 = \operatorname{wrap}_{180}(\lambda_1)$ on meridians ($s_\alpha = 0$) and returning $\lambda_2 = \mathrm{NaN}$ on oblique polar spirals.

**Step 3 — Destination Latitude and Longitude.** Rotate $(y_{\mu 1}, x_{\mu 1})$ by $(\sin\mu_{12}, \cos\mu_{12})$ with one-step Newton renormalization $(y, x) \mapsto (y, x)\bigl(\tfrac{3}{2} - \tfrac{1}{2}(y^2 + x^2)\bigr)$, convert $\mu_2 \to \phi_2$ via $C_{\phi\mu}$ and $\mu_i \to \chi_i$ via $C_{\chi\mu}$, evaluate $\chi_{12} = \mu_{12}(1 + \Delta[S_{\chi\mu}](\mu_1, \mu_2))$ and $\psi_{12}$ via Eq. (12), and update longitude as

$$
\lambda_{12} =
\begin{cases}
\dfrac{s_{12}\,s_\alpha\,\sqrt{1 - e^2 y_{\phi 1}^2}}{a\,x_{\phi 1}}, & c_\alpha = 0 \;\text{ or }\; \lvert \mu_{12} \rvert < 10^{-100}, \\[10pt]
\dfrac{s_{12}\,s_\alpha}{R_q}\,\dfrac{\psi_{12}}{\mu_{12}}, & \text{otherwise},
\end{cases}
\qquad
\lambda_2 = \operatorname{wrap}_{180}\!\left(\operatorname{wrap}_{180}(\lambda_1) + \operatorname{wrap}_{180}\!\left(\lambda_{12}\frac{180}{\pi}\right)\right).
\tag{15}
$$

---

## 5. Ellipsoidal Geodesic (Orthodrome) Solver

In default pure-Python mode (`get_geodesic_backend() == "pyproj"`), geodesic operations delegate strictly to public `pyproj.Geod` methods (GeographicLib C, lazily imported on first geodesic call). When `dromic[rust]` is active (`set_backend("rust")` or `set_geodesic_backend("rust")`), all geodesic, polygon, matrix, and spatial queries execute natively in pure Rust SIMD implementing Karney (2013) [3] with zero `pyproj` import.

### 5.1 Auxiliary-Sphere Mapping and Order-6 Integral Series

Every geodetic latitude $\phi_i$ maps to its parametric (reduced) latitude $\beta_i$ via $\tan\beta_i = (1 - f)\tan\phi_i$, and every geodesic satisfies Clairaut's invariant $\sin\alpha_0 = \cos\beta_1\sin\alpha_1 = \cos\beta_2\sin\alpha_2$. With equatorial expansion parameter

$$
k^2 = e'^2\cos^2\alpha_0, \qquad \varepsilon = \frac{\sqrt{1 + k^2} - 1}{\sqrt{1 + k^2} + 1},
\tag{16}
$$

the ellipsoidal arc length $s$, reduced length $m_{12}$, longitude difference $\lambda_{12}$, and ellipsoidal geodesic area integral $S_{12}$ are governed by Karney's four sixth-order trigonometric series [3, Eqs. (15)–(24), (58)–(63)]:

$$
\begin{aligned}
\frac{s}{b} &= I_1(\sigma) = A_1\left(\sigma + \sum_{l=1}^{6} C_{1l}(\varepsilon)\sin(2l\sigma)\right), &
A_1 - 1 &= \frac{\varepsilon + \tfrac{1}{4}\varepsilon^2 + \tfrac{1}{64}\varepsilon^4 + \tfrac{1}{256}\varepsilon^6}{1 - \varepsilon}, \\[6pt]
I_2(\sigma) &= A_2\left(\sigma + \sum_{l=1}^{6} C_{2l}(\varepsilon)\sin(2l\sigma)\right), &
A_2 - 1 &= \frac{-\varepsilon - \tfrac{3}{4}\varepsilon^2 - \tfrac{7}{64}\varepsilon^4 - \tfrac{11}{256}\varepsilon^6}{1 + \varepsilon}, \\[6pt]
I_3(\sigma) &= A_3(n,\varepsilon)\left(\sigma + \sum_{l=1}^{5} C_{3l}(n,\varepsilon)\sin(2l\sigma)\right), &
\lambda &= \omega - f\sin\alpha_0\,I_3(\sigma), \\[6pt]
I_4(\sigma) &= \sum_{l=0}^{5} C_{4l}(n,\varepsilon)\cos\bigl((2l + 1)\sigma\bigr).
\end{aligned}
\tag{17}
$$

For the direct problem, $\sigma$ is recovered non-iteratively from $\tau = s / (b A_1)$ by the reverted order-6 series:

$$
\sigma = \tau + \sum_{l=1}^{6} C'_{1l}(\varepsilon)\sin(2l\tau).
\tag{18}
$$

All eight exact rational coefficient tables ($A_1 - 1$, $A_2 - 1$, $C_1$, $C'_1$, $C_2$, $A_3$, $A_3$-factored $C_3$, and $C_4$) are symbolically derived from first principles and verified bit-for-bit against `rust/crates/dromic-core/src/geodesic/constants.rs` by `scripts/derive_coeffs.py --check`.

- **Near-Antipodal Inverse Convergence (`Astroid`).** For near-antipodal pairs where the standard spherical starter fails, the scalar kernel solves Karney's depressed quartic $\kappa^4 + 2\kappa^3 - (x^2 + y^2 - 1)\kappa^2 - 2y^2\kappa - y^2 = 0$ analytically via its cubic resolvent [3, Section 5] to initialize Newton iteration on $\lambda_{12}(\alpha_1)$, guaranteeing machine-precision convergence across all antipodal geometries.
- **Polygon Area Accumulation.** `GeodPolygonArea` sums both the ellipsoidal area terms and spherical excess terms using 106-bit Dekker/Shewchuk error-free `Accumulator` arithmetic, preventing catastrophic cancellation on small or high-vertex polygons.

### 5.2 Multi-ISA SIMD Execution and Transcendental Error Envelope

The native Rust engine compiles portable vector kernels for `AVX-512` (8-lane), `AVX2+FMA` (4-lane), `ARM NEON` (2-lane), and `Scalar` (1-lane) using identical FMA arithmetic so results are bit-identical ($0\ \mathrm{ULP}$) across ISAs and between single-threaded and multi-core Rayon runs:

- **Bounded-Domain Remez/Estrin Transcendentals:** `sincos`, `tan`, `ln`, `asinh`, and `atan2` operate on folded bounded domains using 80-digit-verified minimax polynomials (`scripts/derive_simd_coeffs.py --check`), achieving $\le 0.583\ \mathrm{ULP}$ max error across $1\,048\,576$-point sweeps against a 106-bit double-double oracle.
- **SIMD Geodesic Direct:** Executes 100% branchlessly across lanes via FMA Clenshaw recurrences on $C_1, C'_1, C_2, C_3$, falling back per-lane to the exact scalar kernel only when $\lvert \phi_1 \rvert > 89.9^\circ$, $\lvert \lambda_1 \rvert > 360^\circ$, $\lvert \alpha_1 \rvert > 360^\circ$, $s_{12} = 0$, $\lvert s_{12} \rvert > 4b$, or inputs are non-finite.
- **SIMD Geodesic Inverse:** Fast-path lanes ($\sin\sigma_{12} \ge 10^{-4}$, non-antipodal, non-polar, non-equatorial) execute a lockstep masked Newton loop with three-way Montgomery inversion and fused $a_1 C_1 - a_2 C_2$ Clenshaw summation, exiting as soon as all active lanes satisfy $\lvert \delta v \rvert \le 10^{-12}$ (typically 2–3 iterations), with seamless masked scalar `Astroid` fallback on excluded lanes.

---

## 6. Derived Geometric and Spatial Algorithms

### 6.1 Signed Cross-Track and Along-Track Distance

Given a reference track $P_1 \to P_2$ of length $s_{12}$ and a query point $P_3$, the signed cross-track distance $d_{\mathrm{xt}}$ (positive to starboard/right, negative to port/left) and along-track intercept $s^*$ minimize the true WGS84 geodesic distance $r(s) = d_{\mathrm{geod}}(P(s), P_3)$ along the track $P(s)$. By Gauss's Lemma, an interior minimizer satisfies orthogonality between the track azimuth $\alpha_{\mathrm{track}}(s)$ and the geodesic azimuth from $P(s)$ to $P_3$:

$$
f(s) = \cos\!\bigl(\alpha_{\mathrm{geod}}(P(s) \to P_3) - \alpha_{\mathrm{track}}(s)\bigr) = -\frac{dr}{ds} = 0.
\tag{19}
$$

**Geodesic Cross-Track (`geodesic_cross_track`).** For near queries ($s_{13} < 5\,000\ \mathrm{km}$), iteration starts from the spherical projection

$$
s_0 = R\,\operatorname{atan2}\!\Bigl(\sin(s_{13}/R)\cos(\alpha_{13} - \alpha_{12}),\; \cos(s_{13}/R)\Bigr),
\tag{20}
$$

augmented by an 8-point global scan over $[-20\,000\ \mathrm{km},\; +20\,000\ \mathrm{km}]$ whenever $s_{13} \ge 5\,000\ \mathrm{km}$ or distance fails to decrease, then refined via safeguarded spherical-Newton / secant-bisection until $\lvert \Delta s \rvert \le 10^{-10}\ \mathrm{m}$.

**Rhumb Cross-Track (`rhumb_cross_track`).** Exact parallels ($\cos\alpha = 0$) admit the closed-form intercept $\lambda = \lambda_3$. Oblique and meridional loxodromes minimize $d_{\mathrm{geod}}(P(s), P_3)$ along `RhumbLine` bounded to the primary spiral arm ($\lvert \Delta\lambda \rvert \le 180^\circ$) and polar termination interval, applying a $10^{-12}\ \mathrm{rad}$ rectifying pullback at oblique spiral poles so endpoint longitudes remain finite.

**Trans-Oceanic Segment Clamping (`clamp=True`).** Whenever $s^* \notin [0, s_{12}]$, both endpoint geodesic distances are evaluated explicitly and the nearer endpoint $\min\!\bigl(d_{\mathrm{geod}}(P_1, P_3),\; d_{\mathrm{geod}}(P_2, P_3)\bigr)$ is selected, preventing wraparound errors on segments exceeding $10\,000\ \mathrm{km}$.

### 6.2 Geodesic Line and Finite-Segment Intersection

Given two geodesic rays $(P_1, \alpha_1)$ and $(P_2, \alpha_2)$, unit normal vectors $\mathbf{n}_1, \mathbf{n}_2 \in \mathbb{S}^2$ to their osculating great-circle planes are constructed in 3-D Earth-Centered Earth-Fixed (ECEF) coordinates. Collinear or coincident tracks are rejected uniformly (including polar tracks with distinct longitudes) whenever

$$
\lVert \mathbf{n}_1 \times \mathbf{n}_2 \rVert_2 \le 10^{-12}.
\tag{21}
$$

Both antipodal spherical seeds $\pm(\mathbf{n}_1 \times \mathbf{n}_2)$ are evaluated and the primary branch minimizing $\lvert s_1 \rvert + \lvert s_2 \rvert$ is refined by step-clamped 2-D tangent-plane Newton iteration. At each iterate $(s_1, s_2)$, the local East-North displacement vector $\mathbf{r} = (r_E, r_N)^{\top}$ between $Q_1(s_1)$ and $Q_2(s_2)$ satisfies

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
\end{pmatrix},
\tag{22}
$$

terminating under the scale-aware convergence gate

$$
\lVert \mathbf{r} \rVert_2 \le \max\!\bigl(10^{-9}\ \mathrm{m},\; 2 \times 10^{-15}(\lvert s_1 \rvert + \lvert s_2 \rvert)\bigr)
\tag{23}
$$

with stagnation exit at the `float64` roundoff floor (approximately $2$ to $6\ \mathrm{nanometers}$ at $10\ \mathrm{Mm}$) and a post-loop gate rejecting residuals $> 10^{-6}\ \mathrm{m}$. For finite segments (`geodesic_segment_intersect`), each segment $P_1 \to P_2$ and $P_3 \to P_4$ is seeded at its geodesic midpoint to halve tangent displacement, applies a 2-seed fallback for near-antipodal ambiguity, accepts crossings within $[-10^{-6}\ \mathrm{m},\; L + 10^{-6}\ \mathrm{m}]$ of both segments (clamping exact endpoints into $[0, L]$), and returns $\mathrm{NaN}$ for missed, degenerate, or overlapping segments.

### 6.3 Prolate-Spheroid Sagitta Theorem and Schur's Bow Lemma

To accelerate polyline nearest-leg queries (`geodesic_nearest_on_path`, `rhumb_nearest_on_path`) and indexed spatial searches (`RhumbPointTable`) with **provably zero false pruning**, `dromic` bounds surface distances strictly from below in 3-D ECEF space.

**Theorem (Prolate-Spheroid Sagitta Lower Bound).** *Let $\gamma$ be any rectifiable surface curve of arc length $L$ connecting 3-D ECEF endpoints $\mathbf{a}, \mathbf{b} \in \mathbb{R}^3$ with Euclidean chord length $c = \lVert \mathbf{b} - \mathbf{a} \rVert_2 \le L$. Because Euclidean distance never exceeds arc length, every point $\mathbf{p} \in \gamma$ satisfies*

$$
\lVert \mathbf{p} - \mathbf{a} \rVert_2 + \lVert \mathbf{p} - \mathbf{b} \rVert_2 \le L.
\tag{24}
$$

*Consequently, $\gamma$ lies entirely within the closed prolate spheroid of foci $\mathbf{a}, \mathbf{b}$ and semi-minor axis*

$$
\delta(L, c) = \frac{1}{2}\sqrt{\max(0,\; L^2 - c^2)}.
\tag{25}
$$

*Every point $\mathbf{p} \in \gamma$ therefore lies within Euclidean distance $\delta(L, c)$ of the straight 3-D chord segment $\overline{\mathbf{a}\mathbf{b}}$, yielding the exact lower bound for any query point $\mathbf{q} \in \mathbb{R}^3$:*

$$
d_{\mathrm{surf}}(\mathbf{q}, \gamma) \;\ge\; d_{\mathrm{ECEF}}(\mathbf{q}, \gamma) \;\ge\; \max\!\bigl(0,\; d_{\mathrm{ECEF}}(\mathbf{q}, \overline{\mathbf{a}\mathbf{b}}) - \delta(L, c)\bigr).
\tag{26}
$$

**Geodesic Polylines (Schur's Bow Lemma [4]).** On an oblate ellipsoid, every geodesic has spatial curvature bounded above by $\kappa_{\max} = 1 / R_{\min}$ where $R_{\min} = b^2 / a$ ($\approx 6\,335\,439.327\ \mathrm{m}$ on WGS84). By Schur's Bow Lemma, any geodesic leg with chord $c \le 12.5\ \mathrm{Mm}$ obeys

$$
L \le 2 R_{\min}\arcsin\!\left(\frac{c}{2 R_{\min}}\right),
\tag{27}
$$

giving a closed-form sagitta bound $\delta(L, c)$ without invoking a geodesic inverse solver on pruned legs (legs with $c > 12.5\ \mathrm{Mm}$ conservatively retain $\delta = +\infty$).

**Rhumb Polylines.** Exact leg lengths $L_k$ are evaluated once via `rhumb_leg_lengths`, supplying exact prolate-spheroid sagitta bounds $\delta(L_k, c_k)$ directly with zero false pruning even on spiraling polar loxodromes.

**Point-Set Queries (`RhumbPointTable`).** Spatial queries (`within_radius`, `nearest_k`) prune candidates using the universal Euclidean chord lower bound $\lVert \mathbf{p} - \mathbf{q} \rVert_2 \le d_{\mathrm{geod}}(\mathbf{p}, \mathbf{q}) \le d_{\mathrm{rhumb}}(\mathbf{p}, \mathbf{q})$ before exact refinement.

---

## 7. Software Architecture and Module Mapping

| Mathematical Component | Python / NumPy / Array API | Optional Numba (`dromic[numba]`) | Optional Rust SIMD (`dromic[rust]`) | Verification Script / Gate |
| :--- | :--- | :--- | :--- | :--- |
| Ellipsoid constants & $O(n^6)$ tables | `src/dromic/_constants.py`, `_ellipsoid.py` | `_rhumb_numba.py` (packed 29-`f64`) | `dromic-core/src/constants.rs`, `geodesic/constants.rs` | `scripts/derive_coeffs.py --check` |
| Degree-exact trig & `AngDiff` | `src/dromic/_math.py` | `_rhumb_numba.py` | `dromic-core/src/math.rs`, `simd/math.rs` | `scripts/derive_simd_coeffs.py --check` |
| `AuxAngle`, Clenshaw & `DClenshaw` | `src/dromic/_auxlat.py` | `_rhumb_numba.py` (`TILE=128` AVX2) | `dromic-core/src/auxlat.rs`, `simd/rhumb.rs` | `tests/test_auxlat.py` |
| Rhumb inverse, direct, matrices | `src/dromic/_rhumb_numpy.py`, `_rhumb_scalar.py`, `_rhumb_array_api.py` | `_rhumb_numba.py`, `dromic/numba.py` | `dromic-core/src/rhumb.rs`, `batch.rs`, `matrix.rs` | `tests/test_oracle_scale.py` (1.2M pairs) |
| Geodesic inverse, direct, lines, polygons | `src/dromic/_geodesic.py`, `_lines.py` (lazy `pyproj.Geod`) | Delegates to `pyproj.Geod` | `dromic-core/src/geodesic/{scalar,simd,batch,line,polygon,matrix}.rs` | `tests/test_rust_geodesic.py` (1.2M pairs) |
| Cross-track, intersections, nearest-on-path | `src/dromic/_geodesic.py`, `_lines.py` | NumPy + `pyproj.Geod` | `dromic-core/src/geometry/{intersect,cross_track,nearest_path}.rs` | `tests/test_v03_moat.py`, `test_v04_moat.py` |
| `RhumbPointTable` & ECEF prefiltering | `src/dromic/_lines.py` | `_rhumb_numba.py` | `dromic-core/src/table.rs`, `geodesic/table.rs` | `tests/test_routing_lines.py` |
| Concurrency & free-threading (`3.14t`) | `src/dromic/_pool.py` (shared TLS pool, fork-safe) | `numba.prange` (`threshold=512`) | Rayon (`gil_used = false`, fork-safe under `threads=1`) | `tests/test_rust_backend.py` |

### Execution Notes

- **Scalar and Tiny-Batch Fast Paths:** Pure-Python stdlib `math` kernels (`_rhumb_scalar.py`) handle $N = 1$, tiny 1-D batches ($N \le 50$ inverse / $N \le 60$ direct), tiny fan-outs ($K \le 48$), and tiny polylines ($M \le 48$) without NumPy dispatch overhead; `dromic.rust` exposes 30 direct `METH_FASTCALL` scalar entrypoints (`~92`–`408 ns`).
- **Cache-Tiled NumPy and Threading:** `_rhumb_numpy.py` leases thread-local 16K scratch buffers (zero allocation inside inner loops) and dispatches 16K tile-aligned chunks over the shared lazy bounded `ThreadPoolExecutor` (`_pool.py`) with $0\ \mathrm{ULP}$ single- vs. multi-thread parity.
- **Python Array API (2023.12) and Reverse-Mode Autodiff:** `_rhumb_array_api.py` is 100% functional (zero in-place operations, zero host syncs), using `xp.trunc`-based `fmod` emulation, dtype-scaled zonal thresholds, and double-`where` safe denominators with explicit polar/coincident `atan2` guards so `jax.grad` and `torch.autograd` produce zero `NaN` gradients on singular inputs.
- **Atomic Lock-Free Backend Snapshots:** `_lines.py`, `_ellipsoid.py`, and `_geodesic.py` publish immutable `_BackendBundle`, `_LinesBundle`, `_EllipsoidBundle`, and `_GeodesicBundle` snapshots under `_BACKEND_LOCK`, keeping Numba and Rust hook dispatch thread-safe under free-threaded Python (`Py_GIL_DISABLED`).

---

## References

1. C. F. F. Karney, *"On auxiliary latitudes,"* Survey Review **56**(395), 165–180 (2024), [`arXiv:2212.05818`](https://arxiv.org/abs/2212.05818); GeographicLib v2.4 (`AuxAngle.hpp`, `AuxLatitude.cpp`, `DAuxLatitude.cpp`, `Math.hpp`, MIT License).
2. C. F. F. Karney, *"The area of rhumb polygons,"* Studia Geophysica et Geodaetica **68**, 99–120 (2024), [`arXiv:2303.03219`](https://arxiv.org/abs/2303.03219); GeographicLib v2.4 (`Rhumb.cpp`, MIT License).
3. C. F. F. Karney, *"Algorithms for geodesics,"* Journal of Geodesy **87**(1), 43–55 (2013), [`doi:10.1007/s00190-012-0578-z`](https://doi.org/10.1007/s00190-012-0578-z); GeographicLib v2.4 (`Geodesic.cpp`, `geodesic.c`, `PolygonArea.cpp`, MIT License).
4. A. Schur, *"Über die Schwarzsche Extremaleigenschaft des Kreises unter den Kurven konstanter Krümmung,"* Mathematische Annalen **83**, 143–148 (1921).
