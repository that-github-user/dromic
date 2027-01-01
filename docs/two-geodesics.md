---
title: Two Geodesics & Karney's Conjecture
description: Proof of Karney's (2024) geodesic-segment intersection conjecture for -1 <= f < 1 (with sharp counterexamples for f < -1), machine-checked in Lean 4, and search-free enumeration of all two-geodesic crossings in dromic v1.2.0.
---

# Two Geodesics & Karney's Conjecture

*Web companion to "Geodesic Intersections on an Ellipsoid of Revolution: Proof of a Conjecture of Karney" ([**DOI `10.5281/zenodo.25857906`**](https://doi.org/10.5281/zenodo.25857906) · [**Download PDF**](https://that-github-user.github.io/dromic/paper/two_geodesics.pdf) · [`paper/two_geodesics.tex`](https://github.com/that-github-user/dromic/blob/main/paper/two_geodesics.tex) · [**Lean 4 Proofs**](https://github.com/that-github-user/dromic/tree/main/paper/lean)); January 2027, `dromic v1.2.0`.*

!!! tip "Interactive 3D Counterexample"
    Watch Karney's conjecture hold on WGS84 and Sphere, stay valid up to the exact sharp bound $b/a = 2$, and **visibly break** on a prolate ellipsoid at $b/a = 2.5$ ($f = -3/2$) in the [**Live 3D Crossing Explorer → Karney Conjecture**](explorer.md).

!!! abstract "Summary of Main Results"
    In *"Geodesic intersections"* (2024), Charles Karney conjectured that whenever two segments of distinct geodesics intersect—and each segment is the unique shortest path between its endpoints—their intersection is the crossing closest to their midpoints. He also reported an empirical minimum spacing of $2\pi b$ between distinct crossings on oblate ellipsoids. In `dromic v1.2.0` and the accompanying manuscript we prove both statements, identify the exact geometric boundary where the conjecture fails, and ship a search-free algorithm for listing all crossings of two geodesics:

    - **Sharp proof of Karney's conjecture (`-1 <= f < 1`):** For every ellipsoid of revolution with polar semi-axis $b \le 2a$ ($-1 \le f < 1$), the sum of distances between any two distinct crossings of two geodesics is at least the sum of distances from one crossing to both cut points (Theorem 3 / `docs/derivation.md` Theorem 27). Karney's conjecture (Corollary 9) and the exact $2\pi b$ oblate minimum spacing (Corollary 8) follow immediately.
    - **Sharp counterexamples (`f < -1`):** For every more prolate ellipsoid ($b > 2a$, $f < -1$), there exist two unique shortest-path geodesic segments whose off-segment crossing is strictly closer to their midpoints than the segment intersection itself (Theorem 10).
    - **Triaxial & curved-surface extension:** A separate one-page comparison proof via Toponogov's and Klingenberg's theorems establishes the same inequality on every closed surface with positive curvature pinched within a factor of $4$—including every triaxial ellipsoid whose longest axis is at most $\sqrt{2}$ times its shortest (Theorem 6, Corollary 7).
    - **Machine-checked in Lean 4:** Every ellipsoid-of-revolution theorem—including the full equivalence `Crossings.karney_iff`—is verified from elementary definitions in [Lean 4 + Mathlib 4.33.0](https://github.com/that-github-user/dromic/tree/main/paper/lean) with zero `sorry`s, standard axioms only, and no external differential-geometry theorems assumed.
    - **Search-free enumeration (`geodesic_intersections_within`):** Integer pass interlacing (`2^64` modulo arithmetic) lists every crossing of two WGS84 geodesics within arbitrary length ranges without iteration or duplicate pruning—taking **`1.5 µs` vs `50 µs` in GeographicLib** for complete 60,000 km lists, with zero discrepancies across GeographicLib comparisons and `199,571` independent 128-bit oracle problems (`384,489` crossings).

---

## 1. The Cut-Point Bound & Where the Conjecture Ends

Let two distinct geodesics on an ellipsoid of revolution (equatorial radius $a$, polar semi-axis $b = a(1 - f)$, flattening $f < 1$) cross at two points $Q$ and $R$, separated by arc lengths $\Delta_1, \Delta_2$ along the two geodesics, and let $c_1, c_2$ be the distances from $Q$ to each geodesic's cut point in the direction of $R$.

$$\Delta_1 + \Delta_2 \;\ge\; c_1 + c_2 \qquad (-1 \le f < 1).$$

Because a unique shortest-path segment through $Q$ cannot extend past a cut point, any other crossing $R$ lies strictly farther from the segment midpoints than $Q$. The bound is exact:

| Flattening $f$ | Axis ratio $b/a = 1 - f$ | Karney's conjecture | Paper section |
| :--- | :--- | :--- | :--- |
| $0 \le f < 1$ (oblate / sphere) | $\le 1$ | **True** (min spacing $2\pi b$) | Section 3.1 |
| $-1 \le f < 0$ (moderately prolate) | $1 < b/a \le 2$ | **True** (min spacing $2c_{\min}$) | Section 3.2 |
| $f < -1$ (strongly prolate) | $> 2$ | **False** (counterexamples exist) | Section 3.5 (Theorem 10) |

### Explicit Counterexample at $f = -3/2$ ($b = 2.5a$)

Start two geodesic segments at a common crossing $Q$ at geographic latitude $15^\circ\mathrm{N}$, longitude $0^\circ$:

- **Segment 1:** azimuth $120^\circ$, length $3.90\,a$ ($\Delta\lambda < 180^\circ$, unique shortest path)
- **Segment 2:** azimuth $-70^\circ$, length $2.65\,a$ ($\Delta\lambda < 180^\circ$, unique shortest path)

The sum of distances from $Q$ to the two segment midpoints is **$3.275\,a$**. Yet the two geodesics cross again off-segment at $R \approx (1.09^\circ\mathrm{N},\; 96.64^\circ\mathrm{E})$, whose sum of distances to the same two midpoints is only **$3.135\,a < 3.275\,a$**. You can drag $b/a$ smoothly across $2.0$ and inspect both crossings in 3D inside the [Interactive Crossing Explorer](explorer.md).

---

## 2. Search-Free Two-Geodesic Crossings in `dromic`

On oblate ellipsoids, two passes through the same hemisphere cross if and only if their equatorial endpoints interlace (Theorem 11). Representing pass longitudes modulo $2^{64}$ eliminates rounding-induced missed or duplicate hits, and two evaluations on the auxiliary sphere locate every crossing to machine precision regardless of crossing angle (Theorem 12).

```python
import dromic

# List every crossing of two WGS84 geodesics within 60,000 km, ordered along geodesic 1
lats, lons, s1, s2 = dromic.geodesic_intersections_within(
    0.0, 0.0, 45.0,          # geodesic 1: (lat, lon, azi)
    0.0, 2.0, 315.0,         # geodesic 2: (lat, lon, azi)
    s1_max=60_000_000.0,
    s2_max=60_000_000.0,
    sum_max=80_000_000.0,    # optional |s1| + |s2| cap
)
for i in range(len(lats)):
    print(f"#{i+1}: ({lats[i]:.4f}, {lons[i]:.4f})  s1={s1[i]/1e3:.1f} km  s2={s2[i]/1e3:.1f} km")
```

### Measured Speed vs. GeographicLib (WGS84, 1 Core AVX-512)

Times in nanoseconds per problem from `paper/two_geodesics.py` (full accuracy and timing tables in [Accuracy & Benchmarks](accuracy.md)):

| Problem | Geodesics | `dromic` (batch) | `dromic` (single call) | GeographicLib |
| :--- | :--- | ---: | ---: | ---: |
| Closest crossing (`geodesic_intersect`) | anywhere | **`50 ns`** | **`296 ns`** | `5,568 ns` |
| Closest crossing (`geodesic_intersect`) | almost parallel | **`176 ns`** | **`794 ns`** | `5,322 ns` |
| Segment crossing (`geodesic_segment_intersect`) | anywhere | **`54 ns`** | **`507 ns`** | `7,978 ns` |
| All crossings within `20,000 km` | anywhere | — | **`968 ns`** | `5,696 ns` |
| All crossings within `60,000 km` | anywhere | — | **`1,487 ns`** | `49,693 ns` |
| All crossings within `150,000 km` | anywhere | — | **`4,560 ns`** | `281,927 ns` |

---

## 3. Lean 4 Formal Verification

The [`paper/lean/`](https://github.com/that-github-user/dromic/tree/main/paper/lean) folder (`Crossings`, Lean 4 + Mathlib 4.33.0) formalizes the ellipsoid-of-revolution results from elementary definitions—defining geodesics as curves whose unit tangent turns purely along the surface normal and curve length via inscribed polygons—with zero `sorry`s and only Lean's three standard axioms.

```lean
theorem karney_conjecture {f : ℝ} {g₁ g₂ : Geodesic} (hf0 : -1 ≤ f) (hf : f < 1)
    (hne : g₁.track f ≠ g₂.track f) {u₁ v₁ u₂ v₂ q₁ q₂ r₁ r₂ : ℝ}
    (O₁ : OnlyShortest f g₁ u₁ v₁) (O₂ : OnlyShortest f g₂ u₂ v₂)
    (hq₁ : q₁ ∈ Icc u₁ v₁) (hq₂ : q₂ ∈ Icc u₂ v₂)
    (hQ : g₁.point f q₁ = g₂.point f q₂) (hR : g₁.point f r₁ = g₂.point f r₂)
    (hQR : (q₁, q₂) ≠ (r₁, r₂)) :
    g₁.fromMidpoint f u₁ v₁ q₁ + g₂.fromMidpoint f u₂ v₂ q₂ <
      g₁.fromMidpoint f u₁ v₁ r₁ + g₂.fromMidpoint f u₂ v₂ r₂
```

| Paper result | Lean 4 theorem | Scope |
| :--- | :--- | :--- |
| Theorem 3 (Cut-point bound) | `distance_theorem` | All distinct geodesics, $-1 \le f < 1$ |
| Corollary 8 (Minimum spacing) | `spacing_theorem`, `closest_theorem` | $2\pi b$ for $f \ge 0$; $2c_{\min}$ for $-1 \le f < 0$ |
| Corollary 9 & Theorem 10 | `karney_conjecture`, `karney_fails`, `karney_iff` | Full iff characterization: true $\iff -1 \le f < 1$ |
| Theorem 6 (Comparison surfaces) | `ComparisonSpace.cuts_le_ways`, `ComparisonSpace.karney` | Pinched surfaces / triaxial ellipsoids (from Toponogov) |
| Theorems 11–12 & Algorithm | `passes_cross`, `small_angles`, `Program.lean` | Integer pass interlacing (`u64`) & angle bound |

See [`paper/lean/README.md`](https://github.com/that-github-user/dromic/blob/main/paper/lean/README.md) for build instructions (`lake build`) and the full module index.

---

## 4. Citation

```bibtex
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

### Related Pages

- [Interactive 3D Crossing Explorer](explorer.md) — Live 60 FPS WASM **Two Geodesics** and **Karney Conjecture** ($b/a \in [1.0, 2.5]$) demos.
- [Loxodrome–Orthodrome Research Companion](loxodrome-orthodrome.md) — Companion web summary for the iteration-free geodesic–rhumb trilogy.
- [Mathematical Derivation](derivation.md) — Unified derivations including Section 6.2.1 (Theorems 24–29).
- [Accuracy & Benchmarks](accuracy.md) — Full 45-digit error tables and GeographicLib timing comparisons.
