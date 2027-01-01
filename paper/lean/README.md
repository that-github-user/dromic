# Lean proofs for "Geodesic Intersections on an Ellipsoid of Revolution"

This folder settles a conjecture of Karney on segments that are the only shortest paths between their
ends. For an ellipsoid of revolution with the flattening f < 1 the conjecture is true if and only if
f ≥ -1. The polar axis is then at most twice as long as the diameter of the equator. This includes the
sphere, all oblate ellipsoids, and the whole range -1/4 ≤ f ≤ 1/5 for which the conjecture was stated. The
folder also proves every other lemma, theorem, and corollary of the paper `two_geodesics.tex` that speaks
about ellipsoids of revolution. The most important one is a lower bound for the lengths between two crossings
of two geodesics. The proofs are written in [Lean 4](https://lean-lang.org) on top of its library
[Mathlib](https://github.com/leanprover-community/mathlib4), version 4.33.0.

There are no exceptions: meridians, the equator, and pairs of mirror images are included. Two geodesics
count as different if they are different curves, so the same geodesic in the opposite direction is not a
different one. No theorem of differential geometry is assumed. The proofs start from the definition of a
geodesic as a curve in space and of the length of a curve as the supremum over all inscribed polygons.

For many other surfaces the paper uses Toponogov's comparison theorem, which Mathlib does not contain. The
file `Comparison.lean` checks this part, starting from Toponogov's theorem, see below.

## The statements

The equatorial radius is 1. A `Geodesic` consists of the azimuth and the longitude where it crosses
the equator. `g.point f σ` is its point in space at the arc `σ` on the auxiliary sphere, `g.length f σ`
the length from the equator to this point, and `g.track f` the set of all its points.

| Paper | Lean | Content |
|---|---|---|
| Setting | `Geodesic.point_mem` | the curves lie on the ellipsoid x² + y² + (z/(1 − f))² = 1 |
| Setting | `Geodesic.eVariationOn_point` | `length` is the length of the curve, as the supremum over all inscribed polygons |
| Setting | `Geodesic.hasDerivAt_tangent` | the unit tangent turns only in the direction of the normal, so the curves are geodesics |
| Setting | `Geodesic.exists_of_direction` | such a geodesic runs through every point in every direction |
| Setting, cut points | `isShortest_iff` | 0 ≤ f < 1: a segment of any geodesic is a shortest path between its ends if and only if it covers at most half a revolution |
| Setting, cut points | `isShortest_iff_lon` | f ≤ 0: a segment that is no part of a meridian is a shortest path if and only if its longitude changes by at most π |
| Setting, cut points | `exists_shortest_arc` | f ≤ 0: any two points are joined by a segment that is a shortest path |
| Setting | `onlyShortest_iff` | f ≤ 0: a segment that is no part of a meridian is the only shortest path between its ends if and only if its longitude changes by less than π |
| Setting | `onlyShortest_meridian` | f < 1: every part of a meridian without a pole is the only shortest path between its ends, too |
| Lemma 1 | `Pair.strictMono_gap`, `Pair.strictMono_sum`, `Pair.strictMono_difference` | equal latitudes |
| Theorem 2 | `existsUnique_crossing`, `exists_numbers`, `numbers_unique` | one crossing for every pair of integers, for all f < 1 |
| Theorem 3 | `distance_theorem` | -1 ≤ f < 1: the lengths between two crossings add up to the lengths to both cut points at least |
| Theorem 3 | `distance`, `distance_prolate_of_lon` | the same with half a revolution of each geodesic for 0 ≤ f < 1, and with the places where the longitude has changed by π for -1 ≤ f < 0 |
| Lemma 4 | `Pair.half_le_add` | half a revolution |
| Lemma 5 | `two_circles_theorem` | -1 ≤ f < 0: the sum of the curvatures of two circles is not positive |
| Theorem 6 | `ComparisonSpace.cuts_le_ways`, `ComparisonSpace.cuts_le_ways_of_far`, `ComparisonSpace.end_eq_cut`, `ComparisonSpace.end_eq_cut_of_far` | two geodesics between two points, starting from Toponogov's theorem, under both assumptions, and the case of equality for each of them |
| Corollary 8 | `spacing_theorem`, `closest_theorem` | -1 ≤ f < 1: the smallest distance between two crossings, which is the largest possible bound, and the test for the closest crossing |
| Corollary 8 | `cutLength_oblate`, `cutLength_prolate`, `existsUnique_latitude` | the smallest length to a cut point: πb for 0 ≤ f < 1, and the formula of Appendix A.5 for -1 ≤ f < 0 |
| Corollary 9 | `karney_conjecture` | Karney's conjecture for -1 ≤ f < 1 |
| Corollary 9 | `karney_of_lon` | -1 ≤ f < 0: the same for all segments whose longitudes change by less than π, without the notion of a shortest path |
| Corollary 9, last remark | `ComparisonSpace.karney` | Karney's conjecture for other surfaces whose cut points are at least as far away as the bound, starting from Toponogov's theorem |
| Theorem 10 | `karney_fails` | f < -1: two segments for which the conjecture is false |
| Corollary 9 and Theorem 10 | `karney_iff` | for f < 1 the conjecture is true if and only if f ≥ -1 |
| Theorem 11 | `passes_cross` | 0 ≤ f < 1: which passes through the same hemisphere cross, and where |
| Theorem 12 | `small_angles`, `small_angles_meridian`, `angle_axis` | 0 ≤ f < 1: the bound for small angles, also for geodesics of the same steepness and for meridians, and the angle between two great circles |

The conjecture reads as follows.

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

Two segments of different geodesics are given, between the arcs `u₁`, `v₁` and `u₂`, `v₂`. Each of them
is the only shortest path between its ends. If they cross in `Q`, then every other crossing `R` of
the two geodesics is farther from the midpoints of the segments than `Q`. `fromMidpoint` is the
length from the midpoint. `OnlyShortest` compares a segment with all continuous curves on the
ellipsoid: every curve with the same ends that does not simply follow the segment is longer.
`KarneyConjecture f` is this statement for all geodesics on the ellipsoid with the flattening `f`, and
`karney_iff` says that it is equivalent to `-1 ≤ f`.

## The proof for prolate ellipsoids

Section 3.2 and Appendix A of the paper describe this proof. A *ray* is a geodesic from a fixed point `Q`,
given by its azimuth, and its variable is the arc or the change of the longitude, `swing`.

1. *Shortest paths* (`Calibration.lean` to `Segments.lean`). An arc of a geodesic that is not a meridian
   is a shortest path if it covers at most half a revolution and if its longitude changes by at most π
   (`shortest_of_arc`). This holds for all f < 1, and the second condition is sufficient for f ≤ 0
   (`shortest_of_lon`). There any two points are joined by such an arc (`exists_shortest_arc`), and a
   shortest path has no corners (`no_corner`).
2. *Neighboring rays* (`Longitude.lean` to `Bound.lean`). `field` is the distance between neighboring rays,
   divided by the angle between them. Sturm's comparison shows that it is positive up to a change of the
   longitude by π (`field_pos_of_swing`), and it bounds its logarithmic derivative (`wron_half_nonneg`).
   The sharper comparison with the equator is `lead_nonneg`. Its core is the passage of a ray close to a
   pole, `margin_nonneg`.
3. *Two circles* (`Fan.lean`, `Circles.lean`). The lemma follows from these bounds (`two_circles`) if the
   second geodesic descends at its cut point. This is the case that the proof needs. `TwoCircles.lean` adds
   the other cases (`two_circles_theorem`).
4. *Turning a geodesic* (`Reach.lean` to `Meeting.lean`). `gain` is the excess of the lengths to the meeting
   point of two rays over the lengths to their cut points. By the first variation (`hasDerivAt_gain`) and
   the lemma it does not become negative while one ray turns (`gain_nonneg_of_dip'`).
5. *Geodesics on the ellipsoid* (`Spot.lean` to `Prolate.lean`). The triangle inequality treats the
   crossings after more than one turn around the axis (`sides_cut`), and a limit treats the meridians
   (`north_cut`). The result is `distance_prolate`.
6. *The limit* (`Limit.lean`). For f < -1 two rays close to the equator meet too early (`exists_early`).
7. *The smallest length to a cut point* (`PolarWay.lean` to `Best.lean`). The cut points of the rays close to
   a meridian tend to a point on it (`tendsto_cut`). The length up to this point is smallest if the meridian
   leads from a certain latitude over the pole to the same latitude, and no cut point is closer (`le_cut`).

On oblate ellipsoids the conjecture needs only that the only shortest paths cover at most half a revolution
(`OnlyShortest.short`). `Oblate.lean` shows that shortest paths end exactly there. A longer segment has a
shorter counterpart that passes the vertex on the other side of the equator.

`onlyShortest_iff` and `Meridian.lean` are tests of the definitions. They show which segments are the only
shortest paths between their ends, so the conjecture does speak about something.

## Other surfaces

`Comparison.lean` does not speak about ellipsoids. The number κ > 0 is the lower bound of the curvature,
1/r² in the paper. A `ComparisonSpace M κ` is a metric space `M` together with a set of geodesics, given
as curves of unit speed on the whole line, and the angles between them. It has the properties that
the proof uses:

* A geodesic is not shorter than the distance between its ends. It can start at each of its points,
  and it can be traversed backward.
* The opposite direction has the supplementary angle, and two geodesics with the same start and the
  same direction are equal.
* `hinge`: if two geodesics start in the same point, the first one is a shortest path, and the second
  one is not longer than π/√κ, then their ends are not farther apart than on a sphere of curvature κ.

On a complete Riemannian manifold whose sectional curvature is at least κ > 0 the first two groups are
elementary, and the last property is Toponogov's theorem. The file does not prove that such manifolds
have these properties. It proves what follows from them. As a test of the definition `Sphere.lean`
shows that the unit sphere has all of them, and that Karney's conjecture follows there
(`UnitSphere.karney`).

```lean
theorem ComparisonSpace.cuts_le_ways (C : ComparisonSpace M κ) (hκ : 0 < κ) {g h : ℝ → M}
    (hg : g ∈ C.geodesic) (hh : h ∈ C.geodesic) (hne : g ≠ h) (h0 : g 0 = h 0) {x y c d : ℝ}
    (hx : 0 ≤ x) (hy : 0 ≤ y) (hX : g x = h y) (hc : IsCut g c) (hd : IsCut h d)
    (hlong : π ≤ √κ * (x + y)) : c + d ≤ x + y
```

Two different geodesics lead from one point to another with the lengths `x` and `y`, and `c` and `d` are
the lengths up to their cut points. If `x + y` is at least π/√κ, half a great circle on the sphere of
curvature κ, then `x + y` is at least `c + d`. The same is true if `c` and `d` are at least π/(2√κ)
(`ComparisonSpace.cuts_le_ways_of_far`). The proof uses the law of cosines on the sphere where the
paper uses opposite points. If `x + y = c + d` is larger than π/√κ, and if `x` and `y` are positive,
then the common end is the cut point of both geodesics (`ComparisonSpace.end_eq_cut`), unless the
second geodesic runs back along the first one. If `c` and `d` are at least π/(2√κ), this is also true for
`x + y = c + d = π/√κ` (`ComparisonSpace.end_eq_cut_of_far`).

## The decisions of the program

The package `dromic` uses these theorems to compute crossings on the Earth. Whether it finds the right ones
depends on a few decisions. The file `Program.lean` contains the rules behind them in the form in which the
source code applies them (`geodesic_crossings.rs` and `geodesic_lines.rs` in the crate `dromic-core`).

| Decision | Lean | Content |
|---|---|---|
| Do two passes cross? | `Program.rule_radians`, `Program.rule_start` | the test in 64-bit integers, where whole revolutions drop out, is that of Theorem 11 |
| Is every crossing found, and none twice? | `Program.existsUnique_passes`, `Program.pass_moves` | whatever the rounded longitudes are, each pair of numbers of Theorem 2 belongs to exactly one pair of passes. Rounding moves a crossing at most to the next pass |
| In which half of a pass do they cross? | `Program.middle_first`, `Program.middle_second`, `Program.middle_safe` | the middles of both passes show it, and small errors do not change the answer |
| Is a crossing the closest one? | `Program.closest_of_passes`, `Program.beyond_neighbors` | the bound for passes, and how far away all crossings beyond the neighboring passes are |
| Which passes can a segment touch? | `Program.two_passes` | two neighboring ones. If it starts on the equator, these are the passes on both sides of its start |
| Can two segments have another crossing? | `Program.unique_on_segments`, `Program.common_end` | not if they are together shorter than a pass of each geodesic, or if they share exactly one end |
| Which of the two opposite crossings of the great circles can belong to two segments, and with which arcs? | `Program.segments_choice`, `Program.choice_arc`, `Program.same_turn`, `Program.lost_le` | Lemma 13 of the paper, with the formulas of the program |

Two things are not proved here: that the source code contains these rules without a slip of the pen, and that
its rounding errors are as small as the rules assume. For both, `paper/independent_check.py` compares the
program with a second one in 128-bit arithmetic.

## Check the proofs

[Install Lean](https://lean-lang.org/install/) and run

```sh
lake exe cache get        # the compiled library, several gigabytes
lake build
```

in this folder. The build must end without errors and without the word `sorry`. A file with the lines

```lean
import Crossings
#print axioms Crossings.karney_iff
```

shows what the proof rests on. The answer names `propext`, `Classical.choice`, and `Quot.sound`, the
three standard axioms of Lean, and nothing else. The command `lake env leanchecker Crossings` lets
the kernel of Lean check all compiled proofs once more.

## The files

| File | Content |
|---|---|
| `Geodesic.lean` | arc, longitude, and length; half a revolution; the curves in space |
| `Curve.lean`, `ArcLength.lean`, `Complete.lean` | length in space, the geodesic equation, all geodesics |
| `Numbering.lean`, `Main.lean` | equal latitudes, all crossings numbered by two integers |
| `Distance.lean`, `Points.lean`, `Theorem.lean` | the distance between two crossings for f ≥ 0 and its consequences |
| `Shortest.lean`, `Equator.lean`, `Karney.lean` | only shortest paths, segments of the equator, the conjecture for f ≥ 0 |
| `Calibration.lean`, `LowerBound.lean` | a lower bound for the length of every curve between two points |
| `Family.lean`, `Minimal.lean` | how this bound depends on the constant of Clairaut |
| `Arcs.lean`, `Existence.lean` | shortest arcs, and shortest paths between any two points for f ≤ 0 |
| `Parameter.lean`, `Ray.lean`, `Path.lean`, `Hinge.lean`, `Frame.lean` | geodesics from one point, their distance, and hinges with short sides |
| `Rays.lean`, `Segments.lean`, `Meridian.lean` | no corners, pieces of shortest paths, and parts of meridians |
| `Longitude.lean`, `Sturm.lean`, `Vertex.lean`, `Bound.lean` | the distance between neighboring rays and its comparison with the equator |
| `Fan.lean`, `Circles.lean` | rays as coordinates, and the lemma of the two circles |
| `Reach.lean`, `Turning.lean`, `Gain.lean`, `Excess.lean`, `Meeting.lean` | one ray turns, and the excess does not become negative |
| `TwoCircles.lean` | the lemma of the two circles for all pairs of geodesics |
| `Spot.lean`, `Corner.lean`, `North.lean`, `Prolate.lean` | from rays to geodesics, the meridians, the theorem and the conjecture for -1 ≤ f < 1 |
| `Limit.lean` | the conjecture is false for f < -1 |
| `Passes.lean`, `SmallAngles.lean` | which passes cross, and the bound for small angles |
| `Oblate.lean` | where shortest paths end for f ≥ 0, and the distance theorem for -1 ≤ f < 1 |
| `PolarWay.lean`, `CloseRays.lean`, `Nearest.lean`, `Best.lean` | the smallest length to a cut point, and the best bounds |
| `Comparison.lean`, `Sphere.lean` | the proof of the paper for other surfaces, and the sphere as an example |
| `Program.lean` | the decisions of the program |
