# Machine-checked proofs

This folder contains proofs for the proof assistant AnTT. They belong to four papers.

* The *theory paper* is *Crossings of a Loxodrome and a Geodesic*. All its results from Proposition 1 to Theorem 9 are proved here, for every ellipsoid with f < 1. They count the crossings, bring the crossing equation into a cubic normal form, and bound the error of the formula that gives a crossing from fixed samples. Theorems 10 to 15 are proved here as well, as far as the table below says. They state that a crossing has no closed form, how the crossings are permuted if the offset runs through a loop, how the curves can touch, and how a crossing moves. The results of the supplement on related problems are proved here, too, except for Theorem 34 (b). They give the geodesic between two points, the crossings of two geodesics and of two loxodromes, and the distances from geodesics and loxodromes with a fixed number of explicit steps.
* The *algorithm manuscript* is *All Crossings of a Geodesic and a Loxodrome on the Ellipsoid, without Iteration*. Three of its theorems are proved here, on monotone pieces, on segments, and on the closest crossing, together with its Proposition 7 and its Theorems 8 and 9. Theorem 9 is the step that the compiled solver takes.
* The *one-evaluation paper* is *Crossings of a Geodesic and a Loxodrome from One Evaluation in Double Precision*. It describes the solver that chooses a crossing in single precision and evaluates it once in double precision. Its Lemma 2 on shortest paths and all its theorems, 3 to 9 and 12 to 17, are proved here, Theorem 13 for geodesics only. Its Proposition 10, which bounds the rounding errors, rests on a program. `paper/theorem_tests.py` tests the theorems that turn such bounds into decisions once more, by numerical examples. Sections 6.2 and 6.3.11 of `docs/derivation.md` contain the same theorems, under other numbers.

* The *two-geodesics paper* is *Geodesic Intersections on an Ellipsoid of Revolution: Proof of a Conjecture of Karney*. Its Theorems 2, 3, 11, and 12 and the bounds and the conjecture that follow from Theorem 3 are proved here for f ≥ 0. The files use the numbers of Section 6.2.1 of `docs/derivation.md`, where these theorems are 24, 27, 25, and 26. The folder `paper/lean` contains other proofs of all of these results in Lean 4. They include all special cases and prolate ellipsoids, and they show that the conjecture is true if and only if f ≥ -1.

AnTT is part of Anthropic's Rattle repository, which was published on December 17, 2026.
`src/Results.antt` and `src/Main.antt` state the results in the form of the papers. `src/Results2.antt` and `src/Main2.antt` name the newer results, Theorems 10 to 15 of the theory paper and Theorem 9 of the algorithm manuscript. `src/Results3.antt` names the results on the geodesic between two points, and `src/Results4.antt` those on the crossings of two geodesics or two loxodromes and on distances. `src/Results5.antt` names the results of the one-evaluation paper, and `src/Results6.antt` those on all crossings of two geodesics. The other files contain the definitions and the proofs.

## What is proved

**Theory paper, Proposition 1 to Theorem 9** (`src/Results.antt`)

| Result | Names | Remarks |
|---|---|---|
| Proposition 1, Kepler Form | `proposition_1a`, `proposition_1b`, `proposition_1c` | |
| Theorem 2, Exact Number of Crossings | `theorem_2_one`, `theorem_2`, `theorem_2c` | |
| Corollary 3, Finite Arcs | `corollary_3` | One division of the arc serves all offsets. Every open piece inside the latitudes of the loxodrome contributes the integers strictly between the values of G at its ends, and every end point of a piece at which the arcs meet counts once. |
| Theorem 4, Secant Law | `theorem_4a`, `theorem_4b`, `theorem_4c` | Part (a) holds uniformly for all offsets and first points. |
| Theorem 5, Cubic Normal Form | `theorem_5` | |
| Lemma 6, Quotient of Two Sums | `lemma_6`, `lemma_6_limit`, `limit_at_sample` | The last two are the limit for Y(t_j) = y_*, for complex values and for the real quotient of Theorems 8 and 9. |
| Theorem 7, Real Values Only at Real Points | `theorem_7` | |
| Theorem 8, Crossings from Fixed Samples | `theorem_8a`, `coordinates`, `meridian_length`, `theorem_8b` | Part (a) holds for every function Z with an analytic continuation. The six coordinates of the paper are such functions. In part (b) the constants for a radius R serve every ellipsoid with this radius or a larger one. |
| Theorem 9, One Bound for All Ellipsoids | `theorem_9`, `theorem_9_small` | |

**Theory paper, Theorems 10 to 15** (`src/Results2.antt`)

| Result | Names | Remarks |
|---|---|---|
| Theorem 10, No Closed Form | `theorem_10a`, `theorem_10b`, `theorem_10_transcendental`, `theorem_10_constants`, `theorem_10_equations` | The whole statement, with any field F of functions of the offset that is closed under the derivative and over which cos σ is not algebraic. The paper takes for F all functions that are meromorphic in the whole plane. Lemma 26 of the paper says that cos σ is not algebraic over them, and `theorem_10_transcendental` proves this for polynomials with entire coefficients. This is sufficient, because meromorphic functions are quotients of entire functions. |
| Theorem 11, Permutations of the Crossings | `theorem_11`, `theorem_11_inverse`, `theorem_11_real`, `theorem_11_cosine`, `theorem_11c_independence` | Parts (a) and (c) completely. For part (b), `theorem_11` shows that no group which contains the permutations along the closed polygons outside of V is almost solvable relative to a branch. That formulas of the kind in the paper have almost solvable groups is Khovanskii's theorem, which is not included, and neither is the step from the four coordinates to cos σ. |
| Theorem 12, Arithmetic of Contact | `theorem_12a`, `theorem_12b`, `theorem_12b_transcendental`, `theorem_12b_points`, `theorem_12b_azimuth` | Parts (a) and (b), with Baker's theorem as a hypothesis. Part (c) is not included. |
| Corollary 13, Bearing between Two Places | `corollary_13` | With the same hypothesis. |
| Theorem 14, Motion of a Crossing | `theorem_14a`, `theorem_14b`, `theorem_14c`, `section_2_geodesic` | Part (a) includes that the moving crossing exists and is the only one nearby. |
| Corollary 15, A Safe Range | `corollary_15` | |
| Proposition 32, Levers and Lengths | `proposition_32a`, `proposition_32b`, `proposition_32c_geodesic`, `proposition_32c_loxodrome` | All parts. In part (a) the reduced lengths are solutions of the Jacobi equation, and the formula is multiplied by the one between the two points. |
| Corollary 33, Derivatives of All Orders | `corollary_33`, `corollary_33_rate`, `corollary_33_offset`, `corollary_33_contact`, `corollary_33_sharp` | All parts, for data in any normed space and derivatives along any directions, one after the other. The distance p in the Mercator plane enters as a real analytic function that vanishes at the crossing. `corollary_33_rate` shows that its derivative along a geodesic is sin(γ - α) divided by the radius of the parallel. The last three show that the exponent cannot be reduced. |

**Theory paper, the geodesic between two points** (`src/Results3.antt`), for 0 < f ≤ 1/290

| Result | Names | Remarks |
|---|---|---|
| Theorem 34, The Geodesic between Two Points | `theorem_34a`, `geodesic_34` | Part (a). `geodesic_34` says that λ(ω) and s(ω) are the longitude difference and the length of the geodesic in `Curves.antt` and `Lengths.antt`, and that S is the sine of its azimuth at the equator. Part (b) is not included. Its proof needs interval arithmetic on about 10,000 boxes, which the script `inverse_bound.py` of the paper carries out. |
| Theorem 35, One Formula for All Pairs of Points | `theorem_35a`, `theorem_35b`, `theorem_35c`, `theorem_35_center`, `theorem_35_step` | All parts. The last two say that the center and the numbers of one step exist. In part (a) none of the four samples is the solution itself. |

**Theory paper, crossings of two geodesics or two loxodromes, and distances** (`src/Results4.antt`)

| Result | Names | Remarks |
|---|---|---|
| Theorem 37, Crossings of Two Geodesics | `theorem_37a`, `theorem_37b`, `theorem_37c` | All parts, for 0 < f ≤ 1/290 and geodesics that are not meridians. In part (b) the second sample is the pair of points next to the first one. In part (c) the azimuth of each geodesic is counted where it crosses the equator northward, and the lengths lead up to X itself. |
| Proposition 38, Two Loxodromes | `proposition_38a_place`, `proposition_38a_all`, `proposition_38a_exists`, `proposition_38a_conformal`, `proposition_38b`, `proposition_38b_parallel`, `proposition_38c` | All parts. `proposition_38a_exists` says that every crossing in part (a) has a latitude. Part (c) is proved for the two sums with explicit decimal coefficients, on WGS84. |
| Proposition 39, Foot on a Geodesic | `proposition_39`, `proposition_39_scale`, `proposition_39_sphere`, `proposition_39_first` | Both formulas, for every f < 1. The first one is proved as in the paper, by the equation for the way of the foot on the ellipsoid, the same equation on the sphere, and their quotient, where cos γ₃ is not 0. The geodesic scale is the solution of the Jacobi equation. |
| Proposition 40, Foot on a Loxodrome | `proposition_40a`, `proposition_40b`, `proposition_40c`, `proposition_40d_stationary`, `proposition_40d_increases`, `proposition_40d_nearest` | All parts, for every f < 1, and with e² ≥ 0 in part (c). In part (b) the reduced length and the scale are the solutions of the Jacobi equation. In part (d) the real part is written out. |
| First variation of the length | `first_variation` | How the length of a geodesic changes if its end points move, for every f < 1. The paper uses this classical formula in several places. |

**Algorithm manuscript** (`src/Main.antt`, and `src/Main2.antt` for Theorem 9)

| Result | Names | Not included |
|---|---|---|
| Theorem 1, Clairaut Partition | `theorem_1_rate` (Eq. 12), `theorem_1_critical` (Eq. 13), `theorem_1a`, `theorem_1b`, `one_crossing` | Eq. (11) and the remark on contacts |
| Theorem 2, At Most Three Crossings | `theorem_2_three`, `theorem_2_two` | geodesics that are meridians or the equator, and the statement that three crossings do occur |
| Theorem 6, First-Integer Rule | `theorem_6a`, `theorem_6b` | part (c), and the behavior of K and J at infinity |
| Proposition 7, Quotient of Two Sums | `proposition_7`, and `lemma_6` and `lemma_6_limit` above | |
| Theorem 8, Sixteen Samples Suffice | `theorem_9` and `theorem_9_small` above | |
| Theorem 9, A Step That Certifies Itself | `theorem_9a`, `theorem_9a_only`, `theorem_9a_monotone`, `theorem_9b`, `theorem_9c`, `theorem_9c_small` | the remark that the number 4 in part (b) cannot be replaced by a smaller one, and the terms of the Taylor series that the program leaves out |

**One-evaluation paper** (`src/Results5.antt`, where every name begins with `one_`), with the numbers in `docs/derivation.md`

| Result | Names | Remarks |
|---|---|---|
| Section 2, Pieces (Theorem 1) | `pieces_rate`, `pieces_critical` | the rate of K and the places where it vanishes |
| Lemma 2, Shortest Paths (in the proof of Theorem 14) | `lemma_2`, `lemma_2_ways` | For arcs of at most half a revolution, for every f with 0 ≤ f < 1, and against every path that consists of differentiable pieces and avoids the poles. The remark that half a revolution is the exact limit is not included. `lemma_2_ways` is the form in which Theorems 3 and 15 use the lemma. |
| Theorem 3, Two Candidates (Theorem 14) | `theorem_3`, `theorem_3_any_curve`, `two_candidates` | `theorem_3_any_curve` is the inequality of its proof for any curve in place of the loxodrome. `two_candidates` is the statement that follows from the theorem. |
| Theorem 4, Half a Revolution (Theorems 12 and 22) | `theorem_4a`, `theorem_4b_ahead`, `theorem_4b_behind`, `theorem_4c` | In part (b) the change of J on the way is bounded by S times the change of K. Part (c), which is Theorem 22 of the derivation, includes the lengths L/2 and 3L/2. |
| Theorem 5, Next Crossing (Theorem 13) | `theorem_5a`, `theorem_5b`, `theorem_5c` | Part (b) is for one of the pieces of part (a), with no crossing before it. |
| Theorem 6, One Evaluation (Theorem 11) | `theorem_6` | |
| Theorem 7, Error of a Guess (Theorem 17) | `theorem_7a`, `theorem_7b`, `theorem_7_sheet` | Both parts, for every function H with the rate w E, and in part (b) with a rate at χ₁ that is not 0. `theorem_7_sheet` says that 2πK is such a function of the arc from a vertex. |
| Theorem 8, Hidden Crossings (Theorem 16) | `theorem_8` | |
| Theorem 9, Decision (Theorem 18) | `theorem_9` | For any division of the revolution around the start into pieces, and for arbitrary computed values of K and J at their ends with errors of at most ε and ε_J. A crossing that has been confirmed lies with its piece on a stretch on which K is monotone, as Theorem 7 (b) gives it. |
| Theorem 12, Loxodromes Close to a Parallel (Theorem 15) | `theorem_12_order`, `theorem_12a`, `theorem_12b_sheet`, `theorem_12b_side`, `theorem_12_symmetry`, `theorem_12c_halves`, `theorem_12d`, `theorem_12d_wide` | All parts, for a loxodrome that starts on the northern hemisphere or on the equator. `theorem_12d_wide` is the number for u ≤ 0.57 cos α₀, which Theorem 15 uses. |
| Theorem 13, Great Circles (Section 6.2) | `theorem_13a`, `theorem_13a_formula`, `theorem_13a_sharp`, `theorem_13b`, `theorem_13c_ends`, `theorem_13c` | All parts, with κ₁ = κ₀ in part (b), for geodesics that do not pass through a pole. The images of those that do are great circles. `theorem_13a_sharp` shows that the bound of the curvature is attained. |
| Theorem 14, Segments of Both Kinds (Theorem 20) | `theorem_14a`, `theorem_14a_beyond`, `theorem_14b`, `theorem_14c`, `theorem_14_rates`, `theorem_14_third_rate` | All parts. The last two names are the rates on which the proof of part (c) rests. |
| Theorem 15, Choice Close to a Parallel (Theorem 19) | `theorem_15a`, `theorem_15a_near`, `theorem_15b`, `theorem_15c`, `theorem_15d` | All parts. Part (c) says that no crossing is closer than any number z that is at most L, at most the total length for each candidate, and at most the bound (30) for each candidate. This is the statement of the paper. |
| Theorem 16, Accepted Steps (Theorem 21) | `theorem_16` | |
| Theorem 17, Choice of the Next Crossing (Theorem 23) | `theorem_17a`, `theorem_17b`, `theorem_17a_straight`, `theorem_17b_straight`, `theorem_17_turning`, `theorem_17_rising` | Both parts, for a K that turns and for one that never does. The last two say when K turns, and that it has three pieces around every position then. |

**All crossings of two geodesics** (`src/Results6.antt`), with the numbers in `docs/derivation.md`, for 0 ≤ f < 1

| Result | Names | Remarks |
|---|---|---|
| Theorem 24, One Crossing for Every Pair of Integers | `theorem_24_one`, `theorem_24_all`, `theorem_24_label` | For every f < 1. The three names say that each pair has exactly one crossing, that every crossing belongs to a pair, and that it belongs to one only. |
| Theorem 25, Which Passes Cross | `theorem_25`, `theorem_25_next` | The second one is the statement on the passes one revolution earlier and later. It is an inequality between the longitudes. |
| Theorem 26, Small Angles | `theorem_26`, `theorem_26_two_samples` | For f ≤ 1/2, with geodesics of equal steepness included. The derivation and the proof in `paper/lean` treat all f < 1 with a slightly better estimate of one term. The second one says for 0 < f ≤ 1/290 that both samples of Theorem 37 of the theory paper lead from the starts of the passes to every crossing. |
| Theorem 27, Distance between Two Crossings | `theorem_27`, `theorem_27_least`, `theorem_27_closest`, `theorem_27_segments` | The bound, the inequality H ≥ πb, and parts (a) and (b). Part (b) is stated for segments of at most half a revolution. A segment of exactly half a revolution has to lead from vertex to vertex. |

Apart from Theorem 26, one geodesic is steeper than the other, and it is not a meridian. For the bound of Theorem 27, two geodesics of equal steepness, meridians, and the equator follow by continuity, which is not in the files. The strict inequality of part (b) needs a closer look in these cases, because it does not survive a limit. They are not in the files, either. A segment that is the only shortest path between its ends has the properties that part (b) requires. The derivation gives the reason, and the files leave it out. The proof in `paper/lean` contains all of these steps.

The names `theorem_9` and `theorem_9_small` belong to Theorem 9 of the theory paper, and the names with a letter after the number to Theorem 9 of the algorithm manuscript.

## The error bound in words

Take an ellipsoid with f < 1, a geodesic that is neither a meridian nor the equator, an oblique loxodrome, a crossing σ_*, and a window of length ℓ that contains it. The crossing may be a point of tangency. Then the quotient of two sums over J ≥ 16 fixed samples differs from σ_* by less than

* 4.6 × 10⁻¹⁷ rad if ℓ ≤ R/2, where R = 1 for f ≤ 0 and R = √((1 - e)/(1 + e)) for f > 0,
* 2.5 × 10⁻¹⁷ rad if f ≤ 1/290 and ℓ ≤ 9/20, which is 0.16 nm on the Earth,
* 5.9 × 10⁻¹⁷ rad if f ≤ 1/100 and ℓ ≤ 9/20.

These bounds hold for Y = τ and every slope T of the loxodrome. The second one for |f| ≤ 1/290 and the third one for |f| ≤ 1/100 also hold for Y = G, if 0 ≤ T ≤ (2/π) artanh(sin α₀). There T = 0 is a loxodrome along a meridian.

## The step that certifies itself, in words

Take an ellipsoid with f ≤ 1/100, a geodesic that is neither a meridian nor the equator, and an oblique loxodrome. Let u be the coordinate on the geodesic with tan(v/2) = tan(α₀/2) sinh u, where v is the arc from the vertex, and regard the crossing function G as a function of u. A crossing is a place where G has a given value G_*. Suppose that a place u₀ passes two checks:

* |G_* - G(u₀)| ≤ 0.0014 |G'(u₀)|,
* 512 |G_* - G(u₀)| ≤ |G(u₀) - c|, where c is the value of G at the critical point on the side of u₀. If G has no critical points, c stands for the two imaginary numbers that take the place of these values.

Then there is a crossing at a distance of less than 1/600 from u₀, and one step with seven merged samples at u₀ gives its arc with an error of less than 9 × 10⁻¹⁸ rad, which is 0.06 nm on the Earth. For 0 ≤ T ≤ (2/π) artanh(sin α₀) and |f| ≤ 1/100 the first check is sufficient.

## What the proofs take as given

* **The curves.** The statements for the theory paper start from the rates (8) of the geodesic in the Mercator plane and from the crossing equation (13), in which the loxodrome appears through its slope T and its offset ξ. The short step from the straight line (4) to this equation is not in the files. Where latitudes or lengths occur, in Corollary 3 and in the coordinates of Theorem 8, they also use Eqs. (6) and (7). The ends of the loxodrome in Corollary 3 are given by sin β. The statements for the algorithm manuscript start from Eqs. (4) to (7) there. That a geodesic satisfies these equations is Clairaut's classical result and is not proved here.
* **The random great circle.** Theorem 4(c) takes sin α₀ uniformly distributed on (0, 1) and, independently, an offset uniformly distributed on an interval of length 2π. That this describes a uniformly random great circle is not proved here.
* **Symmetry.** The files consider only 0 < α₀ < π/2 and T > 0, or T ≥ 0 in `theorem_9_small`. The papers obtain the other cases by reflections.
* **Functions of the offset.** Theorem 10 and the independence in Theorem 11 hold in every field with a derivation whose constants are the complex numbers. The files derive the differential equations of a crossing and of its coordinates from G(σ) = ξ (`theorem_10_equations`). That the germs of meromorphic functions of ξ at a point form such a field is a standard fact and is not in the files. The same is true for Weierstrass's theorem that every meromorphic function in the plane is a quotient of two entire functions.
* **Branches of a crossing.** Theorem 11 represents a crossing by the point (c, v) = (cos σ, w sin σ) of the curve v² = (1 - c²)(1 - e² (sin² α₀ + cos² α₀ c²)), and it follows the solution of the differential equation dG = dξ along paths of complex offsets. The files show that near every arc without contact this solution is the inverse function of G (`theorem_11_inverse`), that all real crossings are branches of one solution (`theorem_11_real`), and that different points give different branches of cos σ (`theorem_11_cosine`). Loops are closed polygons.
* **Khovanskii's theorem.** It says that functions which are built from elementary functions and single-valued functions with countably many singular points, by composition, derivatives, integrals, and algebraic equations, have almost solvable groups of permutations. Theorem 11(b) needs it, and it is not in the library.
* **Baker's theorem.** Linear relations between logarithms of algebraic numbers are the subject of Baker's theorem. It is not in the library, so Theorem 12 and Corollary 13 have it as a hypothesis (`Baker` in `Algebraic.antt`).
* **Contact.** Theorem 12 and Corollary 13 start from the equation of the loxodrome in the Mercator plane with the closed form of the isometric latitude. A great circle is given by a normal vector. `theorem_12b_points` and `theorem_12b_azimuth` show that this vector is algebraic for the data of the paper.
* **Motion.** Theorem 14 starts from the differential equations of a geodesic and from a family of such curves whose data are smooth functions of one parameter. The reduced length and the scale are the solutions of the Jacobi equation. The files prove that the geodesic of Section 2 of the paper satisfies the differential equations (`section_2_geodesic`).
* **Moving feet.** In Propositions 39 and 40 (a) and (c) a point, a curve, and the perpendicular between them depend on one parameter. The files assume that the latitude of the foot, the arcs, and the longitudes are differentiable functions of this parameter, and that those that determine the perpendicular have bounded derivatives. By the implicit function theorem this is true wherever two feet do not merge, and it is not proved here. The isometric latitude enters through its rate (3), as a function of the reduced latitude. The first formula of Proposition 39 and Proposition 40 (b) start from the differential equations of a geodesic, like Theorem 14, and their geodesics are smooth functions of the parameter. That the geodesic and its great circle have equal reduced latitudes and azimuths, and that the lengths on both have the quotient a w, enters the first formula of Proposition 39 as a hypothesis.
* **The shortest geodesic.** Theorem 35 speaks of the shortest geodesic between two points with a longitude difference between 0 and π. That it runs eastward and that its arc on the auxiliary sphere is at most π is a classical fact and is not proved here. The files treat the geodesic with these two properties. For f ≥ 0 Lemma 2 of the one-evaluation paper shows that such a geodesic is indeed a shortest path.
* **Shortest segments.** Theorem 2 of the algorithm manuscript uses three properties of them as assumptions. The arc of the geodesic is at most one revolution, its longitude changes by at most 180 degrees, and the loxodrome covers at most 180 degrees of longitude. For the second bound, the arc of the geodesic lies between two neighboring crossings of the equator.
* **Paths.** Lemma 2 of the one-evaluation paper compares a geodesic with paths that are given by the reduced latitude and the longitude as differentiable functions, piece by piece, with the length that the metric gives them. A path through a pole has no longitude there, so the files leave it out. It is a limit of paths that avoid the pole. Theorem 27 of the derivation rests on the same lemma.
* **Pieces.** Theorem 6 of the algorithm manuscript is stated for bounded pieces. On an unbounded piece it applies to every bounded part.
* **Axioms.** Every result uses excluded middle and the axiom of choice (`Prim.Axiom.lem` and `coded.Choice.eps`), like ordinary mathematics, and no other axiom.
* **Arithmetic.** Both checkers use compiled code for the arithmetic of natural numbers.

All results concern exact arithmetic. The rounding errors of a program are not part of them. Theorems 9 and 17 of the one-evaluation paper assume bounds for these errors.

## How to read the statements

A checker confirms what a file states. Whether a statement is the one that the paper means has to be judged by a reader. For this purpose, read `src/Results.antt` and `src/Main.antt`, `lemma_6` in `src/Limit.antt`, and the statements to which `src/Results2.antt` to `src/Results6.antt` and `src/Main2.antt` refer, with the definitions that they use:

| File | Definitions |
|---|---|
| `Curves.antt` | `lon`, `iso`: longitude and isometric latitude along the geodesic. `residual`: the crossing equation of the algorithm manuscript |
| `Theory.antt` | `crossing`: the crossing function G. `IsZeta`: the number ζ. `Continues`, `RealOnlyAtReal`, `HasCoordinate`: the words of Theorem 7 |
| `Lengths.antt`, `Coordinates.antt` | `arc_length`, `meridian`, `latitude`: the other coordinates. `sheet`, `cost`: the numbers K and J of the algorithm manuscript |
| `Formula.antt`, `Nodes.antt`, `Quotient.antt` | `Selected`: the function τ. `real_arc`, `sample_place`, `quotient`, `FromSamples`, `Fits`, `disc_radius`, `steepest`: the formula. `IsQuotient`: the convention for Y(t_j) = y_*. `InStrip`, `ContinuesInStrip`: the domain of Theorem 7 and analytic continuation to it. `angle`, `weight`, `sample`: the samples |
| `Number.antt`, `Pieces.antt`, `Secant.antt`, `Average.antt`, `Random.antt` | `ExactNumber`, `DivisionPoint`, `OnBoth`, `Inside`, `ArcPiece`, `Sheets`, `ArcCount`, `Meets`, `mean_number`, `crossings_on`: how crossings are counted. `critical`: the critical offset ξ_c in Theorem 4 |
| `Sphere.antt`, `Normal.antt` | `radius`: cos β on the sphere. `NormalForm`: the equation of Theorem 5 |
| `Rule.antt`, `Segments.antt`, `Closest.antt` | `Up`, `Down`, `Piece`, `On`, `Best`, `NoCrossing`, `FirstInteger` |
| `Ellipse.antt`, `Main.antt` | `joukowski`, `closed_ellipse`, `boundary`: the ellipse of Lemma 6. `size`, `weighted`, `delta`: the integral over it, the sums, and the number δ |
| `Noformula.antt`, `Coordinatesfree.antt`, `Explicit.antt` | `Crossing`, `Coordinate`: the differential equations of cos σ and of the four coordinates. `Explicit`: the smallest set that contains given functions and is closed under the operations of the paper, which are sums, products, quotients, derivatives, roots of polynomials, and solutions of linear systems of differential equations |
| `Algebraic.antt`, `Ellipsoid.antt`, `Arithmetic.antt` | `Baker`, `Angle`, `Alg`, `RAlg`: the hypothesis, algebraic angles, and algebraic numbers. `isometric`, `parallel`, `meridional`: isometric latitude and radii as functions of the latitude. `OnCircle`, `Touches`: great circles by a normal vector |
| `Model.antt`, `Chart.antt`, `Solutions.antt` | `Shape`: the numbers sin α₀, cos α₀, ρ, and e². `dd`, `ww`, `bb`: cos² β, w², and 1 - ρc as functions of c. `Curve`: the equation of the curve. `Surface`: its points at which dG has neither a zero nor a pole. `Solution`: a solution of dG = dξ on a disc |
| `Polygon.antt`, `Lift.antt`, `Branches.antt` | `total`, `Avoids`: the sum of the edges of a polygon, and a polygon that avoids a set. `Path`: a continuous path. `Continues`, `Leads`: continuation along a path and along a polygon. `Branch`: the values that arise by continuation from a given one |
| `Values.antt`, `Solvable.antt`, `Multivalued.antt` | `Values`, `Along`: the values at one offset and their permutations along closed polygons. `Step`, `AlmostSolvable`: chains of normal subgroups with abelian or finite quotients. `place`, `Uncritical`, `Of`, `ValuesAt`, `By`: the same for the data of the paper |
| `Motion.antt`, `Implicit.antt`, `Safe.antt` | `Geodesic`, `Jacobi`: the differential equations. `Meets`: the moving crossing. `azimuth`: the azimuth of the geodesic |
| `Twopoints.antt` | `b`, `sigma`, `S`, `sine_beta`, `w`, `lambda`, `len`, `reduced`, `q`: the quantities of Appendix J for two points with the reduced latitudes β₁ and β₂, given by s₁ = sin β₁ and s₂ = sin β₂. `len` is the length for a = 1, and `reduced` is the integral of the last step |
| `Geodesicpair.antt` | `Far`, `Near`, `Centered`: the two cases of the center and the scale of the samples. `Laststep`: the numbers that one step gives |
| `Meeting.antt`, `Crosspair.antt` | `Level`, `angle`, `kappa`, `height`, `north₁`, `north₂`, and the approximate lengths: two points of the same latitude on two geodesics, given by the azimuths at the nodes and the arcs from there, and the formulas of Theorem 37 |
| `Twoloxodromes.antt`, `Wgslists.antt` | `ν`, `t₁`, `t₂`: the crossing in the Mercator plane. `gd`: the conformal latitude as a function of the isometric one. `Half`: angles between -π/2 and π/2. The decimal coefficients of the two sums of Proposition 38 (c) |
| `Arcrate.antt`, `Spherevariation.antt`, `Firstvariation.antt` | `width`: w as a function of sin β. `sine_at`: sin β along a great circle. `Reaches`: the start, the azimuths, the arc, and the end of a geodesic on the auxiliary sphere. `length_of`: its length on the ellipsoid. `lag_of`: the longitude difference on the sphere minus that on the ellipsoid |
| `Loxodromefoot.antt`, `Footongeodesic.antt`, `Spherefoot.antt` | `Foot`, `Perpendicular`: a point, its foot on the curve, and the perpendicular. `D`: the distance. `nearness`, `H`: the cosine of the distance on the sphere, and the function whose zero is the foot |
| `Nearcircle.antt` | `height`, `quotient`, `stretch`, `image_speed`: the point of the unit sphere with the geodetic latitude and longitude of a point of the geodesic, and its speed. `ahead`, `aside`, `image_curvature`: the direction of the image, the direction across it, and its curvature. `bulge`: the number Δ of Theorem 13 (b) of the one-evaluation paper |
| `Halfrevolution.antt`, `Lengths.antt` | `squared`: e² as a function of f. `lox_length`: the length of the loxodrome from its start, with a sign |
| `Flat.antt` | `vertex_fall`, `vertex_lon`: isometric latitude below a vertex, and longitude from it |
| `Exceptions.antt` | `Turn`, `Between`: K turns at a place, and K is monotone between two places. `LateTurn`, `OppositePlace`: the two exceptions of Theorem 4 (c) of the one-evaluation paper |
| `Guesserror.antt` | `vertex_cos_sq`, `tilt`: cos² β and the function E of Theorem 7 there, as functions of the arc χ from a vertex |
| `Decision.antt` | `Numbers`: the numbers (i) and (ii) of Theorem 9 there for one piece. `Confirmed`: a crossing that Theorem 7 has confirmed. `Allowed`: the change of J that Theorem 8 allows |
| `Bothkinds.antt` | `direction`: the number N of Theorem 14 there, which has the sign of the rate of F |
| `Shortest.antt` | `Path`: a path made of differentiable pieces, with its length. `reduced`: the reduced latitude of the geodesic. `w`: the number w as a function of sin β |
| `Flatways.antt`, `Flatdecision.antt` | `ShortestPath`: Lemma 2 there for ways along the geodesic and then along a loxodrome. `place`: the place at an arc from a vertex. `below`: the number c of Theorem 15. `Decided`: the conditions of its part (c) for one half revolution |
| `Nextchoice.antt` | `Next`: the next crossing. `Pieces`: the turning points of K around a position. `Rule`: the rule of Theorem 17 (a) there |
| `Geodesiclattice.antt`, `Passes.antt` | `Meet`: two geodesics cross at two arcs and differ by k revolutions there. `branch`: the place where the steeper geodesic has the latitude of the flatter one, on its way to the north or to the south. `Once`, `Never`: one crossing or none on two passes. `Interlaced`: the condition of Theorem 25 |
| `Merged.antt`, `Taylor.antt`, `Local.antt`, `Step.antt` | `taylor`, `coefficient`: Taylor coefficients. `near_point`: G as a function of the distance from u₀. `merged_step`: the quotient for seven merged samples |

Real and complex numbers, functions, derivatives, and integrals come from AnTT's translation of Lean's library Mathlib. Its authors compared the translation with the original by programs, and they do not claim a proof that both agree (`antt/mathlib/TRUST.md`).
AnTT fills in what a source text leaves out, such as instances. Anyone who reads only the source text has to trust this step too. If `check.sh` was given a folder WORK (below), these commands print the complete statement, for `theorem_9` as an example:

```
cd WORK/project
ANTT_CACHE_DIR=WORK/checked RATTLE/antt/target/release/antt type src/Results.antt theorem_9
```

WORK and RATTLE stand for full paths. The statement contains the definitions above by name. With `print src/Formula.antt Selected` in place of `type src/Results.antt theorem_9` AnTT prints a definition.

## Where the proofs differ from the printed ones

* **Theorem 4(a).** The formal proof does not use Weyl's theorem. It writes the number of crossings in n revolutions as n times the mean number plus two differences of sums of fractional parts x - ⌊x⌋ along an irrational rotation. Two such sums over n steps, from any two starting points, differ by at most C + nε, where C depends neither on n nor on the starting points (`Sawtooth.antt`, `Secant.antt`).
* **Theorem 4(b).** The mean number is an integral over the unit disc. It is evaluated once in polar coordinates, along the geodesics, and once along the parallels (`Disc.antt`, `Geodesics.antt`).
* **Theorem 5.** The formal proof uses Theorem 7 (`Cubicform.antt`). Since Im τ has the sign of Im σ, the derivative of τ does not vanish at real points, and H is the inverse function of τ. The paper joins three monotone pieces instead.
* **Theorem 7.** The formal proof works with the longitude ω of the auxiliary sphere in place of the arc σ. For f ≥ 0 it joins two points by a straight segment in the plane of the longitude Λ, and not of the isometric latitude ψ (`Slant.antt`, `Zone.antt`). For f < 0 it uses the isometric latitude on the sphere, like the paper (`Prolate.antt`, `Elongated.antt`). It counts the roots of the cubic equation by a computation with their sum (`Cubic.antt`), and it finds the strip abs(Im u) < arccos e by an estimate on horizontal lines (`Reach.antt`).
* **Theorems 8 and 9.** The proofs follow Appendices D and E of the paper with the same constants. The Schwarz-Pick lemma is replaced by a computation (`Window.antt`), and the number 2 + log sec q for Y = G and f > 0 by the larger numbers 6 and 4.1 (`Heights.antt`, `Bearing.antt`).
* **Theorem 10.** The paper compares two solutions of the equation as maps from a curve. The formal proof has no curve. It compares their orders and residues in discrete valuation rings, which take the place of the points (`Places.antt` to `Same.antt`), and it works with cos σ alone. The step from one linear equation to the next uses the Taylor morphism as in the paper (`Flow.antt`, `Tower.antt`, `Rise.antt`).
* **Theorem 11.** The proof follows Appendix G of the paper, without the covering surface of all crossings. It continues points of the curve along polygons, and a common lower bound for the radii of convergence away from the critical points takes the place of completeness (`Avoid.antt`, `Continue.antt`). The poles at infinity and, on a sphere, the regular points there are treated by hand (`Tail.antt` to `Infinity.antt`). The countable set V also contains the offsets at which cos σ has a pole, so that all continuations in part (a) are free of singularities. In place of the lemma on two solutions the proof compares coefficients of polynomials (`Rotation.antt`).
* **Theorem 35.** The proof follows Appendix J.6 of the paper with the same constants. It writes the integrals over the arc as integrals over the chord between the two points.
* **Theorem 37 (c).** The proof turns one geodesic about the axis like the paper, and it estimates the difference of the longitudes only at the crossing X. This leads to the constant 1/91 in place of 1/92, which is sufficient (`Fromnode.antt`, `Samecircle.antt`, `Fromequator.antt`).
* **Proposition 38 (c).** The proof contains neither complex numbers nor intervals. It inserts the two sums with ten terms into the differential equations that connect the conformal latitude, the latitude, and the length of the meridian. What remains is a polynomial in cos 2ϑ with rational coefficients, and exact arithmetic with natural numbers shows that it is small (`Polylist.antt` to `Merierror.antt`).
* **Propositions 39 and 40 (a).** The proofs derive the first variation of the length by differentiation under the integral sign. If great circles on the auxiliary sphere depend on a parameter t, then ∂w/∂t + e² S ∂/∂t (S/(1 + w)) is the derivative of -e² (∂x/∂τ)(∂x/∂t)/(1 + w) along the arc, where x = sin β, and so only the end points contribute (`Arcfamily.antt`, `Arcintegral.antt`).
* **Theorem 9 of the algorithm manuscript.** The proof follows Appendix B of the manuscript. Carathéodory's inequality is proved in `Taylor.antt` by averages over circles.
* **Theorem 4(c) of the one-evaluation paper.** The proof bounds the way of a place near the equator by the largest value of cos β on it, so it does not need the number c₊ of the paper (`Exceptions.antt`).
* **Theorem 9 of the one-evaluation paper.** The formal proof also shows that a closest crossing exists, because J grows with the distance from the start. The check showed that the second exception has to be tested with the computed K at both positions opposite to the start. An earlier draft of the paper did not say so. The program derives both values from one number, so its test covers both.
* **Theorem 14(c) of the one-evaluation paper.** The hypothesis that ςN changes from negative to positive values is not necessary, because part (b) applies without such a change.
* **Theorem 15(c) of the one-evaluation paper.** The printed proof follows the formal one, in which the case that the turned start passes the geodesic became shorter.

## How they were checked

* AnTT's main checker accepted all 7,791 definitions and proofs in these files in one run, starting from an empty cache. There are no gaps.
* AnTT's second checker then checked everything again, including the parts of the mathematical library that the proofs use. These are 815,529 items, and all passed.
* As a test, three false versions of Theorem 9 of the theory paper were carried into the definitions and lemmas, so that only the mathematics could stop them. They claim the bounds for four samples, for windows of length 1/2 on every ellipsoid, and for Y = G with slopes up to 2 T₀. Numerical examples contradict all three. Each time AnTT refused an inequality between real numbers that the false claim needs.
* The statement of this theorem was also tested by a separate numerical computation in 40-digit arithmetic, `numerical_test_9.py`, on 750 random crossings on ellipsoids between f = -10 and f = 0.99. The largest error was 5.2 × 10⁻²⁰ rad.
* The statement of Theorem 7 of the theory paper was tested by another computation, `numerical_test.py`. It follows τ on 1,200 random paths through the strip, on the sphere, on WGS84, and on random oblate and prolate ellipsoids. Im τ had the right sign at all 840,000 points.
* Theorem 9 of the algorithm manuscript was tested in 50-digit arithmetic by `paper/merged_error.py` of the repository `dromic`. In 9,000 random tests on six flattenings the largest error of part (c) was 1.1 × 10⁻²¹ rad. The equations behind Theorem 10, the permutations in Theorem 11, all inequalities in the proof of Theorem 35, and Theorem 37 and Propositions 38 to 40 were tested by the script `check_crossings.py` of the theory paper.
* Theorems 4 (c), 7, 9, and 14 to 17 of the one-evaluation paper were tested by `paper/theorem_tests.py` of the repository `dromic`, on random curves of which many are close to the worst cases. No inequality failed, and no decision was wrong.
* Theorems 24 to 27 of `docs/derivation.md` were tested by `paper/two_geodesics.py` of the repository `dromic`, on random geodesics with flattenings between 0 and 0.6, and Theorems 24 and 27 also with flattenings down to -1.
* AnTT was built from commit `3237c1496bb7566637d2bacf51c67d8c984d4e56` with Rust 1.97.0. Its authors recommend a nightly version of Rust that was not available on the machine.

## What this does not show

* AnTT is a research preview, and its authors do not maintain it. They say that no person has read its main checker line by line and that nobody outside has audited it. Their record lists 591 errors since August 31, most of them texts that were read in another sense or rules that were not enforced. In 31 cases a false statement passed as checked, and eight of these gaps are still open. They concern artificial texts and leftover caches, which is why the check starts from an empty cache.
* The second checker was written from the code of the first one. Its authors report a proof that it is sound. They have not published this proof, and it does not cover results that use axioms, such as these.
* The check does not cover the program code, the statements that the tables above exclude, the propositions and theorems in the appendices of the two papers that these tables do not list, or the question of who proved what first.

## How to repeat the check

The check runs on Linux. It needs `git`, Rust, and a C compiler.

```
git clone https://github.com/anthropics/rattle
cd rattle && git checkout 3237c1496bb7566637d2bacf51c67d8c984d4e56
cd antt && cargo build --release -p antt -p antt-core && cd ../..
bash check.sh rattle WORK
```

WORK is a new folder for the checked files. Without it the script uses a temporary one.

On two processor cores the build took 21 minutes, and both checkers together took 26 minutes. The build needs about 9 GB of memory, and the checked files need about 6.5 GB of disk space.

The numerical tests need Python. `python3 numerical_test.py` uses NumPy and takes about half a minute. `python3 numerical_test_9.py` uses mpmath and takes about eight minutes.

## Files

| Files | Content |
|---|---|
| `Results.antt`, `Main.antt`, `Theory.antt` | the results as the papers state them |
| `Results2.antt`, `Main2.antt`, `Results3.antt`, `Results4.antt`, `Results5.antt`, `Results6.antt` | the names of the newer results |
| `Lib.antt` | the list of all modules |
| `Curves.antt`, `Lengths.antt`, `Formula.antt` | definitions of the curves, the lengths, and the formula |
| `Crossing.antt`, `Signs.antt` | the crossing function on the real axis |
| `Kepler.antt` | Proposition 1 |
| `Count.antt`, `Number.antt`, `Sphere.antt` | Theorem 2 of the theory paper |
| `Arcs.antt`, `Pieces.antt` | Corollary 3 |
| `Sawtooth.antt`, `Secant.antt`, `Average.antt`, `Variation.antt`, `Disc.antt`, `Geodesics.antt`, `Random.antt` | Theorem 4 |
| `Normal.antt`, `Cubicform.antt` | Theorem 5 |
| `Ellipse.antt`, `Nodes.antt`, `Quotient.antt`, `Error.antt`, `Limit.antt` | Lemma 6 |
| `Cubic.antt`, `Roots.antt`, `Slope.antt`, `Select.antt`, `Rising.antt` | Theorem 7: the root of the cubic equation in the first quadrant |
| `Root.antt`, `Strip.antt`, `Primitive.antt`, `Longitude.antt`, `Inverse.antt` | Theorem 7: longitude and isometric latitude as analytic functions of the longitude ω of the auxiliary sphere |
| `Slant.antt`, `Zone.antt`, `Axes.antt`, `Isometric.antt`, `Prolate.antt`, `Elongated.antt` | Theorem 7: the slope between two points |
| `Turning.antt`, `Quadrant.antt`, `Area.antt`, `Uniform.antt` | Theorem 7 in the variable ω |
| `Arc.antt`, `Revolution.antt`, `Critical.antt`, `Tangency.antt`, `RealValues.antt` | Theorem 7 in the variable σ, with the ζ of the paper |
| `Reach.antt`, `Coordinate.antt` | Theorem 7: the domain contains the strip of the paper |
| `Growth.antt`, `Kernel.antt`, `Window.antt` | Theorems 8 and 9: the two lower bounds, and the coordinate t of a window |
| `Size.antt`, `Estimate.antt`, `Samples.antt`, `General.antt`, `Coordinates.antt` | Theorem 8 |
| `Numbers.antt`, `Bound.antt` | Theorem 9 for Y = τ |
| `Heights.antt`, `Bearing.antt` | Theorem 9 for Y = G, small bearings |
| `Cosine.antt`, `Three.antt`, `Segments.antt` | Theorem 2 of the algorithm manuscript |
| `Rule.antt`, `Cost.antt`, `Closest.antt` | Theorems 1 and 6 of the algorithm manuscript |
| `Places.antt`, `Residues.antt`, `Coincide.antt`, `Valued.antt`, `Fibre.antt`, `Residuefield.antt`, `Fields.antt`, `Curve.antt`, `Ratio.antt`, `Same.antt`, `Derive.antt`, `Agree.antt` | Theorem 10: two solutions that are algebraically dependent are equal |
| `Extend.antt`, `Flow.antt`, `Constants.antt`, `Big.antt`, `Transfer.antt`, `Cleared.antt`, `Rates.antt`, `Partial.antt`, `Image.antt`, `Compare.antt`, `Tower.antt`, `Kill.antt`, `Vanish.antt`, `Rise.antt` | Theorem 10: one more linear equation does not help |
| `Other.antt`, `Stable.antt`, `Stage.antt`, `Explicit.antt` | Theorem 10: other crossings do not help, and all operations together do not help |
| `Change.antt`, `Shape.antt`, `Noformula.antt`, `Equations.antt`, `Coordinatesfree.antt` | Theorem 10 for the crossing and its coordinates |
| `Independent.antt` | the independence in Theorem 11(c) |
| `Geom.antt`, `Lift.antt`, `Polygon.antt`, `Reached.antt`, `Avoid.antt`, `Continue.antt`, `Few.antt`, `Spread.antt` | Theorem 11: continuation of points along paths outside of a countable set, on any surface with poles and holes that satisfies the conditions in `Geom.antt` |
| `Bigstep.antt`, `Runner.antt`, `Everywhere.antt`, `Exits.antt`, `Gaps.antt`, `Bounded.antt` | Theorem 11: one point moves while others are parked near poles |
| `Pairs.antt`, `Blocks.antt`, `Loops.antt`, `Periods.antt`, `Lists.antt`, `Reduce.antt` | Theorem 11: two different points can be separated, and lists are carried to lists |
| `Invert.antt`, `Model.antt`, `Chart.antt`, `Solutions.antt`, `Sections.antt`, `Holes.antt`, `Poles.antt`, `Special.antt`, `Crithole.antt`, `Polediscs.antt`, `Tail.antt`, `Endpoles.antt`, `Endholes.antt`, `Capture.antt`, `Compass.antt`, `Infinity.antt` | Theorem 11: the curve of the crossings near ordinary points, zeros, and poles of dG, and near infinity |
| `Propositions.antt`, `Isolated.antt`, `Fourpoints.antt`, `Zeros.antt`, `Compactness.antt`, `Choices.antt`, `Filled.antt`, `Connected.antt` | Theorem 11: the curve satisfies the conditions in `Geom.antt` |
| `Inner.antt`, `Weights.antt`, `Maximum.antt`, `Interior.antt`, `Nearpole.antt`, `Modulus.antt`, `Rotation.antt`, `Assembled.antt`, `Uniqueness.antt` | Theorem 11: points that cannot be separated are equal, by the maximum principle |
| `Branches.antt`, `Realline.antt`, `Actual.antt`, `Solvable.antt`, `Values.antt`, `Multivalued.antt` | Theorem 11 for the crossings, and the group for part (b) |
| `Notalgebraic.antt` | Lemma 26: a crossing is not algebraic over the entire functions |
| `Algebraic.antt`, `Ellipsoid.antt`, `Arithmetic.antt` | Theorem 12(a) and (b), Corollary 13 |
| `Implicit.antt`, `Motion.antt`, `Link.antt` | Theorem 14 |
| `Persist.antt`, `Safe.antt` | Corollary 15 |
| `Motion.antt`, `Levers.antt` | Proposition 32 |
| `Orders.antt` | Corollary 33 |
| `Twopoints.antt`, `Geodesicpair.antt` | Theorems 34 (a) and 35 in the notation of the paper |
| `Under.antt`, `Chord.antt`, `Latitudes.antt`, `Moments.antt`, `Substitute.antt`, `Arcform.antt` | Theorem 35: integrals over the arc as integrals over the chord, and their derivatives with respect to cos σ₁₂ |
| `Reduction.antt`, `Derivatives.antt`, `Chain.antt`, `Turn.antt`, `Sizes.antt`, `Leading.antt` | Theorem 35: four derivatives of the difference between both longitudes, their sizes, and the leading part ε q |
| `Azimuth.antt`, `Bends.antt`, `Closepair.antt` | Theorem 35: S = sin α₀ and its derivatives |
| `Halfturn.antt`, `Turns.antt`, `Halfway.antt`, `Near.antt`, `Steep.antt`, `Resid.antt` | Theorem 35: points next to the antipode, by half a revolution and a short arc |
| `Allpairs.antt`, `Wide.antt`, `Restwide.antt`, `Unique.antt` | the bounds for all pairs of points, and Theorem 34 (a) |
| `Scale.antt`, `Surround.antt`, `Remainder.antt`, `Parabola.antt`, `Powers.antt`, `Laststep.antt` | Theorem 35: places around the solution, and the longitude after one step |
| `Span.antt`, `Spanlow.antt`, `Lengthstep.antt` | Theorem 35: the length after one step |
| `Farzone.antt`, `Farcenter.antt`, `Farstep.antt` | Theorem 35: the center and the step away from the antipode |
| `Saucer.antt`, `Astroid.antt`, `Bracket.antt`, `Quartic.antt`, `Nextzone.antt`, `Nearstep.antt` | Theorem 35: the center and the step next to the antipode |
| `Together.antt` | Theorem 35 (b) and (c) for both cases |
| `Rolle.antt`, `Fourfold.antt`, `Sampling.antt`, `Fourplace.antt` | Theorem 35 (a), the four samples |
| `Spherical.antt`, `Realpair.antt` | the link between the formulas for two points and a real geodesic |
| `Rotor.antt`, `Bearing2.antt`, `Swing.antt`, `Meeting.antt`, `Paths.antt`, `Moving.antt` | Theorem 37: the crossing of two geodesics, of which the second one turns about the axis |
| `Thirds.antt`, `Errors3.antt`, `Quality.antt`, `Twosamples.antt` | Theorem 37: derivatives of the two lengths, and the errors of Taylor's formulas |
| `Sides.antt`, `Region.antt`, `Closing.antt`, `Crosspair.antt`, `Nearcross.antt`, `Endcross.antt` | Theorem 37 (a) and (b) |
| `Fromnode.antt`, `Halfway2.antt`, `Samecircle.antt`, `Fromequator.antt`, `Twogeodesics.antt` | Theorem 37 (c), and the theorem in the notation of the paper |
| `Polylist.antt`, `Wgslists.antt`, `Eights.antt`, `Sineseries.antt`, `Meridian.antt`, `Merisum.antt`, `Isolat.antt`, `Latsum.antt`, `Merilength.antt`, `Merierror.antt` | Proposition 38 (c): the two sums as polynomials, and their errors |
| `Twoloxodromes.antt` | Proposition 38 |
| `Arcfamily.antt`, `Arcrate.antt`, `Arcslope.antt`, `Arcintegral.antt`, `Spherevariation.antt`, `Firstvariation.antt` | the first variation of the length of a geodesic |
| `Footongeodesic.antt`, `Footscale.antt` | Proposition 39 |
| `Loxodromefoot.antt`, `Footrate.antt`, `Spherefoot.antt` | Proposition 40 |
| `Taylor.antt`, `Nearby.antt`, `Merged.antt` | Theorem 9(a) and (b) of the algorithm manuscript |
| `Radius.antt`, `Certificate.antt`, `Local.antt`, `Step.antt`, `Smallstep.antt` | Theorem 9(c) of the algorithm manuscript |
| `Halfrevolution.antt` | Theorems 4 (a) and (b) and 5 of the one-evaluation paper |
| `Falls.antt`, `Exceptions.antt` | Theorem 4 (c) of the one-evaluation paper |
| `Twocandidates.antt` | Theorem 3 of the one-evaluation paper |
| `Flat.antt` | Theorem 12 of the one-evaluation paper |
| `Oneevaluation.antt`, `Hidden.antt` | Theorems 6 and 8 of the one-evaluation paper |
| `Nearcircle.antt` | Theorem 13 of the one-evaluation paper |
| `Handy.antt`, `Turnrates.antt`, `Majorant.antt` | small facts, the derivatives of the rate of K, and Taylor's formula with a bounded remainder, for Theorems 7, 14, and 16 of the one-evaluation paper |
| `Guesserror.antt` | Theorem 7 of the one-evaluation paper |
| `Decision.antt` | Theorem 9 of the one-evaluation paper |
| `Bothkinds.antt` | Theorem 14 of the one-evaluation paper |
| `Flatchoice.antt`, `Flatways.antt`, `Flatdecision.antt` | Theorem 15 of the one-evaluation paper |
| `Accepted.antt` | Theorem 16 of the one-evaluation paper |
| `Nextchoice.antt` | Theorems 5 (b) and 17 of the one-evaluation paper |
| `Geodesiclattice.antt` | Theorem 24 of `docs/derivation.md`: one crossing for every pair of integers |
| `Passes.antt` | Theorem 25 there: which passes cross |
| `Passgain.antt` | Theorem 26 there: small angles |
| `Separation.antt` | Theorem 27 there: the distance between two crossings, and the crossing of two segments |
