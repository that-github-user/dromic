import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse
import Mathlib.Analysis.SpecialFunctions.Sqrt

/-!
# Two geodesics on spaces whose curvature is bounded from below

This file does not speak about ellipsoids. It contains the comparison argument that proves the
theorem on the distance between two crossings for many surfaces. `Prolate.lean` proves it for prolate
ellipsoids without the results that this file assumes.

A `ComparisonSpace` collects the facts about geodesics that the argument uses. Every complete
Riemannian manifold whose sectional curvature is at least `κ > 0` is such a space. The field `hinge`
is then Toponogov's comparison theorem, and all other fields are elementary. Mathlib does not contain
Toponogov's theorem, so it enters here as a part of the definition. `Sphere.lean` shows that the unit
sphere satisfies all conditions.

* `ComparisonSpace.cuts_le_ways`: two different geodesics from one point to another are together at
  least as long as their ways to the cut points, provided that they are together at least as long as
  `π / √κ`, half a great circle on the sphere of curvature `κ`.
* `ComparisonSpace.cuts_le_ways_of_far`: the same if the ways to the cut points are not shorter than
  `π / (2 √κ)`.
* `ComparisonSpace.end_eq_cut_of_far`: in the case of equality the common end is the cut point of both
  geodesics.
* `ComparisonSpace.karney`: if two segments cross, and if each of them is the only shortest path
  between its ends, then no other crossing of both geodesics is as close to the midpoints. The ways to
  all cut points have to be at least `π / (2 √κ)` long.
-/

open Real

namespace Crossings

variable {M : Type*} [MetricSpace M] {κ : ℝ}

/-- The facts about geodesics that the comparison needs. All geodesics have unit speed and are
defined on the whole line. -/
structure ComparisonSpace (M : Type*) [MetricSpace M] (κ : ℝ) where
  /-- The geodesics. -/
  geodesic : Set (ℝ → M)
  /-- The angle between two geodesics at their common start. -/
  angle : (ℝ → M) → (ℝ → M) → ℝ
  /-- A geodesic is not shorter than the distance between its ends. -/
  dist_le : ∀ g ∈ geodesic, ∀ s t, dist (g s) (g t) ≤ |s - t|
  /-- A geodesic can start at each of its points. -/
  shift : ∀ g ∈ geodesic, ∀ r, (fun t => g (r + t)) ∈ geodesic
  /-- A geodesic can be traversed backward. -/
  reverse : ∀ g ∈ geodesic, (fun t => g (-t)) ∈ geodesic
  /-- The opposite direction has the supplementary angle. -/
  angle_reverse : ∀ g ∈ geodesic, ∀ h ∈ geodesic, g 0 = h 0 →
    angle (fun t => g (-t)) h = π - angle g h
  /-- Two geodesics with the same start and the same direction are equal. -/
  eq_of_angle : ∀ g ∈ geodesic, ∀ h ∈ geodesic, g 0 = h 0 → angle g h = 0 → g = h
  /-- Angles lie between `0` and `π`. -/
  angle_mem : ∀ g ∈ geodesic, ∀ h ∈ geodesic, g 0 = h 0 → angle g h ∈ Set.Icc 0 π
  /-- Toponogov's theorem: if the first side of a hinge is a shortest path, and if the second one is
  not longer than `π / √κ`, then its ends are not farther apart than on a sphere of curvature `κ`. -/
  hinge : ∀ g ∈ geodesic, ∀ h ∈ geodesic, g 0 = h 0 → ∀ r t, 0 ≤ r → 0 ≤ t → √κ * t ≤ π →
    dist (g 0) (g r) = r →
    √κ * dist (g r) (h t) ≤ arccos (cos (√κ * r) * cos (√κ * t)
      + sin (√κ * r) * sin (√κ * t) * cos (angle g h))

/-- The length `c` leads to the cut point: up to this length the geodesic is a shortest path from
its start, and not any farther. -/
structure IsCut (g : ℝ → M) (c : ℝ) : Prop where
  nonneg : 0 ≤ c
  shortest : dist (g 0) (g c) = c
  not_farther : ∀ r, c < r → dist (g 0) (g r) < r

/-! ### Trigonometry -/

/-- The two hinges of the proof, in units in which the curvature of the sphere is `1`. -/
theorem hinge_trig {A B u v z : ℝ} (hB : 0 ≤ B) (hBA : B < A) (hA : A < π) (hsum : π ≤ A + B)
    (hu : 0 < u) (huA : u ≤ A) (hv : 0 < v) (hvπ : v ≤ π) (hz : z ≤ 1)
    (h₁ : cos B * cos u - sin B * sin u * z ≤ cos (A - u))
    (h₂ : cos v * cos A + sin v * sin A * z ≤ cos (B + v)) :
    v ≤ u ∧ (v = u → π < A + B → z = 1) := by
  have hκ : 0 < cos B - cos A := by
    have := Real.strictAntiOn_cos ⟨hB, by linarith⟩ ⟨by linarith, hA.le⟩ hBA
    linarith
  have hsu : 0 < sin u := sin_pos_of_pos_of_lt_pi hu (by linarith)
  have hsv : 0 ≤ sin v := sin_nonneg_of_nonneg_of_le_pi hv.le hvπ
  have hs : sin B - sin A = 2 * sin ((B - A) / 2) * cos ((B + A) / 2) := sin_sub_sin B A
  have hneg : sin ((B - A) / 2) < 0 := sin_neg_of_neg_of_neg_pi_lt (by linarith) (by linarith)
  have hcos : cos ((B + A) / 2) ≤ 0 :=
    cos_nonpos_of_pi_div_two_le_of_le (by linarith) (by linarith)
  have hS : 0 ≤ sin B - sin A := by rw [hs]; nlinarith
  rw [cos_sub] at h₁
  rw [cos_add] at h₂
  have key : sin u * sin v * (1 - z) * (sin B - sin A) ≤ (cos B - cos A) * sin (u - v) := by
    rw [sin_sub]
    nlinarith [mul_le_mul_of_nonneg_left h₁ hsv, mul_le_mul_of_nonneg_left h₂ hsu.le]
  have hpos : 0 ≤ sin u * sin v * (1 - z) * (sin B - sin A) :=
    mul_nonneg (mul_nonneg (mul_nonneg hsu.le hsv) (by linarith)) hS
  refine ⟨?_, ?_⟩
  · by_contra hlt
    rw [not_le] at hlt
    have : sin (u - v) < 0 := sin_neg_of_neg_of_neg_pi_lt (by linarith) (by linarith)
    nlinarith
  · rintro rfl hstrict
    have hcos' : cos ((B + A) / 2) < 0 :=
      cos_neg_of_pi_div_two_lt_of_lt (by linarith) (by linarith)
    have hS' : 0 < sin B - sin A := by rw [hs]; nlinarith
    rw [sub_self, sin_zero, mul_zero] at key
    have h0 : sin v * sin v * (sin B - sin A) * (1 - z) ≤ 0 := by nlinarith
    have hp : 0 < sin v * sin v * (sin B - sin A) := by positivity
    have : 1 - z ≤ 0 := by
      by_contra hcon
      rw [not_le] at hcon
      nlinarith [mul_pos hp hcon]
    linarith

/-- An upper bound of an angle by an `arccos` as a bound of the cosine. -/
theorem le_cos_of_le_arccos {x y : ℝ} (hx : 0 ≤ x) (hy : y ≤ 1) (h : x ≤ arccos y) : y ≤ cos x := by
  rcases le_total (-1) y with hy' | hy'
  · calc y = cos (arccos y) := (cos_arccos hy' hy).symm
      _ ≤ cos x := cos_le_cos_of_nonneg_of_le_pi hx (arccos_le_pi y) h
  · exact hy'.trans (neg_one_le_cos x)

theorem hinge_le_one {a b z : ℝ} (ha : 0 ≤ sin a) (hb : 0 ≤ sin b) (hz : z ≤ 1) :
    cos a * cos b + sin a * sin b * z ≤ 1 := by
  have : cos a * cos b + sin a * sin b * z ≤ cos (a - b) := by
    rw [cos_sub]; nlinarith [mul_nonneg ha hb]
  exact this.trans (cos_le_one _)

namespace ComparisonSpace

variable (C : ComparisonSpace M κ)

include C

/-! ### Shortest paths -/

/-- Each part of a shortest path is a shortest path. -/
theorem dist_eq {g : ℝ → M} (hg : g ∈ C.geodesic) {c a b : ℝ} (hc : dist (g 0) (g c) = c)
    (ha : 0 ≤ a) (hab : a ≤ b) (hb : b ≤ c) : dist (g a) (g b) = b - a := by
  have h₁ := C.dist_le g hg 0 a
  have h₂ := C.dist_le g hg a b
  have h₃ := C.dist_le g hg b c
  rw [abs_of_nonpos (by linarith)] at h₁ h₂ h₃
  have := dist_triangle4 (g 0) (g a) (g b) (g c)
  linarith

/-- No shortest path is longer than `π / √κ`. -/
theorem le_pi {g : ℝ → M} (hg : g ∈ C.geodesic) {c : ℝ} (h0 : 0 ≤ c)
    (hc : dist (g 0) (g c) = c) : √κ * c ≤ π := by
  have h := C.hinge g hg g hg rfl c 0 h0 le_rfl (by simpa using pi_pos.le) hc
  rw [dist_comm, hc] at h
  exact h.trans (arccos_le_pi _)

/-- A path with a corner is not a shortest path. If the two sides of a hinge form a shortest path
together, then the hinge is straight. -/
theorem angle_eq_pi (hκ : 0 < κ) {g h : ℝ → M} (hg : g ∈ C.geodesic) (hh : h ∈ C.geodesic)
    (h0 : g 0 = h 0) {r t : ℝ} (hr : 0 < r) (ht : 0 < t) (hmin : dist (g 0) (g r) = r)
    (hsum : dist (g r) (h t) = r + t) (hπ : √κ * (r + t) ≤ π) : C.angle g h = π := by
  have hk : 0 < √κ := sqrt_pos.mpr hκ
  have hr' : 0 < √κ * r := mul_pos hk hr
  have ht' : 0 < √κ * t := mul_pos hk ht
  rw [mul_add] at hπ
  have hs1 : 0 < sin (√κ * r) := sin_pos_of_pos_of_lt_pi hr' (by linarith)
  have hs2 : 0 < sin (√κ * t) := sin_pos_of_pos_of_lt_pi ht' (by linarith)
  have H := C.hinge g hg h hh h0 r t hr.le ht.le (by linarith) hmin
  rw [hsum] at H
  have H' := le_cos_of_le_arccos (mul_nonneg hk.le (by linarith))
    (hinge_le_one hs1.le hs2.le (cos_le_one _)) H
  rw [mul_add, cos_add] at H'
  have hz : cos (C.angle g h) ≤ -1 := by
    have hp := mul_pos hs1 hs2
    by_contra hcon
    rw [not_le] at hcon
    nlinarith
  have hz' : cos (C.angle g h) = -1 := le_antisymm hz (neg_one_le_cos _)
  obtain ⟨ha0, haπ⟩ := C.angle_mem g hg h hh h0
  have := congrArg arccos hz'
  rwa [arccos_cos ha0 haπ, arccos_neg_one] at this

/-- If the direction backward makes a straight hinge with `h`, then `h` continues `g`. -/
theorem eq_of_angle_reverse {g h : ℝ → M} (hg : g ∈ C.geodesic) (hh : h ∈ C.geodesic)
    (h0 : g 0 = h 0) (hang : C.angle (fun t => g (-t)) h = π) : g = h := by
  rw [C.angle_reverse g hg h hh h0] at hang
  exact C.eq_of_angle g hg h hh h0 (by linarith)

/-- If two geodesics from one point to another are both shortest paths, and if the first one is a
shortest path even a little farther, then they are the same geodesic. -/
theorem eq_of_shortest (hκ : 0 < κ) {g h : ℝ → M} (hg : g ∈ C.geodesic) (hh : h ∈ C.geodesic)
    (h0 : g 0 = h 0) {x c : ℝ} (hx : 0 < x) (hX : g x = h x) (hc : dist (g 0) (g c) = c)
    (hxc : x < c) : g = h := by
  set e : ℝ → M := fun t => g (x + t) with he
  set b : ℝ → M := fun t => h (x + -t) with hb
  have heg : e ∈ C.geodesic := C.shift g hg x
  have hbg : b ∈ C.geodesic := C.reverse _ (C.shift h hh x)
  have heb : e 0 = b 0 := by simp [he, hb, hX]
  have hang : C.angle e b = π := by
    refine C.angle_eq_pi hκ heg hbg heb (r := c - x) (t := x) (by linarith) hx ?_ ?_ ?_
    · simpa [he] using C.dist_eq hg hc hx.le hxc.le le_rfl
    · have h1 : e (c - x) = g c := by simp [he]
      have h2 : b x = g 0 := by simp [hb, h0]
      rw [h1, h2, dist_comm, hc]; ring
    · simpa using C.le_pi hg (hx.trans hxc).le hc
  have hrev := C.angle_reverse e heg b hbg heb
  rw [hang, sub_self] at hrev
  have heq := C.eq_of_angle _ (C.reverse e heg) b hbg (by simpa using heb) hrev
  funext t
  have := congrFun heq (x - t)
  simpa [he, hb] using this

/-! ### The main theorem -/

/-- The triangle inequality. If `g` reaches the common end beyond its cut point, and `h` before its
cut point, then both ways together are at least twice as long as the way along `g` to its cut point. -/
theorem two_mul_cut_le {g h : ℝ → M} (hg : g ∈ C.geodesic) (hh : h ∈ C.geodesic)
    (h0 : g 0 = h 0) {x y c d : ℝ} (hy : 0 ≤ y) (hX : g x = h y) (hc : IsCut g c) (hd : IsCut h d)
    (hcx : c < x) (hyd : y < d) : 2 * c ≤ x + y := by
  have hyQ : dist (h 0) (h y) = y := by
    simpa using C.dist_eq hh hd.shortest le_rfl hy hyd.le
  have h₁ := dist_triangle (g 0) (g x) (g c)
  have h₂ := C.dist_le g hg x c
  rw [abs_of_pos (by linarith)] at h₂
  rw [hc.shortest, hX, h0, hyQ, ← hX] at h₁
  linarith

/-- The essential case. The geodesic `g` reaches the common end beyond its cut point, and `h` before
its cut point. If both sums agree, then the cut points coincide. -/
theorem cuts_le_ways_aux (hκ : 0 < κ) {g h : ℝ → M} (hg : g ∈ C.geodesic) (hh : h ∈ C.geodesic)
    (h0 : g 0 = h 0) {x y c d : ℝ} (hy : 0 ≤ y) (hX : g x = h y) (hc : IsCut g c) (hd : IsCut h d)
    (hlong : π ≤ √κ * (x + y)) (hcx : c < x) (hyd : y < d) :
    c + d ≤ x + y ∧ (c + d = x + y → 0 < y → π < √κ * (x + y) → g c = h d) := by
  have hk : 0 < √κ := sqrt_pos.mpr hκ
  have hx : 0 < x := lt_of_le_of_lt hc.nonneg hcx
  -- the short way is a shortest path
  have hyQ : dist (h 0) (h y) = y := by
    simpa using C.dist_eq hh hd.shortest le_rfl hy hyd.le
  have hyx : y < x := by
    have := hc.not_farther x hcx
    rwa [h0, hX, hyQ] at this
  have hT := C.two_mul_cut_le hg hh h0 hy hX hc hd hcx hyd
  -- both geodesics from the common end
  set e : ℝ → M := fun t => h (y + t) with he
  set f : ℝ → M := fun t => e (-t) with hf
  set b : ℝ → M := fun t => g (x + -t) with hb
  have heg : e ∈ C.geodesic := C.shift h hh y
  have hfg : f ∈ C.geodesic := C.reverse _ heg
  have hbg : b ∈ C.geodesic := C.reverse _ (C.shift g hg x)
  have heb : e 0 = b 0 := by simp [he, hb, hX]
  have hfb : f 0 = b 0 := by simp [hf, he, hb, hX]
  have hdπ := C.le_pi hh hd.nonneg hd.shortest
  have hvπ : √κ * (d - y) ≤ π := le_trans (mul_le_mul_of_nonneg_left (by linarith) hk.le) hdπ
  have hv0 : 0 < √κ * (d - y) := mul_pos hk (by linarith)
  have hemin : dist (e 0) (e (d - y)) = d - y := by
    simpa [he] using C.dist_eq hh hd.shortest hy hyd.le le_rfl
  have hfmin : dist (f 0) (f y) = y := by
    have : dist (h y) (h 0) = y := by rw [dist_comm, hyQ]
    simpa [hf, he] using this
  have hed : e (d - y) = h d := by simp [he]
  have hfy : f y = g 0 := by simp [hf, he, h0]
  have hbu : b (x - c) = g c := by simp [hb]
  -- if the short geodesic continues into the longer one, then the cut points coincide
  have hend : c + d = x + y → e = b → g c = h d := by
    intro hsum heq
    have := congrFun heq (d - y)
    rw [hed] at this
    rw [this, hb]
    congr 1
    linarith
  rcases le_or_gt π (√κ * x) with hfar | hnear
  · -- the longer geodesic has at least the length of half a great circle
    set T := π / √κ with hTdef
    have hkT : √κ * T = π := by rw [hTdef]; field_simp
    have hTx : T ≤ x := by
      rw [hTdef, div_le_iff₀ hk]; linarith
    have hT0 : 0 < T := div_pos pi_pos hk
    have H := C.hinge e heg b hbg heb (d - y) T (by linarith) hT0.le hkT.le hemin
    rw [hkT, cos_pi, sin_pi, mul_zero, zero_mul, add_zero, mul_neg_one, arccos_neg,
      arccos_cos hv0.le hvπ, hed] at H
    have hbT : b T = g (x - T) := by simp [hb, sub_eq_add_neg]
    rw [hbT, ← hkT, ← mul_sub] at H
    have H' : dist (h d) (g (x - T)) ≤ T - (d - y) := le_of_mul_le_mul_left H hk
    have h₁ := dist_triangle (h 0) (g (x - T)) (h d)
    have h₂ := C.dist_le g hg 0 (x - T)
    rw [abs_of_nonpos (by linarith)] at h₂
    rw [hd.shortest, ← h0, dist_comm (g (x - T))] at h₁
    refine ⟨by linarith, fun hsum hy0 _ => hend hsum ?_⟩
    -- equality: the way along `h` and back along `g` to its cut point is a shortest path
    have hsum' : c = y + (x - c) := by linarith
    have hang : C.angle f b = π := by
      refine C.angle_eq_pi hκ hfg hbg hfb (r := y) (t := x - c) hy0 (by linarith) hfmin ?_ ?_
      · rw [hfy, hbu, hc.shortest]; exact hsum'
      · rw [← hsum']; exact C.le_pi hg hc.nonneg hc.shortest
    exact C.eq_of_angle_reverse heg hbg heb hang
  · -- both hinges at the common end
    have hu0 : 0 < √κ * (x - c) := mul_pos hk (by linarith)
    have hux : √κ * (x - c) ≤ √κ * x := mul_le_mul_of_nonneg_left (by linarith [hc.nonneg]) hk.le
    have hky : 0 ≤ √κ * y := mul_nonneg hk.le hy
    have hkyx : √κ * y < √κ * x := mul_lt_mul_of_pos_left hyx hk
    have hsA : 0 ≤ sin (√κ * x) := sin_nonneg_of_nonneg_of_le_pi (mul_nonneg hk.le hx.le) hnear.le
    have hsB : 0 ≤ sin (√κ * y) := sin_nonneg_of_nonneg_of_le_pi hky (by linarith)
    have hsu : 0 ≤ sin (√κ * (x - c)) := sin_nonneg_of_nonneg_of_le_pi hu0.le (by linarith)
    have hsv : 0 ≤ sin (√κ * (d - y)) := sin_nonneg_of_nonneg_of_le_pi hv0.le hvπ
    have H₁ := C.hinge f hfg b hbg hfb y (x - c) hy (by linarith) (by linarith) hfmin
    have H₂ := C.hinge e heg b hbg heb (d - y) x (by linarith) hx.le hnear.le hemin
    have hang : C.angle f b = π - C.angle e b := C.angle_reverse e heg b hbg heb
    rw [hfy, hbu, hc.shortest] at H₁
    have hbx : b x = h 0 := by simp [hb, h0]
    rw [hed, hbx, dist_comm, hd.shortest] at H₂
    have C₁ := le_cos_of_le_arccos (mul_nonneg hk.le hc.nonneg)
      (hinge_le_one hsB hsu (cos_le_one _)) H₁
    have C₂ := le_cos_of_le_arccos (mul_nonneg hk.le hd.nonneg)
      (hinge_le_one hsv hsA (cos_le_one _)) H₂
    rw [hang, cos_pi_sub] at C₁
    have hsumπ : π ≤ √κ * x + √κ * y := by linarith
    have key := hinge_trig (A := √κ * x) (B := √κ * y) (u := √κ * (x - c)) (v := √κ * (d - y))
      (z := cos (C.angle e b)) hky hkyx hnear hsumπ hu0 hux hv0 hvπ (cos_le_one _)
      (by
        have : √κ * x - √κ * (x - c) = √κ * c := by ring
        rw [this]; linarith)
      (by
        have : √κ * y + √κ * (d - y) = √κ * d := by ring
        rw [this]; exact C₂)
    refine ⟨?_, fun hsum _ hlt => hend hsum ?_⟩
    · have := le_of_mul_le_mul_left key.1 hk
      linarith
    · have hz : cos (C.angle e b) = 1 := by
        refine key.2 ?_ ?_
        · congr 1; linarith
        · linarith
      obtain ⟨ha0, haπ⟩ := C.angle_mem e heg b hbg heb
      have h3 := congrArg arccos hz
      rw [arccos_cos ha0 haπ, arccos_one] at h3
      exact C.eq_of_angle e heg b hbg heb h3

/-- Both versions of the theorem: a long way is necessary only if exactly one of the geodesics ends
beyond its cut point. -/
theorem cuts_le_ways_of_long (hκ : 0 < κ) {g h : ℝ → M} (hg : g ∈ C.geodesic) (hh : h ∈ C.geodesic)
    (hne : g ≠ h) (h0 : g 0 = h 0) {x y c d : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) (hxy : 0 < x + y)
    (hX : g x = h y) (hc : IsCut g c) (hd : IsCut h d)
    (hlong : c < x ∧ y < d ∨ d < y ∧ x < c → π ≤ √κ * (x + y)) : c + d ≤ x + y := by
  by_cases hcx : c < x
  · by_cases hyd : y < d
    · exact (C.cuts_le_ways_aux hκ hg hh h0 hy hX hc hd (hlong (.inl ⟨hcx, hyd⟩)) hcx hyd).1
    · linarith [not_lt.mp hyd]
  · have hxc := not_lt.mp hcx
    by_cases hdy : d < y
    · by_cases hxc' : x < c
      · have := (C.cuts_le_ways_aux hκ hh hg h0.symm hx hX.symm hd hc
          (by rw [add_comm]; exact hlong (.inr ⟨hdy, hxc'⟩)) hdy hxc').1
        linarith
      · linarith [not_lt.mp hxc']
    · -- both ways are shortest paths
      have hyd := not_lt.mp hdy
      have e₁ : dist (g 0) (g x) = x := by simpa using C.dist_eq hg hc.shortest le_rfl hx hxc
      have e₂ : dist (h 0) (h y) = y := by simpa using C.dist_eq hh hd.shortest le_rfl hy hyd
      have hxy' : x = y := by rw [← e₁, ← e₂, h0, hX]
      subst hxy'
      have hx0 : 0 < x := by linarith
      rcases hxc.lt_or_eq with h1 | h1
      · exact absurd (C.eq_of_shortest hκ hg hh h0 hx0 hX hc.shortest h1) hne
      · rcases hyd.lt_or_eq with h2 | h2
        · exact absurd (C.eq_of_shortest hκ hh hg h0.symm hx0 hX.symm hd.shortest h2).symm hne
        · linarith

/-- **Two geodesics between two points.** Two different geodesics from `g 0 = h 0` to `g x = h y`
are together at least as long as their ways to the cut points, if they are together at least as long
as `π / √κ`. -/
theorem cuts_le_ways (hκ : 0 < κ) {g h : ℝ → M} (hg : g ∈ C.geodesic) (hh : h ∈ C.geodesic)
    (hne : g ≠ h) (h0 : g 0 = h 0) {x y c d : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y)
    (hX : g x = h y) (hc : IsCut g c) (hd : IsCut h d) (hlong : π ≤ √κ * (x + y)) :
    c + d ≤ x + y := by
  have hxy : 0 < x + y := by
    have : 0 < √κ * (x + y) := pi_pos.trans_le hlong
    exact (mul_pos_iff_of_pos_left (sqrt_pos.mpr hκ)).mp this
  exact C.cuts_le_ways_of_long hκ hg hh hne h0 hx hy hxy hX hc hd fun _ => hlong

/-- The same if the ways to the cut points are not shorter than `π / (2 √κ)`. -/
theorem cuts_le_ways_of_far (hκ : 0 < κ) {g h : ℝ → M} (hg : g ∈ C.geodesic) (hh : h ∈ C.geodesic)
    (hne : g ≠ h) (h0 : g 0 = h 0) {x y c d : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) (hxy : 0 < x + y)
    (hX : g x = h y) (hc : IsCut g c) (hd : IsCut h d) (hc' : π / 2 ≤ √κ * c)
    (hd' : π / 2 ≤ √κ * d) : c + d ≤ x + y := by
  refine C.cuts_le_ways_of_long hκ hg hh hne h0 hx hy hxy hX hc hd ?_
  rintro (⟨hcx, hyd⟩ | ⟨hdy, hxc⟩)
  · have := mul_le_mul_of_nonneg_left (C.two_mul_cut_le hg hh h0 hy hX hc hd hcx hyd) (sqrt_nonneg κ)
    linarith
  · have := mul_le_mul_of_nonneg_left (C.two_mul_cut_le hh hg h0.symm hx hX.symm hd hc hdy hxc)
      (sqrt_nonneg κ)
    linarith

/-- If both sums agree, then the two cut points are the same point. -/
theorem cut_eq_cut (hκ : 0 < κ) {g h : ℝ → M} (hg : g ∈ C.geodesic) (hh : h ∈ C.geodesic)
    (h0 : g 0 = h 0) {x y c d : ℝ} (hx : 0 < x) (hy : 0 < y) (hX : g x = h y)
    (hc : IsCut g c) (hd : IsCut h d) (hlong : π < √κ * (x + y))
    (hsum : c + d = x + y) : g c = h d := by
  by_cases hcx : c < x
  · exact (C.cuts_le_ways_aux hκ hg hh h0 hy.le hX hc hd hlong.le hcx (by linarith)).2 hsum hy hlong
  · by_cases hdy : d < y
    · have hlong' : π < √κ * (y + x) := by rwa [add_comm]
      exact ((C.cuts_le_ways_aux hκ hh hg h0.symm hx.le hX.symm hd hc hlong'.le hdy
        (by linarith)).2 (by linarith) hx hlong').symm
    · have h1 : c = x := by linarith [not_lt.mp hcx, not_lt.mp hdy]
      have h2 : d = y := by linarith
      rw [h1, h2, hX]

/-- **The case of equality.** If both sums agree, and if they are larger than `π / √κ`, then the common
end is the cut point of both geodesics, unless the second geodesic runs back along the first one. The two
arcs of a great circle between two of its points are an example of this exception. Both lengths must be
positive: a geodesic can also return to the start after a way as long as both ways to the cut points. -/
theorem end_eq_cut (hκ : 0 < κ) {g h : ℝ → M} (hg : g ∈ C.geodesic) (hh : h ∈ C.geodesic)
    (h0 : g 0 = h 0) {x y c d : ℝ} (hx : 0 < x) (hy : 0 < y) (hX : g x = h y)
    (hc : IsCut g c) (hd : IsCut h d) (hlong : π < √κ * (x + y))
    (hsum : c + d = x + y) (hback : (fun t => h (y + t)) ≠ fun t => g (x + -t)) : x = c ∧ y = d := by
  have hZ := C.cut_eq_cut hκ hg hh h0 hx hy hX hc hd hlong hsum
  have key : ∀ {g h : ℝ → M}, g ∈ C.geodesic → h ∈ C.geodesic → g 0 = h 0 → ∀ {x y c d : ℝ}, 0 < y →
      g x = h y → IsCut g c → IsCut h d → c + d = x + y → g c = h d → c < x →
      (fun t => h (y + t)) = fun t => g (x + -t) := by
    intro g h hg hh h0 x y c d hy hX hc hd hsum hZ hcx
    have e1 := C.shift h hh y
    have b1 := C.reverse _ (C.shift g hg x)
    have heb : (fun t => h (y + t)) 0 = (fun t => g (x + -t)) 0 := by simp [hX]
    refine C.eq_of_angle_reverse e1 b1 heb ?_
    refine C.angle_eq_pi hκ (C.reverse _ e1) b1 (by simpa using heb) (r := y) (t := x - c) hy
      (by linarith) ?_ ?_ ?_
    · have := C.dist_eq hh hd.shortest le_rfl hy.le (by linarith)
      rw [dist_comm] at this
      simpa using this
    · have : dist (h 0) (h d) = d := hd.shortest
      rw [show y + (x - c) = d by linarith]
      simpa [hZ] using this
    · rw [show y + (x - c) = d by linarith]; exact C.le_pi hh hd.nonneg hd.shortest
  rcases lt_trichotomy x c with h1 | h1 | h1
  · -- then the second geodesic ends beyond its cut point
    exfalso
    have h2 := key hh hg h0.symm hx hX.symm hd hc (by linarith) hZ.symm (by linarith)
    apply hback
    funext t
    have := congrFun h2 (-t)
    simp only [neg_neg] at this
    exact this.symm
  · exact ⟨h1, by linarith⟩
  · exact absurd (key hg hh h0 hy hX hc hd hsum hZ h1) hback

/-! ### Karney's conjecture -/

/-- If both sums agree, if both cut points have the same distance, and if `g` ends beyond its cut point,
then the way along `h` to the common end and back along `g` to its cut point is a shortest path. It has
no corner, so `h` runs back along `g`. -/
theorem runs_back (hκ : 0 < κ) {g h : ℝ → M} (hg : g ∈ C.geodesic) (hh : h ∈ C.geodesic)
    (h0 : g 0 = h 0) {x y c d : ℝ} (hy : 0 < y) (hX : g x = h y) (hc : IsCut g c) (hd : IsCut h d)
    (hcd : c = d) (hsum : c + d = x + y) (hcx : c < x) :
    (fun t => h (y + t)) = fun t => g (x + -t) := by
  have e1 := C.shift h hh y
  have b1 := C.reverse _ (C.shift g hg x)
  have heb : (fun t => h (y + t)) 0 = (fun t => g (x + -t)) 0 := by simp [hX]
  refine C.eq_of_angle_reverse e1 b1 heb ?_
  refine C.angle_eq_pi hκ (C.reverse _ e1) b1 (by simpa using heb) (r := y) (t := x - c) hy
    (by linarith) ?_ ?_ ?_
  · have := C.dist_eq hh hd.shortest le_rfl hy.le (by linarith)
    rw [dist_comm] at this
    simpa using this
  · have h1 : dist (g 0) (g c) = c := hc.shortest
    rw [show y + (x - c) = c by linarith]
    simpa [h0] using h1
  · rw [show y + (x - c) = c by linarith]; exact C.le_pi hg hc.nonneg hc.shortest

/-- The case of equality if both cut points are at least `π / (2 √κ)` away. -/
theorem end_eq_cut_of_far (hκ : 0 < κ) {g h : ℝ → M} (hg : g ∈ C.geodesic) (hh : h ∈ C.geodesic)
    (h0 : g 0 = h 0) {x y c d : ℝ} (hx : 0 < x) (hy : 0 < y) (hX : g x = h y)
    (hc : IsCut g c) (hd : IsCut h d) (hc' : π / 2 ≤ √κ * c) (hd' : π / 2 ≤ √κ * d)
    (hsum : c + d = x + y) (hback : (fun t => h (y + t)) ≠ fun t => g (x + -t)) : x = c ∧ y = d := by
  have hk : 0 < √κ := sqrt_pos.mpr hκ
  rcases lt_or_ge π (√κ * (x + y)) with hl | hl
  · exact C.end_eq_cut hκ hg hh h0 hx hy hX hc hd hl hsum hback
  · have hcd : c = d := by
      have h1 : √κ * c + √κ * d ≤ π := by rw [← mul_add, hsum]; exact hl
      exact mul_left_cancel₀ hk.ne' (by linarith)
    rcases lt_trichotomy x c with h1 | h1 | h1
    · exfalso
      have h2 := C.runs_back hκ hh hg h0.symm hx hX.symm hd hc hcd.symm (by linarith) (by linarith)
      apply hback
      funext t
      have := congrFun h2 (-t)
      simp only [neg_neg] at this
      exact this.symm
    · exact ⟨h1, by linarith⟩
    · exact absurd (C.runs_back hκ hg hh h0 hy hX hc hd hcd hsum h1) hback

/-- In the case of equality the two cut points are the same point. -/
theorem cut_eq_cut_of_far (hκ : 0 < κ) {g h : ℝ → M} (hg : g ∈ C.geodesic) (hh : h ∈ C.geodesic)
    (h0 : g 0 = h 0) {x y c d : ℝ} (hx : 0 < x) (hy : 0 < y) (hX : g x = h y)
    (hc : IsCut g c) (hd : IsCut h d) (hc' : π / 2 ≤ √κ * c) (hd' : π / 2 ≤ √κ * d)
    (hsum : c + d = x + y) : g c = h d := by
  by_cases hback : (fun t => h (y + t)) = fun t => g (x + -t)
  · have := congrFun hback (d - y)
    simp only [add_sub_cancel] at this
    rw [this]; congr 1; linarith
  · obtain ⟨h1, h2⟩ := C.end_eq_cut_of_far hκ hg hh h0 hx hy hX hc hd hc' hd' hsum hback
    rw [← h1, ← h2, hX]

/-- The part of `g` between the lengths `a` and `b` is the only shortest path between its ends. -/
def OnlyShortest (g : ℝ → M) (a b : ℝ) : Prop :=
  dist (g a) (g b) = b - a ∧
    ∀ h ∈ C.geodesic, h 0 = g a → h (b - a) = g b → ∀ t, h t = g (a + t)

theorem OnlyShortest.reverse {g : ℝ → M} {a b : ℝ} (H : C.OnlyShortest g a b) :
    C.OnlyShortest (fun t => g (-t)) (-b) (-a) := by
  refine ⟨by simpa [dist_comm, sub_eq_add_neg, add_comm] using H.1, fun h hh h0 h1 t => ?_⟩
  have := H.2 (fun t => h (b - a + -t)) (C.reverse _ (C.shift h hh (b - a)))
    (by simpa [sub_eq_add_neg, add_comm] using h1) (by simpa using h0) (b - a - t)
  have e1 : b - a + -(b - a - t) = t := by ring
  have e2 : a + (b - a - t) = -(-b + t) := by ring
  simpa only [e1, e2] using this

/-- The conjecture for crossings that lie in the positive direction on both geodesics. -/
theorem karney_aux (hκ : 0 < κ)
    (hcut : ∀ g ∈ C.geodesic, ∃ c, IsCut g c ∧ π / 2 ≤ √κ * c)
    {g₁ g₂ : ℝ → M} (h₁ : g₁ ∈ C.geodesic) (h₂ : g₂ ∈ C.geodesic) (hne : g₁ ≠ g₂)
    (h0 : g₁ 0 = g₂ 0) {p₁ q₁ p₂ q₂ : ℝ} (hp₁ : 0 ≤ p₁) (hq₁ : 0 ≤ q₁) (hp₂ : 0 ≤ p₂)
    (hq₂ : 0 ≤ q₂) (H₁ : C.OnlyShortest g₁ (-p₁) q₁) (H₂ : C.OnlyShortest g₂ (-p₂) q₂)
    {t₁ t₂ : ℝ} (ht₁ : 0 ≤ t₁) (ht₂ : 0 ≤ t₂) (hpos : 0 < t₁ + t₂) (hX : g₁ t₁ = g₂ t₂) :
    |(q₁ - p₁) / 2| + |(q₂ - p₂) / 2| < |t₁ - (q₁ - p₁) / 2| + |t₂ - (q₂ - p₂) / 2| := by
  obtain ⟨c, hc, hc'⟩ := hcut g₁ h₁
  obtain ⟨d, hd, hd'⟩ := hcut g₂ h₂
  -- the parts of the segments behind the crossing are shortest paths
  have part : ∀ g ∈ C.geodesic, ∀ p q, 0 ≤ p → 0 ≤ q → dist (g (-p)) (g q) = q - -p →
      dist (g 0) (g q) = q ∧ dist (g 0) (g (-p)) = p := by
    intro g hg p q hp hq H
    have e₁ := C.dist_le g hg (-p) 0
    have e₂ := C.dist_le g hg 0 q
    rw [abs_of_nonpos (by linarith)] at e₁ e₂
    have e₃ := dist_triangle (g (-p)) (g 0) (g q)
    have e₄ := dist_comm (g 0) (g (-p))
    constructor <;> linarith
  obtain ⟨hq₁', hp₁'⟩ := part g₁ h₁ p₁ q₁ hp₁ hq₁ H₁.1
  obtain ⟨hq₂', hp₂'⟩ := part g₂ h₂ p₂ q₂ hp₂ hq₂ H₂.1
  have hqc : q₁ ≤ c := by
    by_contra hcon
    exact absurd hq₁' (hc.not_farther q₁ (not_le.mp hcon)).ne
  have hqd : q₂ ≤ d := by
    by_contra hcon
    exact absurd hq₂' (hd.not_farther q₂ (not_le.mp hcon)).ne
  -- the distance from a midpoint
  have mid : ∀ p q t : ℝ, 0 ≤ p → 0 ≤ q →
      |(q - p) / 2| + (t - q) ≤ |t - (q - p) / 2| := by
    intro p q t hp hq
    rcases abs_cases ((q - p) / 2) with ⟨h1, _⟩ | ⟨h1, _⟩ <;>
      linarith [le_abs_self (t - (q - p) / 2)]
  have m₁ := mid p₁ q₁ t₁ hp₁ hq₁
  have m₂ := mid p₂ q₂ t₂ hp₂ hq₂
  have hE := C.cuts_le_ways_of_far hκ h₁ h₂ hne h0 ht₁ ht₂ hpos hX hc hd hc' hd'
  -- a crossing at the point of the first one on one of the geodesics
  rcases ht₂.eq_or_lt with ht₂0 | ht₂0
  · subst ht₂0
    have : q₁ < t₁ := by
      by_contra hcon
      have := C.dist_eq h₁ hq₁' le_rfl ht₁ (not_lt.mp hcon)
      rw [hX, ← h0, dist_self] at this
      linarith
    have : |(0 : ℝ) - (q₂ - p₂) / 2| = |(q₂ - p₂) / 2| := by rw [zero_sub, abs_neg]
    linarith
  rcases ht₁.eq_or_lt with ht₁0 | ht₁0
  · subst ht₁0
    have : q₂ < t₂ := by
      by_contra hcon
      have := C.dist_eq h₂ hq₂' le_rfl ht₂ (not_lt.mp hcon)
      rw [← hX, h0, dist_self] at this
      linarith
    have : |(0 : ℝ) - (q₁ - p₁) / 2| = |(q₁ - p₁) / 2| := by rw [zero_sub, abs_neg]
    linarith
  by_contra hcon
  -- equality: both segments end at the same cut point
  have hq₁c : q₁ = c := by linarith [not_lt.mp hcon]
  have hq₂d : q₂ = d := by linarith [not_lt.mp hcon]
  have hZ : g₁ c = g₂ d :=
    C.cut_eq_cut_of_far hκ h₁ h₂ h0 ht₁0 ht₂0 hX hc hd hc' hd' (by linarith [not_lt.mp hcon])
  have hcd : c = d := by rw [← hc.shortest, ← hd.shortest, h0, hZ]
  apply hne
  rcases hp₁.eq_or_lt with hp | hp
  · -- the first segment starts at the crossing, and the second geodesic is another shortest path
    subst hp
    funext t
    have := H₁.2 g₂ h₂ (by simp [h0]) (by rw [neg_zero, sub_zero, hq₁c, hZ, hcd]) t
    simpa using this.symm
  · -- otherwise there is a shortest path with a corner at the crossing
    have hsum := H₁.1
    refine C.eq_of_angle_reverse h₁ h₂ h0 ?_
    refine C.angle_eq_pi hκ (C.reverse _ h₁) h₂ (by simpa using h0) (r := p₁) (t := d) hp ?_ ?_ ?_ ?_
    · linarith
    · simpa using hp₁'
    · have : g₂ d = g₁ q₁ := by rw [hq₁c, hZ]
      show dist (g₁ (-p₁)) (g₂ d) = _
      rw [this, hsum]; linarith
    · have hs := C.shift g₁ h₁ (-p₁)
      have := C.le_pi hs (c := p₁ + d) (by linarith) (by
        have e : -p₁ + (p₁ + d) = q₁ := by linarith
        simp only [add_zero, e]
        rw [hsum]; linarith)
      exact this

/-- **Karney's conjecture.** Let two segments of different geodesics cross, and let each of them be
the only shortest path between its ends. Then their crossing is closer to the midpoints than every
other crossing of both geodesics. The lengths count from the crossing, the segments reach from `-pᵢ`
to `qᵢ`, and `t₁`, `t₂` belong to another crossing. -/
theorem karney (hκ : 0 < κ) (hcut : ∀ g ∈ C.geodesic, ∃ c, IsCut g c ∧ π / 2 ≤ √κ * c)
    {g₁ g₂ : ℝ → M} (h₁ : g₁ ∈ C.geodesic) (h₂ : g₂ ∈ C.geodesic) (hne : g₁ ≠ g₂)
    (hne' : g₁ ≠ fun t => g₂ (-t)) (h0 : g₁ 0 = g₂ 0) {p₁ q₁ p₂ q₂ : ℝ} (hp₁ : 0 ≤ p₁)
    (hq₁ : 0 ≤ q₁) (hp₂ : 0 ≤ p₂) (hq₂ : 0 ≤ q₂) (H₁ : C.OnlyShortest g₁ (-p₁) q₁)
    (H₂ : C.OnlyShortest g₂ (-p₂) q₂) {t₁ t₂ : ℝ} (hX : g₁ t₁ = g₂ t₂)
    (hother : ¬(t₁ = 0 ∧ t₂ = 0)) :
    |(q₁ - p₁) / 2| + |(q₂ - p₂) / 2| < |t₁ - (q₁ - p₁) / 2| + |t₂ - (q₂ - p₂) / 2| := by
  have flip : ∀ p q t : ℝ, |(p - q) / 2| = |(q - p) / 2| ∧
      |-t - (p - q) / 2| = |t - (q - p) / 2| := by
    intro p q t
    constructor
    · rw [← abs_neg]; congr 1; ring
    · rw [← abs_neg]; congr 1; ring
  have r₁ : C.OnlyShortest (fun t => g₁ (-t)) (-q₁) p₁ := by simpa using H₁.reverse
  have r₂ : C.OnlyShortest (fun t => g₂ (-t)) (-q₂) p₂ := by simpa using H₂.reverse
  have hpos : ∀ a b : ℝ, 0 ≤ a → 0 ≤ b → ¬(a = 0 ∧ b = 0) → 0 < a + b := by
    intro a b ha hb hab
    by_contra hcon
    exact hab ⟨by linarith, by linarith⟩
  have ne₁ : (fun t => g₁ (-t)) ≠ g₂ := by
    intro h
    apply hne'
    funext t
    simpa using congrFun h (-t)
  have ne₂ : (fun t => g₁ (-t)) ≠ fun t => g₂ (-t) := by
    intro h
    apply hne
    funext t
    simpa using congrFun h (-t)
  rcases le_total 0 t₁ with ht₁ | ht₁ <;> rcases le_total 0 t₂ with ht₂ | ht₂
  · exact C.karney_aux hκ hcut h₁ h₂ hne h0 hp₁ hq₁ hp₂ hq₂ H₁ H₂ ht₁ ht₂
      (hpos _ _ ht₁ ht₂ hother) hX
  · have := C.karney_aux hκ hcut h₁ (C.reverse _ h₂) hne' (by simpa using h0) hp₁ hq₁ hq₂ hp₂ H₁ r₂
      ht₁ (neg_nonneg.mpr ht₂) (hpos _ _ ht₁ (neg_nonneg.mpr ht₂) (by simpa using hother))
      (by simpa using hX)
    rwa [(flip p₂ q₂ t₂).1, (flip p₂ q₂ t₂).2] at this
  · have := C.karney_aux hκ hcut (C.reverse _ h₁) h₂ ne₁ (by simpa using h0) hq₁ hp₁ hp₂ hq₂ r₁ H₂
      (neg_nonneg.mpr ht₁) ht₂ (hpos _ _ (neg_nonneg.mpr ht₁) ht₂ (by simpa using hother))
      (by simpa using hX)
    rwa [(flip p₁ q₁ t₁).1, (flip p₁ q₁ t₁).2] at this
  · have := C.karney_aux hκ hcut (C.reverse _ h₁) (C.reverse _ h₂) ne₂ (by simpa using h0) hq₁ hp₁
      hq₂ hp₂ r₁ r₂ (neg_nonneg.mpr ht₁) (neg_nonneg.mpr ht₂)
      (hpos _ _ (neg_nonneg.mpr ht₁) (neg_nonneg.mpr ht₂) (by simpa using hother))
      (by simpa using hX)
    rwa [(flip p₁ q₁ t₁).1, (flip p₁ q₁ t₁).2, (flip p₂ q₂ t₂).1, (flip p₂ q₂ t₂).2] at this

end ComparisonSpace

end Crossings
