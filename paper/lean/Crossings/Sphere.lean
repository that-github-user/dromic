import Crossings.Comparison
import Mathlib.Geometry.Euclidean.Angle.Unoriented.TriangleInequality

/-!
# The sphere is a comparison space

The definition of `ComparisonSpace` has many conditions. This file shows that the unit sphere of every
inner product space satisfies them with `κ = 1`. The distance is the length of the shortest arc, the
geodesics are the great circles, and the comparison of hinges is the law of cosines, with equality.
-/

open Real InnerProductGeometry
open scoped InnerProductSpace

namespace Crossings

/-- The points of the unit sphere. The distance of two points is the angle between them. -/
@[ext] structure UnitSphere (E : Type*) [NormedAddCommGroup E] [InnerProductSpace ℝ E] where
  val : E
  norm_val : ‖val‖ = 1

namespace UnitSphere

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

theorem ne_zero (x : UnitSphere E) : x.val ≠ 0 := by
  intro h
  have := x.norm_val
  rw [h, norm_zero] at this
  exact zero_ne_one this

theorem eq_of_angle_eq_zero {x y : E} (hx : ‖x‖ = 1) (hy : ‖y‖ = 1) (h : angle x y = 0) :
    x = y := by
  obtain ⟨_, r, hr, rfl⟩ := angle_eq_zero_iff.mp h
  rw [norm_smul, hx, mul_one, norm_eq_abs, abs_of_pos hr] at hy
  rw [hy, one_smul]

theorem angle_eq_arccos {x y : E} (hx : ‖x‖ = 1) (hy : ‖y‖ = 1) : angle x y = arccos ⟪x, y⟫_ℝ := by
  rw [angle, hx, hy, mul_one, div_one]

noncomputable instance : MetricSpace (UnitSphere E) where
  dist x y := angle x.val y.val
  dist_self x := angle_self x.ne_zero
  dist_comm x y := angle_comm _ _
  dist_triangle x y z := angle_le_angle_add_angle x.val y.val z.val
  eq_of_dist_eq_zero {x y} h := UnitSphere.ext (eq_of_angle_eq_zero x.norm_val y.norm_val h)

theorem dist_def (x y : UnitSphere E) : dist x y = arccos ⟪x.val, y.val⟫_ℝ :=
  angle_eq_arccos x.norm_val y.norm_val

/-- `g` is the great circle that starts in `u` in the direction `v`. -/
structure IsGreatCircle (g : ℝ → UnitSphere E) (u v : E) : Prop where
  norm_left : ‖u‖ = 1
  norm_right : ‖v‖ = 1
  inner : ⟪u, v⟫_ℝ = 0
  apply : ∀ t, (g t).val = cos t • u + sin t • v

namespace IsGreatCircle

variable {g h : ℝ → UnitSphere E} {u v w : E}

theorem zero (H : IsGreatCircle g u v) : (g 0).val = u := by simp [H.apply]

theorem quarter (H : IsGreatCircle g u v) : (g (π / 2)).val = v := by simp [H.apply]

theorem shift (H : IsGreatCircle g u v) (r : ℝ) :
    IsGreatCircle (fun t => g (r + t)) (cos r • u + sin r • v) (-sin r • u + cos r • v) := by
  have hu : ⟪u, u⟫_ℝ = 1 := by rw [real_inner_self_eq_norm_sq, H.norm_left, one_pow]
  have hv : ⟪v, v⟫_ℝ = 1 := by rw [real_inner_self_eq_norm_sq, H.norm_right, one_pow]
  have hvu : ⟪v, u⟫_ℝ = 0 := by rw [real_inner_comm, H.inner]
  have key : ⟪-sin r • u + cos r • v, -sin r • u + cos r • v⟫_ℝ = 1 := by
    simp only [inner_add_left, inner_add_right, real_inner_smul_left, real_inner_smul_right, hu, hv,
      hvu, H.inner]
    nlinarith [sin_sq_add_cos_sq r]
  refine ⟨?_, ?_, ?_, fun t => ?_⟩
  · rw [← H.apply]; exact (g r).norm_val
  · rw [real_inner_self_eq_norm_sq] at key
    exact (pow_eq_one_iff_of_nonneg (norm_nonneg _) two_ne_zero).mp key
  · simp only [inner_add_left, inner_add_right, real_inner_smul_left, real_inner_smul_right, hu, hv,
      hvu, H.inner]
    ring
  · rw [H.apply, cos_add, sin_add]
    module

theorem reverse (H : IsGreatCircle g u v) : IsGreatCircle (fun t => g (-t)) u (-v) :=
  ⟨H.norm_left, by rw [norm_neg, H.norm_right], by rw [inner_neg_right, H.inner, neg_zero],
    fun t => by rw [H.apply, cos_neg, sin_neg]; module⟩

/-- The law of cosines for two great circles with a common start. -/
theorem inner_apply (H : IsGreatCircle g u v) (K : IsGreatCircle h u w) (r t : ℝ) :
    ⟪(g r).val, (h t).val⟫_ℝ = cos r * cos t + sin r * sin t * ⟪v, w⟫_ℝ := by
  have hu : ⟪u, u⟫_ℝ = 1 := by rw [real_inner_self_eq_norm_sq, H.norm_left, one_pow]
  have hvu : ⟪v, u⟫_ℝ = 0 := by rw [real_inner_comm, H.inner]
  rw [H.apply, K.apply]
  simp only [inner_add_left, inner_add_right, real_inner_smul_left, real_inner_smul_right, hu, hvu,
    K.inner]
  ring

theorem dist_le (H : IsGreatCircle g u v) (s t : ℝ) : dist (g s) (g t) ≤ |s - t| := by
  have hv : ⟪v, v⟫_ℝ = 1 := by rw [real_inner_self_eq_norm_sq, H.norm_right, one_pow]
  rw [dist_def, H.inner_apply H, hv, mul_one, ← cos_sub, ← cos_abs]
  rcases le_total |s - t| π with h | h
  · rw [arccos_cos (abs_nonneg _) h]
  · exact (arccos_le_pi _).trans h

end IsGreatCircle

/-- The unit sphere with its great circles is a comparison space with `κ = 1`. -/
noncomputable def comparisonSpace (E : Type*) [NormedAddCommGroup E] [InnerProductSpace ℝ E] :
    ComparisonSpace (UnitSphere E) 1 where
  geodesic := {g | ∃ u v, IsGreatCircle g u v}
  angle g h := InnerProductGeometry.angle (g (π / 2)).val (h (π / 2)).val
  dist_le := by
    rintro g ⟨u, v, H⟩ s t
    exact H.dist_le s t
  shift := by
    rintro g ⟨u, v, H⟩ r
    exact ⟨_, _, H.shift r⟩
  reverse := by
    rintro g ⟨u, v, H⟩
    exact ⟨_, _, H.reverse⟩
  angle_reverse := by
    rintro g ⟨u, v, H⟩ h - -
    have e : (g (-(π / 2))).val = -v := H.reverse.quarter
    show InnerProductGeometry.angle (g (-(π / 2))).val _ = _
    rw [e, H.quarter, angle_neg_left]
  eq_of_angle := by
    rintro g ⟨u, v, H⟩ h ⟨u', w, K⟩ h0 hang
    have e₁ : u = u' := by rw [← H.zero, ← K.zero, h0]
    have e₂ : v = w := by
      rw [H.quarter, K.quarter] at hang
      exact eq_of_angle_eq_zero H.norm_right K.norm_right hang
    funext t
    apply UnitSphere.ext
    rw [H.apply, K.apply, e₁, e₂]
  angle_mem := fun _ _ _ _ _ => ⟨angle_nonneg _ _, angle_le_pi _ _⟩
  hinge := by
    rintro g ⟨u, v, H⟩ h ⟨u', w, K⟩ h0 r t - - - -
    have e : u = u' := by rw [← H.zero, ← K.zero, h0]
    subst e
    have hw : cos (InnerProductGeometry.angle v w) = ⟪v, w⟫_ℝ := by
      rw [cos_angle, H.norm_right, K.norm_right, mul_one, div_one]
    rw [sqrt_one, one_mul, one_mul, one_mul, dist_def, H.inner_apply K, H.quarter, K.quarter, hw]

/-! ### Karney's conjecture on the sphere

All hypotheses of `ComparisonSpace.karney` can be met. -/

theorem IsGreatCircle.dist_zero {g : ℝ → UnitSphere E} {u v : E} (H : IsGreatCircle g u v) (t : ℝ) :
    dist (g 0) (g t) = arccos (cos t) := by
  have hv : ⟪v, v⟫_ℝ = 1 := by rw [real_inner_self_eq_norm_sq, H.norm_right, one_pow]
  rw [dist_def, H.inner_apply H, hv]; simp

/-- The cut point of a great circle has the distance `π`. -/
theorem exists_cut : ∀ g ∈ (comparisonSpace E).geodesic, ∃ c, IsCut g c ∧ π / 2 ≤ √(1 : ℝ) * c := by
  rintro g ⟨u, v, H⟩
  refine ⟨π, ⟨pi_pos.le, ?_, fun r hr => ?_⟩, by rw [sqrt_one]; linarith [pi_pos]⟩
  · rw [H.dist_zero, arccos_cos pi_pos.le le_rfl]
  · rw [H.dist_zero]; exact (arccos_le_pi _).trans_lt hr

/-- An arc of a great circle that is shorter than `π` is the only shortest path between its ends. -/
theorem onlyShortest {g : ℝ → UnitSphere E} (hg : g ∈ (comparisonSpace E).geodesic) {a b : ℝ}
    (hab : a < b) (hb : b - a < π) : (comparisonSpace E).OnlyShortest g a b := by
  set C := comparisonSpace E
  obtain ⟨u, v, H⟩ := C.shift g hg a
  have h1 : dist (g a) (g b) = b - a := by
    have := H.dist_zero (b - a)
    simp only [add_zero, add_sub_cancel] at this
    rw [this, arccos_cos (by linarith) hb.le]
  refine ⟨h1, fun h hh h0 h2 t => ?_⟩
  have hc : dist ((fun t => g (a + t)) 0) ((fun t => g (a + t)) π) = π := by
    rw [H.dist_zero, arccos_cos pi_pos.le le_rfl]
  have := C.eq_of_shortest one_pos (C.shift g hg a) hh (by simp [h0]) (x := b - a) (c := π)
    (by linarith) (by simp [h2]) hc hb
  exact (congrFun this t).symm

/-- The crossing of two arcs of different great circles that are shorter than `π` is closer to their
midpoints than every other crossing of both circles. -/
theorem karney {g₁ g₂ : ℝ → UnitSphere E} (h₁ : g₁ ∈ (comparisonSpace E).geodesic)
    (h₂ : g₂ ∈ (comparisonSpace E).geodesic) (hne : g₁ ≠ g₂) (hne' : g₁ ≠ fun t => g₂ (-t))
    (h0 : g₁ 0 = g₂ 0) {p₁ q₁ p₂ q₂ : ℝ} (hp₁ : 0 ≤ p₁) (hq₁ : 0 ≤ q₁) (hp₂ : 0 ≤ p₂) (hq₂ : 0 ≤ q₂)
    (l₁ : 0 < q₁ + p₁) (l₂ : 0 < q₂ + p₂) (m₁ : q₁ + p₁ < π) (m₂ : q₂ + p₂ < π) {t₁ t₂ : ℝ}
    (hX : g₁ t₁ = g₂ t₂) (hother : ¬(t₁ = 0 ∧ t₂ = 0)) :
    |(q₁ - p₁) / 2| + |(q₂ - p₂) / 2| < |t₁ - (q₁ - p₁) / 2| + |t₂ - (q₂ - p₂) / 2| :=
  (comparisonSpace E).karney one_pos exists_cut h₁ h₂ hne hne' h0 hp₁ hq₁ hp₂ hq₂
    (onlyShortest h₁ (by linarith) (by linarith)) (onlyShortest h₂ (by linarith) (by linarith)) hX hother

end UnitSphere

end Crossings
