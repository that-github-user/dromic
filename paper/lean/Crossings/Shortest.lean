import Crossings.Theorem
import Mathlib.Topology.EMetricSpace.BoundedVariation

/-!
# Shortest paths

A segment of a geodesic is the only shortest path between its ends if every other continuous curve
on the ellipsoid with these ends is longer. The length of a curve is its total variation, the
supremum of the lengths of all inscribed polygons. This file shows that such a segment covers at
most half a revolution. A mirror image of half a revolution has the same ends and the same length.
-/

open Real Set Filter Topology

namespace Crossings

/-! ### Definitions -/

/-- A continuous curve on the ellipsoid from `x` to `y` with the parameter in `[p, q]`. -/
structure IsPath (f : ℝ) (c : ℝ → Space) (p q : ℝ) (x y : Space) : Prop where
  le : p ≤ q
  continuousOn : ContinuousOn c (Icc p q)
  mem : ∀ t ∈ Icc p q, c t ∈ ellipsoid f
  start : c p = x
  finish : c q = y

/-- The curve `c` runs through the segment of the geodesic `g` between the arcs `u` and `v`,
possibly with another speed. -/
def Follows (f : ℝ) (c : ℝ → Space) (p q : ℝ) (g : Geodesic) (u v : ℝ) : Prop :=
  ∃ φ : ℝ → ℝ, ContinuousOn φ (Icc p q) ∧ MonotoneOn φ (Icc p q) ∧ φ p = u ∧ φ q = v ∧
    ∀ t ∈ Icc p q, c t = g.point f (φ t)

/-- The segment of the geodesic `g` between the arcs `u` and `v` is the only shortest path between
its ends: every other curve on the ellipsoid with these ends is longer. -/
def OnlyShortest (f : ℝ) (g : Geodesic) (u v : ℝ) : Prop :=
  ∀ (c : ℝ → Space) (p q : ℝ), IsPath f c p q (g.point f u) (g.point f v) →
    ¬ Follows f c p q g u v → eVariationOn (g.point f) (Icc u v) < eVariationOn c (Icc p q)

/-! ### Rigid motions -/

/-- A curve and its image under a map that keeps all distances are equally long. -/
lemma eVariationOn_isometry {Φ : Space → Space} (h : Isometry Φ) (c : ℝ → Space) (s : Set ℝ) :
    eVariationOn (Φ ∘ c) s = eVariationOn c s := by
  simp only [eVariationOn, Function.comp_apply, h.edist_eq]

lemma isometry_of_sq {Φ : Space → Space}
    (h : ∀ x y : Space, (Φ x 0 - Φ y 0) ^ 2 + (Φ x 1 - Φ y 1) ^ 2 + (Φ x 2 - Φ y 2) ^ 2 =
      (x 0 - y 0) ^ 2 + (x 1 - y 1) ^ 2 + (x 2 - y 2) ^ 2) : Isometry Φ := by
  refine Isometry.of_dist_eq fun x y => ?_
  simp only [EuclideanSpace.dist_eq, Fin.sum_univ_three, Real.dist_eq, sq_abs]
  rw [h]

/-- The rotation by half a turn around an axis in the plane of the equator. -/
noncomputable def flip (a b : ℝ) (x : Space) : Space :=
  !₂[a * x 0 + b * x 1, b * x 0 - a * x 1, -x 2]

@[simp] lemma flip_zero (a b : ℝ) (x : Space) : flip a b x 0 = a * x 0 + b * x 1 := rfl
@[simp] lemma flip_one (a b : ℝ) (x : Space) : flip a b x 1 = b * x 0 - a * x 1 := rfl
@[simp] lemma flip_two (a b : ℝ) (x : Space) : flip a b x 2 = -x 2 := rfl

lemma flip_isometry {a b : ℝ} (h : a ^ 2 + b ^ 2 = 1) : Isometry (flip a b) :=
  isometry_of_sq fun x y => by
    simp only [flip_zero, flip_one, flip_two]
    linear_combination ((x 0 - y 0) ^ 2 + (x 1 - y 1) ^ 2) * h

lemma flip_mem {f a b : ℝ} (h : a ^ 2 + b ^ 2 = 1) {x : Space} (hx : x ∈ ellipsoid f) :
    flip a b x ∈ ellipsoid f := by
  simp only [ellipsoid, mem_ofPred_eq, flip_zero, flip_one, flip_two] at *
  linear_combination hx + (x 0 ^ 2 + x 1 ^ 2) * h

/-- Two points on opposite parallels are exchanged by half a turn. -/
lemma exists_flip {x y : Space} (hr : 0 < x 0 ^ 2 + x 1 ^ 2)
    (h : y 0 ^ 2 + y 1 ^ 2 = x 0 ^ 2 + x 1 ^ 2) (hz : y 2 = -x 2) :
    ∃ a b : ℝ, a ^ 2 + b ^ 2 = 1 ∧ flip a b x = y ∧ flip a b y = x := by
  set r := x 0 ^ 2 + x 1 ^ 2 with hrdef
  have hr' : r ≠ 0 := hr.ne'
  refine ⟨(x 0 * y 0 - x 1 * y 1) / r, (x 1 * y 0 + x 0 * y 1) / r, ?_, ?_, ?_⟩
  · field_simp
    rw [hrdef] at h ⊢
    linear_combination (x 0 ^ 2 + x 1 ^ 2) * h
  · ext i
    fin_cases i
    · simp only [Fin.zero_eta, flip_zero]
      field_simp; rw [hrdef]; ring
    · simp only [Fin.mk_one, flip_one]
      field_simp; rw [hrdef]; ring
    · simp [hz]
  · ext i
    fin_cases i
    · simp only [Fin.zero_eta, flip_zero]
      field_simp; rw [hrdef] at h ⊢; linear_combination (x 0) * h
    · simp only [Fin.mk_one, flip_one]
      field_simp; rw [hrdef] at h ⊢; linear_combination (x 1) * h
    · simp [hz]

/-! ### The mirror image of half a revolution -/

lemma continuous_point (g : Geodesic) (f : ℝ) : Continuous (g.point f) := by
  have h1 : Continuous (g.angle f) := by
    unfold Geodesic.angle
    exact continuous_const.sub (continuous_const.mul
      (continuous_iff_continuousAt.2 fun x => (hasDerivAt_lag x).continuousAt))
  unfold Geodesic.point
  fun_prop

/-- The square of the distance from the axis. -/
lemma radius_sq (g : Geodesic) (f x : ℝ) :
    g.point f x 0 ^ 2 + g.point f x 1 ^ 2 = dd g.C x := by
  rw [dd_eq' g.circle, g.point_zero, g.point_one]
  linear_combination (cos x ^ 2 + (g.S * sin x) ^ 2) * sin_sq_add_cos_sq (g.angle f x)

/-- The segment in which the half revolution from the arc `w` on is replaced by its mirror image. -/
noncomputable def detour (f : ℝ) (g : Geodesic) (a b w t : ℝ) : Space :=
  if t ≤ w then g.point f t
  else if t ≤ w + π then flip a b (g.point f (2 * w + π - t)) else g.point f t

section detour

variable {f : ℝ} {g : Geodesic} {a b w : ℝ}

lemma detour_mid (h1 : flip a b (g.point f (w + π)) = g.point f w) {t : ℝ} (h : w ≤ t)
    (h' : t ≤ w + π) : detour f g a b w t = flip a b (g.point f (2 * w + π - t)) := by
  unfold detour
  rcases h.eq_or_lt with rfl | hlt
  · rw [if_pos le_rfl, show 2 * w + π - w = w + π by ring, h1]
  · rw [if_neg (not_le.2 hlt), if_pos h']

lemma detour_late (h2 : flip a b (g.point f w) = g.point f (w + π)) {t : ℝ} (h : w + π ≤ t) :
    detour f g a b w t = g.point f t := by
  unfold detour
  rcases h.eq_or_lt with rfl | hlt
  · rw [if_neg (by linarith [pi_pos]), if_pos le_rfl, show 2 * w + π - (w + π) = w by ring, h2]
  · rw [if_neg (by linarith [pi_pos]), if_neg (not_le.2 hlt)]

lemma detour_early {t : ℝ} (h : t ≤ w) : detour f g a b w t = g.point f t := if_pos h

lemma continuous_detour (hab : a ^ 2 + b ^ 2 = 1)
    (h1 : flip a b (g.point f (w + π)) = g.point f w)
    (h2 : flip a b (g.point f w) = g.point f (w + π)) : Continuous (detour f g a b w) := by
  have hc := continuous_point g f
  have hm : Continuous fun t => flip a b (g.point f (2 * w + π - t)) :=
    (flip_isometry hab).continuous.comp (hc.comp (by fun_prop))
  unfold detour
  refine Continuous.if_le hc (Continuous.if_le hm hc continuous_id continuous_const ?_)
    continuous_id continuous_const ?_
  · rintro t (rfl : t = w + π)
    rw [show 2 * w + π - (w + π) = w by ring, h2]
  · rintro t (rfl : t = w)
    rw [if_pos (by linarith [pi_pos]), show 2 * t + π - t = t + π by ring, h1]

lemma detour_mem (hf : f < 1) (hab : a ^ 2 + b ^ 2 = 1) (t : ℝ) :
    detour f g a b w t ∈ ellipsoid f := by
  unfold detour
  split_ifs
  · exact g.point_mem hf t
  · exact flip_mem hab (g.point_mem hf _)
  · exact g.point_mem hf t

/-- The detour is as long as the segment. -/
lemma eVariationOn_detour (hab : a ^ 2 + b ^ 2 = 1)
    (h1 : flip a b (g.point f (w + π)) = g.point f w)
    (h2 : flip a b (g.point f w) = g.point f (w + π)) {u v : ℝ} (hu : u ≤ w) (hv : w + π ≤ v) :
    eVariationOn (detour f g a b w) (Icc u v) = eVariationOn (g.point f) (Icc u v) := by
  have split : ∀ c : ℝ → Space, eVariationOn c (Icc u v) =
      eVariationOn c (Icc u w) + eVariationOn c (Icc w (w + π)) + eVariationOn c (Icc (w + π) v) := by
    intro c
    have e1 := eVariationOn.Icc_add_Icc c (s := univ) hu (show w ≤ w + π by linarith [pi_pos])
      (mem_univ _)
    have e2 := eVariationOn.Icc_add_Icc c (s := univ) (show u ≤ w + π by linarith [pi_pos]) hv
      (mem_univ _)
    simp only [univ_inter] at e1 e2
    rw [e1, e2]
  rw [split, split]
  congr 1
  · congr 1
    · exact eVariationOn.eq_of_eqOn fun t ht => if_pos ht.2
    · have e3 : eVariationOn (detour f g a b w) (Icc w (w + π)) =
          eVariationOn (flip a b ∘ (g.point f ∘ fun t => 2 * w + π - t)) (Icc w (w + π)) :=
        eVariationOn.eq_of_eqOn fun t ht => detour_mid h1 ht.1 ht.2
      rw [e3, eVariationOn_isometry (flip_isometry hab), eVariationOn.comp_eq_of_antitoneOn]
      · congr 1
        rw [image_const_sub_Icc]
        congr 1 <;> ring
      · intro x _ y _ hxy
        simp only; linarith
  · exact eVariationOn.eq_of_eqOn fun t ht => detour_late h2 ht.1

end detour

end Crossings
