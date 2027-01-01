import Crossings.Spot

/-!
# Behind the cut point

Behind its cut point a ray is not a shortest path, because the ray from the other side is shorter.
-/

open Real Set Filter Topology

namespace Crossings

section corner

variable {e f β a s l τ : ℝ}

/-- **The ray from the other side is shorter.** -/
theorem mate_shorter (he : e < 0) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π) (h1 : π < swing e β a τ)
    (h2 : swing e β a τ < 2 * π) : reach e β (mate e β a τ).1 (mate e β a τ).2 < reach e β a τ := by
  have he1 : e < 1 := by linarith
  have hS := clairaut_pos hβ ha
  have hZ := swing_arcOn (e := e) he.le hS π
  have hτ : arcOn e β a π < τ := by
    rw [← (strictMono_swing (e := e) he1 hS).lt_iff_lt, hZ]; exact h1
  have hm := continuousOn_mate he hβ ha hZ h2
  have cR := continuous_reach_pair (e := e) (β := β)
  have key : StrictMonoOn (fun t => reach e β a t - reach e β (mate e β a t).1 (mate e β a t).2)
      (Icc (arcOn e β a π) τ) := by
    refine strictMonoOn_of_deriv_pos (convex_Icc _ _) ?_ fun t ht => ?_
    · exact (cR.comp (continuous_const.prodMk continuous_id)).continuousOn.sub (cR.comp_continuousOn hm)
    rw [interior_Icc] at ht
    obtain ⟨k1, k2⟩ := way_mem' he hβ ha hZ h2 ht
    obtain ⟨d1, d2⟩ := hasDerivAt_mate (a := fun _ => a) (t := fun t => t) (u := t) he hβ
      (hasDerivAt_const t a) (hasDerivAt_id' t) ha k1 k2
    obtain ⟨m1, m2, m3⟩ := mate_spec he hβ ha k1.le k2
    obtain ⟨_, hJ⟩ := field_pos_of_near he hβ (mate_mem he hβ ha k1.le k2)
    have hSA := clairaut_pos hβ m1
    have hd := rad_pos (τ := t) hS
    have hv := vel_pos (β := β) (α := a) (τ := t) he1
    have r1 := rad_eq (β := β) (α := a) (τ := t)
    have r2 := rad_eq (β := β) (α := (mate e β a t).1) (τ := (mate e β a t).2)
    rw [rad_of_rise m3] at r2
    have dR := (hasDerivAt_reach (β := β) he1 (hasDerivAt_const t a) (hasDerivAt_id' t)).fun_sub
      (hasDerivAt_reach (β := β) he1 d1 d2)
    rw [dR.deriv]
    have fv := first_variation_algebra (w := vel e β a t) (h₁ := shear e β (mate e β a t).1 (mate e β a t).2)
      (h₂ := shear e β a t) (s₁ := sin (mate e β a t).2) (s₂ := sin t) (a' := 0) (t' := 1)
      (J₂ := field e β a t) r1 r2 hd.ne' (by positivity) hJ.ne'
      (by unfold field; rw [vel_of_rise m3]) rfl
    unfold tilt pace
    rw [vel_of_rise m3, rad_of_rise m3]
    have e1 : -(rise' β (mate e β a t).1 (mate e β a t).2 + rise' β a t) /
        (clairaut β (mate e β a t).1 + clairaut β a) * (field e β a t * 0 +
          field e β (mate e β a t).1 (mate e β a t).2 * ((rise' β (mate e β a t).1 (mate e β a t).2 *
            -((shear e β a t + vel e β a t * rise' β a t * sin t / rad β a t) * 0 +
              clairaut β a * vel e β a t / rad β a t * 1) - clairaut β (mate e β a t).1 * vel e β a t /
                rad β a t * (rise' β a t * 1 - sin t * clairaut β a * 0)) /
                  field e β (mate e β a t).1 (mate e β a t).2)) =
        vel e β a t * ((rad β a t + rise' β (mate e β a t).1 (mate e β a t).2 * rise' β a t -
          clairaut β (mate e β a t).1 * clairaut β a) / rad β a t) := by
      field_simp
      linear_combination (-(vel e β a t * clairaut β (mate e β a t).1)) * r1 +
        (-(vel e β a t * clairaut β a)) * r2
    rw [e1] at fv
    have h3 : (rad β a t + rise' β (mate e β a t).1 (mate e β a t).2 * rise' β a t -
        clairaut β (mate e β a t).1 * clairaut β a) / rad β a t < 2 := by
      rw [div_lt_iff₀ hd]
      nlinarith [mul_pos hSA hS, sq_nonneg (rise' β (mate e β a t).1 (mate e β a t).2 - rise' β a t),
        sq_nonneg (clairaut β (mate e β a t).1 - clairaut β a)]
    have h4 := mul_lt_mul_of_pos_left h3 hv
    linarith
  have h3 := key (left_mem_Icc.2 hτ.le) (right_mem_Icc.2 hτ.le) hτ
  simp only [mate_start he hβ ha hZ, sub_self] at h3
  linarith

/-- A ray that is a shortest path changes its longitude by at most `π`. -/
theorem swing_le_of_shortest (hf : f < 0) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π) (hs : s = 1 ∨ s = -1)
    (h : ∀ D, Linked f (spot f (sin β) l) (place f β l s a τ) D → reach (ecc f) β a τ ≤ D) :
    swing (ecc f) β a τ ≤ π := by
  have hf1 : f < 1 := by linarith
  have he : ecc f < 0 := by unfold ecc; nlinarith
  have he1 := ecc_lt_one hf1
  have hpi := pi_pos
  have hS := clairaut_pos hβ ha
  have mono := strictMono_swing (e := ecc f) (β := β) (α := a) he1 hS
  by_contra hcon
  push Not at hcon
  -- A point a little behind the cut point
  obtain ⟨m, m1, m2⟩ := exists_between (lt_min hcon (show π < 2 * π by linarith))
  have hm := swing_arcOn (e := ecc f) he.le hS m
  have h1 : arcOn (ecc f) β a m < τ := by
    rw [← mono.lt_iff_lt, hm]; exact m2.trans_le (min_le_left _ _)
  have h2 := (mono_reach (β := β) (a := a) he1).monotone h1.le
  have k1 : π < swing (ecc f) β a (arcOn (ecc f) β a m) := by rw [hm]; exact m1
  have k2 : swing (ecc f) β a (arcOn (ecc f) β a m) < 2 * π := by
    rw [hm]; exact m2.trans_le (min_le_right _ _)
  obtain ⟨n1, n2, n3⟩ := mate_spec he hβ ha k1.le k2
  obtain ⟨n4, _⟩ := field_pos_of_near he hβ (mate_mem he hβ ha k1.le k2)
  have h3 := linked_start (l := l) hf1 hβ n1 (s := -s) (by rcases hs with rfl | rfl <;> simp) n4.le
  have e1 : place f β l (-s) (mate (ecc f) β a (arcOn (ecc f) β a m)).1
      (mate (ecc f) β a (arcOn (ecc f) β a m)).2 = place f β l s a (arcOn (ecc f) β a m) := by
    unfold place
    rw [n3, n2]
    rcases hs with rfl | rfl
    · exact spot_congr (k := -1) (by push_cast; ring)
    · exact spot_congr (k := 1) (by push_cast; ring)
  rw [e1] at h3
  have h4 := h _ (h3.trans (linked_place (l := l) hf1 hβ ha hs _ τ))
  rw [abs_of_nonneg (by linarith)] at h4
  linarith [mate_shorter he hβ ha k1 k2]

end corner

end Crossings
