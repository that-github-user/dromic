import Crossings.Meeting

/-!
# The lemma of the two circles

Two geodesics of a prolate ellipsoid with `1 < b ≤ 2` lead from `Q` to a point `X`, the first one to the west with
a change of the longitude below `π`, and the second one to the east with the rest of a revolution. If `X` lies
before the first conjugate point of the second geodesic, then the curvatures `field' / field` of the two
circles around `Q` at `X` have a sum that is not positive. `Circles.lean` contains the essential case, in which
the second geodesic descends at its cut point. This file adds the reflection and the limit between both cases.
-/

open Real Set Filter Topology

namespace Crossings

variable {e b β a A τ₁ τ₂ : ℝ}

lemma dip_reflect : dip e (-β) (π - a) = -dip e β a := by
  unfold dip; rw [arcOn_reflect, rise'_reflect]

/-- The second geodesic descends at its cut point. -/
lemma two_circles_of_dip (hb : b ^ 2 = 1 - e) (hb1 : 1 < b) (hb2 : b ≤ 2) (hβ : 0 < cos β)
    (ha : a ∈ Ioo 0 π) (hA : A ∈ Ioo 0 π) (h0 : 0 < swing e β A τ₁) (h1 : swing e β A τ₁ < π)
    (hsum : swing e β a τ₂ + swing e β A τ₁ = 2 * π) (hr12 : rise β a τ₂ = rise β A τ₁)
    (hJ : 0 < field e β a τ₂) (hd : dip e β a < 0) :
    field' e β A τ₁ * field e β a τ₂ + field e β A τ₁ * field' e β a τ₂ ≤ 0 := by
  have he : e < 0 := by nlinarith
  have he1 : e < 1 := by linarith
  have he3 : -3 ≤ e := by nlinarith
  have hpi := pi_pos
  have hS := clairaut_pos hβ ha
  have hZ := swing_arcOn (e := e) he.le hS π
  have k1 : π ≤ swing e β a τ₂ := by linarith
  have k2 : swing e β a τ₂ < 2 * π := by linarith
  have hτ : arcOn e β a π ≤ τ₂ := by
    rw [← (strictMono_swing (e := e) he1 hS).le_iff_le, hZ]; exact k1
  have hf := (cut'_of_dip hβ ha).2 hd
  have S1 : clairaut β a < 1 := by
    have h3 := rad_eq (β := β) (α := a) (τ := arcOn e β a π)
    have h4 := rad_le_one (β := β) (α := a) (τ := arcOn e β a π)
    unfold dip at hd
    nlinarith [sq_pos_of_neg hd]
  -- The first geodesic is the shortest path to the west
  have hm : mate e β a τ₂ = (A, τ₁) := by
    unfold mate
    rw [show 2 * π - swing e β a τ₂ = swing e β A τ₁ by linarith, hr12]
    exact west_eq he hβ hA h0 h1.le
  have m1 := le_mate he hβ ha hZ hτ k2 hf
  have m2 := meet_pos he hβ ha hZ hτ k2 hf
  unfold meet at m2
  rw [hm] at m1 m2
  have m3 := (div_pos_iff_of_pos_right (add_pos (clairaut_pos hβ hA) hS)).1 m2
  exact two_circles hb hb1 hb2 hβ ha hA m1 h0 h1.le hsum hr12 (field_pos_before he he3 hS S1 k2.le hJ) hZ hd
    (by linarith)

/-- Both cases with a cut point that is not a vertex. -/
lemma two_circles_of_dip_ne (hb : b ^ 2 = 1 - e) (hb1 : 1 < b) (hb2 : b ≤ 2) (hβ : 0 < cos β)
    (ha : a ∈ Ioo 0 π) (hA : A ∈ Ioo 0 π) (h0 : 0 < swing e β A τ₁) (h1 : swing e β A τ₁ < π)
    (hsum : swing e β a τ₂ + swing e β A τ₁ = 2 * π) (hr12 : rise β a τ₂ = rise β A τ₁)
    (hJ : 0 < field e β a τ₂) (hd : dip e β a ≠ 0) :
    field' e β A τ₁ * field e β a τ₂ + field e β A τ₁ * field' e β a τ₂ ≤ 0 := by
  rcases lt_or_gt_of_ne hd with hd | hd
  · exact two_circles_of_dip hb hb1 hb2 hβ ha hA h0 h1 hsum hr12 hJ hd
  · have mem : ∀ {x : ℝ}, x ∈ Ioo 0 π → π - x ∈ Ioo 0 π := fun hx =>
      ⟨by linarith [hx.2], by linarith [hx.1]⟩
    have := two_circles_of_dip (e := e) (β := -β) (a := π - a) (A := π - A) (τ₁ := τ₁) (τ₂ := τ₂) hb hb1 hb2
      (by rwa [cos_neg]) (mem ha) (mem hA) (by rwa [swing_reflect]) (by rwa [swing_reflect])
      (by rwa [swing_reflect, swing_reflect]) (by rw [rise_reflect, rise_reflect, hr12])
      (by rwa [field_reflect]) (by rw [dip_reflect]; linarith)
    rwa [field'_reflect, field'_reflect, field_reflect, field_reflect] at this

/-- Close to every azimuth there are azimuths whose cut point is not a vertex. -/
lemma frequently_dip_ne (he : e < 0) (he3 : -3 ≤ e) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π) :
    ∃ᶠ x in 𝓝 a, dip e β x ≠ 0 := by
  intro hcon
  simp only [not_not] at hcon
  -- An azimuth in the neighborhood that does not belong to the equator
  obtain ⟨ρ, hρ, h⟩ := Metric.eventually_nhds_iff.1 (hcon.and (Ioo_mem_nhds ha.1 ha.2))
  obtain ⟨x, hx, hxS⟩ : ∃ x, dist x a < ρ / 2 ∧ clairaut β x < 1 := by
    by_cases h1 : clairaut β a < 1
    · exact ⟨a, by rw [dist_self]; positivity, h1⟩
    · push Not at h1
      obtain ⟨-, m2⟩ := h (y := a + min (ρ / 4) ((π - a) / 2)) (by
        rw [Real.dist_eq, add_sub_cancel_left, abs_of_pos (lt_min (by linarith) (by linarith [ha.2]))]
        exact (min_le_left _ _).trans_lt (by linarith))
      refine ⟨a + min (ρ / 4) ((π - a) / 2), ?_, ?_⟩
      · rw [Real.dist_eq, add_sub_cancel_left, abs_of_pos (lt_min (by linarith) (by linarith [ha.2]))]
        exact (min_le_left _ _).trans_lt (by linarith)
      · have p := lt_min (show 0 < ρ / 4 by linarith) (show 0 < (π - a) / 2 by linarith [ha.2])
        have q := cos_le_one β
        have sa : 0 < sin a := sin_pos_of_pos_of_lt_pi ha.1 ha.2
        have sa1 : sin a = 1 := by
          unfold clairaut at h1; nlinarith [sin_le_one a]
        have ca : cos a = 0 := by have := sin_sq_add_cos_sq a; rw [sa1] at this; nlinarith
        have hlt : cos (min (ρ / 4) ((π - a) / 2)) < 1 := by
          rw [← cos_zero]
          exact cos_lt_cos_of_nonneg_of_le_pi le_rfl
            ((min_le_right _ _).trans (by linarith [ha.1, ha.2])) p
        unfold clairaut
        rw [sin_add, sa1, ca, one_mul, zero_mul, add_zero]
        nlinarith
  have hx' := h (y := x) (hx.trans (by linarith))
  have d := hasDerivAt_dip he hβ hx'.2
  have pos := dip_rate he he3 hβ hx'.2 hxS hx'.1
  have zero : HasDerivAt (dip e β) 0 x := by
    refine (hasDerivAt_const x (0 : ℝ)).congr_of_eventuallyEq ?_
    filter_upwards [Metric.ball_mem_nhds x (_root_.half_pos hρ)] with y hy
    exact (h (lt_of_le_of_lt (dist_triangle y x a) (by linarith [Metric.mem_ball.1 hy]))).1
  exact absurd (d.unique zero) pos.ne'

/-- **Two circles.** Let two geodesics lead from `Q` to `X`, the first one with the azimuth `A` to the west with a
change of the longitude below `π`, and the second one with the azimuth `a` to the east with the rest of a
revolution. If `X` lies before the first conjugate point of the second geodesic, the sum of the curvatures of
the circles around `Q` at `X` is not positive. -/
theorem two_circles_theorem (hb : b ^ 2 = 1 - e) (hb1 : 1 < b) (hb2 : b ≤ 2) (hβ : 0 < cos β)
    (ha : a ∈ Ioo 0 π) (hA : A ∈ Ioo 0 π) (h0 : 0 < swing e β A τ₁) (h1 : swing e β A τ₁ < π)
    (hsum : swing e β a τ₂ + swing e β A τ₁ = 2 * π) (hr12 : rise β a τ₂ = rise β A τ₁)
    (hJ : 0 < field e β a τ₂) :
    field' e β A τ₁ / field e β A τ₁ + field' e β a τ₂ / field e β a τ₂ ≤ 0 := by
  have he : e < 0 := by nlinarith
  have he1 : e < 1 := by linarith
  have he3 : -3 ≤ e := by nlinarith
  have hpi := pi_pos
  have k1 : π < swing e β a τ₂ := by linarith
  have k2 : swing e β a τ₂ < 2 * π := by linarith
  have hm : mate e β a τ₂ = (A, τ₁) := by
    unfold mate
    rw [show 2 * π - swing e β a τ₂ = swing e β A τ₁ by linarith, hr12]
    exact west_eq he hβ hA h0 h1.le
  have hP : Tendsto (fun x : ℝ => (x, τ₂)) (𝓝 a) (𝓝 (a, τ₂)) :=
    (continuous_id.prodMk continuous_const).tendsto a
  have cs := (continuousAt_swing (e := e) (β := β) (p := (a, τ₂)) he1 hβ ha).tendsto.comp hP
  have ev1 : ∀ᶠ x in 𝓝 a, π < swing e β x τ₂ := cs.eventually (lt_mem_nhds k1)
  have ev2 : ∀ᶠ x in 𝓝 a, swing e β x τ₂ < 2 * π := cs.eventually (gt_mem_nhds k2)
  have cf := ((continuous_field_pair (β := β) he1).tendsto (a, τ₂)).comp hP
  have cf' := ((continuous_field'_pair (β := β) he1).tendsto (a, τ₂)).comp hP
  have ev3 : ∀ᶠ x in 𝓝 a, 0 < field e β x τ₂ := cf.eventually (lt_mem_nhds hJ)
  have ev4 : ∀ᶠ x in 𝓝 a, x ∈ Ioo 0 π := Ioo_mem_nhds ha.1 ha.2
  have cm := mate_tendsto (P := fun x : ℝ => (x, τ₂)) (p₀ := (a, τ₂)) he hβ hP ha k1.le k2
    (ev1.mono fun x hx => hx.le)
  have cg := ((continuous_field_pair (β := β) he1).tendsto _).comp cm
  have cg' := ((continuous_field'_pair (β := β) he1).tendsto _).comp cm
  have lim := (cg'.mul cf).add (cg.mul cf')
  have key := le_of_tendsto_of_frequently lim
    (((frequently_dip_ne he he3 hβ ha).and_eventually (ev1.and (ev2.and (ev3.and ev4)))).mono
      fun x ⟨x0, x1, x2, x3, x4⟩ => by
        obtain ⟨m1, m2, m3⟩ := mate_spec he hβ x4 x1.le x2
        exact two_circles_of_dip_ne hb hb1 hb2 hβ x4 m1 (by rw [m2]; linarith) (by rw [m2]; linarith)
          (by rw [m2]; ring) m3.symm x3 x0)
  simp only [hm] at key
  have hSA := clairaut_pos hβ hA
  have t1 : 0 < τ₁ := by
    rw [← (strictMono_swing (e := e) he1 hSA).lt_iff_lt, swing_zero]; exact h0
  have j1 := field_pos_of_swing he hSA t1 h1.le
  rw [div_add_div _ _ j1.ne' hJ.ne']
  exact div_nonpos_of_nonpos_of_nonneg key (mul_pos j1 hJ).le

end Crossings
