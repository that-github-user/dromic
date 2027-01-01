import Crossings.Turning

/-!
# The excess of the way to the meeting point

A ray to the east and the shortest path to the west meet in a point. This file computes how both lengths
together exceed the lengths up to the cut points, and it shows with the lemma of the two circles that this
excess does not grow with the azimuth of the ray to the east.
-/

open Real Set Filter Topology

namespace Crossings

/-! ### Algebra -/

lemma first_variation_algebra {S₁ q₁ S₂ q₂ w h₁ h₂ s₁ s₂ a' t' D J₁ J₂ : ℝ} (hD2 : D = S₂ ^ 2 + q₂ ^ 2)
    (hD1 : D = S₁ ^ 2 + q₁ ^ 2) (hD : D ≠ 0) (hS : S₁ + S₂ ≠ 0) (hJ : J₁ ≠ 0)
    (hJ1 : J₁ = w * s₁ + q₁ * h₁) (hJ2 : J₂ = w * s₂ + q₂ * h₂) :
    w * t' + S₂ * h₂ * a' + (w * (((h₁ + w * q₁ * s₁ / D) * (q₂ * t' - s₂ * S₂ * a') -
      -(s₁ * S₁) * -((h₂ + w * q₂ * s₂ / D) * a' + S₂ * w / D * t')) / J₁) +
      S₁ * h₁ * ((q₁ * -((h₂ + w * q₂ * s₂ / D) * a' + S₂ * w / D * t') -
        S₁ * w / D * (q₂ * t' - s₂ * S₂ * a')) / J₁)) =
    -(q₁ + q₂) / (S₁ + S₂) * (J₂ * a' + J₁ * ((q₁ * -((h₂ + w * q₂ * s₂ / D) * a' + S₂ * w / D * t') -
        S₁ * w / D * (q₂ * t' - s₂ * S₂ * a')) / J₁)) := by
  field_simp
  rw [hJ1, hJ2]
  linear_combination (-S₁*w*S₂*h₁*s₂*a' + S₁*w*q₂*h₁*t' + w^2*S₂*s₁*t' + w^2*q₂*s₁*s₂*a' + w*D*h₂*s₁*a' +
    w*q₁*S₂*h₁*t' + w*q₁*q₂*h₁*s₂*a' - w*S₂^2*h₁*s₂*a' + w*S₂*q₂*h₁*t' + D*q₁*h₁*h₂*a') * hD1 +
    ((w*s₁ + q₁*h₁)*(S₁*w*t' + w*q₁*s₂*a' - D*h₂*a')) * hD2

lemma west_rate_algebra {S₁ q₁ S₂ q₂ w z h₁ s₁ c₁ D J₁ J₁' : ℝ} (hD2 : D = S₂ ^ 2 + q₂ ^ 2)
    (hD1 : D = S₁ ^ 2 + q₁ ^ 2) (hD : D ≠ 0) (hS : S₁ + S₂ ≠ 0) (hJ : J₁ ≠ 0) (hw : w ≠ 0)
    (hJ1 : J₁ = w * s₁ + q₁ * h₁) (hJ1' : J₁' = c₁ - z * h₁ / w) :
    ((-(-(z * (((h₁ + w * q₁ * s₁ / D) * q₂ - -(s₁ * S₁) * -(S₂ * w / D)) / J₁)) - c₁ * S₁ *
        ((q₁ * -(S₂ * w / D) - S₁ * w / D * q₂) / J₁) + -z)) * (S₁ + S₂) -
      -(q₁ + q₂) * ((z * s₁ + q₁ * c₁) * ((q₁ * -(S₂ * w / D) - S₁ * w / D * q₂) / J₁))) / (S₁ + S₂) ^ 2 =
    w * J₁' / J₁ * (-(q₁ + q₂) / (S₁ + S₂)) := by
  rw [hJ1']
  field_simp
  rw [hJ1]
  linear_combination (w*(S₁*c₁*q₂ + c₁*q₁*S₂ + c₁*S₂*q₂ + z*S₂*s₁)) * hD1 +
    (S₁*w*(c₁*q₁ + z*s₁)) * hD2

/-! ### The angle at the meeting point -/

section gain

variable {e b β a τ : ℝ}

/-- The tangent of half of the angle between both geodesics at the meeting point. -/
noncomputable def meet (e β a τ : ℝ) : ℝ :=
  -(rise' β (mate e β a τ).1 (mate e β a τ).2 + rise' β a τ) /
    (clairaut β (mate e β a τ).1 + clairaut β a)

/-- The length up to the cut point. -/
noncomputable def cut (e β α : ℝ) : ℝ := reach e β α (arcOn e β α π)

/-- The derivative of `cut`. -/
noncomputable def cut' (e β α : ℝ) : ℝ := fall β α (arcOn e β α π) * field e β α (arcOn e β α π)

lemma hasDerivAt_cut (he : e ≤ 0) (hβ : 0 < cos β) (h0 : a ∈ Ioo 0 π) :
    HasDerivAt (cut e β) (cut' e β a) a := hasDerivAt_reach_on he hβ h0 π

/-- The excess of the way to the meeting point. -/
noncomputable def gain (e β a τ : ℝ) : ℝ := reach e β a τ +
  reach e β (mate e β a τ).1 (mate e β a τ).2 - cut e β (mate e β a τ).1 - cut e β a

/-- **The first variation.** -/
lemma hasDerivAt_gain (he : e < 0) (hβ : 0 < cos β) {a t : ℝ → ℝ} {a' t' u : ℝ} (ha : HasDerivAt a a' u)
    (ht : HasDerivAt t t' u) (h0 : a u ∈ Ioo 0 π) (h1 : π < swing e β (a u) (t u))
    (h2 : swing e β (a u) (t u) < 2 * π) {A' : ℝ}
    (hA : HasDerivAt (fun u => (mate e β (a u) (t u)).1) A' u) :
    HasDerivAt (fun u => gain e β (a u) (t u))
      ((field e β (a u) (t u) * meet e β (a u) (t u) - cut' e β (a u)) * a' +
        (field e β (mate e β (a u) (t u)).1 (mate e β (a u) (t u)).2 * meet e β (a u) (t u) -
          cut' e β (mate e β (a u) (t u)).1) * A') u := by
  have he1 : e < 1 := by linarith
  obtain ⟨d1, d2⟩ := hasDerivAt_mate he hβ ha ht h0 h1 h2
  obtain ⟨k1, k2, k3⟩ := mate_spec he hβ h0 h1.le h2
  have hm := mate_mem he hβ h0 h1.le h2
  obtain ⟨_, hJ⟩ := field_pos_of_near he hβ hm
  have hS := clairaut_pos hβ h0
  have hSA := clairaut_pos hβ k1
  have hd := rad_pos (τ := t u) hS
  have r1 := rad_eq (β := β) (α := a u) (τ := t u)
  have r2 := rad_eq (β := β) (α := (mate e β (a u) (t u)).1) (τ := (mate e β (a u) (t u)).2)
  rw [rad_of_rise k3] at r2
  have e1 := hA.unique d1
  have g := (((hasDerivAt_reach (β := β) he1 ha ht).fun_add (hasDerivAt_reach (β := β) he1 d1 d2)).fun_sub
    ((hasDerivAt_cut he.le hβ k1).comp u d1)).fun_sub ((hasDerivAt_cut he.le hβ h0).comp u ha)
  refine g.congr_deriv ?_
  rw [e1]
  have key := first_variation_algebra (w := vel e β (a u) (t u))
    (h₁ := shear e β (mate e β (a u) (t u)).1 (mate e β (a u) (t u)).2) (h₂ := shear e β (a u) (t u))
    (s₁ := sin (mate e β (a u) (t u)).2) (s₂ := sin (t u)) (a' := a') (t' := t')
    (J₂ := field e β (a u) (t u)) r1 r2 hd.ne'
    (by positivity) hJ.ne' (by unfold field; rw [vel_of_rise k3]) rfl
  unfold meet
  unfold tilt pace
  rw [vel_of_rise k3, rad_of_rise k3]
  linear_combination key

/-- The angle at the meeting point changes with the curvature of the circle that belongs to the shortest
path. -/
lemma hasDerivAt_meet (he : e < 0) (hβ : 0 < cos β) (h0 : a ∈ Ioo 0 π) (h1 : π < swing e β a τ)
    (h2 : swing e β a τ < 2 * π) :
    HasDerivAt (meet e β a) (vel e β a τ * field' e β (mate e β a τ).1 (mate e β a τ).2 /
      field e β (mate e β a τ).1 (mate e β a τ).2 * meet e β a τ) τ := by
  have he1 : e < 1 := by linarith
  obtain ⟨d1, d2⟩ := hasDerivAt_mate (a := fun _ => a) (t := fun t => t) (u := τ) he hβ (hasDerivAt_const τ a)
    (hasDerivAt_id' τ) h0 h1 h2
  obtain ⟨k1, k2, k3⟩ := mate_spec he hβ h0 h1.le h2
  have hm := mate_mem he hβ h0 h1.le h2
  obtain ⟨_, hJ⟩ := field_pos_of_near he hβ hm
  have hS := clairaut_pos hβ h0
  have hSA := clairaut_pos hβ k1
  have hd := rad_pos (τ := τ) hS
  have hv := vel_pos (β := β) (α := a) (τ := τ) he1
  have r1 := rad_eq (β := β) (α := a) (τ := τ)
  have r2 := rad_eq (β := β) (α := (mate e β a τ).1) (τ := (mate e β a τ).2)
  rw [rad_of_rise k3] at r2
  simp only [mul_zero, mul_one, zero_add, sub_zero] at d1 d2
  have c1 : HasDerivAt (fun u => clairaut β (mate e β a u).1) (cos β * (cos (mate e β a τ).1 * _)) τ :=
    d1.sin.const_mul _
  refine ((((hasDerivAt_rise' (β := β) d1 d2).fun_add (hasDerivAt_rise'_arc (β := β) (α := a) τ)).fun_neg).fun_div
    (c1.add_const (clairaut β a)) (by positivity)).congr_deriv ?_
  have hcos : cos β * cos (mate e β a τ).1 = rise β a τ * sin (mate e β a τ).2 +
      rise' β (mate e β a τ).1 (mate e β a τ).2 * cos (mate e β a τ).2 := by
    rw [← k3]; unfold rise rise'
    linear_combination (-(cos (mate e β a τ).1 * cos β)) * sin_sq_add_cos_sq (mate e β a τ).2
  have key := west_rate_algebra (w := vel e β a τ) (z := rise β a τ)
    (h₁ := shear e β (mate e β a τ).1 (mate e β a τ).2) (s₁ := sin (mate e β a τ).2)
    (c₁ := cos (mate e β a τ).2) (J₁' := field' e β (mate e β a τ).1 (mate e β a τ).2) r1 r2 hd.ne'
    (by positivity) hJ.ne' hv.ne' (by unfold field; rw [vel_of_rise k3])
    (by unfold field'; rw [vel_of_rise k3, k3])
  unfold meet
  rw [← key, ← hcos]
  unfold tilt pace
  rw [vel_of_rise k3, rad_of_rise k3, k3]
  ring

end gain

/-! ### Along the ray to the east -/

/-- A solution of a linear equation that is positive in the beginning stays positive. -/
lemma pos_of_linear {F k : ℝ → ℝ} {u v : ℝ} (huv : u ≤ v) (hc : ContinuousOn F (Icc u v))
    (hk : ContinuousOn k (Icc u v)) (hd : ∀ x ∈ Ioo u v, HasDerivAt F (k x * F x) x) (h0 : 0 < F u) :
    0 < F v := by
  obtain ⟨K, hK⟩ := isCompact_Icc.exists_bound_of_continuousOn hk
  have K0 : 0 ≤ K := (norm_nonneg _).trans (hK u (left_mem_Icc.2 huv))
  have key := nonneg_of_barrier (M := K) (F := fun x => F x - F u * exp (-K * (x - u)))
    (F' := fun x => k x * F x + K * (F u * exp (-K * (x - u)))) huv (hc.sub (by fun_prop))
    (fun x hx => ((hd x hx).fun_sub (((((hasDerivAt_id' x).sub_const u).const_mul (-K)).exp).const_mul
      (F u))).congr_deriv (by ring)) (by simp) fun x hx hneg => ?_
  · have h1 : 0 < F u * exp (-K * (v - u)) := mul_pos h0 (exp_pos _)
    linarith
  · have h1 := abs_le.1 (hK x ⟨hx.1.le, hx.2.le⟩)
    have y0 : 0 < F u * exp (-K * (x - u)) := mul_pos h0 (exp_pos _)
    generalize F u * exp (-K * (x - u)) = y at *
    rcases le_total 0 (F x) with h2 | h2
    · nlinarith [mul_le_mul_of_nonneg_right h1.1 h2, mul_nonneg K0 (by linarith : 0 ≤ y - F x)]
    · nlinarith [mul_le_mul_of_nonpos_right h1.2 h2, mul_nonneg K0 y0.le]

/-- A function with a derivative that is not positive falls. -/
lemma le_of_deriv_nonpos {F F' : ℝ → ℝ} {u v : ℝ} (huv : u ≤ v) (hc : ContinuousOn F (Icc u v))
    (hd : ∀ x ∈ Ioo u v, HasDerivAt F (F' x) x) (h0 : ∀ x ∈ Ioo u v, F' x ≤ 0) : F v ≤ F u := by
  have hm : AntitoneOn F (Icc u v) := by
    refine antitoneOn_of_deriv_nonpos (convex_Icc u v) hc (fun t ht => ?_) fun t ht => ?_ <;>
      rw [interior_Icc] at ht
    · exact (hd t ht).differentiableAt.differentiableWithinAt
    · rw [(hd t ht).deriv]; exact h0 t ht
  exact hm (left_mem_Icc.2 huv) (right_mem_Icc.2 huv) huv

section along

variable {e b β a τ τZ : ℝ}

lemma continuous_field'_pair (he : e < 1) : Continuous fun p : ℝ × ℝ => field' e β p.1 p.2 := by
  unfold field'
  exact (continuous_cos.comp continuous_snd).sub ((continuous_rise.mul (continuous_shear he)).div
    continuous_vel fun _ => (vel_pos he).ne')

variable (he : e < 0) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π) (hZ : swing e β a τZ = π) (hτ : τZ ≤ τ)
  (h2 : swing e β a τ < 2 * π)

include he hβ ha hZ h2

/-- The longitudes on the way. -/
lemma way_mem {t : ℝ} (ht : t ∈ Icc τZ τ) : π ≤ swing e β a t ∧ swing e β a t < 2 * π := by
  have mono := strictMono_swing (e := e) (β := β) (α := a) (by linarith) (clairaut_pos hβ ha)
  exact ⟨by rw [← hZ]; exact mono.monotone ht.1, (mono.monotone ht.2).trans_lt h2⟩

lemma way_mem' {t : ℝ} (ht : t ∈ Ioo τZ τ) : π < swing e β a t ∧ swing e β a t < 2 * π := by
  have mono := strictMono_swing (e := e) (β := β) (α := a) (by linarith) (clairaut_pos hβ ha)
  exact ⟨by rw [← hZ]; exact mono ht.1, (mono ht.2).trans h2⟩

lemma continuousOn_mate : ContinuousOn (fun t => mate e β a t) (Icc τZ τ) := fun t ht => by
  obtain ⟨k1, k2⟩ := way_mem he hβ ha hZ h2 ht
  refine mate_tendsto (P := fun t => (a, t)) (p₀ := (a, t)) he hβ
    ((continuous_const.prodMk continuous_id).continuousAt.mono_left nhdsWithin_le_nhds) ha k1 k2 ?_
  filter_upwards [self_mem_nhdsWithin] with y hy using (way_mem he hβ ha hZ h2 hy).1

lemma continuousOn_meet : ContinuousOn (meet e β a) (Icc τZ τ) := by
  have h1 := continuousOn_mate he hβ ha hZ h2
  have c1 := (continuous_rise'' (β := β)).comp_continuousOn h1
  have c2 := (continuous_clairaut (β := β)).comp_continuousOn h1
  have c3 : Continuous (rise' β a) := by unfold rise'; fun_prop
  refine ((c1.add c3.continuousOn).neg).div (c2.add continuousOn_const) fun t ht => ?_
  obtain ⟨k1, k2⟩ := way_mem he hβ ha hZ h2 ht
  exact (add_pos (clairaut_pos hβ (mate_spec he hβ ha k1 k2).1) (clairaut_pos hβ ha)).ne'

include hτ

/-- The angle at the meeting point stays positive. -/
lemma meet_pos (hZ' : 0 < fall β a τZ) : 0 < meet e β a τ := by
  have he1 : e < 1 := by linarith
  have h1 := continuousOn_mate he hβ ha hZ h2
  refine pos_of_linear (k := fun t => vel e β a t * field' e β (mate e β a t).1 (mate e β a t).2 /
    field e β (mate e β a t).1 (mate e β a t).2) hτ (continuousOn_meet he hβ ha hZ h2)
    (((continuous_vel' a).continuousOn.mul ((continuous_field'_pair he1).comp_continuousOn h1)).div
      ((continuous_field_pair he1).comp_continuousOn h1) fun t ht => ?_) (fun t ht => ?_) ?_
  · obtain ⟨k1, k2⟩ := way_mem he hβ ha hZ h2 ht
    exact (field_pos_of_near he hβ (mate_mem he hβ ha k1 k2)).2.ne'
  · obtain ⟨k1, k2⟩ := way_mem' he hβ ha hZ h2 ht
    exact hasDerivAt_meet he hβ ha k1 k2
  · unfold meet
    rw [mate_start he hβ ha hZ]
    have hS := clairaut_pos hβ ha
    have : -(rise' β a τZ + rise' β a τZ) / (clairaut β a + clairaut β a) = fall β a τZ := by
      unfold fall; field_simp
    simp only [this]; exact hZ'

omit h2 hτ hZ in
/-- The azimuth of the shortest path grows. -/
lemma mate_rate {t : ℝ} (k1 : π < swing e β a t) (k2 : swing e β a t < 2 * π) (hp : 0 < meet e β a t) :
    ∃ A' > 0, HasDerivAt (fun t => (mate e β a t).1) A' t := by
  have he1 : e < 1 := by linarith
  obtain ⟨d1, _⟩ := hasDerivAt_mate (a := fun _ => a) (t := fun t => t) (u := t) he hβ
    (hasDerivAt_const t a) (hasDerivAt_id' t) ha k1 k2
  obtain ⟨m1, m2, m3⟩ := mate_spec he hβ ha k1.le k2
  obtain ⟨_, hJ⟩ := field_pos_of_near he hβ (mate_mem he hβ ha k1.le k2)
  have hS := clairaut_pos hβ ha
  have hSA := clairaut_pos hβ m1
  have hd := rad_pos (τ := t) hS
  have hv := vel_pos (β := β) (α := a) (τ := t) he1
  have r1 := rad_eq (β := β) (α := a) (τ := t)
  have r2 := rad_eq (β := β) (α := (mate e β a t).1) (τ := (mate e β a t).2)
  rw [rad_of_rise m3] at r2
  refine ⟨_, ?_, d1⟩
  simp only [mul_zero, mul_one, zero_add, sub_zero]
  refine div_pos ?_ hJ
  unfold pace
  rw [vel_of_rise m3, rad_of_rise m3]
  unfold meet at hp
  have hq : rise' β (mate e β a t).1 (mate e β a t).2 + rise' β a t < 0 := by
    have := (div_pos_iff_of_pos_right (add_pos hSA hS)).1 hp
    linarith
  generalize rise' β (mate e β a t).1 (mate e β a t).2 = q₁ at *
  generalize rise' β a t = q₂ at *
  generalize clairaut β (mate e β a t).1 = S₁ at *
  generalize clairaut β a = S₂ at *
  generalize rad β a t = D at *
  generalize vel e β a t = w at *
  have h3 : 0 < D + S₁ * S₂ - q₁ * q₂ := by
    nlinarith [sq_nonneg (q₁ - q₂), mul_pos hSA hS, pow_pos hS 2, pow_pos hSA 2]
  have h4 : (S₂ * q₁ + S₁ * q₂) * (S₁ + S₂) = (q₁ + q₂) * (D + S₁ * S₂ - q₁ * q₂) := by
    linear_combination (-q₁) * r1 + (-q₂) * r2
  have h5 : S₂ * q₁ + S₁ * q₂ < 0 := by
    have : (S₂ * q₁ + S₁ * q₂) * (S₁ + S₂) < 0 := by rw [h4]; exact mul_neg_of_neg_of_pos hq h3
    by_contra hcon
    push Not at hcon
    exact absurd this (not_lt.2 (mul_nonneg hcon (add_pos hSA hS).le))
  have h6 : q₁ * -(S₂ * w / D) - S₁ * w / D * q₂ = -(S₂ * q₁ + S₁ * q₂) * (w / D) := by ring
  rw [h6]
  exact mul_pos (by linarith) (div_pos hv hd)

omit hτ in
lemma mate_strictMono (hZ' : 0 < fall β a τZ) :
    StrictMonoOn (fun t => (mate e β a t).1) (Icc τZ τ) := by
  refine strictMonoOn_of_deriv_pos (convex_Icc _ _)
    (continuous_fst.comp_continuousOn (continuousOn_mate he hβ ha hZ h2)) fun t ht => ?_
  rw [interior_Icc] at ht
  obtain ⟨k1, k2⟩ := way_mem' he hβ ha hZ h2 ht
  obtain ⟨A', h1, h3⟩ := mate_rate he hβ ha k1 k2 (meet_pos he hβ ha hZ ht.1.le k2 hZ')
  rw [h3.deriv]; exact h1

lemma le_mate (hZ' : 0 < fall β a τZ) : a ≤ (mate e β a τ).1 := by
  have h1 := (mate_strictMono he hβ ha hZ h2 hZ').monotoneOn (left_mem_Icc.2 hτ) (right_mem_Icc.2 hτ) hτ
  simp only [mate_start he hβ ha hZ] at h1
  exact h1

lemma lt_mate (hτ' : τZ < τ) (hZ' : 0 < fall β a τZ) : a < (mate e β a τ).1 := by
  have h1 := mate_strictMono he hβ ha hZ h2 hZ' (left_mem_Icc.2 hτ) (right_mem_Icc.2 hτ) hτ'
  simp only [mate_start he hβ ha hZ] at h1
  exact h1

/-- **The product of the distance between neighboring geodesics and of the tangent does not grow** along the
ray to the east, by the lemma of the two circles. -/
theorem field_mul_meet_le (hb : b ^ 2 = 1 - e) (hb1 : 1 < b) (hb2 : b ≤ 2) (hZ' : 0 < fall β a τZ)
    (hJ : ∀ t ∈ Ioc 0 τ, 0 < field e β a t) :
    field e β a τ * meet e β a τ ≤ field e β a τZ * fall β a τZ := by
  have he1 : e < 1 := by linarith
  have hS := clairaut_pos hβ ha
  have mono := strictMono_swing (e := e) (β := β) (α := a) he1 hS
  have tZ : 0 < τZ := by rw [← mono.lt_iff_lt, swing_zero, hZ]; exact pi_pos
  have m0 : meet e β a τZ = fall β a τZ := by
    unfold meet
    rw [mate_start he hβ ha hZ]
    unfold fall; field_simp
  rw [← m0]
  refine le_of_deriv_nonpos (F := fun t => field e β a t * meet e β a t)
    (F' := fun t => vel e β a t * field' e β a t * meet e β a t + field e β a t *
      (vel e β a t * field' e β (mate e β a t).1 (mate e β a t).2 /
        field e β (mate e β a t).1 (mate e β a t).2 * meet e β a t)) hτ
    ((continuous_field he1).continuousOn.mul (continuousOn_meet he hβ ha hZ h2)) (fun t ht => ?_)
    fun t ht => ?_
  · obtain ⟨k1, k2⟩ := way_mem' he hβ ha hZ h2 ht
    exact (hasDerivAt_field (β := β) (α := a) he1 t).fun_mul (hasDerivAt_meet he hβ ha k1 k2)
  · obtain ⟨k1, k2⟩ := way_mem' he hβ ha hZ h2 ht
    obtain ⟨m1, m2, m3⟩ := mate_spec he hβ ha k1.le k2
    obtain ⟨_, hJ1⟩ := field_pos_of_near he hβ (mate_mem he hβ ha k1.le k2)
    have hp := meet_pos he hβ ha hZ ht.1.le k2 hZ'
    have hSA := clairaut_pos hβ m1
    have hq : rise' β (mate e β a t).1 (mate e β a t).2 + rise' β a t < 0 := by
      have h3 := hp
      unfold meet at h3
      have := (div_pos_iff_of_pos_right (add_pos hSA hS)).1 h3
      linarith
    have hr : rise' β a τZ < 0 := by
      unfold fall at hZ'
      have := (div_pos_iff_of_pos_right hS).1 hZ'
      linarith
    have key := two_circles (e := e) (τ₁ := (mate e β a t).2) (τ₂ := t) hb hb1 hb2 hβ ha m1
      (le_mate he hβ ha hZ ht.1.le k2 hZ') (by rw [m2]; linarith) (by rw [m2]; linarith)
      (by rw [m2]; ring) m3.symm (fun y hy => hJ y ⟨hy.1, hy.2.trans ht.2.le⟩) hZ hr hq
    have hv := vel_pos (β := β) (α := a) (τ := t) he1
    have e1 : vel e β a t * field' e β a t * meet e β a t + field e β a t *
        (vel e β a t * field' e β (mate e β a t).1 (mate e β a t).2 /
          field e β (mate e β a t).1 (mate e β a t).2 * meet e β a t) =
        vel e β a t * meet e β a t / field e β (mate e β a t).1 (mate e β a t).2 *
          (field' e β (mate e β a t).1 (mate e β a t).2 * field e β a t +
            field e β (mate e β a t).1 (mate e β a t).2 * field' e β a t) := by
      field_simp; ring
    rw [e1]
    exact mul_nonpos_of_nonneg_of_nonpos (by positivity) key

end along

end Crossings
