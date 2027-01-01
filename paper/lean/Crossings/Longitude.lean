import Crossings.Frame

/-!
# The longitude along a ray

This file is about one geodesic from a point `Q` that is not a pole. It describes the change of the
longitude from `Q` on, and it compares the distance between neighboring geodesics with the distance on
two spheres. The results hold for prolate ellipsoids whose axis is at most twice as long as the diameter
of the equator.
-/

open Real Set Filter Topology intervalIntegral

namespace Crossings

/-! ### A function that cannot become negative -/

/-- A function that starts with a value that is not negative does not become negative, if it is never
below zero and falls there faster than an exponential function. -/
lemma nonneg_of_barrier {F F' : ℝ → ℝ} {u v M : ℝ} (huv : u ≤ v) (hc : ContinuousOn F (Icc u v))
    (hd : ∀ x ∈ Ioo u v, HasDerivAt F (F' x) x) (h0 : 0 ≤ F u)
    (h : ∀ x ∈ Ioo u v, F x < 0 → M * F x ≤ F' x) : 0 ≤ F v := by
  by_contra hcon
  push Not at hcon
  have hA : IsClosed (Icc u v ∩ F ⁻¹' Ici 0) := hc.preimage_isClosed_of_isClosed isClosed_Icc isClosed_Ici
  have hK : IsCompact (Icc u v ∩ F ⁻¹' Ici 0) := isCompact_Icc.of_isClosed_subset hA inter_subset_left
  have hne : (Icc u v ∩ F ⁻¹' Ici 0).Nonempty := ⟨u, left_mem_Icc.2 huv, h0⟩
  set x₀ := sSup (Icc u v ∩ F ⁻¹' Ici 0)
  obtain ⟨m1, m2⟩ : x₀ ∈ Icc u v ∩ F ⁻¹' Ici 0 := hK.sSup_mem hne
  have m2' : 0 ≤ F x₀ := m2
  have hlt : x₀ < v := lt_of_le_of_ne m1.2 fun h1 => by rw [h1] at m2'; linarith
  have neg : ∀ x ∈ Ioc x₀ v, F x < 0 := fun x hx => by
    by_contra h1
    exact absurd (le_csSup hK.bddAbove ⟨⟨m1.1.trans hx.1.le, hx.2⟩, not_lt.1 h1⟩) (not_le.2 hx.1)
  have hm : MonotoneOn (fun x => F x * exp (-M * x)) (Icc x₀ v) := by
    have d : ∀ x ∈ Ioo x₀ v, HasDerivAt (fun x => F x * exp (-M * x))
        ((F' x - M * F x) * exp (-M * x)) x := fun x hx =>
      ((hd x ⟨m1.1.trans_lt hx.1, hx.2⟩).fun_mul
        (((hasDerivAt_id' x).const_mul (-M)).exp)).congr_deriv (by ring)
    refine monotoneOn_of_deriv_nonneg (convex_Icc _ _)
      ((hc.mono (Icc_subset_Icc m1.1 le_rfl)).mul (by fun_prop)) (fun x hx => ?_) fun x hx => ?_
    · rw [interior_Icc] at hx
      exact (d x hx).differentiableAt.differentiableWithinAt
    · rw [interior_Icc] at hx
      rw [(d x hx).deriv]
      have := h x ⟨m1.1.trans_lt hx.1, hx.2⟩ (neg x ⟨hx.1, hx.2.le⟩)
      exact mul_nonneg (by linarith) (exp_pos _).le
  have h1 := hm (left_mem_Icc.2 hlt.le) (right_mem_Icc.2 hlt.le) hlt.le
  have h2 : F v * exp (-M * v) < 0 := mul_neg_of_neg_of_pos hcon (exp_pos _)
  have h3 : 0 ≤ F x₀ * exp (-M * x₀) := mul_nonneg m2' (exp_pos _).le
  simp only at h1
  linarith

/-- A function that is positive in the beginning stays positive, if it cannot have a first zero. -/
lemma pos_of_no_zero {F : ℝ → ℝ} {v : ℝ} (hc : Continuous F) (h0 : ∀ᶠ x in 𝓝[>] 0, 0 < F x)
    (h : ∀ x ∈ Ioc 0 v, (∀ y ∈ Ioo 0 x, 0 < F y) → F x ≠ 0) : ∀ x ∈ Ioc 0 v, 0 < F x := by
  by_contra hcon
  push Not at hcon
  obtain ⟨z, hz, hz0⟩ := hcon
  obtain ⟨δ, hδ, hpos⟩ : ∃ δ > 0, ∀ x ∈ Ioo 0 δ, 0 < F x := by
    obtain ⟨δ, hδ, h1⟩ := mem_nhdsGT_iff_exists_Ioo_subset.1 h0
    exact ⟨δ, hδ, fun x hx => h1 hx⟩
  have hK : IsCompact (Icc (min δ z / 2) z ∩ F ⁻¹' Iic 0) :=
    isCompact_Icc.inter_right (isClosed_Iic.preimage hc)
  have hm : 0 < min δ z := lt_min hδ hz.1
  have hne : (Icc (min δ z / 2) z ∩ F ⁻¹' Iic 0).Nonempty :=
    ⟨z, ⟨by linarith [min_le_right δ z], le_rfl⟩, hz0⟩
  set x₀ := sInf (Icc (min δ z / 2) z ∩ F ⁻¹' Iic 0)
  obtain ⟨m1, m2⟩ : x₀ ∈ Icc (min δ z / 2) z ∩ F ⁻¹' Iic 0 := hK.sInf_mem hne
  have m2' : F x₀ ≤ 0 := m2
  have hx0 : 0 < x₀ := by linarith [m1.1]
  have before : ∀ y ∈ Ioo 0 x₀, 0 < F y := fun y hy => by
    rcases lt_or_ge y (min δ z / 2) with h1 | h1
    · exact hpos y ⟨hy.1, h1.trans (by linarith [min_le_left δ z])⟩
    · by_contra h2
      exact absurd (csInf_le hK.bddBelow ⟨⟨h1, hy.2.le.trans m1.2⟩, not_lt.1 h2⟩) (not_le.2 hy.2)
  have at0 : 0 ≤ F x₀ := by
    refine ge_of_tendsto ((hc.tendsto x₀).mono_left (nhdsWithin_le_nhds (s := Iio x₀))) ?_
    filter_upwards [Ioo_mem_nhdsLT hx0] with y hy using (before y hy).le
  exact h x₀ ⟨hx0, m1.2.trans hz.2⟩ before (le_antisymm m2' at0)

/-! ### The change of the longitude -/

section longitude

variable {e β α τ : ℝ}

/-- The square of the distance from the axis. -/
noncomputable def rad (β α τ : ℝ) : ℝ := 1 - rise β α τ ^ 2

lemma rad_eq : rad β α τ = clairaut β α ^ 2 + rise' β α τ ^ 2 := by
  unfold rad; linarith [rise_sq (β := β) (α := α) (τ := τ)]

lemma rad_le_one : rad β α τ ≤ 1 := by unfold rad; nlinarith [sq_nonneg (rise β α τ)]

lemma sq_le_rad : clairaut β α ^ 2 ≤ rad β α τ := by
  rw [rad_eq]; nlinarith [sq_nonneg (rise' β α τ)]

lemma rad_pos (hS : 0 < clairaut β α) : 0 < rad β α τ := (pow_pos hS 2).trans_le sq_le_rad

lemma vel_sq' (he : e < 1) : vel e β α τ ^ 2 = 1 - e * rad β α τ := vel_sq he

lemma continuous_rad (α : ℝ) : Continuous (rad β α) :=
  continuous_const.sub ((continuous_rise_right α).pow 2)

/-- The change of the longitude on the way to the arc `τ`. -/
noncomputable def swing (e β α τ : ℝ) : ℝ :=
  ∫ t in (0 : ℝ)..τ, clairaut β α * vel e β α t / rad β α t

lemma continuous_swing_rate (hS : 0 < clairaut β α) :
    Continuous fun t => clairaut β α * vel e β α t / rad β α t :=
  (continuous_const.mul (continuous_vel' α)).div (continuous_rad α) fun _ => (rad_pos hS).ne'

lemma hasDerivAt_swing_arc (hS : 0 < clairaut β α) (τ : ℝ) :
    HasDerivAt (swing e β α) (clairaut β α * vel e β α τ / rad β α τ) τ :=
  (hasStrictDerivAt_integral (continuous_swing_rate hS) τ).hasDerivAt

lemma continuous_swing (hS : 0 < clairaut β α) : Continuous (swing e β α) :=
  continuous_iff_continuousAt.2 fun t => (hasDerivAt_swing_arc hS t).continuousAt

@[simp] lemma swing_zero : swing e β α 0 = 0 := by simp [swing]

lemma swing_rate_pos (he : e < 1) (hS : 0 < clairaut β α) :
    0 < clairaut β α * vel e β α τ / rad β α τ :=
  div_pos (mul_pos hS (vel_pos he)) (rad_pos hS)

lemma strictMono_swing (he : e < 1) (hS : 0 < clairaut β α) : StrictMono (swing e β α) :=
  strictMono_of_hasDerivAt_pos (hasDerivAt_swing_arc hS) fun _ => swing_rate_pos he hS

lemma le_swing_rate (he : e ≤ 0) (hS : 0 < clairaut β α) :
    clairaut β α ≤ clairaut β α * vel e β α τ / rad β α τ := by
  rw [le_div_iff₀ (rad_pos hS)]
  have h1 := one_le_vel (β := β) (α := α) he τ
  have h2 := rad_le_one (β := β) (α := α) (τ := τ)
  nlinarith

lemma mul_le_swing_sub (he : e ≤ 0) (hS : 0 < clairaut β α) {u v : ℝ} (h : u ≤ v) :
    clairaut β α * (v - u) ≤ swing e β α v - swing e β α u := by
  have := le_of_hasDerivAt_nonneg (F := fun t => swing e β α t - clairaut β α * t) h
    (fun t => (hasDerivAt_swing_arc hS t).sub ((hasDerivAt_id' t).const_mul _)) fun t _ => by
      linarith [le_swing_rate (e := e) (β := β) (α := α) (τ := t) he hS]
  linarith

lemma surjective_swing (he : e ≤ 0) (hS : 0 < clairaut β α) : Function.Surjective (swing e β α) := by
  refine (continuous_swing hS).surjective ?_ ?_
  · refine tendsto_atTop_mono' _ ?_ (tendsto_id.const_mul_atTop hS)
    filter_upwards [eventually_ge_atTop 0] with t ht
    have := mul_le_swing_sub (e := e) he hS ht
    rw [swing_zero] at this
    simpa using this
  · refine tendsto_atBot_mono' _ ?_ (tendsto_id.const_mul_atBot hS)
    filter_upwards [eventually_le_atBot 0] with t ht
    have := mul_le_swing_sub (e := e) he hS ht
    rw [swing_zero] at this
    simp only [id_eq]; linarith

/-! ### The change with the azimuth -/

/-- The azimuths between `0` and `π` as a function on the real line. -/
noncomputable def azim (u : ℝ) : ℝ := π / 2 + arctan u

lemma hasDerivAt_azim (u : ℝ) : HasDerivAt azim (1 / (1 + u ^ 2)) u :=
  (hasDerivAt_arctan u).const_add _

lemma azim_mem (u : ℝ) : azim u ∈ Ioo 0 π := by
  have h1 := neg_pi_div_two_lt_arctan u
  have h2 := arctan_lt_pi_div_two u
  unfold azim; constructor <;> linarith

lemma azim_tan (h : α ∈ Ioo 0 π) : azim (tan (α - π / 2)) = α := by
  unfold azim
  rw [arctan_tan (by linarith [h.1]) (by linarith [h.2])]; ring

lemma clairaut_pos (hβ : 0 < cos β) (h : α ∈ Ioo 0 π) : 0 < clairaut β α :=
  mul_pos hβ (sin_pos_of_pos_of_lt_pi h.1 h.2)

lemma hasDerivAt_rad {a s : ℝ → ℝ} {a' s' x : ℝ} (ha : HasDerivAt a a' x) (hs : HasDerivAt s s' x) :
    HasDerivAt (fun x => rad β (a x) (s x)) (-(2 * rise β (a x) (s x) *
      (rise' β (a x) (s x) * s' - sin (s x) * clairaut β (a x) * a'))) x := by
  refine (((hasDerivAt_rise (β := β) ha hs).fun_pow 2).const_sub 1).congr_deriv ?_
  push_cast; ring

lemma continuous_rad' : Continuous fun p : ℝ × ℝ => rad β p.1 p.2 :=
  continuous_const.sub (continuous_rise.pow 2)

lemma continuous_azim : Continuous azim :=
  continuous_iff_continuousAt.2 fun u => (hasDerivAt_azim u).continuousAt

/-- The change of the longitude with the azimuth and with the arc. -/
theorem hasDerivAt_swing (he : e < 1) (hβ : 0 < cos β) {a s : ℝ → ℝ} {a' s' x : ℝ}
    (ha : HasDerivAt a a' x) (hs : HasDerivAt s s' x) (h0 : a x ∈ Ioo 0 π) :
    HasDerivAt (fun x => swing e β (a x) (s x))
      ((shear e β (a x) (s x) +
          vel e β (a x) (s x) * rise' β (a x) (s x) * sin (s x) / rad β (a x) (s x)) * a' +
        clairaut β (a x) * vel e β (a x) (s x) / rad β (a x) (s x) * s') x := by
  have hS : ∀ u, 0 < clairaut β (azim u) := fun u => clairaut_pos hβ (azim_mem u)
  -- The rate of the integrand
  set R : ℝ → ℝ → ℝ := fun α t => cos β * cos α * vel e β α t / rad β α t -
    e * rise β α t * sin t * clairaut β α ^ 2 / (vel e β α t * rad β α t) -
      2 * clairaut β α ^ 2 * vel e β α t * rise β α t * sin t / rad β α t ^ 2 with hR
  have cR : Continuous fun p : ℝ × ℝ => R (azim p.1) p.2 := by
    have c1 : Continuous fun p : ℝ × ℝ => (azim p.1, p.2) :=
      (continuous_azim.comp continuous_fst).prodMk continuous_snd
    have v := (continuous_vel (e := e) (β := β)).comp c1
    have r := (continuous_rise (β := β)).comp c1
    have d := (continuous_rad' (β := β)).comp c1
    have k := (continuous_clairaut (β := β)).comp c1
    have s2 : Continuous fun p : ℝ × ℝ => sin p.2 := continuous_sin.comp continuous_snd
    have c2 : Continuous fun p : ℝ × ℝ => cos (azim p.1) :=
      continuous_cos.comp (continuous_azim.comp continuous_fst)
    have n1 : ∀ p : ℝ × ℝ, rad β (azim p.1) p.2 ≠ 0 := fun p => (rad_pos (hS _)).ne'
    have n2 : ∀ p : ℝ × ℝ, vel e β (azim p.1) p.2 ≠ 0 := fun p => (vel_pos he).ne'
    exact ((((continuous_const.mul c2).mul v).div d n1).sub
      ((((continuous_const.mul r).mul s2).mul (k.pow 2)).div (v.mul d) fun p => mul_ne_zero (n2 p) (n1 p))).sub
        (((((continuous_const.mul (k.pow 2)).mul v).mul r).mul s2).div (d.pow 2) fun p => pow_ne_zero 2 (n1 p))
  have c0 : Continuous fun p : ℝ × ℝ =>
      clairaut β (azim p.1) * vel e β (azim p.1) p.2 / rad β (azim p.1) p.2 := by
    have c1 : Continuous fun p : ℝ × ℝ => (azim p.1, p.2) :=
      (continuous_azim.comp continuous_fst).prodMk continuous_snd
    exact (((continuous_clairaut (β := β)).comp c1).mul ((continuous_vel (e := e) (β := β)).comp c1)).div
      ((continuous_rad' (β := β)).comp c1) fun p => (rad_pos (hS _)).ne'
  have d0 : ∀ u t, HasDerivAt (fun u => clairaut β (azim u) * vel e β (azim u) t / rad β (azim u) t)
      (R (azim u) t * (1 / (1 + u ^ 2))) u := by
    intro u t
    have h1 := hasDerivAt_azim u
    have hv := vel_pos (β := β) (α := azim u) (τ := t) he
    have hd := rad_pos (τ := t) (hS u)
    have k1 : HasDerivAt (fun u => clairaut β (azim u)) (cos β * (cos (azim u) * (1 / (1 + u ^ 2)))) u := by
      unfold clairaut; exact h1.sin.const_mul _
    refine ((k1.fun_mul (hasDerivAt_vel he h1 (hasDerivAt_const u t))).fun_div
      (hasDerivAt_rad h1 (hasDerivAt_const u t)) hd.ne').congr_deriv ?_
    simp only [hR]
    generalize 1 / (1 + u ^ 2) = k
    field_simp
    ring
  -- The curve in the new variable
  have hu : HasDerivAt (fun x => tan (a x - π / 2)) (1 / cos (a x - π / 2) ^ 2 * a') x := by
    have hc : cos (a x - π / 2) ≠ 0 := by
      rw [cos_sub_pi_div_two]; exact (sin_pos_of_pos_of_lt_pi h0.1 h0.2).ne'
    exact (hasDerivAt_tan hc).comp x (ha.sub_const _)
  have key := hasDerivAt_integral_moving
    (φ := fun u t => clairaut β (azim u) * vel e β (azim u) t / rad β (azim u) t)
    (φ' := fun u t => R (azim u) t * (1 / (1 + u ^ 2))) c0
    (cR.mul (continuous_const.div (by fun_prop) fun p => by positivity)) d0 hu hs
  have hev : ∀ᶠ y in 𝓝 x, a y ∈ Ioo 0 π := ha.continuousAt.eventually (isOpen_Ioo.mem_nhds h0)
  refine (key.congr_of_eventuallyEq ?_).congr_deriv ?_
  · filter_upwards [hev] with y hy
    simp only [swing, azim_tan hy]
  simp only [azim_tan h0]
  rw [intervalIntegral.integral_mul_const]
  -- The integral of the rate
  have hSx := clairaut_pos hβ h0
  have int : ∀ τ, ∫ t in (0 : ℝ)..τ, R (a x) t = shear e β (a x) τ +
      vel e β (a x) τ * rise' β (a x) τ * sin τ / rad β (a x) τ := by
    intro τ
    have cont : Continuous (R (a x)) := by
      have := cR.comp (continuous_const.prodMk continuous_id : Continuous fun t : ℝ => (tan (a x - π / 2), t))
      simpa only [Function.comp_def, azim_tan h0, id] using this
    have d : ∀ τ, HasDerivAt (fun τ => (∫ t in (0 : ℝ)..τ, R (a x) t) - (shear e β (a x) τ +
        vel e β (a x) τ * rise' β (a x) τ * sin τ / rad β (a x) τ)) 0 τ := by
      intro τ
      have hv := vel_pos (β := β) (α := a x) (τ := τ) he
      have hd := rad_pos (τ := τ) hSx
      have a1 := (hasStrictDerivAt_integral cont τ).hasDerivAt
      have a2 := hasDerivAt_shear (β := β) (α := a x) he τ
      have a3 := (((hasDerivAt_vel_arc (β := β) (α := a x) he τ).fun_mul
        (hasDerivAt_rise'_arc (β := β) (α := a x) τ)).fun_mul
        (hasDerivAt_sin τ)).fun_div (hasDerivAt_rad (β := β) (hasDerivAt_const τ (a x)) (hasDerivAt_id' τ))
          hd.ne'
      refine (a1.fun_sub (a2.fun_add a3)).congr_deriv ?_
      have hr := rad_eq (β := β) (α := a x) (τ := τ)
      have hd' : cos β * cos (a x) = rise β (a x) τ * sin τ + rise' β (a x) τ * cos τ := by
        unfold rise rise'
        linear_combination (-(cos (a x) * cos β)) * sin_sq_add_cos_sq τ
      simp only [hR]
      rw [hd']
      generalize vel e β (a x) τ = w at *
      generalize rise β (a x) τ = z at *
      generalize rise' β (a x) τ = q at *
      generalize clairaut β (a x) = S at *
      generalize rad β (a x) τ = D at *
      field_simp
      linear_combination (e * z * sin τ * D + 2 * w ^ 2 * z * sin τ) * hr
    have := is_const_of_deriv_eq_zero (fun τ => (d τ).differentiableAt) (fun τ => (d τ).deriv) τ 0
    simp only [integral_same, shear_zero, sin_zero, mul_zero, zero_div, add_zero, sub_zero] at this
    linarith
  rw [int]
  have hc : cos (a x - π / 2) ≠ 0 := by
    rw [cos_sub_pi_div_two]; exact (sin_pos_of_pos_of_lt_pi h0.1 h0.2).ne'
  have ht : 1 / (1 + tan (a x - π / 2) ^ 2) * (1 / cos (a x - π / 2) ^ 2) = 1 := by
    generalize a x - π / 2 = y at hc
    rw [tan_eq_sin_div_cos]
    have := sin_sq_add_cos_sq y
    have h5 : 1 + (sin y / cos y) ^ 2 ≠ 0 := by positivity
    field_simp
    linarith
  linear_combination ((shear e β (a x) (s x) + vel e β (a x) (s x) * rise' β (a x) (s x) *
    sin (s x) / rad β (a x) (s x)) * a') * ht

end longitude

end Crossings
