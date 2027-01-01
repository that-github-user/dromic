import Crossings.Longitude

/-!
# Two comparisons with a sphere

The distance between neighboring geodesics from a point, divided by the distance from the axis, is a
function of the longitude that satisfies an equation of Sturm's type. Its coefficient lies between `1 / 4`
and `1` as long as the axis is at most twice as long as the diameter of the equator.
-/

open Real Set Filter Topology

namespace Crossings

section sturm

variable {e β α τ : ℝ}

/-- The coefficient of the equation. -/
noncomputable def stiff (e β α τ : ℝ) : ℝ :=
  (1 - e) * rad β α τ / vel e β α τ ^ 4 + (rise β α τ / vel e β α τ) ^ 2

lemma stiff_eq (he : e < 1) :
    stiff e β α τ = (1 - 2 * e * rad β α τ + e * rad β α τ ^ 2) / vel e β α τ ^ 4 := by
  have hv := vel_pos (β := β) (α := α) (τ := τ) he
  have hq := vel_sq' (β := β) (α := α) (τ := τ) he
  have hr : rise β α τ ^ 2 = 1 - rad β α τ := by unfold rad; ring
  unfold stiff
  rw [div_pow, hr]
  field_simp
  rw [hq]; ring

lemma stiff_lt_one (he : e < 0) (hS : 0 < clairaut β α) : stiff e β α τ < 1 := by
  have he1 : e < 1 := by linarith
  have hv := vel_pos (β := β) (α := α) (τ := τ) he1
  have hq := vel_sq' (β := β) (α := α) (τ := τ) he1
  have hd := rad_pos (τ := τ) hS
  rw [stiff_eq he1, div_lt_one (by positivity), show vel e β α τ ^ 4 = (vel e β α τ ^ 2) ^ 2 by ring, hq]
  have : 0 < -e * (1 - e) * rad β α τ ^ 2 := by
    have : 0 < -e := by linarith
    have : 0 < 1 - e := by linarith
    positivity
  nlinarith

lemma le_stiff (he : e ≤ 0) (he3 : -3 ≤ e) (hS : 0 < clairaut β α) : 1 / 4 ≤ stiff e β α τ := by
  have he1 : e < 1 := by linarith
  have hv := vel_pos (β := β) (α := α) (τ := τ) he1
  have hq := vel_sq' (β := β) (α := α) (τ := τ) he1
  have hd := rad_pos (τ := τ) hS
  have hd1 := rad_le_one (β := β) (α := α) (τ := τ)
  rw [stiff_eq he1, le_div_iff₀ (by positivity), show vel e β α τ ^ 4 = (vel e β α τ ^ 2) ^ 2 by ring, hq]
  have h1 : 0 ≤ (3 + e) * (1 - e) * rad β α τ := by
    have : 0 ≤ 3 + e := by linarith
    have : 0 ≤ 1 - e := by linarith
    positivity
  have h2 : 0 ≤ -e * (4 - e) * (rad β α τ * (1 - rad β α τ)) := by
    have : 0 ≤ -e := by linarith
    have : 0 ≤ 4 - e := by linarith
    have : 0 ≤ 1 - rad β α τ := by linarith
    positivity
  nlinarith

lemma lt_stiff (he : e ≤ 0) (he3 : -3 ≤ e) (hS : 0 < clairaut β α) (h : rise β α τ ≠ 0) :
    1 / 4 < stiff e β α τ := by
  have he1 : e < 1 := by linarith
  have hv := vel_pos (β := β) (α := α) (τ := τ) he1
  have hq := vel_sq' (β := β) (α := α) (τ := τ) he1
  have hd := rad_pos (τ := τ) hS
  have hd1 : rad β α τ < 1 := by unfold rad; have : 0 < rise β α τ ^ 2 := by positivity
                                 linarith
  rw [stiff_eq he1, lt_div_iff₀ (by positivity), show vel e β α τ ^ 4 = (vel e β α τ ^ 2) ^ 2 by ring, hq]
  have h1 : 0 ≤ (3 + e) * (1 - e) * rad β α τ := by
    have : 0 ≤ 3 + e := by linarith
    have : 0 ≤ 1 - e := by linarith
    positivity
  have h2 : 0 ≤ -e * (4 - e) * (rad β α τ * (1 - rad β α τ)) := by
    have : 0 ≤ -e := by linarith
    have : 0 ≤ 4 - e := by linarith
    have : 0 ≤ 1 - rad β α τ := by linarith
    positivity
  nlinarith

/-- `J` is a solution of the Jacobi equation, and `J'` is its derivative with respect to the length. -/
structure IsJacobi (e β α : ℝ) (J J' : ℝ → ℝ) : Prop where
  deriv : ∀ τ, HasDerivAt J (vel e β α τ * J' τ) τ
  deriv' : ∀ τ, HasDerivAt J' (-((1 - e) / vel e β α τ ^ 3 * J τ)) τ

lemma isJacobi_field (he : e < 1) : IsJacobi e β α (field e β α) (field' e β α) :=
  ⟨hasDerivAt_field he, hasDerivAt_field' he⟩

/-- The rotation about the axis moves a geodesic by this solution. -/
lemma isJacobi_rise' (he : e < 1) :
    IsJacobi e β α (fun τ => -rise' β α τ) (fun τ => rise β α τ / vel e β α τ) := by
  refine ⟨fun τ => ?_, fun τ => ?_⟩ <;> have hv := vel_pos (β := β) (α := α) (τ := τ) he
  · refine (hasDerivAt_rise'_arc τ).fun_neg.congr_deriv ?_
    field_simp
  · refine ((hasDerivAt_rise_arc τ).fun_div (hasDerivAt_vel_arc he τ) hv.ne').congr_deriv ?_
    have hq := vel_sq (β := β) (α := α) (τ := τ) he
    field_simp
    linear_combination (rise' β α τ) * hq

/-- The Wronskian of `J / √D` and of the sine of `k` times the longitude, which counts from `l`. -/
noncomputable def wron (e β α : ℝ) (J J' : ℝ → ℝ) (k l τ : ℝ) : ℝ :=
  (k * J τ * cos (k * (swing e β α τ - l)) - (rad β α τ * J' τ +
    rise β α τ * rise' β α τ * J τ / vel e β α τ) / clairaut β α * sin (k * (swing e β α τ - l))) /
      √(rad β α τ)

/-- **Sturm's comparison.** -/
lemma IsJacobi.hasDerivAt_wron {J J' : ℝ → ℝ} (h : IsJacobi e β α J J') (he : e < 1)
    (hS : 0 < clairaut β α) (k l τ : ℝ) : HasDerivAt (wron e β α J J' k l)
      (clairaut β α * vel e β α τ / rad β α τ * ((stiff e β α τ - k ^ 2) * J τ *
        sin (k * (swing e β α τ - l))) / √(rad β α τ)) τ := by
  have hv := vel_pos (β := β) (α := α) (τ := τ) he
  have hq := vel_sq (β := β) (α := α) (τ := τ) he
  have hd := rad_pos (τ := τ) hS
  have hsq := sq_sqrt hd.le
  have hs0 := sqrt_pos.2 hd
  have hr := rad_eq (β := β) (α := α) (τ := τ)
  have hr' : rad β α τ = 1 - rise β α τ ^ 2 := rfl
  have a1 := ((hasDerivAt_swing_arc (e := e) hS τ).sub_const l).const_mul k
  have a2 := hasDerivAt_rad (β := β) (hasDerivAt_const τ α) (hasDerivAt_id' τ)
  have a3 := (((hasDerivAt_rise_arc (β := β) (α := α) τ).fun_mul
    (hasDerivAt_rise'_arc (β := β) (α := α) τ)).fun_mul (h.deriv τ)).fun_div (hasDerivAt_vel_arc he τ) hv.ne'
  refine ((((((h.deriv τ).const_mul k).fun_mul a1.cos).fun_sub
    ((((a2.fun_mul (h.deriv' τ)).fun_add a3).div_const (clairaut β α)).fun_mul a1.sin)).fun_div
      (a2.sqrt hd.ne') hs0.ne')).congr_deriv ?_
  unfold stiff
  generalize cos (k * (swing e β α τ - l)) = co
  generalize sin (k * (swing e β α τ - l)) = si
  generalize J τ = j
  generalize J' τ = j'
  generalize √(rad β α τ) = p at *
  generalize rad β α τ = D at *
  generalize vel e β α τ = w at *
  generalize rise β α τ = z at *
  generalize rise' β α τ = q at *
  generalize clairaut β α = S at *
  subst hsq
  field_simp
  linear_combination (j * si * (-(e * p ^ 2) + p ^ 2 + w ^ 2 * z ^ 2)) * hr +
    (j * q ^ 2 * si * (e * z ^ 2 - e - w ^ 2 + 1)) * hr' + (j * q ^ 2 * si * (z ^ 2 - 1)) * hq

/-! ### Before the first conjugate point -/

/-- A function that is positive before its zero does not grow there. -/
lemma deriv_nonpos_of_pos_left {F : ℝ → ℝ} {F' x : ℝ} (h : HasDerivAt F F' x) (hx : 0 < x)
    (hpos : ∀ y ∈ Ioo 0 x, 0 < F y) (h0 : F x = 0) : F' ≤ 0 := by
  have h1 := (hasDerivAt_iff_tendsto_slope.1 h).mono_left
    (nhdsWithin_mono x (fun y (hy : y ∈ Iio x) => (ne_of_lt hy : y ≠ x)))
  refine le_of_tendsto h1 ?_
  filter_upwards [Ioo_mem_nhdsLT hx] with y hy
  rw [slope_def_field, h0, sub_zero]
  exact div_nonpos_of_nonneg_of_nonpos (hpos y hy).le (by linarith [hy.2])

lemma field_pos_near (he : e < 1) : ∀ᶠ t in 𝓝[>] 0, 0 < field e β α t := by
  have h1 := (hasDerivAt_field (β := β) (α := α) he 0).tendsto_slope_zero_right
  rw [field'_zero, mul_one] at h1
  have h2 := h1.eventually (lt_mem_nhds (vel_pos (β := β) (α := α) (τ := 0) he))
  filter_upwards [h2, self_mem_nhdsWithin] with t ht ht'
  rw [zero_add, field_zero, sub_zero, smul_eq_mul] at ht
  have : 0 < t⁻¹ := inv_pos.2 ht'
  exact (mul_pos_iff_of_pos_left this).1 ht

lemma continuous_field (he : e < 1) : Continuous (field e β α) :=
  continuous_iff_continuousAt.2 fun t => (hasDerivAt_field he t).continuousAt

lemma wron_field_zero (k : ℝ) : wron e β α (field e β α) (field' e β α) k 0 0 = 0 := by
  simp [wron, field_zero]

lemma IsJacobi.continuous_wron {J J' : ℝ → ℝ} (h : IsJacobi e β α J J') (he : e < 1)
    (hS : 0 < clairaut β α) (k l : ℝ) : Continuous (wron e β α J J' k l) :=
  continuous_iff_continuousAt.2 fun t => (h.hasDerivAt_wron he hS k l t).continuousAt

/-- **The next zero is farther than `π` away.** A solution of the Jacobi equation that is zero at some
place has no other zero before the longitude has changed by `π`. -/
theorem IsJacobi.pos_after {J J' : ℝ → ℝ} (h : IsJacobi e β α J J') (he : e < 0) (hS : 0 < clairaut β α)
    {u v : ℝ} (h0 : J u = 0) (h1 : 0 < J' u) (huv : u < v) (hs : swing e β α v - swing e β α u ≤ π) :
    0 < J v := by
  have he1 : e < 1 := by linarith
  have mono := strictMono_swing (e := e) (β := β) (α := α) he1 hS
  have dF : ∀ t, HasDerivAt (fun t => J (u + t)) (vel e β α (u + t) * J' (u + t)) t := fun t =>
    (h.deriv (u + t)).comp_const_add u t
  have cF : Continuous fun t => J (u + t) := continuous_iff_continuousAt.2 fun t => (dF t).continuousAt
  have near : ∀ᶠ t in 𝓝[>] 0, 0 < J (u + t) := by
    have h2 := (dF 0).tendsto_slope_zero_right
    rw [add_zero] at h2
    have h3 := h2.eventually (lt_mem_nhds (mul_pos (vel_pos (β := β) (α := α) (τ := u) he1) h1))
    filter_upwards [h3, self_mem_nhdsWithin] with t ht ht'
    rw [zero_add, h0, sub_zero, smul_eq_mul] at ht
    have : 0 < t⁻¹ := inv_pos.2 ht'
    exact (mul_pos_iff_of_pos_left this).1 ht
  have key := pos_of_no_zero (F := fun t => J (u + t)) (v := v - u) cF near (fun x hx before hx0 => ?_)
    (v - u) ⟨by linarith, le_rfl⟩
  · simpa using key
  have hx1 : swing e β α (u + x) - swing e β α u ≤ π := by
    have := mono.monotone (show u + x ≤ v by linarith [hx.2]); linarith
  have hx2 : 0 < swing e β α (u + x) - swing e β α u := by
    have := mono (show u < u + x by linarith [hx.1]); linarith
  have anti : StrictAntiOn (wron e β α J J' 1 (swing e β α u)) (Icc u (u + x)) := by
    refine strictAntiOn_of_deriv_neg (convex_Icc _ _) (h.continuous_wron he1 hS _ _).continuousOn
      fun t ht => ?_
    rw [interior_Icc] at ht
    rw [(h.hasDerivAt_wron he1 hS _ _ t).deriv, one_mul, one_pow]
    have h2 : 0 < swing e β α t - swing e β α u := by have := mono ht.1; linarith
    have h3 : swing e β α t - swing e β α u < π := by have := mono ht.2; linarith
    have h4 := sin_pos_of_pos_of_lt_pi h2 h3
    have h5 := stiff_lt_one (τ := t) he hS
    refine div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg (swing_rate_pos he1 hS) ?_)
      (sqrt_pos.2 (rad_pos hS))
    have h6 := before (t - u) ⟨by linarith [ht.1], by linarith [ht.2]⟩
    rw [show u + (t - u) = t by ring] at h6
    have := mul_pos h6 h4
    nlinarith
  have h2 := anti (left_mem_Icc.2 (by linarith [hx.1])) (right_mem_Icc.2 (by linarith [hx.1]))
    (by linarith [hx.1])
  have z : wron e β α J J' 1 (swing e β α u) u = 0 := by simp [wron, h0]
  rw [z] at h2
  have hd := rad_pos (τ := u + x) hS
  have h3 := deriv_nonpos_of_pos_left (dF x) hx.1 before hx0
  have h4 : J' (u + x) ≤ 0 := by
    by_contra h5
    exact absurd h3 (not_le.2 (mul_pos (vel_pos he1) (not_le.1 h5)))
  have h5 := sin_nonneg_of_nonneg_of_le_pi hx2.le hx1
  refine absurd h2 (not_lt.2 ?_)
  unfold wron
  rw [hx0]
  simp only [mul_zero, zero_mul, zero_div, add_zero, zero_sub, one_mul]
  refine div_nonneg ?_ (sqrt_nonneg _)
  rw [neg_nonneg]
  exact mul_nonpos_of_nonpos_of_nonneg (div_nonpos_of_nonpos_of_nonneg
    (mul_nonpos_of_nonneg_of_nonpos hd.le h4) hS.le) h5

/-- **There is no conjugate point before the longitude has changed by `π`.** -/
theorem field_pos_of_swing (he : e < 0) (hS : 0 < clairaut β α) (hτ : 0 < τ)
    (h : swing e β α τ ≤ π) : 0 < field e β α τ :=
  (isJacobi_field (by linarith)).pos_after he hS field_zero (by rw [field'_zero]; exact one_pos) hτ
    (by rw [swing_zero, sub_zero]; exact h)

/-- **Comparison with a sphere of twice the size.** -/
theorem wron_half_nonneg (he : e ≤ 0) (he3 : -3 ≤ e) (hS : 0 < clairaut β α) (hτ : 0 ≤ τ)
    (h : swing e β α τ ≤ 2 * π) (hJ : ∀ t ∈ Ioo 0 τ, 0 ≤ field e β α t) :
    0 ≤ wron e β α (field e β α) (field' e β α) (1 / 2) 0 τ := by
  have he1 : e < 1 := by linarith
  have mono := strictMono_swing (e := e) (β := β) (α := α) he1 hS
  have := le_of_hasDerivAt_nonneg hτ ((isJacobi_field (β := β) (α := α) he1).hasDerivAt_wron he1 hS
    (1 / 2) 0) fun t ht => by
      have h1 : 0 < swing e β α t := by have := mono ht.1; rwa [swing_zero] at this
      have h2 : swing e β α t < 2 * π := (mono ht.2).trans_le h
      have h3 := sin_nonneg_of_nonneg_of_le_pi (x := 1 / 2 * (swing e β α t - 0)) (by linarith)
        (by linarith)
      have h4 := le_stiff (τ := t) he he3 hS
      exact div_nonneg (mul_nonneg (swing_rate_pos he1 hS).le (mul_nonneg (mul_nonneg
        (by linarith) (hJ t ht)) h3)) (sqrt_nonneg _)
  rwa [wron_field_zero] at this

/-- The same comparison without equality. -/
theorem wron_half_pos (he : e ≤ 0) (he3 : -3 ≤ e) (hS : 0 < clairaut β α) (hS1 : clairaut β α < 1)
    (hτ : 0 < τ) (h : swing e β α τ ≤ 2 * π) (hJ : ∀ t ∈ Ioo 0 τ, 0 < field e β α t) :
    0 < wron e β α (field e β α) (field' e β α) (1 / 2) 0 τ := by
  have he1 : e < 1 := by linarith
  have mono := strictMono_swing (e := e) (β := β) (α := α) he1 hS
  have hd := (isJacobi_field (β := β) (α := α) he1).hasDerivAt_wron he1 hS (1 / 2) 0
  set W := wron e β α (field e β α) (field' e β α) (1 / 2) 0 with hW
  have rate : ∀ t ∈ Ioo 0 τ, 0 < sin (1 / 2 * (swing e β α t - 0)) := fun t ht => by
    have h1 : 0 < swing e β α t := by have := mono ht.1; rwa [swing_zero] at this
    have h2 : swing e β α t < 2 * π := (mono ht.2).trans_le h
    exact sin_pos_of_pos_of_lt_pi (by linarith) (by linarith)
  have grow : ∀ u v, 0 ≤ u → u ≤ v → v ≤ τ → W u ≤ W v := fun u v hu huv hv =>
    le_of_hasDerivAt_nonneg huv hd fun t ht => by
      have ht' : t ∈ Ioo 0 τ := ⟨hu.trans_lt ht.1, ht.2.trans_le hv⟩
      exact div_nonneg (mul_nonneg (swing_rate_pos he1 hS).le (mul_nonneg (mul_nonneg
        (by linarith [le_stiff (τ := t) he he3 hS]) (hJ t ht').le) (rate t ht').le)) (sqrt_nonneg _)
  have W0 : W 0 = 0 := wron_field_zero _
  by_contra hcon
  push Not at hcon
  have const : ∀ t ∈ Icc 0 τ, W t = 0 := fun t ht => by
    have h1 := grow 0 t le_rfl ht.1 ht.2
    have h2 := grow t τ ht.1 ht.2 le_rfl
    linarith
  have flat : ∀ t ∈ Ioo 0 τ, rise β α t = 0 := fun t ht => by
    by_contra h0
    have h1 : HasDerivAt W 0 t := (hasDerivAt_const t (0 : ℝ)).congr_of_eventuallyEq (by
      filter_upwards [Ioo_mem_nhds ht.1 ht.2] with y hy using const y ⟨hy.1.le, hy.2.le⟩)
    have h2 := (hd t).unique h1
    have h3 := lt_stiff (τ := t) he he3 hS h0
    exact absurd h2 (div_pos (mul_pos (swing_rate_pos he1 hS) (mul_pos (mul_pos (by linarith)
      (hJ t ht)) (rate t ht))) (sqrt_pos.2 (rad_pos hS))).ne'
  have hm : τ / 2 ∈ Ioo 0 τ := ⟨by linarith, by linarith⟩
  have h1 : HasDerivAt (rise β α) 0 (τ / 2) := (hasDerivAt_const _ (0 : ℝ)).congr_of_eventuallyEq (by
    filter_upwards [Ioo_mem_nhds hm.1 hm.2] with y hy using flat y hy)
  have h2 := (hasDerivAt_rise_arc (β := β) (α := α) (τ / 2)).unique h1
  have h3 := rise_sq (β := β) (α := α) (τ := τ / 2)
  rw [flat _ hm, h2] at h3
  nlinarith

/-- As long as the longitude has changed by less than `2 π`, there is at most one conjugate point. -/
theorem field_pos_before (he : e < 0) (he3 : -3 ≤ e) (hS : 0 < clairaut β α) (hS1 : clairaut β α < 1)
    (h : swing e β α τ ≤ 2 * π) (hJ : 0 < field e β α τ) : ∀ t ∈ Ioc 0 τ, 0 < field e β α t := by
  have he1 : e < 1 := by linarith
  have mono := strictMono_swing (e := e) (β := β) (α := α) he1 hS
  refine pos_of_no_zero (continuous_field he1) (field_pos_near he1) fun x hx before hx0 => ?_
  have hx1 : π < swing e β α x := by
    by_contra hcon
    exact absurd hx0 (field_pos_of_swing he hS hx.1 (not_lt.1 hcon)).ne'
  have hx2 : swing e β α x ≤ 2 * π := (mono.monotone hx.2).trans h
  have hlt : x < τ := lt_of_le_of_ne hx.2 fun h1 => by rw [h1] at hx0; exact hJ.ne' hx0
  -- The derivative at the conjugate point
  have h1 := wron_half_pos he.le he3 hS hS1 hx.1 hx2 before
  have hd := rad_pos (τ := x) hS
  unfold wron at h1
  rw [hx0] at h1
  simp only [mul_zero, zero_mul, zero_div, add_zero, zero_sub, sub_zero] at h1
  have h2 := (div_pos_iff_of_pos_right (sqrt_pos.2 hd)).1 h1
  have h3 := sin_nonneg_of_nonneg_of_le_pi (x := 1 / 2 * swing e β α x) (by linarith [pi_pos]) (by linarith)
  have h4 : field' e β α x < 0 := by
    by_contra hcon
    push Not at hcon
    have : 0 ≤ rad β α x * field' e β α x / clairaut β α * sin (1 / 2 * swing e β α x) := by positivity
    linarith
  have neg : IsJacobi e β α (fun t => -field e β α t) (fun t => -field' e β α t) :=
    ⟨fun t => (hasDerivAt_field he1 t).fun_neg.congr_deriv (by ring),
      fun t => (hasDerivAt_field' he1 t).fun_neg.congr_deriv (by ring)⟩
  have := neg.pos_after he hS (u := x) (v := τ) (by simp [hx0]) (by linarith) hlt
    (by linarith [mono.monotone hlt.le])
  linarith

end sturm

/-! ### Another start -/

section shift

variable {e β α β' α' τ τ₀ : ℝ}

lemma vel_of_rise {s : ℝ} (h : rise β α τ = rise β' α' s) : vel e β α τ = vel e β' α' s := by
  unfold vel; rw [h]

lemma rad_of_rise {s : ℝ} (h : rise β α τ = rise β' α' s) : rad β α τ = rad β' α' s := by
  unfold rad; rw [h]

lemma swing_shift (hS : 0 < clairaut β α) (hk : clairaut β' α' = clairaut β α)
    (h : ∀ s, rise β α (τ₀ + s) = rise β' α' s) (s : ℝ) :
    swing e β α (τ₀ + s) = swing e β α τ₀ + swing e β' α' s := by
  unfold swing
  rw [integral_shift (continuous_swing_rate hS)]
  simp only [vel_of_rise (h _), rad_of_rise (h _), hk]

lemma rise'_shift (h : ∀ s, rise β α (τ₀ + s) = rise β' α' s) (s : ℝ) :
    rise' β α (τ₀ + s) = rise' β' α' s := by
  have h1 : HasDerivAt (fun s => rise β α (τ₀ + s)) (rise' β α (τ₀ + s)) s := by
    simpa using (hasDerivAt_rise_arc (β := β) (α := α) (τ₀ + s)).comp_const_add τ₀ s
  have h2 := hasDerivAt_rise_arc (β := β') (α := α') s
  rw [funext h] at h1
  exact h1.unique h2

/-- Every ray is a part of a geodesic from its northern vertex. -/
lemma exists_vertex (hS : 0 < clairaut β α) : ∃ βN τN : ℝ, clairaut βN (π / 2) = clairaut β α ∧
    0 < cos βN ∧ 0 ≤ sin βN ∧ (∀ s, rise β α (τN + s) = rise βN (π / 2) s) ∧
      sin β = sin βN * cos τN ∧ cos α * cos β = sin βN * sin τN := by
  have h1 : sin β ^ 2 + (cos α * cos β) ^ 2 = 1 - clairaut β α ^ 2 := by
    unfold clairaut
    linear_combination (cos β ^ 2) * sin_sq_add_cos_sq α + sin_sq_add_cos_sq β
  have h2 : 0 ≤ 1 - clairaut β α ^ 2 := h1 ▸ by positivity
  obtain ⟨βN, a1, a2⟩ := exists_angle (p := clairaut β α) (q := √(1 - clairaut β α ^ 2))
    (by rw [sq_sqrt h2]; ring)
  have a3 : 0 ≤ sin βN := by rw [a2]; exact sqrt_nonneg _
  have a4 : sin βN ^ 2 = 1 - clairaut β α ^ 2 := by rw [a2, sq_sqrt h2]
  obtain ⟨τN, b1, b2⟩ : ∃ τN, sin β = sin βN * cos τN ∧ cos α * cos β = sin βN * sin τN := by
    rcases a3.eq_or_lt with h0 | h0
    · rw [← h0] at a4 ⊢
      have := eq_zero_of_sq_add (a := sin β) (b := cos α * cos β) (by rw [h1, ← a4]; ring)
      exact ⟨0, by simp [this.1], by simp [this.2]⟩
    · obtain ⟨τN, h3, h4⟩ := exists_angle (p := sin β / sin βN) (q := cos α * cos β / sin βN) (by
        field_simp; rw [a4, ← h1]; ring)
      exact ⟨τN, by rw [h3]; field_simp, by rw [h4]; field_simp⟩
  refine ⟨βN, τN, ?_, by rw [a1]; exact hS, a3, fun s => ?_, b1, b2⟩
  · unfold clairaut at a1 ⊢; rw [sin_pi_div_two, mul_one, a1]
  · unfold rise
    rw [b1, b2, cos_pi_div_two, cos_add, sin_add]
    linear_combination (sin βN * cos s) * sin_sq_add_cos_sq τN

end shift

end Crossings
