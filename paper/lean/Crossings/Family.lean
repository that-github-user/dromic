import Crossings.LowerBound
import Crossings.Main

/-!
# The ways between two latitudes for all constants of Clairaut

The number `S` runs over all constants of Clairaut. This file differentiates the lower bound of the
length with respect to `S`. The derivative is the difference between the longitude of the two points and
the longitude that the geodesic with the constant `S` gains between their latitudes.
-/

open Real Set Filter Topology MeasureTheory

namespace Crossings

/-! ### The action along a geodesic -/

section along

variable {e S C σ : ℝ}

lemma measurable_slope : Measurable (slope e S) := by unfold slope; fun_prop

lemma slope_le (t : ℝ) : slope e S t ≤ √(1 + |e|) := by
  unfold slope
  have h1 : √(1 - e * cos t ^ 2) ≤ √(1 + |e|) := by
    refine sqrt_le_sqrt ?_
    have h2 := mul_le_mul_of_nonneg_right (neg_le_abs e) (sq_nonneg (cos t))
    have h3 := mul_le_mul_of_nonneg_left (cos_sq_le_one t) (abs_nonneg e)
    linarith
  have h2 : √(1 - S ^ 2 / cos t ^ 2) ≤ 1 := by
    refine sqrt_le_one.2 ?_
    linarith [div_nonneg (sq_nonneg S) (sq_nonneg (cos t))]
  calc _ ≤ √(1 + |e|) * 1 := mul_le_mul h1 h2 (sqrt_nonneg _) (sqrt_nonneg _)
    _ = _ := mul_one _

/-- The action depends continuously on `S`. -/
lemma continuous_action (β : ℝ) : Continuous fun S => action e S β := by
  unfold action
  refine intervalIntegral.continuous_of_dominated_interval (bound := fun _ => √(1 + |e|))
    (fun S => measurable_slope.aestronglyMeasurable) (fun S => Eventually.of_forall fun t _ => ?_)
    (continuous_const.intervalIntegrable _ _) (Eventually.of_forall fun t _ => ?_)
  · rw [Real.norm_eq_abs, abs_of_nonneg (slope_nonneg t)]; exact slope_le t
  · unfold slope; fun_prop

/-- The latitude at the arc `σ`. -/
lemma cos_arcsin_arc : cos (arcsin (C * sin σ)) = √(dd C σ) := by
  rw [cos_arcsin]; rfl

/-- **The action is a part of the length.** -/
theorem action_eq (he : e < 1) (h : S ^ 2 + C ^ 2 = 1) (hS : 0 ≤ S) (hC : 0 < C)
    (hσ : σ ∈ Icc (-(π / 2)) (π / 2)) :
    action e S (arcsin (C * sin σ)) = len e C σ - S * lon e S C σ := by
  have hC1 : C ≤ 1 := by nlinarith
  have hS1 : S ≤ 1 := by nlinarith
  have hbelt : ∀ σ, S ≤ cos (arcsin (C * sin σ)) := fun σ => by
    rw [cos_arcsin_arc]; exact le_sqrt_of_sq_le (sq_le_dd h)
  have hmem : ∀ σ, arcsin (C * sin σ) ∈ Icc (-(π / 2)) (π / 2) := fun σ => arcsin_mem_Icc _
  -- The derivative of the difference
  have hd : ∀ σ ∈ Ioo (-(π / 2)) (π / 2), HasDerivAt (fun σ => action e S (arcsin (C * sin σ)) -
      (len e C σ - S * lon e S C σ)) 0 σ := by
    intro σ hσ
    have hc := cos_pos_of_mem_Ioo hσ
    have hD : 0 < dd C σ := by rw [dd_eq h]; positivity
    have hcβ := cos_arcsin_arc (C := C) (σ := σ)
    have hD' : 0 < √(dd C σ) := sqrt_pos.2 hD
    have hD2 := sq_sqrt hD.le
    have hlt : (C * sin σ) ^ 2 < 1 := by
      have : dd C σ = 1 - (C * sin σ) ^ 2 := rfl
      linarith
    have h1 := abs_lt.1 ((sq_lt_one_iff_abs_lt_one _).1 hlt)
    have hβ := (hasDerivAt_arcsin h1.1.ne' h1.2.ne).comp σ ((hasDerivAt_sin σ).const_mul C)
    have hact : HasDerivAt (action e S) (slope e S (arcsin (C * sin σ))) (arcsin (C * sin σ)) :=
      intervalIntegral.integral_hasDerivAt_right (intervalIntegrable_slope hS hS1 (hmem σ) (hbelt σ))
        measurable_slope.stronglyMeasurable.stronglyMeasurableAtFilter
        (continuousAt_slope (Or.inr (by rw [hcβ]; exact hD'.ne')))
    refine ((hact.comp σ hβ).fun_sub ((hasDerivAt_len σ).fun_sub
      ((hasDerivAt_lon h hS σ).const_mul S))).congr_deriv ?_
    have hw := ww_pos (σ := σ) h he
    have e1 : √(1 - (C * sin σ) ^ 2) = √(dd C σ) := rfl
    have e2 : √(1 - e * √(dd C σ) ^ 2) = ww e C σ := by rw [hD2]; rfl
    have e3 : √(1 - S ^ 2 / √(dd C σ) ^ 2) = C * cos σ / √(dd C σ) := by
      rw [sqrt_eq_iff_mul_self_eq (sub_nonneg.2 ((div_le_one (by positivity)).2 (by
        rw [hD2]; exact sq_le_dd h))) (by positivity)]
      field_simp
      rw [hD2, dd_eq h]; ring
    unfold slope
    rw [hcβ, e1, e2, e3]
    field_simp
    rw [hD2, dd_eq h]
    field_simp
    ring
  have hcont : ContinuousOn (fun σ => action e S (arcsin (C * sin σ)) -
      (len e C σ - S * lon e S C σ)) (Icc (-(π / 2)) (π / 2)) := by
    intro σ hσ
    have c1 : ContinuousAt (len e C) σ := (hasDerivAt_len σ).continuousAt
    have c2 : ContinuousAt (lon e S C) σ := (hasDerivAt_lon h hS σ).continuousAt
    refine ContinuousWithinAt.sub ?_ (c1.sub (continuousAt_const.mul c2)).continuousWithinAt
    -- Between latitudes of the belt the action is a primitive
    have h1 : ContinuousOn (action e S) (uIcc (arcsin (-C)) (arcsin C)) := by
      have a1 : arcsin C ∈ Icc (-(π / 2)) (π / 2) := arcsin_mem_Icc _
      have a2 : S ≤ cos (arcsin C) := by have := hbelt (π / 2); rwa [sin_pi_div_two, mul_one] at this
      have a3 : arcsin (-C) ∈ Icc (-(π / 2)) (π / 2) := arcsin_mem_Icc _
      have a4 : S ≤ cos (arcsin (-C)) := by rwa [arcsin_neg, cos_neg]
      have a5 : (0 : ℝ) ∈ uIcc (arcsin (-C)) (arcsin C) := by
        rw [arcsin_neg, uIcc_of_le (by linarith [arcsin_nonneg.2 hC.le])]
        constructor <;> linarith [arcsin_nonneg.2 hC.le]
      exact intervalIntegral.continuousOn_primitive_interval'
        (continuousOn_slope hS a3 a1 a4 a2).intervalIntegrable a5
    have h2 : Continuous fun σ => arcsin (C * sin σ) := by fun_prop
    refine ContinuousWithinAt.comp (t := uIcc (arcsin (-C)) (arcsin C)) (h1 _ ?_)
      h2.continuousWithinAt ?_
    · rw [uIcc_of_le (arcsin_le_arcsin (by linarith))]
      exact ⟨arcsin_le_arcsin (by nlinarith [neg_one_le_sin σ]),
        arcsin_le_arcsin (by nlinarith [sin_le_one σ])⟩
    · intro t _
      rw [uIcc_of_le (arcsin_le_arcsin (by linarith))]
      exact ⟨arcsin_le_arcsin (by nlinarith [neg_one_le_sin t]),
        arcsin_le_arcsin (by nlinarith [sin_le_one t])⟩
  have hconst : ∀ {u v : ℝ}, u ∈ Icc (-(π / 2)) (π / 2) → v ∈ Icc (-(π / 2)) (π / 2) → u < v →
      action e S (arcsin (C * sin v)) - (len e C v - S * lon e S C v) =
        action e S (arcsin (C * sin u)) - (len e C u - S * lon e S C u) := fun {u v} hu hv huv => by
    obtain ⟨c, _, hc⟩ := exists_hasDerivAt_eq_slope _ (fun _ => 0) huv
      (hcont.mono (Icc_subset_Icc hu.1 hv.2)) fun t ht => hd t ⟨hu.1.trans_lt ht.1, ht.2.trans_le hv.2⟩
    have h1 : v - u ≠ 0 := by linarith
    rw [eq_div_iff h1, zero_mul] at hc
    linarith
  have h0m : (0 : ℝ) ∈ Icc (-(π / 2)) (π / 2) := zero_mem_belt
  have h1 : action e S (arcsin (C * sin σ)) - (len e C σ - S * lon e S C σ) =
      action e S (arcsin (C * sin 0)) - (len e C 0 - S * lon e S C 0) := by
    rcases lt_trichotomy σ 0 with h | h | h
    · exact (hconst hσ h0m h).symm
    · rw [h]
    · exact hconst h0m hσ h
  simp only [sin_zero, mul_zero, arcsin_zero, len_zero, lon_zero, sub_zero, action,
    intervalIntegral.integral_same] at h1
  unfold action
  linarith

/-- Half of half a revolution. -/
lemma len_quarter (e C : ℝ) : len e C (π / 2) = half e C / 2 := by
  have := len_mirror e C 1 (π / 2)
  rw [show ((1 : ℤ) : ℝ) * π - π / 2 = π / 2 by push_cast; ring] at this
  push_cast at this; linarith

lemma lon_quarter (he : e < 1) (h : S ^ 2 + C ^ 2 = 1) (hS : 0 < S) :
    lon e S C (π / 2) = turn e S C / 2 := by
  have := lon_mirror (e := e) h hS.le 1 (π / 2)
  rw [show ((1 : ℤ) : ℝ) * π - π / 2 = π / 2 by push_cast; ring] at this
  rw [turn_eq h hS he]
  push_cast at this; linarith

/-- The action between the equator and the vertex. -/
theorem action_vertex (he : e < 1) (h : S ^ 2 + C ^ 2 = 1) (hS : 0 ≤ S) (hC : 0 < C) :
    2 * action e S (arccos S) = half e C - S * turn e S C := by
  have h1 := action_eq (σ := π / 2) he h hS hC ⟨by linarith [pi_pos], le_rfl⟩
  have h2 : arcsin (C * sin (π / 2)) = arccos S := by
    rw [sin_pi_div_two, mul_one, arccos_eq_arcsin hS, show 1 - S ^ 2 = C ^ 2 by linarith,
      sqrt_sq hC.le]
  rw [h2, len_quarter] at h1
  rw [h1]
  rcases hS.eq_or_lt with h3 | h3
  · rw [← h3]; ring
  · rw [lon_quarter he h h3]; ring

end along

/-! ### The derivative with respect to the constant of Clairaut -/

section derivative

variable {e : ℝ}

/-- The constants of Clairaut between `0` and `1`, for all real parameters `a`. -/
noncomputable def par (a : ℝ) : ℝ := exp (-exp a)

/-- The parameter of the constant `S`. -/
noncomputable def parOf (S : ℝ) : ℝ := log (-log S)

lemma par_pos (a : ℝ) : 0 < par a := exp_pos _

lemma par_lt_one (a : ℝ) : par a < 1 := exp_lt_one_iff.2 (neg_lt_zero.2 (exp_pos a))

lemma continuous_par : Continuous par := continuous_exp.comp continuous_exp.neg

lemma exp_parOf {S : ℝ} (h0 : 0 < S) (h1 : S < 1) : -exp (parOf S) = log S := by
  unfold parOf; rw [exp_log (neg_pos.2 (log_neg h0 h1)), neg_neg]

lemma par_parOf {S : ℝ} (h0 : 0 < S) (h1 : S < 1) : par (parOf S) = S := by
  unfold par; rw [exp_parOf h0 h1, exp_log h0]

lemma hasDerivAt_par (a : ℝ) : HasDerivAt par (-exp a * par a) a := by
  refine ((hasDerivAt_exp a).fun_neg.exp).congr_deriv ?_
  unfold par; ring

lemma hasDerivAt_parOf {S : ℝ} (h0 : 0 < S) (h1 : S < 1) : HasDerivAt parOf (1 / (S * log S)) S := by
  have h2 := (log_neg h0 h1).ne
  refine ((hasDerivAt_log h0.ne').fun_neg.log (neg_ne_zero.2 h2)).congr_deriv ?_
  field_simp

/-- The square of the distance from the axis, with the constant `par a`. -/
noncomputable def famD (a t : ℝ) : ℝ := cos t ^ 2 + par a ^ 2 * sin t ^ 2

/-- The rate of the action with the constant `par a`. -/
noncomputable def famRate (e a t : ℝ) : ℝ :=
  √(1 - e * famD a t) * (1 - par a ^ 2 / famD a t)

/-- The derivative of `famRate` with respect to the logarithm of the constant. -/
noncomputable def famRate' (e a t : ℝ) : ℝ :=
  -(e * par a ^ 2 * sin t ^ 2 / √(1 - e * famD a t)) * (1 - par a ^ 2 / famD a t) -
    √(1 - e * famD a t) * (2 * par a ^ 2 * cos t ^ 2 / famD a t ^ 2)

lemma famD_pos (a t : ℝ) : 0 < famD a t := by
  unfold famD
  have h1 := sin_sq_add_cos_sq t
  have h2 := par_pos a
  rcases (sq_nonneg (cos t)).eq_or_lt with h | h
  · have : sin t ^ 2 = 1 := by linarith
    rw [← h, this]; positivity
  · positivity

lemma famD_le_one (a t : ℝ) : famD a t ≤ 1 := by
  have h1 : par a ^ 2 ≤ 1 := pow_le_one₀ (par_pos a).le (par_lt_one a).le
  have h2 := mul_le_mul_of_nonneg_right h1 (sq_nonneg (sin t))
  unfold famD; linarith [sin_sq_add_cos_sq t]

lemma famRoot_pos (he : e < 1) (a t : ℝ) : 0 < 1 - e * famD a t := by
  have h1 := famD_pos a t
  have h2 := famD_le_one a t
  rcases le_total e 0 with h | h <;> nlinarith

lemma continuous_famD : Continuous fun p : ℝ × ℝ => famD p.1 p.2 := by
  have := continuous_par
  unfold famD; fun_prop

lemma continuous_famRate : Continuous fun p : ℝ × ℝ => famRate e p.1 p.2 := by
  unfold famRate
  exact ((continuous_const.sub (continuous_const.mul continuous_famD)).sqrt).mul
    (continuous_const.sub (((continuous_par.comp continuous_fst).pow 2).div continuous_famD
      fun _ => (famD_pos _ _).ne'))

lemma continuous_famRate' (he : e < 1) : Continuous fun p : ℝ × ℝ => famRate' e p.1 p.2 := by
  unfold famRate'
  have c1 : Continuous fun p : ℝ × ℝ => √(1 - e * famD p.1 p.2) :=
    (continuous_const.sub (continuous_const.mul continuous_famD)).sqrt
  have c2 : Continuous fun p : ℝ × ℝ => par p.1 ^ 2 := (continuous_par.comp continuous_fst).pow 2
  have c3 : Continuous fun p : ℝ × ℝ => sin p.2 ^ 2 := (continuous_sin.comp continuous_snd).pow 2
  have c4 : Continuous fun p : ℝ × ℝ => cos p.2 ^ 2 := (continuous_cos.comp continuous_snd).pow 2
  exact ((((continuous_const.mul c2).mul c3).div c1 fun _ =>
      (sqrt_pos.2 (famRoot_pos he _ _)).ne').neg.mul
        (continuous_const.sub (c2.div continuous_famD fun _ => (famD_pos _ _).ne'))).sub
    (c1.mul (((continuous_const.mul c2).mul c4).div (continuous_famD.pow 2) fun _ =>
      pow_ne_zero 2 (famD_pos _ _).ne'))

lemma hasDerivAt_famRate (he : e < 1) (a t : ℝ) :
    HasDerivAt (fun a => famRate e a t) (-exp a * famRate' e a t) a := by
  have hD := famD_pos a t
  have hr := famRoot_pos he a t
  have h1 : HasDerivAt (fun a => famD a t) (-exp a * (2 * par a ^ 2 * sin t ^ 2)) a := by
    unfold famD
    exact ((((hasDerivAt_par a).fun_pow 2).mul_const (sin t ^ 2)).const_add _).congr_deriv
      (by push_cast; ring)
  have h2 := ((h1.const_mul e).const_sub 1).sqrt hr.ne'
  have h3 := (((hasDerivAt_par a).fun_pow 2).fun_div h1 hD.ne').const_sub 1
  refine (h2.fun_mul h3).congr_deriv ?_
  have hs := sqrt_pos.2 hr
  unfold famRate'
  have hDt : famD a t = cos t ^ 2 + par a ^ 2 * sin t ^ 2 := rfl
  generalize √(1 - e * famD a t) = w at *
  generalize famD a t = D at *
  field_simp
  push_cast
  rw [hDt]
  ring

lemma famD_parOf {S C : ℝ} (h : S ^ 2 + C ^ 2 = 1) (hS : 0 < S) (hS1 : S < 1) (t : ℝ) :
    famD (parOf S) t = dd C t := by unfold famD; rw [par_parOf hS hS1, dd_eq' h]; ring

/-- With the constant `S = par a` the rate is the one of the action along the geodesic. -/
lemma famRate_eq {S C : ℝ} (h : S ^ 2 + C ^ 2 = 1) (hS : 0 < S) (hS1 : S < 1) (t : ℝ) :
    famRate e (parOf S) t = ww e C t - S * (S * ww e C t / dd C t) := by
  unfold famRate
  rw [famD_parOf h hS hS1, par_parOf hS hS1]
  have hD := dd_pos (σ := t) h hS
  unfold ww
  field_simp

lemma integral_famRate {S C : ℝ} (h : S ^ 2 + C ^ 2 = 1) (hS : 0 < S) (hS1 : S < 1) (σ : ℝ) :
    ∫ t in (0 : ℝ)..σ, famRate e (parOf S) t = len e C σ - S * lon e S C σ := by
  simp only [famRate_eq h hS hS1]
  rw [intervalIntegral.integral_sub (f := ww e C) (g := fun t => S * (S * ww e C t / dd C t))
    (continuous_ww.intervalIntegrable _ _)
    ((continuous_const.mul (continuous_lon_rate h hS.le)).intervalIntegrable _ _),
    intervalIntegral.integral_const_mul]
  rfl

lemma fam_identity {S D w s c : ℝ} (hD : 0 < D) (hw : 0 < w) (h1 : w ^ 2 = 1 - e * D)
    (h2 : D = c ^ 2 + S ^ 2 * s ^ 2) (h3 : s ^ 2 + c ^ 2 = 1) :
    -(e * S ^ 2 * s ^ 2 / w) * (1 - S ^ 2 / D) - w * (2 * S ^ 2 * c ^ 2 / D ^ 2) -
      (-(S * (S * w / D)) - S ^ 2 * (((e * (1 - S ^ 2) * s * c / w * (s * c) +
        w * (c * c + s * -s)) * D - w * (s * c) * -(2 * (1 - S ^ 2) * s * c)) / D ^ 2)) = 0 := by
  field_simp
  subst h2
  linear_combination (-S ^ 2 * (S * s - c) * (S * s + c) * (c ^ 2 + s ^ 2 - 1)) * h1 +
    (-S ^ 2 * (S ^ 2 * c ^ 2 * e * s ^ 2 + S ^ 2 * s ^ 2 + c ^ 4 * e - c ^ 2)) * h3

/-- The integral of the derivative. -/
lemma integral_famRate' (he : e < 1) {S C : ℝ} (h : S ^ 2 + C ^ 2 = 1) (hS : 0 < S) (hS1 : S < 1)
    (σ : ℝ) : ∫ t in (0 : ℝ)..σ, famRate' e (parOf S) t =
      -(S * lon e S C σ) - S ^ 2 * (ww e C σ * (sin σ * cos σ) / dd C σ) := by
  have hc : Continuous fun t => famRate' e (parOf S) t := by
    have := (continuous_famRate' he).comp
      (continuous_const.prodMk continuous_id : Continuous fun t : ℝ => (parOf S, t))
    simpa only [Function.comp_def, id_eq] using this
  have hd : ∀ σ, HasDerivAt (fun σ => (∫ t in (0 : ℝ)..σ, famRate' e (parOf S) t) -
      (-(S * lon e S C σ) - S ^ 2 * (ww e C σ * (sin σ * cos σ) / dd C σ))) 0 σ := by
    intro σ
    have hD := dd_pos (σ := σ) h hS
    have hw := ww_pos (σ := σ) h he
    have hq := ww_sq (σ := σ) h he
    have d1 := (hasStrictDerivAt_integral hc σ).hasDerivAt
    have d2 := ((hasDerivAt_lon (e := e) h hS.le σ).const_mul S).fun_neg
    have d3 : HasDerivAt (ww e C) (e * C ^ 2 * sin σ * cos σ / ww e C σ) σ := by
      refine (((hasDerivAt_dd (C := C) σ).const_mul e).const_sub 1).sqrt (root_pos h he).ne'
        |>.congr_deriv ?_
      change _ / (2 * ww e C σ) = _
      field_simp
    have d4 := (d3.fun_mul ((hasDerivAt_sin σ).fun_mul (hasDerivAt_cos σ))).fun_div
      (hasDerivAt_dd (C := C) σ) hD.ne'
    refine (d1.fun_sub (d2.fun_sub (d4.const_mul (S ^ 2)))).congr_deriv ?_
    have h1 : famD (parOf S) σ = dd C σ := famD_parOf h hS hS1 σ
    have h2 : √(1 - e * famD (parOf S) σ) = ww e C σ := by rw [h1]; rfl
    unfold famRate'
    rw [h2, h1, par_parOf hS hS1]
    have hC2 : C ^ 2 = 1 - S ^ 2 := by linarith
    have key := fam_identity (e := e) hD hw hq (by rw [dd_eq' h]; ring) (sin_sq_add_cos_sq σ)
      (S := S) (s := sin σ) (c := cos σ)
    rw [← hC2] at key
    exact key
  have := is_const_of_deriv_eq_zero (fun σ => (hd σ).differentiableAt) (fun σ => (hd σ).deriv) σ 0
  simp only [intervalIntegral.integral_same, lon_zero, sin_zero, zero_mul, mul_zero, zero_div,
    sub_zero, neg_zero] at this
  linarith

/-- The cosine of the azimuth on the equator. -/
noncomputable def northOf (S : ℝ) : ℝ := √(1 - S ^ 2)

/-- The arc between the equator and the latitude `β`. -/
noncomputable def arcOf (S β : ℝ) : ℝ := arcsin (sin β / northOf S)

lemma northOf_pos {S : ℝ} (h0 : 0 ≤ S) (h1 : S < 1) : 0 < northOf S := sqrt_pos.2 (by nlinarith)

lemma northOf_sq {S : ℝ} (h0 : 0 ≤ S) (h1 : S ≤ 1) : S ^ 2 + northOf S ^ 2 = 1 := by
  unfold northOf; rw [sq_sqrt (by nlinarith)]; ring

/-- In the belt a latitude belongs to an arc. -/
lemma abs_sin_le_north {S β : ℝ} (h0 : 0 ≤ S) (hβ : S ≤ cos β) : |sin β| ≤ northOf S := by
  refine abs_le_sqrt ?_
  nlinarith [sin_sq_add_cos_sq β]

lemma abs_sin_lt_north {S β : ℝ} (h0 : 0 ≤ S) (hβ : S < cos β) : |sin β| < northOf S := by
  unfold northOf
  refine lt_sqrt_of_sq_lt ?_
  rw [sq_abs]
  nlinarith [sin_sq_add_cos_sq β]

lemma sin_arcOf {S β : ℝ} (h0 : 0 ≤ S) (h1 : S < 1) (hβ : S ≤ cos β) :
    northOf S * sin (arcOf S β) = sin β := by
  have hC := northOf_pos h0 h1
  have h2 := abs_le.1 (abs_sin_le_north h0 hβ)
  unfold arcOf
  rw [sin_arcsin (by rw [le_div_iff₀ hC]; linarith) (by rw [div_le_one hC]; linarith)]
  field_simp

lemma action_arcOf {S β : ℝ} (he : e < 1) (h0 : 0 ≤ S) (h1 : S < 1) (hβ : S ≤ cos β)
    (hm : β ∈ Icc (-(π / 2)) (π / 2)) : action e S β =
      len e (northOf S) (arcOf S β) - S * lon e S (northOf S) (arcOf S β) := by
  have h2 := action_eq (σ := arcOf S β) he (northOf_sq h0 h1.le) h0 (northOf_pos h0 h1)
    (arcsin_mem_Icc _)
  rwa [sin_arcOf h0 h1 hβ, arcsin_sin hm.1 hm.2] at h2

/-- **The derivative of the action** with respect to the constant of Clairaut. -/
theorem hasDerivAt_action (he : e < 1) {S β : ℝ} (h0 : 0 < S) (hβ : S < cos β)
    (hm : β ∈ Icc (-(π / 2)) (π / 2)) : HasDerivAt (fun S => action e S β)
      (-lon e S (northOf S) (arcOf S β)) S := by
  have h1 : S < 1 := hβ.trans_le (cos_le_one β)
  have hC := northOf_pos h0.le h1
  have hcirc := northOf_sq h0.le h1.le
  have hlt := abs_lt.1 (abs_sin_lt_north h0.le hβ)
  set σ := arcOf S β with hσ
  have hsσ : northOf S * sin σ = sin β := sin_arcOf h0.le h1 hβ.le
  have hσm : σ ∈ Ioo (-(π / 2)) (π / 2) :=
    ⟨neg_pi_div_two_lt_arcsin.2 (by rw [lt_div_iff₀ hC]; linarith),
      arcsin_lt_pi_div_two.2 (by rw [div_lt_one hC]; linarith)⟩
  have hcσ := cos_pos_of_mem_Ioo hσm
  -- Near `S` the action is an integral over the arc
  have heq : (fun S => action e S β) =ᶠ[𝓝 S] fun S =>
      ∫ t in (0 : ℝ)..arcOf S β, famRate e (parOf S) t := by
    filter_upwards [lt_mem_nhds h0, gt_mem_nhds hβ] with S' h2 h3
    have h4 : S' < 1 := h3.trans_le (cos_le_one β)
    rw [integral_famRate (northOf_sq h2.le h4.le) h2 h4, action_arcOf he h2.le h4 h3.le hm]
  have dC : HasDerivAt northOf (-(S / northOf S)) S := by
    refine ((((hasDerivAt_id' S).fun_pow 2).const_sub 1).sqrt (by nlinarith)).congr_deriv ?_
    change _ / (2 * northOf S) = _
    field_simp
    push_cast; ring
  have dσ : HasDerivAt (fun S => arcOf S β) (S * sin σ / (northOf S ^ 2 * cos σ)) S := by
    have hx := (dC.fun_inv hC.ne').const_mul (sin β)
    have h2 : sin β * (northOf S)⁻¹ = sin σ := by rw [← hsσ]; field_simp
    have h3 : (sin β * (northOf S)⁻¹) ≠ -1 ∧ (sin β * (northOf S)⁻¹) ≠ 1 := by
      rw [h2]
      constructor
      · intro h4
        have := sin_sq_add_cos_sq σ
        rw [h4] at this; nlinarith
      · intro h4
        have := sin_sq_add_cos_sq σ
        rw [h4] at this; nlinarith
    have h4 := HasDerivAt.comp (h := fun S => sin β * (northOf S)⁻¹) S
      (hasDerivAt_arcsin h3.1 h3.2) hx
    refine h4.congr_deriv ?_
    rw [h2, show 1 - sin σ ^ 2 = cos σ ^ 2 by linarith [sin_sq_add_cos_sq σ], sqrt_sq hcσ.le, ← hsσ]
    field_simp
  refine HasDerivAt.congr_of_eventuallyEq ?_ heq
  have h2 := hasDerivAt_integral_moving (φ := famRate e) (φ' := fun a t => -exp a * famRate' e a t)
    continuous_famRate ((continuous_exp.comp continuous_fst).neg.mul (continuous_famRate' he))
    (fun a t => hasDerivAt_famRate he a t) (hasDerivAt_parOf h0 h1) dσ
  refine h2.congr_deriv ?_
  have hl := (log_neg h0 h1).ne
  rw [← hσ, intervalIntegral.integral_const_mul, exp_parOf h0 h1, integral_famRate' he hcirc h0 h1,
    famRate_eq hcirc h0 h1]
  have hD := dd_pos (σ := σ) hcirc h0
  have hD2 := dd_eq (σ := σ) hcirc
  generalize ww e (northOf S) σ = w at *
  have h3 : w - S * (S * w / dd (northOf S) σ) =
      w * (northOf S * cos σ) ^ 2 / dd (northOf S) σ := by
    field_simp; rw [hD2]; ring
  rw [h3]
  field_simp
  ring

/-- The derivative of twice the action up to the vertex. -/
theorem hasDerivAt_action_vertex (he : e < 1) {S : ℝ} (h0 : 0 < S) (h1 : S < 1) :
    HasDerivAt (fun S => half e (northOf S) - S * turn e S (northOf S)) (-turn e S (northOf S)) S := by
  have hcirc := northOf_sq h0.le h1.le
  have heq : (fun S => half e (northOf S) - S * turn e S (northOf S)) =ᶠ[𝓝 S] fun S =>
      ∫ t in (0 : ℝ)..π, famRate e (parOf S) t := by
    filter_upwards [lt_mem_nhds h0, gt_mem_nhds h1] with S' h2 h3
    have h4 := northOf_sq h2.le h3.le
    rw [integral_famRate h4 h2 h3, turn_eq h4 h2 he]; rfl
  refine HasDerivAt.congr_of_eventuallyEq ?_ heq
  have h2 := hasDerivAt_integral_moving (φ := famRate e) (φ' := fun a t => -exp a * famRate' e a t)
    continuous_famRate ((continuous_exp.comp continuous_fst).neg.mul (continuous_famRate' he))
    (fun a t => hasDerivAt_famRate he a t) (hasDerivAt_parOf h0 h1) (hasDerivAt_const S π)
  refine h2.congr_deriv ?_
  have hl := (log_neg h0 h1).ne
  rw [intervalIntegral.integral_const_mul, exp_parOf h0 h1, integral_famRate' he hcirc h0 h1,
    turn_eq hcirc h0 he]
  simp only [sin_pi, zero_mul, mul_zero, zero_div, sub_zero, add_zero]
  field_simp

end derivative

/-! ### The longitude between two latitudes -/

section longitude

variable {e S₁ C₁ S₂ C₂ : ℝ}

lemma lag_antitone (p : Pair e S₁ C₁ S₂ C₂) (he : e ≤ 0) : lag e C₂ π ≤ lag e C₁ π := by
  refine intervalIntegral.integral_mono_on pi_pos.le (continuous_lag_rate.intervalIntegrable _ _)
    (continuous_lag_rate.intervalIntegrable _ _) fun σ _ => ?_
  refine one_div_le_one_div_of_le (by have := ww_nonneg (e := e) (C := C₁) (σ := σ); positivity) ?_
  have : ww e C₁ σ ≤ ww e C₂ σ := by
    unfold ww; apply sqrt_le_sqrt; nlinarith [p.dd_le σ]
  linarith

/-- For every shape the longitude of half a revolution, compared with `π`, changes in the same direction. -/
lemma mul_lag_le (p : Pair e S₁ C₁ S₂ C₂) : e * lag e C₁ π ≤ e * lag e C₂ π := by
  rcases le_total e 0 with he | he
  · exact mul_le_mul_of_nonpos_left (lag_antitone p he) he
  · exact mul_le_mul_of_nonneg_left (p.lag_le he) he

lemma lon_neg {S C : ℝ} (h : S ^ 2 + C ^ 2 = 1) (hS : 0 ≤ S) (x : ℝ) :
    lon e S C (-x) = -lon e S C x := by
  have := lon_mirror (e := e) h hS 0 x
  simpa using this

lemma rho_neg (t : ℝ) : rho C₁ C₂ (-t) = -rho C₁ C₂ t := by
  unfold rho; rw [sin_neg, mul_neg, arcsin_neg]

/-- While both geodesics move over the same latitudes, the longitude divided by the constant of Clairaut
grows faster for the flatter one. -/
lemma monotone_scaled (p : Pair e S₁ C₁ S₂ C₂) :
    Monotone fun t => S₁ * lon e S₂ C₂ t - S₂ * lon e S₁ C₁ (rho C₁ C₂ t) := by
  have hd : ∀ t, HasDerivAt (fun t => S₁ * lon e S₂ C₂ t - S₂ * lon e S₁ C₁ (rho C₁ C₂ t))
      (S₁ * S₂ * (ww e C₂ t / dd C₂ t) * (1 - rate C₁ C₂ t)) t := fun t => by
    have h1 := hasDerivAt_lon (e := e) p.circle₂ p.pos₂.le t
    have h2 := (hasDerivAt_lon (e := e) p.circle₁ p.nonneg₁ (rho C₁ C₂ t)).comp t (p.hasDerivAt_rho t)
    rw [p.same_ww, p.same_dd] at h2
    exact ((h1.const_mul S₁).fun_sub (h2.const_mul S₂)).congr_deriv (by ring)
  refine monotone_of_hasDerivAt_nonneg hd fun t => ?_
  have h1 := ww_pos (σ := t) p.circle₂ p.small
  have h2 := dd_pos (σ := t) p.circle₂ p.pos₂
  have h3 := abs_lt.1 (p.abs_rate t)
  have h4 := p.nonneg₁
  have h5 := p.pos₂
  have h6 : 0 ≤ 1 - rate C₁ C₂ t := by linarith
  simp only [Pi.zero_apply]
  positivity

/-- The longitude from one latitude over the northern vertex to another one. -/
noncomputable def over (e S β γ : ℝ) : ℝ := turn e S (northOf S) -
  lon e S (northOf S) (arcOf S β) - lon e S (northOf S) (arcOf S γ)

/-- **Comparison of two constants of Clairaut.** The excess of the longitude over `π`, divided by the
constant, decreases if the constant grows. -/
theorem over_antitone (he : e < 1) {β γ : ℝ} (h0 : 0 < S₁) (h12 : S₁ < S₂) (hβ : S₂ ≤ cos β)
    (hγ : S₂ ≤ cos γ) (hsum : 0 ≤ sin β + sin γ) :
    S₁ * (over e S₂ β γ - π) ≤ S₂ * (over e S₁ β γ - π) := by
  have h02 : 0 < S₂ := h0.trans h12
  have h2 : S₂ ≤ 1 := hβ.trans (cos_le_one β)
  have h1 : S₁ < 1 := h12.trans_le h2
  have p : Pair e S₁ (northOf S₁) S₂ (northOf S₂) :=
    ⟨northOf_sq h0.le h1.le, northOf_sq h02.le h2, h0.le, h12, northOf_pos h0.le h1, sqrt_nonneg _, he⟩
  have hmono := monotone_scaled p
  -- The arcs of both geodesics
  have arcs : ∀ {δ : ℝ}, S₂ ≤ cos δ → rho (northOf S₁) (northOf S₂) (arcOf S₂ δ) = arcOf S₁ δ := by
    intro δ hδ
    rcases h2.lt_or_eq with h3 | h3
    · have h4 := sin_arcOf h02.le h3 hδ
      unfold rho
      rw [div_mul_eq_mul_div, h4]; rfl
    · have h4 : sin δ = 0 := by
        have h5 := sin_sq_add_cos_sq δ
        have h6 := cos_le_one δ
        have h7 : cos δ = 1 := by linarith
        rw [h7] at h5
        exact pow_eq_zero_iff two_ne_zero |>.1 (by linarith)
      unfold rho arcOf
      rw [h4]; simp
  have hle : -arcOf S₂ γ ≤ arcOf S₂ β := by
    unfold arcOf
    rw [← arcsin_neg]
    refine arcsin_le_arcsin ?_
    rw [← neg_div]
    exact div_le_div_of_nonneg_right (by linarith) (sqrt_nonneg _)
  have h3 := hmono hle
  simp only [rho_neg, arcs hβ, arcs hγ, lon_neg p.circle₂ p.pos₂.le, lon_neg p.circle₁ p.nonneg₁] at h3
  have h4 : S₁ * (S₂ * (e * lag e (northOf S₁) π)) ≤ S₁ * (S₂ * (e * lag e (northOf S₂) π)) := by
    exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (mul_lag_le p) h02.le) h0.le
  unfold over turn
  nlinarith

end longitude

end Crossings
