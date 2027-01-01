import Crossings.Curve

/-!
# The equator

On an oblate ellipsoid a pass of a geodesic close to the equator is not longer than the equator
between its ends. A segment of the equator that covers more than half a revolution is therefore not
the only shortest path between its ends.
-/

open Real Set Filter Topology

namespace Crossings

variable {f e S C : ℝ}

/-- A pass is shorter than the part of the equator between its ends, by at least `π e (1 - S)² / 4`. -/
lemma half_add_le_turn (h : S ^ 2 + C ^ 2 = 1) (hS : 0 ≤ S) (h₀ : 0 ≤ e) (he : e < 1) :
    half e C + π * e * (1 - S) ^ 2 / 4 ≤ turn e S C := by
  have hS1 : S ≤ 1 := by nlinarith [sq_nonneg C]
  set r := √(1 - e * S)
  have hr : 0 ≤ r := sqrt_nonneg _
  have hr2 : r ^ 2 = 1 - e * S := sq_sqrt (by nlinarith)
  set κ := 1 / (1 + r)
  -- The difference is the integral of a function that is not negative
  have key : ∀ x, HasDerivAt (fun x => len e C x + e * S * lag e C x - x +
      κ * e * ((1 - S) ^ 2 / 2 * x + C ^ 2 / 2 * (sin x * cos x)))
      (-(e * ((dd C x - S) * (1 / (1 + ww e C x) - κ)))) x := by
    intro x
    have h1 := (((hasDerivAt_len (e := e) (C := C) x).fun_add
      ((hasDerivAt_lag (e := e) (C := C) x).const_mul (e * S))).fun_sub (hasDerivAt_id' x)).fun_add
      ((((hasDerivAt_id' x).const_mul ((1 - S) ^ 2 / 2)).fun_add
        (((hasDerivAt_sin x).fun_mul (hasDerivAt_cos x)).const_mul (C ^ 2 / 2))).const_mul (κ * e))
    refine h1.congr_deriv ?_
    have hw := ww_nonneg (e := e) (C := C) (σ := x)
    have hq := ww_sq (σ := x) h he
    have h2 : 1 + ww e C x ≠ 0 := by positivity
    have h3 : dd C x = (1 + S ^ 2) / 2 + C ^ 2 / 2 * (cos x ^ 2 - sin x ^ 2) := by
      have a := dd_eq (σ := x) h
      have b : dd C x = 1 - (C * sin x) ^ 2 := rfl
      linarith
    have h4 : ww e C x = 1 - e * dd C x / (1 + ww e C x) := by
      field_simp; linear_combination hq
    have h5 : ww e C x + e * S * (1 / (1 + ww e C x)) - 1 =
        -(e * ((dd C x - S) * (1 / (1 + ww e C x)))) := by
      nth_rewrite 1 [h4]; ring
    linear_combination h5 - κ * e * h3
  have anti : Antitone (fun x => len e C x + e * S * lag e C x - x +
      κ * e * ((1 - S) ^ 2 / 2 * x + C ^ 2 / 2 * (sin x * cos x))) := by
    refine antitone_of_hasDerivAt_nonpos key fun x => ?_
    have hw := ww_nonneg (e := e) (C := C) (σ := x)
    have hq := ww_sq (σ := x) h he
    have : 0 ≤ (dd C x - S) * (1 / (1 + ww e C x) - κ) := by
      rcases le_total S (dd C x) with hD | hD
      · refine mul_nonneg (by linarith) (sub_nonneg.2 (one_div_le_one_div_of_le (by positivity) ?_))
        have : ww e C x ≤ r := le_of_sq_le_sq (by rw [hq, hr2]; nlinarith) hr
        linarith
      · refine mul_nonneg_of_nonpos_of_nonpos (by linarith)
          (sub_nonpos.2 (one_div_le_one_div_of_le (by positivity) ?_))
        have : r ≤ ww e C x := le_of_sq_le_sq (by rw [hq, hr2]; nlinarith) hw
        linarith
    exact neg_nonpos.2 (mul_nonneg h₀ this)
  have hend := anti pi_pos.le
  simp only [len_zero, lag_zero, sin_zero, sin_pi, mul_zero, zero_mul, add_zero, sub_zero] at hend
  have h1 : 1 / 2 ≤ κ := by
    refine one_div_le_one_div_of_le (by positivity) ?_
    have : r ≤ 1 := sqrt_le_one.2 (by linarith [mul_nonneg h₀ hS])
    linarith
  have h2 := mul_le_mul_of_nonneg_right h1 (show 0 ≤ e * ((1 - S) ^ 2 / 2 * π) by positivity)
  unfold half turn
  linarith

/-- A pass is not longer than the part of the equator between its ends. -/
lemma half_le_turn (h : S ^ 2 + C ^ 2 = 1) (hS : 0 ≤ S) (h₀ : 0 ≤ e) (he : e < 1) :
    half e C ≤ turn e S C := by
  have h1 : 0 ≤ π * e * (1 - S) ^ 2 / 4 := by positivity
  linarith [half_add_le_turn h hS h₀ he]

/-- The longitude of a pass is close to that of the equator if the pass is. -/
lemma turn_le_sqrt (h : S ^ 2 + C ^ 2 = 1) (hS : 0 ≤ S) (h₀ : 0 ≤ e) (he : e < 1) :
    turn e S C ≤ π * √(1 - e * S ^ 2) := by
  have hS1 : S ≤ 1 := by nlinarith [sq_nonneg C]
  set r := √(1 - e * S ^ 2)
  have hr : 0 ≤ r := sqrt_nonneg _
  have hr2 : r ^ 2 = 1 - e * S ^ 2 := sq_sqrt (by nlinarith [sq_nonneg S])
  have h1 : π * (1 / (1 + r)) ≤ lag e C π := by
    have h2 : (∫ _ in (0 : ℝ)..π, 1 / (1 + r)) ≤ ∫ t in (0 : ℝ)..π, 1 / (1 + ww e C t) := by
      refine intervalIntegral.integral_mono_on pi_pos.le (continuous_const.intervalIntegrable _ _)
        (continuous_lag_rate.intervalIntegrable _ _) fun t _ => ?_
      have hw := ww_nonneg (e := e) (C := C) (σ := t)
      refine one_div_le_one_div_of_le (by positivity) ?_
      have : ww e C t ≤ r := le_of_sq_le_sq (by
        rw [ww_sq h he, hr2]; nlinarith [sq_le_dd (σ := t) h]) hr
      linarith
    rwa [intervalIntegral.integral_const, sub_zero, smul_eq_mul] at h2
  have h3 : 1 - e * S * (1 / (1 + r)) ≤ r := by
    rw [mul_one_div, sub_le_iff_le_add, ← sub_le_iff_le_add', le_div_iff₀ (by positivity)]
    nlinarith [mul_nonneg h₀ (mul_nonneg hS (sub_nonneg.2 hS1))]
  have h4 := mul_le_mul_of_nonneg_left h1 (mul_nonneg h₀ hS)
  unfold turn
  nlinarith [pi_pos]

/-- A segment of the equator with more than half a revolution is not the only shortest path. -/
theorem not_onlyShortest_of_equator {g : Geodesic} {u v : ℝ} (h₀ : 0 ≤ f) (hf : f < 1)
    (hC : g.C = 0) (h : u + π < v) : ¬ OnlyShortest f g u v := by
  intro hshort
  have he := ecc_lt_one hf
  have he0 := ecc_nonneg h₀ hf
  have hb : 0 < 1 - f := by linarith
  -- A geodesic close to the equator
  obtain ⟨a, ha0, ha1, hturn⟩ : ∃ a : ℝ, 0 < a ∧ a < π / 2 ∧
      π * √(1 - ecc f * sin a ^ 2) < (1 - f) * (v - u) := by
    have hcont : Continuous fun a => π * √(1 - ecc f * sin a ^ 2) := by fun_prop
    have h1 : π * √(1 - ecc f * sin (π / 2) ^ 2) < (1 - f) * (v - u) := by
      rw [sin_pi_div_two, show 1 - ecc f * 1 ^ 2 = (1 - f) ^ 2 by unfold ecc; ring, sqrt_sq hb.le]
      nlinarith
    have h2 := (hcont.tendsto (π / 2)).eventually (gt_mem_nhds h1)
    have h3 : ∀ᶠ a in 𝓝[<] (π / 2), 0 < a :=
      nhdsWithin_le_nhds (lt_mem_nhds (by linarith [pi_pos]))
    obtain ⟨a, ha⟩ := ((h2.filter_mono nhdsWithin_le_nhds).and (h3.and self_mem_nhdsWithin)).exists
    exact ⟨a, ha.2.1, ha.2.2, ha.1⟩
  let k : Geodesic := ⟨a, g.node + (1 - f) * u, ha0.le, ha1.le⟩
  have hkS : 0 < k.S := sin_pos_of_pos_of_lt_pi ha0 (by linarith [pi_pos])
  have hkC : 0 < k.C := cos_pos_of_mem_Ioo ⟨by linarith, ha1⟩
  set P := turn (ecc f) k.S k.C with hP
  have hP1 : P < (1 - f) * (v - u) := (turn_le_sqrt k.circle hkS.le he0 he).trans_lt hturn
  have hHP := half_le_turn k.circle hkS.le he0 he
  have hP0 : 0 < P := (half_pos k.circle he).trans_le hHP
  set m := u + P / (1 - f) with hm
  have hum : u < m := by have := div_pos hP0 hb; linarith
  have hmv : m < v := by
    have : P / (1 - f) < v - u := by rw [div_lt_iff₀ hb]; linarith
    linarith
  -- The pass runs from the arc `u` to the arc `m` of the equator
  set φ : ℝ → ℝ := fun t => (t - u) * (π / (m - u)) with hφdef
  have hmu : 0 < m - u := by linarith
  have hφ : Continuous φ := by fun_prop
  have hφu : φ u = 0 := by simp [hφdef]
  have hφm : φ m = π := by simp only [hφdef]; field_simp
  have start : k.point f 0 = g.point f u := by
    obtain ⟨a0, a1, a2⟩ := point_of_equator hf hC u
    ext i
    fin_cases i
    · refine Eq.trans ?_ a0.symm
      simp [Geodesic.angle, lag_zero, k]
    · refine Eq.trans ?_ a1.symm
      simp [Geodesic.angle, lag_zero, k]
    · refine Eq.trans ?_ a2.symm
      simp
  have finish : k.point f π = g.point f m := by
    obtain ⟨a0, a1, a2⟩ := point_of_equator hf hC m
    obtain ⟨c0, c1⟩ := polar' k.circle hkS he k.node π
    have hd : dd k.C π = 1 := by simp [dd]
    have hx : k.node + lon (ecc f) k.S k.C π = g.node + (1 - f) * m := by
      rw [← turn_eq k.circle hkS he, hm]
      change g.node + (1 - f) * u + P = _
      field_simp
      ring
    rw [hd, hx, sqrt_one, one_mul] at c0
    rw [hd, hx, sqrt_one, one_mul] at c1
    ext i
    fin_cases i
    · exact c0.trans a0.symm
    · exact c1.trans a1.symm
    · refine Eq.trans ?_ a2.symm
      simp
  set c : ℝ → Space := fun t => if t ≤ m then k.point f (φ t) else g.point f t with hcdef
  have hcc : Continuous c := by
    refine Continuous.if_le ((continuous_point k f).comp hφ) (continuous_point g f) continuous_id
      continuous_const ?_
    rintro t (rfl : t = m)
    rw [hφm, finish]
  have hpath : IsPath f c u v (g.point f u) (g.point f v) := by
    refine ⟨by linarith, hcc.continuousOn, fun t _ => ?_, ?_, ?_⟩
    · simp only [hcdef]
      split_ifs
      · exact k.point_mem hf _
      · exact g.point_mem hf _
    · simp only [hcdef]; rw [if_pos hum.le, hφu, start]
    · simp only [hcdef]; rw [if_neg (not_le.2 hmv)]
  -- It is not longer
  have split : ∀ d : ℝ → Space, eVariationOn d (Icc u v) =
      eVariationOn d (Icc u m) + eVariationOn d (Icc m v) := fun d => by
    have := eVariationOn.Icc_add_Icc d (s := univ) hum.le hmv.le (mem_univ _)
    simpa only [univ_inter] using this.symm
  have hle : eVariationOn c (Icc u v) ≤ eVariationOn (g.point f) (Icc u v) := by
    rw [split, split]
    refine add_le_add ?_ (le_of_eq (eVariationOn.congr fun t ht => ?_))
    · have h1 : eVariationOn c (Icc u m) = eVariationOn (k.point f ∘ φ) (Icc u m) :=
        eVariationOn.congr fun t ht => if_pos ht.2
      have h2 : MonotoneOn φ (Icc u m) := fun x _ y _ hxy =>
        mul_le_mul_of_nonneg_right (by linarith) (by positivity)
      have h3 : φ '' Icc u m ⊆ Icc 0 π := by
        rintro _ ⟨t, ht, rfl⟩
        exact ⟨hφu ▸ h2 (left_mem_Icc.2 hum.le) ht ht.1, hφm ▸ h2 ht (right_mem_Icc.2 hum.le) ht.2⟩
      rw [h1, eVariationOn.comp_eq_of_monotoneOn _ _ h2]
      refine (eVariationOn.mono _ h3).trans ?_
      rw [k.eVariationOn_point hf pi_pos.le, g.eVariationOn_point hf hum.le]
      refine ENNReal.ofReal_le_ofReal ?_
      have h4 : g.length f m - g.length f u = P := by
        unfold Geodesic.length
        rw [len_sub, hC, intervalIntegral.integral_congr fun t _ => ww_of_equator hf t,
          intervalIntegral.integral_const, smul_eq_mul, hm]
        field_simp; ring
      rw [h4]
      unfold Geodesic.length
      rw [len_zero, sub_zero]
      exact hHP
    · rcases ht.1.eq_or_lt with h1 | h1
      · subst h1
        simp only [hcdef]; rw [if_pos le_rfl, hφm, finish]
      · exact if_neg (not_le.2 h1)
  refine absurd (hshort c u v hpath ?_) (not_lt.2 hle)
  -- It leaves the equator
  rintro ⟨χ, -, -, -, -, hχ⟩
  have ht : (u + m) / 2 ∈ Icc u v := ⟨by linarith, by linarith⟩
  have h1 := congrFun (congrArg (·.ofLp) (hχ _ ht)) 2
  have h2 : φ ((u + m) / 2) = π / 2 := by simp only [hφdef]; field_simp; ring
  have h3 : c ((u + m) / 2) = k.point f (π / 2) := by
    simp only [hcdef]; rw [if_pos (by linarith), h2]
  rw [h3] at h1
  simp only [Geodesic.point_two, hC, sin_pi_div_two, zero_mul, mul_zero, mul_one] at h1
  exact absurd h1 (mul_pos hb hkC).ne'

end Crossings
