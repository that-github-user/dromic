import Crossings.Numbering

/-!
# The distance between two crossings

The ways along both geodesics from one crossing to another are together at least as long as half a
revolution of each geodesic.
-/

open Real Set intervalIntegral

namespace Crossings

/-! ### Half a revolution -/

namespace Pair

variable {e S₁ C₁ S₂ C₂ : ℝ} (p : Pair e S₁ C₁ S₂ C₂)
include p

lemma dd_le (σ : ℝ) : dd C₁ σ ≤ dd C₂ σ := by
  unfold dd; nlinarith [sq_nonneg (sin σ), p.sq_less]

lemma ww_le (he : 0 ≤ e) (σ : ℝ) : ww e C₂ σ ≤ ww e C₁ σ := by
  unfold ww; apply sqrt_le_sqrt; nlinarith [p.dd_le σ]

/-- Half a revolution of the steeper geodesic is longer. -/
lemma half_le (he : 0 ≤ e) : half e C₂ ≤ half e C₁ :=
  integral_mono_on pi_pos.le (continuous_ww.intervalIntegrable _ _)
    (continuous_ww.intervalIntegrable _ _) fun σ _ => p.ww_le he σ

lemma lag_le (he : 0 ≤ e) : lag e C₁ π ≤ lag e C₂ π :=
  integral_mono_on pi_pos.le (continuous_lag_rate.intervalIntegrable _ _)
    (continuous_lag_rate.intervalIntegrable _ _) fun σ _ =>
      one_div_le_one_div_of_le (by have := ww_nonneg (e := e) (C := C₂) (σ := σ); positivity)
        (by linarith [p.ww_le he σ])

omit p in
lemma lag_nonneg (C : ℝ) : 0 ≤ lag e C π :=
  integral_nonneg pi_pos.le fun σ _ => by
    have := ww_nonneg (e := e) (C := C) (σ := σ); positivity

/-- Half a revolution of the steeper geodesic has the larger longitude. -/
lemma turn_le (he : 0 ≤ e) : turn e S₂ C₂ ≤ turn e S₁ C₁ := by
  have h1 := p.lag_le he
  have h2 := lag_nonneg (e := e) C₁
  have h3 : S₁ * lag e C₁ π ≤ S₂ * lag e C₂ π :=
    mul_le_mul p.less.le h1 h2 p.pos₂.le
  unfold turn; nlinarith

lemma turn_le_pi (he : 0 ≤ e) : turn e S₁ C₁ ≤ π := by
  have := mul_nonneg (mul_nonneg he p.nonneg₁) (lag_nonneg (e := e) C₁)
  unfold turn; linarith

/-- **Half a revolution.** The steeper geodesic is longer by at most `S₂ (π - P₂)`. -/
theorem half_le_add (he : 0 ≤ e) : half e C₁ ≤ half e C₂ + S₂ * (π - turn e S₂ C₂) := by
  -- Both sides are integrals of `1 - e C² cos² / (1 + w)`, apart from a term with `S₁`
  have form : ∀ {S C : ℝ}, S ^ 2 + C ^ 2 = 1 → half e C + S * (π - turn e S C) =
      ∫ σ in (0 : ℝ)..π, (1 - e * ((C * cos σ) ^ 2 / (1 + ww e C σ))) := by
    intro S C h
    have hi1 : IntervalIntegrable (ww e C) MeasureTheory.volume 0 π :=
      continuous_ww.intervalIntegrable _ _
    have hi2 : IntervalIntegrable (fun t => e * S ^ 2 * (1 / (1 + ww e C t))) MeasureTheory.volume 0 π :=
      (continuous_const.mul continuous_lag_rate).intervalIntegrable _ _
    have h1 : half e C + S * (π - turn e S C) =
        (∫ σ in (0 : ℝ)..π, ww e C σ) + ∫ σ in (0 : ℝ)..π, e * S ^ 2 * (1 / (1 + ww e C σ)) := by
      rw [integral_const_mul]; unfold half len turn lag; ring
    rw [h1, ← integral_add hi1 hi2]
    refine integral_congr fun σ _ => ?_
    have hq := ww_sq (σ := σ) h p.small
    have h4 : 1 + ww e C σ ≠ 0 := by
      have := ww_nonneg (e := e) (C := C) (σ := σ); positivity
    rw [dd_eq h] at hq
    field_simp
    linear_combination hq
  have h1 := form p.circle₁
  have h2 := form p.circle₂
  have h3 : 0 ≤ S₁ * (π - turn e S₁ C₁) := mul_nonneg p.nonneg₁ (by linarith [p.turn_le_pi he])
  have cont : ∀ C : ℝ, Continuous fun σ => 1 - e * ((C * cos σ) ^ 2 / (1 + ww e C σ)) := fun C =>
    continuous_const.sub (continuous_const.mul (((continuous_const.mul continuous_cos).pow 2).div
      (continuous_const.add continuous_ww) fun σ => by
        have := ww_nonneg (e := e) (C := C) (σ := σ); positivity))
  have h4 : (∫ σ in (0 : ℝ)..π, (1 - e * ((C₁ * cos σ) ^ 2 / (1 + ww e C₁ σ)))) ≤
      ∫ σ in (0 : ℝ)..π, (1 - e * ((C₂ * cos σ) ^ 2 / (1 + ww e C₂ σ))) := by
    refine integral_mono_on pi_pos.le ((cont C₁).intervalIntegrable _ _)
      ((cont C₂).intervalIntegrable _ _) fun σ _ => ?_
    have hw1 := ww_pos (σ := σ) p.circle₁ p.small
    have hw2 := ww_pos (σ := σ) p.circle₂ p.small
    have hq1 := ww_sq (σ := σ) p.circle₁ p.small
    have hq2 := ww_sq (σ := σ) p.circle₂ p.small
    -- `w / C²` decreases when `C²` grows
    have key : C₂ ^ 2 * ww e C₁ σ ≤ C₁ ^ 2 * ww e C₂ σ := by
      apply le_of_sq_le_sq _ (by positivity)
      have hs := sq_nonneg (sin σ)
      have hl := p.sq_less
      have h0 := sq_nonneg C₂
      have h5 : (C₂ ^ 2) ^ 2 ≤ (C₁ ^ 2) ^ 2 := pow_le_pow_left₀ h0 hl.le 2
      have h6 : 0 ≤ C₁ ^ 2 * C₂ ^ 2 * (C₁ ^ 2 - C₂ ^ 2) * (e * sin σ ^ 2) := by
        have : 0 ≤ C₁ ^ 2 - C₂ ^ 2 := by linarith
        positivity
      have h7 : 0 ≤ (1 - e) * ((C₁ ^ 2) ^ 2 - (C₂ ^ 2) ^ 2) :=
        mul_nonneg (by linarith [p.small]) (by linarith)
      rw [mul_pow, mul_pow, hq1, hq2]
      unfold dd
      nlinarith
    have key2 : (C₂ * cos σ) ^ 2 / (1 + ww e C₂ σ) ≤ (C₁ * cos σ) ^ 2 / (1 + ww e C₁ σ) := by
      rw [div_le_div_iff₀ (by positivity) (by positivity)]
      have hc := sq_nonneg (cos σ)
      have : C₂ ^ 2 * (1 + ww e C₁ σ) ≤ C₁ ^ 2 * (1 + ww e C₂ σ) := by nlinarith [p.sq_less]
      nlinarith [mul_le_mul_of_nonneg_left this hc]
    nlinarith [mul_le_mul_of_nonneg_left key2 he]
  linarith

/-! ### Whole revolutions of geodesic 2 -/

omit p in
lemma rho_shift (j : ℤ) (t : ℝ) : rho C₁ C₂ (t + 2 * π * j) = rho C₁ C₂ t := by
  unfold rho
  rw [show t + 2 * π * j = t + j * (2 * π) by ring, sin_add_int_mul_two_pi]

omit p in
lemma len_revolution (j : ℤ) (t : ℝ) :
    len e C₂ (t + 2 * π * j) = len e C₂ t + 2 * j * half e C₂ := by
  have := len_shift (e := e) (C := C₂) (2 * j) t
  push_cast at this
  rw [show t + 2 * π * j = 2 * j * π + t by ring, this]; ring

lemma gap_revolution (j : ℤ) (t : ℝ) :
    gap e S₁ C₁ S₂ C₂ (t + 2 * π * j) = gap e S₁ C₁ S₂ C₂ t + 2 * j * turn e S₂ C₂ := by
  have := lon_shift (e := e) p.circle₂ p.pos₂.le (2 * j) t
  push_cast at this
  unfold gap
  rw [rho_shift, show t + 2 * π * j = 2 * j * π + t by ring, this,
    turn_eq p.circle₂ p.pos₂ p.small]
  ring

/-- Geodesic 1 stays on half a revolution, so its length changes by at most `H₁`. -/
lemma abs_len_rho (t u : ℝ) : |len e C₁ (rho C₁ C₂ u) - len e C₁ (rho C₁ C₂ t)| ≤ half e C₁ := by
  have h1 := p.rho_mem t
  have h2 := p.rho_mem u
  have hm := (strictMono_len (e := e) p.circle₁ p.small).monotone
  have h3 := len_shift (e := e) (C := C₁) 1 (-(π / 2))
  rw [show ((1 : ℤ) : ℝ) * π + -(π / 2) = π / 2 by push_cast; ring] at h3
  have a1 := hm h1.1.le
  have a2 := hm h1.2.le
  have a3 := hm h2.1.le
  have a4 := hm h2.2.le
  push_cast at h3
  rw [abs_le]; constructor <;> linarith

/-- **The distance between two crossings** with the numbers `n`, `k` and `n + m`, `k + κ`. -/
theorem distance_of_numbers (he : 0 ≤ e) {t u : ℝ} {m κ : ℤ}
    (h : gap e S₁ C₁ S₂ C₂ u - gap e S₁ C₁ S₂ C₂ t =
      2 * π * κ + m * (turn e S₁ C₁ + turn e S₂ C₂))
    (hm : 0 < m ∨ m = 0 ∧ 0 < κ) :
    half e C₁ + half e C₂ ≤
      |m * half e C₁ + (len e C₁ (rho C₁ C₂ u) - len e C₁ (rho C₁ C₂ t))| +
        |len e C₂ u - len e C₂ t - m * half e C₂| := by
  have hH := p.half_le he
  have hP := p.turn_le he
  have hP1 := p.turn_le_pi he
  have hpi := pi_pos
  have hH1 := half_pos (e := e) p.circle₁ p.small
  have hH2 := half_pos (e := e) p.circle₂ p.small
  set H₁ := half e C₁
  set H₂ := half e C₂
  set P₁ := turn e S₁ C₁
  set P₂ := turn e S₂ C₂
  set r := len e C₁ (rho C₁ C₂ u) - len e C₁ (rho C₁ C₂ t) with hr
  set l := len e C₂ u - len e C₂ t with hl
  -- If the longitude grows by at least that of `j` revolutions, so do the lengths
  have up : ∀ j : ℤ, 2 * j * P₂ ≤ gap e S₁ C₁ S₂ C₂ u - gap e S₁ C₁ S₂ C₂ t →
      t + 2 * π * j ≤ u := fun j hj => by
    refine p.strictMono_gap.le_iff_le.1 ?_
    rw [p.gap_revolution]; linarith
  have down : ∀ j : ℤ, gap e S₁ C₁ S₂ C₂ u - gap e S₁ C₁ S₂ C₂ t ≤ 2 * j * P₂ →
      u ≤ t + 2 * π * j := fun j hj => by
    refine p.strictMono_gap.le_iff_le.1 ?_
    rw [p.gap_revolution]; linarith
  rcases hm with hm | ⟨rfl, hκ⟩
  · by_cases h3 : 3 ≤ m
    · -- (iii) Geodesic 1 makes at least one revolution
      have h4 := abs_le.1 (p.abs_len_rho (e := e) t u)
      have h5 : (3 : ℝ) ≤ m := by exact_mod_cast h3
      have h7 := le_abs_self (m * H₁ + r)
      have h8 := abs_nonneg (l - m * H₂)
      nlinarith
    · have hm12 : m = 1 ∨ m = 2 := by omega
      rcases le_or_gt 0 κ with hκ | hκ
      · -- (i) The sum of both lengths
        have h4 : (0 : ℝ) ≤ κ := by exact_mod_cast hκ
        have h5 : t + 2 * π * m ≤ u := up m (by
          rw [h]; rcases hm12 with rfl | rfl <;> push_cast <;> nlinarith)
        have h6 := p.strictMono_sum.monotone h5
        simp only [len_revolution, rho_shift] at h6
        have h7 := le_abs_self (m * H₁ + r)
        have h8 := le_abs_self (l - m * H₂)
        rcases hm12 with rfl | rfl <;> push_cast at * <;> linarith
      · -- (ii) The difference of both lengths
        have h4 : (κ : ℝ) ≤ -1 := by exact_mod_cast (by omega : κ ≤ -1)
        have h5 : u ≤ t + 2 * π * ((m - 1 : ℤ) : ℝ) := down (m - 1) (by
          rw [h]; rcases hm12 with rfl | rfl <;> push_cast <;> nlinarith)
        have h6 := p.strictMono_difference.monotone h5
        simp only [len_revolution, rho_shift] at h6
        have h7 := le_abs_self (m * H₁ + r)
        have h8 := neg_le_abs (l - m * H₂)
        rcases hm12 with rfl | rfl <;> push_cast at * <;> linarith
  · -- (iv) Geodesic 2 gains a revolution
    have h4 : (1 : ℝ) ≤ κ := by exact_mod_cast hκ
    push_cast at h
    have h5 : 2 * π ≤ gap e S₁ C₁ S₂ C₂ u - gap e S₁ C₁ S₂ C₂ t := by rw [h]; nlinarith
    have h6 : t + 2 * π * ((1 : ℤ) : ℝ) ≤ u := up 1 (by push_cast; linarith)
    have h7 := p.monotone_slack h6
    simp only [len_revolution, p.gap_revolution] at h7
    have h8 := p.half_le_add he
    have h9 := le_abs_self (l - ((0 : ℤ) : ℝ) * H₂)
    have h10 := abs_nonneg (((0 : ℤ) : ℝ) * H₁ + r)
    have h11 := p.pos₂
    push_cast at *
    nlinarith

end Pair

end Crossings
