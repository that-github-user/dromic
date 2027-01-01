import Crossings.Main

/-!
# The distance between two crossings: all geodesics

This file adds the meridians and the equator, and it combines all cases.
-/

open Real Set

namespace Crossings

variable {g₁ g₂ : Geodesic} {f : ℝ}

/-! ### Meridians -/

/-- Two different meridians meet only at the poles. -/
lemma cos_eq_zero_of_meridians (hf : f < 1) (h₁ : g₁.S = 0) (h₂ : g₂.S = 0)
    (hne : g₁.track f ≠ g₂.track f) {σ₁ σ₂ : ℝ} (hQ : g₁.point f σ₁ = g₂.point f σ₂) :
    cos σ₁ = 0 := by
  by_contra hc
  have hS : g₁.S = g₂.S := h₁.trans h₂.symm
  have hC := C_eq hS
  have hC1 : g₁.C = 1 := by
    have := g₁.circle
    rw [h₁] at this
    nlinarith [g₁.C_nonneg]
  have hd : 0 < dd g₁.C σ₁ := by
    rw [dd_eq' g₁.circle, h₁]
    positivity
  obtain ⟨h0, h1, h⟩ := (point_eq_iff hf).1 hQ
  rw [← hC, hC1, one_mul, one_mul] at h
  obtain ⟨j, hj | hj⟩ := sin_eq_sin_iff.1 h
  · refine hne (track_eq_of_shift (j := j) hf hS hd ?_)
    rw [hQ, hj]; congr 1; push_cast; ring
  · -- The second meridian runs in the opposite direction
    have hj' : σ₂ = (2 * j + 1 : ℤ) * π - σ₁ := by rw [hj]; push_cast; ring
    simp only [Geodesic.angle, h₁, h₂, mul_zero, zero_mul, sub_zero, add_zero] at h0 h1
    rw [hj', cos_mirror] at h0 h1
    have h2 : cos g₁.node = -cos g₂.node := by
      apply mul_left_cancel₀ hc; linear_combination h0
    have h3 : sin g₁.node = -sin g₂.node := by
      apply mul_left_cancel₀ hc; linear_combination h1
    have same : ∀ x, g₁.point f x = g₂.point f ((2 * j + 1 : ℤ) * π - x) := by
      intro x
      refine (point_eq_iff hf).2 ⟨?_, ?_, ?_⟩
      · simp only [Geodesic.angle, h₁, h₂, mul_zero, zero_mul, sub_zero]
        rw [cos_mirror, h2]; ring
      · simp only [Geodesic.angle, h₁, h₂, mul_zero, zero_mul, sub_zero]
        rw [cos_mirror, h3]; ring
      · rw [sin_mirror, hC]
    apply hne
    apply Subset.antisymm
    · rintro _ ⟨x, rfl⟩
      exact ⟨_, (same x).symm⟩
    · rintro _ ⟨x, rfl⟩
      exact ⟨(2 * j + 1 : ℤ) * π - x, by rw [same]; congr 1; ring⟩

/-- Two poles on a meridian are whole half revolutions apart. -/
lemma exists_half_turns {q r : ℝ} (hq : cos q = 0) (hr : cos r = 0) :
    ∃ m : ℤ, r = m * π + q ∧ sin r = (-1) ^ m * sin q := by
  obtain ⟨i, hi⟩ := cos_eq_zero_iff.1 hq
  obtain ⟨j, hj⟩ := cos_eq_zero_iff.1 hr
  have h : r = (j - i : ℤ) * π + q := by rw [hi, hj]; push_cast; ring
  exact ⟨j - i, h, by rw [h, add_comm, sin_add_int_mul_pi]⟩

lemma distance_of_meridians (hf : f < 1) (h₁ : g₁.S = 0) (h₂ : g₂.S = 0)
    (hne : g₁.track f ≠ g₂.track f) {q₁ q₂ r₁ r₂ : ℝ}
    (hQ : g₁.point f q₁ = g₂.point f q₂) (hR : g₁.point f r₁ = g₂.point f r₂)
    (hQR : (q₁, q₂) ≠ (r₁, r₂)) :
    g₁.halfLength f + g₂.halfLength f ≤
      |g₁.length f r₁ - g₁.length f q₁| + |g₂.length f r₂ - g₂.length f q₂| := by
  have hC := C_eq (h₁.trans h₂.symm)
  have hC1 : g₁.C = 1 := by
    have := g₁.circle
    rw [h₁] at this
    nlinarith [g₁.C_nonneg]
  obtain ⟨m, hm, sm⟩ := exists_half_turns (cos_eq_zero_of_meridians hf h₁ h₂ hne hQ)
    (cos_eq_zero_of_meridians hf h₁ h₂ hne hR)
  obtain ⟨n, hn, sn⟩ := exists_half_turns
    (cos_eq_zero_of_meridians hf h₂ h₁ hne.symm hQ.symm)
    (cos_eq_zero_of_meridians hf h₂ h₁ hne.symm hR.symm)
  have hH := half_pos (e := ecc f) g₁.circle (ecc_lt_one hf)
  have a1 := ((point_eq_iff hf).1 hQ).2.2
  have a2 := ((point_eq_iff hf).1 hR).2.2
  rw [← hC, hC1, one_mul, one_mul] at a1 a2
  have hq0 : sin q₁ ≠ 0 := by
    have h1 := cos_eq_zero_of_meridians hf h₁ h₂ hne hQ
    have h2 := sin_sq_add_cos_sq q₁
    rw [h1] at h2
    intro h3
    rw [h3] at h2; norm_num at h2
  -- Both numbers of half revolutions are even, or both are odd
  have hpar : (-1 : ℝ) ^ m = (-1) ^ n := by
    apply mul_right_cancel₀ hq0
    rw [← sm, a2, sn, a1]
  have heven : Even m ↔ Even n := by
    rcases Int.even_or_odd m with hm1 | hm1 <;> rcases Int.even_or_odd n with hn1 | hn1
    · simp [hm1, hn1]
    · rw [hm1.neg_one_zpow, hn1.neg_one_zpow] at hpar; norm_num at hpar
    · rw [hm1.neg_one_zpow, hn1.neg_one_zpow] at hpar; norm_num at hpar
    · simp [Int.not_even_iff_odd.2 hm1, Int.not_even_iff_odd.2 hn1]
  have h2 : 2 ≤ |m| + |n| := by
    have h0 : ¬(m = 0 ∧ n = 0) := by
      rintro ⟨rfl, rfl⟩
      exact hQR (Prod.ext (by simpa using hm.symm) (by simpa using hn.symm))
    rcases eq_or_ne m 0 with rfl | hm0
    · obtain ⟨l, hl⟩ := heven.1 (by simp)
      have : l ≠ 0 := by rintro rfl; exact h0 ⟨rfl, by simpa using hl⟩
      have := Int.one_le_abs this
      rw [hl, ← two_mul, abs_mul]; simp; omega
    · rcases eq_or_ne n 0 with rfl | hn0
      · obtain ⟨l, hl⟩ := heven.2 (by simp)
        have : l ≠ 0 := by rintro rfl; exact h0 ⟨by simpa using hl, rfl⟩
        have := Int.one_le_abs this
        rw [hl, ← two_mul, abs_mul]; simp; omega
      · have := Int.one_le_abs hm0
        have := Int.one_le_abs hn0
        omega
  have h3 : (2 : ℝ) ≤ |(m : ℝ)| + |(n : ℝ)| := by exact_mod_cast h2
  unfold Geodesic.halfLength Geodesic.length
  rw [← hC, hm, hn, len_shift, len_shift, add_sub_cancel_right, add_sub_cancel_right, abs_mul,
    abs_mul, abs_of_pos hH]
  nlinarith

/-! ### The equator -/

lemma S_of_equator {g : Geodesic} (h : g.C = 0) : g.S = 1 := by
  have := g.circle
  rw [h] at this
  nlinarith [g.S_nonneg]

lemma ww_of_equator (hf : f < 1) (x : ℝ) : ww (ecc f) 0 x = 1 - f := by
  unfold ww dd ecc
  rw [show 1 - f * (2 - f) * (1 - (0 * sin x) ^ 2) = (1 - f) ^ 2 by ring]
  exact sqrt_sq (by linarith)

/-- The equator is a circle. The longitude of the point at the arc `x` is `node + (1 - f) x`. -/
lemma point_of_equator (hf : f < 1) {g : Geodesic} (h : g.C = 0) (x : ℝ) :
    g.point f x 0 = cos (g.node + (1 - f) * x) ∧ g.point f x 1 = sin (g.node + (1 - f) * x) ∧
      g.point f x 2 = 0 := by
  have h1 : 1 + (1 - f) ≠ 0 := by linarith
  have hlag : lag (ecc f) 0 x = x / (1 + (1 - f)) := by
    simp [lag, ww_of_equator hf, div_eq_mul_inv]
  have ha : x + g.angle f x = g.node + (1 - f) * x := by
    unfold Geodesic.angle ecc
    rw [S_of_equator h, h]
    change x + (g.node - f * (2 - f) * 1 * lag (ecc f) 0 x) = _
    rw [hlag]
    field_simp
    ring
  simp only [Geodesic.point_zero, Geodesic.point_one, Geodesic.point_two, S_of_equator h, h, ← ha]
  refine ⟨?_, ?_, by ring⟩
  · rw [cos_add]; ring
  · rw [sin_add]; ring

/-- The equator has only one track. -/
lemma track_of_equator (hf : f < 1) (h₁ : g₁.C = 0) (h₂ : g₂.C = 0) : g₁.track f = g₂.track f := by
  have hw : 1 - f ≠ 0 := by linarith
  have sub : ∀ {g g' : Geodesic}, g.C = 0 → g'.C = 0 → g.track f ⊆ g'.track f := by
    rintro g g' h h' _ ⟨x, rfl⟩
    refine ⟨x + (g.node - g'.node) / (1 - f), ?_⟩
    have hx : g'.node + (1 - f) * (x + (g.node - g'.node) / (1 - f)) = g.node + (1 - f) * x := by
      field_simp; ring
    obtain ⟨a0, a1, a2⟩ := point_of_equator hf h x
    obtain ⟨b0, b1, b2⟩ := point_of_equator hf h' (x + (g.node - g'.node) / (1 - f))
    rw [hx] at b0 b1
    ext i
    fin_cases i
    · exact b0.trans a0.symm
    · exact b1.trans a1.symm
    · exact b2.trans a2.symm
  exact Subset.antisymm (sub h₁ h₂) (sub h₂ h₁)

/-! ### All geodesics -/

/-- **Distance between two crossings.** Let two different geodesics on an oblate ellipsoid or on the
sphere meet in the arcs `q₁`, `q₂` and in the arcs `r₁`, `r₂`. Then the lengths between these two
crossings along both geodesics are together at least as long as half a revolution of each. -/
theorem distance (h₀ : 0 ≤ f) (hf : f < 1) (hne : g₁.track f ≠ g₂.track f) {q₁ q₂ r₁ r₂ : ℝ}
    (hQ : g₁.point f q₁ = g₂.point f q₂) (hR : g₁.point f r₁ = g₂.point f r₂)
    (hQR : (q₁, q₂) ≠ (r₁, r₂)) :
    g₁.halfLength f + g₂.halfLength f ≤
      |g₁.length f r₁ - g₁.length f q₁| + |g₂.length f r₂ - g₂.length f q₂| := by
  rcases lt_trichotomy g₁.S g₂.S with h | h | h
  · exact distance_of_lt h₀ hf h hQ hR hQR
  · rcases g₁.S_nonneg.eq_or_lt with h0 | hpos
    · exact distance_of_meridians hf h0.symm (h ▸ h0.symm) hne hQ hR hQR
    · rcases g₁.C_nonneg.eq_or_lt with hC | hC
      · exact absurd (track_of_equator hf hC.symm ((C_eq h).symm.trans hC.symm)) hne
      · exact distance_of_eq hf h₀ h hne hC hpos hQ hR hQR
  · have := distance_of_lt h₀ hf h hQ.symm hR.symm (fun heq => hQR (by
      have h1 := congrArg Prod.fst heq
      have h2 := congrArg Prod.snd heq
      exact Prod.ext h2 h1))
    linarith

/-- Half a revolution is not shorter than on the equator. -/
theorem halfLength_ge (g : Geodesic) (h₀ : 0 ≤ f) (hf : f < 1) : π * (1 - f) ≤ g.halfLength f := by
  have h1 : ∀ σ ∈ Icc (0 : ℝ) π, (1 - f) ≤ ww (ecc f) g.C σ := fun σ _ => by
    apply le_sqrt_of_sq_le
    have h2 := dd_le_one (C := g.C) (σ := σ)
    have h3 := ecc_nonneg h₀ hf
    have h4 : (1 - f) ^ 2 = 1 - ecc f := by unfold ecc; ring
    rw [h4]; nlinarith
  have h2 : (∫ _ in (0 : ℝ)..π, (1 - f)) ≤ ∫ σ in (0 : ℝ)..π, ww (ecc f) g.C σ :=
    intervalIntegral.integral_mono_on pi_pos.le (continuous_const.intervalIntegrable _ _)
      (continuous_ww.intervalIntegrable _ _) h1
  rw [intervalIntegral.integral_const, sub_zero, smul_eq_mul] at h2
  exact h2

/-- **Spacing.** Two different crossings are never closer to each other than `2 π b`. -/
theorem spacing (h₀ : 0 ≤ f) (hf : f < 1) (hne : g₁.track f ≠ g₂.track f) {q₁ q₂ r₁ r₂ : ℝ}
    (hQ : g₁.point f q₁ = g₂.point f q₂) (hR : g₁.point f r₁ = g₂.point f r₂)
    (hQR : (q₁, q₂) ≠ (r₁, r₂)) :
    2 * π * (1 - f) ≤ |g₁.length f r₁ - g₁.length f q₁| + |g₂.length f r₂ - g₂.length f q₂| := by
  linarith [distance h₀ hf hne hQ hR hQR, halfLength_ge g₁ h₀ hf, halfLength_ge g₂ h₀ hf]

/-- **Test for the closest crossing.** A crossing whose distance from the given positions `s₁` and
`s₂` is at most `π b` is a closest one. -/
theorem closest (h₀ : 0 ≤ f) (hf : f < 1) (hne : g₁.track f ≠ g₂.track f) {q₁ q₂ r₁ r₂ : ℝ}
    (hQ : g₁.point f q₁ = g₂.point f q₂) (hR : g₁.point f r₁ = g₂.point f r₂) (s₁ s₂ : ℝ)
    (hd : |g₁.length f q₁ - s₁| + |g₂.length f q₂ - s₂| ≤ π * (1 - f)) :
    |g₁.length f q₁ - s₁| + |g₂.length f q₂ - s₂| ≤
      |g₁.length f r₁ - s₁| + |g₂.length f r₂ - s₂| := by
  by_cases hQR : (q₁, q₂) = (r₁, r₂)
  · have h1 := congrArg Prod.fst hQR
    have h2 := congrArg Prod.snd hQR
    simp only at h1 h2
    rw [h1, h2]
  · have h1 := spacing h₀ hf hne hQ hR hQR
    have h2 := abs_sub_le (g₁.length f r₁) s₁ (g₁.length f q₁)
    have h3 := abs_sub_le (g₂.length f r₂) s₂ (g₂.length f q₂)
    rw [abs_sub_comm s₁] at h2
    rw [abs_sub_comm s₂] at h3
    linarith

end Crossings
