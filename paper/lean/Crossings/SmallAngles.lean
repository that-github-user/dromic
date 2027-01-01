import Crossings.Passes

/-!
# Small angles

All longitudes count from the starts of two passes through the same hemisphere. For two points with the same
latitude the difference `Ω` of the longitudes on the sphere is then close to the difference `Λ` on the ellipsoid.
If `θ` is the angle between both great circles after one of them has been turned about the axis until the two
points coincide, then `|Ω - Λ| ≤ π f sin θ / √(1 - (S₁² + S₂²) / 2)`. The error is small together with the angle.
-/

open Real Set intervalIntegral

namespace Crossings

/-! ### The planes of two great circles

With `s = S₁ S₂`, `p = C₁ C₂`, and `X = sin² (Ω / 2)` the angle satisfies `cos θ = s + p (1 - 2 X)`. -/

section planes

variable {S₁ C₁ S₂ C₂ X : ℝ}

lemma planes_mean (h1 : S₁ ^ 2 + C₁ ^ 2 = 1) (h2 : S₂ ^ 2 + C₂ ^ 2 = 1) :
    (S₁ ^ 2 + S₂ ^ 2) / 2 = (1 + (S₁ * S₂) ^ 2 - (C₁ * C₂) ^ 2) / 2 := by
  have a1 : C₁ ^ 2 = 1 - S₁ ^ 2 := by linarith
  have a2 : C₂ ^ 2 = 1 - S₂ ^ 2 := by linarith
  rw [mul_pow C₁, a1, a2]; ring

lemma planes_le (h1 : S₁ ^ 2 + C₁ ^ 2 = 1) (h2 : S₂ ^ 2 + C₂ ^ 2 = 1) : S₁ * S₂ + C₁ * C₂ ≤ 1 := by
  nlinarith [sq_nonneg (S₁ - S₂), sq_nonneg (C₁ - C₂)]

/-- The angle is at least a multiple of `|sin (Ω / 2)|`. -/
lemma planes_near (h1 : S₁ ^ 2 + C₁ ^ 2 = 1) (h2 : S₂ ^ 2 + C₂ ^ 2 = 1) (s1 : 0 ≤ S₁) (s2 : 0 ≤ S₂)
    (c1 : 0 ≤ C₁) (c2 : 0 ≤ C₂) (hX : 0 ≤ X) (hX' : X ≤ 1 / 2) :
    X * (1 - (S₁ ^ 2 + S₂ ^ 2) / 2) ≤ 1 - (S₁ * S₂ + C₁ * C₂ * (1 - 2 * X)) ^ 2 := by
  rw [planes_mean h1 h2]
  have hs := mul_nonneg s1 s2
  have hp := mul_nonneg c1 c2
  have hA := sub_nonneg.2 (planes_le h1 h2)
  generalize S₁ * S₂ = s at *
  generalize C₁ * C₂ = p at *
  have hB : 0 ≤ 1 + s - p := by linarith
  have key : 1 - (s + p * (1 - 2 * X)) ^ 2 - X * (1 - (1 + s ^ 2 - p ^ 2) / 2) =
      (1 - (s + p)) * (1 + s - p) * (1 - X / 2) +
        p * (2 * (1 - (s + p)) * (1 - X) ^ 2 + 2 * (1 + s - p) * X ^ 2 + X * (3 - 4 * X)) := by ring
  have h3 : 0 ≤ (1 - (s + p)) * (1 + s - p) * (1 - X / 2) := mul_nonneg (mul_nonneg hA hB) (by linarith)
  have h4 : 0 ≤ X * (3 - 4 * X) := mul_nonneg hX (by linarith)
  have h5 : 0 ≤ p * (2 * (1 - (s + p)) * (1 - X) ^ 2 + 2 * (1 + s - p) * X ^ 2 + X * (3 - 4 * X)) := by
    positivity
  linarith

/-- The angle is at least a multiple of the larger one of `S₁` and `S₂` if the points are far apart. -/
lemma planes_far (h1 : S₁ ^ 2 + C₁ ^ 2 = 1) (h2 : S₂ ^ 2 + C₂ ^ 2 = 1) (s1 : 0 ≤ S₁) (s12 : S₁ ≤ S₂)
    (c1 : 0 ≤ C₁) (c2 : 0 ≤ C₂) (hX : 1 / 2 ≤ X) (hX' : X ≤ 1) :
    S₂ ^ 2 * (1 - (S₁ ^ 2 + S₂ ^ 2) / 2) ≤ 1 - (S₁ * S₂ + C₁ * C₂ * (1 - 2 * X)) ^ 2 := by
  have s2 : 0 ≤ S₂ := s1.trans s12
  have hs := mul_nonneg s1 s2
  have hp := mul_nonneg c1 c2
  have hq : (C₁ * C₂) ^ 2 = (1 - S₁ ^ 2) * (1 - S₂ ^ 2) := by
    rw [mul_pow, show C₁ ^ 2 = 1 - S₁ ^ 2 by linarith, show C₂ ^ 2 = 1 - S₂ ^ 2 by linarith]
  have hS : S₂ ^ 2 ≤ 1 := by nlinarith
  have hd : 0 ≤ S₂ ^ 2 - S₁ ^ 2 := by nlinarith
  -- The right side is a concave function of `X`
  have e1 : S₂ ^ 2 * (1 - (S₁ ^ 2 + S₂ ^ 2) / 2) ≤ 1 - (S₁ * S₂) ^ 2 := by
    nlinarith [mul_nonneg (sq_nonneg S₂) hd]
  have e2 : S₂ ^ 2 * (1 - (S₁ ^ 2 + S₂ ^ 2) / 2) ≤ 1 - (S₁ * S₂ - C₁ * C₂) ^ 2 := by
    have : 1 - (S₁ * S₂ - C₁ * C₂) ^ 2 - S₂ ^ 2 * (1 - (S₁ ^ 2 + S₂ ^ 2) / 2) =
        S₁ ^ 2 * (1 - S₂ ^ 2) + S₂ ^ 2 * (S₂ ^ 2 - S₁ ^ 2) / 2 + 2 * (S₁ * S₂) * (C₁ * C₂) := by
      linear_combination -hq
    have a1 : 0 ≤ S₁ ^ 2 * (1 - S₂ ^ 2) := mul_nonneg (sq_nonneg _) (by linarith)
    have a2 : 0 ≤ S₂ ^ 2 * (S₂ ^ 2 - S₁ ^ 2) / 2 := by positivity
    have a3 : 0 ≤ 2 * (S₁ * S₂) * (C₁ * C₂) := by positivity
    linarith
  have key : 1 - (S₁ * S₂ + C₁ * C₂ * (1 - 2 * X)) ^ 2 = (2 - 2 * X) * (1 - (S₁ * S₂) ^ 2) +
      (2 * X - 1) * (1 - (S₁ * S₂ - C₁ * C₂) ^ 2) + (C₁ * C₂) ^ 2 * ((2 * X - 1) * (2 - 2 * X)) := by ring
  have h3 := mul_le_mul_of_nonneg_left e1 (show 0 ≤ 2 - 2 * X by linarith)
  have h4 := mul_le_mul_of_nonneg_left e2 (show 0 ≤ 2 * X - 1 by linarith)
  have h5 : 0 ≤ (C₁ * C₂) ^ 2 * ((2 * X - 1) * (2 - 2 * X)) :=
    mul_nonneg (sq_nonneg _) (mul_nonneg (by linarith) (by linarith))
  linarith

/-- The angle is at least a multiple of `S₂ - S₁`. -/
lemma planes_steep (h1 : S₁ ^ 2 + C₁ ^ 2 = 1) (h2 : S₂ ^ 2 + C₂ ^ 2 = 1) (s1 : 0 ≤ S₁) (s2 : 0 ≤ S₂)
    (c1 : 0 ≤ C₁) (c2 : 0 ≤ C₂) (hX : 0 ≤ X) (hX' : X ≤ 1) :
    (S₂ - S₁) ^ 2 * (1 - (S₁ ^ 2 + S₂ ^ 2) / 2) ≤
      (1 - S₁ * S₂) ^ 2 * (1 - (S₁ * S₂ + C₁ * C₂ * (1 - 2 * X)) ^ 2) := by
  have hm := planes_mean h1 h2
  have hd : (S₂ - S₁) ^ 2 = (1 - (S₁ * S₂ + C₁ * C₂)) * (1 - S₁ * S₂ + C₁ * C₂) := by
    linear_combination 2 * hm
  rw [hd, hm]
  have hs := mul_nonneg s1 s2
  have hp := mul_nonneg c1 c2
  have hA := sub_nonneg.2 (planes_le h1 h2)
  generalize S₁ * S₂ = s at *
  generalize C₁ * C₂ = p at *
  have hs1 : 0 ≤ 1 - s := by linarith
  -- The right side is smallest if both points have the same longitude
  have e1 : (s + p * (1 - 2 * X)) ^ 2 ≤ (s + p) ^ 2 := by
    apply sq_le_sq'
    · nlinarith
    · nlinarith
  have e2 : 1 - (1 + s ^ 2 - p ^ 2) / 2 ≤ 1 - s := by nlinarith
  have a1 : 0 ≤ (1 - (s + p)) * (1 - s + p) := mul_nonneg hA (by linarith)
  have a2 : 0 ≤ (1 - s) * (1 - (s + p)) * (s * (1 - (s + p))) := by positivity
  calc (1 - (s + p)) * (1 - s + p) * (1 - (1 + s ^ 2 - p ^ 2) / 2)
      ≤ (1 - (s + p)) * (1 - s + p) * (1 - s) := mul_le_mul_of_nonneg_left e2 a1
    _ ≤ (1 - s) ^ 2 * (1 - (s + p) ^ 2) := by linarith [a2]
    _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith) (sq_nonneg _)

/-- All three estimates together. -/
lemma planes_all {f Γ Ω : ℝ} (hf : 0 ≤ f) (h1 : S₁ ^ 2 + C₁ ^ 2 = 1) (h2 : S₂ ^ 2 + C₂ ^ 2 = 1)
    (s1 : 0 ≤ S₁) (s12 : S₁ ≤ S₂) (c1 : 0 ≤ C₁) (c2 : 0 ≤ C₂) (hs : S₁ * S₂ < 1) (hΩ : |Ω| ≤ π)
    (h : (|Γ| ≤ f * |Ω| ∧ |Γ| ≤ π * f * S₂) ∨ |Γ| * (1 - S₁ * S₂) ≤ π * f * (S₂ - S₁)) :
    |Γ| ≤ π * f * sin (arccos (S₁ * S₂ + C₁ * C₂ * cos Ω)) / √(1 - (S₁ ^ 2 + S₂ ^ 2) / 2) := by
  have hpi := pi_pos
  have s2 : 0 ≤ S₂ := s1.trans s12
  have hq : 0 < 1 - (S₁ ^ 2 + S₂ ^ 2) / 2 := by
    rw [planes_mean h1 h2]
    have h3 := planes_le h1 h2
    have h4 := mul_nonneg s1 s2
    have h5 := mul_nonneg c1 c2
    nlinarith
  have hc : cos Ω = 1 - 2 * sin (Ω / 2) ^ 2 := by
    rw [sin_sq_eq_half_sub, mul_div_cancel₀ _ (two_ne_zero' ℝ)]; ring
  have X0 := sq_nonneg (sin (Ω / 2))
  have X1 := sin_sq_le_one (Ω / 2)
  -- It is sufficient to compare the squares
  suffices key : Γ ^ 2 * (1 - (S₁ ^ 2 + S₂ ^ 2) / 2) ≤
      (π * f) ^ 2 * (1 - (S₁ * S₂ + C₁ * C₂ * cos Ω) ^ 2) by
    rw [sin_arccos, le_div_iff₀ (sqrt_pos.2 hq)]
    calc |Γ| * √(1 - (S₁ ^ 2 + S₂ ^ 2) / 2) = √(Γ ^ 2 * (1 - (S₁ ^ 2 + S₂ ^ 2) / 2)) := by
          rw [sqrt_mul (sq_nonneg Γ), sqrt_sq_eq_abs]
      _ ≤ √((π * f) ^ 2 * (1 - (S₁ * S₂ + C₁ * C₂ * cos Ω) ^ 2)) := sqrt_le_sqrt key
      _ = _ := by rw [sqrt_mul (sq_nonneg _), sqrt_sq (by positivity)]
  rw [hc, ← sq_abs Γ]
  have hΓ := abs_nonneg Γ
  rcases h with ⟨a, b⟩ | a
  · rcases le_total (sin (Ω / 2) ^ 2) (1 / 2) with hX | hX
    · -- The points are close to each other
      have j : |Ω| ≤ π * |sin (Ω / 2)| := by
        have j1 := mul_le_sin (show 0 ≤ |Ω| / 2 by positivity) (by linarith)
        have j2 : |sin (Ω / 2)| = sin (|Ω| / 2) := by
          have j0 : 0 ≤ sin (|Ω| / 2) := sin_nonneg_of_nonneg_of_le_pi (by positivity) (by linarith)
          rcases abs_choice Ω with h | h <;> rw [h] at j0 ⊢
          · exact abs_of_nonneg j0
          · rw [neg_div, sin_neg] at j0 ⊢
            rw [← abs_neg]; exact abs_of_nonneg j0
        rw [j2]
        have j3 : 2 / π * (|Ω| / 2) = |Ω| / π := by ring
        rw [j3, div_le_iff₀ hpi] at j1
        linarith
      have e1 : |Γ| ^ 2 ≤ (π * f) ^ 2 * sin (Ω / 2) ^ 2 := by
        rw [← sq_abs (sin (Ω / 2)), ← mul_pow]
        exact pow_le_pow_left₀ hΓ (a.trans (by nlinarith)) 2
      calc |Γ| ^ 2 * (1 - (S₁ ^ 2 + S₂ ^ 2) / 2)
          ≤ (π * f) ^ 2 * sin (Ω / 2) ^ 2 * (1 - (S₁ ^ 2 + S₂ ^ 2) / 2) :=
            mul_le_mul_of_nonneg_right e1 hq.le
        _ = (π * f) ^ 2 * (sin (Ω / 2) ^ 2 * (1 - (S₁ ^ 2 + S₂ ^ 2) / 2)) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left (planes_near h1 h2 s1 s2 c1 c2 X0 hX) (sq_nonneg _)
    · have e1 : |Γ| ^ 2 ≤ (π * f) ^ 2 * S₂ ^ 2 := by
        rw [← mul_pow]; exact pow_le_pow_left₀ hΓ b 2
      calc |Γ| ^ 2 * (1 - (S₁ ^ 2 + S₂ ^ 2) / 2) ≤ (π * f) ^ 2 * S₂ ^ 2 * (1 - (S₁ ^ 2 + S₂ ^ 2) / 2) :=
            mul_le_mul_of_nonneg_right e1 hq.le
        _ = (π * f) ^ 2 * (S₂ ^ 2 * (1 - (S₁ ^ 2 + S₂ ^ 2) / 2)) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left (planes_far h1 h2 s1 s12 c1 c2 hX X1) (sq_nonneg _)
  · have hs' : 0 < 1 - S₁ * S₂ := by linarith
    have e1 : (|Γ| * (1 - S₁ * S₂)) ^ 2 ≤ (π * f * (S₂ - S₁)) ^ 2 :=
      pow_le_pow_left₀ (by positivity) a 2
    have e2 := mul_le_mul_of_nonneg_left (planes_steep h1 h2 s1 s2 c1 c2 X0 X1) (sq_nonneg (π * f))
    have e3 := mul_le_mul_of_nonneg_right e1 hq.le
    have e4 : 0 < (1 - S₁ * S₂) ^ 2 := by positivity
    refine le_of_mul_le_mul_right ?_ e4
    calc _ = (|Γ| * (1 - S₁ * S₂)) ^ 2 * (1 - (S₁ ^ 2 + S₂ ^ 2) / 2) := by ring
      _ ≤ (π * f * (S₂ - S₁)) ^ 2 * (1 - (S₁ ^ 2 + S₂ ^ 2) / 2) := e3
      _ = (π * f) ^ 2 * ((S₂ - S₁) ^ 2 * (1 - (S₁ ^ 2 + S₂ ^ 2) / 2)) := by ring
      _ ≤ _ := e2
      _ = _ := by ring

end planes

/-! ### The longitudes of a whole pass -/

section pass

variable {f S C : ℝ}

lemma one_sub_le_ww (h : S ^ 2 + C ^ 2 = 1) (h₀ : 0 ≤ f) (hf : f < 1) (σ : ℝ) : 1 - f ≤ ww (ecc f) C σ := by
  have h1 := dd_le_one (C := C) (σ := σ)
  have h2 := ecc_nonneg h₀ hf
  unfold ww
  rw [le_sqrt (by linarith) (root_pos h (ecc_lt_one hf)).le]
  have h3 : (1 - f) ^ 2 = 1 - ecc f := by unfold ecc; ring
  rw [h3]; nlinarith

lemma ww_le_one {e : ℝ} (h : S ^ 2 + C ^ 2 = 1) (he : 0 ≤ e) (σ : ℝ) : ww e C σ ≤ 1 := by
  have := mul_nonneg he (dd_nonneg (σ := σ) h)
  exact sqrt_le_one.2 (by linarith)

/-- The longitude of a pass is less than `π` by at most `π f S`. -/
lemma pi_sub_turn_le (h : S ^ 2 + C ^ 2 = 1) (hS : 0 ≤ S) (h₀ : 0 ≤ f) (hf : f < 1) :
    π - turn (ecc f) S C ≤ π * f * S := by
  have h1 : lag (ecc f) C π ≤ ∫ _ in (0 : ℝ)..π, 1 / (2 - f) :=
    integral_mono_on pi_pos.le (continuous_lag_rate.intervalIntegrable _ _)
      (continuous_const.intervalIntegrable _ _) fun σ _ =>
        one_div_le_one_div_of_le (by linarith) (by linarith [one_sub_le_ww h h₀ hf σ])
  rw [integral_const, smul_eq_mul, sub_zero] at h1
  have h2 := mul_le_mul_of_nonneg_left h1 (mul_nonneg (ecc_nonneg h₀ hf) hS)
  have h3 : (2 - f) ≠ 0 := by linarith
  have h4 : ecc f * S * (π * (1 / (2 - f))) = π * f * S := by unfold ecc; field_simp
  unfold turn; linarith

end pass

namespace Pair

variable {f S₁ C₁ S₂ C₂ : ℝ} (p : Pair (ecc f) S₁ C₁ S₂ C₂)
include p

lemma product_lt : S₁ * S₂ < 1 := by
  have h1 : S₂ ^ 2 ≤ 1 := by nlinarith [p.circle₂, sq_nonneg C₂]
  have h2 : S₂ ≤ 1 := by nlinarith [p.pos₂]
  nlinarith [p.nonneg₁, p.less, p.pos₂]

/-- The longitudes of the passes of both geodesics differ by at most `π f (S₂ - S₁) / (1 - S₁ S₂)`. -/
lemma turn_sub_turn_le (h₀ : 0 ≤ f) (hf : f < 1) :
    (turn (ecc f) S₁ C₁ - turn (ecc f) S₂ C₂) * (1 - S₁ * S₂) ≤ π * f * (S₂ - S₁) := by
  have he := ecc_nonneg h₀ hf
  have hs := p.product_lt
  have hs' : 0 < 1 - S₁ * S₂ := by linarith
  have hd : 0 < S₂ - S₁ := by linarith [p.less]
  have h0 := p.nonneg₁
  have h2 := p.pos₂
  have hf2 : 0 < 2 - f := by linarith
  -- The integrands at the same arc
  have point : ∀ σ, S₂ * (1 / (1 + ww (ecc f) C₂ σ)) - S₁ * (1 / (1 + ww (ecc f) C₁ σ)) ≤
      (S₂ - S₁) / ((1 - S₁ * S₂) * (2 - f)) := by
    intro σ
    have w1 := one_sub_le_ww p.circle₁ h₀ hf σ
    have w2 := one_sub_le_ww p.circle₂ h₀ hf σ
    have w12 := p.ww_le he σ
    have w1' := ww_le_one p.circle₁ he σ
    have q1 := ww_sq (σ := σ) p.circle₁ p.small
    have q2 := ww_sq (σ := σ) p.circle₂ p.small
    generalize ww (ecc f) C₁ σ = u at *
    generalize ww (ecc f) C₂ σ = v at *
    have hv : 0 < v := by linarith
    have hu : 0 < u := by linarith
    -- The squares differ by `e (S₂² - S₁²) sin²`
    have e1 : (u - v) * (u + v) = ecc f * ((S₂ - S₁) * (S₁ + S₂) * sin σ ^ 2) := by
      have a1 : C₁ ^ 2 = 1 - S₁ ^ 2 := by linarith [p.circle₁]
      have a2 : C₂ ^ 2 = 1 - S₂ ^ 2 := by linarith [p.circle₂]
      unfold dd at q1 q2
      rw [mul_pow, a1] at q1
      rw [mul_pow, a2] at q2
      linear_combination q1 - q2
    have e2 : ecc f * ((1 - S₁ * S₂) * sin σ ^ 2) ≤ u ^ 2 := by
      have a1 : C₁ ^ 2 = 1 - S₁ ^ 2 := by linarith [p.circle₁]
      unfold dd at q1
      rw [mul_pow, a1] at q1
      rw [q1]
      have a3 : S₁ ^ 2 ≤ S₁ * S₂ := by nlinarith
      have a4 := mul_nonneg he (mul_nonneg (sub_nonneg.2 a3) (sq_nonneg (sin σ)))
      have a5 := ecc_lt_one hf
      nlinarith
    have e3 : S₁ * (u - v) * (1 - S₁ * S₂) ≤ (S₂ - S₁) * (S₁ * S₂) * (1 + u) := by
      have b1 : (S₁ * (u - v) * (1 - S₁ * S₂)) * (u + v) ≤
          ((S₂ - S₁) * (S₁ * S₂) * (1 + u)) * (u + v) := by
        calc _ = S₁ * (1 - S₁ * S₂) * ((u - v) * (u + v)) := by ring
          _ = S₁ * (S₁ + S₂) * (S₂ - S₁) * (ecc f * ((1 - S₁ * S₂) * sin σ ^ 2)) := by rw [e1]; ring
          _ ≤ S₁ * (S₁ + S₂) * (S₂ - S₁) * u ^ 2 := mul_le_mul_of_nonneg_left e2 (by positivity)
          _ ≤ (2 * (S₁ * S₂)) * (S₂ - S₁) * u ^ 2 := by
              have : S₁ * (S₁ + S₂) ≤ 2 * (S₁ * S₂) := by nlinarith
              gcongr
          _ = (S₂ - S₁) * (S₁ * S₂) * (2 * u ^ 2) := by ring
          _ ≤ (S₂ - S₁) * (S₁ * S₂) * ((1 + u) * (u + v)) := by
              have : 2 * u ^ 2 ≤ (1 + u) * (u + v) := by nlinarith
              have h3 : 0 ≤ (S₂ - S₁) * (S₁ * S₂) := by positivity
              exact mul_le_mul_of_nonneg_left this h3
          _ = _ := by ring
      exact le_of_mul_le_mul_right b1 (by linarith)
    have e4 : S₂ * (1 / (1 + v)) - S₁ * (1 / (1 + u)) =
        ((S₂ - S₁) * (1 + u) * (1 - S₁ * S₂) + S₁ * (u - v) * (1 - S₁ * S₂)) /
          ((1 + u) * (1 + v) * (1 - S₁ * S₂)) := by
      have c1 : 1 + u ≠ 0 := by positivity
      have c2 : 1 + v ≠ 0 := by positivity
      rw [eq_div_iff (mul_ne_zero (mul_ne_zero c1 c2) hs'.ne')]
      field_simp; ring
    rw [e4]
    calc _ ≤ ((S₂ - S₁) * (1 + u) * (1 - S₁ * S₂) + (S₂ - S₁) * (S₁ * S₂) * (1 + u)) /
          ((1 + u) * (1 + v) * (1 - S₁ * S₂)) := by gcongr
      _ = (S₂ - S₁) / ((1 - S₁ * S₂) * (1 + v)) := by
          have c1 : 1 + u ≠ 0 := by positivity
          have c2 : 1 + v ≠ 0 := by positivity
          field_simp; ring
      _ ≤ _ := by gcongr; linarith
  have i1 : IntervalIntegrable (fun σ => S₂ * (1 / (1 + ww (ecc f) C₂ σ))) MeasureTheory.volume 0 π :=
    (continuous_const.mul continuous_lag_rate).intervalIntegrable _ _
  have i2 : IntervalIntegrable (fun σ => S₁ * (1 / (1 + ww (ecc f) C₁ σ))) MeasureTheory.volume 0 π :=
    (continuous_const.mul continuous_lag_rate).intervalIntegrable _ _
  have h1 : S₂ * lag (ecc f) C₂ π - S₁ * lag (ecc f) C₁ π ≤
      π * ((S₂ - S₁) / ((1 - S₁ * S₂) * (2 - f))) := by
    unfold lag
    rw [← integral_const_mul, ← integral_const_mul, ← integral_sub i1 i2]
    calc _ ≤ ∫ _ in (0 : ℝ)..π, (S₂ - S₁) / ((1 - S₁ * S₂) * (2 - f)) :=
          integral_mono_on pi_pos.le (i1.sub i2) (continuous_const.intervalIntegrable _ _)
            fun σ _ => point σ
      _ = _ := by rw [integral_const, smul_eq_mul, sub_zero]
  have h3 := mul_le_mul_of_nonneg_left h1 (mul_nonneg he hs'.le)
  have h4 : ecc f * (1 - S₁ * S₂) * (π * ((S₂ - S₁) / ((1 - S₁ * S₂) * (2 - f)))) =
      π * f * (S₂ - S₁) := by unfold ecc; field_simp
  rw [h4] at h3
  unfold turn; linarith

end Pair

/-! ### Equal latitudes

The sphere is the ellipsoid with `e = 0`. The comparison at equal latitudes therefore applies to both longitudes. -/

lemma sphereLon_eq_lon (S C : ℝ) : sphereLon S C = lon 0 S C := by
  funext σ; unfold sphereLon lon ww; simp

lemma turn_sphere (S C : ℝ) : turn 0 S C = π := by unfold turn; ring

lemma ww_sphere (C σ : ℝ) : ww 0 C σ = 1 := by unfold ww; simp

namespace Pair

variable {e f S₁ C₁ S₂ C₂ : ℝ}

/-- The same great circles on the sphere. -/
lemma sphere (p : Pair e S₁ C₁ S₂ C₂) : Pair 0 S₁ C₁ S₂ C₂ :=
  ⟨p.circle₁, p.circle₂, p.nonneg₁, p.less, p.north₁, p.north₂, one_pos⟩

/-- The longitude on the sphere grows faster than the one on the ellipsoid. -/
lemma monotone_excess (p : Pair e S₁ C₁ S₂ C₂) (he : 0 ≤ e) :
    Monotone fun t => gap 0 S₁ C₁ S₂ C₂ t - gap e S₁ C₁ S₂ C₂ t := by
  refine monotone_of_hasDerivAt_nonneg
    (fun t => (p.sphere.hasDerivAt_gap t).sub (p.hasDerivAt_gap t)) fun t => ?_
  have h1 := ww_le_one p.circle₂ he t
  have h2 := dd_pos (σ := t) p.circle₂ p.pos₂
  have h3 := abs_lt.1 (p.abs_rate t)
  have h4 : S₁ * rate C₁ C₂ t ≤ S₁ := by nlinarith [p.nonneg₁]
  have h5 : 0 ≤ S₂ - S₁ * rate C₁ C₂ t := by linarith [p.less]
  simp only [Pi.zero_apply]
  rw [ww_sphere, ← sub_mul, ← sub_div]
  exact mul_nonneg (div_nonneg (by linarith) h2.le) h5

/-- The longitude on the ellipsoid grows at least `1 - f` times as fast as the one on the sphere. -/
lemma monotone_rest (p : Pair (ecc f) S₁ C₁ S₂ C₂) (h₀ : 0 ≤ f) (hf : f < 1) :
    Monotone fun t => gap (ecc f) S₁ C₁ S₂ C₂ t - (1 - f) * gap 0 S₁ C₁ S₂ C₂ t := by
  refine monotone_of_hasDerivAt_nonneg
    (fun t => (p.hasDerivAt_gap t).sub ((p.sphere.hasDerivAt_gap t).const_mul (1 - f))) fun t => ?_
  have h1 := one_sub_le_ww p.circle₂ h₀ hf t
  have h2 := dd_pos (σ := t) p.circle₂ p.pos₂
  have h3 := abs_lt.1 (p.abs_rate t)
  have h4 : S₁ * rate C₁ C₂ t ≤ S₁ := by nlinarith [p.nonneg₁]
  have h5 : 0 ≤ S₂ - S₁ * rate C₁ C₂ t := by linarith [p.less]
  simp only [Pi.zero_apply]
  rw [ww_sphere, show ww (ecc f) C₂ t / dd C₂ t * (S₂ - S₁ * rate C₁ C₂ t) -
    (1 - f) * (1 / dd C₂ t * (S₂ - S₁ * rate C₁ C₂ t)) =
      (ww (ecc f) C₂ t - (1 - f)) / dd C₂ t * (S₂ - S₁ * rate C₁ C₂ t) by ring]
  exact mul_nonneg (div_nonneg (by linarith) h2.le) h5

lemma gap_start (p : Pair e S₁ C₁ S₂ C₂) : gap e S₁ C₁ S₂ C₂ (0 - π) = -turn e S₂ C₂ := by
  rw [p.gap_back, lon_zero, rho_zero, lon_zero]; ring

/-- **Small angles**, for the point of geodesic 2 at the arc `t` and one of the two points of geodesic 1 with the
same latitude. Its longitudes are `ω` on the sphere and `l` on the ellipsoid. -/
lemma small_angle (p : Pair (ecc f) S₁ C₁ S₂ C₂) (h₀ : 0 ≤ f) (hf : f < 1) {t ω l : ℝ} (ht : t ∈ Icc 0 π)
    (h : (ω = sphereLon S₁ C₁ (rho C₁ C₂ t) ∧ l = lon (ecc f) S₁ C₁ (rho C₁ C₂ t)) ∨
      (ω = π - sphereLon S₁ C₁ (rho C₁ C₂ t) ∧
        l = turn (ecc f) S₁ C₁ - lon (ecc f) S₁ C₁ (rho C₁ C₂ t))) :
    |sphereLon S₂ C₂ t - ω - (lon (ecc f) S₂ C₂ t - l)| ≤
      π * f * sin (arccos (S₁ * S₂ + C₁ * C₂ * cos (sphereLon S₂ C₂ t - ω))) /
        √(1 - (S₁ ^ 2 + S₂ ^ 2) / 2) := by
  have hpi := pi_pos
  have he := ecc_nonneg h₀ hf
  have m0 := p.sphere.strictMono_gap.monotone
  have m1 := p.monotone_excess he
  have m2 := p.monotone_rest h₀ hf
  have a0 := p.sphere.gap_pi
  have a1 := p.gap_pi
  have b0 := p.sphere.gap_start
  have b1 := p.gap_start
  rw [turn_sphere] at a0 b0
  have T1 := pi_sub_turn_le p.circle₁ p.nonneg₁ h₀ hf
  have T2 := pi_sub_turn_le p.circle₂ p.pos₂.le h₀ hf
  have T12 := p.turn_sub_turn_le h₀ hf
  have fpi := mul_nonneg hpi.le h₀
  refine planes_all h₀ p.circle₁ p.circle₂ p.nonneg₁ p.less.le p.north₁.le p.north₂ p.product_lt ?_ ?_
  all_goals
    rcases h with ⟨h, h'⟩ | ⟨h, h'⟩
  · -- The first half of the pass
    have e0 : sphereLon S₂ C₂ t - ω = gap 0 S₁ C₁ S₂ C₂ t := by
      rw [h, sphereLon_eq_lon, sphereLon_eq_lon]; rfl
    have c1 := m0 ht.1
    have c2 := m0 ht.2
    rw [gap_zero] at c1
    rw [e0, abs_of_nonneg c1]; linarith
  · -- The second half of the pass
    have e0 : sphereLon S₂ C₂ t - ω = gap 0 S₁ C₁ S₂ C₂ (t - π) := by
      rw [h, p.sphere.gap_back, sphereLon_eq_lon, sphereLon_eq_lon, turn_sphere]; ring
    have c1 := m0 (show 0 - π ≤ t - π by linarith [ht.1])
    have c2 := m0 (show t - π ≤ 0 by linarith [ht.2])
    rw [gap_zero] at c2
    rw [e0, abs_of_nonpos c2]; linarith
  · have e0 : sphereLon S₂ C₂ t - ω = gap 0 S₁ C₁ S₂ C₂ t := by
      rw [h, sphereLon_eq_lon, sphereLon_eq_lon]; rfl
    have e1 : lon (ecc f) S₂ C₂ t - l = gap (ecc f) S₁ C₁ S₂ C₂ t := by rw [h']; rfl
    have c1 := m0 ht.1
    have c3 := m1 ht.1
    have c4 := m1 ht.2
    have c5 := m2 ht.1
    beta_reduce at c3 c4 c5
    rw [gap_zero] at c1
    rw [gap_zero, gap_zero] at c3 c5
    left
    rw [e0, e1, abs_of_nonneg c1, abs_of_nonneg (by linarith)]
    constructor <;> linarith
  · have e0 : sphereLon S₂ C₂ t - ω = gap 0 S₁ C₁ S₂ C₂ (t - π) := by
      rw [h, p.sphere.gap_back, sphereLon_eq_lon, sphereLon_eq_lon, turn_sphere]; ring
    have e1 : lon (ecc f) S₂ C₂ t - l =
        gap (ecc f) S₁ C₁ S₂ C₂ (t - π) + turn (ecc f) S₂ C₂ - turn (ecc f) S₁ C₁ := by
      rw [h', p.gap_back]; ring
    have l1 : 0 - π ≤ t - π := by linarith [ht.1]
    have l2 : t - π ≤ 0 := by linarith [ht.2]
    have c2 := m0 l2
    have c3 := m1 l1
    have c4 := m1 l2
    have c5 := m2 l2
    beta_reduce at c3 c4 c5
    rw [gap_zero] at c2
    rw [gap_zero, gap_zero] at c4 c5
    rw [e0, e1, abs_of_nonpos c2]
    have T3 := p.turn_le he
    rcases le_total 0 (gap 0 S₁ C₁ S₂ C₂ (t - π) -
      (gap (ecc f) S₁ C₁ S₂ C₂ (t - π) + turn (ecc f) S₂ C₂ - turn (ecc f) S₁ C₁)) with h0 | h0
    · right
      rw [abs_of_nonneg h0]
      refine le_trans (mul_le_mul_of_nonneg_right ?_ (by linarith [p.product_lt])) T12
      linarith
    · left
      rw [abs_of_nonpos h0]
      constructor
      · linarith
      · have : π * f * S₁ ≤ π * f * S₂ := mul_le_mul_of_nonneg_left p.less.le fpi
        linarith

end Pair

/-! ### Two great circles of the same steepness -/

section same

variable {f S C : ℝ}

/-- The longitude at the arc `π - t` of a pass. -/
lemma lon_back_pass {e : ℝ} (h : S ^ 2 + C ^ 2 = 1) (hS : 0 < S) (he : e < 1) (t : ℝ) :
    lon e S C (π - t) = turn e S C - lon e S C t := by
  have := lon_mirror (e := e) h hS.le 1 t
  push_cast at this
  rwa [one_mul, one_mul, ← turn_eq h hS he] at this

/-- **Small angles**, for the arcs `t` and `π - t` of two geodesics of the same steepness. -/
lemma small_same (h : S ^ 2 + C ^ 2 = 1) (hS : 0 < S) (hC : 0 < C) (h₀ : 0 ≤ f) (hf : f < 1) {t : ℝ}
    (ht : t ∈ Icc 0 π) :
    |sphereLon S C t - sphereLon S C (π - t) - (lon (ecc f) S C t - lon (ecc f) S C (π - t))| ≤
      π * f * sin (arccos (S * S + C * C * cos (sphereLon S C t - sphereLon S C (π - t)))) /
        √(1 - (S ^ 2 + S ^ 2) / 2) := by
  have hpi := pi_pos
  have he := ecc_nonneg h₀ hf
  have he1 := ecc_lt_one hf
  have hs : S * S < 1 := by nlinarith
  have T := pi_sub_turn_le h hS.le h₀ hf
  rw [sphereLon_eq_lon, lon_back_pass h hS he1, lon_back_pass h hS one_pos, turn_sphere]
  -- Three functions grow with the arc
  have m0 : Monotone (lon 0 S C) := monotone_of_hasDerivAt_nonneg
    (fun σ => hasDerivAt_lon h hS.le σ) fun σ => by
      have := dd_pos (σ := σ) h hS
      simp only [Pi.zero_apply]; rw [ww_sphere]; positivity
  have m1 : Monotone fun σ => lon 0 S C σ - lon (ecc f) S C σ := monotone_of_hasDerivAt_nonneg
    (fun σ => (hasDerivAt_lon h hS.le σ).sub (hasDerivAt_lon h hS.le σ)) fun σ => by
      have h1 := dd_pos (σ := σ) h hS
      have h2 := ww_le_one h he σ
      simp only [Pi.zero_apply]; rw [ww_sphere, ← sub_div, ← mul_sub]
      exact div_nonneg (mul_nonneg hS.le (by linarith)) h1.le
  have m2 : Monotone fun σ => lon (ecc f) S C σ - (1 - f) * lon 0 S C σ := monotone_of_hasDerivAt_nonneg
    (fun σ => (hasDerivAt_lon h hS.le σ).sub ((hasDerivAt_lon h hS.le σ).const_mul (1 - f))) fun σ => by
      have h1 := dd_pos (σ := σ) h hS
      have h2 := one_sub_le_ww h h₀ hf σ
      simp only [Pi.zero_apply]
      rw [ww_sphere, show S * ww (ecc f) C σ / dd C σ - (1 - f) * (S * 1 / dd C σ) =
        S * (ww (ecc f) C σ - (1 - f)) / dd C σ by ring]
      exact div_nonneg (mul_nonneg hS.le (by linarith)) h1.le
  -- Their values at the vertex
  have v0 : lon 0 S C (π / 2) = π / 2 := by
    have := lon_back_pass h hS one_pos (π / 2)
    rw [turn_sphere, sub_half] at this; linarith
  have v1 : lon (ecc f) S C (π / 2) = turn (ecc f) S C / 2 := by
    have := lon_back_pass h hS he1 (π / 2)
    rw [sub_half] at this; linarith
  have z0 := lon_zero (e := 0) (S := S) (C := C)
  have z1 := lon_zero (e := ecc f) (S := S) (C := C)
  have w0 : lon 0 S C π = π := by rw [← turn_eq h hS one_pos, turn_sphere]
  have w1 : lon (ecc f) S C π = turn (ecc f) S C := (turn_eq h hS he1).symm
  have a0 := m0 ht.1
  have b0 := m0 ht.2
  have a1 := m1 ht.1
  have b1 := m1 ht.2
  beta_reduce at a1 b1
  rw [z0] at a0
  rw [w0] at b0
  rw [z0, z1] at a1
  rw [w0, w1] at b1
  refine planes_all h₀ h h hS.le le_rfl hC.le hC.le hs (abs_le.2 ⟨by linarith, by linarith⟩)
    (Or.inl ⟨?_, ?_⟩)
  · rcases le_total t (π / 2) with ht' | ht'
    · have c0 := m0 ht'
      have c1 := m1 ht'
      have c2 := m2 ht'
      beta_reduce at c1 c2
      rw [v0] at c0
      rw [v0, v1] at c1 c2
      rw [abs_of_nonpos (by linarith), abs_of_nonpos (by linarith)]; linarith
    · have c0 := m0 ht'
      have c1 := m1 ht'
      have c2 := m2 ht'
      beta_reduce at c1 c2
      rw [v0] at c0
      rw [v0, v1] at c1 c2
      rw [abs_of_nonneg (by linarith), abs_of_nonneg (by linarith)]; linarith
  · exact abs_le.2 ⟨by linarith, by linarith⟩

end same

/-! ### All pairs of passes -/

section passes

variable {f S₁ C₁ S₂ C₂ s₁ s₂ : ℝ}

lemma small_le (h1 : S₁ ^ 2 + C₁ ^ 2 = 1) (h2 : S₂ ^ 2 + C₂ ^ 2 = 1) (hS₁ : 0 < S₁) (hS : S₁ ≤ S₂)
    (hC₁ : 0 < C₁) (hC₂ : 0 ≤ C₂) (h₀ : 0 ≤ f) (hf : f < 1) (hs₁ : s₁ ∈ Icc 0 π) (hs₂ : s₂ ∈ Icc 0 π)
    (same : C₁ * sin s₁ = C₂ * sin s₂) :
    |sphereLon S₂ C₂ s₂ - sphereLon S₁ C₁ s₁ - (lon (ecc f) S₂ C₂ s₂ - lon (ecc f) S₁ C₁ s₁)| ≤
      π * f * sin (arccos (S₁ * S₂ + C₁ * C₂ * cos (sphereLon S₂ C₂ s₂ - sphereLon S₁ C₁ s₁))) /
        √(1 - (S₁ ^ 2 + S₂ ^ 2) / 2) := by
  rcases hS.eq_or_lt with hS | hS
  · -- Both have the same steepness
    subst hS
    have hC : C₁ = C₂ := by
      have : C₁ ^ 2 = C₂ ^ 2 := by linarith
      exact (pow_left_inj₀ hC₁.le hC₂ two_ne_zero).1 this
    subst hC
    have hsin : sin s₁ = sin s₂ := mul_left_cancel₀ hC₁.ne' same
    have h3 : s₁ = s₂ ∨ s₁ = π - s₂ := by
      rcases le_total s₁ (π / 2) with a | a <;> rcases le_total s₂ (π / 2) with b | b
      · left; exact injOn_sin ⟨by linarith [hs₁.1, pi_pos], a⟩ ⟨by linarith [hs₂.1, pi_pos], b⟩ hsin
      · right
        rw [← sin_pi_sub s₂] at hsin
        exact injOn_sin ⟨by linarith [hs₁.1, pi_pos], a⟩ ⟨by linarith [hs₂.2, pi_pos], by linarith⟩ hsin
      · right
        rw [← sin_pi_sub s₁] at hsin
        have := injOn_sin ⟨by linarith [hs₁.2, pi_pos], by linarith⟩ ⟨by linarith [hs₂.1, pi_pos], b⟩ hsin
        linarith
      · left
        rw [← sin_pi_sub s₁, ← sin_pi_sub s₂] at hsin
        have := injOn_sin ⟨by linarith [hs₁.2, pi_pos], by linarith⟩
          ⟨by linarith [hs₂.2, pi_pos], by linarith⟩ hsin
        linarith
    rcases h3 with rfl | rfl
    · rw [sub_self, sub_self, sub_self, abs_zero]
      have : 0 ≤ sin (arccos (S₁ * S₁ + C₁ * C₁ * cos 0)) :=
        sin_nonneg_of_nonneg_of_le_pi (arccos_nonneg _) (arccos_le_pi _)
      have := pi_pos
      positivity
    · exact small_same h1 hS₁ hC₁ h₀ hf hs₂
  · have p : Pair (ecc f) S₁ C₁ S₂ C₂ := ⟨h1, h2, hS₁.le, hS, hC₁, hC₂, ecc_lt_one hf⟩
    refine p.small_angle h₀ hf hs₂ ?_
    rcases p.place_on_pass hs₁ same with h | h
    · left; rw [h]; exact ⟨rfl, rfl⟩
    · right
      rw [h, lon_back_pass h1 hS₁ p.small, sphereLon_eq_lon, lon_back_pass h1 hS₁ one_pos, turn_sphere]
      exact ⟨rfl, rfl⟩

lemma small_all (h1 : S₁ ^ 2 + C₁ ^ 2 = 1) (h2 : S₂ ^ 2 + C₂ ^ 2 = 1) (hS₁ : 0 < S₁) (hS₂ : 0 < S₂)
    (hC₁ : 0 ≤ C₁) (hC₂ : 0 ≤ C₂) (hC : S₁ < 1 ∨ S₂ < 1) (h₀ : 0 ≤ f) (hf : f < 1)
    (hs₁ : s₁ ∈ Icc 0 π) (hs₂ : s₂ ∈ Icc 0 π) (same : C₁ * sin s₁ = C₂ * sin s₂) :
    |sphereLon S₂ C₂ s₂ - sphereLon S₁ C₁ s₁ - (lon (ecc f) S₂ C₂ s₂ - lon (ecc f) S₁ C₁ s₁)| ≤
      π * f * sin (arccos (S₁ * S₂ + C₁ * C₂ * cos (sphereLon S₂ C₂ s₂ - sphereLon S₁ C₁ s₁))) /
        √(1 - (S₁ ^ 2 + S₂ ^ 2) / 2) := by
  have pos : ∀ {S C : ℝ}, S ^ 2 + C ^ 2 = 1 → 0 < S → 0 ≤ C → S < 1 → 0 < C := by
    intro S C h a b c
    refine b.lt_of_ne fun h0 => ?_
    rw [← h0] at h; nlinarith
  rcases le_total S₁ S₂ with h | h
  · refine small_le h1 h2 hS₁ h (pos h1 hS₁ hC₁ ?_) hC₂ h₀ hf hs₁ hs₂ same
    rcases hC with a | a
    · exact a
    · exact h.trans_lt a
  · have := small_le h2 h1 hS₂ h (pos h2 hS₂ hC₂ (by
      rcases hC with a | a
      · exact h.trans_lt a
      · exact a)) hC₁ h₀ hf hs₂ hs₁ same.symm
    rw [← cos_neg, neg_sub, mul_comm S₂, mul_comm C₂, add_comm (S₂ ^ 2)] at this
    refine le_trans (le_of_eq ?_) this
    rw [← abs_neg]; congr 1; ring

end passes

/-! ### The theorem -/

/-- The unit vector that is perpendicular to the plane of a great circle. The great circle crosses the equator
at the longitude `ν`. -/
noncomputable def axis (S C ν : ℝ) : Space := !₂[C * sin ν, -(C * cos ν), S]

/-- The plane contains all points of the great circle. -/
lemma inner_axis_point (S C ν σ : ℝ) : inner ℝ (axis S C ν)
    (!₂[cos σ * cos ν - S * sin σ * sin ν, cos σ * sin ν + S * sin σ * cos ν, C * sin σ] : Space) = 0 := by
  simp only [axis, PiLp.inner_apply, Fin.sum_univ_three]
  simp
  linear_combination (-(C * S * sin σ)) * sin_sq_add_cos_sq ν

/-- The angle between two great circles. -/
lemma angle_axis {S₁ C₁ S₂ C₂ : ℝ} (h1 : S₁ ^ 2 + C₁ ^ 2 = 1) (h2 : S₂ ^ 2 + C₂ ^ 2 = 1) (ν₁ ν₂ : ℝ) :
    InnerProductGeometry.angle (axis S₁ C₁ ν₁) (axis S₂ C₂ ν₂) =
      arccos (S₁ * S₂ + C₁ * C₂ * cos (ν₁ - ν₂)) := by
  have norm : ∀ {S C : ℝ}, S ^ 2 + C ^ 2 = 1 → ∀ ν, ‖axis S C ν‖ = 1 := by
    intro S C h ν
    rw [EuclideanSpace.norm_eq, sqrt_eq_one]
    simp only [axis, Fin.sum_univ_three]
    simp [mul_pow]
    linear_combination h + C ^ 2 * sin_sq_add_cos_sq ν
  unfold InnerProductGeometry.angle
  rw [norm h1, norm h2, mul_one, div_one]
  congr 1
  simp only [axis, PiLp.inner_apply, Fin.sum_univ_three]
  simp
  rw [cos_sub]; ring

/-- The longitude from the start of a pass. -/
lemma lon_from_start {e S C : ℝ} (h : S ^ 2 + C ^ 2 = 1) (hS : 0 ≤ S) (m : ℤ) (s : ℝ) :
    lon e S C (m * π + s) - lon e S C (m * π) = lon e S C s := by
  have h1 := lon_shift (e := e) h hS m 0
  rw [add_zero, lon_zero, add_zero] at h1
  rw [lon_shift h hS, h1]; ring

/-- Two passes through the same hemisphere have the same latitudes as the first ones. -/
lemma same_on_pass {C₁ C₂ s₁ s₂ : ℝ} {m₁ m₂ : ℤ} (hm : Even (m₁ - m₂))
    (same : C₁ * sin (m₁ * π + s₁) = C₂ * sin (m₂ * π + s₂)) : C₁ * sin s₁ = C₂ * sin s₂ := by
  have sg : ((-1 : ℝ)) ^ m₁ = (-1) ^ m₂ := by
    obtain ⟨j, hj⟩ := hm
    have : m₁ = m₂ + (j + j) := by omega
    rw [this, zpow_add₀ (by norm_num), Even.neg_one_zpow ⟨j, rfl⟩, mul_one]
  have sq : ((-1 : ℝ)) ^ m₂ * (-1) ^ m₂ = 1 := by
    rw [← zpow_add₀ (by norm_num), Even.neg_one_zpow ⟨m₂, rfl⟩]
  rw [add_comm (_ * π) s₁, add_comm (_ * π) s₂, sin_add_int_mul_pi, sin_add_int_mul_pi, sg] at same
  linear_combination (-1 : ℝ) ^ m₂ * same - (C₁ * sin s₁ - C₂ * sin s₂) * sq

/-- **Small angles.** Let two passes lie in the same hemisphere, and let all longitudes count from their
starts. For two points with the same latitude let `Ω` be the difference of the longitudes on the sphere and `Λ`
the one on the ellipsoid. If we turn one of the great circles by `Ω` about the axis, both points coincide, and
the great circles have the angle `θ = arccos (S₁ S₂ + C₁ C₂ cos Ω)` (`angle_axis`). Then `Ω - Λ` is small together
with this angle. -/
theorem small_angles {f : ℝ} (h₀ : 0 ≤ f) (hf : f < 1) {g₁ g₂ : Geodesic} (h1 : 0 < g₁.S) (h2 : 0 < g₂.S)
    (h12 : g₁.S < 1 ∨ g₂.S < 1) {m₁ m₂ : ℤ} (hm : Even (m₁ - m₂)) {s₁ s₂ : ℝ}
    (hs₁ : s₁ ∈ Icc 0 π) (hs₂ : s₂ ∈ Icc 0 π)
    (same : g₁.C * sin (m₁ * π + s₁) = g₂.C * sin (m₂ * π + s₂)) {Ω Λ : ℝ}
    (hΩ : Ω = (sphereLon g₂.S g₂.C (m₂ * π + s₂) - sphereLon g₂.S g₂.C (m₂ * π)) -
      (sphereLon g₁.S g₁.C (m₁ * π + s₁) - sphereLon g₁.S g₁.C (m₁ * π)))
    (hΛ : Λ = (lon (ecc f) g₂.S g₂.C (m₂ * π + s₂) - lon (ecc f) g₂.S g₂.C (m₂ * π)) -
      (lon (ecc f) g₁.S g₁.C (m₁ * π + s₁) - lon (ecc f) g₁.S g₁.C (m₁ * π))) :
    |Ω - Λ| ≤ π * f * sin (arccos (g₁.S * g₂.S + g₁.C * g₂.C * cos Ω)) /
      √(1 - (g₁.S ^ 2 + g₂.S ^ 2) / 2) := by
  have same' := same_on_pass hm same
  have := small_all g₁.circle g₂.circle h1 h2 g₁.C_nonneg g₂.C_nonneg h12 h₀ hf hs₁ hs₂ same'
  rw [lon_from_start g₁.circle h1.le, lon_from_start g₂.circle h2.le] at hΛ
  rw [sphereLon_eq_lon, sphereLon_eq_lon, lon_from_start g₁.circle h1.le, lon_from_start g₂.circle h2.le] at hΩ
  rw [sphereLon_eq_lon, sphereLon_eq_lon, ← hΩ, ← hΛ] at this
  exact this

/-- **Small angles**, if geodesic 1 is a meridian. The longitudes `x` of its points on the sphere and on the
ellipsoid are the same. They change from `0` to `π` at the pole. -/
theorem small_angles_meridian {f : ℝ} (h₀ : 0 ≤ f) (hf : f < 1) {g₁ g₂ : Geodesic} (h1 : g₁.S = 0)
    (h2 : 0 < g₂.S) {m₁ m₂ : ℤ} (hm : Even (m₁ - m₂)) {s₁ s₂ : ℝ}
    (hs₁ : s₁ ∈ Icc 0 π) (hs₂ : s₂ ∈ Icc 0 π)
    (same : g₁.C * sin (m₁ * π + s₁) = g₂.C * sin (m₂ * π + s₂)) {x Ω Λ : ℝ}
    (hx : (s₁ ≤ π / 2 ∧ x = 0) ∨ (π / 2 ≤ s₁ ∧ x = π))
    (hΩ : Ω = (sphereLon g₂.S g₂.C (m₂ * π + s₂) - sphereLon g₂.S g₂.C (m₂ * π)) - x)
    (hΛ : Λ = (lon (ecc f) g₂.S g₂.C (m₂ * π + s₂) - lon (ecc f) g₂.S g₂.C (m₂ * π)) - x) :
    |Ω - Λ| ≤ π * f * sin (arccos (g₁.S * g₂.S + g₁.C * g₂.C * cos Ω)) /
      √(1 - (g₁.S ^ 2 + g₂.S ^ 2) / 2) := by
  have p := pair_of_lt hf (h1.trans_lt h2)
  have hr := (p.rho_mem s₂).2
  have l0 : ∀ e, lon e g₁.S g₁.C (rho g₁.C g₂.C s₂) = 0 := fun e => by rw [h1]; simp [lon]
  have t0 : turn (ecc f) g₁.S g₁.C = π := by rw [h1]; simp [turn]
  rw [lon_from_start g₂.circle h2.le] at hΛ
  rw [sphereLon_eq_lon, lon_from_start g₂.circle h2.le] at hΩ
  have := p.small_angle h₀ hf (ω := x) (l := x) hs₂ (by
    rw [sphereLon_eq_lon, l0, l0, t0, sub_zero]
    rcases p.place_on_pass hs₁ (same_on_pass hm same) with h | h <;> rcases hx with ⟨a, b⟩ | ⟨a, b⟩
    · exact Or.inl ⟨b, b⟩
    · exact absurd hr (by linarith)
    · exact absurd hr (by linarith)
    · exact Or.inr ⟨b, b⟩)
  rw [sphereLon_eq_lon, ← hΩ, ← hΛ] at this
  exact this

end Crossings
