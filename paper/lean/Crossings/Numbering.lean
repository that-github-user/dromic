import Crossings.Geodesic

/-!
# Equal latitudes

Let `S₁ < S₂`. While geodesic 2 runs forward with the arc `t`, geodesic 1 moves between two of its
vertices such that both always have the same latitude. Its arc is `ρ t = arcsin (C₂/C₁ sin t)`.
The difference of the longitudes grows, and so do the sum and the difference of the lengths.
-/

open Real Set intervalIntegral

namespace Crossings

/-- Two geodesics on the same ellipsoid. Geodesic 1 is the steeper one. It may be a meridian, and
geodesic 2 may be the equator. -/
structure Pair (e S₁ C₁ S₂ C₂ : ℝ) : Prop where
  circle₁ : S₁ ^ 2 + C₁ ^ 2 = 1
  circle₂ : S₂ ^ 2 + C₂ ^ 2 = 1
  nonneg₁ : 0 ≤ S₁
  less : S₁ < S₂
  north₁ : 0 < C₁
  north₂ : 0 ≤ C₂
  small : e < 1

/-- The arc of geodesic 1 with the latitude that geodesic 2 has at the arc `t`. -/
noncomputable def rho (C₁ C₂ t : ℝ) : ℝ := arcsin (C₂ / C₁ * sin t)

/-- The derivative of `rho`. -/
noncomputable def rate (C₁ C₂ t : ℝ) : ℝ := C₂ / C₁ * cos t / √(1 - (C₂ / C₁ * sin t) ^ 2)

/-- The longitude between both geodesics at equal latitudes. -/
noncomputable def gap (e S₁ C₁ S₂ C₂ t : ℝ) : ℝ := lon e S₂ C₂ t - lon e S₁ C₁ (rho C₁ C₂ t)

namespace Pair

variable {e S₁ C₁ S₂ C₂ : ℝ} (p : Pair e S₁ C₁ S₂ C₂)
include p

lemma pos₂ : 0 < S₂ := p.nonneg₁.trans_lt p.less

lemma sq_less : C₂ ^ 2 < C₁ ^ 2 := by
  have := pow_lt_pow_left₀ p.less p.nonneg₁ two_ne_zero
  nlinarith [p.circle₁, p.circle₂]

lemma less_north : C₂ < C₁ := lt_of_pow_lt_pow_left₀ 2 p.north₁.le p.sq_less

lemma quotient_nonneg : 0 ≤ C₂ / C₁ := div_nonneg p.north₂ p.north₁.le

lemma quotient_lt : C₂ / C₁ < 1 := (div_lt_one p.north₁).2 p.less_north

lemma abs_sine (t : ℝ) : |C₂ / C₁ * sin t| < 1 := by
  rw [abs_mul, abs_of_nonneg p.quotient_nonneg]
  exact (mul_le_of_le_one_right p.quotient_nonneg (abs_sin_le_one t)).trans_lt p.quotient_lt

lemma sin_rho (t : ℝ) : sin (rho C₁ C₂ t) = C₂ / C₁ * sin t := by
  have := abs_lt.1 (p.abs_sine t)
  exact sin_arcsin this.1.le this.2.le

lemma rho_mem (t : ℝ) : rho C₁ C₂ t ∈ Ioo (-(π / 2)) (π / 2) := by
  have := abs_lt.1 (p.abs_sine t)
  exact ⟨neg_pi_div_two_lt_arcsin.2 this.1, arcsin_lt_pi_div_two.2 this.2⟩

/-- Both geodesics have the same latitude. -/
lemma same_height (t : ℝ) : C₁ * sin (rho C₁ C₂ t) = C₂ * sin t := by
  rw [p.sin_rho]; field_simp [p.north₁.ne']

lemma same_dd (t : ℝ) : dd C₁ (rho C₁ C₂ t) = dd C₂ t := by unfold dd; rw [p.same_height]

lemma same_ww (t : ℝ) : ww e C₁ (rho C₁ C₂ t) = ww e C₂ t := by unfold ww; rw [p.same_dd]

lemma hasDerivAt_rho (t : ℝ) : HasDerivAt (rho C₁ C₂) (rate C₁ C₂ t) t := by
  have h := abs_lt.1 (p.abs_sine t)
  refine ((hasDerivAt_arcsin h.1.ne' h.2.ne).comp t
    ((hasDerivAt_sin t).const_mul (C₂ / C₁))).congr_deriv ?_
  unfold rate; ring

/-- Geodesic 1 moves more slowly than geodesic 2. -/
lemma abs_rate (t : ℝ) : |rate C₁ C₂ t| < 1 := by
  have h := p.abs_sine t
  have h1 : 0 < 1 - (C₂ / C₁ * sin t) ^ 2 := by
    have := (sq_lt_one_iff_abs_lt_one _).2 h
    linarith
  have hq := sqrt_pos.2 h1
  unfold rate
  rw [abs_div, abs_of_pos hq, div_lt_one hq]
  apply lt_sqrt_of_sq_lt
  rw [sq_abs]
  have h2 : (C₂ / C₁) ^ 2 < 1 := (sq_lt_one_iff₀ p.quotient_nonneg).2 p.quotient_lt
  nlinarith [sin_sq_add_cos_sq t]

lemma hasDerivAt_gap (t : ℝ) : HasDerivAt (gap e S₁ C₁ S₂ C₂)
    (ww e C₂ t / dd C₂ t * (S₂ - S₁ * rate C₁ C₂ t)) t := by
  have h1 := hasDerivAt_lon (e := e) p.circle₂ p.pos₂.le t
  have h2 := (hasDerivAt_lon (e := e) p.circle₁ p.nonneg₁ (rho C₁ C₂ t)).comp t (p.hasDerivAt_rho t)
  rw [p.same_ww, p.same_dd] at h2
  exact (h1.sub h2).congr_deriv (by ring)

lemma hasDerivAt_len_rho (t : ℝ) : HasDerivAt (fun t => len e C₁ (rho C₁ C₂ t))
    (ww e C₂ t * rate C₁ C₂ t) t := by
  have := (hasDerivAt_len (e := e) (C := C₁) (rho C₁ C₂ t)).comp t (p.hasDerivAt_rho t)
  rwa [p.same_ww] at this

/-- **Equal latitudes.** The longitude between both geodesics grows. -/
theorem strictMono_gap : StrictMono (gap e S₁ C₁ S₂ C₂) := by
  refine strictMono_of_hasDerivAt_pos p.hasDerivAt_gap fun t => ?_
  have h1 := ww_pos (σ := t) p.circle₂ p.small
  have h2 := dd_pos (σ := t) p.circle₂ p.pos₂
  have h3 := abs_lt.1 (p.abs_rate t)
  have h4 : S₁ * rate C₁ C₂ t ≤ S₁ := by nlinarith [p.nonneg₁]
  have h5 := p.less
  exact mul_pos (div_pos h1 h2) (by linarith)

/-- **Equal latitudes.** The sum of the lengths grows. -/
theorem strictMono_sum : StrictMono fun t => len e C₂ t + len e C₁ (rho C₁ C₂ t) := by
  refine strictMono_of_hasDerivAt_pos
    (fun t => (hasDerivAt_len t).add (p.hasDerivAt_len_rho t)) fun t => ?_
  have h1 := ww_pos (σ := t) p.circle₂ p.small
  have h3 := abs_lt.1 (p.abs_rate t)
  nlinarith

/-- **Equal latitudes.** The difference of the lengths grows. -/
theorem strictMono_difference : StrictMono fun t => len e C₂ t - len e C₁ (rho C₁ C₂ t) := by
  refine strictMono_of_hasDerivAt_pos
    (fun t => (hasDerivAt_len t).sub (p.hasDerivAt_len_rho t)) fun t => ?_
  have h1 := ww_pos (σ := t) p.circle₂ p.small
  have h3 := abs_lt.1 (p.abs_rate t)
  nlinarith

/-- **Equal latitudes.** While the longitude grows by `Λ`, the length of geodesic 2 grows by at
least `S₂ Λ / 2`. -/
theorem monotone_slack : Monotone fun t => len e C₂ t - S₂ / 2 * gap e S₁ C₁ S₂ C₂ t := by
  refine monotone_of_hasDerivAt_nonneg
    (fun t => (hasDerivAt_len t).sub ((p.hasDerivAt_gap t).const_mul (S₂ / 2))) fun t => ?_
  have h1 := ww_pos (σ := t) p.circle₂ p.small
  have h2 := dd_pos (σ := t) p.circle₂ p.pos₂
  have h3 := abs_lt.1 (p.abs_rate t)
  have h4 : S₂ - S₁ * rate C₁ C₂ t ≤ 2 * S₂ := by nlinarith [p.nonneg₁, p.less]
  have h5 := sq_le_dd (σ := t) p.circle₂
  have h6 : S₂ / 2 * (S₂ - S₁ * rate C₁ C₂ t) ≤ dd C₂ t := by nlinarith [p.pos₂]
  have h7 : S₂ / 2 * (ww e C₂ t / dd C₂ t * (S₂ - S₁ * rate C₁ C₂ t)) =
      ww e C₂ t * ((S₂ / 2 * (S₂ - S₁ * rate C₁ C₂ t)) / dd C₂ t) := by field_simp
  have h8 : (S₂ / 2 * (S₂ - S₁ * rate C₁ C₂ t)) / dd C₂ t ≤ 1 := (div_le_one h2).2 h6
  simp only [Pi.zero_apply]
  rw [h7]
  nlinarith

end Pair

end Crossings
