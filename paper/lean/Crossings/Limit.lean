import Crossings.Prolate
import Mathlib.Analysis.Calculus.LHopital

/-!
# Where Karney's conjecture ends

On prolate ellipsoids with `f < -1` the axis is more than twice as long as the diameter of the equator.
There are two segments close to the equator for which the conjecture is false.
-/

open Real Set Filter Topology

namespace Crossings

/-! ### The equator -/

section equator

variable {e b l : ℝ}

lemma rise_equator_ray (τ : ℝ) : rise 0 (π / 2) τ = 0 := by unfold rise; simp

lemma rise'_equator_ray (τ : ℝ) : rise' 0 (π / 2) τ = 0 := by unfold rise'; simp

lemma clairaut_zero (a : ℝ) : clairaut 0 a = sin a := by unfold clairaut; simp

lemma vel_equator_ray (hb : b ^ 2 = 1 - e) (hb0 : 0 < b) (τ : ℝ) : vel e 0 (π / 2) τ = b := by
  unfold vel; rw [rise_equator_ray, ← sqrt_sq hb0.le, hb]; congr 1; ring

lemma rad_equator_ray (τ : ℝ) : rad 0 (π / 2) τ = 1 := by unfold rad; rw [rise_equator_ray]; ring

lemma swing_equator_ray (hb : b ^ 2 = 1 - e) (hb0 : 0 < b) (τ : ℝ) : swing e 0 (π / 2) τ = b * τ := by
  unfold swing
  have : ∀ t, clairaut 0 (π / 2) * vel e 0 (π / 2) t / rad 0 (π / 2) t = b := fun t => by
    rw [clairaut_zero, sin_pi_div_two, vel_equator_ray hb hb0, rad_equator_ray]; ring
  simp only [this]
  rw [intervalIntegral.integral_const]; simp [mul_comm]

lemma reach_equator_ray (hb : b ^ 2 = 1 - e) (hb0 : 0 < b) (τ : ℝ) : reach e 0 (π / 2) τ = b * τ := by
  unfold reach
  simp only [vel_equator_ray hb hb0]
  rw [intervalIntegral.integral_const]; simp [mul_comm]

lemma arcOn_equator_ray (he : e ≤ 0) (hb : b ^ 2 = 1 - e) (hb0 : 0 < b) (l : ℝ) :
    arcOn e 0 (π / 2) l = l / b := by
  have h := arcOn_swing (e := e) (β := 0) (α := π / 2) he (by rw [clairaut_zero, sin_pi_div_two]; exact one_pos)
    (l / b)
  rwa [swing_equator_ray hb hb0, mul_div_cancel₀ _ hb0.ne'] at h

lemma field_equator_ray (hb : b ^ 2 = 1 - e) (hb0 : 0 < b) (τ : ℝ) : field e 0 (π / 2) τ = b * sin τ := by
  unfold field; rw [vel_equator_ray hb hb0, rise'_equator_ray]; ring

/-- The height at a fixed longitude. -/
noncomputable def high (e l a : ℝ) : ℝ := rise 0 a (arcOn e 0 a l)

/-- The length up to a fixed longitude. -/
noncomputable def far (e l a : ℝ) : ℝ := reach e 0 a (arcOn e 0 a l)

lemma half_mem : π / 2 ∈ Ioo 0 π := ⟨by linarith [pi_pos], by linarith [pi_pos]⟩

/-- The height in the first order. -/
lemma hasDerivAt_high (he : e ≤ 0) (hb : b ^ 2 = 1 - e) (hb0 : 0 < b) (l : ℝ) :
    HasDerivAt (high e l) (-sin (l / b)) (π / 2) := by
  refine (hasDerivAt_height (e := e) (β := 0) he (by simp) half_mem l).congr_deriv ?_
  rw [arcOn_equator_ray he hb hb0, rad_equator_ray, field_equator_ray hb hb0, vel_equator_ray hb hb0,
    clairaut_zero, sin_pi_div_two]
  field_simp

/-- The length in the second order. -/
lemma far_tendsto (he : e ≤ 0) (hb : b ^ 2 = 1 - e) (hb0 : 0 < b) (l : ℝ) :
    Tendsto (fun a => (far e l a - l) / (a - π / 2) ^ 2) (𝓝[≠] (π / 2))
      (𝓝 (b * sin (l / b) * cos (l / b) / 2)) := by
  have hc : 0 < cos (0 : ℝ) := by simp
  have he1 : e < 1 := by linarith
  have h0 : far e l (π / 2) = l := by
    unfold far; rw [arcOn_equator_ray he hb hb0, reach_equator_ray hb hb0]; field_simp
  set φ : ℝ → ℝ := fun a => fall 0 a (arcOn e 0 a l) * field e 0 a (arcOn e 0 a l) with hφ
  have near : ∀ᶠ a in 𝓝 (π / 2), a ∈ Ioo 0 π := Ioo_mem_nhds half_mem.1 half_mem.2
  -- The derivative of the first factor
  have da := hasDerivAt_arcOn (e := e) (β := 0) he hc (hasDerivAt_id' (π / 2)) (hasDerivAt_const (π / 2) l)
    half_mem
  have d1 : HasDerivAt (fun a => fall 0 a (arcOn e 0 a l)) (cos (l / b)) (π / 2) := by
    unfold fall
    have k1 := (hasDerivAt_rise' (β := 0) (hasDerivAt_id' (π / 2)) da).fun_neg
    have k2 : HasDerivAt (fun a => clairaut 0 a) (cos (π / 2)) (π / 2) := by
      simp only [clairaut_zero]; exact hasDerivAt_sin _
    refine (k1.fun_div k2 (by rw [clairaut_zero, sin_pi_div_two]; exact one_ne_zero)).congr_deriv ?_
    rw [arcOn_equator_ray he hb hb0, rise_equator_ray, rise'_equator_ray, clairaut_zero, sin_pi_div_two,
      cos_pi_div_two]
    ring
  have f0 : fall 0 (π / 2) (arcOn e 0 (π / 2) l) = 0 := by unfold fall; rw [rise'_equator_ray]; simp
  have c2 : Tendsto (fun a => field e 0 a (arcOn e 0 a l)) (𝓝[≠] (π / 2)) (𝓝 (b * sin (l / b))) := by
    have k1 : Tendsto (fun a => (a, arcOn e 0 a l)) (𝓝 (π / 2)) (𝓝 (π / 2, arcOn e 0 (π / 2) l)) :=
      continuousAt_id.prodMk_nhds da.continuousAt
    have k2 := ((continuous_field_pair (e := e) (β := 0) he1).tendsto (π / 2, arcOn e 0 (π / 2) l)).comp k1
    simp only [arcOn_equator_ray he hb hb0, field_equator_ray hb hb0] at k2
    exact k2.mono_left nhdsWithin_le_nhds
  refine HasDerivAt.lhopital_zero_nhdsNE (f' := φ) (g' := fun a => 2 * (a - π / 2)) ?_ ?_ ?_ ?_ ?_ ?_
  · filter_upwards [nhdsWithin_le_nhds near] with a ha
    exact (hasDerivAt_reach_on he hc ha l).sub_const l
  · refine Eventually.of_forall fun a => ?_
    simpa using ((hasDerivAt_id' a).sub_const (π / 2)).fun_pow 2
  · filter_upwards [self_mem_nhdsWithin] with a ha
    exact mul_ne_zero two_ne_zero (sub_ne_zero.2 ha)
  · have := (hasDerivAt_reach_on (e := e) (β := 0) he hc half_mem l).continuousAt.tendsto.sub_const l
    change Tendsto (fun a => far e l a - l) _ (𝓝 (far e l (π / 2) - l)) at this
    rw [h0, sub_self] at this
    exact this.mono_left nhdsWithin_le_nhds
  · have : Continuous fun a : ℝ => (a - π / 2) ^ 2 := by fun_prop
    have := (this.tendsto (π / 2)).mono_left (nhdsWithin_le_nhds (s := {π / 2}ᶜ))
    simpa using this
  · have k1 := (hasDerivAt_iff_tendsto_slope.1 d1).mul c2
    refine ((k1.div_const 2).congr' ?_).trans (le_of_eq (by congr 1; ring))
    filter_upwards [self_mem_nhdsWithin] with a ha
    have ha' : a - π / 2 ≠ 0 := sub_ne_zero.2 ha
    rw [slope_def_field, f0, hφ]
    field_simp
    ring

end equator

/-! ### Two rays that meet too early -/

section early

variable {e b : ℝ}

/-- The second-order term of the excess is negative for `b > 2`. -/
lemma excess_neg {p q : ℝ} (hp : p ∈ Ioo 0 (π / 2)) (hq : q ∈ Ioo 0 π) :
    sin (p + q) ^ 2 * (sin (p - q) * cos (p - q) - sin p * cos p) +
      sin (p - q) ^ 2 * (sin (p + q) * cos (p + q) - sin p * cos p) < 0 := by
  have h1 : 0 < sin p := sin_pos_of_pos_of_lt_pi hp.1 (by linarith [hp.2, pi_pos])
  have h2 : 0 < cos p := cos_pos_of_mem_Ioo ⟨by linarith [hp.1, pi_pos], hp.2⟩
  have h3 : 0 < sin q := sin_pos_of_pos_of_lt_pi hq.1 hq.2
  have e1 : sin (p + q) ^ 2 * (sin (p - q) * cos (p - q) - sin p * cos p) +
      sin (p - q) ^ 2 * (sin (p + q) * cos (p + q) - sin p * cos p) =
      -(4 * sin p * cos p ^ 3 * sin q ^ 2) := by
    rw [sin_add, sin_sub, cos_add, cos_sub]
    have k1 := sin_sq_add_cos_sq p
    have k2 := sin_sq_add_cos_sq q
    generalize sin p = P at *
    generalize cos p = C at *
    generalize sin q = X at *
    generalize cos q = Y at *
    linear_combination (2 * C * P * Y ^ 2 * (X ^ 2 + Y ^ 2 - 1)) * k1 -
      (2 * C * P * (C ^ 2 * X ^ 2 + C ^ 2 * Y ^ 2 - Y ^ 2)) * k2
  rw [e1]
  have : 0 < 4 * sin p * cos p ^ 3 * sin q ^ 2 := by positivity
  linarith

/-- **Two rays that meet too early.** For `b > 2` there are two rays from a point of the equator, one to the
west and one to the east, that meet before their lengths are together as long as the ways to both cut
points. -/
theorem exists_early (he : e < 0) (hb : b ^ 2 = 1 - e) (hb2 : 2 < b) : ∃ A a, 0 < A ∧ A < a ∧ a < π / 2 ∧
    high e (π - 1) A = high e (π + 1) a ∧ far e (π - 1) A + far e (π + 1) a < far e π A + far e π a ∧
      far e π A < 2 * far e (π - 1) A ∧ far e π a < 2 * far e (π + 1) a := by
  have hb0 : 0 < b := by linarith
  have hc : 0 < cos (0 : ℝ) := by simp
  have hpi : 2 < π := by
    have h1 := cos_one_pos
    by_contra hcon
    push Not at hcon
    exact absurd (cos_nonpos_of_pi_div_two_le_of_le (x := 1) (by linarith) (by linarith [two_le_pi]))
      (not_le.2 h1)
  set p := π / b with hp
  set q := 1 / b with hq
  have p0 : p ∈ Ioo 0 (π / 2) := ⟨by positivity, div_lt_div_of_pos_left pi_pos two_pos hb2⟩
  have q0 : q ∈ Ioo 0 π := ⟨by positivity, by rw [hq, div_lt_iff₀ hb0]; nlinarith⟩
  have q1 : q < p := div_lt_div_of_pos_right (by linarith) hb0
  have e1 : (π - 1) / b = p - q := by rw [hp, hq]; ring
  have e2 : (π + 1) / b = p + q := by rw [hp, hq]; ring
  have q2 : q < π / 2 := by rw [hq, div_lt_iff₀ hb0]; nlinarith
  set s₁ := sin (p + q) with hs₁
  set s₂ := sin (p - q) with hs₂
  have s₂0 : 0 < s₂ := sin_pos_of_pos_of_lt_pi (by linarith) (by linarith [p0.2, q0.1])
  have s₁₂ : s₂ < s₁ := by
    have h1 : 0 < cos p := cos_pos_of_mem_Ioo ⟨by linarith [p0.1], p0.2⟩
    have h2 : 0 < sin q := sin_pos_of_pos_of_lt_pi q0.1 q0.2
    rw [hs₁, hs₂, sin_add, sin_sub]
    nlinarith [mul_pos h1 h2]
  have s₁0 : 0 < s₁ := s₂0.trans s₁₂
  have z0 : ∀ l, high e l (π / 2) = 0 := fun l => by unfold high; rw [rise_equator_ray]
  -- The first order along a line
  have first : ∀ l c : ℝ, Tendsto (fun δ => high e l (π / 2 - δ * c) / δ) (𝓝[>] 0) (𝓝 (sin (l / b) * c)) := by
    intro l c
    have h1 : HasDerivAt (fun δ : ℝ => π / 2 - δ * c) (-c) 0 := by
      simpa using ((hasDerivAt_id' (0 : ℝ)).mul_const c).const_sub (π / 2)
    have h2 := hasDerivAt_high he.le hb hb0 l
    rw [show π / 2 = π / 2 - 0 * c by ring] at h2
    have h3 := (h2.comp 0 h1).tendsto_slope_zero_right
    refine (h3.congr' ?_).trans (le_of_eq (by congr 1; ring))
    filter_upwards [self_mem_nhdsWithin] with δ _
    simp only [Function.comp_apply, zero_add, zero_mul, sub_zero, z0, smul_eq_mul]
    ring
  -- The ray to the west
  have near : ∀ᶠ δ in 𝓝[>] (0 : ℝ), δ ∈ Ioo 0 1 := Ioo_mem_nhdsGT one_pos
  have west : ∀ δ : ℝ, ∃ A, δ ∈ Ioo (0 : ℝ) 1 →
      A ∈ Ioo 0 π ∧ high e (π - 1) A = high e (π + 1) (π / 2 - δ * s₂) := by
    intro δ
    by_cases hδ : δ ∈ Ioo (0 : ℝ) 1
    · have ha : π / 2 - δ * s₂ ∈ Ioo 0 π := by
        have : δ * s₂ < 1 := by nlinarith [hδ.1, hδ.2, sin_le_one (p - q)]
        have : 0 < δ * s₂ := mul_pos hδ.1 s₂0
        constructor <;> linarith
      have hz := abs_lt.1 ((sq_lt_one_iff_abs_lt_one _).1
        (height_sq (τ := arcOn e 0 (π / 2 - δ * s₂) (π + 1)) hc ha))
      obtain ⟨A, hA, h⟩ := exists_azimuth_to he (μ := π - 1) hc (by linarith) (by linarith) hz.1 hz.2
      exact ⟨A, fun _ => ⟨hA, h⟩⟩
    · exact ⟨0, fun h => absurd h hδ⟩
  choose A hA using west
  have anti : StrictAntiOn (high e (π - 1)) (Ioo 0 π) := height_strictAnti he hc (by linarith) (by linarith)
  -- Its azimuth in the first order
  have inside : ∀ c : ℝ, ∀ᶠ δ in 𝓝[>] (0 : ℝ), π / 2 - δ * c ∈ Ioo 0 π := fun c => by
    have h1 : Continuous fun δ : ℝ => π / 2 - δ * c := by fun_prop
    have h2 := (h1.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
    rw [zero_mul, sub_zero] at h2
    exact h2.eventually (Ioo_mem_nhds (by linarith) (by linarith))
  have ratio : Tendsto (fun δ => (π / 2 - A δ) / δ) (𝓝[>] 0) (𝓝 s₁) := by
    have f2 := first (π + 1) s₂
    rw [e2] at f2
    refine tendsto_order.2 ⟨fun c hcs => ?_, fun c hcs => ?_⟩
    · have f1 := first (π - 1) c
      rw [e1] at f1
      have h1 := f1.eventually_lt f2 (by nlinarith)
      filter_upwards [h1, near, inside c] with δ k1 k2 k3
      obtain ⟨m1, m2⟩ := hA δ k2
      have k4 := (div_lt_div_iff_of_pos_right k2.1).1 k1
      rw [← m2] at k4
      have k5 := (anti.lt_iff_gt k3 m1).1 k4
      rw [lt_div_iff₀ k2.1]; linarith
    · have f1 := first (π - 1) c
      rw [e1] at f1
      have h1 := f2.eventually_lt f1 (by nlinarith)
      filter_upwards [h1, near, inside c] with δ k1 k2 k3
      obtain ⟨m1, m2⟩ := hA δ k2
      have k4 := (div_lt_div_iff_of_pos_right k2.1).1 k1
      rw [← m2] at k4
      have k5 := (anti.lt_iff_gt m1 k3).1 k4
      rw [div_lt_iff₀ k2.1]; linarith
  -- Both azimuths tend to a right angle
  have idd : Tendsto (fun δ : ℝ => δ) (𝓝[>] 0) (𝓝 0) := tendsto_id.mono_left nhdsWithin_le_nhds
  have toA : Tendsto A (𝓝[>] 0) (𝓝[≠] (π / 2)) := by
    refine tendsto_nhdsWithin_iff.2 ⟨?_, ?_⟩
    · have h1 := (ratio.mul idd).const_sub (π / 2)
      rw [mul_zero, sub_zero] at h1
      refine h1.congr' ?_
      filter_upwards [self_mem_nhdsWithin] with δ hδ
      have : δ ≠ 0 := ne_of_gt hδ
      field_simp; ring
    · filter_upwards [ratio.eventually (lt_mem_nhds s₁0), self_mem_nhdsWithin] with δ k1 k2 h
      rw [show A δ = π / 2 from h, sub_self, zero_div] at k1
      exact lt_irrefl _ k1
  have toa : Tendsto (fun δ => π / 2 - δ * s₂) (𝓝[>] 0) (𝓝[≠] (π / 2)) := by
    refine tendsto_nhdsWithin_iff.2 ⟨?_, ?_⟩
    · have h1 := (idd.mul_const s₂).const_sub (π / 2)
      rwa [zero_mul, sub_zero] at h1
    · filter_upwards [self_mem_nhdsWithin] with δ hδ h
      have : 0 < δ * s₂ := mul_pos hδ s₂0
      have h' : π / 2 - δ * s₂ = π / 2 := h
      linarith
  -- The lengths in the second order
  have second : ∀ (l s : ℝ) (B : ℝ → ℝ), Tendsto B (𝓝[>] 0) (𝓝[≠] (π / 2)) →
      Tendsto (fun δ => (π / 2 - B δ) / δ) (𝓝[>] 0) (𝓝 s) →
      Tendsto (fun δ => (far e l (B δ) - l) / δ ^ 2) (𝓝[>] 0)
        (𝓝 (b * sin (l / b) * cos (l / b) / 2 * s ^ 2)) := by
    intro l s B hB hs
    have h1 := ((far_tendsto he.le hb hb0 l).comp hB).mul (hs.pow 2)
    refine h1.congr' ?_
    filter_upwards [self_mem_nhdsWithin, (tendsto_nhdsWithin_iff.1 hB).2] with δ hδ hne
    have k1 : δ ≠ 0 := ne_of_gt hδ
    have k2 : B δ - π / 2 ≠ 0 := sub_ne_zero.2 hne
    simp only [Function.comp_apply]
    rw [div_pow, show (π / 2 - B δ) ^ 2 = (B δ - π / 2) ^ 2 by ring, div_mul_div_comm,
      mul_comm ((B δ - π / 2) ^ 2), mul_div_mul_right _ _ (pow_ne_zero 2 k2)]
  have ra : Tendsto (fun δ => (π / 2 - (π / 2 - δ * s₂)) / δ) (𝓝[>] 0) (𝓝 s₂) := by
    refine tendsto_const_nhds.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with δ hδ
    have : δ ≠ 0 := ne_of_gt hδ
    field_simp; ring
  have g1 := second (π - 1) s₁ A toA ratio
  have g2 := second (π + 1) s₂ _ toa ra
  have g3 := second π s₁ A toA ratio
  have g4 := second π s₂ _ toa ra
  rw [e1] at g1
  rw [e2] at g2
  have total := ((g1.add g2).sub g3).sub g4
  have sign : b * sin (p - q) * cos (p - q) / 2 * s₁ ^ 2 + b * sin (p + q) * cos (p + q) / 2 * s₂ ^ 2 -
      b * sin (π / b) * cos (π / b) / 2 * s₁ ^ 2 - b * sin (π / b) * cos (π / b) / 2 * s₂ ^ 2 < 0 := by
    have h1 := mul_neg_of_pos_of_neg (show 0 < b / 2 by positivity) (excess_neg p0 q0)
    rw [← hp]
    linarith
  -- The lengths in the limit
  have flat : ∀ (l : ℝ) (B : ℝ → ℝ), Tendsto B (𝓝[>] 0) (𝓝[≠] (π / 2)) →
      Tendsto (fun δ => far e l (B δ)) (𝓝[>] 0) (𝓝 l) := by
    intro l B hB
    have h1 := (hasDerivAt_reach_on (e := e) (β := 0) he.le hc half_mem l).continuousAt.tendsto
    rw [arcOn_equator_ray he.le hb hb0, reach_equator_ray hb hb0, mul_div_cancel₀ _ hb0.ne'] at h1
    exact h1.comp (tendsto_nhdsWithin_iff.1 hB).1
  have f1 := (flat π A toA).eventually_lt ((flat (π - 1) A toA).const_mul 2) (by linarith)
  have f2 := (flat π _ toa).eventually_lt ((flat (π + 1) _ toa).const_mul 2) (by linarith)
  obtain ⟨δ, h1, h2, h3, h4, h5⟩ := ((total.eventually (gt_mem_nhds sign)).and
    ((ratio.eventually (lt_mem_nhds s₁₂)).and (near.and (f1.and f2)))).exists
  obtain ⟨m1, m2⟩ := hA δ h3
  have d2 : 0 < δ ^ 2 := pow_pos h3.1 2
  refine ⟨A δ, π / 2 - δ * s₂, m1.1, ?_, by linarith [mul_pos h3.1 s₂0], m2, ?_, h4, h5⟩
  · rw [lt_div_iff₀ h3.1] at h2; linarith
  · rw [← add_div, ← sub_div, ← sub_div, div_neg_iff] at h1
    rcases h1 with ⟨_, h⟩ | ⟨h, _⟩ <;> linarith

end early

/-! ### The conjecture is false for `f < -1` -/

section false_beyond

variable {f : ℝ}

/-- Geodesics with different constants have different tracks. -/
lemma track_ne {g₁ g₂ : Geodesic} (hf : f < 1) (h : g₁.S ≠ g₂.S) : g₁.track f ≠ g₂.track f := by
  have key : ∀ {g g' : Geodesic}, g.track f ⊆ g'.track f → g.C ≤ g'.C := by
    intro g g' hsub
    obtain ⟨σ, hσ⟩ := hsub ⟨π / 2, rfl⟩
    have h1 := congrFun (congrArg (·.ofLp) hσ) 2
    simp only [Geodesic.point_two, sin_pi_div_two, mul_one] at h1
    have h2 := mul_left_cancel₀ (sub_pos.2 hf).ne' h1
    rw [← h2]
    exact mul_le_of_le_one_right g'.C_nonneg (sin_le_one σ)
  intro heq
  have hC := le_antisymm (key heq.subset) (key heq.symm.subset)
  refine h ((sq_eq_sq₀ g₁.S_nonneg g₂.S_nonneg).1 ?_)
  have h1 := g₁.circle
  have h2 := g₂.circle
  rw [hC] at h1
  linarith

/-- **Beyond `f = -1` the conjecture is false.** There are two segments of different geodesics, each of them
the only shortest path between its ends, that meet in a point `Q`. Another crossing of the geodesics is
closer to their midpoints than `Q`. -/
theorem karney_fails (hf : f < -1) : ∃ (g₁ g₂ : Geodesic) (u₁ v₁ u₂ v₂ q₁ q₂ r₁ r₂ : ℝ),
    g₁.track f ≠ g₂.track f ∧ OnlyShortest f g₁ u₁ v₁ ∧ OnlyShortest f g₂ u₂ v₂ ∧
      q₁ ∈ Icc u₁ v₁ ∧ q₂ ∈ Icc u₂ v₂ ∧ g₁.point f q₁ = g₂.point f q₂ ∧ g₁.point f r₁ = g₂.point f r₂ ∧
        (q₁, q₂) ≠ (r₁, r₂) ∧ g₁.fromMidpoint f u₁ v₁ r₁ + g₂.fromMidpoint f u₂ v₂ r₂ <
          g₁.fromMidpoint f u₁ v₁ q₁ + g₂.fromMidpoint f u₂ v₂ q₂ := by
  have hf0 : f ≤ 0 := by linarith
  have hf1 : f < 1 := by linarith
  have he : ecc f < 0 := by unfold ecc; nlinarith
  have hb : (1 - f) ^ 2 = 1 - ecc f := by unfold ecc; ring
  have hc : 0 < cos (0 : ℝ) := by simp
  have hpi := pi_pos
  obtain ⟨A, a, A0, Aa, a1, hz, h1, h2, h3⟩ := exists_early he hb (by linarith)
  have hA : A ∈ Ioo 0 π := ⟨A0, by linarith⟩
  have ha : a ∈ Ioo 0 π := ⟨by linarith, by linarith⟩
  have SA := clairaut_pos (β := 0) hc hA
  have Sa := clairaut_pos (β := 0) hc ha
  have mr : ∀ α : ℝ, StrictMono (reach (ecc f) 0 α) := fun α => mono_reach (ecc_lt_one hf1)
  -- Segments that end a little before the cut points
  have cont : ∀ {α : ℝ}, α ∈ Ioo 0 π → Tendsto (fun l => far (ecc f) l α) (𝓝[<] π) (𝓝 (far (ecc f) π α)) := by
    intro α hα
    have k1 := (hasDerivAt_arcOn (e := ecc f) (β := 0) (a := fun _ => α) he.le hc (hasDerivAt_const π α)
      (hasDerivAt_id' π) hα).continuousAt
    have k2 := (hasDerivAt_reach_arc (e := ecc f) (β := 0) (α := α) (arcOn (ecc f) 0 α π)).continuousAt
    exact (ContinuousAt.comp (f := fun l => arcOn (ecc f) 0 α l) k2 k1).tendsto.mono_left nhdsWithin_le_nhds
  have near : ∀ᶠ l in 𝓝[<] π, l ∈ Ioo 0 π := Ioo_mem_nhdsLT hpi
  obtain ⟨l, hl, hl'⟩ := ((((cont hA).add (cont ha)).eventually (lt_mem_nhds h1)).and near).exists
  have arcs : ∀ {α : ℝ}, α ∈ Ioo 0 π → 0 < arcOn (ecc f) 0 α l ∧ far (ecc f) l α ≤ far (ecc f) π α ∧
      0 < far (ecc f) l α := by
    intro α hα
    have hS := clairaut_pos (β := 0) hc hα
    have k1 := arcOn_pos (e := ecc f) he.le hS hl'.1
    refine ⟨k1, (mr α).monotone ?_, ?_⟩
    · rw [← (strictMono_swing (e := ecc f) (ecc_lt_one hf1) hS).le_iff_le, swing_arcOn he.le hS,
        swing_arcOn he.le hS]
      exact hl'.2.le
    · have := mr α k1
      rwa [reach_zero] at this
  obtain ⟨p1, p2, p3⟩ := arcs hA
  obtain ⟨p4, p5, p6⟩ := arcs ha
  obtain ⟨g₁, q₁, hS₁, k₁⟩ := exists_geodesic_side (f := f) (β := 0) hf1 hc hA 0 (s := -1) (Or.inr rfl)
  obtain ⟨g₂, q₂, hS₂, k₂⟩ := exists_geodesic_side (f := f) (β := 0) hf1 hc ha 0 (s := 1) (Or.inl rfl)
  have s₁ := k₁ (arcOn (ecc f) 0 A l)
  have s₂ := k₂ (arcOn (ecc f) 0 a l)
  have t₁ := k₁ (arcOn (ecc f) 0 A (π - 1))
  have t₂ := k₂ (arcOn (ecc f) 0 a (π + 1))
  rw [swing_arcOn he.le SA] at s₁ t₁
  rw [swing_arcOn he.le Sa] at s₂ t₂
  have d₁ : 0 < arcOn (ecc f) 0 A (π - 1) := arcOn_pos he.le SA (by linarith [two_le_pi])
  refine ⟨g₁, g₂, q₁ + -1 * arcOn (ecc f) 0 A l, q₁, q₂, q₂ + 1 * arcOn (ecc f) 0 a l, q₁, q₂,
    q₁ + -1 * arcOn (ecc f) 0 A (π - 1), q₂ + 1 * arcOn (ecc f) 0 a (π + 1), track_ne hf1 ?_, ?_, ?_,
    ⟨by linarith, le_rfl⟩, ⟨le_rfl, by linarith⟩, ?_, ?_, ?_, ?_⟩
  · rw [hS₁, hS₂, clairaut_zero, clairaut_zero]
    exact (sin_lt_sin_of_lt_of_le_pi_div_two (by linarith) a1.le Aa).ne
  · rw [onlyShortest_iff hf0 (by rw [hS₁]; exact SA) (by linarith)]
    linarith [s₁.2.2, hl'.2]
  · rw [onlyShortest_iff hf0 (by rw [hS₂]; exact Sa) (by linarith)]
    linarith [s₂.2.2, hl'.2]
  · -- The common start
    have k3 := (k₁ 0).1
    have k4 := (k₂ 0).1
    rw [mul_zero, add_zero, swing_zero, mul_zero, add_zero] at k3 k4
    rw [k3, k4]
    unfold rise; simp
  · -- The other crossing
    rw [t₁.1, t₂.1]
    have : rise 0 A (arcOn (ecc f) 0 A (π - 1)) = rise 0 a (arcOn (ecc f) 0 a (π + 1)) := hz
    rw [this]
    exact spot_congr (k := -1) (by push_cast; ring)
  · intro h
    have := congrArg Prod.fst h
    simp only at this
    linarith
  · -- The distances from the midpoints
    have a₁ : g₁.length f (q₁ + -1 * arcOn (ecc f) 0 A l) = g₁.length f q₁ - far (ecc f) l A := by
      have := s₁.2.1; unfold far; linarith
    have a₂ : g₂.length f (q₂ + 1 * arcOn (ecc f) 0 a l) = g₂.length f q₂ + far (ecc f) l a := by
      have := s₂.2.1; unfold far; linarith
    have b₁ : g₁.length f (q₁ + -1 * arcOn (ecc f) 0 A (π - 1)) = g₁.length f q₁ - far (ecc f) (π - 1) A := by
      have := t₁.2.1; unfold far; linarith
    have b₂ : g₂.length f (q₂ + 1 * arcOn (ecc f) 0 a (π + 1)) = g₂.length f q₂ + far (ecc f) (π + 1) a := by
      have := t₂.2.1; unfold far; linarith
    unfold Geodesic.fromMidpoint
    rw [a₁, a₂, b₁, b₂]
    have c₁ : |g₁.length f q₁ - far (ecc f) (π - 1) A - (g₁.length f q₁ - far (ecc f) l A +
        g₁.length f q₁) / 2| = far (ecc f) (π - 1) A - far (ecc f) l A / 2 := by
      rw [abs_of_nonpos (by linarith)]; ring
    have c₂ : |g₂.length f q₂ + far (ecc f) (π + 1) a - (g₂.length f q₂ + (g₂.length f q₂ +
        far (ecc f) l a)) / 2| = far (ecc f) (π + 1) a - far (ecc f) l a / 2 := by
      rw [abs_of_nonneg (by linarith)]; ring
    have c₃ : |g₁.length f q₁ - (g₁.length f q₁ - far (ecc f) l A + g₁.length f q₁) / 2| =
        far (ecc f) l A / 2 := by
      rw [abs_of_nonneg (by linarith)]; ring
    have c₄ : |g₂.length f q₂ - (g₂.length f q₂ + (g₂.length f q₂ + far (ecc f) l a)) / 2| =
        far (ecc f) l a / 2 := by
      rw [abs_of_nonpos (by linarith)]; ring
    rw [c₁, c₂, c₃, c₄]
    linarith

/-- Karney's conjecture for the flattening `f`. -/
def KarneyConjecture (f : ℝ) : Prop :=
  ∀ (g₁ g₂ : Geodesic) (u₁ v₁ u₂ v₂ q₁ q₂ r₁ r₂ : ℝ), g₁.track f ≠ g₂.track f →
    OnlyShortest f g₁ u₁ v₁ → OnlyShortest f g₂ u₂ v₂ → q₁ ∈ Icc u₁ v₁ → q₂ ∈ Icc u₂ v₂ →
      g₁.point f q₁ = g₂.point f q₂ → g₁.point f r₁ = g₂.point f r₂ → (q₁, q₂) ≠ (r₁, r₂) →
        g₁.fromMidpoint f u₁ v₁ q₁ + g₂.fromMidpoint f u₂ v₂ q₂ <
          g₁.fromMidpoint f u₁ v₁ r₁ + g₂.fromMidpoint f u₂ v₂ r₂

/-- **Karney's conjecture is true for `f` if and only if `-1 ≤ f`.** -/
theorem karney_iff (hf : f < 1) : KarneyConjecture f ↔ -1 ≤ f := by
  refine ⟨fun h => ?_, fun h g₁ g₂ u₁ v₁ u₂ v₂ q₁ q₂ r₁ r₂ hne O₁ O₂ hq₁ hq₂ hQ hR hQR =>
    karney_conjecture h hf hne O₁ O₂ hq₁ hq₂ hQ hR hQR⟩
  by_contra hcon
  push Not at hcon
  obtain ⟨g₁, g₂, u₁, v₁, u₂, v₂, q₁, q₂, r₁, r₂, hne, O₁, O₂, hq₁, hq₂, hQ, hR, hQR, hlt⟩ := karney_fails hcon
  exact lt_asymm hlt (h g₁ g₂ u₁ v₁ u₂ v₂ q₁ q₂ r₁ r₂ hne O₁ O₂ hq₁ hq₂ hQ hR hQR)

end false_beyond

end Crossings
