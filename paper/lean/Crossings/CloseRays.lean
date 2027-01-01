import Mathlib.Analysis.SpecialFunctions.Trigonometric.Sinc
import Crossings.PolarWay

/-!
# Rays close to a meridian

A ray that starts in `Q` with a small azimuth passes close to the pole. `off` is its distance from the plane
of the meridian of `Q`, divided by the sine of the azimuth. It has a limit for the azimuth `0`. As long as
this limit is positive, the longitude of the rays close to the meridian has changed by less than `π`.
-/

open Real Set Filter Topology intervalIntegral

namespace Crossings

section close

variable {e f β α a l τ t x y z : ℝ}

/-- The integral in `twist`. -/
noncomputable def drag (e β α τ : ℝ) : ℝ := -e * cos β * ∫ t in (0 : ℝ)..τ, 1 / (1 + vel e β α t)

/-- The distance from the plane of the meridian of the start, divided by the sine of the azimuth. -/
noncomputable def off (e β α τ : ℝ) : ℝ :=
  sin τ * cos (twist e β α τ) + fore β α τ * drag e β α τ * sinc (twist e β α τ)

lemma twist_eq : twist e β α τ = sin α * drag e β α τ := by unfold twist drag clairaut; ring

lemma sin_eq_mul_sinc (x : ℝ) : sin x = x * sinc x := by
  rcases eq_or_ne x 0 with rfl | h
  · simp
  · rw [sinc_of_ne_zero h]; field_simp

lemma sin_mul_off : sin α * off e β α τ =
    fore β α τ * sin (twist e β α τ) + side α τ * cos (twist e β α τ) := by
  rw [sin_eq_mul_sinc (twist e β α τ), show twist e β α τ * sinc (twist e β α τ) =
    sin α * drag e β α τ * sinc (twist e β α τ) by rw [← twist_eq]]
  unfold off side; ring

lemma continuous_drag : Continuous fun p : ℝ × ℝ => drag e β p.1 p.2 := by
  have h2 : Continuous (Function.uncurry fun (p : ℝ × ℝ) (t : ℝ) => 1 / (1 + vel e β p.1 t)) :=
    continuous_const.div (continuous_const.add continuous_vel_three) fun q => by
      have : 0 ≤ vel e β q.1.1 q.2 := sqrt_nonneg _
      positivity
  exact continuous_const.mul (continuous_parametric_intervalIntegral_of_continuous h2 continuous_snd)

lemma continuous_off : Continuous fun p : ℝ × ℝ => off e β p.1 p.2 := by
  have h1 : Continuous fun p : ℝ × ℝ => twist e β p.1 p.2 := by
    simp only [twist_eq]; exact (continuous_sin.comp continuous_fst).mul continuous_drag
  have h2 : Continuous fun p : ℝ × ℝ => fore β p.1 p.2 := by unfold fore; fun_prop
  unfold off
  exact ((continuous_sin.comp continuous_snd).mul (continuous_cos.comp h1)).add
    ((h2.mul continuous_drag).mul (continuous_sinc.comp h1))

/-- The ray as a point with a height and a longitude. -/
lemma ray_eq_place (hf : f < 1) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π) (τ : ℝ) :
    ray f β l a τ = place f β l 1 a τ := by
  have h1f : (1 - f) ≠ 0 := (sub_pos.2 hf).ne'
  obtain ⟨g, q, hS, h⟩ := exists_geodesic_side hf hβ ha l (Or.inl rfl)
  have h0 := (h 0).1
  rw [mul_zero, add_zero] at h0
  obtain ⟨α', hK, h'⟩ := g.exists_ray hf q (β := β) (l := l) (by
    rw [h0, start_eq_pt, pt_eq_spot hβ.le]; exact place_start) (Or.inl rfl)
  have c : cos α' = cos a := by
    have h2 := congrFun (congrArg (·.ofLp) ((h (π / 2)).1.symm.trans (h' (π / 2)).1)) 2
    change (1 - f) * rise β a (π / 2) = (1 - f) * rise β α' (π / 2) at h2
    have h3 := mul_left_cancel₀ h1f h2
    unfold rise at h3
    simp only [cos_pi_div_two, sin_pi_div_two, zero_mul, one_mul, zero_add] at h3
    exact (mul_right_cancel₀ hβ.ne' h3).symm
  have s : sin α' = sin a := by
    rw [hS, one_mul] at hK
    exact mul_left_cancel₀ hβ.ne' hK
  rw [← ray_congr c s, ← (h' τ).1, (h τ).1]; rfl

/-- The sign of `off` shows on which side of the meridian the ray is. -/
lemma sin_mul_off_eq (hf : f < 1) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π) (τ : ℝ) :
    sin a * off (ecc f) β a τ = √(1 - rise β a τ ^ 2) * sin (swing (ecc f) β a τ) := by
  have h := congrFun (congrArg (·.ofLp) (ray_eq_place (l := 0) hf hβ ha τ)) 1
  change fore β a τ * sin (0 + twist (ecc f) β a τ) + side a τ * cos (0 + twist (ecc f) β a τ) =
    √(1 - rise β a τ ^ 2) * sin (0 + 1 * swing (ecc f) β a τ) at h
  rw [zero_add, zero_add, one_mul] at h
  rw [sin_mul_off, h]

/-! ### The meridian itself -/

lemma vel_north (β t : ℝ) : vel e β 0 t = mer e (β + t) := by
  unfold vel mer
  rw [rise_north]; congr 1
  linear_combination e * sin_sq_add_cos_sq (β + t)

lemma integral_north {h : ℝ → ℝ} (β τ : ℝ) :
    ∫ t in (0 : ℝ)..τ, h (β + t) = ∫ x in β..(β + τ), h x := by
  rw [intervalIntegral.integral_comp_add_left (fun x => h x) β, add_zero]

/-- The two parts of the way over the pole. -/
lemma integral_over_pole {h : ℝ → ℝ} (hc : Continuous h) (hs : ∀ x, h (π - x) = h x) (β y : ℝ) :
    ∫ x in β..(π - y), h x = (∫ x in β..(π / 2), h x) + ∫ x in y..(π / 2), h x := by
  rw [← intervalIntegral.integral_add_adjacent_intervals (hc.intervalIntegrable β (π / 2))
    (hc.intervalIntegrable (μ := MeasureTheory.volume) (π / 2) (π - y))]
  congr 1
  have := intervalIntegral.integral_comp_sub_left (a := y) (b := π / 2) h π
  rw [show π - π / 2 = π / 2 by ring] at this
  rw [← this]; simp only [hs]

lemma reach_north (β y : ℝ) : reach e β 0 (π - y - β) = up e β + up e y := by
  unfold reach up
  simp only [vel_north]
  rw [integral_north (h := mer e), show β + (π - y - β) = π - y by ring,
    integral_over_pole continuous_mer mer_pi_sub]

lemma off_north_eq (β τ : ℝ) : off e β 0 τ =
    sin τ - e * cos β * cos (β + τ) * ∫ x in β..(β + τ), 1 / (1 + mer e x) := by
  have h0 : twist e β 0 τ = 0 := by rw [twist_eq, sin_zero, zero_mul]
  unfold off drag
  rw [h0, cos_zero, sinc_zero]
  simp only [vel_north]
  rw [integral_north (h := fun x => 1 / (1 + mer e x)), show fore β 0 τ = cos (β + τ) by
    unfold fore; rw [cos_zero, cos_add]; ring]
  ring

lemma off_north (hβ : β ∈ Ioo (-(π / 2)) (π / 2)) (hy : y ∈ Ioo (-(π / 2)) (π / 2)) :
    off e β 0 (π - y - β) = cos β * cos y * (share e β + share e y) := by
  have cβ : cos β ≠ 0 := (cos_pos_of_mem_Ioo hβ).ne'
  have cy : cos y ≠ 0 := (cos_pos_of_mem_Ioo hy).ne'
  rw [off_north_eq, show β + (π - y - β) = π - y by ring,
    integral_over_pole continuous_mer_inv (fun x => by rw [mer_pi_sub]), cos_pi_sub,
    show π - y - β = π - (y + β) by ring, sin_pi_sub, sin_add]
  unfold share
  rw [tan_eq_sin_div_cos, tan_eq_sin_div_cos]
  field_simp
  ring

/-- **The first cut point on a meridian is far away.** Where `off` is not positive, the way from the start
is at least as long as the shortest way over the pole. -/
theorem le_reach_of_off (he : e < 0) (hz : z ∈ Ioo 0 (π / 2)) (h0 : share e z = 0)
    (hβ : β ∈ Ioo (-(π / 2)) (π / 2)) (hτ : 0 < τ) (h : off e β 0 τ ≤ 0) :
    2 * up e z ≤ reach e β 0 τ := by
  have he1 : e < 1 := by linarith
  have hpi := pi_pos
  have cβ : 0 < cos β := cos_pos_of_mem_Ioo hβ
  have anti := (strictAnti_up he1).antitone
  rcases le_or_gt (β + τ) (π / 2) with h1 | h1
  · -- Before the pole
    exfalso
    have s : 0 < sin τ := sin_pos_of_pos_of_lt_pi hτ (by linarith [hβ.1])
    have c : 0 ≤ cos (β + τ) := cos_nonneg_of_mem_Icc ⟨by linarith [hβ.1], h1⟩
    have i : 0 ≤ ∫ x in β..(β + τ), 1 / (1 + mer e x) :=
      intervalIntegral.integral_nonneg (by linarith) fun t _ => by
        have := mer_pos he1 t; positivity
    rw [off_north_eq] at h
    have := mul_nonneg (mul_nonneg (mul_nonneg (neg_nonneg.2 he.le) cβ.le) c) i
    linarith
  rcases lt_or_ge (β + τ) (3 * π / 2) with h2 | h2
  · have hy : π - β - τ ∈ Ioo (-(π / 2)) (π / 2) := ⟨by linarith, by linarith⟩
    have e1 : π - (π - β - τ) - β = τ := by ring
    have k1 := off_north (e := e) hβ hy
    have k2 := reach_north (e := e) β (π - β - τ)
    rw [e1] at k1 k2
    rw [k1] at h
    rw [k2]
    refine two_latitudes he1 hz h0 hβ hy ?_
    have cy : 0 < cos (π - β - τ) := cos_pos_of_mem_Ioo hy
    by_contra hcon
    push Not at hcon
    exact absurd h (not_le.2 (by positivity))
  · -- Behind the other pole
    have h3 := (strictMono_reach (e := e) (β := β) (α := 0) he1).monotone
      (show π - -(π / 2) - β ≤ τ by linarith)
    rw [reach_north, up_neg] at h3
    have k1 := anti hβ.2.le
    have k2 : up e (π / 2) = 0 := by unfold up; exact intervalIntegral.integral_same
    have k3 := anti hz.1.le
    rw [k2] at h3 k1
    linarith

/-- **The rays close to the meridian.** As long as `off` is positive on the meridian, their longitudes have
changed by at most `π`. -/
theorem swing_le_of_off (hf : f < 0) (hβ : β ∈ Ioo (-(π / 2)) (π / 2)) (hτ : 0 < τ)
    (h : ∀ t ∈ Ioc 0 τ, 0 < off (ecc f) β 0 t) :
    ∀ᶠ α in 𝓝[>] (0 : ℝ), swing (ecc f) β α τ ≤ π := by
  have hf1 : f < 1 := by linarith
  have he : ecc f < 0 := by unfold ecc; nlinarith
  have he1 := ecc_lt_one hf1
  have hpi := pi_pos
  have cβ : 0 < cos β := cos_pos_of_mem_Ioo hβ
  rcases lt_or_ge (β + τ) (π / 2) with h1 | h1
  · exact swing_north he.le hβ hτ.le h1
  -- A place before the pole
  set T := (π / 2 - β) / 2 with hT
  have T0 : 0 < T := by rw [hT]; linarith [hβ.2]
  have T1 : T < τ := by rw [hT]; linarith [hβ.2]
  have pos := isCompact_Icc.eventually_forall_of_forall_eventually (x₀ := (0 : ℝ)) (K := Icc T τ)
    (P := fun α t => 0 < off (ecc f) β α t) fun t ht =>
      continuous_off.continuousAt.eventually (lt_mem_nhds (h t ⟨T0.trans_le ht.1, ht.2⟩))
  have near : ∀ᶠ α in 𝓝[>] (0 : ℝ), α ∈ Ioo 0 π := Ioo_mem_nhdsGT hpi
  filter_upwards [swing_north he.le hβ T0.le (by rw [hT]; linarith [hβ.2]),
    nhdsWithin_le_nhds pos, near] with α a1 a2 a3
  have hS := clairaut_pos cβ a3
  have mono := strictMono_swing (e := ecc f) (β := β) (α := α) he1 hS
  have hZ := swing_arcOn (e := ecc f) he.le hS π
  by_contra hcon
  push Not at hcon
  have b1 : arcOn (ecc f) β α π < τ := by rw [← mono.lt_iff_lt, hZ]; exact hcon
  have b2 : T ≤ arcOn (ecc f) β α π := by rw [← mono.le_iff_le, hZ]; exact a1
  have b3 := a2 _ ⟨b2, b1.le⟩
  have b4 := sin_mul_off_eq hf1 cβ a3 (arcOn (ecc f) β α π)
  rw [hZ, sin_pi, mul_zero] at b4
  exact absurd b4 (mul_pos (sin_pos_of_pos_of_lt_pi a3.1 a3.2) b3).ne'

end close

end Crossings
