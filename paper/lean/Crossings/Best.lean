import Crossings.Nearest
import Crossings.Oblate

/-!
# The bounds are the best ones

The smallest length to a cut point, and with it the smallest distance between two crossings, cannot be
replaced by a larger number. On a prolate ellipsoid a meridian and a ray close to it show this. On an oblate
one the equator and a geodesic close to it do.
-/

open Real Set Filter Topology

namespace Crossings

/-! ### The rays close to the shortest way over the pole -/

section limit

variable {f z : ℝ}

/-- The cut points of the rays close to the meridian. -/
lemma tendsto_arcOn (hf : f < 0) (hz : z ∈ Ioo 0 (π / 2)) (h0 : share (ecc f) z = 0) :
    Tendsto (fun α => arcOn (ecc f) z α π) (𝓝[>] 0) (𝓝 (π - 2 * z)) := by
  have hf1 : f < 1 := by linarith
  have he : ecc f < 0 := by unfold ecc; nlinarith
  have he1 := ecc_lt_one hf1
  have hpi := pi_pos
  have hz' : z ∈ Ioo (-(π / 2)) (π / 2) := ⟨by linarith [hz.1], hz.2⟩
  have cz : 0 < cos z := cos_pos_of_mem_Ioo hz'
  have anti := strictAnti_up (e := ecc f) he1
  have near : ∀ᶠ α in 𝓝[>] (0 : ℝ), α ∈ Ioo 0 π := Ioo_mem_nhdsGT hpi
  refine tendsto_order.2 ⟨fun τ₁ h1 => ?_, fun τ₂ h2 => ?_⟩
  · obtain ⟨τ, h3, h4⟩ := exists_between (max_lt h1 (show 0 < π - 2 * z by linarith [hz.2]))
    have h5 := (le_max_left _ _).trans_lt h3
    have h6 := (le_max_right _ _).trans_lt h3
    have pos : ∀ t ∈ Ioc 0 τ, 0 < off (ecc f) z 0 t := fun t ht => by
      by_contra hcon
      push Not at hcon
      have h7 := le_reach_of_off he hz h0 hz' ht.1 hcon
      rw [reach_north_sub] at h7
      have h8 : up (ecc f) (z + t) ≤ up (ecc f) (π - z) := by rw [up_pi_sub]; linarith
      have := anti.le_iff_ge.1 h8
      linarith [ht.2]
    filter_upwards [swing_le_of_off hf hz' h6 pos, near] with α a1 a2
    have hS := clairaut_pos cz a2
    refine h5.trans_le ?_
    rw [← (strictMono_swing (e := ecc f) he1 hS).le_iff_le, swing_arcOn he.le hS]; exact a1
  · obtain ⟨τ, h3, h4⟩ := exists_between (lt_min h2 (show π - 2 * z < 3 * π / 2 - z by linarith [hz.1]))
    have h5 := h4.trans_le (min_le_left _ _)
    have h6 := h4.trans_le (min_le_right _ _)
    have hy : π - z - τ ∈ Ioo (-(π / 2)) (π / 2) := ⟨by linarith, by linarith [hz.2]⟩
    have τ0 : 0 < τ := by linarith [hz.2]
    have neg : off (ecc f) z 0 τ < 0 := by
      have h7 := off_north (e := ecc f) hz' hy
      rw [show π - (π - z - τ) - z = τ by ring, h0, zero_add] at h7
      have h8 := strictMonoOn_share he1 hy hz' (by linarith)
      rw [h0] at h8
      rw [h7]
      exact mul_neg_of_pos_of_neg (mul_pos cz (cos_pos_of_mem_Ioo hy)) h8
    have ev : ∀ᶠ α in 𝓝[>] (0 : ℝ), off (ecc f) z α τ < 0 :=
      nhdsWithin_le_nhds ((continuous_off.comp (continuous_id.prodMk continuous_const)).continuousAt.eventually
        (gt_mem_nhds neg))
    filter_upwards [ev, near] with α a1 a2
    have hS := clairaut_pos cz a2
    have mono := strictMono_swing (e := ecc f) (β := z) (α := α) he1 hS
    refine lt_trans ?_ h5
    rw [← mono.lt_iff_lt, swing_arcOn he.le hS]
    by_contra hcon
    push Not at hcon
    have h7 := sin_mul_off_eq hf1 cz a2 τ
    have h8 := mono τ0
    rw [swing_zero] at h8
    have h9 : 0 ≤ √(1 - rise z α τ ^ 2) * sin (swing (ecc f) z α τ) :=
      mul_nonneg (sqrt_nonneg _) (sin_nonneg_of_nonneg_of_le_pi h8.le hcon)
    have := mul_neg_of_pos_of_neg (sin_pos_of_pos_of_lt_pi a2.1 a2.2) a1
    linarith

/-- Their lengths tend to the length of the shortest way over the pole. -/
lemma tendsto_cut (hf : f < 0) (hz : z ∈ Ioo 0 (π / 2)) (h0 : share (ecc f) z = 0) :
    Tendsto (fun α => cut (ecc f) z α) (𝓝[>] 0) (𝓝 (2 * up (ecc f) z)) := by
  have h1 : Tendsto (fun α : ℝ => (α, arcOn (ecc f) z α π)) (𝓝[>] 0) (𝓝 (0, π - 2 * z)) :=
    (tendsto_id.mono_left nhdsWithin_le_nhds).prodMk_nhds (tendsto_arcOn hf hz h0)
  have h2 := ((continuous_reach_pair (e := ecc f) (β := z)).tendsto (0, π - 2 * z)).comp h1
  have h3 : reach (ecc f) z 0 (π - 2 * z) = 2 * up (ecc f) z := by
    rw [reach_north_sub, show z + (π - 2 * z) = π - z by ring, up_pi_sub]; ring
  simp only at h2
  rwa [h3] at h2

lemma tendsto_height (hf : f < 0) (hz : z ∈ Ioo 0 (π / 2)) (h0 : share (ecc f) z = 0) :
    Tendsto (fun α => rise z α (arcOn (ecc f) z α π)) (𝓝[>] 0) (𝓝 (sin z)) := by
  have h1 : Tendsto (fun α : ℝ => (α, arcOn (ecc f) z α π)) (𝓝[>] 0) (𝓝 (0, π - 2 * z)) :=
    (tendsto_id.mono_left nhdsWithin_le_nhds).prodMk_nhds (tendsto_arcOn hf hz h0)
  have h2 := ((continuous_rise (β := z)).tendsto (0, π - 2 * z)).comp h1
  simp only at h2
  rwa [rise_north, show z + (π - 2 * z) = π - z by ring, sin_pi_sub] at h2

end limit

/-! ### The distances between crossings -/

/-- All distances between two different crossings of two different geodesics. -/
def gaps (f : ℝ) : Set ℝ := {d | ∃ (g₁ g₂ : Geodesic) (q₁ q₂ r₁ r₂ : ℝ), g₁.track f ≠ g₂.track f ∧
  g₁.point f q₁ = g₂.point f q₂ ∧ g₁.point f r₁ = g₂.point f r₂ ∧ (q₁, q₂) ≠ (r₁, r₂) ∧
    d = |g₁.length f r₁ - g₁.length f q₁| + |g₂.length f r₂ - g₂.length f q₂|}

section prolate

variable {f z : ℝ}

/-- A meridian and a ray close to it. -/
theorem exists_gap_prolate (hf : f < 0) (hz : z ∈ Ioo 0 (π / 2)) (h0 : share (ecc f) z = 0) {d : ℝ}
    (hd : 2 * (2 * up (ecc f) z) < d) : ∃ x ∈ gaps f, x < d := by
  have hf1 : f < 1 := by linarith
  have he : ecc f < 0 := by unfold ecc; nlinarith
  have he1 := ecc_lt_one hf1
  have hpi := pi_pos
  have hz' : z ∈ Ioo (-(π / 2)) (π / 2) := ⟨by linarith [hz.1], hz.2⟩
  have cz : 0 < cos z := cos_pos_of_mem_Ioo hz'
  have near : ∀ᶠ α in 𝓝[>] (0 : ℝ), α ∈ Ioo 0 π := Ioo_mem_nhdsGT hpi
  have t2 : Tendsto (fun α => up (ecc f) (arcsin (rise z α (arcOn (ecc f) z α π)))) (𝓝[>] 0)
      (𝓝 (up (ecc f) z)) := by
    have h1 := ((hasDerivAt_up (e := ecc f) (arcsin (sin z))).continuousAt.tendsto).comp
      ((continuous_arcsin.tendsto (sin z)).comp (tendsto_height hf hz h0))
    rwa [arcsin_sin hz'.1.le hz'.2.le] at h1
  obtain ⟨α, a1, a2, a3⟩ := (((tendsto_cut hf hz h0).add t2).eventually
    (gt_mem_nhds (show 2 * up (ecc f) z + up (ecc f) z < d - up (ecc f) z by linarith))).and
      (near.and (eventually_of_mem self_mem_nhdsWithin fun _ h => h)) |>.exists
  have hS := clairaut_pos cz a2
  set ζ := rise z α (arcOn (ecc f) z α π) with hζ
  have hζ1 : -1 < ζ ∧ ζ < 1 := abs_lt.1 ((sq_lt_one_iff_abs_lt_one _).1 (height_sq cz a2))
  obtain ⟨g₂, q₂, hg₂, k⟩ := exists_geodesic_side hf1 cz a2 0 (Or.inl rfl)
  set g₁ : Geodesic := ⟨0, 0, le_rfl, by positivity⟩ with hg₁
  have S₁ : g₁.S = 0 := sin_zero
  have hP := arcOn_pos (e := ecc f) (β := z) (α := α) he.le hS hpi
  have L₁ : |g₁.length f (π - arcsin ζ) - g₁.length f z| = up (ecc f) z + up (ecc f) (arcsin ζ) := by
    rw [length_meridian S₁, length_meridian S₁, up_pi_sub]
    have p1 := strictAnti_up (e := ecc f) he1 hz.2
    have p2 := strictAnti_up (e := ecc f) he1 (arcsin_lt_pi_div_two.2 hζ1.2)
    rw [show up (ecc f) (π / 2) = 0 from intervalIntegral.integral_same] at p1 p2
    rw [abs_of_nonneg (by linarith)]; ring
  have L₂ : |g₂.length f (q₂ + 1 * arcOn (ecc f) z α π) - g₂.length f q₂| = cut (ecc f) z α := by
    have h1 := (k (arcOn (ecc f) z α π)).2.1
    rw [one_mul] at h1
    rw [h1]
    have h2 := mono_reach (β := z) (a := α) he1 hP
    rw [reach_zero] at h2
    exact abs_of_pos h2
  refine ⟨_, ⟨g₁, g₂, z, q₂, π - arcsin ζ, q₂ + 1 * arcOn (ecc f) z α π, fun h => ?_, ?_, ?_, fun h => ?_, rfl⟩, ?_⟩
  · -- The meridian contains the pole
    have h1 : g₁.point f (π / 2) ∈ g₂.track f := h ▸ ⟨π / 2, rfl⟩
    obtain ⟨x, hx⟩ := h1
    have h2 := off_axis (f := f) g₂ (by rw [hg₂]; exact hS) x
    rw [hx, radius_sq, dd_eq' g₁.circle, S₁, cos_pi_div_two] at h2
    norm_num at h2
  · have h1 := (k 0).1
    rw [mul_zero, add_zero] at h1
    rw [h1, meridian_eq_pt g₁ S₁, pt_eq_spot cz.le]
    exact place_start.symm
  · rw [(k _).1, meridian_eq_pt g₁ S₁, swing_arcOn he.le hS, one_mul]
    refine pt_opposite ?_ ?_
    · rw [sin_pi_sub, sin_arcsin hζ1.1.le hζ1.2.le]
    · rw [cos_pi_sub, cos_arcsin]
  · have := congrArg Prod.snd h
    simp only at this
    linarith
  · rw [L₁, L₂]; linarith

/-- **No larger number is possible.** Slightly longer arcs than `2 * up e z` need not be shortest paths. -/
theorem exists_not_shortest (hf : f < 0) (hz : z ∈ Ioo 0 (π / 2)) (h0 : share (ecc f) z = 0) {c : ℝ}
    (hc : 2 * up (ecc f) z < c) : ∃ (g : Geodesic) (u v : ℝ), |g.length f v - g.length f u| ≤ c ∧
      ¬ IsShortest f g u v := by
  have hf1 : f < 1 := by linarith
  have he : ecc f < 0 := by unfold ecc; nlinarith
  have he1 := ecc_lt_one hf1
  have hpi := pi_pos
  have cz : 0 < cos z := cos_pos_of_mem_Ioo ⟨by linarith [hz.1], hz.2⟩
  obtain ⟨α, a1, a2⟩ := ((tendsto_cut hf hz h0).eventually (gt_mem_nhds hc)).and
    (Ioo_mem_nhdsGT hpi) |>.exists
  have hS := clairaut_pos cz a2
  have mr := mono_reach (β := z) (a := α) he1
  obtain ⟨τ, hτ⟩ := surjective_reach (e := ecc f) (β := z) (α := α) he.le ((cut (ecc f) z α + c) / 2)
  have h1 : arcOn (ecc f) z α π < τ := by
    rw [← mr.lt_iff_lt, hτ]; unfold cut at a1 ⊢; linarith
  have τ0 := (arcOn_pos (e := ecc f) (β := z) (α := α) he.le hS hpi).trans h1
  have r0 := mr τ0
  rw [reach_zero] at r0
  obtain ⟨g, q, -, k⟩ := exists_geodesic_side hf1 cz a2 0 (Or.inl rfl)
  have len := (k τ).2.1
  rw [one_mul] at len
  refine ⟨g, q, q + 1 * τ, ?_, fun h => ?_⟩
  · rw [len, abs_of_pos r0, hτ]; linarith
  · have h2 := swing_le_of_shortest (l := 0) (τ := τ) hf cz a2 (Or.inl rfl) fun D hD => by
      have h3 := h D (by
        have h4 := (k 0).1
        rw [mul_zero, add_zero] at h4
        rw [h4, (k τ).1]
        unfold place at hD
        rwa [show spot f (sin z) 0 = spot f (rise z α 0) (0 + 1 * swing (ecc f) z α 0) from
          place_start.symm] at hD)
      rwa [len, abs_of_pos r0] at h3
    have h3 := strictMono_swing (e := ecc f) he1 hS h1
    rw [swing_arcOn he.le hS] at h3
    linarith

end prolate

section oblate

variable {f : ℝ}

/-- The equator and a geodesic close to it. -/
theorem exists_gap (hf : f < 1) {d : ℝ} (hd : 2 * π * (1 - f) < d) : ∃ x ∈ gaps f, x < d := by
  have hpi := pi_pos
  have h1f : 0 < 1 - f := by linarith
  have c1 : Continuous (Function.uncurry fun (α t : ℝ) => ww (ecc f) (cos α) t) := by
    unfold ww dd; fun_prop
  have c2 : Continuous (Function.uncurry fun (α t : ℝ) => 1 / (1 + ww (ecc f) (cos α) t)) :=
    continuous_const.div (continuous_const.add c1) fun q => by
      have : 0 ≤ ww (ecc f) (cos q.1) q.2 := ww_nonneg
      change 1 + ww (ecc f) (cos q.1) q.2 ≠ 0
      positivity
  have c3 : Continuous fun α : ℝ => half (ecc f) (cos α) := by
    unfold half len; exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' c1 _ _
  have c4 : Continuous fun α : ℝ => turn (ecc f) (sin α) (cos α) := by
    unfold turn lag
    exact continuous_const.sub ((continuous_const.mul continuous_sin).mul
      (intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' c2 _ _))
  have v : |turn (ecc f) (sin (π / 2)) (cos (π / 2))| + |half (ecc f) (cos (π / 2))| = 2 * π * (1 - f) := by
    have h2 : half (ecc f) 0 = π * (1 - f) := by
      unfold half len; simp only [ww_of_equator hf]
      rw [intervalIntegral.integral_const, sub_zero, smul_eq_mul]
    have h3 : turn (ecc f) 1 0 = π * (1 - f) := by
      unfold turn lag; simp only [ww_of_equator hf]
      rw [intervalIntegral.integral_const, sub_zero, smul_eq_mul]
      have : 1 + (1 - f) ≠ 0 := by linarith
      unfold ecc; field_simp; ring
    rw [sin_pi_div_two, cos_pi_div_two, h2, h3, abs_of_pos (by positivity)]; ring
  have ev : ∀ᶠ α in 𝓝[<] (π / 2), |turn (ecc f) (sin α) (cos α)| + |half (ecc f) (cos α)| < d :=
    nhdsWithin_le_nhds ((c4.abs.add c3.abs).continuousAt.eventually (gt_mem_nhds (by
      change |turn (ecc f) (sin (π / 2)) (cos (π / 2))| + |half (ecc f) (cos (π / 2))| < d
      rw [v]; exact hd)))
  obtain ⟨α, a1, a2⟩ := (ev.and (Ioo_mem_nhdsLT (show 0 < π / 2 by linarith))).exists
  set g₁ : Geodesic := ⟨π / 2, 0, by positivity, le_rfl⟩ with hg₁
  set g₂ : Geodesic := ⟨α, 0, a2.1.le, a2.2.le⟩ with hg₂
  have C₁ : g₁.C = 0 := cos_pi_div_two
  have C₂ : 0 < g₂.C := cos_pos_of_mem_Ioo ⟨by linarith [a2.1], a2.2⟩
  have S₂ : 0 < g₂.S := sin_pos_of_pos_of_lt_pi a2.1 (by linarith [a2.2])
  have he := ecc_lt_one hf
  have L₁ : ∀ x, g₁.length f x = (1 - f) * x := fun x => by
    unfold Geodesic.length len
    rw [C₁]; simp only [ww_of_equator hf]
    rw [intervalIntegral.integral_const, sub_zero, smul_eq_mul, mul_comm]
  refine ⟨_, ⟨g₁, g₂, 0, 0, turn (ecc f) g₂.S g₂.C / (1 - f), π, fun h => ?_, ?_, ?_, fun h => ?_, rfl⟩, ?_⟩
  · -- The equator has no other latitudes
    have h1 : g₂.point f (π / 2) ∈ g₁.track f := h ▸ ⟨π / 2, rfl⟩
    obtain ⟨x, hx⟩ := h1
    have h2 := congrFun (congrArg (·.ofLp) hx) 2
    change (1 - f) * (g₁.C * sin x) = (1 - f) * (g₂.C * sin (π / 2)) at h2
    rw [C₁, sin_pi_div_two, zero_mul, mul_zero, mul_one] at h2
    exact absurd h2.symm (mul_pos h1f C₂).ne'
  · have a0 : ∀ g : Geodesic, g.angle f 0 = g.node := fun g => by unfold Geodesic.angle; rw [lag_zero]; ring
    refine (point_eq_iff hf).2 ⟨?_, ?_, ?_⟩ <;> simp [a0, hg₁, hg₂]
  · obtain ⟨b0, b1, b2⟩ := point_of_equator hf C₁ (turn (ecc f) g₂.S g₂.C / (1 - f))
    have e1 : g₁.node + (1 - f) * (turn (ecc f) g₂.S g₂.C / (1 - f)) = turn (ecc f) g₂.S g₂.C := by
      change 0 + _ = _
      field_simp; ring
    rw [e1] at b0 b1
    have e2 : g₂.angle f π = turn (ecc f) g₂.S g₂.C - π := by
      unfold Geodesic.angle turn; change 0 - _ = _; ring
    ext i
    fin_cases i
    · refine b0.trans ?_
      change _ = cos π * cos (g₂.angle f π) - g₂.S * sin π * sin (g₂.angle f π)
      rw [e2, cos_pi, sin_pi, cos_sub_pi]; ring
    · refine b1.trans ?_
      change _ = cos π * sin (g₂.angle f π) + g₂.S * sin π * cos (g₂.angle f π)
      rw [e2, cos_pi, sin_pi, sin_sub_pi]; ring
    · refine b2.trans ?_
      change _ = (1 - f) * (g₂.C * sin π)
      rw [sin_pi]; ring
  · have := congrArg Prod.snd h
    simp only at this
    exact hpi.ne this
  · rw [L₁, L₁, mul_zero, sub_zero, mul_div_cancel₀ _ h1f.ne']
    have h1 : g₂.length f π - g₂.length f 0 = half (ecc f) g₂.C := by
      unfold Geodesic.length half; rw [len_zero, sub_zero]
    rw [h1]; exact a1

end oblate

/-! ### The results with all integrals written out -/

section results

variable {f z : ℝ}

/-- **The distance between two crossings** on the sphere and on oblate ellipsoids: `2 π b` is the largest
number that no distance between two crossings falls below. -/
theorem isGLB_gaps (h₀ : 0 ≤ f) (hf : f < 1) : IsGLB (gaps f) (2 * π * (1 - f)) := by
  refine ⟨?_, fun d hd => ?_⟩
  · rintro _ ⟨g₁, g₂, q₁, q₂, r₁, r₂, hne, hQ, hR, hQR, rfl⟩
    exact spacing h₀ hf hne hQ hR hQR
  · by_contra hcon
    push Not at hcon
    obtain ⟨x, hx, hxd⟩ := exists_gap hf hcon
    exact absurd (hd hx) (not_le.2 hxd)

lemma share_eq_zero (h : tan z = -ecc f * ∫ x in z..(π / 2), 1 / (1 + √(1 - ecc f * cos x ^ 2))) :
    share (ecc f) z = 0 := by
  unfold share mer; rw [h]; ring

/-- **The latitude `z`** with which the shortest way to a cut point begins and ends. -/
theorem existsUnique_latitude (hf : f < 0) : ∃! z, z ∈ Ioo 0 (π / 2) ∧
    tan z = -ecc f * ∫ x in z..(π / 2), 1 / (1 + √(1 - ecc f * cos x ^ 2)) := by
  have he : ecc f < 0 := by unfold ecc; nlinarith
  obtain ⟨z, hz, h0⟩ := exists_latitude he
  refine ⟨z, ⟨hz, ?_⟩, fun y hy => latitude_unique (by linarith) hy.1 hz (share_eq_zero hy.2) h0⟩
  unfold share mer at h0; linarith

/-- **The smallest length to a cut point** of a prolate ellipsoid with `-1 ≤ f < 0`. -/
theorem cutLength_prolate (hf0 : -1 ≤ f) (hf : f < 0) (hz : z ∈ Ioo 0 (π / 2))
    (h : tan z = -ecc f * ∫ x in z..(π / 2), 1 / (1 + √(1 - ecc f * cos x ^ 2))) :
    IsCutLength f (2 * ∫ x in z..(π / 2), √(1 - ecc f * cos x ^ 2)) := by
  have h0 := share_eq_zero h
  refine ⟨fun g u v huv => isShortest_of_length_le hf0 hf hz h0 huv, fun c hc => ?_⟩
  by_contra hcon
  push Not at hcon
  obtain ⟨g, u, v, h1, h2⟩ := exists_not_shortest hf hz h0 hcon
  exact h2 (hc g u v h1)

/-- **The distance between two crossings** on prolate ellipsoids with `-1 ≤ f < 0`: twice the smallest length
to a cut point is the largest number that no distance between two crossings falls below. -/
theorem isGLB_gaps_prolate (hf0 : -1 ≤ f) (hf : f < 0) (hz : z ∈ Ioo 0 (π / 2))
    (h : tan z = -ecc f * ∫ x in z..(π / 2), 1 / (1 + √(1 - ecc f * cos x ^ 2))) :
    IsGLB (gaps f) (2 * (2 * ∫ x in z..(π / 2), √(1 - ecc f * cos x ^ 2))) := by
  have h0 := share_eq_zero h
  refine ⟨?_, fun d hd => ?_⟩
  · rintro _ ⟨g₁, g₂, q₁, q₂, r₁, r₂, hne, hQ, hR, hQR, rfl⟩
    exact spacing_prolate hf0 hf hz h0 hne hQ hR hQR
  · by_contra hcon
    push Not at hcon
    obtain ⟨x, hx, hxd⟩ := exists_gap_prolate hf hz h0 hcon
    exact absurd (hd hx) (not_le.2 hxd)

/-- **The distance between two crossings** for all `-1 ≤ f < 1`. If `c` is the smallest length to a cut point,
two different crossings are never closer to each other than `2 c`, and no larger number has this property. -/
theorem spacing_theorem (hf0 : -1 ≤ f) (hf : f < 1) {c : ℝ} (hc : IsCutLength f c) :
    IsGLB (gaps f) (2 * c) := by
  rcases le_or_gt 0 f with h | h
  · rw [hc.unique (cutLength_oblate h hf), ← mul_assoc]; exact isGLB_gaps h hf
  · obtain ⟨z, ⟨hz, hz'⟩, -⟩ := existsUnique_latitude h
    rw [hc.unique (cutLength_prolate hf0 h hz hz')]; exact isGLB_gaps_prolate hf0 h hz hz'

/-- **Test for the closest crossing** for all `-1 ≤ f < 1`. A crossing whose distance from the given positions
`s₁` and `s₂` is at most the smallest length to a cut point is a closest one. -/
theorem closest_theorem {g₁ g₂ : Geodesic} (hf0 : -1 ≤ f) (hf : f < 1) {c : ℝ} (hc : IsCutLength f c)
    (hne : g₁.track f ≠ g₂.track f) {q₁ q₂ r₁ r₂ : ℝ} (hQ : g₁.point f q₁ = g₂.point f q₂)
    (hR : g₁.point f r₁ = g₂.point f r₂) (s₁ s₂ : ℝ)
    (hd : |g₁.length f q₁ - s₁| + |g₂.length f q₂ - s₂| ≤ c) :
    |g₁.length f q₁ - s₁| + |g₂.length f q₂ - s₂| ≤ |g₁.length f r₁ - s₁| + |g₂.length f r₂ - s₂| := by
  by_cases hQR : (q₁, q₂) = (r₁, r₂)
  · obtain ⟨rfl, rfl⟩ := Prod.mk.injEq .. ▸ hQR
    exact le_rfl
  · have h1 : 2 * c ≤ |g₁.length f r₁ - g₁.length f q₁| + |g₂.length f r₂ - g₂.length f q₂| :=
      (spacing_theorem hf0 hf hc).1 ⟨g₁, g₂, q₁, q₂, r₁, r₂, hne, hQ, hR, hQR, rfl⟩
    have h2 := abs_sub_le (g₁.length f r₁) s₁ (g₁.length f q₁)
    have h3 := abs_sub_le (g₂.length f r₂) s₂ (g₂.length f q₂)
    rw [abs_sub_comm s₁] at h2
    rw [abs_sub_comm s₂] at h3
    linarith

end results

end Crossings
