import Crossings.Gain

/-!
# The excess is not negative

This file follows the meeting point of two geodesics while one of them turns about the point `Q`. The
result is the inequality between the lengths up to the meeting point and up to both cut points, on all
prolate ellipsoids whose axis is at most twice as long as the diameter of the equator.
-/

open Real Set Filter Topology

namespace Crossings

/-! ### The direction at the cut point -/

section dip

variable {e β α a A : ℝ}

/-- The slope of the ray at its cut point. It is negative if the ray descends there. -/
noncomputable def dip (e β α : ℝ) : ℝ := rise' β α (arcOn e β α π)

lemma hasDerivAt_dip (he : e < 0) (hβ : 0 < cos β) (h0 : α ∈ Ioo 0 π) :
    HasDerivAt (dip e β) (-(rise β α (arcOn e β α π) * ((0 - tilt e β α (arcOn e β α π) * 1) /
      pace e β α (arcOn e β α π))) - cos (arcOn e β α π) * clairaut β α * 1) α :=
  hasDerivAt_rise' (β := β) (hasDerivAt_id' α)
    (hasDerivAt_arcOn he.le hβ (hasDerivAt_id' α) (hasDerivAt_const α π) h0)

/-- Where the cut point is a vertex, the slope there grows with the azimuth. -/
lemma dip_rate (he : e < 0) (he3 : -3 ≤ e) (hβ : 0 < cos β) (h0 : α ∈ Ioo 0 π)
    (hS1 : clairaut β α < 1) (h : dip e β α = 0) : 0 < -(rise β α (arcOn e β α π) *
      ((0 - tilt e β α (arcOn e β α π) * 1) / pace e β α (arcOn e β α π))) -
        cos (arcOn e β α π) * clairaut β α * 1 := by
  have he1 : e < 1 := by linarith
  have hS := clairaut_pos hβ h0
  have hp := arcOn_pos (e := e) (β := β) (α := α) he.le hS pi_pos
  have hs := swing_arcOn (e := e) he.le hS π
  have hv := vel_pos (β := β) (α := α) (τ := arcOn e β α π) he1
  have hd := rad_pos (τ := arcOn e β α π) hS
  have hr := rad_eq (β := β) (α := α) (τ := arcOn e β α π)
  unfold dip at h
  have w := wron_half_pos he.le he3 hS hS1 hp (by rw [hs]; linarith [pi_pos]) fun t ht =>
    field_pos_of_swing he hS ht.1 (by
      rw [← hs]; exact ((strictMono_swing (e := e) he1 hS).monotone ht.2.le))
  unfold wron at w
  rw [hs, h, show 1 / 2 * (π - 0) = π / 2 by ring, cos_pi_div_two, sin_pi_div_two] at w
  have w2 := (div_pos_iff_of_pos_right (sqrt_pos.2 hd)).1 w
  simp only [mul_zero, zero_mul, zero_div, add_zero, zero_sub, mul_one] at w2
  have w3 : field' e β α (arcOn e β α π) < 0 := by
    by_contra hcon
    push Not at hcon
    have : 0 ≤ rad β α (arcOn e β α π) * field' e β α (arcOn e β α π) / clairaut β α := by positivity
    linarith
  have e1 : -(rise β α (arcOn e β α π) * ((0 - tilt e β α (arcOn e β α π) * 1) /
      pace e β α (arcOn e β α π))) - cos (arcOn e β α π) * clairaut β α * 1 =
      -(clairaut β α * field' e β α (arcOn e β α π)) := by
    unfold tilt pace field'
    rw [h] at hr ⊢
    rw [hr]
    field_simp
    ring
  rw [e1]
  nlinarith

/-- The sign for a start on the equator. -/
lemma dip_equator (he : e < 0) (he3 : -3 ≤ e) (hβ : 0 < cos β) (hβ0 : sin β = 0)
    (hA : A ∈ Ioo (π / 2) π) : 0 ≤ dip e β A := by
  have he1 : e < 1 := by linarith
  have hpi := pi_pos
  have hA' : A ∈ Ioo 0 π := ⟨by linarith [hA.1], hA.2⟩
  have hS := clairaut_pos hβ hA'
  by_contra hcon
  push Not at hcon
  have hs := swing_arcOn (e := e) he.le hS π
  obtain ⟨N, τN, s, h1, s0, s1, hk, hN, hC, hr, hq⟩ := exists_vertex_descending hS hcon
  have hSN : 0 < clairaut N (π / 2) := by rw [hk]; exact hS
  have monoN := strictMono_swing (e := e) (β := N) (α := π / 2) he1 hSN
  obtain ⟨p1, p2, p3⟩ := quarter_bounds he he3 hN hC
  have x0 : swing e β A τN = swing e N (π / 2) τN := by
    have := swing_shift (e := e) hS hk hr (-τN)
    rw [add_neg_cancel, swing_zero, swing_vertex_neg] at this
    linarith
  rw [h1, swing_shift (e := e) hS hk hr s, x0] at hs
  have c0 : cos τN = 0 := by
    have := hr (-τN)
    rw [add_neg_cancel, rise_vertex, cos_neg] at this
    have h3 : rise β A 0 = 0 := by unfold rise; simp [hβ0]
    rw [h3] at this
    exact (mul_eq_zero.1 this.symm).resolve_left hC.ne'
  have s2 : sin τN < 0 := by
    have : cos A * cos β < 0 :=
      mul_neg_of_neg_of_pos (cos_neg_of_pi_div_two_lt_of_lt hA.1 (by linarith [hA.2])) hβ
    rw [hq] at this
    by_contra h3
    push Not at h3
    exact absurd this (not_lt.2 (mul_nonneg hC.le h3))
  have x1 : 0 < swing e N (π / 2) s := by have := monoN s0; rwa [swing_zero] at this
  rcases le_or_gt τN 0 with h3 | h3
  · have h4 : π / 2 ≤ -τN := by
      by_contra h5
      push Not at h5
      have : 0 < cos (-τN) := cos_pos_of_mem_Ioo ⟨by linarith, h5⟩
      rw [cos_neg, c0] at this
      exact lt_irrefl _ this
    have h5 := monoN.monotone h4
    have h6 := monoN s1
    rw [swing_vertex_neg] at h5
    linarith
  · have h4 : π < τN := by
      by_contra h5
      push Not at h5
      exact absurd s2 (not_lt.2 (sin_nonneg_of_nonneg_of_le_pi h3.le h5))
    have h5 := monoN h4
    linarith

/-- **If a ray descends at its cut point, then all rays that start farther to the north do so, too.** -/
theorem dip_inherit (he : e < 0) (he3 : -3 ≤ e) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π)
    (hA : A ∈ Ioo 0 π) (haA : a ≤ A) (h : dip e β A < 0) : dip e β a < 0 := by
  by_contra hcon
  push Not at hcon
  have hpi := pi_pos
  have sub : Icc a A ⊆ Ioo 0 π := fun x hx => ⟨ha.1.trans_le hx.1, hx.2.trans_lt hA.2⟩
  have hc : ContinuousOn (dip e β) (Icc a A) := fun x hx =>
    (hasDerivAt_dip he hβ (sub hx)).continuousAt.continuousWithinAt
  have hcl : IsClosed (Icc a A ∩ dip e β ⁻¹' Ici 0) :=
    hc.preimage_isClosed_of_isClosed isClosed_Icc isClosed_Ici
  have hK : IsCompact (Icc a A ∩ dip e β ⁻¹' Ici 0) := isCompact_Icc.of_isClosed_subset hcl inter_subset_left
  obtain ⟨m1, m2⟩ := hK.sSup_mem ⟨a, left_mem_Icc.2 haA, hcon⟩
  set x := sSup (Icc a A ∩ dip e β ⁻¹' Ici 0)
  have m2' : 0 ≤ dip e β x := m2
  have hlt : x < A := lt_of_le_of_ne m1.2 fun h1 => by rw [h1] at m2'; linarith
  have after : ∀ y ∈ Ioc x A, dip e β y < 0 := fun y hy => by
    by_contra h1
    exact absurd (le_csSup hK.bddAbove ⟨⟨m1.1.trans hy.1.le, hy.2⟩, not_lt.1 h1⟩) (not_le.2 hy.1)
  have hx := sub m1
  have hd := hasDerivAt_dip he hβ hx
  have h0 : dip e β x = 0 := by
    refine le_antisymm (le_of_tendsto (hd.continuousAt.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi x))) ?_) m2'
    filter_upwards [Ioc_mem_nhdsGT hlt] with y hy using (after y hy).le
  have hS := clairaut_pos hβ hx
  have S1 : clairaut β x ≤ 1 := by
    unfold clairaut
    have := cos_le_one β
    have := sin_le_one x
    have : 0 < sin x := sin_pos_of_pos_of_lt_pi hx.1 hx.2
    nlinarith
  rcases S1.eq_or_lt with h1 | h1
  · -- The equator
    unfold clairaut at h1
    have a1 := cos_le_one β
    have a2 := sin_le_one x
    have a3 : 0 < sin x := sin_pos_of_pos_of_lt_pi hx.1 hx.2
    have a4 : cos β = 1 := by nlinarith
    have a5 : sin x = 1 := by rw [a4, one_mul] at h1; exact h1
    have a6 : sin β = 0 := by
      have := sin_sq_add_cos_sq β
      rw [a4] at this
      nlinarith
    have a7 : x = π / 2 := by
      have h2 := sin_sq_add_cos_sq x
      rw [a5] at h2
      have h3 : cos x = 0 := by nlinarith
      rcases lt_trichotomy x (π / 2) with h4 | h4 | h4
      · exact absurd h3 (cos_pos_of_mem_Ioo ⟨by linarith [hx.1], h4⟩).ne'
      · exact h4
      · exact absurd h3 (cos_neg_of_pi_div_two_lt_of_lt h4 (by linarith [hx.2])).ne
    exact absurd h (not_lt.2 (dip_equator he he3 hβ a6 ⟨by rw [← a7]; exact hlt, hA.2⟩))
  · have pos := dip_rate he he3 hβ hx h1 h0
    have h2 := (hasDerivAt_iff_tendsto_slope.1 hd).mono_left
      (nhdsWithin_mono x (fun y (hy : y ∈ Ioi x) => (ne_of_gt hy : y ≠ x)))
    refine absurd pos (not_lt.2 (le_of_tendsto h2 ?_))
    filter_upwards [Ioc_mem_nhdsGT hlt] with y hy
    rw [slope_def_field, h0, sub_zero]
    exact div_nonpos_of_nonpos_of_nonneg (after y hy).le (by linarith [hy.1])

/-- **A ray that descends at its cut point returns to the meridian of its start in the south.** -/
lemma returns_south (he : e < 0) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π) (h : dip e β a < 0) :
    rise β a (arcOn e β a (2 * π)) < sin β := by
  have he1 : e < 1 := by linarith
  have hpi := pi_pos
  have hS := clairaut_pos hβ ha
  have hs := swing_arcOn (e := e) he.le hS π
  obtain ⟨β', α', c1, m1, hk, hr, h1, h2⟩ := exists_shift (β := β) (α := a) hS (arcOn e β a π)
  have hS' : 0 < clairaut β' α' := by rw [hk]; exact hS
  have ca : cos α' < 0 := by
    unfold dip at h
    rw [← h2] at h
    by_contra h3
    push Not at h3
    exact absurd h (not_lt.2 (mul_nonneg h3 c1.le))
  have m2 : π / 2 < α' := by
    by_contra h3
    push Not at h3
    exact absurd ca (not_lt.2 (cos_nonneg_of_mem_Icc ⟨by linarith [m1.1], h3⟩))
  have m3 : π - α' ∈ Ioo 0 π := ⟨by linarith [m1.2], by linarith [m1.1]⟩
  have hS'' := clairaut_pos c1 m3
  have sh := swing_shift (e := e) hS hk hr
  -- The way forward and the way back
  have k1 : arcOn e β a (2 * π) = arcOn e β a π + arcOn e β' α' π := by
    refine (strictMono_swing (e := e) he1 hS).injective ?_
    rw [swing_arcOn he.le hS, sh, hs, swing_arcOn he.le hS']; ring
  have k2 : arcOn e β' (π - α') π = arcOn e β a π := by
    have h3 := sh (-arcOn e β a π)
    rw [add_neg_cancel, swing_zero, hs] at h3
    have h4 : swing e β' (π - α') (arcOn e β a π) = π := by rw [swing_backward]; linarith
    have h5 := arcOn_swing (e := e) he.le hS'' (arcOn e β a π)
    rwa [h4] at h5
  have k3 : rise β' (π - α') (arcOn e β a π) = sin β := by
    have h3 := hr (-arcOn e β a π)
    rw [add_neg_cancel] at h3
    rw [rise_backward, ← h3]; unfold rise; simp
  have key := height_strictAnti he c1 hpi le_rfl m3 m1 (by linarith)
  simp only at key
  rw [k2, k3] at key
  rw [k1, hr]; exact key

end dip

/-! ### Turning the ray to the east -/

section turn

variable {e b β a α τ : ℝ}

/-- A function with a negative derivative is smaller immediately afterwards. -/
lemma lt_after {F : ℝ → ℝ} {F' x : ℝ} (h : HasDerivAt F F' x) (h0 : F' < 0) : ∀ᶠ y in 𝓝[>] x, F y < F x := by
  have h1 := (hasDerivAt_iff_tendsto_slope.1 h).mono_left
    (nhdsWithin_mono x (fun y (hy : y ∈ Ioi x) => (ne_of_gt hy : y ≠ x)))
  filter_upwards [h1.eventually (gt_mem_nhds h0), self_mem_nhdsWithin] with y hy hy'
  rw [slope_def_field, div_neg_iff] at hy
  have : x < y := hy'
  rcases hy with ⟨_, h3⟩ | ⟨h3, _⟩ <;> linarith

/-- At the cut point there is no excess. -/
lemma gain_start (he : e < 0) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π) (h : swing e β a τ = π) :
    gain e β a τ = 0 := by
  have h1 := arcOn_swing (e := e) he.le (clairaut_pos hβ ha) τ
  rw [h] at h1
  unfold gain cut
  rw [mate_start he hβ ha h]
  simp only [h1]; ring

lemma continuousOn_gain (he : e < 0) (hβ : 0 < cos β) {K : Set (ℝ × ℝ)}
    (hK : ∀ p ∈ K, p.1 ∈ Ioo 0 π ∧ π ≤ swing e β p.1 p.2 ∧ swing e β p.1 p.2 < 2 * π) :
    ContinuousOn (fun p : ℝ × ℝ => gain e β p.1 p.2) K := fun p hp => by
  obtain ⟨h0, h1, h2⟩ := hK p hp
  have hm : Tendsto (fun q : ℝ × ℝ => mate e β q.1 q.2) (𝓝[K] p) (𝓝 (mate e β p.1 p.2)) :=
    mate_tendsto he hβ (P := fun q => q) (tendsto_id.mono_left nhdsWithin_le_nhds) h0 h1 h2
      (by filter_upwards [self_mem_nhdsWithin] with q hq using (hK q hq).2.1)
  have cR := continuous_reach_pair (e := e) (β := β)
  have c1 := (cR.tendsto p).mono_left (nhdsWithin_le_nhds (s := K))
  have c2 := (cR.tendsto (mate e β p.1 p.2)).comp hm
  have c3 := ((hasDerivAt_cut he.le hβ (mate_spec he hβ h0 h1 h2).1).continuousAt.tendsto).comp
    ((continuous_fst.tendsto _).comp hm)
  have c4 := ((hasDerivAt_cut he.le hβ h0).continuousAt.tendsto).comp
    ((continuous_fst.tendsto p).mono_left (nhdsWithin_le_nhds (s := K)))
  exact ((c1.add c2).sub c3).sub c4

lemma cut'_of_dip (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π) :
    0 < fall β a (arcOn e β a π) ↔ dip e β a < 0 := by
  have hS := clairaut_pos hβ ha
  unfold fall dip
  rw [div_pos_iff_of_pos_right hS, neg_pos]

/-- The product of `field` and `meet` is at most its value at the cut point, before and behind a conjugate
point. -/
lemma field_mul_meet_le_cut' (hb : b ^ 2 = 1 - e) (hb1 : 1 < b) (hb2 : b ≤ 2) (hβ : 0 < cos β)
    (ha : a ∈ Ioo 0 π) (hd : dip e β a < 0) (h1 : π ≤ swing e β a τ) (h2 : swing e β a τ < 2 * π) :
    0 < meet e β a τ ∧ field e β a τ * meet e β a τ ≤ cut' e β a := by
  have he : e < 0 := by nlinarith
  have he1 : e < 1 := by linarith
  have he3 : -3 ≤ e := by nlinarith
  have hpi := pi_pos
  have hS := clairaut_pos hβ ha
  have hZ := swing_arcOn (e := e) he.le hS π
  have hτ : arcOn e β a π ≤ τ := by
    rw [← (strictMono_swing (e := e) he1 hS).le_iff_le, hZ]; exact h1
  have hf := (cut'_of_dip hβ ha).2 hd
  have hm := meet_pos he hβ ha hZ hτ h2 hf
  have S1 : clairaut β a < 1 := by
    have h3 := rad_eq (β := β) (α := a) (τ := arcOn e β a π)
    have h4 := rad_le_one (β := β) (α := a) (τ := arcOn e β a π)
    unfold dip at hd
    nlinarith [sq_pos_of_neg hd]
  have hJZ : 0 < field e β a (arcOn e β a π) :=
    field_pos_of_swing he hS (arcOn_pos he.le hS hpi) hZ.le
  refine ⟨hm, ?_⟩
  unfold cut'
  rcases le_or_gt (field e β a τ) 0 with h3 | h3
  · exact (mul_nonpos_of_nonpos_of_nonneg h3 hm.le).trans (mul_pos hf hJZ).le
  · rw [mul_comm (fall β a _)]
    exact field_mul_meet_le he hβ ha hZ hτ h2 hb hb1 hb2 hf (field_pos_before he he3 hS S1 h2.le h3)

/-- **One step.** If the ray to the east turns a little to the south, the meeting point can be moved so that
the excess does not grow and the azimuth of the ray to the west falls. -/
lemma turn_step (hb : b ^ 2 = 1 - e) (hb1 : 1 < b) (hb2 : b ≤ 2) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π)
    (hd : dip e β a < 0) (h1 : π < swing e β a τ) (h2 : swing e β a τ < 2 * π) {η : ℝ} (hη : 0 < η) :
    ∃ t' : ℝ, ∀ᶠ u in 𝓝[>] (0 : ℝ), a + u ∈ Ioo 0 π ∧ π < swing e β (a + u) (τ + t' * u) ∧
      swing e β (a + u) (τ + t' * u) < 2 * π ∧
      (mate e β (a + u) (τ + t' * u)).1 < (mate e β a τ).1 ∧
      gain e β (a + u) (τ + t' * u) - η * (a + u) < gain e β a τ - η * a := by
  have he : e < 0 := by nlinarith
  have he1 : e < 1 := by linarith
  obtain ⟨hm, hle⟩ := field_mul_meet_le_cut' hb hb1 hb2 hβ ha hd h1.le h2
  obtain ⟨c₁, hc₁, dc⟩ := mate_rate he hβ ha h1 h2 hm
  obtain ⟨d1, _⟩ := hasDerivAt_mate (a := fun _ => a) (t := fun t => t) (u := τ) he hβ
    (hasDerivAt_const τ a) (hasDerivAt_id' τ) ha h1 h2
  have ec := dc.unique d1
  simp only [mul_zero, mul_one, zero_add, sub_zero] at ec
  -- The rates
  set A := (mate e β a τ).1 with hA
  set R := (mate e β a τ).2 with hR
  set ρ := field e β A R * meet e β a τ - cut' e β A with hρ
  set κ := η / (2 * (|ρ| + 1)) with hκ
  have κ0 : 0 < κ := by positivity
  set c₀ := (rise' β A R * -(tilt e β a τ) - pace e β A R * -(sin τ * clairaut β a)) / field e β A R with hc₀
  set t' := (-κ - c₀) / c₁ with ht'
  refine ⟨t', ?_⟩
  have da : HasDerivAt (fun u : ℝ => a + u) 1 0 := (hasDerivAt_id' (0 : ℝ)).const_add a
  have dt : HasDerivAt (fun u : ℝ => τ + t' * u) t' 0 := by
    simpa using ((hasDerivAt_id' (0 : ℝ)).const_mul t').const_add τ
  have z1 : a + (0 : ℝ) = a := add_zero a
  have z2 : τ + t' * (0 : ℝ) = τ := by ring
  have dA := (hasDerivAt_mate (u := 0) he hβ da dt (by rw [z1]; exact ha) (by rw [z1, z2]; exact h1)
    (by rw [z1, z2]; exact h2)).1
  have dG := hasDerivAt_gain (u := 0) he hβ da dt (by rw [z1]; exact ha) (by rw [z1, z2]; exact h1)
    (by rw [z1, z2]; exact h2) dA
  rw [z1, z2] at dA dG
  have eA : (rise' β A R * -(tilt e β a τ * 1 + pace e β a τ * t') -
      pace e β A R * (rise' β a τ * t' - sin τ * clairaut β a * 1)) / field e β A R = -κ := by
    have h3 : (rise' β A R * -(tilt e β a τ * 1 + pace e β a τ * t') -
        pace e β A R * (rise' β a τ * t' - sin τ * clairaut β a * 1)) / field e β A R =
        c₀ + c₁ * t' := by rw [hc₀, ec]; ring
    rw [h3, ht']; field_simp; ring
  rw [← hA, ← hR, eA] at dA dG
  rw [← hρ] at dG
  -- The derivative of the shifted excess is negative
  have neg : (field e β a τ * meet e β a τ - cut' e β a) * 1 + ρ * -κ - η * 1 < 0 := by
    have h3 : |ρ| * κ < η := by
      rw [hκ, mul_div_assoc', div_lt_iff₀ (by positivity)]
      nlinarith [abs_nonneg ρ]
    have h4 := neg_abs_le ρ
    nlinarith
  have dF := dG.fun_sub (da.const_mul η)
  have ev1 := lt_after dF neg
  have ev2 := lt_after dA (by linarith)
  simp only [z1, z2] at ev1 ev2
  have cP : Tendsto (fun u : ℝ => (a + u, τ + t' * u)) (𝓝[>] 0) (𝓝 (a, τ)) := by
    have : Tendsto (fun u : ℝ => (a + u, τ + t' * u)) (𝓝 0) (𝓝 (a + 0, τ + t' * 0)) :=
      da.continuousAt.prodMk_nhds dt.continuousAt
    rw [z1, z2] at this
    exact this.mono_left nhdsWithin_le_nhds
  have cs := (continuousAt_swing (p := (a, τ)) he1 hβ ha).tendsto.comp cP
  filter_upwards [ev1, ev2, cP.eventually (near_azimuth (p := (a, τ)) ha), cs.eventually (lt_mem_nhds h1),
    cs.eventually (gt_mem_nhds h2)] with u u1 u2 u3 u4 u5
  exact ⟨u3, u4, u5, u2, u1⟩

lemma min_sin_le {u v x : ℝ} (hu : 0 ≤ u) (hv : v ≤ π) (h : x ∈ Icc u v) :
    min (sin u) (sin v) ≤ sin x := by
  rcases le_total x (π / 2) with h1 | h1
  · exact (min_le_left _ _).trans (sin_le_sin_of_le_of_le_pi_div_two (by linarith [pi_pos]) h1 h.1)
  · refine (min_le_right _ _).trans ?_
    rw [← sin_pi_sub v, ← sin_pi_sub x]
    exact sin_le_sin_of_le_of_le_pi_div_two (by linarith [pi_pos]) (by linarith) (by linarith [h.2])

/-- **The first part.** The excess is not negative, if the ray to the west descends at its cut point. -/
theorem gain_nonneg_of_dip (hb : b ^ 2 = 1 - e) (hb1 : 1 < b) (hb2 : b ≤ 2) (hβ : 0 < cos β)
    (ha : a ∈ Ioo 0 π) (hA : (mate e β a τ).1 ∈ Ioo 0 π) (haA : a ≤ (mate e β a τ).1)
    (hd : dip e β (mate e β a τ).1 < 0) (h1 : π ≤ swing e β a τ) (h2 : swing e β a τ < 2 * π) :
    0 ≤ gain e β a τ := by
  have he : e < 0 := by nlinarith
  have he1 : e < 1 := by linarith
  have he3 : -3 ≤ e := by nlinarith
  have hpi := pi_pos
  set α₁ := (mate e β a τ).1 with hα₁
  have hS₁ := clairaut_pos hβ hA
  have sub : ∀ x ∈ Icc a α₁, x ∈ Ioo 0 π := fun x hx => ⟨ha.1.trans_le hx.1, hx.2.trans_lt hA.2⟩
  have dips : ∀ x ∈ Icc a α₁, dip e β x < 0 := fun x hx => dip_inherit he he3 hβ (sub x hx) hA hx.2 hd
  -- A compact set of points
  set σ := cos β * min (sin a) (sin α₁) with hσ
  have σ0 : 0 < σ := mul_pos hβ (lt_min (sin_pos_of_pos_of_lt_pi ha.1 ha.2)
    (sin_pos_of_pos_of_lt_pi hA.1 hA.2))
  have Sσ : ∀ x ∈ Icc a α₁, σ ≤ clairaut β x := fun x hx =>
    mul_le_mul_of_nonneg_left (min_sin_le ha.1.le hA.2.le hx) hβ.le
  set T := 2 * π / σ + 1 with hT
  have bound : ∀ x ∈ Icc a α₁, ∀ t, 0 ≤ t → swing e β x t ≤ 2 * π → t < T := fun x hx t ht hs => by
    have h3 := mul_le_swing_sub (e := e) he.le (clairaut_pos hβ (sub x hx)) ht
    rw [swing_zero, sub_zero, sub_zero] at h3
    have h4 : σ * t ≤ 2 * π := (mul_le_mul_of_nonneg_right (Sσ x hx) ht).trans (h3.trans hs)
    have h5 : t ≤ 2 * π / σ := by rw [le_div_iff₀ σ0]; linarith
    linarith
  set F : ℝ × ℝ → ℝ := fun p => rise β p.1 p.2 - rise β α₁ (arcOn e β α₁ (2 * π - swing e β p.1 p.2))
    with hF
  set Q := Icc a α₁ ×ˢ Icc 0 T with hQ
  have cQ : IsCompact Q := isCompact_Icc.prod isCompact_Icc
  have cs : ContinuousOn (fun p : ℝ × ℝ => swing e β p.1 p.2) Q := fun p hp =>
    (continuousAt_swing he1 hβ (sub _ hp.1)).continuousWithinAt
  have ca : Continuous (arcOn e β α₁) := continuous_iff_continuousAt.2 fun l =>
    (hasDerivAt_arcOn (a := fun _ => α₁) he.le hβ (hasDerivAt_const l α₁) (hasDerivAt_id' l) hA).continuousAt
  have cF : ContinuousOn F Q :=
    continuous_rise.continuousOn.sub ((continuous_rise_right α₁).comp_continuousOn
      (ca.comp_continuousOn (continuousOn_const.sub cs)))
  set K := (Q ∩ (fun p : ℝ × ℝ => swing e β p.1 p.2) ⁻¹' Icc π (2 * π)) ∩ (Q ∩ F ⁻¹' Ici 0) with hK
  have cK : IsCompact K := cQ.of_isClosed_subset
    ((cs.preimage_isClosed_of_isClosed cQ.isClosed isClosed_Icc).inter
      (cF.preimage_isClosed_of_isClosed cQ.isClosed isClosed_Ici)) fun p hp => hp.1.1
  -- The points of this set
  have good : ∀ p ∈ K, p.1 ∈ Ioo 0 π ∧ π ≤ swing e β p.1 p.2 ∧ swing e β p.1 p.2 < 2 * π ∧
      (mate e β p.1 p.2).1 ≤ α₁ := fun p hp => by
    have hp1 := sub _ hp.1.1.1
    have hS := clairaut_pos hβ hp1
    have hF0 : 0 ≤ F p := hp.2.2
    have lt2 : swing e β p.1 p.2 < 2 * π := by
      refine lt_of_le_of_ne hp.1.2.2 fun h3 => ?_
      have h4 := returns_south he hβ hp1 (dips _ hp.1.1.1)
      rw [← h3, arcOn_swing he.le hS] at h4
      simp only [hF, h3, sub_self, arcOn_zero he.le hS₁] at hF0
      have h5 : rise β α₁ 0 = sin β := by unfold rise; simp
      linarith
    obtain ⟨m1, m2, m3⟩ := mate_spec he hβ hp1 hp.1.2.1 lt2
    refine ⟨hp1, hp.1.2.1, lt2, ?_⟩
    by_contra hcon
    push Not at hcon
    have h3 := height_strictAnti (l := 2 * π - swing e β p.1 p.2) he hβ (by linarith)
      (by linarith [hp.1.2.1]) hA m1 hcon
    simp only at h3
    rw [← m2, arcOn_swing he.le (clairaut_pos hβ m1), m3, m2] at h3
    simp only [hF] at hF0
    linarith
  have make : ∀ x t, x ∈ Icc a α₁ → π ≤ swing e β x t → swing e β x t < 2 * π → 0 ≤ t →
      (mate e β x t).1 ≤ α₁ → (x, t) ∈ K := fun x t hx k1 k2 ht km => by
    have hq : (x, t) ∈ Q := ⟨hx, ht, (bound x hx t ht k2.le).le⟩
    refine ⟨⟨hq, k1, k2.le⟩, hq, ?_⟩
    obtain ⟨m1, m2, m3⟩ := mate_spec he hβ (sub x hx) k1 k2
    change 0 ≤ rise β x t - rise β α₁ (arcOn e β α₁ (2 * π - swing e β x t))
    have h3 := (height_strictAnti (l := 2 * π - swing e β x t) he hβ (by linarith)
      (by linarith)).antitoneOn m1 hA km
    rw [← m2, arcOn_swing he.le (clairaut_pos hβ m1), m3, m2] at h3
    linarith
  have hS := clairaut_pos hβ ha
  have t0 : 0 ≤ τ := by
    rw [← (strictMono_swing (e := e) he1 hS).le_iff_le, swing_zero]; linarith
  have memK : (a, τ) ∈ K := make a τ (left_mem_Icc.2 haA) h1 h2 t0 le_rfl
  have cG : ContinuousOn (fun p : ℝ × ℝ => gain e β p.1 p.2) K :=
    continuousOn_gain he hβ fun p hp => ⟨(good p hp).1, (good p hp).2.1, (good p hp).2.2.1⟩
  -- The smallest value of a shifted function
  have key : ∀ η > 0, -(η * π) ≤ gain e β a τ := fun η hη => by
    obtain ⟨p, hp, hmin⟩ := cK.exists_isMinOn (f := fun p : ℝ × ℝ => gain e β p.1 p.2 - η * p.1)
      ⟨_, memK⟩ (cG.sub (by fun_prop))
    obtain ⟨g1, g2, g3, g4⟩ := good p hp
    have hp1 := hp.1.1.1
    have start : swing e β p.1 p.2 = π := by
      by_contra hne
      have hlt : π < swing e β p.1 p.2 := lt_of_le_of_ne g2 (Ne.symm hne)
      have hdp := dips _ hp1
      obtain ⟨t', ev⟩ := turn_step hb hb1 hb2 hβ g1 hdp hlt g3 hη
      have hSp := clairaut_pos hβ g1
      have ltA : p.1 < α₁ := by
        refine lt_of_lt_of_le ?_ g4
        have hZ := swing_arcOn (e := e) he.le hSp π
        have h3 : arcOn e β p.1 π < p.2 := by
          rw [← (strictMono_swing (e := e) he1 hSp).lt_iff_lt, hZ]; exact hlt
        exact lt_mate he hβ g1 hZ h3.le g3 h3 ((cut'_of_dip hβ g1).2 hdp)
      have p0 : 0 < p.2 := by
        rw [← (strictMono_swing (e := e) he1 hSp).lt_iff_lt, swing_zero]; linarith
      have c1 : Tendsto (fun u : ℝ => p.1 + u) (𝓝[>] 0) (𝓝 p.1) := by
        have : Continuous fun u : ℝ => p.1 + u := by fun_prop
        have := (this.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
        rwa [add_zero] at this
      have c2 : Tendsto (fun u : ℝ => p.2 + t' * u) (𝓝[>] 0) (𝓝 p.2) := by
        have : Continuous fun u : ℝ => p.2 + t' * u := by fun_prop
        have := (this.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
        rwa [mul_zero, add_zero] at this
      obtain ⟨u, ⟨u1, u2, u3, u4, u5⟩, u6, u7, u8⟩ := (ev.and ((c1.eventually (gt_mem_nhds ltA)).and
        ((c2.eventually (lt_mem_nhds p0)).and self_mem_nhdsWithin))).exists
      have u8' : (0 : ℝ) < u := u8
      have mem := make (p.1 + u) (p.2 + t' * u) ⟨by linarith [hp1.1], u6.le⟩ u2.le u3 u7.le
        (u4.le.trans g4)
      have := isMinOn_iff.1 hmin _ mem
      simp only at this
      linarith
    have h3 := isMinOn_iff.1 hmin _ memK
    simp only at h3
    rw [gain_start he hβ g1 start] at h3
    nlinarith [hp1.1, g1.2, ha.1]
  by_contra hcon
  push Not at hcon
  have h3 := key (-gain e β a τ / (2 * π)) (div_pos (by linarith) (by positivity))
  have h4 : -gain e β a τ / (2 * π) * π = -gain e β a τ / 2 := by field_simp
  rw [h4] at h3
  linarith

/-- **The second part.** The excess is not negative for all rays to the east that descend at their cut
point. -/
theorem gain_nonneg_of_dip' (hb : b ^ 2 = 1 - e) (hb1 : 1 < b) (hb2 : b ≤ 2) (hβ : 0 < cos β)
    (ha : a ∈ Ioo 0 π) (hd : dip e β a < 0) (h1 : π ≤ swing e β a τ) (h2 : swing e β a τ < 2 * π) :
    0 ≤ gain e β a τ := by
  have he : e < 0 := by nlinarith
  have he1 : e < 1 := by linarith
  have hS := clairaut_pos hβ ha
  have hZ := swing_arcOn (e := e) he.le hS π
  have hτ : arcOn e β a π ≤ τ := by
    rw [← (strictMono_swing (e := e) he1 hS).le_iff_le, hZ]; exact h1
  have hf := (cut'_of_dip hβ ha).2 hd
  have hc : ContinuousOn (gain e β a) (Icc (arcOn e β a π) τ) := by
    have h3 := continuousOn_gain (K := (fun t : ℝ => ((a, t) : ℝ × ℝ)) '' Icc (arcOn e β a π) τ) he hβ
      fun p hp => by
        obtain ⟨t, ht, rfl⟩ := hp
        obtain ⟨k1, k2⟩ := way_mem he hβ ha hZ h2 ht
        exact ⟨ha, k1, k2⟩
    have h4 : ContinuousOn (fun t : ℝ => ((a, t) : ℝ × ℝ)) (Icc (arcOn e β a π) τ) := by fun_prop
    have h5 := h3.comp h4 (mapsTo_image _ _)
    simp only [Function.comp_def] at h5
    exact h5
  have rate : ∀ t ∈ Ioo (arcOn e β a π) τ, ∃ D, HasDerivAt (gain e β a) D t ∧
      (gain e β a t < 0 → 0 ≤ D) := fun t ht => by
    obtain ⟨k1, k2⟩ := way_mem' he hβ ha hZ h2 ht
    have hm := meet_pos he hβ ha hZ ht.1.le k2 hf
    obtain ⟨A', hA', d⟩ := mate_rate he hβ ha k1 k2 hm
    have dG := hasDerivAt_gain (a := fun _ => a) (t := fun t => t) (u := t) he hβ (hasDerivAt_const t a)
      (hasDerivAt_id' t) ha k1 k2 d
    refine ⟨_, dG, fun hneg => ?_⟩
    obtain ⟨m1, m2, m3⟩ := mate_spec he hβ ha k1.le k2
    obtain ⟨_, hJ⟩ := field_pos_of_near he hβ (mate_mem he hβ ha k1.le k2)
    have hdA : 0 ≤ dip e β (mate e β a t).1 := by
      by_contra hcon
      push Not at hcon
      exact absurd (gain_nonneg_of_dip hb hb1 hb2 hβ ha m1 (le_mate he hβ ha hZ ht.1.le k2 hf) hcon k1.le k2)
        (not_le.2 hneg)
    have hS' := clairaut_pos hβ m1
    have hc' : cut' e β (mate e β a t).1 ≤ 0 := by
      unfold cut'
      refine mul_nonpos_of_nonpos_of_nonneg ?_ (field_pos_of_swing he hS' (arcOn_pos he.le hS' pi_pos)
        (swing_arcOn he.le hS' π).le).le
      unfold fall; unfold dip at hdA
      exact div_nonpos_of_nonpos_of_nonneg (by linarith) hS'.le
    rw [mul_zero, zero_add]
    exact mul_nonneg (by linarith [mul_pos hJ hm]) hA'.le
  choose! D hD hD' using rate
  exact nonneg_of_barrier (M := 0) hτ hc hD (gain_start he hβ ha hZ).ge fun t ht hneg => by
    rw [zero_mul]; exact hD' t ht hneg

end turn

end Crossings
