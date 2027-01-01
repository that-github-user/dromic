import Crossings.Excess

/-!
# The meeting point on a longer ray

If the ray `A` is longer up to its cut point than the ray `a`, then the ray `a` meets the ray `A` on the
other side before its longitude has changed by `2 π`, and the lengths up to this meeting point are together
at least as long as the lengths up to both cut points.
-/

open Real Set Filter Topology

namespace Crossings

section meeting

variable {e b β a A τ : ℝ}

lemma cut'_nonpos (he : e < 0) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π) (h : 0 ≤ dip e β a) : cut' e β a ≤ 0 := by
  have hS := clairaut_pos hβ ha
  unfold cut'
  refine mul_nonpos_of_nonpos_of_nonneg ?_ (field_pos_of_swing he hS (arcOn_pos he.le hS pi_pos)
    (swing_arcOn he.le hS π).le).le
  unfold fall; unfold dip at h
  exact div_nonpos_of_nonpos_of_nonneg (by linarith) hS.le

/-- If the cut point moves away when the ray turns to the south, the ray descends at its cut point. -/
lemma dip_of_cut_lt (he : e < 0) (he3 : -3 ≤ e) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π) (hA : A ∈ Ioo 0 π)
    (haA : a < A) (h : cut e β a < cut e β A) : dip e β a < 0 := by
  by_contra hcon
  push Not at hcon
  have sub : ∀ x ∈ Icc a A, x ∈ Ioo 0 π := fun x hx => ⟨ha.1.trans_le hx.1, hx.2.trans_lt hA.2⟩
  refine absurd (le_of_deriv_nonpos (F := cut e β) (F' := cut' e β) haA.le (fun x hx =>
    (hasDerivAt_cut he.le hβ (sub x hx)).continuousAt.continuousWithinAt) (fun x hx =>
    hasDerivAt_cut he.le hβ (sub x ⟨hx.1.le, hx.2.le⟩)) fun x hx => ?_) (not_le.2 h)
  refine cut'_nonpos he hβ (sub x ⟨hx.1.le, hx.2.le⟩) ?_
  by_contra h1
  push Not at h1
  exact absurd (dip_inherit he he3 hβ ha (sub x ⟨hx.1.le, hx.2.le⟩) hx.1.le h1) (not_lt.2 hcon)

/-- Every ray farther to the south is met before the longitude has changed by `2 π`. -/
lemma exists_meeting (he : e < 0) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π) (hA : A ∈ Ioo 0 π) (haA : a < A)
    (hd : dip e β a < 0) : ∃ τ, π < swing e β a τ ∧ swing e β a τ < 2 * π ∧ (mate e β a τ).1 = A := by
  have he1 : e < 1 := by linarith
  have hpi := pi_pos
  have hS := clairaut_pos hβ ha
  have hSA := clairaut_pos hβ hA
  have mono := strictMono_swing (e := e) (β := β) (α := a) he1 hS
  have hZ := swing_arcOn (e := e) he.le hS π
  have hY := swing_arcOn (e := e) he.le hS (2 * π)
  have hZY : arcOn e β a π < arcOn e β a (2 * π) := by rw [← mono.lt_iff_lt, hZ, hY]; linarith
  have hf := (cut'_of_dip hβ ha).2 hd
  -- Close to the meridian of the start the ray to the west leaves to the south
  have key : ∃ τ, arcOn e β a π < τ ∧ swing e β a τ < 2 * π ∧ A < (mate e β a τ).1 := by
    have h1 := returns_south he hβ ha hd
    have c1 : Tendsto (rise β a) (𝓝[<] (arcOn e β a (2 * π))) (𝓝 (rise β a (arcOn e β a (2 * π)))) :=
      ((continuous_rise_right a).tendsto _).mono_left nhdsWithin_le_nhds
    have c2 : Tendsto (fun τ => rise β A (arcOn e β A (2 * π - swing e β a τ)))
        (𝓝[<] (arcOn e β a (2 * π))) (𝓝 (sin β)) := by
      have k1 : Tendsto (fun τ => 2 * π - swing e β a τ) (𝓝 (arcOn e β a (2 * π))) (𝓝 0) := by
        have := ((continuous_swing (e := e) hS).tendsto (arcOn e β a (2 * π))).const_sub (2 * π)
        rwa [hY, sub_self] at this
      have k2 : Tendsto (arcOn e β A) (𝓝 0) (𝓝 0) := by
        have := (hasDerivAt_arcOn (a := fun _ => A) he.le hβ (hasDerivAt_const (0 : ℝ) A)
          (hasDerivAt_id' (0 : ℝ)) hA).continuousAt.tendsto
        rwa [arcOn_zero he.le hSA] at this
      have k3 : Tendsto (rise β A) (𝓝 0) (𝓝 (sin β)) := by
        have := (continuous_rise_right (β := β) A).tendsto 0
        rwa [show rise β A 0 = sin β by unfold rise; simp] at this
      exact (k3.comp (k2.comp k1)).mono_left nhdsWithin_le_nhds
    obtain ⟨m, m1, m2⟩ := exists_between h1
    have ev := (c1.eventually (gt_mem_nhds m1)).and ((c2.eventually (lt_mem_nhds m2)).and
      (Ioo_mem_nhdsLT hZY))
    obtain ⟨τ, t1, t2, t3⟩ := ev.exists
    have t4 : swing e β a τ < 2 * π := by rw [← hY]; exact mono t3.2
    have t5 : π < swing e β a τ := by rw [← hZ]; exact mono t3.1
    refine ⟨τ, t3.1, t4, ?_⟩
    obtain ⟨n1, n2, n3⟩ := mate_spec he hβ ha t5.le t4
    by_contra hcon
    push Not at hcon
    have h3 := (height_strictAnti (l := 2 * π - swing e β a τ) he hβ (by linarith)
      (by linarith)).antitoneOn n1 hA hcon
    rw [← n2, arcOn_swing he.le (clairaut_pos hβ n1), n3, n2] at h3
    linarith
  obtain ⟨τ, t1, t2, t3⟩ := key
  have hc := continuous_fst.comp_continuousOn (continuousOn_mate he hβ ha hZ t2)
  have h0 : (mate e β a (arcOn e β a π)).1 = a := by rw [mate_start he hβ ha hZ]
  obtain ⟨s, hs, hs'⟩ := intermediate_value_Ioo t1.le hc (show A ∈ Ioo _ _ from
    ⟨by simp only [Function.comp_apply, h0]; exact haA, t3⟩)
  obtain ⟨k1, k2⟩ := way_mem' he hβ ha hZ t2 hs
  exact ⟨s, k1, k2, hs'⟩

lemma cut_reflect : cut e (-β) (π - a) = cut e β a := by unfold cut; rw [arcOn_reflect, reach_reflect]

/-- What it means that both rays meet with an excess that is not negative. -/
def Meets (e β a A : ℝ) : Prop := ∃ τ τ', π < swing e β a τ ∧ swing e β a τ < 2 * π ∧
  swing e β A τ' = 2 * π - swing e β a τ ∧ rise β A τ' = rise β a τ ∧
    cut e β a + cut e β A ≤ reach e β a τ + reach e β A τ'

lemma meets_of_lt (hb : b ^ 2 = 1 - e) (hb1 : 1 < b) (hb2 : b ≤ 2) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π)
    (hA : A ∈ Ioo 0 π) (haA : a < A) (h : cut e β a < cut e β A) : Meets e β a A := by
  have he : e < 0 := by nlinarith
  have he3 : -3 ≤ e := by nlinarith
  have hd := dip_of_cut_lt he he3 hβ ha hA haA h
  obtain ⟨τ, h1, h2, h3⟩ := exists_meeting he hβ ha hA haA hd
  have hg := gain_nonneg_of_dip' hb hb1 hb2 hβ ha hd h1.le h2
  obtain ⟨_, m2, m3⟩ := mate_spec he hβ ha h1.le h2
  unfold gain at hg
  rw [h3] at m2 m3 hg
  exact ⟨τ, _, h1, h2, m2, m3, by linarith⟩

/-- **A shorter ray meets every longer ray, and the excess is not negative.** -/
theorem meets (hb : b ^ 2 = 1 - e) (hb1 : 1 < b) (hb2 : b ≤ 2) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π)
    (hA : A ∈ Ioo 0 π) (h : cut e β a < cut e β A) : Meets e β a A := by
  rcases lt_trichotomy a A with h1 | h1 | h1
  · exact meets_of_lt hb hb1 hb2 hβ ha hA h1 h
  · rw [h1] at h; exact absurd h (lt_irrefl _)
  · -- The mirror image in the plane of the equator
    obtain ⟨τ, τ', k1, k2, k3, k4, k5⟩ := meets_of_lt (β := -β) (a := π - a) (A := π - A) hb hb1 hb2
      (by rw [cos_neg]; exact hβ) ⟨by linarith [ha.2], by linarith [ha.1]⟩
      ⟨by linarith [hA.2], by linarith [hA.1]⟩ (by linarith) (by rw [cut_reflect, cut_reflect]; exact h)
    rw [swing_reflect] at k1 k2 k3
    rw [swing_reflect] at k3
    rw [rise_reflect, rise_reflect, neg_inj] at k4
    rw [cut_reflect, cut_reflect, reach_reflect, reach_reflect] at k5
    exact ⟨τ, τ', k1, k2, k3, k4, k5⟩

/-- The same for a given meeting point. -/
theorem meets_at (hb : b ^ 2 = 1 - e) (hb1 : 1 < b) (hb2 : b ≤ 2) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π)
    (hA : A ∈ Ioo 0 π) (h : cut e β a < cut e β A) {τ τ' : ℝ} (h1 : π < swing e β a τ)
    (h2 : swing e β a τ < 2 * π) (h3 : swing e β A τ' = 2 * π - swing e β a τ)
    (h4 : rise β A τ' = rise β a τ) : cut e β a + cut e β A ≤ reach e β a τ + reach e β A τ' := by
  have he : e < 0 := by nlinarith
  have he3 : -3 ≤ e := by nlinarith
  have key : ∀ {β a A : ℝ}, 0 < cos β → a ∈ Ioo 0 π → A ∈ Ioo 0 π → a < A → cut e β a < cut e β A →
      π < swing e β a τ → swing e β a τ < 2 * π → swing e β A τ' = 2 * π - swing e β a τ →
      rise β A τ' = rise β a τ → cut e β a + cut e β A ≤ reach e β a τ + reach e β A τ' := by
    intro β a A hβ ha hA haA h h1 h2 h3 h4
    have hg := gain_nonneg_of_dip' hb hb1 hb2 hβ ha (dip_of_cut_lt he he3 hβ ha hA haA h) h1.le h2
    have hm : mate e β a τ = (A, τ') := by
      unfold mate
      rw [← h3, ← h4]
      exact west_eq he hβ hA (by rw [h3]; linarith) (by rw [h3]; linarith)
    unfold gain at hg
    rw [hm] at hg
    simp only at hg
    linarith
  rcases lt_trichotomy a A with h5 | h5 | h5
  · exact key hβ ha hA h5 h h1 h2 h3 h4
  · rw [h5] at h; exact absurd h (lt_irrefl _)
  · have := key (β := -β) (a := π - a) (A := π - A) (by rw [cos_neg]; exact hβ)
      ⟨by linarith [ha.2], by linarith [ha.1]⟩ ⟨by linarith [hA.2], by linarith [hA.1]⟩ (by linarith)
      (by rw [cut_reflect, cut_reflect]; exact h) (by rw [swing_reflect]; exact h1)
      (by rw [swing_reflect]; exact h2) (by rw [swing_reflect, swing_reflect]; exact h3)
      (by rw [rise_reflect, rise_reflect, h4])
    rwa [cut_reflect, cut_reflect, reach_reflect, reach_reflect] at this

end meeting

end Crossings
