import Crossings.Corner

/-!
# Meridians

A meridian through `Q` is the limit of the rays from `Q`. If it is a shortest path up to some point, the rays
close to it are shortest paths at least up to nearly the same length.
-/

open Real Set Filter Topology

namespace Crossings

section north

variable {e f β c l t a : ℝ}

lemma rise_north (β τ : ℝ) : rise β 0 τ = sin (β + τ) := by
  unfold rise; rw [cos_zero, sin_add]; ring

/-- The ray with the azimuth `0` is the meridian to the north. -/
lemma ray_north (f β l τ : ℝ) : ray f β l 0 τ = pt f (β + τ) l := by
  have h0 : twist (ecc f) β 0 τ = 0 := by unfold twist clairaut; simp
  have h1 : fore β 0 τ = cos (β + τ) := by unfold fore; rw [cos_zero, cos_add]; ring
  have h2 : side 0 τ = 0 := by unfold side; simp
  unfold ray pt
  rw [h0, h1, h2, rise_north]; simp

lemma linked_north (hf : f < 1) (u v : ℝ) : Linked f (pt f (β + u) l) (pt f (β + v) l)
    |reach (ecc f) β 0 v - reach (ecc f) β 0 u| := by
  have := Linked.ray (β := β) (l₀ := l) hf 0 u v
  rwa [ray_north, ray_north] at this

/-- The meridian to the north is a shortest path up to the arc `c`. -/
def North (f β l c : ℝ) : Prop := ∀ D, Linked f (pt f β l) (pt f (β + c) l) D → reach (ecc f) β 0 c ≤ D

lemma North.part (hf : f < 1) (h : North f β l c) (ht : t ≤ c) : North f β l t := fun D hD => by
  have h1 := h _ (hD.trans (linked_north hf t c))
  rw [abs_of_nonneg (sub_nonneg.2 ((mono_reach (ecc_lt_one hf)).monotone ht))] at h1
  linarith

/-- The points of the opposite meridian. -/
lemma pt_opposite {x z : ℝ} (hs : sin x = z) (hc : cos x = -√(1 - z ^ 2)) : pt f x l = spot f z (l + π) := by
  unfold pt spot
  rw [hs, hc, cos_add_pi, sin_add_pi]
  simp

/-- **The corner.** The cut points of the rays do not lie on the meridian before the end of a shortest part
of it. -/
theorem north_corner (hf : f < 0) (hβ : 0 < cos β) (h : North f β l c) (ha : a ∈ Ioo 0 π) (h0 : 0 < t)
    (htc : t < c) (hs : sin (β + t) = rise β a (arcOn (ecc f) β a π))
    (hc : cos (β + t) = -√(1 - rise β a (arcOn (ecc f) β a π) ^ 2)) : False := by
  have hf1 : f < 1 := by linarith
  have he : ecc f < 0 := by unfold ecc; nlinarith
  have he1 := ecc_lt_one hf1
  have hpi := pi_pos
  have hS := clairaut_pos hβ ha
  have hZ := swing_arcOn (e := ecc f) he.le hS π
  have hp := arcOn_pos (e := ecc f) (β := β) (α := a) he.le hS hpi
  set ζ : ℝ → ℝ := fun A => rise β A (arcOn (ecc f) β A π) with hζ
  have dζ := hasDerivAt_height (e := ecc f) he.le hβ ha π
  have hz : ∀ {A : ℝ}, A ∈ Ioo 0 π → ζ A ^ 2 < 1 := fun hA => height_sq hβ hA
  have hz' : ∀ {A : ℝ}, A ∈ Ioo 0 π → -1 < ζ A ∧ ζ A < 1 := fun hA =>
    abs_lt.1 ((sq_lt_one_iff_abs_lt_one _).1 (hz hA))
  -- The arc on the meridian that belongs to the cut point of the ray `A`
  set T : ℝ → ℝ := fun A => t + (arcsin (ζ a) - arcsin (ζ A)) with hT
  have hTa : T a = t := by simp [hT]
  have hs' : sin (β + t) = ζ a := hs
  have hc' : cos (β + t) = -√(1 - ζ a ^ 2) := hc
  have qa : √(1 - ζ a ^ 2) ^ 2 = 1 - ζ a ^ 2 := sq_sqrt (by linarith [hz ha])
  have on : ∀ {A : ℝ}, A ∈ Ioo 0 π → pt f (β + T A) l = place f β l 1 A (arcOn (ecc f) β A π) := by
    intro A hA
    have c0 : cos (β + t + arcsin (ζ a)) = -1 := by
      rw [cos_add, cos_arcsin, sin_arcsin (hz' ha).1.le (hz' ha).2.le, hs', hc']
      linear_combination -qa
    have s0 : sin (β + t + arcsin (ζ a)) = 0 := by
      rw [sin_add, cos_arcsin, sin_arcsin (hz' ha).1.le (hz' ha).2.le, hs', hc']; ring
    have e1 : β + T A = β + t + arcsin (ζ a) - arcsin (ζ A) := by simp only [hT]; ring
    unfold place
    rw [swing_arcOn he.le (clairaut_pos hβ hA), one_mul]
    refine pt_opposite ?_ ?_
    · rw [e1, sin_sub, s0, c0, sin_arcsin (hz' hA).1.le (hz' hA).2.le]; ring
    · rw [e1, cos_sub, s0, c0, cos_arcsin]; ring
  have start : pt f β l = spot f (sin β) l := pt_eq_spot hβ.le
  -- Both lengths at the cut point of the ray `a`
  have h1 : cut (ecc f) β a ≤ reach (ecc f) β 0 t := by
    refine reach_le_of_linked (l := l) hf.le hβ ha (s := 1) (Or.inl rfl) hp.le hZ.le ?_
    have := linked_north (β := β) (l := l) hf1 0 t
    rw [add_zero, reach_zero, sub_zero, abs_of_nonneg (by
      have := (mono_reach (e := ecc f) (β := β) (a := 0) he1).monotone h0.le
      rwa [reach_zero] at this), start] at this
    rwa [← on ha, hTa]
  -- The derivative of the difference
  have dT : HasDerivAt T (-(1 / √(1 - ζ a ^ 2) * _)) a :=
    ((((hasDerivAt_arcsin (hz' ha).1.ne' (hz' ha).2.ne).comp a dζ).const_sub (arcsin (ζ a))).const_add t)
  have dF := (hasDerivAt_cut (e := ecc f) he.le hβ ha).fun_sub
    ((show HasDerivAt (reach (ecc f) β 0) (vel (ecc f) β 0 (T a)) (T a) from hasDerivAt_reach_arc _).comp a dT)
  have neg := lt_after dF (by
    rw [hTa, vel_of_rise (show rise β 0 t = rise β a (arcOn (ecc f) β a π) by rw [rise_north]; exact hs)]
    have hJ := field_pos_of_swing he hS hp hZ.le
    have hv := vel_pos (β := β) (α := a) (τ := arcOn (ecc f) β a π) he1
    have hd := rad_pos (τ := arcOn (ecc f) β a π) hS
    have hr := rad_eq (β := β) (α := a) (τ := arcOn (ecc f) β a π)
    have e1 : 1 - ζ a ^ 2 = rad β a (arcOn (ecc f) β a π) := rfl
    rw [e1]
    have hw := sqrt_pos.2 hd
    have hw2 := sq_sqrt hd.le
    unfold cut' fall
    generalize rad β a (arcOn (ecc f) β a π) = D at *
    generalize rise' β a (arcOn (ecc f) β a π) = q at *
    generalize field (ecc f) β a (arcOn (ecc f) β a π) = J at *
    generalize vel (ecc f) β a (arcOn (ecc f) β a π) = w at *
    generalize clairaut β a = S at *
    have e2 : -q / S * J - w * -(1 / √D * -(D * J / (S * w))) = -(J * (q + √D) / S) := by
      have : D = √D * √D := by rw [← sq]; exact hw2.symm
      field_simp
      linear_combination -this
    rw [e2]
    have h3 : 0 < q + √D := by
      have : |q| < √D := by rw [← sqrt_sq_eq_abs]; exact sqrt_lt_sqrt (sq_nonneg q) (by nlinarith)
      linarith [(abs_lt.1 this).1]
    have : 0 < J * (q + √D) / S := by positivity
    linarith)
  have ct : Tendsto T (𝓝[>] a) (𝓝 t) := by
    have := dT.continuousAt.tendsto
    rw [hTa] at this
    exact this.mono_left nhdsWithin_le_nhds
  have near : ∀ᶠ A in 𝓝[>] a, A ∈ Ioo a π := Ioo_mem_nhdsGT ha.2
  obtain ⟨A, k1, k2, k4⟩ := (neg.and (near.and (ct.eventually (gt_mem_nhds htc)))).exists
  have hA : A ∈ Ioo 0 π := ⟨ha.1.trans k2.1, k2.2⟩
  have h2 := h.part hf1 (t := T A) k4.le _ (by
    have := linked_start (l := l) hf1 hβ hA (s := 1) (Or.inl rfl)
      (arcOn_pos (e := ecc f) he.le (clairaut_pos hβ hA) hpi).le
    rwa [← start, ← on hA] at this)
  simp only [Function.comp_apply, hTa] at k1
  unfold cut at k1 h1
  linarith

/-- Before the pole the longitude of a ray close to the meridian changes little. -/
lemma swing_north (he : e ≤ 0) (hβ : β ∈ Ioo (-(π / 2)) (π / 2)) {T : ℝ} (h0 : 0 ≤ T) (hT : β + T < π / 2) :
    ∀ᶠ α in 𝓝[>] (0 : ℝ), swing e β α T ≤ π := by
  have he1 : e < 1 := by linarith
  have hpi := pi_pos
  have cβ : 0 < cos β := cos_pos_of_mem_Ioo hβ
  set r := max |sin β| (sin (β + T)) with hr
  have r0 : 0 ≤ r := (abs_nonneg _).trans (le_max_left _ _)
  have r1 : r < 1 := by
    refine max_lt ?_ ?_
    · rw [← sq_lt_one_iff_abs_lt_one]; nlinarith [sin_sq_add_cos_sq β, sq_pos_of_pos cβ]
    · have h1 : 0 < cos (β + T) := cos_pos_of_mem_Ioo ⟨by linarith [hβ.1], hT⟩
      nlinarith [sin_sq_add_cos_sq (β + T), sin_le_one (β + T), neg_one_le_sin (β + T)]
  have D0 : 0 < 1 - r ^ 2 := by nlinarith
  set K := cos β * √(1 - e) / (1 - r ^ 2) with hK
  have small : ∀ᶠ α in 𝓝[>] (0 : ℝ), sin α * K * T < π := by
    have : Continuous fun α : ℝ => sin α * K * T := by fun_prop
    have := (this.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
    rw [sin_zero, zero_mul, zero_mul] at this
    exact this.eventually (gt_mem_nhds hpi)
  have near : ∀ᶠ α in 𝓝[>] (0 : ℝ), α ∈ Ioo 0 (π / 2) := Ioo_mem_nhdsGT (by linarith)
  filter_upwards [small, near] with α h1 h2
  have hS := clairaut_pos cβ (α := α) ⟨h2.1, by linarith [h2.2]⟩
  have sα : 0 < sin α := sin_pos_of_pos_of_lt_pi h2.1 (by linarith [h2.2])
  have cα : 0 < cos α := cos_pos_of_mem_Ioo ⟨by linarith [h2.1], h2.2⟩
  have rate : ∀ t ∈ Ioo 0 T, clairaut β α * vel e β α t / rad β α t - sin α * K * 1 ≤ 0 := fun t ht => by
    have st : 0 ≤ sin t := sin_nonneg_of_nonneg_of_le_pi ht.1.le (by linarith [ht.2, hβ.1])
    have up : rise β α t ≤ r := by
      refine le_trans ?_ (le_max_right _ _)
      have h3 : sin (β + t) ≤ sin (β + T) := sin_le_sin_of_le_of_le_pi_div_two
        (by linarith [hβ.1, ht.1]) hT.le (by linarith [ht.2])
      refine le_trans ?_ h3
      unfold rise
      rw [sin_add]
      have := mul_nonneg (mul_nonneg st cβ.le) (sub_nonneg.2 (cos_le_one α))
      nlinarith
    have down : -r ≤ rise β α t := by
      have h3 : -|sin β| ≤ cos t * sin β := by
        have h4 : |cos t * sin β| ≤ |sin β| := by
          rw [abs_mul]; exact mul_le_of_le_one_left (abs_nonneg _) (abs_cos_le_one t)
        linarith [(abs_le.1 h4).1]
      have h5 : 0 ≤ sin t * (cos α * cos β) := by positivity
      have h6 : |sin β| ≤ r := le_max_left _ _
      unfold rise; linarith
    have hd : 1 - r ^ 2 ≤ rad β α t := by unfold rad; nlinarith
    have hv : vel e β α t ≤ √(1 - e) := by
      unfold vel
      refine sqrt_le_sqrt ?_
      have := sq_nonneg (rise β α t)
      nlinarith
    have h7 : clairaut β α * vel e β α t / rad β α t ≤ clairaut β α * √(1 - e) / (1 - r ^ 2) :=
      div_le_div₀ (by positivity) (mul_le_mul_of_nonneg_left hv hS.le) D0 hd
    have h8 : clairaut β α * √(1 - e) / (1 - r ^ 2) = sin α * K := by rw [hK]; unfold clairaut; ring
    linarith
  have key := le_of_deriv_nonpos (F := fun t => swing e β α t - sin α * K * t) h0
    ((continuous_swing hS).sub (by fun_prop)).continuousOn
    (fun t _ => (hasDerivAt_swing_arc hS t).fun_sub ((hasDerivAt_id' t).const_mul (sin α * K))) rate
  simp only [swing_zero, mul_zero, sub_zero] at key
  linarith

/-- All cut points lie behind the end of a shortest part of the meridian. -/
lemma north_end (hf : f < 0) (hβ : β ∈ Ioo (-(π / 2)) (π / 2)) (h : North f β l c) (ha : a ∈ Ioo 0 π) :
    β + c ≤ π - arcsin (rise β a (arcOn (ecc f) β a π)) := by
  have hpi := pi_pos
  have cβ : 0 < cos β := cos_pos_of_mem_Ioo hβ
  have hz := abs_lt.1 ((sq_lt_one_iff_abs_lt_one _).1 (height_sq (τ := arcOn (ecc f) β a π) cβ ha))
  by_contra hcon
  push Not at hcon
  have h1 : arcsin (rise β a (arcOn (ecc f) β a π)) < π / 2 := arcsin_lt_pi_div_two.2 hz.2
  refine north_corner (t := π - arcsin (rise β a (arcOn (ecc f) β a π)) - β) hf cβ h ha
    (by linarith [hβ.2]) (by linarith) ?_ ?_
  · rw [add_sub_cancel, sin_pi_sub, sin_arcsin hz.1.le hz.2.le]
  · rw [add_sub_cancel, cos_pi_sub, cos_arcsin]

/-- **The rays close to the meridian** reach their cut points later than every point before the end of a
shortest part of the meridian. -/
theorem north_swing (hf : f < 0) (hβ : β ∈ Ioo (-(π / 2)) (π / 2)) (h : North f β l c) (h0 : 0 ≤ t)
    (htc : t < c) : ∀ᶠ α in 𝓝[>] (0 : ℝ), swing (ecc f) β α t ≤ π := by
  have he : ecc f < 0 := by unfold ecc; nlinarith
  have he1 : ecc f < 1 := by linarith
  have hpi := pi_pos
  have cβ : 0 < cos β := cos_pos_of_mem_Ioo hβ
  rcases lt_or_ge (β + t) (π / 2) with h1 | h1
  · exact swing_north he.le hβ h0 h1
  -- The part behind the pole
  have h2 : β + c < 3 * π / 2 := by
    have h3 := north_end hf hβ h (a := π / 2) ⟨by linarith, by linarith⟩
    have hz := abs_lt.1 ((sq_lt_one_iff_abs_lt_one _).1 (height_sq (τ := arcOn (ecc f) β (π / 2) π) cβ
      (a := π / 2) ⟨by linarith, by linarith⟩))
    have h4 := neg_pi_div_two_lt_arcsin.2 hz.1
    linarith
  set y := β + (t + c) / 2 with hy
  have y1 : π / 2 < y := by rw [hy]; linarith
  have y2 : y < β + c := by rw [hy]; linarith
  have gap : sin (β + c) < sin y := by
    have h5 : sin (π - (β + c)) < sin (π - y) :=
      sin_lt_sin_of_lt_of_le_pi_div_two (by linarith) (by linarith) (by linarith)
    rwa [sin_pi_sub, sin_pi_sub] at h5
  set T := max 0 (π - y - β) with hT
  have T0 : 0 ≤ T := le_max_left _ _
  have T1 : β + T < π / 2 := by
    rw [hT]
    rcases max_cases 0 (π - y - β) with ⟨h5, _⟩ | ⟨h5, _⟩ <;> rw [h5] <;> linarith [hβ.2]
  have T2 : π - y ≤ β + T := by rw [hT]; linarith [le_max_right 0 (π - y - β)]
  have small : ∀ᶠ α in 𝓝[>] (0 : ℝ), 1 - cos α < sin y - sin (β + c) := by
    have : Continuous fun α : ℝ => 1 - cos α := by fun_prop
    have := (this.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
    rw [cos_zero, sub_self] at this
    exact this.eventually (gt_mem_nhds (by linarith))
  have near : ∀ᶠ α in 𝓝[>] (0 : ℝ), α ∈ Ioo 0 π := Ioo_mem_nhdsGT hpi
  filter_upwards [swing_north he.le hβ T0 T1, small, near] with α a1 a2 a3
  have hS := clairaut_pos cβ a3
  have mono := strictMono_swing (e := ecc f) (β := β) (α := α) he1 hS
  have hZ := swing_arcOn (e := ecc f) he.le hS π
  by_contra hcon
  push Not at hcon
  have b1 : arcOn (ecc f) β α π < t := by rw [← mono.lt_iff_lt, hZ]; exact hcon
  have b2 : T ≤ arcOn (ecc f) β α π := by rw [← mono.le_iff_le, hZ]; exact a1
  have b3 := north_end hf hβ h a3
  have hz := abs_lt.1 ((sq_lt_one_iff_abs_lt_one _).1 (height_sq (τ := arcOn (ecc f) β α π) cβ a3))
  -- The height of the cut point
  have b4 : rise β α (arcOn (ecc f) β α π) ≤ sin (β + c) := by
    rw [← sin_arcsin hz.1.le hz.2.le, ← sin_pi_sub (β + c)]
    exact sin_le_sin_of_le_of_le_pi_div_two (neg_pi_div_two_le_arcsin _) (by linarith) (by linarith)
  set u := arcOn (ecc f) β α π with hu
  have b5 : sin y ≤ sin (β + u) := by
    have h6 : cos (y - π / 2) ≤ cos |β + u - π / 2| :=
      cos_le_cos_of_nonneg_of_le_pi (abs_nonneg _) (by linarith) (by
        rw [abs_le]; constructor <;> linarith)
    rwa [cos_abs, cos_sub_pi_div_two, cos_sub_pi_div_two] at h6
  have b6 : sin (β + u) - (1 - cos α) ≤ rise β α u := by
    unfold rise
    rw [sin_add]
    have h7 : sin u * cos β ≤ 1 := by
      have := abs_le.1 (show |sin u * cos β| ≤ 1 by
        rw [abs_mul]; exact mul_le_one₀ (abs_sin_le_one u) (abs_nonneg _) (abs_cos_le_one β))
      exact this.2
    have := mul_nonneg (sub_nonneg.2 h7) (sub_nonneg.2 (cos_le_one α))
    nlinarith
  linarith

/-- **The rays close to the meridian are long.** -/
theorem north_cut (hf : f < 0) (hβ : β ∈ Ioo (-(π / 2)) (π / 2)) (h : North f β l c) (hc : 0 < c) {η : ℝ}
    (hη : 0 < η) : ∃ A ∈ Ioo 0 π, reach (ecc f) β 0 c - η < cut (ecc f) β A := by
  have he : ecc f < 0 := by unfold ecc; nlinarith
  have he1 : ecc f < 1 := by linarith
  have cβ : 0 < cos β := cos_pos_of_mem_Ioo hβ
  have cR := continuous_reach_pair (e := ecc f) (β := β)
  -- A point a little before the end
  obtain ⟨t, t1, t2⟩ : ∃ t ∈ Ioo 0 c, reach (ecc f) β 0 c - η < reach (ecc f) β 0 t := by
    have h1 : Tendsto (reach (ecc f) β 0) (𝓝[<] c) (𝓝 (reach (ecc f) β 0 c)) :=
      ((cR.comp (continuous_const.prodMk continuous_id)).tendsto c).mono_left nhdsWithin_le_nhds
    have near : ∀ᶠ t in 𝓝[<] c, t ∈ Ioo 0 c := Ioo_mem_nhdsLT hc
    obtain ⟨t, h2, h3⟩ := ((h1.eventually (lt_mem_nhds (sub_lt_self _ hη))).and near).exists
    exact ⟨t, h3, h2⟩
  have h2 : Tendsto (fun α => reach (ecc f) β α t) (𝓝[>] 0) (𝓝 (reach (ecc f) β 0 t)) :=
    ((cR.comp (continuous_id.prodMk continuous_const)).tendsto 0).mono_left nhdsWithin_le_nhds
  have near : ∀ᶠ α in 𝓝[>] (0 : ℝ), α ∈ Ioo 0 π := Ioo_mem_nhdsGT pi_pos
  obtain ⟨A, k1, k2, k3⟩ := ((h2.eventually (lt_mem_nhds t2)).and
    ((north_swing hf hβ h t1.1.le t1.2).and near)).exists
  refine ⟨A, k3, k1.trans_le ?_⟩
  have hS := clairaut_pos cβ k3
  refine (mono_reach he1).monotone ?_
  rw [← (strictMono_swing (e := ecc f) he1 hS).le_iff_le, swing_arcOn he.le hS]; exact k2

end north

/-! ### A ray and a meridian -/

section meridian

variable {f b β a s l c τ₁ τ₂ D : ℝ}

lemma pt_two_pi (f β l : ℝ) : pt f (β + 2 * π) l = pt f β l := by
  unfold pt; rw [cos_add_two_pi, sin_add_two_pi]

/-- The other way around the closed meridian. -/
lemma linked_around (hf : f < 1) (v : ℝ) : Linked f (pt f β l) (pt f (β + v) l)
    |reach (ecc f) β 0 v - reach (ecc f) β 0 (2 * π)| := by
  have := linked_north (β := β) (l := l) hf (2 * π) v
  rwa [pt_two_pi] at this

/-- A shortest part of a meridian is at most half as long as the closed meridian. -/
lemma North.le_half (hf : f < 1) (h : North f β l c) (h0 : 0 ≤ c) :
    2 * reach (ecc f) β 0 c ≤ reach (ecc f) β 0 (2 * π) := by
  have mono := mono_reach (β := β) (a := 0) (ecc_lt_one hf)
  have h1 := h _ (linked_around hf c)
  have h2 := mono.monotone h0
  have h3 := mono (show (0 : ℝ) < 2 * π by linarith [pi_pos])
  rw [reach_zero] at h2 h3
  rcases abs_cases (reach (ecc f) β 0 c - reach (ecc f) β 0 (2 * π)) with ⟨h4, _⟩ | ⟨h4, _⟩ <;>
    rw [h4] at h1 <;> linarith

/-- The way to a cut point is at most half as long as the closed meridian. -/
lemma cut_le_half (hf : f ≤ 0) (hβ : β ∈ Ioo (-(π / 2)) (π / 2)) (ha : a ∈ Ioo 0 π) :
    2 * cut (ecc f) β a ≤ reach (ecc f) β 0 (2 * π) := by
  obtain ⟨l⟩ : Nonempty ℝ := inferInstance
  have hf1 : f < 1 := by linarith
  have he := ecc_nonpos hf
  have hpi := pi_pos
  have cβ : 0 < cos β := cos_pos_of_mem_Ioo hβ
  have hS := clairaut_pos cβ ha
  have mono := mono_reach (β := β) (a := 0) (ecc_lt_one hf1)
  have hz := abs_lt.1 ((sq_lt_one_iff_abs_lt_one _).1 (height_sq (τ := arcOn (ecc f) β a π) cβ ha))
  set y := arcsin (rise β a (arcOn (ecc f) β a π)) with hy
  have y1 : -(π / 2) < y := neg_pi_div_two_lt_arcsin.2 hz.1
  have y2 : y < π / 2 := arcsin_lt_pi_div_two.2 hz.2
  have e1 : pt f (β + (π - y - β)) l = place f β l 1 a (arcOn (ecc f) β a π) := by
    unfold place
    rw [swing_arcOn he hS, one_mul]
    refine pt_opposite ?_ ?_
    · rw [add_sub_cancel, sin_pi_sub, hy, sin_arcsin hz.1.le hz.2.le]
    · rw [add_sub_cancel, cos_pi_sub, hy, cos_arcsin]
  have m1 := mono.monotone (show 0 ≤ π - y - β by linarith [hβ.2])
  have m2 := mono.monotone (show π - y - β ≤ 2 * π by linarith [hβ.1])
  rw [reach_zero] at m1
  have h1 := linked_north (β := β) (l := l) hf1 0 (π - y - β)
  have h2 := linked_around (β := β) (l := l) hf1 (π - y - β)
  rw [add_zero, reach_zero, sub_zero, abs_of_nonneg m1, e1, pt_eq_spot cβ.le] at h1
  rw [abs_sub_comm, abs_of_nonneg (by linarith), e1, pt_eq_spot cβ.le] at h2
  have hp := (arcOn_pos (e := ecc f) he hS hpi).le
  have hZ := (swing_arcOn (e := ecc f) he hS π).le
  have k1 := reach_le_of_linked hf cβ ha (Or.inl rfl) hp hZ h1
  have k2 := reach_le_of_linked hf cβ ha (Or.inl rfl) hp hZ h2
  unfold cut; linarith

/-- **A ray and the meridian to the north.** -/
theorem north_side_cut (hb : b ^ 2 = 1 - ecc f) (hb1 : 1 < b) (hb2 : b ≤ 2) (hf : f < 0)
    (hβ : β ∈ Ioo (-(π / 2)) (π / 2)) (ha : a ∈ Ioo 0 π) (hs : s = 1 ∨ s = -1) (h₁ : 0 ≤ τ₁) (h₂ : 0 ≤ τ₂)
    (h0 : ¬(τ₁ = 0 ∧ τ₂ = 0)) (hp : place f β l s a τ₁ = pt f (β + τ₂) l) (hc : 0 ≤ c)
    (hN : North f β l c) : cut (ecc f) β a + reach (ecc f) β 0 c ≤
      reach (ecc f) β a τ₁ + reach (ecc f) β 0 τ₂ := by
  have hf1 : f < 1 := by linarith
  have h1f : (1 - f) ≠ 0 := by linarith
  have he : ecc f < 0 := by unfold ecc; nlinarith
  have he1 := ecc_lt_one hf1
  have hpi := pi_pos
  have cβ : 0 < cos β := cos_pos_of_mem_Ioo hβ
  have hS := clairaut_pos cβ ha
  have mono := strictMono_swing (e := ecc f) (β := β) (α := a) he1 hS
  have mr := mono_reach (β := β) (a := a) he1
  have mn := mono_reach (β := β) (a := 0) he1
  -- The coordinates of the common point
  have hz : sin (β + τ₂) = rise β a τ₁ := by
    have := congrFun (congrArg (·.ofLp) hp) 2
    exact (mul_left_cancel₀ h1f this).symm
  have hr : 0 < √(1 - rise β a τ₁ ^ 2) := sqrt_pos.2 (by linarith [height_sq (τ := τ₁) cβ ha])
  have c1 : √(1 - rise β a τ₁ ^ 2) * cos (s * swing (ecc f) β a τ₁) = cos (β + τ₂) ∧
      √(1 - rise β a τ₁ ^ 2) * sin (s * swing (ecc f) β a τ₁) = 0 := by
    have k0 := congrFun (congrArg (·.ofLp) hp) 0
    have k1 := congrFun (congrArg (·.ofLp) hp) 1
    change √(1 - rise β a τ₁ ^ 2) * cos (l + s * swing (ecc f) β a τ₁) = cos (β + τ₂) * cos l at k0
    change √(1 - rise β a τ₁ ^ 2) * sin (l + s * swing (ecc f) β a τ₁) = cos (β + τ₂) * sin l at k1
    rw [cos_add] at k0
    rw [sin_add] at k1
    have k2 := sin_sq_add_cos_sq l
    constructor
    · linear_combination cos l * k0 + sin l * k1 - (√(1 - rise β a τ₁ ^ 2) *
        cos (s * swing (ecc f) β a τ₁) - cos (β + τ₂)) * k2
    · linear_combination -sin l * k0 + cos l * k1 - (√(1 - rise β a τ₁ ^ 2) *
        sin (s * swing (ecc f) β a τ₁)) * k2
  have c2 : sin (swing (ecc f) β a τ₁) = 0 ∧
      √(1 - rise β a τ₁ ^ 2) * cos (swing (ecc f) β a τ₁) = cos (β + τ₂) := by
    obtain ⟨k0, k1⟩ := c1
    have k2 := (mul_eq_zero.1 k1).resolve_left hr.ne'
    rcases hs with rfl | rfl
    · rw [one_mul] at k0 k2; exact ⟨k2, k0⟩
    · rw [neg_one_mul, cos_neg] at k0
      rw [neg_one_mul, sin_neg, neg_eq_zero] at k2
      exact ⟨k2, k0⟩
  obtain ⟨c3, c4⟩ := c2
  obtain ⟨n, hn⟩ := sin_eq_zero_iff.1 c3
  have x0 : 0 ≤ swing (ecc f) β a τ₁ := by have := mono.monotone h₁; rwa [swing_zero] at this
  have n0 : 0 ≤ n := by
    have : (0 : ℝ) ≤ n := by
      by_contra hcon
      push Not at hcon
      linarith [mul_neg_of_neg_of_pos hcon hpi]
    exact_mod_cast this
  have r0 := mr.monotone h₁
  have r1 := mn.monotone h₂
  have r2 := mn.monotone hc
  rw [reach_zero] at r0 r1 r2
  have hZ := swing_arcOn (e := ecc f) he.le hS π
  have hP := arcOn_pos (e := ecc f) (β := β) (α := a) he.le hS hpi
  rcases n0.eq_or_lt with h3 | h3
  · -- The closed meridian
    rw [← h3, Int.cast_zero, zero_mul] at hn
    have t1 : τ₁ = 0 := mono.injective (by rw [← hn, swing_zero])
    rw [← hn, cos_zero, mul_one] at c4
    subst t1
    have e1 : rise β a 0 = sin β := by unfold rise; simp
    rw [e1] at hz c4
    rw [show 1 - sin β ^ 2 = cos β ^ 2 by linarith [sin_sq_add_cos_sq β], sqrt_sq cβ.le] at c4
    have e2 : cos τ₂ = 1 := by
      have : cos τ₂ = cos (β + τ₂) * cos β + sin (β + τ₂) * sin β := by
        rw [← cos_sub]; congr 1; ring
      rw [this, ← c4, hz]; nlinarith [sin_sq_add_cos_sq β]
    obtain ⟨k, hk⟩ := (cos_eq_one_iff _).1 e2
    have t2 : 0 < τ₂ := h₂.lt_of_ne fun h => h0 ⟨rfl, h.symm⟩
    have k1 : (0 : ℝ) < k := by
      by_contra hcon
      push Not at hcon
      have := mul_nonpos_of_nonpos_of_nonneg hcon (show 0 ≤ 2 * π by linarith)
      linarith
    have k2 : 0 < k := by exact_mod_cast k1
    have k3 : (1 : ℝ) ≤ k := by exact_mod_cast (show 1 ≤ k by omega)
    have t3 : 2 * π ≤ τ₂ := by rw [← hk]; nlinarith
    have := mn.monotone t3
    linarith [hN.le_half hf1 hc, cut_le_half hf.le hβ ha]
  rcases (show n = 1 ∨ 2 ≤ n by omega) with h4 | h4
  · -- The cut point of the ray
    rw [h4, Int.cast_one, one_mul] at hn
    have t1 : τ₁ = arcOn (ecc f) β a π := mono.injective (by rw [← hn, hZ])
    rw [← hn, cos_pi, mul_neg_one] at c4
    have t2 : 0 < τ₂ := h₂.lt_of_ne fun h => by
      rw [← h, add_zero] at c4; linarith
    have t3 : c ≤ τ₂ := by
      by_contra hcon
      push Not at hcon
      rw [t1] at hz c4
      exact north_corner hf cβ hN ha t2 hcon hz c4.symm
    have := mn.monotone t3
    rw [t1]; unfold cut; linarith
  · -- Behind the first revolution
    have h5 : 2 * π ≤ swing (ecc f) β a τ₁ := by
      have : (2 : ℝ) ≤ n := by exact_mod_cast h4
      rw [← hn]; nlinarith
    have hD := linked_north (β := β) (l := l) hf1 0 τ₂
    rw [add_zero, reach_zero, sub_zero, abs_of_nonneg r1, ← hp, pt_eq_spot cβ.le] at hD
    rcases le_or_gt (reach (ecc f) β 0 c) (cut (ecc f) β a) with h6 | h6
    · linarith [two_cut_le hf.le cβ ha hs (by linarith) hD]
    · have hc' : 0 < c := hc.lt_of_ne fun h => by
        rw [← h, reach_zero] at h6
        have := mr hP
        rw [reach_zero] at this
        unfold cut at h6; linarith
      by_contra hcon
      push Not at hcon
      obtain ⟨A, hA, h7⟩ := north_cut hf hβ hN hc' (lt_min (sub_pos.2 h6) (sub_pos.2 hcon))
      have h8 := min_le_left (reach (ecc f) β 0 c - cut (ecc f) β a) (cut (ecc f) β a +
        reach (ecc f) β 0 c - (reach (ecc f) β a τ₁ + reach (ecc f) β 0 τ₂))
      have h9 := min_le_right (reach (ecc f) β 0 c - cut (ecc f) β a) (cut (ecc f) β a +
        reach (ecc f) β 0 c - (reach (ecc f) β a τ₁ + reach (ecc f) β 0 τ₂))
      linarith [cut_add_cut_le hb hb1 hb2 hf.le cβ ha hA hs h5 (by linarith) hD]

/-! ### The mirror image in the plane of the equator -/

/-- The mirror image in the plane of the equator. -/
noncomputable def mir (x : Space) : Space := !₂[x 0, x 1, -x 2]

lemma mir_isometry : Isometry mir :=
  isometry_of_sq fun x y => by
    change (x 0 - y 0) ^ 2 + (x 1 - y 1) ^ 2 + (-x 2 - -y 2) ^ 2 = _
    ring

lemma Linked.mir {x y : Space} (h : Linked f x y D) : Linked f (mir x) (mir y) D := by
  obtain ⟨h0, c, p, q, hp, hl⟩ := h
  refine ⟨h0, Crossings.mir ∘ c, p, q, ⟨hp.le, mir_isometry.continuous.comp_continuousOn hp.continuousOn,
    fun t ht => ?_, by rw [Function.comp_apply, hp.start], by rw [Function.comp_apply, hp.finish]⟩, by
    rw [eVariationOn_isometry mir_isometry]; exact hl⟩
  have := hp.mem t ht
  change c t 0 ^ 2 + c t 1 ^ 2 + (-(c t 2) / (1 - f)) ^ 2 = 1
  change c t 0 ^ 2 + c t 1 ^ 2 + (c t 2 / (1 - f)) ^ 2 = 1 at this
  rw [neg_div, neg_sq]; exact this

lemma mir_pt (f β l : ℝ) : mir (pt f β l) = pt f (-β) l := by
  unfold mir pt
  ext i
  fin_cases i <;> simp

lemma mir_place (f β l s a τ : ℝ) : mir (place f β l s a τ) = place f (-β) l s (π - a) τ := by
  unfold place
  rw [rise_reflect, swing_reflect]
  unfold mir spot
  ext i
  fin_cases i <;> simp

/-- **A ray and a meridian**, to the north for `s₂ = 1` and to the south for `s₂ = -1`. -/
theorem meridian_side_cut {s₂ : ℝ} (hb : b ^ 2 = 1 - ecc f) (hb1 : 1 < b) (hb2 : b ≤ 2) (hf : f < 0)
    (hβ : β ∈ Ioo (-(π / 2)) (π / 2)) (ha : a ∈ Ioo 0 π) (hs : s = 1 ∨ s = -1) (hs₂ : s₂ = 1 ∨ s₂ = -1)
    (h₁ : 0 ≤ τ₁) (h₂ : 0 ≤ τ₂) (h0 : ¬(τ₁ = 0 ∧ τ₂ = 0))
    (hp : place f β l s a τ₁ = pt f (β + s₂ * τ₂) l) (hc : 0 ≤ c)
    (hN : ∀ D, Linked f (pt f β l) (pt f (β + s₂ * c) l) D → reach (ecc f) (s₂ * β) 0 c ≤ D) :
    cut (ecc f) β a + reach (ecc f) (s₂ * β) 0 c ≤ reach (ecc f) β a τ₁ + reach (ecc f) (s₂ * β) 0 τ₂ := by
  rcases hs₂ with rfl | rfl
  · simp only [one_mul] at hp hN ⊢
    exact north_side_cut hb hb1 hb2 hf hβ ha hs h₁ h₂ h0 hp hc hN
  · simp only [neg_one_mul] at hp hN ⊢
    have h := north_side_cut (β := -β) (a := π - a) (l := l) hb hb1 hb2 hf
      ⟨by linarith [hβ.2], by linarith [hβ.1]⟩ ⟨by linarith [ha.2], by linarith [ha.1]⟩ hs h₁ h₂ h0
      (by rw [← mir_place, hp, mir_pt]; congr 1; ring) hc fun D hD => hN D (by
        have := hD.mir
        rw [mir_pt, mir_pt, neg_neg] at this
        rwa [show -(-β + c) = β + -c by ring] at this)
    rwa [cut_reflect, reach_reflect] at h

end meridian

end Crossings
