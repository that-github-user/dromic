import Crossings.Circles

/-!
# Every point is reached

Every point of the ellipsoid lies on a ray from the point `Q` whose longitude changes by less than `π`,
unless it lies on the meridians through `Q`.
-/

open Real Set Filter Topology

namespace Crossings

/-! ### Another start, and vertices -/

section start

variable {e β α τ₀ : ℝ}

/-- Every point of a ray is the start of a ray with the same constant. -/
lemma exists_shift (hS : 0 < clairaut β α) (τ₀ : ℝ) : ∃ β' α' : ℝ, 0 < cos β' ∧ α' ∈ Ioo 0 π ∧
    clairaut β' α' = clairaut β α ∧ (∀ u, rise β α (τ₀ + u) = rise β' α' u) ∧
      sin β' = rise β α τ₀ ∧ cos α' * cos β' = rise' β α τ₀ := by
  have hd := rad_pos (τ := τ₀) hS
  have hr := rad_eq (β := β) (α := α) (τ := τ₀)
  have hr' : rad β α τ₀ = 1 - rise β α τ₀ ^ 2 := rfl
  have h1 : |rise β α τ₀| < 1 := by
    rw [← sq_lt_one_iff_abs_lt_one]; linarith
  obtain ⟨a1, a2⟩ := abs_lt.1 h1
  have b1 : sin (arcsin (rise β α τ₀)) = rise β α τ₀ := sin_arcsin a1.le a2.le
  have b2 : cos (arcsin (rise β α τ₀)) = √(rad β α τ₀) := by rw [cos_arcsin, ← hr']
  have hs := sqrt_pos.2 hd
  have hsq := sq_sqrt hd.le
  set c := rise' β α τ₀ / √(rad β α τ₀) with hc
  have c2 : c ^ 2 < 1 := by
    rw [hc, div_pow, hsq, div_lt_one hd, hr]; nlinarith [pow_pos hS 2]
  obtain ⟨c0, c1⟩ := abs_lt.1 ((sq_lt_one_iff_abs_lt_one c).1 c2)
  have d1 : cos (arccos c) = c := cos_arccos c0.le c1.le
  have d2 : sin (arccos c) = clairaut β α / √(rad β α τ₀) := by
    rw [sin_arccos, show 1 - c ^ 2 = (clairaut β α / √(rad β α τ₀)) ^ 2 by
      rw [hc, div_pow, div_pow, hsq]; field_simp; linarith, sqrt_sq (by positivity)]
  have k1 : cos (arccos c) * cos (arcsin (rise β α τ₀)) = rise' β α τ₀ := by
    rw [d1, b2, hc]; field_simp
  refine ⟨arcsin (rise β α τ₀), arccos c, by rw [b2]; exact hs, ⟨arccos_pos.2 c1, ?_⟩, ?_, fun u => ?_,
    b1, k1⟩
  · refine (arccos_le_pi _).lt_of_ne fun h => ?_
    rw [arccos_eq_pi] at h; linarith
  · unfold clairaut; rw [b2, d2]; unfold clairaut; field_simp
  · rw [rise_add]
    change _ = cos u * sin (arcsin (rise β α τ₀)) + sin u * (cos (arccos c) * cos (arcsin (rise β α τ₀)))
    rw [b1, k1]

lemma rise'_backward (β α τ : ℝ) : rise' β (π - α) τ = -rise' β α (-τ) := by
  unfold rise'; rw [cos_pi_sub, cos_neg, sin_neg]; ring

/-- The northern vertex before which an ascending geodesic lies. -/
lemma exists_vertex_ascending {τ : ℝ} (hS : 0 < clairaut β α) (ht : 0 < rise' β α τ) :
    ∃ N τN s : ℝ, τ = τN - s ∧ 0 < s ∧ s < π ∧ clairaut N (π / 2) = clairaut β α ∧ 0 < cos N ∧
      0 < sin N ∧ (∀ u, rise β α (τN + u) = rise N (π / 2) u) := by
  have hS' : clairaut β (π - α) = clairaut β α := by unfold clairaut; rw [sin_pi_sub]
  obtain ⟨N, τN, s, h1, s0, s1, k1, k2, k3, hr, _⟩ := exists_vertex_descending (β := β) (α := π - α)
    (τ := -τ) (by rw [hS']; exact hS) (by rw [rise'_backward, neg_neg]; linarith)
  refine ⟨N, -τN, s, by linarith, s0, s1, by rw [k1, hS'], k2, k3, fun u => ?_⟩
  have := hr (-u)
  rw [rise_backward, show -(τN + -u) = -τN + u by ring] at this
  rw [this, rise_vertex, rise_vertex, cos_neg]

lemma incl_le_one (he : e ≤ 0) : incl e β α τ₀ ≤ 1 := by
  have h1 := one_le_vel (β := β) (α := α) he τ₀
  unfold incl
  rw [div_le_one (by linarith)]
  exact ((le_abs_self _).trans (abs_le_one_iff_mul_self_le_one.2 (by
    rw [← sq]; exact rise_sq_le))).trans h1

/-- Close to a pole the longitude changes fast. -/
lemma half_lt_swing (he : e < 0) {N s₁ z μ : ℝ} (hN : 0 < cos N) (hC : 0 < sin N) (s10 : 0 < s₁)
    (s11 : s₁ < π / 2) (c1 : sin N * cos s₁ = z) (h1 : μ < π)
    (S1 : clairaut N (π / 2) ^ 2 * (1 + tan (μ / 2) ^ 2) < 1 - z ^ 2) :
    μ / 2 < swing e N (π / 2) s₁ := by
  have he1 : e < 1 := by linarith
  have hSN : 0 < clairaut N (π / 2) := by rw [clairaut_vertex]; exact hN
  have monoN := strictMono_swing (e := e) (β := N) (α := π / 2) he1 hSN
  by_contra hcon
  push Not at hcon
  have h3 : 0 < swing e N (π / 2) s₁ := by have := monoN s10; rwa [swing_zero] at this
  have h4 := fall_cos_le he hN hC.le s10.le (by linarith) (by linarith : swing e N (π / 2) s₁ ≤ π)
  have cx : 0 < cos (swing e N (π / 2) s₁) := cos_pos_of_mem_Ioo ⟨by linarith, by linarith⟩
  have sx : 0 < sin (swing e N (π / 2) s₁) := sin_pos_of_pos_of_lt_pi h3 (by linarith)
  have h5 : tan (swing e N (π / 2) s₁) ≤ tan (μ / 2) :=
    strictMonoOn_tan.monotoneOn ⟨by linarith, by linarith⟩ ⟨by linarith, by linarith⟩ hcon
  rw [tan_eq_sin_div_cos, div_le_iff₀ cx] at h5
  have h6 : fall N (π / 2) s₁ ≤ tan (μ / 2) := by
    have h7 := mul_le_mul_of_nonneg_right (incl_le_one (e := e) (β := N) (α := π / 2) (τ₀ := s₁) he.le) sx.le
    have : fall N (π / 2) s₁ * cos (swing e N (π / 2) s₁) ≤
        tan (μ / 2) * cos (swing e N (π / 2) s₁) := by linarith
    exact le_of_mul_le_mul_right this cx
  have h7 := rad_eq_fall (β := N) (α := π / 2) (τ := s₁) hSN
  have h8 : rad N (π / 2) s₁ = 1 - z ^ 2 := by unfold rad; rw [rise_vertex, c1]
  have h9 : 0 ≤ fall N (π / 2) s₁ := by
    unfold fall; rw [rise'_vertex, neg_neg]
    exact div_nonneg (mul_nonneg hC.le (sin_nonneg_of_nonneg_of_le_pi s10.le (by linarith))) hSN.le
  rw [h8] at h7
  have h10 := pow_le_pow_left₀ h9 h6 2
  have h11 := mul_le_mul_of_nonneg_left h10 (sq_nonneg (clairaut N (π / 2)))
  linarith

/-- Away from the poles the longitude changes slowly, if Clairaut's constant is small. -/
lemma swing_sub_le (he : e ≤ 0) {b N s₁ s z : ℝ} (hb : 0 ≤ b) (hb2 : b ^ 2 = 1 - e) (hN : 0 < cos N)
    (hC : 0 < sin N) (s10 : 0 ≤ s₁) (hs : s₁ ≤ s) (hs1 : s ≤ π) (c1 : sin N * cos s₁ = z)
    (c2 : -z ≤ sin N * cos s) (hz : z < 1) (hz0 : 0 ≤ z) :
    swing e N (π / 2) s - swing e N (π / 2) s₁ ≤ clairaut N (π / 2) * b / (1 - z ^ 2) * (s - s₁) := by
  have he1 : e < 1 := by linarith
  have hD : 0 < 1 - z ^ 2 := by nlinarith
  have hSN : 0 < clairaut N (π / 2) := by rw [clairaut_vertex]; exact hN
  have key := le_of_hasDerivAt_on (F := fun u => clairaut N (π / 2) * b / (1 - z ^ 2) * u -
      swing e N (π / 2) u)
    hs (fun u _ => ((hasDerivAt_id' u).const_mul _).fun_sub (hasDerivAt_swing_arc hSN u))
    fun u hu => by
      have h2 : sin N * cos u ≤ z := by
        rw [← c1]
        exact mul_le_mul_of_nonneg_left
          (cos_le_cos_of_nonneg_of_le_pi s10 (by linarith [hu.2]) hu.1.le) hC.le
      have h3 : -z ≤ sin N * cos u := c2.trans (mul_le_mul_of_nonneg_left
          (cos_le_cos_of_nonneg_of_le_pi (by linarith [hu.1]) hs1 hu.2.le) hC.le)
      have h5 : 1 - z ^ 2 ≤ rad N (π / 2) u := by
        unfold rad; rw [rise_vertex]
        have := sq_le_sq' h3 h2
        linarith
      have h6 := vel_le (β := N) (α := π / 2) he hb hb2 u
      have h7 := vel_pos (β := N) (α := π / 2) (τ := u) he1
      rw [mul_one, sub_nonneg]
      exact div_le_div₀ (by positivity) (mul_le_mul_of_nonneg_left h6 hSN.le) hD h5
  linarith

/-- A geodesic that starts close to the direction to the pole passes close to it. -/
lemma exists_high (he : e < 0) {β μ ζ : ℝ} (hβ : 0 < cos β) (h0 : 0 < μ) (h1 : μ < π) (hζ : ζ < 1) :
    ∃ α ∈ Ioo 0 π, ζ < rise β α (arcOn e β α μ) := by
  have he1 : e < 1 := by linarith
  have hpi := pi_pos
  have hsβ : |sin β| < 1 := by
    rw [← sq_lt_one_iff_abs_lt_one]; nlinarith [sin_sq_add_cos_sq β, pow_pos hβ 2]
  obtain ⟨z, hz1, hz2⟩ := exists_between (max_lt hζ hsβ)
  have z1 : ζ < z := (le_max_left _ _).trans_lt hz1
  have z2 : |sin β| < z := (le_max_right _ _).trans_lt hz1
  have z0 : 0 < z := (abs_nonneg _).trans_lt z2
  have hD : 0 < 1 - z ^ 2 := by nlinarith
  set T := tan (μ / 2) with hT
  set b := √(1 - e) with hb
  have b0 : 0 < b := sqrt_pos.2 (by linarith)
  have b2 : b ^ 2 = 1 - e := sq_sqrt (by linarith)
  set δ := min (√((1 - z ^ 2) / (1 + T ^ 2))) (μ * (1 - z ^ 2) / (b * π)) with hδ
  have δ0 : 0 < δ := lt_min (sqrt_pos.2 (by positivity)) (by positivity)
  set α := min (δ / 2) (π / 4) with hα
  have α0 : 0 < α := lt_min (by linarith) (by linarith)
  have α1 : α ≤ π / 4 := min_le_right _ _
  have α2 : α < δ := (min_le_left _ _).trans_lt (by linarith)
  have hαm : α ∈ Ioo 0 π := ⟨α0, by linarith⟩
  have hS := clairaut_pos hβ hαm
  have Sδ : clairaut β α < δ := by
    unfold clairaut
    have := sin_le α0.le
    have := cos_le_one β
    have : 0 < sin α := sin_pos_of_pos_of_lt_pi α0 (by linarith)
    nlinarith
  have S1 : clairaut β α ^ 2 * (1 + T ^ 2) < 1 - z ^ 2 := by
    have h2 := pow_lt_pow_left₀ (Sδ.trans_le (min_le_left _ _)) hS.le two_ne_zero
    rw [sq_sqrt (by positivity), lt_div_iff₀ (by positivity)] at h2
    exact h2
  have S2 : clairaut β α * b / (1 - z ^ 2) * π < μ := by
    have h2 := Sδ.trans_le (min_le_right _ _)
    rw [lt_div_iff₀ (by positivity)] at h2
    rw [div_mul_eq_mul_div, div_lt_iff₀ hD]; linarith
  -- The vertex
  have ca : 0 < cos α := cos_pos_of_mem_Ioo ⟨by linarith, by linarith⟩
  obtain ⟨N, τN, s, e0, s0, s1, hk, hN, hC, hr⟩ := exists_vertex_ascending (β := β) (α := α) (τ := 0) hS
    (by unfold rise'; simp; positivity)
  have es : s = τN := by linarith
  subst es
  have hSN : 0 < clairaut N (π / 2) := by rw [hk]; exact hS
  have monoN := strictMono_swing (e := e) (β := N) (α := π / 2) he1 hSN
  have hCz : z < sin N := by
    refine lt_of_pow_lt_pow_left₀ 2 hC.le ?_
    have h2 := sin_sq_add_cos_sq N
    rw [clairaut_vertex] at hk
    rw [hk] at h2
    nlinarith [mul_nonneg (sq_nonneg (clairaut β α)) (sq_nonneg T)]
  have y1 : z / sin N < 1 := (div_lt_one hC).2 hCz
  have y0 : 0 < z / sin N := div_pos z0 hC
  set s₁ := arccos (z / sin N) with hs₁
  have c1 : cos s₁ = z / sin N := cos_arccos (by linarith) y1.le
  have c1' : sin N * cos s₁ = z := by rw [c1]; field_simp
  have s10 : 0 < s₁ := arccos_pos.2 y1
  have s11 : s₁ < π / 2 := arccos_lt_pi_div_two.2 y0
  have cQ : sin N * cos s = sin β := by
    have := hr (-s)
    rw [add_neg_cancel, rise_vertex, cos_neg] at this
    rw [← this]; unfold rise; simp
  have hs1s : s₁ < s := by
    by_contra h2
    push Not at h2
    have h3 := cos_le_cos_of_nonneg_of_le_pi s0.le (by linarith) h2
    have h4 := mul_le_mul_of_nonneg_left h3 hC.le
    rw [cQ, c1'] at h4
    linarith [le_abs_self (sin β)]
  -- The longitudes
  have x0 : swing e β α s = swing e N (π / 2) s := by
    have := swing_shift (e := e) hS hk hr (-s)
    rw [add_neg_cancel, swing_zero, swing_vertex_neg] at this
    linarith
  have xs : ∀ u, swing e β α (s + u) = swing e N (π / 2) s + swing e N (π / 2) u := fun u => by
    rw [swing_shift (e := e) hS hk hr u, x0]
  have far : μ < swing e β α (s + s₁) := by
    rw [xs]
    have h2 := monoN hs1s
    have h3 := half_lt_swing he hN hC s10 s11 c1' h1 (by rw [hk]; exact S1)
    linarith
  have near : swing e β α (s - s₁) < μ := by
    rw [sub_eq_add_neg, xs, swing_vertex_neg]
    have h3 := swing_sub_le (e := e) he.le b0.le b2 hN hC s10.le hs1s.le s1.le c1'
      (by rw [cQ]; linarith [neg_abs_le (sin β)]) hz2 z0.le
    rw [hk] at h3
    have h2 : clairaut β α * b / (1 - z ^ 2) * (s - s₁) ≤ clairaut β α * b / (1 - z ^ 2) * π :=
      mul_le_mul_of_nonneg_left (by linarith) (by positivity)
    linarith
  -- The point with the longitude `μ`
  refine ⟨α, hαm, z1.trans ?_⟩
  obtain ⟨u, hu⟩ : ∃ u, arcOn e β α μ = s + u := ⟨arcOn e β α μ - s, by ring⟩
  have u1 : u < s₁ := by
    have := (arcOn_lt (e := e) (l := μ) (τ := s + s₁) he.le hS).2 far
    linarith
  have u2 : -s₁ < u := by
    have := (lt_arcOn (e := e) (l := μ) (τ := s - s₁) he.le hS).2 near
    linarith
  rw [hu, hr, rise_vertex, ← c1', ← cos_abs u]
  exact mul_lt_mul_of_pos_left (cos_lt_cos_of_nonneg_of_le_pi (abs_nonneg u) (by linarith)
    (abs_lt.2 ⟨u2, u1⟩)) hC

lemma arcOn_reflect (e β α l : ℝ) : arcOn e (-β) (π - α) l = arcOn e β α l := by
  unfold arcOn
  rw [show swing e (-β) (π - α) = swing e β α from funext fun τ => swing_reflect]

/-- **To the west.** Every point with a change of the longitude below `π` lies on a ray. -/
lemma exists_azimuth_to (he : e < 0) {β μ ζ : ℝ} (hβ : 0 < cos β) (h0 : 0 < μ) (h1 : μ < π)
    (hζ0 : -1 < ζ) (hζ : ζ < 1) : ∃ α ∈ Ioo 0 π, rise β α (arcOn e β α μ) = ζ := by
  obtain ⟨α₁, a1, b1⟩ := exists_high he hβ h0 h1 hζ
  obtain ⟨α₂, a2, b2⟩ := exists_high he (β := -β) (by rwa [cos_neg]) h0 h1 (show -ζ < 1 by linarith)
  have a3 : π - α₂ ∈ Ioo 0 π := ⟨by linarith [a2.2], by linarith [a2.1]⟩
  have b3 : rise β (π - α₂) (arcOn e β (π - α₂) μ) < ζ := by
    have h2 := rise_reflect (β := β) (α := π - α₂) (τ := arcOn e (-β) α₂ μ)
    have h3 := arcOn_reflect e β (π - α₂) μ
    rw [show π - (π - α₂) = α₂ by ring] at h2 h3
    rw [h3] at h2 b2
    linarith
  have hc : ContinuousOn (fun α => rise β α (arcOn e β α μ)) (Ioo 0 π) := fun α hα =>
    (hasDerivAt_height he.le hβ hα μ).continuousAt.continuousWithinAt
  have := isPreconnected_Ioo.intermediate_value a3 a1 hc ⟨b3.le, b1.le⟩
  exact this

end start

end Crossings
