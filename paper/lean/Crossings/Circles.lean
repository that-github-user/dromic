import Crossings.Fan

/-!
# Two circles

Two geodesics lead from the point `Q` to the same point `X`, the first one to the west with a change of the
longitude of at most `π`, and the second one to the east. The circles around `Q` through `X` that belong to
both lengths have curvatures whose sum is not positive, as long as `X` lies before the first conjugate point
of the second geodesic.
-/

open Real Set Filter Topology

namespace Crossings

/-! ### Half a revolution -/

section halves

variable {e N s β α τ : ℝ}

/-- The third bound for the longitude from the vertex on: `2 g sin (x / 2) ≤ t cos (x / 2)`. -/
lemma le_fall_cos_half (he : e ≤ 0) (he3 : -3 ≤ e) (hN : 0 < cos N) (hC : 0 ≤ sin N) (h0 : 0 ≤ s)
    (h1 : s ≤ π) (h : swing e N (π / 2) s ≤ 2 * π) :
    2 * incl e N (π / 2) s * sin (swing e N (π / 2) s / 2) ≤
      fall N (π / 2) s * cos (swing e N (π / 2) s / 2) := by
  have he1 : e < 1 := by linarith
  have hS : 0 < clairaut N (π / 2) := by rw [clairaut_vertex]; exact hN
  have mono := strictMono_swing (e := e) (β := N) (α := π / 2) he1 hS
  have key := le_of_hasDerivAt_nonneg h0
    ((isJacobi_rise' (e := e) (β := N) (α := π / 2) he1).hasDerivAt_wron he1 hS (1 / 2) 0) fun t ht => by
    have b1 : 0 < swing e N (π / 2) t := by have := mono ht.1; rwa [swing_zero] at this
    have b2 : swing e N (π / 2) t < 2 * π := (mono ht.2).trans_le h
    have b3 := sin_nonneg_of_nonneg_of_le_pi (x := 1 / 2 * (swing e N (π / 2) t - 0)) (by linarith)
      (by linarith)
    have b4 := le_stiff (τ := t) he he3 hS
    have b5 : 0 ≤ -rise' N (π / 2) t := by
      rw [rise'_vertex, neg_neg]
      exact mul_nonneg hC (sin_nonneg_of_nonneg_of_le_pi ht.1.le (ht.2.le.trans h1))
    exact div_nonneg (mul_nonneg (swing_rate_pos he1 hS).le (mul_nonneg (mul_nonneg
      (by linarith) b5) b3)) (sqrt_nonneg _)
  have z : wron e N (π / 2) (fun τ => -rise' N (π / 2) τ) (fun τ => rise N (π / 2) τ / vel e N (π / 2) τ)
      (1 / 2) 0 0 = 0 := by simp [wron, rise'_vertex]
  rw [z] at key
  have hv := vel_pos (β := N) (α := π / 2) (τ := s) he1
  have hr := rad_pos (τ := s) hS
  have hre := rad_eq (β := N) (α := π / 2) (τ := s)
  unfold wron at key
  have key2 := ((div_nonneg_iff.1 key).resolve_right fun h => absurd h.2 (not_le.2 (sqrt_pos.2 hr))).1
  rw [show 1 / 2 * (swing e N (π / 2) s - 0) = swing e N (π / 2) s / 2 by ring, hre] at key2
  have e1 : ((clairaut N (π / 2) ^ 2 + rise' N (π / 2) s ^ 2) * (rise N (π / 2) s / vel e N (π / 2) s) +
      rise N (π / 2) s * rise' N (π / 2) s * -rise' N (π / 2) s / vel e N (π / 2) s) / clairaut N (π / 2) =
      clairaut N (π / 2) * (rise N (π / 2) s / vel e N (π / 2) s) := by field_simp; ring
  rw [e1] at key2
  unfold fall incl
  rw [div_mul_eq_mul_div, le_div_iff₀ hS]
  linarith

lemma swing_vertex_add_pi (hN : 0 < cos N) :
    swing e N (π / 2) (π + s) = swing e N (π / 2) π + swing e N (π / 2) s := by
  have hS : 0 < clairaut N (π / 2) := by rw [clairaut_vertex]; exact hN
  have h := swing_shift (e := e) (β' := -N) (α' := π / 2) hS
    (by rw [clairaut_vertex, clairaut_vertex, cos_neg]) (τ₀ := π) (fun u => by
      rw [rise_vertex, rise_vertex, sin_neg, add_comm, cos_add_pi]; ring) s
  have h2 := swing_reflect (e := e) (β := N) (α := π / 2) (τ := s)
  rw [show π - π / 2 = π / 2 by ring] at h2
  rw [h, h2]

/-- The longitude between a vertex and the equator lies between `π / 2` and `π`. -/
lemma quarter_bounds (he : e < 0) (he3 : -3 ≤ e) (hN : 0 < cos N) (hC : 0 < sin N) :
    π / 2 ≤ swing e N (π / 2) (π / 2) ∧ swing e N (π / 2) (π / 2) ≤ π ∧
      swing e N (π / 2) π = 2 * swing e N (π / 2) (π / 2) := by
  have he1 : e < 1 := by linarith
  have hpi := pi_pos
  have hS : 0 < clairaut N (π / 2) := by rw [clairaut_vertex]; exact hN
  have mono := strictMono_swing (e := e) (β := N) (α := π / 2) he1 hS
  have i0 : incl e N (π / 2) (π / 2) = 0 := by unfold incl; rw [rise_vertex, cos_pi_div_two]; simp
  have f0 : 0 < fall N (π / 2) (π / 2) := by
    unfold fall; rw [rise'_vertex, sin_pi_div_two, neg_neg, mul_one]; exact div_pos hC hS
  have x0 : 0 < swing e N (π / 2) (π / 2) := by
    have := mono (show 0 < π / 2 by positivity); rwa [swing_zero] at this
  refine ⟨?_, ?_, ?_⟩
  · by_contra hcon
    push Not at hcon
    have h1 := fall_cos_le he hN hC.le (by positivity) (by linarith)
      (by linarith : swing e N (π / 2) (π / 2) ≤ π)
    rw [i0, zero_mul] at h1
    exact absurd h1 (not_le.2 (mul_pos f0 (cos_pos_of_mem_Ioo ⟨by linarith, hcon⟩)))
  · by_contra hcon
    push Not at hcon
    rcases le_or_gt (swing e N (π / 2) (π / 2)) (2 * π) with h2 | h2
    · have h1 := le_fall_cos_half he.le he3 hN hC.le (by positivity) (by linarith) h2
      rw [i0, mul_zero, zero_mul] at h1
      have : cos (swing e N (π / 2) (π / 2) / 2) < 0 :=
        cos_neg_of_pi_div_two_lt_of_lt (by linarith) (by linarith)
      exact absurd h1 (not_le.2 (mul_neg_of_pos_of_neg f0 this))
    · obtain ⟨s₁, hs1, hs2⟩ := intermediate_value_Ioo (show (0 : ℝ) ≤ π / 2 by positivity)
        (continuous_swing (e := e) hS).continuousOn ⟨by rw [swing_zero]; positivity, h2⟩
      have h1 := le_fall_cos_half he.le he3 hN hC.le hs1.1.le (by linarith [hs1.2]) hs2.le
      rw [hs2, show 2 * π / 2 = π by ring, sin_pi, cos_pi, mul_zero] at h1
      have : 0 < fall N (π / 2) s₁ := by
        unfold fall; rw [rise'_vertex, neg_neg]
        exact div_pos (mul_pos hC (sin_pos_of_pos_of_lt_pi hs1.1 (by linarith [hs1.2]))) hS
      linarith
  · have := swing_vertex_add_pi (e := e) (s := -(π / 2)) hN
    rw [swing_vertex_neg, show π + -(π / 2) = π / 2 by ring] at this
    linarith

/-- The northern vertex behind which a descending geodesic lies. -/
lemma exists_vertex_descending (hS : 0 < clairaut β α) (ht : rise' β α τ < 0) :
    ∃ N τN s : ℝ, τ = τN + s ∧ 0 < s ∧ s < π ∧ clairaut N (π / 2) = clairaut β α ∧ 0 < cos N ∧
      0 < sin N ∧ (∀ u, rise β α (τN + u) = rise N (π / 2) u) ∧ cos α * cos β = sin N * sin τN := by
  obtain ⟨N, _, k1, k2, k3, _⟩ := exists_vertex hS
  have h1 := rise_sq (β := β) (α := α) (τ := τ)
  have h2 : sin N ^ 2 = rise β α τ ^ 2 + rise' β α τ ^ 2 := by
    have := sin_sq_add_cos_sq N
    rw [← k1, clairaut_vertex] at h1
    linarith
  have hC : 0 < sin N := by
    refine k3.lt_of_ne fun h => ?_
    rw [← h] at h2
    nlinarith [sq_nonneg (rise β α τ), sq_pos_of_neg ht]
  set y := rise β α τ / sin N with hy
  have y2 : y ^ 2 < 1 := by
    rw [hy, div_pow, div_lt_one (by positivity), h2]; nlinarith [sq_pos_of_neg ht]
  have y0 : -1 < y := by nlinarith
  have y1 : y < 1 := by nlinarith
  have hc : cos (arccos y) = y := cos_arccos y0.le y1.le
  have hs : sin (arccos y) = -rise' β α τ / sin N := by
    rw [sin_arccos, show 1 - y ^ 2 = (-rise' β α τ / sin N) ^ 2 by
      rw [hy]; field_simp; rw [h2]; ring, sqrt_sq (div_nonneg (by linarith) hC.le)]
  have hr : ∀ u, rise β α (τ - arccos y + u) = rise N (π / 2) u := fun u => by
    rw [show τ - arccos y + u = τ + (u - arccos y) by ring, rise_add, rise_vertex, cos_sub, sin_sub, hs, hc,
      hy]
    field_simp
    linear_combination (-(cos u)) * h2
  refine ⟨N, τ - arccos y, arccos y, by ring, arccos_pos.2 y1, ?_, k1, k2, hC, hr, ?_⟩
  · refine (arccos_le_pi _).lt_of_ne fun h => ?_
    rw [arccos_eq_pi] at h; linarith
  have h3 := rise'_shift hr (-(τ - arccos y))
  rw [add_neg_cancel, rise'_vertex, sin_neg] at h3
  have h4 : rise' β α 0 = cos α * cos β := by unfold rise'; simp
  rw [← h4, h3]; ring

/-- The sign of the distance between neighboring geodesics at the vertices. -/
lemma field_at_vertices {τN : ℝ} (he : e < 1) (hC : 0 < sin N)
    (hr : ∀ u, rise β α (τN + u) = rise N (π / 2) u) (hq : cos α * cos β = sin N * sin τN) :
    (0 < field e β α τN → 0 < sin τN) ∧ (0 < field e β α (τN + π) → sin τN < 0) ∧
      (0 < field e β α (τN + 2 * π) → 0 < sin τN) := by
  have key : ∀ u c : ℝ, sin u = 0 → cos u = c → field e β α (τN + u) * c =
      sin τN * vel e β α (τN + u) := fun u c hu hc => by
    have h1 := field_identity (e := e) (β := β) (α := α) (τ := τN + u) he
    have hv := vel_pos (β := β) (α := α) (τ := τN + u) he
    unfold incl at h1
    rw [rise'_shift hr, rise'_vertex, hu, hr, rise_vertex, hc, hq] at h1
    have h3 : field e β α (τN + u) * (sin N * c / vel e β α (τN + u)) = sin N * sin τN := by linarith
    refine mul_left_cancel₀ hC.ne' ?_
    calc sin N * (field e β α (τN + u) * c) = field e β α (τN + u) *
          (sin N * c / vel e β α (τN + u)) * vel e β α (τN + u) := by field_simp
      _ = sin N * (sin τN * vel e β α (τN + u)) := by rw [h3]; ring
  refine ⟨fun h => ?_, fun h => ?_, fun h => ?_⟩
  · have h1 := key 0 1 sin_zero cos_zero
    rw [add_zero, mul_one] at h1
    rw [h1] at h
    exact (mul_pos_iff_of_pos_right (vel_pos he)).1 h
  · have h1 := key π (-1) sin_pi cos_pi
    have hv := vel_pos (β := β) (α := α) (τ := τN + π) he
    by_contra hcon
    push Not at hcon
    nlinarith [mul_nonneg hcon hv.le]
  · have h1 := key (2 * π) 1 sin_two_pi cos_two_pi
    rw [mul_one] at h1
    rw [h1] at h
    exact (mul_pos_iff_of_pos_right (vel_pos he)).1 h

/-- Before the first conjugate point a geodesic that descends at two places descends between them. -/
lemma falls_between (he : e < 1) (hS : 0 < clairaut β α) {u v : ℝ} (hu0 : 0 < u) (hu : rise' β α u < 0)
    (hv : rise' β α v < 0) (hJ : ∀ t ∈ Ioc 0 v, 0 < field e β α t) {t : ℝ} (ht : t ∈ Icc u v) :
    rise' β α t < 0 := by
  have hpi := pi_pos
  obtain ⟨N, τN, s, rfl, s0, s1, hk, hN, hC, hr, hq⟩ := exists_vertex_descending hS hu
  have q : ∀ y, rise' β α y = -(sin N * sin (y - τN)) := fun y => by
    have := rise'_shift hr (y - τN)
    rw [rise'_vertex] at this
    rw [← this]; congr 1; ring
  have pos : ∀ y, rise' β α y < 0 ↔ 0 < sin (y - τN) := fun y => by
    rw [q, neg_lt_zero, mul_pos_iff_of_pos_left hC]
  rw [pos] at hv ⊢
  have hlt : v - τN < π := by
    by_contra hcon
    push Not at hcon
    have h2 : 2 * π < v - τN := by
      by_contra h3
      push Not at h3
      have : sin (v - τN) ≤ 0 := by
        rw [show v - τN = v - τN - 2 * π + 2 * π by ring, sin_add_two_pi]
        exact sin_nonpos_of_nonpos_of_neg_pi_le (by linarith) (by linarith)
      linarith
    obtain ⟨_, a2, a3⟩ := field_at_vertices he hC hr hq
    have := a2 (hJ _ ⟨by linarith, by linarith⟩)
    have := a3 (hJ _ ⟨by linarith, by linarith⟩)
    linarith
  exact sin_pos_of_pos_of_lt_pi (by linarith [ht.1]) (by linarith [ht.2])

end halves

/-! ### The place where the first geodesic is steeper -/

section south

variable {e β a A τ₁ τ₂ τZ : ℝ}

lemma rise_backward (β α τ : ℝ) : rise β (π - α) τ = rise β α (-τ) := by
  unfold rise; rw [cos_pi_sub, cos_neg, sin_neg]; ring

lemma swing_backward (β α τ : ℝ) : swing e β (π - α) τ = -swing e β α (-τ) := by
  have h1 : clairaut β (π - α) = clairaut β α := by unfold clairaut; rw [sin_pi_sub]
  have h2 : ∀ t, vel e β (π - α) t = vel e β α (-t) := fun t => vel_of_rise (rise_backward β α t)
  have h3 : ∀ t, rad β (π - α) t = rad β α (-t) := fun t => rad_of_rise (rise_backward β α t)
  unfold swing
  simp only [h1, h2, h3]
  exact integral_opposite (fun t => clairaut β α * vel e β α t / rad β α t) τ

/-- If the first geodesic has the smaller constant, then both meet in the south. -/
theorem meet_in_south (he : e < 0) (he3 : -3 ≤ e) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π)
    (hA : A ∈ Ioo 0 π) (haA : a < A) (hsin : sin A < sin a) (h0 : 0 < swing e β A τ₁)
    (h1 : swing e β A τ₁ ≤ π) (hsum : swing e β a τ₂ + swing e β A τ₁ = 2 * π)
    (hr12 : rise β a τ₂ = rise β A τ₁) (hJ : ∀ t ∈ Ioc 0 τ₂, 0 < field e β a t)
    (hZ : swing e β a τZ = π) (hZ' : rise' β a τZ < 0) : rise β a τ₂ ≤ 0 := by
  have he1 : e < 1 := by linarith
  have hpi := pi_pos
  have hS := clairaut_pos hβ ha
  have mono := strictMono_swing (e := e) (β := β) (α := a) he1 hS
  have hZ0 : 0 < τZ := by rw [← mono.lt_iff_lt, swing_zero, hZ]; exact hpi
  have hZ2 : τZ ≤ τ₂ := by rw [← mono.le_iff_le, hZ]; linarith
  obtain ⟨N, τN, s, rfl, s0, s1, hk, hN, hC, hr, hq⟩ := exists_vertex_descending hS hZ'
  have hSN : 0 < clairaut N (π / 2) := by rw [hk]; exact hS
  have monoN := strictMono_swing (e := e) (β := N) (α := π / 2) he1 hSN
  obtain ⟨p1, p2, p3⟩ := quarter_bounds he he3 hN hC
  obtain ⟨v1, v2, v3⟩ := field_at_vertices he1 hC hr hq
  -- The longitude, measured from the vertex
  have x0 : swing e β a τN = swing e N (π / 2) τN := by
    have := swing_shift (e := e) hS hk hr (-τN)
    rw [add_neg_cancel, swing_zero, swing_vertex_neg] at this
    linarith
  have xs : ∀ u, swing e β a (τN + u) = swing e N (π / 2) τN + swing e N (π / 2) u := fun u => by
    rw [swing_shift (e := e) hS hk hr u, x0]
  obtain ⟨p, rfl⟩ : ∃ p, τ₂ = τN + p := ⟨τ₂ - τN, by ring⟩
  have hsp : s ≤ p := by linarith
  rw [xs] at hZ hsum
  rw [hr, rise_vertex]
  by_contra hcon
  push Not at hcon
  have cp : 0 < cos p := (mul_pos_iff_of_pos_left hC).1 hcon
  rcases lt_or_ge 0 τN with hτ | hτ
  · -- The start lies before the vertex
    have sN := v1 (hJ τN ⟨hτ, by linarith⟩)
    have p4 : p < π := by
      by_contra h2
      push Not at h2
      have := v2 (hJ (τN + π) ⟨by linarith, by linarith⟩)
      linarith
    have p5 : p < π / 2 := by
      by_contra h2
      push Not at h2
      exact absurd cp (not_lt.2 (cos_nonpos_of_pi_div_two_le_of_le h2 (by linarith)))
    -- The azimuth of the first geodesic
    have ca : 0 < cos a := by
      have : 0 < cos a * cos β := by rw [hq]; exact mul_pos hC sN
      exact (mul_pos_iff_of_pos_right hβ).1 this
    have a1 : a < π / 2 := by
      by_contra h2
      push Not at h2
      exact absurd ca (not_lt.2 (cos_nonpos_of_pi_div_two_le_of_le h2 (by linarith [ha.2])))
    have A1 : π - a < A := by
      by_contra h2
      push Not at h2
      have : sin a ≤ sin A := by
        rcases le_or_gt A (π / 2) with h3 | h3
        · exact sin_le_sin_of_le_of_le_pi_div_two (by linarith [ha.1]) h3 haA.le
        · rw [← sin_pi_sub A]
          exact sin_le_sin_of_le_of_le_pi_div_two (by linarith [ha.1]) (by linarith) (by linarith)
      linarith
    have ha' : π - a ∈ Ioo 0 π := ⟨by linarith [ha.2], by linarith [ha.1]⟩
    have hS' := clairaut_pos hβ ha'
    have hSA := clairaut_pos hβ hA
    have low := height_strictAnti he hβ h0 h1 ha' hA A1
    simp only at low
    rw [arcOn_swing he.le hSA, ← hr12, hr, rise_vertex, rise_backward] at low
    set u := arcOn e β (π - a) (swing e β A τ₁) with hu
    have u0 : 0 < u := arcOn_pos he.le hS' h0
    have xu : swing e N (π / 2) (τN + u) = swing e N (π / 2) τN + swing e β A τ₁ := by
      have h2 := swing_arcOn (e := e) he.le hS' (swing e β A τ₁)
      rw [← hu, swing_backward] at h2
      have h3 := xs (-u - τN)
      rw [show τN + (-u - τN) = -u by ring, show -u - τN = -(τN + u) by ring, swing_vertex_neg] at h3
      linarith
    have low2 : cos p < cos (τN + u) := by
      have h2 := hr (-u - τN)
      rw [show τN + (-u - τN) = -u by ring, rise_vertex, show -u - τN = -(τN + u) by ring, cos_neg] at h2
      rw [h2] at low
      exact lt_of_mul_lt_mul_left low hC.le
    have hp : 0 < p := by linarith
    have xp : swing e N (π / 2) p < swing e N (π / 2) (π / 2) := monoN p5
    rcases le_or_gt (τN + u) π with h2 | h2
    · have h3 : τN + u < p := by
        by_contra h4
        push Not at h4
        exact absurd low2 (not_lt.2 (cos_le_cos_of_nonneg_of_le_pi hp.le h2 h4))
      have := monoN h3
      linarith
    · have h3 : 2 * π - p < τN + u := by
        by_contra h4
        push Not at h4
        have : cos (τN + u) ≤ cos p := by
          rw [← cos_two_pi_sub (τN + u)]
          exact cos_le_cos_of_nonneg_of_le_pi hp.le (by linarith) (by linarith)
        linarith
      have h4 := monoN h3
      have h5 := swing_vertex_add_pi (e := e) (s := π - p) hN
      have h6 := swing_vertex_add_pi (e := e) (s := -p) hN
      rw [swing_vertex_neg] at h6
      rw [show π + (π - p) = 2 * π - p by ring, show π - p = π + -p by ring, h6] at h5
      linarith
  · -- The start lies behind the vertex
    have q1 : 0 ≤ swing e N (π / 2) (-τN) := by
      have := monoN.monotone (show 0 ≤ -τN by linarith); rwa [swing_zero] at this
    rw [swing_vertex_neg] at q1
    have s2 : π / 2 ≤ s := by
      by_contra h2
      push Not at h2
      have := monoN h2
      linarith
    have p4 : 3 * π / 2 < p := by
      by_contra h2
      push Not at h2
      refine absurd cp (not_lt.2 ?_)
      exact cos_nonpos_of_pi_div_two_le_of_le (by linarith) (by linarith)
    have q2 : -τN < π / 2 := by
      by_contra h2
      push Not at h2
      have h3 := monoN.monotone h2
      have h4 := monoN s1
      rw [swing_vertex_neg] at h3
      linarith
    have j1 := hJ (τN + π / 2) ⟨by linarith, by linarith⟩
    have j2 := hJ (τN + 3 * π / 2) ⟨by linarith, by linarith⟩
    -- The sum of both distances is not positive
    have hr' : ∀ u, rise β a (τN + π + u) = rise (-N) (π / 2) u := fun u => by
      rw [add_assoc, hr, rise_vertex, rise_vertex, sin_neg, add_comm π u, cos_add_pi]; ring
    have sh := shear_sub (e := e) (s := π / 2) he1 hr'
    rw [show τN + π + π / 2 = τN + 3 * π / 2 by ring, show τN + π - π / 2 = τN + π / 2 by ring, sin_neg,
      sin_add_pi] at sh
    have len := lens_nonneg (e := e) (N := -N) he.le (show 0 ≤ π / 2 by positivity)
    have sN : sin τN ≤ 0 := sin_nonpos_of_nonpos_of_neg_pi_le hτ (by linarith)
    have w12 : vel e β a (τN + 3 * π / 2) = vel e β a (τN + π / 2) := by
      refine vel_of_rise ?_
      rw [show τN + 3 * π / 2 = τN + (π / 2 + π) by ring, hr, hr, rise_vertex, rise_vertex, cos_add_pi,
        cos_pi_div_two, neg_zero]
    have r1 : rise' β a (τN + π / 2) = -sin N := by
      rw [rise'_shift hr, rise'_vertex, sin_pi_div_two, mul_one]
    have r2 : rise' β a (τN + 3 * π / 2) = sin N := by
      rw [show τN + 3 * π / 2 = τN + (π / 2 + π) by ring, rise'_shift hr, rise'_vertex, sin_add_pi,
        sin_pi_div_two]; ring
    have s3 : sin (τN + 3 * π / 2) = -sin (τN + π / 2) := by
      rw [show τN + 3 * π / 2 = τN + π / 2 + π by ring, sin_add_pi]
    unfold field at j1 j2
    rw [r1] at j1
    rw [r2, w12, s3] at j2
    have : sin N * (shear e β a (τN + 3 * π / 2) - shear e β a (τN + π / 2)) ≤ 0 := by
      rw [sh]
      have : sin N * (2 * (-sin N * -sin τN) * lens e (-N) (π / 2)) =
          2 * sin N ^ 2 * lens e (-N) (π / 2) * sin τN := by ring
      rw [this]
      exact mul_nonpos_of_nonneg_of_nonpos (by positivity) sN
    linarith

end south

/-! ### The lemma of the two circles -/

section circles

variable {e b β a A τ₁ τ₂ τZ : ℝ}

/-- The algebra of the first case. -/
lemma circles_algebra {S₁ S₂ V J₁ J₁' J₂ J₂' : ℝ} (hS₁ : 0 < S₁) (hS₂ : 0 < S₂) (hV : 0 ≤ V)
    (j1 : 0 < J₁) (j2 : 0 < J₂) (hc : S₂ ≤ S₁) (m1 : 0 ≤ V * J₁ - S₁ * J₁')
    (m2 : 0 ≤ -V * J₂ - S₂ * J₂') : J₁' * J₂ + J₁ * J₂' ≤ 0 := by
  have k : S₁ * S₂ * (J₁' * J₂ + J₁ * J₂') ≤ 0 := by
    have a1 := mul_nonneg (mul_nonneg hS₂.le j2.le) m1
    have a2 := mul_nonneg (mul_nonneg hS₁.le j1.le) m2
    have a3 := mul_nonneg (mul_nonneg (mul_nonneg hV j1.le) j2.le) (sub_nonneg.2 hc)
    have : S₁ * S₂ * (J₁' * J₂ + J₁ * J₂') = -(S₂ * J₂ * (V * J₁ - S₁ * J₁')) -
        S₁ * J₁ * (-V * J₂ - S₂ * J₂') - V * J₁ * J₂ * (S₁ - S₂) := by ring
    rw [this]; linarith
  by_contra hcon
  push Not at hcon
  exact absurd k (not_le.2 (mul_pos (mul_pos hS₁ hS₂) hcon))

/-- The algebra of the second case. -/
lemma circles_algebra' {S₁ S₂ V J₁ J₁' J₂ J₂' g y₁ y₂ D : ℝ} (hS₁ : 0 < S₁) (hS₂ : 0 < S₂) (hV : 0 ≤ V)
    (j1 : 0 < J₁) (j2 : 0 < J₂) (hc : S₁ ≤ S₂) (hD : 0 < D) (g0 : g ≤ 0)
    (r1 : D = S₁ ^ 2 * (1 + y₁ ^ 2)) (r2 : D = S₂ ^ 2 * (1 + y₂ ^ 2))
    (hH : 0 ≤ S₁ * y₁ + S₂ * y₂) (l1 : S₁ * (1 + y₁ ^ 2) * J₁' - g * y₁ * J₁ ≤ V * J₁)
    (l2 : S₂ * (1 + y₂ ^ 2) * J₂' - g * y₂ * J₂ ≤ -V * J₂) : J₁' * J₂ + J₁ * J₂' ≤ 0 := by
  have k1 : D * J₁' ≤ S₁ * (V + g * y₁) * J₁ := by
    have := mul_le_mul_of_nonneg_left l1 hS₁.le
    rw [r1]; linarith
  have k2 : D * J₂' ≤ S₂ * (-V + g * y₂) * J₂ := by
    have := mul_le_mul_of_nonneg_left l2 hS₂.le
    rw [r2]; linarith
  have k : D * (J₁' * J₂ + J₁ * J₂') ≤ 0 := by
    have a1 := mul_le_mul_of_nonneg_right k1 j2.le
    have a2 := mul_le_mul_of_nonneg_right k2 j1.le
    have a3 : 0 ≤ (S₂ - S₁) * V * (J₁ * J₂) :=
      mul_nonneg (mul_nonneg (by linarith) hV) (mul_pos j1 j2).le
    have a4 : 0 ≤ -g * (S₁ * y₁ + S₂ * y₂) * (J₁ * J₂) :=
      mul_nonneg (mul_nonneg (by linarith) hH) (mul_pos j1 j2).le
    have e1 : D * (J₁' * J₂ + J₁ * J₂') = D * J₁' * J₂ + D * J₂' * J₁ := by ring
    have e2 : S₁ * (V + g * y₁) * J₁ * J₂ + S₂ * (-V + g * y₂) * J₂ * J₁ =
        -((S₂ - S₁) * V * (J₁ * J₂)) - -g * (S₁ * y₁ + S₂ * y₂) * (J₁ * J₂) := by ring
    rw [e1]; linarith
  by_contra hcon
  push Not at hcon
  exact absurd k (not_le.2 (mul_pos hD hcon))

/-- **Two circles.** The sum of the curvatures `field' / field` is not positive. -/
theorem two_circles (hb : b ^ 2 = 1 - e) (hb1 : 1 < b) (hb2 : b ≤ 2) (hβ : 0 < cos β)
    (ha : a ∈ Ioo 0 π) (hA : A ∈ Ioo 0 π) (haA : a ≤ A) (h0 : 0 < swing e β A τ₁)
    (h1 : swing e β A τ₁ ≤ π) (hsum : swing e β a τ₂ + swing e β A τ₁ = 2 * π)
    (hr12 : rise β a τ₂ = rise β A τ₁) (hJ : ∀ t ∈ Ioc 0 τ₂, 0 < field e β a t)
    (hZ : swing e β a τZ = π) (hZ' : rise' β a τZ < 0) (hH : rise' β A τ₁ + rise' β a τ₂ < 0) :
    field' e β A τ₁ * field e β a τ₂ + field e β A τ₁ * field' e β a τ₂ ≤ 0 := by
  have he : e < 0 := by nlinarith
  have he1 : e < 1 := by linarith
  have he3 : -3 ≤ e := by nlinarith
  have hpi := pi_pos
  have hS := clairaut_pos hβ ha
  have hSA := clairaut_pos hβ hA
  have mono := strictMono_swing (e := e) (β := β) (α := a) he1 hS
  have monoA := strictMono_swing (e := e) (β := β) (α := A) he1 hSA
  have t1 : 0 < τ₁ := by rw [← monoA.lt_iff_lt, swing_zero]; exact h0
  have tZ : 0 < τZ := by rw [← mono.lt_iff_lt, swing_zero, hZ]; exact hpi
  have tZ2 : τZ ≤ τ₂ := by rw [← mono.le_iff_le, hZ]; linarith
  have t2 : 0 < τ₂ := by linarith
  have J1 : ∀ t ∈ Ioc 0 τ₁, 0 < field e β A t := fun t ht =>
    field_pos_of_swing he hSA ht.1 ((monoA.monotone ht.2).trans h1)
  have j1 := J1 τ₁ ⟨t1, le_rfl⟩
  have j2 := hJ τ₂ ⟨t2, le_rfl⟩
  have hD := rad_of_rise hr12
  have hd := rad_pos (τ := τ₁) hSA
  have e1 := rad_eq (β := β) (α := A) (τ := τ₁)
  have e2 := rad_eq (β := β) (α := a) (τ := τ₂)
  rw [hD] at e2
  -- Both longitudes have the same half
  have x2 : swing e β a τ₂ / 2 = π - swing e β A τ₁ / 2 := by linarith
  have sσ : 0 < sin (swing e β A τ₁ / 2) := sin_pos_of_pos_of_lt_pi (by linarith) (by linarith)
  have hV : 0 ≤ hcot (swing e β A τ₁ / 2) :=
    div_nonneg (cos_nonneg_of_mem_Icc ⟨by linarith, by linarith⟩) (by positivity)
  have hV2 : hcot (swing e β a τ₂ / 2) = -hcot (swing e β A τ₁ / 2) := by
    unfold hcot; rw [x2, cos_pi_sub, sin_pi_sub, neg_div]
  rcases le_or_gt (clairaut β a) (clairaut β A) with hc | hc
  · -- The comparison with the equator
    have q2 : rise' β a τ₂ < 0 := by
      by_contra hcon
      push Not at hcon
      have : clairaut β a ^ 2 ≤ clairaut β A ^ 2 := pow_le_pow_left₀ hS.le hc 2
      nlinarith
    have l1 := lead_nonneg (β := β) (α := A) (τ := τ₁) hb hb1 hb2 hSA t1 (by linarith) J1
      fun t ht hπ => absurd (monoA.monotone ht.2) (not_le.2 (by linarith))
    have l2 := lead_nonneg (β := β) (α := a) (τ := τ₂) hb hb1 hb2 hS t2 (by linarith) hJ
      fun t ht hπ => falls_between he1 hS tZ hZ' q2 hJ
        ⟨by rw [← hZ] at hπ; exact (mono.lt_iff_lt.1 hπ).le, ht.2⟩
    rw [lead_eq h0 (by linarith)] at l1
    rw [lead_eq (by linarith) (by linarith), hV2, x2, sin_pi_sub] at l2
    exact circles_algebra hSA hS hV j1 j2 hc (nonneg_of_mul_nonneg_right l1 (by positivity))
      (nonneg_of_mul_nonneg_right l2 (by positivity))
  · -- The comparison with the sphere
    have hlt : a < A := lt_of_le_of_ne haA fun h => by rw [h] at hc; exact lt_irrefl _ hc
    have hsin : sin A < sin a := by
      unfold clairaut at hc
      exact lt_of_mul_lt_mul_left hc hβ.le
    have south := meet_in_south he he3 hβ ha hA hlt hsin h0 h1 hsum hr12 hJ hZ hZ'
    have l1 := entrance (e := e) (β := β) (α := A) (τ := τ₁) he.le he3 hSA t1 (by linarith)
      fun t ht => (J1 t ⟨ht.1, ht.2.le⟩).le
    have l2 := entrance (e := e) (β := β) (α := a) (τ := τ₂) he.le he3 hS t2 (by linarith)
      fun t ht => (hJ t ⟨ht.1, ht.2.le⟩).le
    have g12 : incl e β a τ₂ = incl e β A τ₁ := by unfold incl; rw [hr12, vel_of_rise hr12]
    have g0 : incl e β A τ₁ ≤ 0 := by
      unfold incl; rw [← hr12]
      exact div_nonpos_of_nonpos_of_nonneg south (vel_pos he1).le
    rw [hV2, g12] at l2
    have r1 := rad_eq_fall (β := β) (α := A) (τ := τ₁) hSA
    have r2 := rad_eq_fall (β := β) (α := a) (τ := τ₂) hS
    rw [hD] at r2
    have f1 : rise' β A τ₁ = -(clairaut β A * fall β A τ₁) := by unfold fall; field_simp
    have f2 : rise' β a τ₂ = -(clairaut β a * fall β a τ₂) := by unfold fall; field_simp
    rw [f1, f2] at hH
    exact circles_algebra' hSA hS hV j1 j2 hc.le hd g0 r1 r2 (by linarith) l1 l2

end circles

end Crossings
