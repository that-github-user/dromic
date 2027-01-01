import Crossings.Vertex

/-!
# Comparison with the equator

The circle around a point `Q` with the radius `s` crosses a geodesic from `Q` with the curvature
`field' / field`. This file shows that `S field' / field` is at most half of the cotangent of half of the
longitude, which is its value on the equator of an ellipsoid whose axis is twice as long as the diameter
of the equator.
-/

open Real Set Filter Topology

namespace Crossings

section identities

variable {e b β α N s τ τN : ℝ}

/-- The Wronskian of the distance between neighboring geodesics and of the rotation is constant. -/
lemma field_identity (he : e < 1) :
    field' e β α τ * rise' β α τ + field e β α τ * incl e β α τ = cos α * cos β := by
  have hv := vel_pos (β := β) (α := α) (τ := τ) he
  have h1 : cos α * cos β = rise β α τ * sin τ + rise' β α τ * cos τ := by
    unfold rise rise'
    linear_combination (-(cos α * cos β)) * sin_sq_add_cos_sq τ
  rw [h1]
  unfold field' field incl
  field_simp
  ring

/-- The function whose sign decides about the comparison. -/
noncomputable def lead (e β α τ : ℝ) : ℝ := field e β α τ * cos (swing e β α τ / 2) -
  2 * clairaut β α * field' e β α τ * sin (swing e β α τ / 2)

lemma vel_vertex_neg : vel e N (π / 2) (-s) = vel e N (π / 2) s :=
  vel_of_rise (by rw [rise_vertex, rise_vertex, cos_neg])

lemma swing_vertex_neg : swing e N (π / 2) (-s) = -swing e N (π / 2) s := by
  have h : ∀ t, clairaut N (π / 2) * vel e N (π / 2) (-t) / rad N (π / 2) (-t) =
      clairaut N (π / 2) * vel e N (π / 2) t / rad N (π / 2) t := fun t => by
    rw [vel_vertex_neg, rad_of_rise (τ := -t) (s := t) (β' := N) (α' := π / 2)
      (by rw [rise_vertex, rise_vertex, cos_neg])]
  have := integral_opposite (fun t => clairaut N (π / 2) * vel e N (π / 2) t / rad N (π / 2) t) s
  simp only [h] at this
  unfold swing; linarith

variable (he : e < 1) (hr : ∀ u, rise β α (τN + u) = rise N (π / 2) u)

include he hr

lemma shear_sub : shear e β α (τN + s) - shear e β α (τN - s) =
    2 * (sin N * sin τN) * lens e N s := by
  have d : ∀ s, HasDerivAt (fun s => shear e β α (τN + s) - shear e β α (τN - s) -
      2 * (sin N * sin τN) * lens e N s) 0 s := by
    intro s
    have a1 := (hasDerivAt_shear (β := β) (α := α) he (τN + s)).comp_const_add τN s
    have a2 := (hasDerivAt_shear (β := β) (α := α) he (τN - s)).comp_const_sub τN s
    refine ((a1.fun_sub a2).fun_sub ((hasDerivAt_lens (N := N) he s).const_mul _)).congr_deriv ?_
    have b1 : rise β α (τN - s) = rise N (π / 2) s := by
      rw [sub_eq_add_neg, hr, rise_vertex, rise_vertex, cos_neg]
    have hv := vel_pos (β := N) (α := π / 2) (τ := s) he
    rw [vel_of_rise (hr s), vel_of_rise b1, hr, b1, rise_vertex, sin_add, sin_sub]
    field_simp
    ring
  have := is_const_of_deriv_eq_zero (fun s => (d s).differentiableAt) (fun s => (d s).deriv) s 0
  simp only [add_zero, sub_zero, sub_self, lens_zero, mul_zero] at this
  linarith

/-- The mean value of the distances on both sides of the vertex. -/
lemma field_sum (hN : 0 < cos N) (hC : 0 < sin N) (hs : 0 < cos s) :
    field e β α (τN + s) + field e β α (τN - s) =
      sin N * sin τN * (2 / incl e N (π / 2) s - fall N (π / 2) s * loss e N s) := by
  have b1 : rise β α (τN - s) = rise N (π / 2) s := by
    rw [sub_eq_add_neg, hr, rise_vertex, rise_vertex, cos_neg]
  have b2 : rise' β α (τN - s) = sin N * sin s := by
    rw [sub_eq_add_neg, rise'_shift hr, rise'_vertex, sin_neg]; ring
  have h1 := shear_sub (s := s) he hr
  have hv := vel_pos (β := N) (α := π / 2) (τ := s) he
  have h2 := sin_sq_add_cos_sq s
  unfold field incl fall loss
  rw [vel_of_rise (hr s), vel_of_rise b1, rise'_shift hr, b2, rise'_vertex, rise_vertex, clairaut_vertex,
    sin_add, sin_sub, tan_eq_sin_div_cos]
  have h3 : shear e β α (τN + s) = shear e β α (τN - s) + 2 * (sin N * sin τN) * lens e N s := by
    linarith
  rw [h3]
  generalize shear e β α (τN - s) = y
  generalize lens e N s = i
  generalize vel e N (π / 2) s = w at *
  field_simp
  linear_combination (2 * w * sin τN) * h2

end identities

lemma cos_eq_hcot {x : ℝ} (h : sin x ≠ 0) : cos x = 2 * sin x * hcot x := by
  unfold hcot; field_simp

section outside

/-- The algebra of the first case. -/
lemma outside_algebra {S t g V ν q J₁ J₁' J₂ J₂' P : ℝ} (ht : 0 < t) (hg : 0 < g)
    (hν : 0 ≤ ν) (hq : 0 < q) (h2 : 0 < g - t * V) (i1 : J₁' * (S * t) + J₁ * g = q)
    (i2 : J₂' * -(S * t) + J₂ * g = q) (ent : S * (1 + t ^ 2) * J₁' + g * t * J₁ ≤ ν * J₁)
    (mg : 0 ≤ V / (g * (g - t * V)) - (ν - g * t) / (g * (g + ν * t)) + P)
    (su : J₂ + J₁ = q * (2 / g - t * P)) : S * J₂' ≤ V * J₂ := by
  have v4 : 0 < g + ν * t := by positivity
  have k1 : q * (1 + t ^ 2) ≤ J₁ * (g + ν * t) := by
    have : 0 ≤ t * (ν * J₁ - (S * (1 + t ^ 2) * J₁' + g * t * J₁)) := mul_nonneg ht.le (by linarith)
    have e : t * (ν * J₁ - (S * (1 + t ^ 2) * J₁' + g * t * J₁)) =
        J₁ * (g + ν * t) - q * (1 + t ^ 2) := by linear_combination (-(1 + t ^ 2)) * i1
    linarith
  have k2 : t * (V / (g * (g - t * V)) - (ν - g * t) / (g * (g + ν * t)) + P) =
      1 / (g - t * V) + (1 + t ^ 2) / (g + ν * t) - (2 / g - t * P) := by
    obtain ⟨A, hA⟩ : ∃ A, A = g - t * V := ⟨_, rfl⟩
    obtain ⟨B, hB⟩ : ∃ B, B = g + ν * t := ⟨_, rfl⟩
    rw [← hA] at h2 ⊢
    rw [← hB] at v4 ⊢
    field_simp
    rw [hA, hB]; ring
  have k3 : q * ((1 + t ^ 2) / (g + ν * t)) ≤ J₁ := by
    rw [mul_div_assoc', div_le_iff₀ v4]; linarith
  have k4 : J₂ ≤ q * (1 / (g - t * V)) := by
    have h3 := mul_nonneg ht.le mg
    rw [k2] at h3
    have := mul_nonneg hq.le h3
    rw [mul_sub, mul_add] at this
    linarith
  have k5 : J₂ * (g - t * V) ≤ q := by
    rw [mul_div_assoc', mul_one, le_div_iff₀ h2] at k4; exact k4
  have k6 : 0 ≤ t * (V * J₂ - S * J₂') := by
    have : t * (V * J₂ - S * J₂') = q - J₂ * (g - t * V) := by linear_combination i2
    rw [this]; linarith
  linarith [nonneg_of_mul_nonneg_right k6 ht]

variable {e b β α N s τ τN : ℝ}

/-- The comparison with the sphere of twice the size, in other quantities. -/
lemma entrance (he : e ≤ 0) (he3 : -3 ≤ e) (hS : 0 < clairaut β α) (h0 : 0 < τ)
    (h : swing e β α τ < 2 * π) (hJ : ∀ t ∈ Ioo 0 τ, 0 ≤ field e β α t) :
    clairaut β α * (1 + fall β α τ ^ 2) * field' e β α τ - incl e β α τ * fall β α τ * field e β α τ ≤
      hcot (swing e β α τ / 2) * field e β α τ := by
  have he1 : e < 1 := by linarith
  have mono := strictMono_swing (e := e) (β := β) (α := α) he1 hS
  have x0 : 0 < swing e β α τ := by have := mono h0; rwa [swing_zero] at this
  have sθ : 0 < sin (swing e β α τ / 2) := sin_pos_of_pos_of_lt_pi (by linarith) (by linarith)
  have ent := wron_half_nonneg (e := e) (β := β) (α := α) he he3 hS h0.le h.le hJ
  have r1 := rad_pos (τ := τ) hS
  have hv := vel_pos (β := β) (α := α) (τ := τ) he1
  unfold wron at ent
  have ent' := ((div_nonneg_iff.1 ent).resolve_right fun h => absurd h.2 (not_le.2 (sqrt_pos.2 r1))).1
  rw [show 1 / 2 * (swing e β α τ - 0) = swing e β α τ / 2 by ring, rad_eq_fall hS] at ent'
  have e1 : (clairaut β α ^ 2 * (1 + fall β α τ ^ 2) * field' e β α τ +
      rise β α τ * rise' β α τ * field e β α τ / vel e β α τ) / clairaut β α =
      clairaut β α * (1 + fall β α τ ^ 2) * field' e β α τ -
        incl e β α τ * fall β α τ * field e β α τ := by
    unfold incl
    have : rise' β α τ = -(clairaut β α * fall β α τ) := by unfold fall; field_simp
    rw [this]
    field_simp
    ring
  rw [e1] at ent'
  unfold hcot
  rw [div_mul_eq_mul_div, le_div_iff₀ (by positivity)]
  linarith

/-- **Behind the vertex, first case.** The start lies farther from the pole than the end. -/
lemma lead_nonneg_of_outside (hb : b ^ 2 = 1 - e) (hb1 : 1 < b) (hb2 : b ≤ 2)
    (hS : 0 < clairaut β α) (hk : clairaut N (π / 2) = clairaut β α) (hN : 0 < cos N) (hC : 0 < sin N)
    (hr : ∀ u, rise β α (τN + u) = rise N (π / 2) u) (hq : cos α * cos β = sin N * sin τN)
    (h0 : 0 < s) (h1 : s < π / 2) (hsN : s < τN) (hcap : (b + 1) ^ 2 * rad β α (τN + s) ≤ 1)
    (hent : swing e β α (τN - s) ≤ π) (hJ : ∀ t ∈ Ioc 0 (τN + s), 0 < field e β α t) :
    0 ≤ lead e β α (τN + s) := by
  have he : e < 0 := by nlinarith
  have he1 : e < 1 := by linarith
  have he3 : -3 ≤ e := by nlinarith
  have hpi := pi_pos
  have mono := strictMono_swing (e := e) (β := β) (α := α) he1 hS
  have hcap' : (b + 1) ^ 2 * rad N (π / 2) s ≤ 1 := by rwa [← rad_of_rise (hr s)]
  have cs : 0 < cos s := cos_pos_of_mem_Ioo ⟨by linarith, h1⟩
  have ss : 0 < sin s := sin_pos_of_pos_of_lt_pi h0 (by linarith)
  have b1 : rise β α (τN - s) = rise N (π / 2) s := by
    rw [sub_eq_add_neg, hr, rise_vertex, rise_vertex, cos_neg]
  have b2 : rise' β α (τN - s) = sin N * sin s := by
    rw [sub_eq_add_neg, rise'_shift hr, rise'_vertex, sin_neg]; ring
  have b3 : rise' β α (τN + s) = -(sin N * sin s) := by rw [rise'_shift hr, rise'_vertex]
  -- The longitudes
  have x1 := swing_shift (e := e) hS hk hr s
  have x2 := swing_shift (e := e) hS hk hr (-s)
  rw [← sub_eq_add_neg, swing_vertex_neg] at x2
  have θ0 : 0 < swing e β α (τN - s) := by
    have := mono (show 0 < τN - s by linarith)
    rwa [swing_zero] at this
  have x3 : swing e β α (τN + s) / 2 = swing e β α (τN - s) / 2 + swing e N (π / 2) s := by linarith
  -- The constant of the Wronskian is positive
  have q0 : 0 < sin N * sin τN := by
    have i1 := field_identity (e := e) (β := β) (α := α) (τ := τN) he1
    have i2 : rise' β α τN = 0 := by
      have := rise'_shift hr 0
      rwa [add_zero, rise'_vertex, sin_zero, mul_zero, neg_zero] at this
    have i3 : 0 < incl e β α τN := by
      have := hr 0
      rw [add_zero, rise_vertex, cos_zero, mul_one] at this
      exact div_pos (by rw [this]; exact hC) (vel_pos he1)
    rw [i2, mul_zero, zero_add, hq] at i1
    rw [← i1]
    exact mul_pos (hJ τN ⟨by linarith, by linarith⟩) i3
  have t1 : 0 < fall N (π / 2) s := by
    unfold fall; rw [rise'_vertex, neg_neg]; exact div_pos (mul_pos hC ss) (by rw [hk]; exact hS)
  have f1 : sin N * sin s = clairaut β α * fall N (π / 2) s := by
    unfold fall; rw [rise'_vertex, hk]; field_simp
  have in1 : incl e β α (τN - s) = incl e N (π / 2) s := by unfold incl; rw [b1, vel_of_rise b1]
  have in2 : incl e β α (τN + s) = incl e N (π / 2) s := by unfold incl; rw [hr, vel_of_rise (hr s)]
  have fa1 : fall β α (τN - s) = -fall N (π / 2) s := by
    unfold fall; rw [b2, rise'_vertex, hk]; ring
  have i1 := field_identity (e := e) (β := β) (α := α) (τ := τN - s) he1
  have i2 := field_identity (e := e) (β := β) (α := α) (τ := τN + s) he1
  rw [in1, b2, f1, hq] at i1
  rw [in2, b3, f1, hq] at i2
  have ent := entrance (e := e) (β := β) (α := α) (τ := τN - s) he.le he3 hS (by linarith)
    (by linarith) fun t ht => (hJ t ⟨ht.1, by linarith [ht.2]⟩).le
  rw [in1, fa1] at ent
  obtain ⟨_, g0, _, _⟩ := cap_bounds hb hb1 hb2 hN hC h0.le h1 hcap'
  obtain ⟨s1, v2, _⟩ := cap_bounds' (θ := swing e β α (τN - s) / 2) hb hb1 hb2 hN hC h0.le h1 hcap'
    (by linarith) (by linarith)
  have mg := margin_nonneg (θ := swing e β α (τN - s) / 2) hb hb1 hb2 hN hC h0.le h1 hcap'
    (by linarith) (by linarith)
  have hν : 0 ≤ hcot (swing e β α (τN - s) / 2) :=
    div_nonneg (cos_nonneg_of_mem_Icc ⟨by linarith, by linarith⟩)
      (mul_nonneg two_pos.le (sin_nonneg_of_nonneg_of_le_pi (by linarith) (by linarith)))
  have key := outside_algebra t1 g0 hν q0 v2 i1 i2 (by linarith) mg
    (field_sum (e := e) (β := β) (α := α) he1 hr hN hC cs)
  unfold lead
  rw [x3]
  rw [cos_eq_hcot s1.ne', show field e β α (τN + s) * (2 * sin (swing e β α (τN - s) / 2 +
      swing e N (π / 2) s) * hcot (swing e β α (τN - s) / 2 + swing e N (π / 2) s)) -
    2 * clairaut β α * field' e β α (τN + s) * sin (swing e β α (τN - s) / 2 + swing e N (π / 2) s) =
    2 * sin (swing e β α (τN - s) / 2 + swing e N (π / 2) s) *
      (hcot (swing e β α (τN - s) / 2 + swing e N (π / 2) s) * field e β α (τN + s) -
        clairaut β α * field' e β α (τN + s)) by ring]
  exact mul_nonneg (by positivity) (sub_nonneg.2 key)

end outside

/-! ### The reflection in the plane of the equator -/

section reflection

variable {e β α τ : ℝ}

lemma rise_reflect : rise (-β) (π - α) τ = -rise β α τ := by
  unfold rise; rw [sin_neg, cos_neg, cos_pi_sub]; ring

lemma rise'_reflect : rise' (-β) (π - α) τ = -rise' β α τ := by
  unfold rise'; rw [sin_neg, cos_neg, cos_pi_sub]; ring

lemma clairaut_reflect : clairaut (-β) (π - α) = clairaut β α := by
  unfold clairaut; rw [cos_neg, sin_pi_sub]

lemma vel_reflect : vel e (-β) (π - α) τ = vel e β α τ := by unfold vel; rw [rise_reflect, neg_sq]

lemma rad_reflect : rad (-β) (π - α) τ = rad β α τ := by unfold rad; rw [rise_reflect, neg_sq]

lemma gath_reflect : gath e (-β) (π - α) τ = gath e β α τ := by
  unfold gath; rw [rad_reflect, vel_reflect]

lemma swing_reflect : swing e (-β) (π - α) τ = swing e β α τ := by
  unfold swing; simp only [clairaut_reflect, vel_reflect, rad_reflect]

lemma reach_reflect : reach e (-β) (π - α) τ = reach e β α τ := by
  unfold reach; simp only [vel_reflect]

lemma shear_reflect : shear e (-β) (π - α) τ = -shear e β α τ := by
  unfold shear
  simp only [rise_reflect, vel_reflect]
  rw [← mul_neg, ← intervalIntegral.integral_neg]
  congr 2; ext t; ring

lemma field_reflect : field e (-β) (π - α) τ = field e β α τ := by
  unfold field; rw [vel_reflect, rise'_reflect, shear_reflect]; ring

lemma field'_reflect : field' e (-β) (π - α) τ = field' e β α τ := by
  unfold field'; rw [vel_reflect, rise_reflect, shear_reflect]; ring

lemma fall_reflect : fall (-β) (π - α) τ = -fall β α τ := by
  unfold fall; rw [rise'_reflect, clairaut_reflect]; ring

lemma lead_reflect : lead e (-β) (π - α) τ = lead e β α τ := by
  unfold lead; rw [field_reflect, field'_reflect, swing_reflect, clairaut_reflect]

end reflection

/-! ### The comparison with the equator -/

section bound

variable {e b β α τ : ℝ}

/-- The northern vertex behind which a point of the northern hemisphere lies. -/
lemma exists_vertex_before (hS : 0 < clairaut β α) (hz : 0 < rise β α τ) (ht : rise' β α τ < 0) :
    ∃ N τN s : ℝ, τ = τN + s ∧ 0 < s ∧ s < π / 2 ∧ clairaut N (π / 2) = clairaut β α ∧ 0 < cos N ∧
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
    nlinarith [sq_nonneg (rise' β α τ)]
  set y := -rise' β α τ / sin N with hy
  have y0 : 0 < y := div_pos (by linarith) hC
  have y1 : y < 1 := by
    rw [hy, div_lt_one hC]
    exact lt_of_pow_lt_pow_left₀ 2 hC.le (by rw [h2, neg_sq]; nlinarith)
  have hs : sin (arcsin y) = y := sin_arcsin (by linarith) y1.le
  have hc : cos (arcsin y) = rise β α τ / sin N := by
    rw [cos_arcsin, show 1 - y ^ 2 = (rise β α τ / sin N) ^ 2 by
      rw [hy]; field_simp; rw [h2]; ring, sqrt_sq (by positivity)]
  have hr : ∀ u, rise β α (τ - arcsin y + u) = rise N (π / 2) u := fun u => by
    rw [show τ - arcsin y + u = τ + (u - arcsin y) by ring, rise_add, rise_vertex, cos_sub, sin_sub, hs, hc,
      hy]
    field_simp
    linear_combination (-(cos u)) * h2
  refine ⟨N, τ - arcsin y, arcsin y, by ring, arcsin_pos.2 y0, arcsin_lt_pi_div_two.2 y1, k1, k2, hC, hr, ?_⟩
  have h3 := rise'_shift hr (-(τ - arcsin y))
  rw [add_neg_cancel, rise'_vertex, sin_neg] at h3
  have h4 : rise' β α 0 = cos α * cos β := by unfold rise'; simp
  rw [← h4, h3]; ring

lemma lead_eq (h0 : 0 < swing e β α τ) (h : swing e β α τ < 2 * π) :
    lead e β α τ = 2 * sin (swing e β α τ / 2) *
      (hcot (swing e β α τ / 2) * field e β α τ - clairaut β α * field' e β α τ) := by
  have : 0 < sin (swing e β α τ / 2) := sin_pos_of_pos_of_lt_pi (by linarith) (by linarith)
  unfold lead
  rw [cos_eq_hcot this.ne']; ring

/-- The bound follows from the comparison with the sphere, if the geodesic is steep enough. -/
lemma lead_nonneg_of_steep (he : e ≤ 0) (he3 : -3 ≤ e) (hS : 0 < clairaut β α) (h0 : 0 < τ)
    (h : swing e β α τ < 2 * π) (hJ : ∀ t ∈ Ioo 0 τ, 0 ≤ field e β α t) (hJ' : 0 ≤ field e β α τ)
    (hs : incl e β α τ * fall β α τ ≤ hcot (swing e β α τ / 2) * fall β α τ ^ 2) :
    0 ≤ lead e β α τ := by
  have he1 : e < 1 := by linarith
  have x0 : 0 < swing e β α τ := by
    have := strictMono_swing (e := e) (β := β) (α := α) he1 hS h0; rwa [swing_zero] at this
  rw [lead_eq x0 h]
  have h1 := entrance he he3 hS h0 h hJ
  have h2 : 0 ≤ (1 + fall β α τ ^ 2) * (hcot (swing e β α τ / 2) * field e β α τ -
      clairaut β α * field' e β α τ) := by
    have := mul_nonneg hJ' (sub_nonneg.2 hs)
    nlinarith
  have h3 := nonneg_of_mul_nonneg_right h2 (by positivity)
  exact mul_nonneg (mul_nonneg two_pos.le (sin_nonneg_of_nonneg_of_le_pi (by linarith)
    (by linarith))) h3

/-- **Behind the vertex, both cases.** -/
lemma behind_vertex (hb : b ^ 2 = 1 - e) (hb1 : 1 < b) (hb2 : b ≤ 2) (hS : 0 < clairaut β α)
    (h0 : 0 < τ) (hz : 0 < rise β α τ) (ht : rise' β α τ < 0) (hcap : (b + 1) ^ 2 * rad β α τ ≤ 1)
    (hent : ∀ t ∈ Ioo 0 τ, 0 < rise' β α t → swing e β α t ≤ π)
    (hJ : ∀ t ∈ Ioc 0 τ, 0 < field e β α t) :
    0 ≤ lead e β α τ ∨ 1 / 4 ≤ gath e β α τ + fall β α τ ^ 2 * hcot (swing e β α τ / 2) ^ 2 := by
  have he : e < 0 := by nlinarith
  have he1 : e < 1 := by linarith
  have hpi := pi_pos
  have mono := strictMono_swing (e := e) (β := β) (α := α) he1 hS
  obtain ⟨N, τN, s, rfl, s0, s1, hk, hN, hC, hr, hq⟩ := exists_vertex_before hS hz ht
  have hSN : 0 < clairaut N (π / 2) := by rw [hk]; exact hS
  have monoN := strictMono_swing (e := e) (β := N) (α := π / 2) he1 hSN
  have ss : 0 < sin s := sin_pos_of_pos_of_lt_pi s0 (by linarith)
  rcases lt_or_ge s τN with hsN | hsN
  · left
    refine lead_nonneg_of_outside hb hb1 hb2 hS hk hN hC hr hq s0 s1 hsN hcap
      (hent _ ⟨by linarith, by linarith⟩ ?_) hJ
    rw [sub_eq_add_neg, rise'_shift hr, rise'_vertex, sin_neg]
    nlinarith [mul_pos hC ss]
  · right
    have hcap' : (b + 1) ^ 2 * rad N (π / 2) s ≤ 1 := by rwa [← rad_of_rise (hr s)]
    obtain ⟨_, g0, t0, _, x0, x1, _, _, x5⟩ := cap_bounds hb hb1 hb2 hN hC s0.le s1 hcap'
    have y1 := swing_shift (e := e) hS hk hr s
    have y2 := swing_shift (e := e) hS hk hr (-τN)
    rw [add_neg_cancel, swing_zero, swing_vertex_neg] at y2
    have y3 := monoN.monotone hsN
    have y4 : 0 < swing e β α (τN + s) := by have := mono h0; rwa [swing_zero] at this
    have y5 : swing e β α (τN + s) / 2 ≤ swing e N (π / 2) s := by linarith
    have x2 : 0 < swing e N (π / 2) s := by linarith
    have fa : fall β α (τN + s) = fall N (π / 2) s := by
      unfold fall; rw [rise'_shift hr, hk]
    have ex : excess e β α (τN + s) = excess e N (π / 2) s := by
      unfold excess; rw [rad_of_rise (hr s), hr]
    have c1 : cos (swing e N (π / 2) s) ≤ cos (swing e β α (τN + s) / 2) :=
      cos_le_cos_of_nonneg_of_le_pi (by linarith) (by linarith) y5
    have c2 : sin (swing e β α (τN + s) / 2) ≤ sin (swing e N (π / 2) s) :=
      sin_le_sin_of_le_of_le_pi_div_two (by linarith) (by linarith) y5
    have c3 : 0 < sin (swing e β α (τN + s) / 2) := sin_pos_of_pos_of_lt_pi (by linarith) (by linarith)
    have c4 : 0 < cos (swing e N (π / 2) s) := cos_pos_of_mem_Ioo ⟨by linarith, x1⟩
    have m1 := excess_le hb hb1.le hb2 hS hcap
    have k1 : (1 - excess e β α (τN + s)) / 2 ≤
        fall β α (τN + s) * hcot (swing e β α (τN + s) / 2) := by
      rw [fa, ex] at *
      unfold hcot
      rw [mul_div_assoc', div_le_div_iff₀ two_pos (by positivity)]
      have := mul_le_mul_of_nonneg_left c2 (show 0 ≤ 1 - excess e N (π / 2) s by linarith)
      have := mul_le_mul_of_nonneg_left c1 t0
      linarith
    have k2 := le_gath_add hb hb1.le hb2 hS hcap
    have k3 := pow_le_pow_left₀ (show 0 ≤ (1 - excess e β α (τN + s)) / 2 by linarith) k1 2
    rw [mul_pow] at k3
    have k4 : ((1 - excess e β α (τN + s)) / 2) ^ 2 = (1 - excess e β α (τN + s)) ^ 2 / 4 := by ring
    linarith

lemma hasDerivAt_lead (he : e < 1) (hS : 0 < clairaut β α) (τ : ℝ) : HasDerivAt (lead e β α)
    (pace e β α τ * (clairaut β α * fall β α τ ^ 2 * field' e β α τ * cos (swing e β α τ / 2) +
      2 * field e β α τ * sin (swing e β α τ / 2) * (gath e β α τ - 1 / 4))) τ := by
  have hv := vel_pos (β := β) (α := α) (τ := τ) he
  have hd := rad_pos (τ := τ) hS
  have a1 := (hasDerivAt_swing_arc (e := e) hS τ).div_const 2
  refine (((hasDerivAt_field he τ).fun_mul a1.cos).fun_sub
    (((hasDerivAt_field' he τ).const_mul (2 * clairaut β α)).fun_mul a1.sin)).congr_deriv ?_
  have h1 := rad_eq_fall (τ := τ) hS
  unfold pace gath
  generalize fall β α τ = t at *
  generalize rad β α τ = D at *
  generalize vel e β α τ = w at *
  generalize clairaut β α = S at *
  generalize cos (swing e β α τ / 2) = c at *
  generalize sin (swing e β α τ / 2) = k at *
  field_simp
  linear_combination (8 * w ^ 4 * field' e β α τ * c) * h1

/-- Below zero the function `lead` cannot fall, if the curvature or the slope is large enough. -/
lemma lead_rate (hv : e < 1) (hS : 0 < clairaut β α) (h0 : 0 < swing e β α τ)
    (h : swing e β α τ < 2 * π) (hJ : 0 ≤ field e β α τ)
    (hk : 1 / 4 ≤ gath e β α τ + fall β α τ ^ 2 * hcot (swing e β α τ / 2) ^ 2) :
    pace e β α τ * (-(fall β α τ ^ 2 * hcot (swing e β α τ / 2)) * lead e β α τ) ≤
      pace e β α τ * (clairaut β α * fall β α τ ^ 2 * field' e β α τ * cos (swing e β α τ / 2) +
        2 * field e β α τ * sin (swing e β α τ / 2) * (gath e β α τ - 1 / 4)) := by
  have hσ : 0 < sin (swing e β α τ / 2) := sin_pos_of_pos_of_lt_pi (by linarith) (by linarith)
  refine mul_le_mul_of_nonneg_left ?_ (pace_pos hv hS).le
  rw [lead_eq h0 h, cos_eq_hcot hσ.ne']
  have := mul_nonneg (mul_nonneg hJ hσ.le) (sub_nonneg.2 hk)
  nlinarith

/-- **Comparison with the equator.** As long as there is no conjugate point, the function `lead` is not
negative, if the geodesic descends from the place on at which the longitude has changed by `π`. -/
theorem lead_nonneg (hb : b ^ 2 = 1 - e) (hb1 : 1 < b) (hb2 : b ≤ 2) (hS : 0 < clairaut β α)
    (h0 : 0 < τ) (h : swing e β α τ < 2 * π) (hJ : ∀ t ∈ Ioc 0 τ, 0 < field e β α t)
    (hd : ∀ t ∈ Ioc 0 τ, π < swing e β α t → rise' β α t < 0) : 0 ≤ lead e β α τ := by
  have he : e < 0 := by nlinarith
  have he1 : e < 1 := by linarith
  have he3 : -3 ≤ e := by nlinarith
  have hpi := pi_pos
  have mono := strictMono_swing (e := e) (β := β) (α := α) he1 hS
  have x0 : ∀ t, 0 < t → 0 < swing e β α t := fun t ht => by
    have := mono ht; rwa [swing_zero] at this
  -- A bound for the coefficient
  set σ := min (sin (swing e β α τ / 2)) 1 with hσ
  have σ0 : 0 < σ := lt_min (sin_pos_of_pos_of_lt_pi (by linarith [x0 τ h0]) (by linarith)) one_pos
  set M := b / clairaut β α * (1 / clairaut β α ^ 2 * (1 / (2 * σ))) with hM
  have M0 : 0 ≤ M := by positivity
  refine nonneg_of_barrier (M := M) h0.le (fun t _ => (hasDerivAt_lead he1 hS t).continuousAt.continuousWithinAt)
    (fun t _ => hasDerivAt_lead he1 hS t) (by simp [lead, field_zero]) fun t ht hneg => ?_
  have t0 := x0 t ht.1
  have t2 : swing e β α t < 2 * π := (mono ht.2).trans h
  have Jt : ∀ u ∈ Ioc 0 t, 0 < field e β α u := fun u hu => hJ u ⟨hu.1, hu.2.trans ht.2.le⟩
  have sσ : 0 < sin (swing e β α t / 2) := sin_pos_of_pos_of_lt_pi (by linarith) (by linarith)
  -- The geodesic is not steep there
  have flat : hcot (swing e β α t / 2) * fall β α t ^ 2 < incl e β α t * fall β α t := by
    by_contra hcon
    exact absurd (lead_nonneg_of_steep he.le he3 hS ht.1 t2 (fun u hu => (Jt u ⟨hu.1, hu.2.le⟩).le)
      (Jt t ⟨ht.1, le_rfl⟩).le (not_lt.1 hcon)) (not_le.2 hneg)
  have key : 1 / 4 ≤ gath e β α t + fall β α t ^ 2 * hcot (swing e β α t / 2) ^ 2 := by
    rcases le_or_gt 1 ((b + 1) ^ 2 * rad β α t) with hbelt | hcap
    · have := le_gath hb hb1.le hb2 hS hbelt
      nlinarith [mul_nonneg (sq_nonneg (fall β α t)) (sq_nonneg (hcot (swing e β α t / 2)))]
    have hv := vel_pos (β := β) (α := α) (τ := t) he1
    rcases lt_trichotomy (rise β α t) 0 with hz | hz | hz
    · -- the southern hemisphere
      rcases le_or_gt (swing e β α t) π with hπ | hπ
      · have hV : 0 ≤ hcot (swing e β α t / 2) :=
          div_nonneg (cos_nonneg_of_mem_Icc ⟨by linarith, by linarith⟩) (by positivity)
        have g0 : incl e β α t < 0 := div_neg_of_neg_of_pos hz hv
        have t1 : fall β α t < 0 := by
          by_contra hcon
          push Not at hcon
          have := mul_nonneg hV (sq_nonneg (fall β α t))
          have := mul_nonneg (neg_nonneg.2 g0.le) hcon
          linarith
        have r1 : 0 < rise' β α t := by
          unfold fall at t1
          rw [div_neg_iff] at t1
          rcases t1 with ⟨_, h2⟩ | ⟨h2, _⟩
          · linarith
          · linarith
        have := behind_vertex (β := -β) (α := π - α) (τ := t) hb hb1 hb2 (by rwa [clairaut_reflect]) ht.1
          (by rw [rise_reflect]; linarith) (by rw [rise'_reflect]; linarith)
          (by rw [rad_reflect]; exact hcap.le) (fun u hu _ => by
            rw [swing_reflect]; exact (mono hu.2).le.trans hπ)
          (fun u hu => by rw [field_reflect]; exact Jt u hu)
        rw [lead_reflect, gath_reflect, fall_reflect, swing_reflect, neg_sq] at this
        exact this.resolve_left (not_le.2 hneg)
      · have r1 := hd t ⟨ht.1, ht.2.le⟩ hπ
        have t1 : 0 < fall β α t := div_pos (by linarith) hS
        have g0 : incl e β α t < 0 := div_neg_of_neg_of_pos hz hv
        have k1 : hcot (swing e β α t / 2) * fall β α t < incl e β α t := by
          by_contra hcon
          push Not at hcon
          have := mul_le_mul_of_nonneg_right hcon t1.le
          nlinarith
        have k2 := le_stiff (τ := t) he.le he3 hS
        have k3 : stiff e β α t = gath e β α t + incl e β α t ^ 2 := rfl
        have k4 : incl e β α t ^ 2 ≤ fall β α t ^ 2 * hcot (swing e β α t / 2) ^ 2 := by nlinarith
        linarith
    · have := rise_sq_cap hb hb1.le hb2 hS hcap.le
      rw [hz] at this
      norm_num at this
    · -- the northern hemisphere
      have g0 : 0 < incl e β α t := div_pos hz hv
      have r1 : rise' β α t < 0 := by
        rcases le_or_gt (swing e β α t) π with hπ | hπ
        · have hV : 0 ≤ hcot (swing e β α t / 2) :=
            div_nonneg (cos_nonneg_of_mem_Icc ⟨by linarith, by linarith⟩) (by positivity)
          by_contra hcon
          push Not at hcon
          have t1 : fall β α t ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by linarith) hS.le
          have := mul_nonneg hV (sq_nonneg (fall β α t))
          have := mul_nonneg g0.le (neg_nonneg.2 t1)
          linarith
        · exact hd t ⟨ht.1, ht.2.le⟩ hπ
      exact (behind_vertex hb hb1 hb2 hS ht.1 hz r1 hcap.le (fun u hu hu' => by
        by_contra hcon
        exact absurd (hd u ⟨hu.1, hu.2.le.trans ht.2.le⟩ (not_le.1 hcon)) (not_lt.2 hu'.le)) Jt).resolve_left
          (not_le.2 hneg)
  refine le_trans ?_ (lead_rate he1 hS t0 t2 (Jt t ⟨ht.1, le_rfl⟩).le key)
  rw [← mul_assoc]
  refine mul_le_mul_of_nonpos_right ?_ hneg.le
  -- The bound for the coefficient
  have hd0 := rad_pos (τ := t) hS
  have p1 : pace e β α t ≤ b / clairaut β α := by
    unfold pace
    rw [div_le_div_iff₀ hd0 hS]
    have a1 := vel_le (β := β) (α := α) he.le (by linarith) hb t
    have a2 := sq_le_rad (β := β) (α := α) (τ := t)
    have a3 := vel_pos (β := β) (α := α) (τ := t) he1
    calc clairaut β α * vel e β α t * clairaut β α = vel e β α t * clairaut β α ^ 2 := by ring
      _ ≤ b * rad β α t := mul_le_mul a1 a2 (by positivity) (by linarith)
  have p2 : fall β α t ^ 2 ≤ 1 / clairaut β α ^ 2 := by
    rw [le_div_iff₀ (by positivity)]
    have := rad_eq_fall (β := β) (α := α) (τ := t) hS
    have := rad_le_one (β := β) (α := α) (τ := t)
    nlinarith
  have p3 : -hcot (swing e β α t / 2) ≤ 1 / (2 * σ) := by
    rcases le_or_gt (swing e β α t) π with hπ | hπ
    · have hV : 0 ≤ hcot (swing e β α t / 2) :=
        div_nonneg (cos_nonneg_of_mem_Icc ⟨by linarith, by linarith⟩) (by positivity)
      have : 0 ≤ 1 / (2 * σ) := by positivity
      linarith
    · have s1 : σ ≤ sin (swing e β α t / 2) := by
        refine (min_le_left _ _).trans ?_
        rw [← sin_pi_sub, ← sin_pi_sub (swing e β α t / 2)]
        have := mono ht.2
        exact sin_le_sin_of_le_of_le_pi_div_two (by linarith) (by linarith) (by linarith)
      unfold hcot
      rw [← neg_div, div_le_div_iff₀ (by positivity) (by positivity)]
      have := neg_one_le_cos (swing e β α t / 2)
      nlinarith
  have p4 := pace_pos (e := e) (β := β) (α := α) (τ := t) he1 hS
  rcases le_total 0 (hcot (swing e β α t / 2)) with hV | hV
  · refine le_trans ?_ M0
    have := mul_nonneg p4.le (mul_nonneg (sq_nonneg (fall β α t)) hV)
    linarith
  · rw [hM, ← mul_neg]
    exact mul_le_mul p1 (mul_le_mul p2 p3 (by linarith) (by positivity))
      (mul_nonneg (sq_nonneg _) (by linarith)) (by positivity)

end bound

end Crossings
