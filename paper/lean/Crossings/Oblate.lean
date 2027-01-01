import Crossings.Prolate
import Crossings.SmallAngles

/-!
# Shortest paths on oblate ellipsoids

On an oblate ellipsoid a segment of a geodesic is a shortest path between its ends if and only if it covers
at most half a revolution. The length up to the cut point is therefore half a revolution, for every geodesic
and in both directions.
-/

open Real Set Filter Topology

namespace Crossings

variable {f : ℝ} {g : Geodesic} {u v : ℝ}

/-! ### Half a revolution is a shortest path -/

section short

lemma turn_le_pi_of_nonneg {e S C : ℝ} (he : 0 ≤ e) (hS : 0 ≤ S) : turn e S C ≤ π := by
  have := mul_nonneg (mul_nonneg he hS) (Pair.lag_nonneg (e := e) C)
  unfold turn; linarith

/-- The longitude over a vertex is at most the one of a pass if the mean of the latitudes is on this side. -/
lemma over_le_turn {e S a c : ℝ} (he : e < 1) (h0 : 0 < S) (h1 : S < 1) (ha : a ∈ Icc (-(π / 2)) (π / 2))
    (hc : c ∈ Icc (-(π / 2)) (π / 2)) (hac : 0 ≤ a + c) : over e S a c ≤ turn e S (northOf S) := by
  have hcirc := northOf_sq h0.le h1.le
  have h2 : arcOf S (-c) ≤ arcOf S a := by
    unfold arcOf
    refine arcsin_le_arcsin (div_le_div_of_nonneg_right ?_ (northOf_pos h0.le h1).le)
    exact sin_le_sin_of_le_of_le_pi_div_two (by linarith [hc.2]) ha.2 (by linarith)
  have h3 := (strictMono_lon he hcirc h0).monotone h2
  have h4 : arcOf S (-c) = -arcOf S c := by unfold arcOf; rw [sin_neg, neg_div, arcsin_neg]
  rw [h4, lon_neg hcirc h0.le] at h3
  unfold over; linarith

/-- **At most half a revolution** is a shortest path on an oblate ellipsoid. -/
theorem isShortest_of_half (h₀ : 0 ≤ f) (hf : f < 1) (g : Geodesic) (h : |v - u| ≤ π) :
    IsShortest f g u v := by
  have he := ecc_lt_one hf
  have he0 := ecc_nonneg h₀ hf
  have key : ∀ {u v : ℝ}, u ≤ v → v ≤ u + π → IsShortest f g u v := by
    intro u v huv hvu l hl
    rw [abs_of_nonneg (sub_nonneg.2 ((strictMono_length hf g).monotone huv))]
    rcases g.S_nonneg.eq_or_lt with hS | hS
    · -- A meridian
      obtain ⟨k, a, rfl, ha⟩ := exists_half_turn u
      obtain ⟨c, rfl⟩ : ∃ c, v = k * π + c := ⟨v - k * π, by ring⟩
      have ha' : a ∈ Icc (-(π / 2)) (π / 2) := ⟨ha.1, ha.2.le⟩
      rcases le_total c (π / 2) with hc | hc
      · exact (le_abs_self _).trans (meridian_direct hf hS.symm k ha' ⟨by linarith [ha.1], hc⟩ hl)
      · obtain ⟨d, rfl⟩ : ∃ d, c = π - d := ⟨π - c, by ring⟩
        have hd : d ∈ Icc (-(π / 2)) (π / 2) := ⟨by linarith [ha.2], by linarith⟩
        refine meridian_over hf hS.symm k ha' hd (by linarith) (fun S h1 h2 _ => ?_) hl
        exact (over_le_turn he h1 (h2.trans_le (cos_le_one a)) ha' hd (by linarith)).trans
          (turn_le_pi_of_nonneg he0 h1.le)
    · have hlon : lon (ecc f) g.S g.C v - lon (ecc f) g.S g.C u ≤ turn (ecc f) g.S g.C := by
        have h1 := (strictMono_lon he g.circle hS).monotone hvu
        have h2 := lon_shift (e := ecc f) g.circle hS.le 1 u
        rw [← turn_eq g.circle hS he] at h2
        push_cast at h2
        rw [one_mul, one_mul, add_comm π u] at h2
        linarith
      have hπ := hlon.trans (turn_le_pi_of_nonneg he0 hS.le)
      rcases g.C_nonneg.eq_or_lt with hC | hC
      · -- The equator
        refine shortest_on_equator hf g hC.symm huv hπ (fun S h1 h2 => hlon.trans ?_) hl
        have p : Pair (ecc f) S (northOf S) 1 0 :=
          ⟨northOf_sq h1.le h2.le, by norm_num, h1.le, h2, northOf_pos h1.le h2, le_rfl, he⟩
        rw [S_of_equator hC.symm, ← hC]
        exact p.turn_le he0
      · exact shortest_of_arc hf g hS hC huv hvu hπ hl
  have h1 := abs_le.1 h
  rcases le_total u v with h2 | h2
  · exact key h2 (by linarith)
  · exact (key h2 (by linarith)).symm

end short

/-! ### Longer parts are not shortest paths -/

section long

/-- A curve along the geodesic with the constant of Clairaut `S`. -/
lemma linked_of_constant (hf : f < 1) {S β γ l Λ u v : ℝ} (hS : 0 < S) (hS1 : S < 1) (hβ : 0 ≤ cos β)
    (hγ : 0 ≤ cos γ) (huv : u ≤ v) (hu : northOf S * sin u = sin β) (hv : northOf S * sin v = sin γ)
    (hΛ : lon (ecc f) S (northOf S) v - lon (ecc f) S (northOf S) u = Λ) :
    Linked f (pt f β l) (pt f γ (l + Λ)) (len (ecc f) (northOf S) v - len (ecc f) (northOf S) u) := by
  set g := withConstant S (l - lon (ecc f) S (northOf S) u) hS.le with hg
  have gS : g.S = S := withConstant_S hS.le hS1.le
  have gC : g.C = northOf S := withConstant_C hS.le
  have gν : g.node = l - lon (ecc f) S (northOf S) u := rfl
  have pu : g.point f u = pt f β l :=
    point_eq_pt hf g (by rw [gS]; exact hS) hβ (by rw [gC]; exact hu) (by rw [gS, gC, gν]; ring)
  have pv : g.point f v = pt f γ (l + Λ) :=
    point_eq_pt hf g (by rw [gS]; exact hS) hγ (by rw [gC]; exact hv)
      (by rw [gS, gC, gν, ← hΛ]; ring)
  have h1 := Linked.geodesic g hf u v
  rw [pu, pv, abs_of_nonneg (sub_nonneg.2 ((strictMono_length hf g).monotone huv))] at h1
  unfold Geodesic.length at h1
  rwa [gC] at h1

/-- The action along a geodesic grows. -/
lemma strictMonoOn_action {e S C : ℝ} (he : e < 1) (h : S ^ 2 + C ^ 2 = 1) (hS : 0 < S) (hC : 0 < C) :
    StrictMonoOn (fun x => len e C x - S * lon e S C x) (Icc (-(π / 2)) (π / 2)) := by
  have hd : ∀ x, HasDerivAt (fun x => len e C x - S * lon e S C x)
      (ww e C x * (C * cos x) ^ 2 / dd C x) x := fun x => by
    refine ((hasDerivAt_len x).fun_sub ((hasDerivAt_lon h hS.le x).const_mul S)).congr_deriv ?_
    have hD := (dd_pos (σ := x) h hS).ne'
    have hD2 := dd_eq (σ := x) h
    field_simp
    rw [hD2]; ring
  refine strictMonoOn_of_deriv_pos (convex_Icc _ _)
    (fun x _ => (hd x).continuousAt.continuousWithinAt) fun x hx => ?_
  rw [interior_Icc] at hx
  rw [(hd x).deriv]
  have h1 := cos_pos_of_mem_Ioo hx
  have h2 := ww_pos (σ := x) h he
  have h3 := dd_pos (σ := x) h hS
  positivity

lemma turn_lt_pi {e S C : ℝ} (he : 0 < e) (hS : 0 < S) : turn e S C < π := by
  have h1 : StrictMono (lag e C) := strictMono_of_hasDerivAt_pos hasDerivAt_lag fun x => by
    have := ww_nonneg (e := e) (C := C) (σ := x); positivity
  have h2 := h1 pi_pos
  rw [lag_zero] at h2
  have := mul_pos (mul_pos he hS) h2
  unfold turn; linarith

/-- A segment beyond half a revolution. There is a shorter way over the other side of the equator. -/
lemma not_isShortest_aux (h₀ : 0 < f) (hf : f < 1) (g : Geodesic) (hS : 0 < g.S) (hC : 0 < g.C)
    (huv : u + π < v) : ¬ IsShortest f g u v := by
  intro h
  have hpi := pi_pos
  have he := ecc_lt_one hf
  have he0 : 0 < ecc f := by unfold ecc; nlinarith
  have hcirc := g.circle
  have hS1 : g.S < 1 := by nlinarith
  have hnC : northOf g.S = g.C := northOf_eq hcirc hC.le
  have hmono := strictMono_lon he hcirc hS
  have T := turn_lt_pi (C := g.C) he0 hS
  obtain ⟨k, a, rfl, ha⟩ := exists_half_turn u
  -- A place shortly after half a revolution
  obtain ⟨δ, hδ, hδv, hδa, hδT⟩ : ∃ δ, 0 < δ ∧ δ ≤ v - (k * π + a) - π ∧ δ ≤ π / 2 - a ∧
      turn (ecc f) g.S g.C + lon (ecc f) g.S g.C (a + δ) - lon (ecc f) g.S g.C a < π := by
    have hc : Continuous fun δ => turn (ecc f) g.S g.C + lon (ecc f) g.S g.C (a + δ) -
        lon (ecc f) g.S g.C a := by
      have h1 : Continuous (lon (ecc f) g.S g.C) :=
        continuous_iff_continuousAt.2 fun x => (hasDerivAt_lon hcirc hS.le x).continuousAt
      fun_prop
    have h1 := (hc.tendsto 0).eventually (gt_mem_nhds (show turn (ecc f) g.S g.C +
      lon (ecc f) g.S g.C (a + 0) - lon (ecc f) g.S g.C a < π by simpa using T))
    obtain ⟨ρ, hρ, h2⟩ := Metric.eventually_nhds_iff.1 h1
    have h3 : 0 < min (ρ / 2) (min (v - (k * π + a) - π) (π / 2 - a)) :=
      lt_min (by linarith) (lt_min (by linarith) (by linarith [ha.2]))
    refine ⟨_, h3, (min_le_right _ _).trans (min_le_left _ _),
      (min_le_right _ _).trans (min_le_right _ _), h2 ?_⟩
    rw [Real.dist_eq, sub_zero, abs_of_pos h3]
    exact (min_le_left _ _).trans_lt (by linarith)
  obtain ⟨c, hcdef⟩ : ∃ c, c = -a - δ := ⟨_, rfl⟩
  have ha' : a ∈ Icc (-(π / 2)) (π / 2) := ⟨ha.1, ha.2.le⟩
  have hc : c ∈ Icc (-(π / 2)) (π / 2) := ⟨by linarith, by linarith [ha.1]⟩
  have hac : c < -a := by linarith
  have h₁ := h.part hf (a := k * π + a) (c := k * π + (π - c)) ⟨le_rfl, by linarith⟩
    ⟨by linarith, by linarith⟩
  -- The longitude and the length of the segment
  have pass : ∀ {S C : ℝ}, S ^ 2 + C ^ 2 = 1 → 0 < S → ∀ (m : ℤ) (x y : ℝ),
      lon (ecc f) S C (m * π + (π - y)) - lon (ecc f) S C (m * π + x) =
        turn (ecc f) S C - lon (ecc f) S C x - lon (ecc f) S C y ∧
      len (ecc f) C (m * π + (π - y)) - len (ecc f) C (m * π + x) =
        half (ecc f) C - len (ecc f) C x - len (ecc f) C y := by
    intro S C h hS m x y
    have h2 := len_mirror (ecc f) C 1 y
    push_cast at h2
    rw [one_mul, one_mul] at h2
    rw [lon_shift h hS.le, lon_shift h hS.le, len_shift, len_shift, lon_back_pass h hS he, h2]
    constructor <;> ring
  obtain ⟨Λ, hΛ⟩ : ∃ Λ, Λ = turn (ecc f) g.S g.C - lon (ecc f) g.S g.C a - lon (ecc f) g.S g.C c :=
    ⟨_, rfl⟩
  have hΛπ : Λ < π := by
    have : lon (ecc f) g.S g.C c = -lon (ecc f) g.S g.C (a + δ) := by
      rw [← lon_neg hcirc hS.le]; congr 1; rw [hcdef]; ring
    rw [hΛ, this]; linarith
  have hlac : lon (ecc f) g.S g.C c < -lon (ecc f) g.S g.C a := by
    rw [← lon_neg hcirc hS.le]; exact hmono hac
  -- The opposite latitudes
  obtain ⟨B, hB⟩ : ∃ B, B = arcsin (g.C * sin (-a)) := ⟨_, rfl⟩
  obtain ⟨G, hG⟩ : ∃ G, G = arcsin (g.C * sin (-c)) := ⟨_, rfl⟩
  have mB : B ∈ Icc (-(π / 2)) (π / 2) := by rw [hB]; exact arcsin_mem_Icc _
  have mG : G ∈ Icc (-(π / 2)) (π / 2) := by rw [hG]; exact arcsin_mem_Icc _
  have sB : g.S ≤ cos B := by rw [hB]; exact le_cos_arc hcirc _
  have sG : g.S ≤ cos G := by rw [hG]; exact le_cos_arc hcirc _
  have aB : arcOf g.S B = -a := by rw [hB]; exact arcOf_arc hcirc hC (neg_mem_belt ha')
  have aG : arcOf g.S G = -c := by rw [hG]; exact arcOf_arc hcirc hC (neg_mem_belt hc)
  have hsum : 0 ≤ sin B + sin G := by
    rw [hB, hG, sin_arcsin_arc hcirc, sin_arcsin_arc hcirc, ← mul_add]
    refine mul_nonneg hC.le ?_
    have := sin_le_sin_of_le_of_le_pi_div_two hc.1 (by linarith [ha.1]) hac.le
    rw [sin_neg c]; linarith
  -- The constant of Clairaut of the other way
  obtain ⟨K, hK⟩ : ∃ K, K = √(1 + |ecc f|) / cos B ^ 2 * (π / 2) + √(1 + |ecc f|) / cos G ^ 2 * (π / 2) +
      π * f := ⟨_, rfl⟩
  have K0 : 0 < K := by
    have h1 : 0 < √(1 + |ecc f|) := sqrt_pos.2 (by positivity)
    have h2 := hS.trans_le sB
    have h3 := hS.trans_le sG
    rw [hK]; positivity
  have near : ∀ S, 0 < S → S ≤ g.S → π - S * K ≤ over (ecc f) S B G := fun S h1 h2 => by
    have h3 := h2.trans_lt hS1
    have a1 := abs_lon_arcOf_le (e := ecc f) h1 h3 (h2.trans sB)
    have a2 := abs_lon_arcOf_le (e := ecc f) h1 h3 (h2.trans sG)
    have a3 := pi_sub_turn_le (northOf_sq h1.le h3.le) h1.le h₀.le hf
    have a4 : S * K = S * (√(1 + |ecc f|) / cos B ^ 2 * (π / 2)) +
        S * (√(1 + |ecc f|) / cos G ^ 2 * (π / 2)) + π * f * S := by rw [hK]; ring
    unfold over
    linarith [le_abs_self (lon (ecc f) S (northOf S) (arcOf S B)),
      le_abs_self (lon (ecc f) S (northOf S) (arcOf S G))]
  have overS : over (ecc f) g.S B G < Λ := by
    unfold over
    rw [aB, aG, hnC, lon_neg hcirc hS.le, lon_neg hcirc hS.le, hΛ]; linarith
  obtain ⟨S₀, s0, s1, s2⟩ : ∃ S₀, 0 < S₀ ∧ S₀ ≤ g.S ∧ S₀ * K ≤ π - Λ := by
    refine ⟨min g.S ((π - Λ) / K), lt_min hS (div_pos (by linarith) K0), min_le_left _ _, ?_⟩
    calc _ ≤ (π - Λ) / K * K := mul_le_mul_of_nonneg_right (min_le_right _ _) K0.le
      _ = π - Λ := by field_simp
  obtain ⟨S₁, hS₁, hS₁Λ⟩ := intermediate_value_Icc' s1
    ((continuousOn_over (e := ecc f) B G).mono fun S hS => ⟨s0.trans_le hS.1, hS.2.trans_lt hS1⟩)
    (show Λ ∈ _ from ⟨overS.le, by linarith [near S₀ s0 s1]⟩)
  have q0 : 0 < S₁ := s0.trans_le hS₁.1
  have q1 : S₁ < 1 := hS₁.2.trans_lt hS1
  have q2 : S₁ ≤ cos B := hS₁.2.trans sB
  have q3 : S₁ ≤ cos G := hS₁.2.trans sG
  have q4 := northOf_sq q0.le q1.le
  have small := bound_min_over he mB mG hsum q0 q2 q3 (by linarith [hS₁Λ]) hS.le sB sG
  rw [show over (ecc f) S₁ B G = Λ from hS₁Λ] at small
  -- The other way
  have sgn : ∀ x : ℝ, sin (k * π + x) = (-1) ^ k * sin x := fun x => by
    rw [add_comm, sin_add_int_mul_pi]
  have sgn' : ∀ x : ℝ, sin ((k + 1 : ℤ) * π + x) = -((-1) ^ k * sin x) := fun x => by
    rw [add_comm, sin_add_int_mul_pi, zpow_add₀ (by norm_num)]; ring
  have eB := sin_arcOf q0.le q1 q2
  have eG := sin_arcOf q0.le q1 q3
  have fB : sin B = -(g.C * sin a) := by rw [hB, sin_arcsin_arc hcirc, sin_neg]; ring
  have fG : sin G = -(g.C * sin c) := by rw [hG, sin_arcsin_arc hcirc, sin_neg]; ring
  have pu : g.point f (k * π + a) = pt f (arcsin (g.C * sin (k * π + a)))
      (g.node + lon (ecc f) g.S g.C (k * π + a)) :=
    point_eq_pt hf g hS (cos_arcsin_nonneg _) (sin_arcsin_arc hcirc _).symm rfl
  have pv : g.point f (k * π + (π - c)) = pt f (arcsin (g.C * sin (k * π + (π - c))))
      (g.node + lon (ecc f) g.S g.C (k * π + a) + Λ) :=
    point_eq_pt hf g hS (cos_arcsin_nonneg _) (sin_arcsin_arc hcirc _).symm (by
      have := (pass hcirc hS k a c).1
      rw [hΛ]; linarith)
  have o1 := pass q4 q0 (k + 1) (arcOf S₁ B) (arcOf S₁ G)
  have way := linked_of_constant (f := f) (l := g.node + lon (ecc f) g.S g.C (k * π + a)) (Λ := Λ)
    (β := arcsin (g.C * sin (k * π + a))) (γ := arcsin (g.C * sin (k * π + (π - c))))
    (u := (k + 1 : ℤ) * π + arcOf S₁ B) (v := (k + 1 : ℤ) * π + (π - arcOf S₁ G)) hf q0 q1
    (cos_arcsin_nonneg _) (cos_arcsin_nonneg _)
    (by linarith [arcsin_le_pi_div_two (sin B / northOf S₁), arcsin_le_pi_div_two (sin G / northOf S₁),
      show arcOf S₁ B = arcsin (sin B / northOf S₁) from rfl,
      show arcOf S₁ G = arcsin (sin G / northOf S₁) from rfl])
    (by
      rw [sgn', sin_arcsin_arc hcirc, sgn]
      linear_combination (-(-1 : ℝ) ^ k) * eB - (-1 : ℝ) ^ k * fB)
    (by
      rw [sgn', sin_arcsin_arc hcirc, sgn, sin_pi_sub, sin_pi_sub]
      linear_combination (-(-1 : ℝ) ^ k) * eG - (-1 : ℝ) ^ k * fG)
    (by rw [o1.1]; exact hS₁Λ)
  rw [← pu, ← pv] at way
  have h₂ := h₁ _ way
  rw [abs_of_nonneg (sub_nonneg.2 ((strictMono_length hf g).monotone (by linarith)))] at h₂
  unfold Geodesic.length at h₂
  rw [(pass hcirc hS k a c).2, o1.2] at h₂
  -- The length of the other way is the smallest bound
  have act := strictMonoOn_action he hcirc hS hC hc (neg_mem_belt ha') hac
  beta_reduce at act
  have ln : ∀ x, len (ecc f) g.C (-x) = -len (ecc f) g.C x := fun x => by
    have := len_mirror (ecc f) g.C 0 x
    simpa using this
  rw [ln, lon_neg hcirc hS.le] at act
  have hS₁Λ' : turn (ecc f) S₁ (northOf S₁) - lon (ecc f) S₁ (northOf S₁) (arcOf S₁ B) -
    lon (ecc f) S₁ (northOf S₁) (arcOf S₁ G) = Λ := hS₁Λ
  unfold bound at small
  rw [action_arcOf he q0.le q1 q2 mB, action_arcOf he q0.le q1 q3 mG, action_arcOf he hS.le hS1 sB mB,
    action_arcOf he hS.le hS1 sG mG, aB, aG, hnC, ln, ln, lon_neg hcirc hS.le, lon_neg hcirc hS.le] at small
  have e1 : S₁ * Λ + (half (ecc f) (northOf S₁) - S₁ * turn (ecc f) S₁ (northOf S₁)) -
      (len (ecc f) (northOf S₁) (arcOf S₁ B) - S₁ * lon (ecc f) S₁ (northOf S₁) (arcOf S₁ B) +
        (len (ecc f) (northOf S₁) (arcOf S₁ G) - S₁ * lon (ecc f) S₁ (northOf S₁) (arcOf S₁ G))) =
      half (ecc f) (northOf S₁) - len (ecc f) (northOf S₁) (arcOf S₁ B) -
        len (ecc f) (northOf S₁) (arcOf S₁ G) := by rw [← hS₁Λ']; ring
  rw [e1] at small
  have e2 : g.S * Λ = g.S * turn (ecc f) g.S g.C - g.S * lon (ecc f) g.S g.C a -
      g.S * lon (ecc f) g.S g.C c := by rw [hΛ]; ring
  linarith

/-- A part of the equator beyond half a revolution. A pass of another geodesic is shorter. -/
lemma not_isShortest_equator (h₀ : 0 < f) (hf : f < 1) (g : Geodesic) (hC : g.C = 0)
    (huv : u + π < v) : ¬ IsShortest f g u v := by
  intro h
  have hpi := pi_pos
  have he := ecc_lt_one hf
  have he0 : 0 < ecc f := by unfold ecc; nlinarith
  have hb : 0 < 1 - f := by linarith
  -- A place shortly after half a revolution
  obtain ⟨w, w0, wv, w1⟩ : ∃ w, π < w ∧ u + w ≤ v ∧ (1 - f) * w < π := by
    refine ⟨min (v - u) ((π + π / (1 - f)) / 2), lt_min (by linarith) ?_, ?_, ?_⟩
    · have : π < π / (1 - f) := by rw [lt_div_iff₀ hb]; nlinarith
      linarith
    · linarith [min_le_left (v - u) ((π + π / (1 - f)) / 2)]
    · calc _ ≤ (1 - f) * ((π + π / (1 - f)) / 2) := mul_le_mul_of_nonneg_left (min_le_right _ _) hb.le
        _ = ((1 - f) * π + π) / 2 := by field_simp
        _ < π := by nlinarith
  have h₁ := h.part hf (a := u) (c := u + w) ⟨le_rfl, by linarith⟩ ⟨by linarith, wv⟩
  have hlen : ∀ x, g.length f x = (1 - f) * x := fun x => by
    unfold Geodesic.length len
    simp only [hC, ww_of_equator hf, intervalIntegral.integral_const, smul_eq_mul, sub_zero]
    ring
  have hp : ∀ x, g.point f x = pt f 0 (g.node + (1 - f) * x) := fun x => by
    obtain ⟨a0, a1, a2⟩ := point_of_equator hf hC x
    ext i
    fin_cases i
    · change g.point f x 0 = cos 0 * cos (g.node + (1 - f) * x); rw [a0, cos_zero, one_mul]
    · change g.point f x 1 = cos 0 * sin (g.node + (1 - f) * x); rw [a1, cos_zero, one_mul]
    · change g.point f x 2 = (1 - f) * sin 0; rw [a2, sin_zero, mul_zero]
  -- A pass with the same longitude
  have t0 : turn (ecc f) 0 (northOf 0) = π := by simp [turn]
  have t1 : turn (ecc f) 1 (northOf 1) = (1 - f) * π := by
    have h4 : northOf 1 = 0 := by simp [northOf]
    have h5 : (2 - f) ≠ 0 := by linarith
    unfold turn lag
    rw [h4]
    simp only [ww_of_equator hf, intervalIntegral.integral_const, smul_eq_mul, sub_zero]
    rw [show 1 + (1 - f) = 2 - f by ring]
    unfold ecc; field_simp
  obtain ⟨S, hS, hSΛ⟩ := intermediate_value_Icc' (zero_le_one (α := ℝ))
    (continuous_turn (e := ecc f)).continuousOn
    (show (1 - f) * w ∈ _ from ⟨by rw [t1]; exact mul_le_mul_of_nonneg_left w0.le hb.le, by rw [t0]; exact w1.le⟩)
  beta_reduce at hSΛ
  have s0 : 0 < S := hS.1.lt_of_ne fun h => by rw [← h, t0] at hSΛ; linarith
  have s1 : S < 1 := hS.2.lt_of_ne fun h => by
    rw [h, t1] at hSΛ; exact absurd (mul_left_cancel₀ hb.ne' hSΛ) w0.ne
  have hcirc := northOf_sq s0.le s1.le
  have way := linked_of_constant (f := f) (l := g.node + (1 - f) * u) (Λ := (1 - f) * w) (β := 0) (γ := 0)
    (u := 0) (v := π) hf s0 s1 (by simp) (by simp) hpi.le (by simp) (by simp)
    (by rw [lon_zero, sub_zero, ← turn_eq hcirc s0 he]; exact hSΛ)
  rw [← hp, show g.node + (1 - f) * u + (1 - f) * w = g.node + (1 - f) * (u + w) by ring, ← hp, len_zero,
    sub_zero] at way
  have h₂ := (le_abs_self _).trans (h₁ _ way)
  rw [hlen, hlen] at h₂
  have h3 := half_add_le_turn hcirc s0.le he0.le he
  have h4 : 0 < π * ecc f * (1 - S) ^ 2 / 4 := by
    have : 0 < 1 - S := by linarith
    positivity
  unfold half at h3
  linarith

/-- **More than half a revolution** is not a shortest path on an oblate ellipsoid. -/
theorem not_isShortest_of_half_lt (h₀ : 0 ≤ f) (hf : f < 1) (g : Geodesic) (huv : u + π < v) :
    ¬ IsShortest f g u v := by
  rcases h₀.eq_or_lt with h0 | h0
  · -- The sphere
    intro h
    have h1 := h.onlyShortest h0.ge (v := (u + π + v) / 2) (by linarith [pi_pos]) (by linarith)
    linarith [(h1.short h₀ hf).le]
  rcases g.S_nonneg.eq_or_lt with hS | hS
  · -- A meridian
    intro h
    have h1 := (le_abs_self _).trans (meridian_le_half hf hS.symm h)
    have h2 := strictMono_length hf g huv
    have h3 := len_shift (e := ecc f) (C := g.C) 1 u
    push_cast at h3
    rw [one_mul, one_mul, add_comm π u] at h3
    unfold Geodesic.length at h1 h2
    unfold Geodesic.halfLength at h1
    linarith
  rcases g.C_nonneg.eq_or_lt with hC | hC
  · exact not_isShortest_equator h0 hf g hC.symm huv
  · exact not_isShortest_aux h0 hf g hS hC huv

/-- **Cut points on oblate ellipsoids.** A segment is a shortest path between its ends if and only if it covers
at most half a revolution. -/
theorem isShortest_iff (h₀ : 0 ≤ f) (hf : f < 1) (g : Geodesic) (u v : ℝ) :
    IsShortest f g u v ↔ |v - u| ≤ π := by
  refine ⟨fun h => ?_, isShortest_of_half h₀ hf g⟩
  by_contra hcon
  push Not at hcon
  rcases abs_cases (v - u) with ⟨h1, _⟩ | ⟨h1, _⟩ <;> rw [h1] at hcon
  · exact not_isShortest_of_half_lt h₀ hf g (by linarith) h
  · exact not_isShortest_of_half_lt h₀ hf g (by linarith) h.symm

/-- The number `c` is the smallest length to a cut point: all segments up to the length `c` are shortest
paths, and no larger number has this property. -/
def IsCutLength (f c : ℝ) : Prop :=
  IsGreatest {c | ∀ (g : Geodesic) (u v : ℝ), |g.length f v - g.length f u| ≤ c → IsShortest f g u v} c

/-- **The smallest length to a cut point on an oblate ellipsoid** is `π b`. -/
theorem cutLength_oblate (h₀ : 0 ≤ f) (hf : f < 1) : IsCutLength f (π * (1 - f)) := by
  constructor
  · intro g u v h
    rw [isShortest_iff h₀ hf]
    have key : ∀ {u v : ℝ}, u ≤ v → |g.length f v - g.length f u| ≤ π * (1 - f) → v ≤ u + π := by
      intro u v _ h
      by_contra hcon
      push Not at hcon
      have h1 := strictMono_length hf g hcon
      have h2 := halfLength_ge g h₀ hf
      have h3 := len_shift (e := ecc f) (C := g.C) 1 u
      push_cast at h3
      rw [one_mul, one_mul, add_comm π u] at h3
      have h4 := (le_abs_self _).trans h
      unfold Geodesic.length at h1 h4
      unfold Geodesic.halfLength at h2
      linarith
    rcases le_total u v with h1 | h1
    · rw [abs_of_nonneg (by linarith)]; linarith [key h1 h]
    · rw [abs_of_nonpos (by linarith)]; rw [abs_sub_comm] at h; linarith [key h1 h]
  · intro c hc
    by_contra hcon
    push Not at hcon
    have hb : 0 < 1 - f := by linarith
    have hpi := pi_pos
    let g : Geodesic := ⟨π / 2, 0, by positivity, le_rfl⟩
    have gC : g.C = 0 := cos_pi_div_two
    have hlen : ∀ x, g.length f x = (1 - f) * x := fun x => by
      unfold Geodesic.length len
      simp only [gC, ww_of_equator hf, intervalIntegral.integral_const, smul_eq_mul, sub_zero]
      ring
    have h1 : π < c / (1 - f) := by rwa [lt_div_iff₀ hb]
    refine not_isShortest_of_half_lt h₀ hf g (u := 0) (v := c / (1 - f)) (by linarith) (hc g _ _ ?_)
    rw [hlen, hlen, mul_zero, sub_zero, mul_div_cancel₀ _ hb.ne', abs_of_pos]
    exact (mul_pos hpi hb).trans hcon

/-- A shortest path is at most half a revolution long. -/
lemma IsShortest.le_half (h₀ : 0 ≤ f) (hf : f < 1) (h : IsShortest f g u v) :
    |g.length f v - g.length f u| ≤ g.halfLength f := by
  have key : ∀ {u v : ℝ}, u ≤ v → v ≤ u + π → |g.length f v - g.length f u| ≤ g.halfLength f := by
    intro u v huv hvu
    have mono := (strictMono_length hf g).monotone
    rw [abs_of_nonneg (sub_nonneg.2 (mono huv))]
    have h1 := mono hvu
    have h2 := len_shift (e := ecc f) (C := g.C) 1 u
    push_cast at h2
    rw [one_mul, one_mul, add_comm π u] at h2
    unfold Geodesic.length at h1 ⊢
    unfold Geodesic.halfLength
    linarith
  have h1 := abs_le.1 ((isShortest_iff h₀ hf g u v).1 h)
  rcases le_total u v with h2 | h2
  · exact key h2 (by linarith)
  · rw [abs_sub_comm]; exact key h2 (by linarith)

end long

/-! ### The distance theorem for all ellipsoids with `-1 ≤ f < 1` -/

/-- **Distance between two crossings.** Let two different geodesics on an ellipsoid of revolution with
`-1 ≤ f < 1` meet in the arcs `q₁`, `q₂` and in the arcs `r₁`, `r₂`. On each of them let an arc from the first
crossing, in the direction of the second one, be a shortest path. Then the lengths between both crossings are
together at least as long as these two arcs. The longest arcs of this kind lead to the cut points. -/
theorem distance_theorem {g₁ g₂ : Geodesic} (hf0 : -1 ≤ f) (hf : f < 1) (hne : g₁.track f ≠ g₂.track f)
    {q₁ q₂ r₁ r₂ c₁ c₂ : ℝ} (hQ : g₁.point f q₁ = g₂.point f q₂) (hR : g₁.point f r₁ = g₂.point f r₂)
    (hQR : (q₁, q₂) ≠ (r₁, r₂)) (d₁ : 0 ≤ (c₁ - q₁) * (r₁ - q₁)) (d₂ : 0 ≤ (c₂ - q₂) * (r₂ - q₂))
    (H₁ : IsShortest f g₁ q₁ c₁) (H₂ : IsShortest f g₂ q₂ c₂) :
    |g₁.length f c₁ - g₁.length f q₁| + |g₂.length f c₂ - g₂.length f q₂| ≤
      |g₁.length f r₁ - g₁.length f q₁| + |g₂.length f r₂ - g₂.length f q₂| := by
  rcases le_or_gt 0 f with h | h
  · exact (add_le_add (H₁.le_half h hf) (H₂.le_half h hf)).trans (distance h hf hne hQ hR hQR)
  · exact distance_prolate hf0 h hne hQ hR hQR d₁ d₂ H₁ H₂

end Crossings
