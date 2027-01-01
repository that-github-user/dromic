import Crossings.Minimal
import Crossings.Frame

/-!
# Which arcs are shortest paths

An arc of a geodesic is a shortest path between its ends if it covers at most half a revolution and if its
longitude is at most `π`. On a prolate ellipsoid the second condition contains the first one. The meridians
and the equator need separate proofs.
-/

open Real Set Filter Topology

namespace Crossings

variable {e f : ℝ}

/-! ### The lower bound on the northern side -/

lemma vertex_one (he : e < 1) : half e (northOf 1) - 1 * turn e 1 (northOf 1) = 0 := by
  have h4 : northOf 1 = 0 := by simp [northOf]
  have h5 : 0 ≤ 1 - e := by linarith
  have h6 : ∀ t, ww e 0 t = √(1 - e) := fun t => by unfold ww dd; congr 1; ring
  unfold half len turn lag
  rw [h4]
  simp only [h6, intervalIntegral.integral_const, smul_eq_mul, sub_zero]
  have h7 := sq_sqrt h5
  have h8 : 0 < 1 + √(1 - e) := by positivity
  field_simp
  linear_combination π * h7

lemma action_vertex' (he : e < 1) {S : ℝ} (h0 : 0 ≤ S) (h1 : S ≤ 1) :
    2 * action e S (arccos S) = half e (northOf S) - S * turn e S (northOf S) := by
  rcases h1.lt_or_eq with h | h
  · exact action_vertex he (northOf_sq h0 h1) h0 (northOf_pos h0 h)
  · subst h
    rw [vertex_one he, arccos_one]; simp [action]

/-- The lower bound in terms of latitudes whose mean lies on the northern side, or of the opposite
latitudes. -/
theorem lower_bound_even (hf : f < 1) {x y : Space} {l : ℝ} (h : Linked f x y l) {β γ : ℝ}
    (hs : (β = lat f x ∧ γ = lat f y) ∨ (β = -lat f x ∧ γ = -lat f y))
    (hsum : 0 ≤ sin β + sin γ) :
    ∃ S, 0 ≤ S ∧ S ≤ cos β ∧ S ≤ cos γ ∧ bound (ecc f) β γ (apart x y) S ≤ l ∧
      ∀ S₁, 0 ≤ S₁ → S₁ ≤ S →
        S₁ * apart x y + |action (ecc f) S₁ γ - action (ecc f) S₁ β| ≤ l := by
  have he : ecc f < 1 := ecc_lt_one hf
  obtain ⟨S, h0, h1, h2, h3, h4⟩ := lower_bound hf h
  have hS1 : S ≤ 1 := h1.trans (cos_le_one _)
  have mx := lat_mem (f := f) x
  have my := lat_mem (f := f) y
  have key : ∀ {β γ : ℝ}, β ∈ Icc (-(π / 2)) (π / 2) → γ ∈ Icc (-(π / 2)) (π / 2) → S ≤ cos β →
      S ≤ cos γ → 0 ≤ sin β + sin γ → 0 ≤ action (ecc f) S β + action (ecc f) S γ := by
    intro β γ hβ hγ hSβ hSγ hsum
    have hle : -γ ≤ β := by
      refine (strictMonoOn_sin.le_iff_le ⟨by linarith [hγ.2], by linarith [hγ.1]⟩ hβ).1 ?_
      rw [sin_neg]; linarith
    have := action_mono (e := ecc f) h0 hS1 ⟨by linarith [hγ.2], by linarith [hγ.1]⟩ hβ
      (by rwa [cos_neg]) hSβ hle
    rw [action_neg] at this
    linarith
  rw [action_vertex' he h0 hS1] at h3
  rcases hs with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  · have := key mx my h1 h2 hsum
    refine ⟨S, h0, h1, h2, ?_, h4⟩
    unfold bound
    rcases h3 with h3 | h3 <;> linarith
  · have := key ⟨by linarith [mx.2], by linarith [mx.1]⟩ ⟨by linarith [my.2], by linarith [my.1]⟩
      (by rwa [cos_neg]) (by rwa [cos_neg]) hsum
    refine ⟨S, h0, by rwa [cos_neg], by rwa [cos_neg], ?_, fun S₁ h5 h6 => ?_⟩
    · unfold bound
      rw [action_neg, action_neg] at *
      rcases h3 with h3 | h3 <;> linarith
    · have h7 := h4 S₁ h5 h6
      rw [action_neg, action_neg, show -action (ecc f) S₁ (lat f y) - -action (ecc f) S₁ (lat f x) =
        -(action (ecc f) S₁ (lat f y) - action (ecc f) S₁ (lat f x)) by ring, abs_neg]
      exact h7

/-! ### Arcs in one half of a revolution -/

section core

variable {S C a c Λ l : ℝ}

lemma northOf_eq (h : S ^ 2 + C ^ 2 = 1) (hC : 0 ≤ C) : northOf S = C := by
  unfold northOf; rw [show 1 - S ^ 2 = C ^ 2 by linarith, sqrt_sq hC]

lemma abs_height_arc (h : S ^ 2 + C ^ 2 = 1) (t : ℝ) : |C * sin t| ≤ 1 := by
  rw [← sq_le_one_iff_abs_le_one]
  have := dd_nonneg (σ := t) h
  unfold dd at this; linarith

lemma sin_arcsin_arc (h : S ^ 2 + C ^ 2 = 1) (t : ℝ) : sin (arcsin (C * sin t)) = C * sin t := by
  have := abs_le.1 (abs_height_arc h t)
  exact sin_arcsin this.1 this.2

lemma arcOf_arc (h : S ^ 2 + C ^ 2 = 1) (hC : 0 < C) (ha : a ∈ Icc (-(π / 2)) (π / 2)) :
    arcOf S (arcsin (C * sin a)) = a := by
  unfold arcOf
  rw [sin_arcsin_arc h, northOf_eq h hC.le, mul_div_cancel_left₀ _ hC.ne', arcsin_sin ha.1 ha.2]

lemma le_cos_arc (h : S ^ 2 + C ^ 2 = 1) (t : ℝ) : S ≤ cos (arcsin (C * sin t)) := by
  rw [cos_arcsin_arc]; exact le_sqrt_of_sq_le (sq_le_dd h)

lemma arc_neg (C a : ℝ) : -arcsin (C * sin a) = arcsin (C * sin (-a)) := by
  rw [sin_neg, mul_neg, arcsin_neg]

lemma neg_mem_belt (ha : a ∈ Icc (-(π / 2)) (π / 2)) : -a ∈ Icc (-(π / 2)) (π / 2) :=
  ⟨by linarith [ha.2], by linarith [ha.1]⟩

/-- An arc without a vertex between its ends. -/
lemma direct_core (he : e < 1) (h : S ^ 2 + C ^ 2 = 1) (hS : 0 < S) (hC : 0 < C)
    (ha : a ∈ Icc (-(π / 2)) (π / 2)) (hc : c ∈ Icc (-(π / 2)) (π / 2))
    (hΛ : Λ = lon e S C c - lon e S C a) (hπ : Λ ≤ π)
    (H : ∀ β γ, ((β = arcsin (C * sin a) ∧ γ = arcsin (C * sin c)) ∨
      (β = -arcsin (C * sin a) ∧ γ = -arcsin (C * sin c))) → 0 ≤ sin β + sin γ →
      ∃ S', 0 ≤ S' ∧ S' ≤ cos β ∧ S' ≤ cos γ ∧ bound e β γ Λ S' ≤ l ∧
        ∀ S₁, 0 ≤ S₁ → S₁ ≤ S' → S₁ * Λ + |action e S₁ γ - action e S₁ β| ≤ l) :
    len e C c - len e C a ≤ l := by
  have hS1 : S < 1 := by nlinarith
  have aa := action_eq he h hS.le hC ha
  have ac := action_eq he h hS.le hC hc
  -- The case with the mean of the latitudes on the northern side
  have key : ∀ {a c : ℝ}, a ∈ Icc (-(π / 2)) (π / 2) → c ∈ Icc (-(π / 2)) (π / 2) →
      Λ = lon e S C c - lon e S C a → 0 ≤ sin (arcsin (C * sin a)) + sin (arcsin (C * sin c)) →
      (∃ S', 0 ≤ S' ∧ S' ≤ cos (arcsin (C * sin a)) ∧ S' ≤ cos (arcsin (C * sin c)) ∧
        bound e (arcsin (C * sin a)) (arcsin (C * sin c)) Λ S' ≤ l ∧
        ∀ S₁, 0 ≤ S₁ → S₁ ≤ S' →
          S₁ * Λ + |action e S₁ (arcsin (C * sin c)) - action e S₁ (arcsin (C * sin a))| ≤ l) →
      S * Λ + (action e S (arcsin (C * sin c)) - action e S (arcsin (C * sin a))) ≤ l := by
    rintro a c ha hc hΛ hsum ⟨S', h1, h2, h3, h4, h5⟩
    rcases le_total S S' with h6 | h6
    · have h7 := h5 S hS.le h6
      linarith [le_abs_self (action e S (arcsin (C * sin c)) - action e S (arcsin (C * sin a)))]
    · refine (bound_direct (e := e) he (arcsin_mem_Icc _) (arcsin_mem_Icc _) (by linarith) hS hS1
        (le_cos_arc h c) (le_cos_arc h a) ?_ hπ h1 h6).trans ?_
      · rw [arcOf_arc h hC hc, arcOf_arc h hC ha, northOf_eq h hC.le]; exact hΛ
      · refine le_trans (le_of_eq ?_) h4
        unfold bound; ring
  have hfin : S * Λ + (action e S (arcsin (C * sin c)) - action e S (arcsin (C * sin a))) =
      len e C c - len e C a := by rw [aa, ac, hΛ]; ring
  rw [← hfin]
  rcases le_total 0 (sin (arcsin (C * sin a)) + sin (arcsin (C * sin c))) with hsum | hsum
  · exact key ha hc hΛ hsum (H _ _ (Or.inl ⟨rfl, rfl⟩) hsum)
  · have hsum' : 0 ≤ sin (-arcsin (C * sin a)) + sin (-arcsin (C * sin c)) := by
      rw [sin_neg, sin_neg]; linarith
    have h1 := H _ _ (Or.inr ⟨rfl, rfl⟩) hsum'
    rw [arc_neg, arc_neg] at h1 hsum'
    have h2 : Λ = lon e S C (-a) - lon e S C (-c) := by
      rw [lon_neg h hS.le, lon_neg h hS.le, hΛ]; ring
    obtain ⟨S', q1, q2, q3, q4, q5⟩ := h1
    have h3 := key (neg_mem_belt hc) (neg_mem_belt ha) h2 (by linarith)
      ⟨S', q1, q3, q2, by refine le_trans (le_of_eq ?_) q4; unfold bound; ring,
        fun S₁ r1 r2 => by rw [abs_sub_comm]; exact q5 S₁ r1 r2⟩
    rw [← arc_neg, ← arc_neg, action_neg, action_neg] at h3
    linarith

/-- An arc over the northern vertex. -/
lemma over_core (he : e < 1) (h : S ^ 2 + C ^ 2 = 1) (hS : 0 < S) (hC : 0 < C)
    (ha : a ∈ Icc (-(π / 2)) (π / 2)) (hc : c ∈ Icc (-(π / 2)) (π / 2)) (hac : 0 ≤ a + c)
    (hΛ : Λ = turn e S C - lon e S C a - lon e S C c) (hπ : Λ ≤ π)
    (H : 0 ≤ sin (arcsin (C * sin a)) + sin (arcsin (C * sin c)) →
      ∃ S', 0 ≤ S' ∧ S' ≤ cos (arcsin (C * sin a)) ∧ S' ≤ cos (arcsin (C * sin c)) ∧
        bound e (arcsin (C * sin a)) (arcsin (C * sin c)) Λ S' ≤ l) :
    half e C - len e C a - len e C c ≤ l := by
  have aa := action_eq he h hS.le hC ha
  have ac := action_eq he h hS.le hC hc
  have hsum : 0 ≤ sin (arcsin (C * sin a)) + sin (arcsin (C * sin c)) := by
    rw [sin_arcsin_arc h, sin_arcsin_arc h]
    have : sin (-c) ≤ sin a :=
      sin_le_sin_of_le_of_le_pi_div_two (by linarith [hc.2]) ha.2 (by linarith)
    rw [sin_neg] at this
    nlinarith
  obtain ⟨S', h1, h2, h3, h4⟩ := H hsum
  have hover : over e S (arcsin (C * sin a)) (arcsin (C * sin c)) = Λ := by
    unfold over; rw [arcOf_arc h hC ha, arcOf_arc h hC hc, northOf_eq h hC.le, hΛ]
  have h5 := bound_min_over he (arcsin_mem_Icc _) (arcsin_mem_Icc _) hsum hS (le_cos_arc h a)
    (le_cos_arc h c) (by rw [hover]; exact hπ) h1 h2 h3
  rw [hover] at h5
  refine le_trans (le_of_eq ?_) (h5.trans h4)
  unfold bound
  rw [northOf_eq h hC.le, aa, ac, hΛ]; ring

end core

/-! ### Points of a geodesic -/

namespace Geodesic

variable (g : Geodesic)

lemma lat_point (hf : f < 1) (σ : ℝ) : lat f (g.point f σ) = arcsin (g.C * sin σ) := by
  unfold lat; rw [g.point_two, mul_div_cancel_left₀ _ (sub_pos.2 hf).ne']

/-- The latitudes of two points in the same half revolution, or the opposite ones. -/
lemma lat_signs (hf : f < 1) (k : ℤ) (a c : ℝ) :
    (arcsin (g.C * sin a) = lat f (g.point f (k * π + a)) ∧
      arcsin (g.C * sin c) = lat f (g.point f (k * π + c))) ∨
    (arcsin (g.C * sin a) = -lat f (g.point f (k * π + a)) ∧
      arcsin (g.C * sin c) = -lat f (g.point f (k * π + c))) := by
  rw [g.lat_point hf, g.lat_point hf, add_comm, sin_add_int_mul_pi, add_comm, sin_add_int_mul_pi]
  rcases Int.even_or_odd k with h | h
  · left; rw [h.neg_one_zpow, one_mul, one_mul]; exact ⟨rfl, rfl⟩
  · right
    rw [h.neg_one_zpow, ← arcsin_neg, ← arcsin_neg]
    constructor <;> congr 1 <;> ring

/-- The angle between the meridians of two points of a geodesic. -/
lemma apart_point (hf : f < 1) (hS : 0 < g.S) {u v : ℝ}
    (h0 : 0 ≤ lon (ecc f) g.S g.C v - lon (ecc f) g.S g.C u)
    (hπ : lon (ecc f) g.S g.C v - lon (ecc f) g.S g.C u ≤ π) :
    apart (g.point f u) (g.point f v) = lon (ecc f) g.S g.C v - lon (ecc f) g.S g.C u := by
  have h1 := cos_apart (g.point_mem hf u) (g.point_mem hf v)
  have pu := polar' g.circle hS (ecc_lt_one hf) g.node u
  have pv := polar' g.circle hS (ecc_lt_one hf) g.node v
  have cu : cos (lat f (g.point f u)) = √(dd g.C u) := by rw [g.lat_point hf]; exact cos_arcsin_arc
  have cv : cos (lat f (g.point f v)) = √(dd g.C v) := by rw [g.lat_point hf]; exact cos_arcsin_arc
  have e0 : g.point f u 0 = √(dd g.C u) * cos (g.node + lon (ecc f) g.S g.C u) := pu.1
  have e1 : g.point f u 1 = √(dd g.C u) * sin (g.node + lon (ecc f) g.S g.C u) := pu.2
  have e2 : g.point f v 0 = √(dd g.C v) * cos (g.node + lon (ecc f) g.S g.C v) := pv.1
  have e3 : g.point f v 1 = √(dd g.C v) * sin (g.node + lon (ecc f) g.S g.C v) := pv.2
  rw [cu, cv, e0, e1, e2, e3] at h1
  have du := sqrt_pos.2 (dd_pos (σ := u) g.circle hS)
  have dv := sqrt_pos.2 (dd_pos (σ := v) g.circle hS)
  refine injOn_cos ⟨apart_nonneg _ _, apart_le _ _⟩ ⟨h0, hπ⟩ ?_
  apply mul_left_cancel₀ (mul_pos du dv).ne'
  rw [h1, show lon (ecc f) g.S g.C v - lon (ecc f) g.S g.C u =
    (g.node + lon (ecc f) g.S g.C v) - (g.node + lon (ecc f) g.S g.C u) by ring, cos_sub]
  ring

end Geodesic

lemma strictMono_lon {S C : ℝ} (he : e < 1) (h : S ^ 2 + C ^ 2 = 1) (hS : 0 < S) :
    StrictMono (lon e S C) :=
  strictMono_of_hasDerivAt_pos (hasDerivAt_lon h hS.le) fun _ =>
    div_pos (mul_pos hS (ww_pos h he)) (dd_pos h hS)

lemma exists_half_turn (u : ℝ) : ∃ (k : ℤ) (a : ℝ), u = k * π + a ∧ a ∈ Ico (-(π / 2)) (π / 2) := by
  refine ⟨⌊(u + π / 2) / π⌋, u - ⌊(u + π / 2) / π⌋ * π, by ring, ?_⟩
  have h1 := Int.floor_le ((u + π / 2) / π)
  have h2 := Int.lt_floor_add_one ((u + π / 2) / π)
  rw [le_div_iff₀ pi_pos] at h1
  rw [div_lt_iff₀ pi_pos] at h2
  constructor <;> linarith

/-- A part of the equator is a shortest path if its longitude is not larger than `π` and than the one of any
pass. -/
theorem shortest_on_equator (hf : f < 1) (g : Geodesic) (hC : g.C = 0) {u v : ℝ} (huv : u ≤ v)
    (hπ : lon (ecc f) g.S g.C v - lon (ecc f) g.S g.C u ≤ π)
    (hturn : ∀ S, 0 < S → S < 1 →
      lon (ecc f) g.S g.C v - lon (ecc f) g.S g.C u ≤ turn (ecc f) S (northOf S)) {l : ℝ}
    (h : Linked f (g.point f u) (g.point f v) l) : g.length f v - g.length f u ≤ l := by
  have he := ecc_lt_one hf
  have hS1 := S_of_equator hC
  have hS : 0 < g.S := by rw [hS1]; exact one_pos
  have h0 : 0 ≤ lon (ecc f) g.S g.C v - lon (ecc f) g.S g.C u := by
    linarith [(strictMono_lon he g.circle hS).monotone huv]
  have hap := g.apart_point hf hS h0 hπ
  have hlat : ∀ σ, lat f (g.point f σ) = 0 := fun σ => by rw [g.lat_point hf, hC]; simp
  obtain ⟨S', h1, h2, h3, h4, _⟩ := lower_bound_even hf h (β := 0) (γ := 0)
    (Or.inl ⟨(hlat u).symm, (hlat v).symm⟩) (by simp)
  have h5 := bound_equator he (by rw [hap]; exact hturn) h1 (h2.trans (cos_le_one 0))
    (Λ := apart (g.point f u) (g.point f v))
  have e1 : ∀ σ, lon (ecc f) g.S g.C σ = g.length f σ := fun σ => by
    unfold lon Geodesic.length len
    refine intervalIntegral.integral_congr fun t _ => ?_
    rw [hS1, hC, show dd 0 t = 1 by unfold dd; ring]; ring
  rw [hap, e1, e1] at h5
  rw [hap, e1, e1] at h4
  exact h5.trans h4

/-- **Arcs of at most half a revolution** whose longitude is at most `π` are shortest paths. -/
theorem shortest_of_arc (hf : f < 1) (g : Geodesic) (hS : 0 < g.S) (hC : 0 < g.C) {u v : ℝ} (huv : u ≤ v)
    (hvu : v ≤ u + π) (hπ : lon (ecc f) g.S g.C v - lon (ecc f) g.S g.C u ≤ π) {l : ℝ}
    (h : Linked f (g.point f u) (g.point f v) l) : g.length f v - g.length f u ≤ l := by
  have he := ecc_lt_one hf
  have hmono := strictMono_lon he g.circle hS
  have h0 : 0 ≤ lon (ecc f) g.S g.C v - lon (ecc f) g.S g.C u := by linarith [hmono.monotone huv]
  have hap := g.apart_point hf hS h0 hπ
  obtain ⟨k, a, rfl, ha⟩ := exists_half_turn u
  obtain ⟨c, rfl⟩ : ∃ c, v = k * π + c := ⟨v - k * π, by ring⟩
  have hac : a ≤ c := by linarith
  have ha' : a ∈ Icc (-(π / 2)) (π / 2) := ⟨ha.1, ha.2.le⟩
  have hlon : lon (ecc f) g.S g.C (k * π + c) - lon (ecc f) g.S g.C (k * π + a) =
      lon (ecc f) g.S g.C c - lon (ecc f) g.S g.C a := by
    rw [lon_shift g.circle hS.le, lon_shift g.circle hS.le]; ring
  have hlen : g.length f (k * π + c) - g.length f (k * π + a) =
      len (ecc f) g.C c - len (ecc f) g.C a := by
    unfold Geodesic.length; rw [len_shift, len_shift]; ring
  rw [hlon] at hπ hap
  rw [hlen]
  rcases le_total c (π / 2) with hc | hc
  · have hs := g.lat_signs hf k a c
    refine direct_core he g.circle hS hC ha' ⟨by linarith [ha.1], hc⟩ rfl hπ
      fun β γ hβγ hsum => ?_
    rw [← hap]
    refine lower_bound_even hf h ?_ hsum
    rcases hβγ with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · exact hs
    · rcases hs with ⟨h1, h2⟩ | ⟨h1, h2⟩
      · right; rw [h1, h2]; exact ⟨rfl, rfl⟩
      · left; rw [h1, h2, neg_neg, neg_neg]; exact ⟨rfl, rfl⟩
  · -- The arc runs over a vertex
    have hturn : ∀ x, lon (ecc f) g.S g.C (π - x) =
        turn (ecc f) g.S g.C - lon (ecc f) g.S g.C x := fun x => by
      have := lon_mirror (e := ecc f) g.circle hS.le 1 x
      rw [turn_eq g.circle hS he]
      push_cast at this
      rw [one_mul, one_mul] at this; exact this
    have hc' : π - c ∈ Icc (-(π / 2)) (π / 2) := ⟨by linarith [ha.2], by linarith⟩
    have hs := g.lat_signs hf k a c
    have hsin : sin (π - c) = sin c := sin_pi_sub c
    have e1 : lon (ecc f) g.S g.C c = turn (ecc f) g.S g.C - lon (ecc f) g.S g.C (π - c) := by
      rw [hturn]; ring
    have e2 : len (ecc f) g.C c = half (ecc f) g.C - len (ecc f) g.C (π - c) := by
      have := len_mirror (ecc f) g.C 1 c
      push_cast at this
      rw [one_mul, one_mul] at this; rw [this]; ring
    have key := over_core (l := l) (Λ := lon (ecc f) g.S g.C c - lon (ecc f) g.S g.C a) he g.circle
      hS hC ha' hc' (by linarith) (by rw [e1]; ring) hπ fun hsum => by
        rw [hsin] at hsum ⊢
        obtain ⟨S', h1, h2, h3, h4, _⟩ := lower_bound_even hf h hs hsum
        rw [hap] at h4
        exact ⟨S', h1, h2, h3, h4⟩
    rw [e2]; linarith

/-- **Arcs whose longitude is at most `π`** are shortest paths on a prolate ellipsoid. -/
theorem shortest_of_lon (hf : f ≤ 0) (g : Geodesic) (hS : 0 < g.S) {u v : ℝ} (huv : u ≤ v)
    (hπ : lon (ecc f) g.S g.C v - lon (ecc f) g.S g.C u ≤ π) {l : ℝ}
    (h : Linked f (g.point f u) (g.point f v) l) : g.length f v - g.length f u ≤ l := by
  have hf1 : f < 1 := by linarith
  have he : ecc f ≤ 0 := by unfold ecc; nlinarith
  rcases g.C_nonneg.eq_or_lt with hC | hC
  · exact shortest_on_equator hf1 g hC.symm huv hπ (fun S h1 _ => hπ.trans (pi_le_turn he h1.le)) h
  · refine shortest_of_arc hf1 g hS hC huv ?_ hπ h
    by_contra hcon
    push Not at hcon
    have h1 := strictMono_lon (ecc_lt_one hf1) g.circle hS hcon
    have h2 := lon_shift (e := ecc f) g.circle hS.le 1 u
    have h3 := pi_le_turn (C := g.C) he hS.le
    rw [turn_eq g.circle hS (ecc_lt_one hf1)] at h3
    push_cast at h2
    rw [one_mul, one_mul, add_comm] at h2
    linarith

/-! ### Meridians -/

section meridian

variable {g : Geodesic}

lemma C_of_meridian (hS : g.S = 0) : g.C = 1 := by
  have := g.circle
  rw [hS] at this
  nlinarith [g.C_nonneg]

lemma action_meridian (he : e < 1) {β : ℝ} (hβ : β ∈ Icc (-(π / 2)) (π / 2)) :
    action e 0 β = len e 1 β := by
  have := action_eq he (S := 0) (C := 1) (by norm_num) le_rfl one_pos hβ
  rwa [one_mul, arcsin_sin hβ.1 hβ.2, zero_mul, sub_zero] at this

/-- The meridian is a shortest path between two points on the same side of the axis. -/
theorem meridian_direct (hf1 : f < 1) (hS : g.S = 0) (k : ℤ) {a c : ℝ}
    (ha : a ∈ Icc (-(π / 2)) (π / 2)) (hc : c ∈ Icc (-(π / 2)) (π / 2)) {l : ℝ}
    (h : Linked f (g.point f (k * π + a)) (g.point f (k * π + c)) l) :
    |g.length f (k * π + c) - g.length f (k * π + a)| ≤ l := by
  have he' : ecc f < 1 := ecc_lt_one hf1
  have hC := C_of_meridian hS
  obtain ⟨S', h0, _, _, _, h4⟩ := lower_bound hf1 h
  have h5 := h4 0 le_rfl h0
  rw [zero_mul, zero_add] at h5
  have hs := g.lat_signs hf1 k a c
  rw [hC, one_mul, one_mul, arcsin_sin ha.1 ha.2, arcsin_sin hc.1 hc.2] at hs
  have hlen : g.length f (k * π + c) - g.length f (k * π + a) =
      len (ecc f) 1 c - len (ecc f) 1 a := by
    unfold Geodesic.length; rw [hC, len_shift, len_shift]; ring
  rw [hlen, ← action_meridian he' ha, ← action_meridian he' hc]
  rcases hs with ⟨h1, h2⟩ | ⟨h1, h2⟩
  · rw [h1, h2]; exact h5
  · rw [h1, h2, action_neg, action_neg, show ∀ x y : ℝ, -x - -y = -(x - y) by intros; ring, abs_neg]
    exact h5

/-- The meridian over the pole is a shortest path if no other geodesic gains a longitude larger than
`π` between both latitudes. -/
theorem meridian_over (hf1 : f < 1) (hS : g.S = 0) (k : ℤ) {a c : ℝ}
    (ha : a ∈ Icc (-(π / 2)) (π / 2)) (hc : c ∈ Icc (-(π / 2)) (π / 2)) (hac : 0 ≤ a + c)
    (hπ : ∀ S, 0 < S → S < cos a → S < cos c → over (ecc f) S a c ≤ π) {l : ℝ}
    (h : Linked f (g.point f (k * π + a)) (g.point f (k * π + (π - c))) l) :
    g.length f (k * π + (π - c)) - g.length f (k * π + a) ≤ l := by
  have he' : ecc f < 1 := ecc_lt_one hf1
  have hC := C_of_meridian hS
  have hlen : g.length f (k * π + (π - c)) - g.length f (k * π + a) =
      half (ecc f) 1 - len (ecc f) 1 c - len (ecc f) 1 a := by
    have := len_mirror (ecc f) 1 1 c
    push_cast at this
    rw [one_mul, one_mul] at this
    unfold Geodesic.length; rw [hC, len_shift, len_shift, this]; ring
  have hs := g.lat_signs hf1 k a (π - c)
  rw [hC, one_mul, one_mul, sin_pi_sub, arcsin_sin ha.1 ha.2, arcsin_sin hc.1 hc.2] at hs
  have hsum : 0 ≤ sin a + sin c := by
    have : sin (-c) ≤ sin a :=
      sin_le_sin_of_le_of_le_pi_div_two (by linarith [hc.2]) ha.2 (by linarith)
    rw [sin_neg] at this; linarith
  obtain ⟨S', h1, h2, h3, h4, h5⟩ := lower_bound_even hf1 h hs hsum
  have h0 := h5 0 le_rfl h1
  rw [zero_mul, zero_add, action_meridian he' ha, action_meridian he' hc] at h0
  have hquart : len (ecc f) 1 (π / 2) = half (ecc f) 1 / 2 := len_quarter _ _
  -- The equality of the length and of the difference of the actions at a pole
  have pole : ∀ {t : ℝ}, t ∈ Icc (-(π / 2)) (π / 2) → 0 = cos t → t = π / 2 ∨ t = -(π / 2) := by
    intro t ht h6
    by_contra hcon
    push Not at hcon
    exact (cos_pos_of_mem_Ioo ⟨lt_of_le_of_ne ht.1 (Ne.symm hcon.2), lt_of_le_of_ne ht.2 hcon.1⟩).ne h6
  have hpole : a = π / 2 ∨ c = π / 2 →
      g.length f (k * π + (π - c)) - g.length f (k * π + a) ≤ l := by
    rintro (rfl | rfl)
    · have := neg_le_abs (len (ecc f) 1 c - len (ecc f) 1 (π / 2))
      rw [hlen]; rw [hquart] at this h0 ⊢; linarith
    · have := le_abs_self (len (ecc f) 1 (π / 2) - len (ecc f) 1 a)
      rw [hlen]; rw [hquart] at this h0 ⊢; linarith
  rcases (cos_nonneg_of_mem_Icc ha).eq_or_lt with ha0 | ha0
  · rcases pole ha ha0 with h6 | h6
    · exact hpole (Or.inl h6)
    · exact hpole (Or.inr (le_antisymm hc.2 (by linarith)))
  rcases (cos_nonneg_of_mem_Icc hc).eq_or_lt with hc0 | hc0
  · rcases pole hc hc0 with h6 | h6
    · exact hpole (Or.inr h6)
    · exact hpole (Or.inl (le_antisymm ha.2 (by linarith)))
  · -- Both points are on opposite sides of the axis
    have hap : apart (g.point f (k * π + a)) (g.point f (k * π + (π - c))) = π := by
      have h6 := cos_apart (g.point_mem hf1 (k * π + a)) (g.point_mem hf1 (k * π + (π - c)))
      have h7 : cos (lat f (g.point f (k * π + a))) = cos a ∧
          cos (lat f (g.point f (k * π + (π - c)))) = cos c := by
        rcases hs with ⟨h7, h8⟩ | ⟨h7, h8⟩
        · exact ⟨congrArg cos h7.symm, congrArg cos h8.symm⟩
        · constructor
          · have := congrArg cos h7; rw [cos_neg] at this; exact this.symm
          · have := congrArg cos h8; rw [cos_neg] at this; exact this.symm
      have h8 : cos (k * π + a) * cos (k * π + (π - c)) = -(cos a * cos c) := by
        rw [add_comm, cos_add_int_mul_pi, add_comm, cos_add_int_mul_pi, cos_pi_sub]
        have : ((-1 : ℝ) ^ k) * (-1) ^ k = 1 := by
          rw [← mul_zpow]; norm_num
        linear_combination (-(cos a * cos c)) * this
      rw [h7.1, h7.2, g.point_zero, g.point_zero, g.point_one, g.point_one] at h6
      simp only [Geodesic.angle, hS, mul_zero, zero_mul, sub_zero, add_zero] at h6
      have h9 : cos (apart (g.point f (k * π + a)) (g.point f (k * π + (π - c)))) = cos π := by
        apply mul_left_cancel₀ (mul_pos ha0 hc0).ne'
        rw [h6, cos_pi]
        linear_combination (cos g.node ^ 2 + sin g.node ^ 2) * h8 -
          (cos a * cos c) * sin_sq_add_cos_sq g.node
      exact injOn_cos ⟨apart_nonneg _ _, apart_le _ _⟩ ⟨pi_pos.le, le_rfl⟩ h9
    rw [hap] at h4
    have h6 := (bound_min_meridian he' ha hc hπ h1 h2 h3).trans h4
    refine le_trans (le_of_eq ?_) h6
    unfold bound
    have h7 : northOf 0 = 1 := by simp [northOf]
    rw [hlen, h7, action_meridian he' ha, action_meridian he' hc]; ring

end meridian

end Crossings
