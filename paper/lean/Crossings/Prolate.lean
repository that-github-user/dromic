import Crossings.North

/-!
# Prolate ellipsoids

The distance between two crossings and Karney's conjecture on prolate ellipsoids with `-1 ≤ f < 0`, on
which the axis is at most twice as long as the diameter of the equator. The last theorem,
`karney_conjecture`, combines this with the result of `Karney.lean` for oblate ellipsoids.
-/

open Real Set Filter Topology

namespace Crossings

/-! ### Meridians as rays -/

section meridians

variable {f β l s q c : ℝ} {g : Geodesic}

/-- **From a meridian to a ray.** -/
theorem Geodesic.exists_meridian_side (hf : f < 1) (g : Geodesic) (hS : g.S = 0) (q : ℝ)
    (hs : s = 1 ∨ s = -1) (hβ : 0 < cos β) (h : g.point f q = pt f β l) : ∃ s₂ : ℝ, (s₂ = 1 ∨ s₂ = -1) ∧
      ∀ τ, g.point f (q + s * τ) = pt f (β + s₂ * τ) l ∧
        s * (g.length f (q + s * τ) - g.length f q) = reach (ecc f) (s₂ * β) 0 τ := by
  obtain ⟨α, hK, hτ⟩ := g.exists_ray hf q (by rw [h, start_eq_pt]) hs
  have sα : sin α = 0 := by
    rw [hS, mul_zero] at hK
    exact (mul_eq_zero.1 hK).resolve_left hβ.ne'
  have cα : cos α = 1 ∨ cos α = -1 := by
    have h1 := sin_sq_add_cos_sq α
    rw [sα] at h1
    have h2 : (cos α - 1) * (cos α + 1) = 0 := by linear_combination h1
    rcases mul_eq_zero.1 h2 with h3 | h3
    · exact Or.inl (by linarith)
    · exact Or.inr (by linarith)
  rcases cα with h1 | h1
  · refine ⟨1, Or.inl rfl, fun τ => ?_⟩
    rw [(hτ τ).1, (hτ τ).2, ray_congr (α' := 0) (by rw [h1, cos_zero]) (by rw [sα, sin_zero]), ray_north,
      reach_congr (α' := 0) (by rw [h1, cos_zero]), one_mul, one_mul]
    exact ⟨rfl, rfl⟩
  · refine ⟨-1, Or.inr rfl, fun τ => ?_⟩
    have e1 : ray f β l (0 + π) τ = pt f (β + -1 * τ) l := by
      rw [ray_pi, ray_north]; congr 1; ring
    have e2 : reach (ecc f) β π τ = reach (ecc f) (-1 * β) 0 τ := by
      have := reach_reflect (e := ecc f) (β := β) (α := π) (τ := τ)
      rw [sub_self] at this
      rw [neg_one_mul]; exact this.symm
    rw [(hτ τ).1, (hτ τ).2, ray_congr (α' := 0 + π) (by rw [h1, zero_add, cos_pi])
      (by rw [sα, zero_add, sin_pi]), e1, reach_congr (α' := π) (by rw [h1, cos_pi]), e2]
    exact ⟨rfl, rfl⟩

/-- A shortest part of a meridian is at most half as long as the closed meridian. -/
lemma meridian_le_half (hf : f < 1) (hS : g.S = 0) (h : IsShortest f g q c) :
    |g.length f c - g.length f q| ≤ g.halfLength f := by
  have he := ecc_lt_one hf
  have hH : 0 < g.halfLength f := by
    have := strictMono_length hf g pi_pos
    unfold Geodesic.length at this
    rw [len_zero] at this
    exact this
  have key : ∀ {q c : ℝ}, q ≤ c → IsShortest f g q c → g.length f c - g.length f q ≤ g.halfLength f := by
    intro q c hqc h
    have p1 : g.point f (q + 2 * π) = g.point f q := by
      rw [meridian_eq_pt g hS, meridian_eq_pt g hS, pt_two_pi]
    have p2 : g.length f (q + 2 * π) = 2 * g.halfLength f + g.length f q := by
      have := len_shift (e := ecc f) (C := g.C) 2 q
      unfold Geodesic.length Geodesic.halfLength
      push_cast at this
      rw [← this]; congr 1; ring
    have h1 := Linked.geodesic g hf (q + 2 * π) c
    rw [p1] at h1
    have h2 := h _ h1
    have h3 := (strictMono_length hf g).monotone hqc
    rw [p2, abs_of_nonneg (by linarith)] at h2
    rcases abs_cases (g.length f c - (2 * g.halfLength f + g.length f q)) with ⟨h4, _⟩ | ⟨h4, _⟩ <;>
      rw [h4] at h2 <;> linarith
  rcases le_total q c with h1 | h1
  · rw [abs_of_nonneg (sub_nonneg.2 ((strictMono_length hf g).monotone h1))]; exact key h1 h
  · rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.2 ((strictMono_length hf g).monotone h1))]
    exact key h1 h.symm

end meridians

/-! ### The distance between two crossings -/

section distance

variable {f β l : ℝ} {g₁ g₂ : Geodesic}

lemma exists_place {x : Space} (hf : f < 1) (hx : x ∈ ellipsoid f) (h : 0 < x 0 ^ 2 + x 1 ^ 2) :
    ∃ β ∈ Ioo (-(π / 2)) (π / 2), ∃ l, x = pt f β l := by
  obtain ⟨l, hl⟩ := exists_coordinates hf hx
  rw [start_eq_pt] at hl
  have h1 := cos_lat_nonneg (f := f) x
  have h2 : cos (lat f x) ≠ 0 := fun h0 => by
    have k0 := congrFun (congrArg (·.ofLp) hl) 0
    have k1 := congrFun (congrArg (·.ofLp) hl) 1
    change x 0 = cos (lat f x) * cos l at k0
    change x 1 = cos (lat f x) * sin l at k1
    rw [k0, k1, h0] at h; simp at h
  refine ⟨lat f x, ⟨(neg_pi_div_two_le_arcsin _).lt_of_ne fun h3 => h2 ?_,
    (arcsin_le_pi_div_two _).lt_of_ne fun h3 => h2 ?_⟩, l, hl⟩
  · change -(π / 2) = lat f x at h3
    rw [← h3, cos_neg, cos_pi_div_two]
  · change lat f x = π / 2 at h3
    rw [h3, cos_pi_div_two]

lemma off_axis (g : Geodesic) (hS : 0 < g.S) (q : ℝ) : 0 < g.point f q 0 ^ 2 + g.point f q 1 ^ 2 := by
  rw [radius_sq]; exact dd_pos g.circle hS

/-- The arcs in the direction `s`. -/
lemma arc_eq {s q r : ℝ} (hs : s = 1 ∨ s = -1) : q + s * (s * (r - q)) = r := by
  rcases hs with rfl | rfl <;> ring

/-- One geodesic is not a meridian and the other one is. -/
lemma distance_mixed (hf0 : -1 ≤ f) (hf : f < 0) (h₁ : 0 < g₁.S) (h₂ : g₂.S = 0) {q₁ q₂ r₁ r₂ c₁ c₂ : ℝ}
    (hQ : g₁.point f q₁ = g₂.point f q₂) (hR : g₁.point f r₁ = g₂.point f r₂)
    (hQR : (q₁, q₂) ≠ (r₁, r₂)) (d₁ : 0 ≤ (c₁ - q₁) * (r₁ - q₁)) (d₂ : 0 ≤ (c₂ - q₂) * (r₂ - q₂))
    (H₁ : IsShortest f g₁ q₁ c₁) (H₂ : IsShortest f g₂ q₂ c₂) :
    |g₁.length f c₁ - g₁.length f q₁| + |g₂.length f c₂ - g₂.length f q₂| ≤
      |g₁.length f r₁ - g₁.length f q₁| + |g₂.length f r₂ - g₂.length f q₂| := by
  have hf1 : f < 1 := by linarith
  have hb : (1 - f) ^ 2 = 1 - ecc f := by unfold ecc; ring
  obtain ⟨β, hβ, l, hl⟩ := exists_place hf1 (g₁.point_mem hf1 q₁) (off_axis g₁ h₁ q₁)
  have cβ : 0 < cos β := cos_pos_of_mem_Ioo hβ
  obtain ⟨s₁, hs₁, x₁, y₁⟩ := exists_sign d₁
  obtain ⟨s₂, hs₂, x₂, y₂⟩ := exists_sign d₂
  obtain ⟨a, ha, -, k⟩ := g₁.exists_side hf1 h₁ q₁ hs₁ cβ (by rw [hl, pt_eq_spot cβ.le])
  obtain ⟨ν, hν, m⟩ := g₂.exists_meridian_side hf1 h₂ q₂ hs₂ cβ (by rw [← hQ, hl])
  have kr := k (s₁ * (r₁ - q₁))
  have kc := k (s₁ * (c₁ - q₁))
  have mr := m (s₂ * (r₂ - q₂))
  have mc := m (s₂ * (c₂ - q₂))
  rw [arc_eq hs₁] at kr kc
  rw [arc_eq hs₂] at mr mc
  rw [← signed_length hf1 g₁ hs₁ x₁, ← signed_length hf1 g₂ hs₂ x₂, ← signed_length hf1 g₁ hs₁ y₁,
    ← signed_length hf1 g₂ hs₂ y₂, kr.2.1, kc.2.1, mr.2, mc.2]
  -- The way to the cut point
  have w₁ : swing (ecc f) β a (s₁ * (c₁ - q₁)) ≤ π := by
    refine swing_le_of_shortest (l := l) hf cβ ha hs₁ fun D hD => ?_
    rw [← kc.2.1, signed_length hf1 g₁ hs₁ y₁]
    refine H₁ D ?_
    rw [hl, pt_eq_spot cβ.le, kc.1]; exact hD
  have w₂ : reach (ecc f) β a (s₁ * (c₁ - q₁)) ≤ cut (ecc f) β a := by
    have he : ecc f ≤ 0 := ecc_nonpos hf.le
    have hS := clairaut_pos cβ ha
    refine (mono_reach (ecc_lt_one hf1)).monotone ?_
    rw [← (strictMono_swing (e := ecc f) (ecc_lt_one hf1) hS).le_iff_le, swing_arcOn he hS]
    exact w₁
  have key := meridian_side_cut (l := l) (c := s₂ * (c₂ - q₂)) (τ₁ := s₁ * (r₁ - q₁))
    (τ₂ := s₂ * (r₂ - q₂)) hb (by linarith) (by linarith) hf hβ ha hs₁ hν x₁ x₂ (fun h0 => hQR ?_)
    (by rw [← mr.1, ← hR]; exact kr.1.symm) y₂ (fun D hD => ?_)
  · linarith
  · refine Prod.ext ?_ ?_
    · have := h0.1; rcases hs₁ with rfl | rfl <;> simp only <;> linarith
    · have := h0.2; rcases hs₂ with rfl | rfl <;> simp only <;> linarith
  · rw [← mc.2, signed_length hf1 g₂ hs₂ y₂]
    refine H₂ D ?_
    rw [← hQ, hl, mc.1]; exact hD

/-- **Distance between two crossings.** Let two different geodesics on a prolate ellipsoid with `-1 ≤ f < 0`
meet in the arcs `q₁`, `q₂` and in the arcs `r₁`, `r₂`. On each of them let an arc from the first crossing,
in the direction of the second one, be a shortest path. Then the lengths between both crossings are
together at least as long as these two arcs. -/
theorem distance_prolate (hf0 : -1 ≤ f) (hf : f < 0) (hne : g₁.track f ≠ g₂.track f)
    {q₁ q₂ r₁ r₂ c₁ c₂ : ℝ} (hQ : g₁.point f q₁ = g₂.point f q₂) (hR : g₁.point f r₁ = g₂.point f r₂)
    (hQR : (q₁, q₂) ≠ (r₁, r₂)) (d₁ : 0 ≤ (c₁ - q₁) * (r₁ - q₁)) (d₂ : 0 ≤ (c₂ - q₂) * (r₂ - q₂))
    (H₁ : IsShortest f g₁ q₁ c₁) (H₂ : IsShortest f g₂ q₂ c₂) :
    |g₁.length f c₁ - g₁.length f q₁| + |g₂.length f c₂ - g₂.length f q₂| ≤
      |g₁.length f r₁ - g₁.length f q₁| + |g₂.length f r₂ - g₂.length f q₂| := by
  have hf1 : f < 1 := by linarith
  have hb : (1 - f) ^ 2 = 1 - ecc f := by unfold ecc; ring
  rcases g₁.S_nonneg.eq_or_lt with h₁ | h₁ <;> rcases g₂.S_nonneg.eq_or_lt with h₂ | h₂
  · exact (add_le_add (meridian_le_half hf1 h₁.symm H₁) (meridian_le_half hf1 h₂.symm H₂)).trans
      (distance_of_meridians hf1 h₁.symm h₂.symm hne hQ hR hQR)
  · have := distance_mixed hf0 hf h₂ h₁.symm hQ.symm hR.symm (fun h => hQR (by
      simp only [Prod.mk.injEq] at h ⊢; exact ⟨h.2, h.1⟩)) d₂ d₁ H₂ H₁
    linarith
  · exact distance_mixed hf0 hf h₁ h₂.symm hQ hR hQR d₁ d₂ H₁ H₂
  -- Both geodesics are not meridians
  obtain ⟨β, hβ, l, hl⟩ := exists_place hf1 (g₁.point_mem hf1 q₁) (off_axis g₁ h₁ q₁)
  have cβ : 0 < cos β := cos_pos_of_mem_Ioo hβ
  obtain ⟨s₁, hs₁, x₁, y₁⟩ := exists_sign d₁
  obtain ⟨s₂, hs₂, x₂, y₂⟩ := exists_sign d₂
  obtain ⟨a₁, ha₁, -, k₁⟩ := g₁.exists_side hf1 h₁ q₁ hs₁ cβ (by rw [hl, pt_eq_spot cβ.le])
  obtain ⟨a₂, ha₂, -, k₂⟩ := g₂.exists_side hf1 h₂ q₂ hs₂ cβ (by rw [← hQ, hl, pt_eq_spot cβ.le])
  -- The way to the cut point
  have way : ∀ {g : Geodesic} {q c s a : ℝ}, a ∈ Ioo 0 π → (s = 1 ∨ s = -1) → 0 ≤ s * (c - q) →
      g.point f q = pt f β l → (∀ τ, g.point f (q + s * τ) = spot f (rise β a τ)
        (l + s * swing (ecc f) β a τ) ∧ s * (g.length f (q + s * τ) - g.length f q) = reach (ecc f) β a τ ∧
          s * (lon (ecc f) g.S g.C (q + s * τ) - lon (ecc f) g.S g.C q) = swing (ecc f) β a τ) →
      IsShortest f g q c → |g.length f c - g.length f q| ≤ cut (ecc f) β a := by
    intro g q c s a ha hs hc hq k H
    have kc := k (s * (c - q))
    rw [arc_eq hs] at kc
    rw [← signed_length hf1 g hs hc, kc.2.1]
    have he : ecc f ≤ 0 := ecc_nonpos hf.le
    have hS := clairaut_pos cβ ha
    refine (mono_reach (ecc_lt_one hf1)).monotone ?_
    rw [← (strictMono_swing (e := ecc f) (ecc_lt_one hf1) hS).le_iff_le, swing_arcOn he hS]
    refine swing_le_of_shortest (l := l) hf cβ ha hs fun D hD => ?_
    rw [← kc.2.1, signed_length hf1 g hs hc]
    refine H D ?_
    rw [hq, pt_eq_spot cβ.le, kc.1]; exact hD
  have w₁ := way ha₁ hs₁ y₁ hl k₁ H₁
  have w₂ := way ha₂ hs₂ y₂ (by rw [← hQ, hl]) k₂ H₂
  have kr₁ := k₁ (s₁ * (r₁ - q₁))
  have kr₂ := k₂ (s₂ * (r₂ - q₂))
  rw [arc_eq hs₁] at kr₁
  rw [arc_eq hs₂] at kr₂
  rw [← signed_length hf1 g₁ hs₁ x₁, ← signed_length hf1 g₂ hs₂ x₂, kr₁.2.1, kr₂.2.1]
  have key := sides_cut (l := l) hb (by linarith) (by linarith) hf.le cβ ha₁ ha₂ hs₁ hs₂ x₁ x₂ (fun h0 => hne ?_)
    (fun h0 => hQR ?_) (by unfold place; rw [← kr₁.1, ← kr₂.1]; exact hR)
  · linarith
  · -- The same ray belongs to the same geodesic
    obtain ⟨rfl, rfl⟩ := h0
    have sub : ∀ {g g' : Geodesic} {q q' : ℝ}, (∀ τ, g.point f (q + s₁ * τ) = g'.point f (q' + s₁ * τ)) →
        g.track f ⊆ g'.track f := by
      rintro g g' q q' h _ ⟨σ, rfl⟩
      refine ⟨q' + s₁ * (s₁ * (σ - q)), ?_⟩
      rw [← h, arc_eq hs₁]
    exact Subset.antisymm (sub fun τ => by rw [(k₁ τ).1, (k₂ τ).1]) (sub fun τ => by rw [(k₁ τ).1, (k₂ τ).1])
  · refine Prod.ext ?_ ?_
    · have := h0.1; rcases hs₁ with rfl | rfl <;> simp only <;> linarith
    · have := h0.2; rcases hs₂ with rfl | rfl <;> simp only <;> linarith

/-- The same bound with the places of the cut points: `c₁` and `c₂` are the arcs at which the longitude has
changed by `π` in the direction of the other crossing. -/
theorem distance_prolate_of_lon (hf0 : -1 ≤ f) (hf : f < 0) (h1 : 0 < g₁.S) (h2 : 0 < g₂.S)
    (hne : g₁.track f ≠ g₂.track f) {q₁ q₂ r₁ r₂ c₁ c₂ : ℝ} (hQ : g₁.point f q₁ = g₂.point f q₂)
    (hR : g₁.point f r₁ = g₂.point f r₂) (hQR : (q₁, q₂) ≠ (r₁, r₂))
    (d₁ : 0 ≤ (c₁ - q₁) * (r₁ - q₁)) (d₂ : 0 ≤ (c₂ - q₂) * (r₂ - q₂))
    (e₁ : |lon (ecc f) g₁.S g₁.C c₁ - lon (ecc f) g₁.S g₁.C q₁| = π)
    (e₂ : |lon (ecc f) g₂.S g₂.C c₂ - lon (ecc f) g₂.S g₂.C q₂| = π) :
    |g₁.length f c₁ - g₁.length f q₁| + |g₂.length f c₂ - g₂.length f q₂| ≤
      |g₁.length f r₁ - g₁.length f q₁| + |g₂.length f r₂ - g₂.length f q₂| :=
  distance_prolate hf0 hf hne hQ hR hQR d₁ d₂ (isShortest_of_lon hf.le g₁ h1 e₁.le)
    (isShortest_of_lon hf.le g₂ h2 e₂.le)

end distance

/-! ### Segments that are the only shortest paths -/

section only

variable {f u v q e s : ℝ} {g : Geodesic}

/-- The only shortest path changes its longitude by less than `π`, because the mirror image of a part with
the change `π` would be another path of the same length. -/
theorem OnlyShortest.lon_lt (hf : f ≤ 0) (hO : OnlyShortest f g u v) (huv : u ≤ v) (hS : 0 < g.S) :
    lon (ecc f) g.S g.C v - lon (ecc f) g.S g.C u < π := by
  have hf1 : f < 1 := by linarith
  have hb : 0 < 1 - f := by linarith
  have he : ecc f ≤ 0 := ecc_nonpos hf
  have he1 := ecc_lt_one hf1
  have hpi := pi_pos
  by_contra hcon
  push Not at hcon
  have mL := strictMono_length hf1 g
  -- The place `w` at which the longitude has changed by `π`
  have cL : Continuous (lon (ecc f) g.S g.C) :=
    continuous_iff_continuousAt.2 fun t => (hasDerivAt_lon g.circle hS.le t).continuousAt
  obtain ⟨w, hw, hw'⟩ := intermediate_value_Icc huv cL.continuousOn
    (show lon (ecc f) g.S g.C u + π ∈ Icc _ _ from ⟨by linarith, by linarith⟩)
  have huw : u < w := by
    refine hw.1.lt_of_ne fun h => ?_
    rw [← h] at hw'; linarith
  -- The mirror image of the way back to `u`
  obtain ⟨β, hβ, l, hl⟩ := exists_place hf1 (g.point_mem hf1 w) (off_axis g hS w)
  have cβ : 0 < cos β := cos_pos_of_mem_Ioo hβ
  rw [pt_eq_spot cβ.le] at hl
  obtain ⟨a, ha, -, k⟩ := g.exists_side hf1 hS w (Or.inr rfl) cβ hl
  obtain ⟨g', q', -, k'⟩ := exists_geodesic_side hf1 cβ ha l (Or.inl rfl)
  have hSa := clairaut_pos cβ ha
  have mono := strictMono_swing (e := ecc f) (β := β) (α := a) he1 hSa
  have mr := mono_reach (β := β) (a := a) he1
  have ku := k (w - u)
  rw [show w + -1 * (w - u) = u by ring] at ku
  have su : swing (ecc f) β a (w - u) = π := by rw [← ku.2.2, hw']; ring
  obtain ⟨A, mA, hA⟩ := exists_path hf g' q' (Or.inl rfl)
  obtain ⟨B, mB, hB⟩ := exists_path hf g w (Or.inl rfl)
  have hA' : ∀ τ, A (reach (ecc f) β a τ / (1 - f)) = place f β l 1 a τ := fun τ => by
    have := hA (q' + 1 * τ)
    rw [(k' τ).2.1, (k' τ).1] at this
    exact this
  have ru : reach (ecc f) β a (w - u) = g.length f w - g.length f u := by rw [← ku.2.1]; ring
  have pos : 0 < g.length f w - g.length f u := by linarith [mL huw]
  obtain ⟨φ, hφ, hφm, hφ0, hφA, -⟩ := joined_follow (p := (g.length f w - g.length f u) / (1 - f))
    (c := (g.length f v - g.length f w) / (1 - f)) hf hO huv hw mA mB
    (by have := hA' 0; rwa [reach_zero, zero_div, place_start, ← hl] at this)
    (by have := hB w; rwa [sub_self, mul_zero, zero_div] at this)
    (div_nonneg pos.le hb.le) (div_nonneg (by linarith [mL.monotone hw.2]) hb.le)
    (by
      rw [← ru, hA', ku.1]
      unfold place
      rw [su]
      exact spot_congr (k := 1) (by push_cast; ring))
    (by have := hB v; rwa [one_mul] at this) (by field_simp; ring)
  -- Close to `w` both have different longitudes
  have t1 : Tendsto (fun τ => reach (ecc f) β a τ / (1 - f)) (𝓝[>] 0) (𝓝[≥] 0) := by
    refine tendsto_nhdsWithin_iff.2 ⟨?_, ?_⟩
    · have h1 : Continuous fun τ => reach (ecc f) β a τ / (1 - f) :=
        (continuous_iff_continuousAt.2 fun t => (hasDerivAt_reach_arc t).continuousAt).div_const _
      have := (h1.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
      rwa [reach_zero, zero_div] at this
    · filter_upwards [self_mem_nhdsWithin] with τ hτ
      have := mr hτ
      rw [reach_zero] at this
      exact div_nonneg this.le hb.le
  have t2 : Tendsto (fun t => φ (-t)) (𝓝[≥] 0) (𝓝 w) := by
    have h1 : ContinuousWithinAt φ (Iic 0) 0 := by
      have k0 : (0 : ℝ) ∈ Icc (-((g.length f w - g.length f u) / (1 - f)))
          ((g.length f v - g.length f w) / (1 - f)) :=
        ⟨by linarith [div_pos pos hb], div_nonneg (by linarith [mL.monotone hw.2]) hb.le⟩
      exact (hφ 0 k0).mono_of_mem_nhdsWithin
        (Icc_mem_nhdsLE_of_mem ⟨by linarith [div_pos pos hb], k0.2⟩)
    have h2 : Tendsto (fun t : ℝ => -t) (𝓝[≥] 0) (𝓝[≤] 0) := by
      refine tendsto_nhdsWithin_iff.2 ⟨?_, ?_⟩
      · have := (continuous_neg (G := ℝ)).tendsto 0
        rw [neg_zero] at this
        exact this.mono_left nhdsWithin_le_nhds
      · filter_upwards [self_mem_nhdsWithin] with t ht
        exact neg_nonpos.2 (show (0 : ℝ) ≤ t from ht)
    have h3 := h1.tendsto.comp h2
    rwa [hφ0] at h3
  have t3 : Tendsto (fun τ => swing (ecc f) β a τ + swing (ecc f) β a (w - φ (-(reach (ecc f) β a τ / (1 - f)))))
      (𝓝[>] 0) (𝓝 0) := by
    have cs := continuous_swing (e := ecc f) hSa
    have h1 := (cs.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
    have h2 : Tendsto (fun τ => w - φ (-(reach (ecc f) β a τ / (1 - f)))) (𝓝[>] 0) (𝓝 0) := by
      have := (t2.comp t1).const_sub w
      rwa [sub_self] at this
    have h3 := h1.add ((cs.tendsto 0).comp h2)
    rwa [swing_zero, add_zero] at h3
  have near : ∀ᶠ τ in 𝓝[>] (0 : ℝ), τ ∈ Ioo 0 (w - u) := Ioo_mem_nhdsGT (by linarith)
  obtain ⟨τ, h1, h2⟩ := (near.and (t3.eventually (gt_mem_nhds (show (0 : ℝ) < 2 * π by linarith)))).exists
  have h3 : 0 < reach (ecc f) β a τ / (1 - f) := by
    have := mr h1.1
    rw [reach_zero] at this
    exact div_pos this hb
  have h4 : reach (ecc f) β a τ / (1 - f) ≤ (g.length f w - g.length f u) / (1 - f) := by
    rw [← ru]; exact div_le_div_of_nonneg_right (mr.monotone h1.2.le) hb.le
  have c0 : 0 ≤ (g.length f v - g.length f w) / (1 - f) :=
    div_nonneg (by linarith [mL.monotone hw.2]) hb.le
  have h5 : φ (-(reach (ecc f) β a τ / (1 - f))) ≤ w := by
    rw [← hφ0]
    exact hφm ⟨by linarith, by linarith⟩ ⟨by linarith, c0⟩ (by linarith)
  have h6 := hφA _ ⟨h3.le, h4⟩
  have h7 := (k (w - φ (-(reach (ecc f) β a τ / (1 - f))))).1
  rw [show w + -1 * (w - φ (-(reach (ecc f) β a τ / (1 - f)))) = φ (-(reach (ecc f) β a τ / (1 - f)))
    by ring] at h7
  rw [hA', h7] at h6
  obtain ⟨-, n, hn⟩ := (spot_eq_iff hf1 (height_sq cβ ha)).1 h6
  have x1 : 0 < swing (ecc f) β a τ := by have := mono h1.1; rwa [swing_zero] at this
  have x2 : 0 ≤ swing (ecc f) β a (w - φ (-(reach (ecc f) β a τ / (1 - f)))) := by
    have := mono.monotone (sub_nonneg.2 h5); rwa [swing_zero] at this
  have x3 : 2 * π * n = swing (ecc f) β a τ + swing (ecc f) β a (w - φ (-(reach (ecc f) β a τ / (1 - f)))) := by
    linarith
  have n1 : (0 : ℝ) < n := by
    by_contra hneg
    push Not at hneg
    have := mul_nonpos_of_nonneg_of_nonpos (show 0 ≤ 2 * π by linarith) hneg
    linarith
  have n2 : (n : ℝ) < 1 := by
    by_contra hneg
    push Not at hneg
    have := mul_le_mul_of_nonneg_left hneg (show 0 ≤ 2 * π by linarith)
    linarith
  have n3 : 0 < n := by exact_mod_cast n1
  have n4 : n < 1 := by exact_mod_cast n2
  omega

/-- The only shortest path on a meridian is shorter than half of the closed meridian. -/
theorem OnlyShortest.meridian_lt (hf : f < 1) (hO : OnlyShortest f g u v) (hS : g.S = 0) : v < u + π := by
  have hC : 0 < g.C := by
    refine g.C_nonneg.lt_of_ne fun h => ?_
    have := g.circle
    rw [hS, ← h] at this; norm_num at this
  by_contra hcon
  push Not at hcon
  have hpi := pi_pos
  rcases hcon.eq_or_lt with h1 | h1
  · by_cases h0 : cos u = 0
    · rw [← h1] at hO; exact not_onlyShortest_of_pole hf hS h0 hO
    · exact not_onlyShortest hf hC le_rfl hcon h0 hO
  · -- A place close to `u` that is not a pole
    by_cases h0 : cos u = 0
    · have hp : 0 < min 1 (v - u - π) := lt_min one_pos (by linarith)
      have hp' : min 1 (v - u - π) < π := (min_le_left _ _).trans_lt (by linarith [two_le_pi])
      refine not_onlyShortest (w := u + min 1 (v - u - π)) hf hC (by linarith)
        (by linarith [min_le_right 1 (v - u - π)]) ?_ hO
      have hs : sin u ≠ 0 := fun hs => by
        have := sin_sq_add_cos_sq u
        rw [h0, hs] at this; norm_num at this
      rw [cos_add, h0, zero_mul, zero_sub, neg_ne_zero]
      exact mul_ne_zero hs (sin_pos_of_pos_of_lt_pi hp hp').ne'
    · exact not_onlyShortest hf hC le_rfl hcon h0 hO

/-- If the longitude of a segment changes by less than `π`, a shortest path leads beyond each of its ends. -/
lemma extend_of_lon (hf : f ≤ 0) (h1 : lon (ecc f) g.S g.C v - lon (ecc f) g.S g.C u < π)
    (hS : 0 < g.S) (hq : q ∈ Icc u v)
    (he : e ∈ Icc u v) (hs : s = 1 ∨ s = -1) (hse : 0 ≤ s * (e - q)) : ∃ c, 0 ≤ s * (c - q) ∧
      IsShortest f g q c ∧ s * (g.length f e - g.length f q) < s * (g.length f c - g.length f q) := by
  have hf1 : f < 1 := by linarith
  have ss : s * s = 1 := by rcases hs with rfl | rfl <;> norm_num
  have as : |s| = 1 := by rcases hs with rfl | rfl <;> simp
  have mono := strictMono_lon (e := ecc f) (ecc_lt_one hf1) g.circle hS
  have h2 : |lon (ecc f) g.S g.C e - lon (ecc f) g.S g.C q| < π := by
    have k1 := mono.monotone hq.1
    have k2 := mono.monotone hq.2
    have k3 := mono.monotone he.1
    have k4 := mono.monotone he.2
    rw [abs_lt]; constructor <;> linarith
  have cL : Continuous (lon (ecc f) g.S g.C) :=
    continuous_iff_continuousAt.2 fun t => (hasDerivAt_lon g.circle hS.le t).continuousAt
  have h3 : Tendsto (fun x => |lon (ecc f) g.S g.C (e + s * x) - lon (ecc f) g.S g.C q|) (𝓝[>] 0)
      (𝓝 |lon (ecc f) g.S g.C e - lon (ecc f) g.S g.C q|) := by
    have k1 : Continuous fun x => |lon (ecc f) g.S g.C (e + s * x) - lon (ecc f) g.S g.C q| := by fun_prop
    have := (k1.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
    rwa [mul_zero, add_zero] at this
  obtain ⟨x, hx, hx0⟩ := ((h3.eventually (gt_mem_nhds h2)).and self_mem_nhdsWithin).exists
  have x0 : (0 : ℝ) < x := hx0
  refine ⟨e + s * x, ?_, isShortest_of_lon hf g hS hx.le, ?_⟩
  · have : s * (e + s * x - q) = s * (e - q) + s * s * x := by ring
    rw [this, ss]; linarith
  · have mL := strictMono_length hf1 g
    rcases hs with rfl | rfl
    · have := mL (show e < e + 1 * x by linarith); linarith
    · have := mL (show e + -1 * x < e by linarith); linarith

/-- **The only shortest paths.** A segment of a geodesic that is not a meridian is the only shortest path
between its ends if and only if its longitude changes by less than `π`. -/
theorem onlyShortest_iff (hf : f ≤ 0) (hS : 0 < g.S) (huv : u ≤ v) :
    OnlyShortest f g u v ↔ lon (ecc f) g.S g.C v - lon (ecc f) g.S g.C u < π := by
  refine ⟨fun h => h.lon_lt hf huv hS, fun h => ?_⟩
  obtain ⟨c, h1, h2, h3⟩ := extend_of_lon (q := u) (e := v) hf h hS (left_mem_Icc.2 huv)
    (right_mem_Icc.2 huv) (Or.inl rfl) (by linarith)
  have mL := strictMono_length (f := f) (by linarith) g
  exact h2.onlyShortest hf huv (mL.lt_iff_lt.1 (by linarith))

/-- **Cut points on prolate ellipsoids.** A segment of a geodesic that is not a meridian is a shortest path
between its ends if and only if its longitude changes by at most `π`. -/
theorem isShortest_iff_lon (hf : f ≤ 0) (hS : 0 < g.S) : IsShortest f g u v ↔
    |lon (ecc f) g.S g.C v - lon (ecc f) g.S g.C u| ≤ π := by
  refine ⟨fun h => ?_, isShortest_of_lon hf g hS⟩
  have he := ecc_lt_one (f := f) (by linarith)
  have mono := strictMono_lon he g.circle hS
  have cont : Continuous (lon (ecc f) g.S g.C) :=
    continuous_iff_continuousAt.2 fun x => (hasDerivAt_lon g.circle hS.le x).continuousAt
  have key : ∀ {u v : ℝ}, u ≤ v → IsShortest f g u v →
      lon (ecc f) g.S g.C v - lon (ecc f) g.S g.C u ≤ π := by
    intro u v huv h
    by_contra hcon
    push Not at hcon
    obtain ⟨x, hx, hxl⟩ := intermediate_value_Icc huv cont.continuousOn
      (show lon (ecc f) g.S g.C u + π ∈ _ from ⟨by linarith [pi_pos], by linarith⟩)
    have hxv : x < v := by rw [← mono.lt_iff_lt, hxl]; linarith
    have := (onlyShortest_iff hf hS hx.1).1 (h.onlyShortest hf hx.1 hxv)
    linarith
  rcases le_total u v with h1 | h1
  · rw [abs_of_nonneg (by linarith [mono.monotone h1])]; exact key h1 h
  · rw [abs_sub_comm, abs_of_nonneg (by linarith [mono.monotone h1])]; exact key h1 h.symm

end only

/-! ### Karney's conjecture -/

section karney

variable {f : ℝ} {g₁ g₂ : Geodesic}

/-- **Karney's conjecture for prolate ellipsoids** with `-1 ≤ f < 0`. Let two segments of different
geodesics meet in the arcs `q₁` and `q₂`, and let each of them be the only shortest path between its ends.
Then this crossing is closer to the midpoints of the segments than every other crossing of both
geodesics. -/
theorem karney_prolate (hf0 : -1 ≤ f) (hf : f < 0) (hne : g₁.track f ≠ g₂.track f)
    {u₁ v₁ u₂ v₂ q₁ q₂ r₁ r₂ : ℝ} (O₁ : OnlyShortest f g₁ u₁ v₁) (O₂ : OnlyShortest f g₂ u₂ v₂)
    (hq₁ : q₁ ∈ Icc u₁ v₁) (hq₂ : q₂ ∈ Icc u₂ v₂) (hQ : g₁.point f q₁ = g₂.point f q₂)
    (hR : g₁.point f r₁ = g₂.point f r₂) (hQR : (q₁, q₂) ≠ (r₁, r₂)) :
    g₁.fromMidpoint f u₁ v₁ q₁ + g₂.fromMidpoint f u₂ v₂ q₂ <
      g₁.fromMidpoint f u₁ v₁ r₁ + g₂.fromMidpoint f u₂ v₂ r₂ := by
  have hf1 : f < 1 := by linarith
  obtain ⟨s₁, e₁, o₁, hs₁, j₁, a₁, b₁, c₁, i₁⟩ := exists_end (r := r₁) hq₁
  obtain ⟨s₂, e₂, o₂, hs₂, j₂, a₂, b₂, c₂, i₂⟩ := exists_end (r := r₂) hq₂
  have nonneg : ∀ {g : Geodesic} {s q r : ℝ}, (s = 1 ∨ s = -1) → 0 ≤ s * (r - q) →
      0 ≤ s * (g.length f r - g.length f q) := fun {g s q r} hs h => by
    rw [signed_length hf1 g hs h]; exact abs_nonneg _
  have w₁ := midpoint_step (r := r₁) j₁ (nonneg (g := g₁) hs₁ b₁) (nonneg (g := g₁) hs₁ c₁)
  have w₂ := midpoint_step (r := r₂) j₂ (nonneg (g := g₂) hs₂ b₂) (nonneg (g := g₂) hs₂ c₂)
  have same : ∀ {s c q r : ℝ}, (s = 1 ∨ s = -1) → 0 ≤ s * (c - q) → 0 ≤ s * (r - q) →
      0 ≤ (c - q) * (r - q) := fun {s c q r} hs h h' => by
    have := mul_nonneg h h'
    rcases hs with rfl | rfl <;> linarith
  -- The distance theorem for longer arcs
  have apply : ∀ {c c' : ℝ}, 0 ≤ s₁ * (c - q₁) → 0 ≤ s₂ * (c' - q₂) → IsShortest f g₁ q₁ c →
      IsShortest f g₂ q₂ c' → s₁ * (g₁.length f c - g₁.length f q₁) + s₂ * (g₂.length f c' - g₂.length f q₂) ≤
        s₁ * (g₁.length f r₁ - g₁.length f q₁) + s₂ * (g₂.length f r₂ - g₂.length f q₂) := by
    intro c c' k k' H H'
    have := distance_prolate hf0 hf hne hQ hR hQR (same hs₁ k a₁) (same hs₂ k' a₂) H H'
    rwa [← signed_length hf1 g₁ hs₁ k, ← signed_length hf1 g₂ hs₂ k', ← signed_length hf1 g₁ hs₁ a₁,
      ← signed_length hf1 g₂ hs₂ a₂] at this
  have p₁ := (O₁.isShortest hf1 (hq₁.1.trans hq₁.2)).part hf1 hq₁ i₁
  have p₂ := (O₂.isShortest hf1 (hq₂.1.trans hq₂.2)).part hf1 hq₂ i₂
  rcases g₁.S_nonneg.eq_or_lt with h₁ | h₁
  · rcases g₂.S_nonneg.eq_or_lt with h₂ | h₂
    · -- Two meridians meet at the poles
      have hd := distance_of_meridians hf1 h₁.symm h₂.symm hne hQ hR hQR
      rw [← signed_length hf1 g₁ hs₁ a₁, ← signed_length hf1 g₂ hs₂ a₂] at hd
      have short : ∀ {g : Geodesic} {u v q s e : ℝ}, OnlyShortest f g u v → g.S = 0 → q ∈ Icc u v →
          e ∈ Icc u v → (s = 1 ∨ s = -1) → s * (g.length f e - g.length f q) < g.halfLength f := by
        intro g u v q s e hO hS hq he hs
        have h1 := hO.meridian_lt hf1 hS
        have mL := strictMono_length hf1 g
        have h2 : g.length f (u + π) = g.halfLength f + g.length f u := by
          have := len_shift (e := ecc f) (C := g.C) 1 u
          unfold Geodesic.length Geodesic.halfLength
          push_cast at this
          rw [show u + π = 1 * π + u by ring, this]; ring
        have h3 := mL h1
        have k1 := mL.monotone hq.1
        have k2 := mL.monotone hq.2
        have k3 := mL.monotone he.1
        have k4 := mL.monotone he.2
        rcases hs with rfl | rfl <;> linarith
      linarith [short O₁ h₁.symm hq₁ i₁ hs₁, short O₂ h₂.symm hq₂ i₂ hs₂]
    · obtain ⟨c, k1, k2, k3⟩ := extend_of_lon hf.le (O₂.lon_lt hf.le (hq₂.1.trans hq₂.2) h₂) h₂ hq₂ i₂ hs₂ b₂
      linarith [apply b₁ k1 p₁ k2]
  · obtain ⟨c, k1, k2, k3⟩ := extend_of_lon hf.le (O₁.lon_lt hf.le (hq₁.1.trans hq₁.2) h₁) h₁ hq₁ i₁ hs₁ b₁
    linarith [apply k1 b₂ k2 p₂]

/-- **Karney's conjecture without shortest paths.** The same is true for two segments of geodesics that are
not meridians if the longitude of each of them changes by less than `π`. -/
theorem karney_of_lon (hf0 : -1 ≤ f) (hf : f < 0) (h₁ : 0 < g₁.S) (h₂ : 0 < g₂.S)
    (hne : g₁.track f ≠ g₂.track f) {u₁ v₁ u₂ v₂ q₁ q₂ r₁ r₂ : ℝ}
    (w₁ : lon (ecc f) g₁.S g₁.C v₁ - lon (ecc f) g₁.S g₁.C u₁ < π)
    (w₂ : lon (ecc f) g₂.S g₂.C v₂ - lon (ecc f) g₂.S g₂.C u₂ < π)
    (hq₁ : q₁ ∈ Icc u₁ v₁) (hq₂ : q₂ ∈ Icc u₂ v₂) (hQ : g₁.point f q₁ = g₂.point f q₂)
    (hR : g₁.point f r₁ = g₂.point f r₂) (hQR : (q₁, q₂) ≠ (r₁, r₂)) :
    g₁.fromMidpoint f u₁ v₁ q₁ + g₂.fromMidpoint f u₂ v₂ q₂ <
      g₁.fromMidpoint f u₁ v₁ r₁ + g₂.fromMidpoint f u₂ v₂ r₂ :=
  karney_prolate hf0 hf hne ((onlyShortest_iff hf.le h₁ (hq₁.1.trans hq₁.2)).2 w₁)
    ((onlyShortest_iff hf.le h₂ (hq₂.1.trans hq₂.2)).2 w₂) hq₁ hq₂ hQ hR hQR

/-- **Karney's conjecture.** Let two segments of different geodesics on an ellipsoid of revolution with
`-1 ≤ f < 1` meet in the arcs `q₁` and `q₂`, and let each of them be the only shortest path between its
ends. Then this crossing is closer to the midpoints of the segments than every other crossing of both
geodesics. -/
theorem karney_conjecture (hf0 : -1 ≤ f) (hf : f < 1) (hne : g₁.track f ≠ g₂.track f)
    {u₁ v₁ u₂ v₂ q₁ q₂ r₁ r₂ : ℝ} (O₁ : OnlyShortest f g₁ u₁ v₁) (O₂ : OnlyShortest f g₂ u₂ v₂)
    (hq₁ : q₁ ∈ Icc u₁ v₁) (hq₂ : q₂ ∈ Icc u₂ v₂) (hQ : g₁.point f q₁ = g₂.point f q₂)
    (hR : g₁.point f r₁ = g₂.point f r₂) (hQR : (q₁, q₂) ≠ (r₁, r₂)) :
    g₁.fromMidpoint f u₁ v₁ q₁ + g₂.fromMidpoint f u₂ v₂ q₂ <
      g₁.fromMidpoint f u₁ v₁ r₁ + g₂.fromMidpoint f u₂ v₂ r₂ := by
  rcases le_or_gt 0 f with h | h
  · exact karney h hf hne O₁ O₂ hq₁ hq₂ hQ hR hQR
  · exact karney_prolate hf0 h hne O₁ O₂ hq₁ hq₂ hQ hR hQR

end karney

end Crossings
