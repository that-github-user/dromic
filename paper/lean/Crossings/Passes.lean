import Crossings.Spot

/-!
# Which passes cross

A pass is the part of a geodesic between two successive crossings of the equator. Two passes through the same
hemisphere of an oblate ellipsoid cross if and only if their ends interlace on the equator, and then they
cross once.
-/

open Real Set Filter Topology

namespace Crossings

namespace Pair

variable {e S₁ C₁ S₂ C₂ t : ℝ} (p : Pair e S₁ C₁ S₂ C₂)
include p

omit p in
@[simp] lemma rho_zero : rho C₁ C₂ 0 = 0 := by simp [rho]

omit p in
@[simp] lemma rho_pi : rho C₁ C₂ π = 0 := by simp [rho]

omit p in
lemma rho_sub_pi (t : ℝ) : rho C₁ C₂ (t - π) = -rho C₁ C₂ t := by
  unfold rho; rw [sin_sub_pi, mul_neg, arcsin_neg]

lemma continuous_gap : Continuous (gap e S₁ C₁ S₂ C₂) :=
  continuous_iff_continuousAt.2 fun t => (p.hasDerivAt_gap t).continuousAt

omit p in
lemma gap_zero : gap e S₁ C₁ S₂ C₂ 0 = 0 := by unfold gap; simp [lon_zero]

lemma gap_pi : gap e S₁ C₁ S₂ C₂ π = turn e S₂ C₂ := by
  unfold gap; rw [rho_pi, lon_zero, sub_zero, turn_eq p.circle₂ p.pos₂ p.small]

/-- The longitude between both geodesics if geodesic 1 is on the second half of its pass. -/
lemma gap_back (t : ℝ) : gap e S₁ C₁ S₂ C₂ (t - π) =
    lon e S₂ C₂ t - turn e S₂ C₂ + lon e S₁ C₁ (rho C₁ C₂ t) := by
  unfold gap
  have h := p.lon_back 1 t
  push_cast at h
  rw [one_mul, one_mul] at h
  rw [h, rho_sub_pi, lon_neg p.circle₁ p.nonneg₁]; ring

/-- The two places of geodesic 1 with a given latitude. -/
lemma place_on_pass {s₁ s₂ : ℝ} (hs₁ : s₁ ∈ Icc 0 π) (h : C₁ * sin s₁ = C₂ * sin s₂) :
    s₁ = rho C₁ C₂ s₂ ∨ s₁ = π - rho C₁ C₂ s₂ := by
  have h1 : C₂ / C₁ * sin s₂ = sin s₁ := by
    rw [div_mul_eq_mul_div, div_eq_iff p.north₁.ne', ← h]; ring
  unfold rho
  rw [h1]
  rcases le_total s₁ (π / 2) with h2 | h2
  · left; exact (arcsin_sin (by linarith [hs₁.1, pi_pos]) h2).symm
  · right
    rw [← sin_pi_sub, arcsin_sin (by linarith [hs₁.2]) (by linarith)]; ring

end Pair

section passes

variable {f : ℝ} {g₁ g₂ : Geodesic}

/-- The crossings on the pass `m₁` of geodesic 1 and on the pass `m₂` of geodesic 2. The pass `m` leads from
the arc `m π` to the arc `(m + 1) π`. A crossing on the equator belongs to the pass of geodesic 2 that ends
there. -/
def onPasses (f : ℝ) (g₁ g₂ : Geodesic) (m₁ m₂ : ℤ) : Set (ℝ × ℝ) :=
  {p | p.1 ∈ Icc (m₁ * π) (m₁ * π + π) ∧ p.2 ∈ Ioc (m₂ * π) (m₂ * π + π) ∧
    g₁.point f p.1 = g₂.point f p.2}

/-- The crossings on two passes in terms of the latitude and the longitude. -/
lemma mem_onPasses (hf : f < 1) (h1 : 0 < g₁.S) (h12 : g₁.S < g₂.S) {m₁ m₂ : ℤ} (hm : Even (m₁ - m₂))
    {x : ℝ} {k : ℤ} (hx : g₂.node + m₂ * turn (ecc f) g₂.S g₂.C -
      (g₁.node + m₁ * turn (ecc f) g₁.S g₁.C) = x + 2 * π * k) (s₁ s₂ : ℝ) :
    (m₁ * π + s₁, m₂ * π + s₂) ∈ onPasses f g₁ g₂ m₁ m₂ ↔ s₁ ∈ Icc 0 π ∧ s₂ ∈ Ioc 0 π ∧
      g₁.C * sin s₁ = g₂.C * sin s₂ ∧
        ∃ j : ℤ, x + lon (ecc f) g₂.S g₂.C s₂ - lon (ecc f) g₁.S g₁.C s₁ = 2 * π * j := by
  have he := ecc_lt_one hf
  have h2 : 0 < g₂.S := h1.trans h12
  have hz : (g₁.C * sin (m₁ * π + s₁)) ^ 2 < 1 := by
    have := dd_pos (σ := m₁ * π + s₁) g₁.circle h1
    unfold dd at this; linarith
  have sg : ((-1 : ℝ)) ^ m₁ = (-1) ^ m₂ := by
    obtain ⟨j, hj⟩ := hm
    have : m₁ = m₂ + (j + j) := by omega
    rw [this, zpow_add₀ (by norm_num), Even.neg_one_zpow ⟨j, rfl⟩, mul_one]
  have sq : ((-1 : ℝ)) ^ m₂ * (-1) ^ m₂ = 1 := by
    rw [← zpow_add₀ (by norm_num), Even.neg_one_zpow ⟨m₂, rfl⟩]
  unfold onPasses
  simp only [mem_ofPred_eq, mem_Icc, mem_Ioc]
  rw [g₁.point_eq_spot hf h1, g₂.point_eq_spot hf h2, spot_eq_iff hf hz, lon_shift g₁.circle h1.le,
    lon_shift g₂.circle h2.le, ← turn_eq g₁.circle h1 he, ← turn_eq g₂.circle h2 he, add_comm (_ * π) s₁,
    add_comm (_ * π) s₂, sin_add_int_mul_pi, sin_add_int_mul_pi, sg]
  constructor
  · rintro ⟨a1, a2, a3, j, a4⟩
    refine ⟨⟨by linarith [a1.1], by linarith [a1.2]⟩, ⟨by linarith [a2.1], by linarith [a2.2]⟩, ?_, -j - k, ?_⟩
    · linear_combination (-1 : ℝ) ^ m₂ * a3 - (g₁.C * sin s₁ - g₂.C * sin s₂) * sq
    · push_cast; linarith
  · rintro ⟨a1, a2, a3, j, a4⟩
    refine ⟨⟨by linarith [a1.1], by linarith [a1.2]⟩, ⟨by linarith [a2.1], by linarith [a2.2]⟩, ?_, -j - k, ?_⟩
    · linear_combination (-1 : ℝ) ^ m₂ * a3
    · push_cast; linarith

/-- The crossings on two passes in terms of the arc `t` on the pass of geodesic 2. -/
lemma mem_onPasses_iff (h₀ : 0 ≤ f) (hf : f < 1) (h1 : 0 < g₁.S) (h12 : g₁.S < g₂.S) {m₁ m₂ : ℤ}
    (hm : Even (m₁ - m₂)) {x : ℝ} (hx : x ∈ Ico 0 (2 * π)) {k : ℤ}
    (hk : g₂.node + m₂ * turn (ecc f) g₂.S g₂.C - (g₁.node + m₁ * turn (ecc f) g₁.S g₁.C) = x + 2 * π * k)
    (q : ℝ × ℝ) : q ∈ onPasses f g₁ g₂ m₁ m₂ ↔ ∃ t ∈ Ioc 0 π, q.2 = m₂ * π + t ∧
      ((q.1 = m₁ * π + rho g₁.C g₂.C t ∧ x + gap (ecc f) g₁.S g₁.C g₂.S g₂.C t = 2 * π) ∨
      (q.1 = m₁ * π + (π - rho g₁.C g₂.C t) ∧ x - turn (ecc f) g₁.S g₁.C + turn (ecc f) g₂.S g₂.C +
        gap (ecc f) g₁.S g₁.C g₂.S g₂.C (t - π) = 0)) := by
  have p := pair_of_lt hf h12
  have he := ecc_nonneg h₀ hf
  have hpi := pi_pos
  have T1 := p.turn_le_pi he
  have T2 := p.turn_le he
  have mono := p.strictMono_gap
  have G0 := p.gap_pi
  have G1 : gap (ecc f) g₁.S g₁.C g₂.S g₂.C (0 - π) = -turn (ecc f) g₂.S g₂.C := by
    rw [p.gap_back, lon_zero, Pair.rho_zero, lon_zero]; ring
  have key : ∀ s₁ s₂ : ℝ, (m₁ * π + s₁, m₂ * π + s₂) ∈ onPasses f g₁ g₂ m₁ m₂ ↔ s₂ ∈ Ioc 0 π ∧
      ((s₁ = rho g₁.C g₂.C s₂ ∧ x + gap (ecc f) g₁.S g₁.C g₂.S g₂.C s₂ = 2 * π) ∨
      (s₁ = π - rho g₁.C g₂.C s₂ ∧ x - turn (ecc f) g₁.S g₁.C + turn (ecc f) g₂.S g₂.C +
        gap (ecc f) g₁.S g₁.C g₂.S g₂.C (s₂ - π) = 0)) := by
    intro s₁ s₂
    rw [mem_onPasses hf h1 h12 hm hk]
    have back : ∀ r, lon (ecc f) g₁.S g₁.C (π - r) = turn (ecc f) g₁.S g₁.C - lon (ecc f) g₁.S g₁.C r :=
      fun r => by
        have := lon_mirror (e := ecc f) g₁.circle h1.le 1 r
        push_cast at this
        rw [one_mul, one_mul, ← turn_eq g₁.circle h1 p.small] at this
        exact this
    -- The angle is a whole number of turns
    have n1 : ∀ {y : ℝ} {j : ℤ}, 0 < y → y < 4 * π → y = 2 * π * j → y = 2 * π := fun {y j} a b c => by
      have j1 : (0 : ℝ) < j := by
        by_contra hcon; push Not at hcon
        nlinarith
      have j2 : (j : ℝ) < 2 := by
        by_contra hcon; push Not at hcon
        nlinarith
      have j3 : 0 < j := by exact_mod_cast j1
      have j4 : j < 2 := by exact_mod_cast j2
      obtain rfl : j = 1 := by omega
      rw [c]; push_cast; ring
    have n0 : ∀ {y : ℝ} {j : ℤ}, -(2 * π) < y → y < 2 * π → y = 2 * π * j → y = 0 := fun {y j} a b c => by
      have j1 : (-1 : ℝ) < j := by
        by_contra hcon; push Not at hcon
        nlinarith
      have j2 : (j : ℝ) < 1 := by
        by_contra hcon; push Not at hcon
        nlinarith
      have j3 : -1 < j := by exact_mod_cast j1
      have j4 : j < 1 := by exact_mod_cast j2
      obtain rfl : j = 0 := by omega
      rw [c]; simp
    constructor
    · rintro ⟨a1, a2, a3, j, a4⟩
      refine ⟨a2, ?_⟩
      have b1 := mono a2.1
      have b2 := mono.monotone a2.2
      have b3 := mono (show 0 - π < s₂ - π by linarith [a2.1])
      have b4 := mono.monotone (show s₂ - π ≤ 0 by linarith [a2.2])
      rw [Pair.gap_zero] at b1 b4
      rcases p.place_on_pass a1 a3 with h | h
      · left
        refine ⟨h, n1 (j := j) (by linarith [hx.1]) (by linarith [hx.2]) ?_⟩
        rw [← a4, h]; unfold gap; ring
      · right
        refine ⟨h, n0 (j := j) (by linarith [hx.1]) (by linarith [hx.2]) ?_⟩
        rw [← a4, h, back, p.gap_back]; ring
    · rintro ⟨a2, h⟩
      have r0 : 0 ≤ rho g₁.C g₂.C s₂ := by
        unfold rho
        exact arcsin_nonneg.2 (mul_nonneg p.quotient_nonneg (sin_nonneg_of_nonneg_of_le_pi a2.1.le a2.2))
      have r1 := (p.rho_mem s₂).2
      have sh := p.same_height s₂
      rcases h with ⟨h, h'⟩ | ⟨h, h'⟩
      · refine ⟨⟨by rw [h]; exact r0, by rw [h]; linarith⟩, a2, by rw [h]; exact sh, 1, ?_⟩
        rw [h]; unfold gap at h'; push_cast; linarith
      · refine ⟨⟨by rw [h]; linarith, by rw [h]; linarith⟩, a2, by rw [h, sin_pi_sub]; exact sh, 0, ?_⟩
        rw [h, back]
        rw [p.gap_back] at h'; push_cast; linarith
  constructor
  · intro hq
    have := (key (q.1 - m₁ * π) (q.2 - m₂ * π)).1 (by
      rw [add_sub_cancel, add_sub_cancel]; exact hq)
    obtain ⟨a1, a2⟩ := this
    refine ⟨q.2 - m₂ * π, a1, by ring, ?_⟩
    rcases a2 with ⟨h, h'⟩ | ⟨h, h'⟩
    · exact Or.inl ⟨by linarith, h'⟩
    · exact Or.inr ⟨by linarith, h'⟩
  · rintro ⟨t, ht, a1, a2⟩
    have := (key (q.1 - m₁ * π) t).2 ⟨ht, by
      rcases a2 with ⟨h, h'⟩ | ⟨h, h'⟩
      · exact Or.inl ⟨by linarith, h'⟩
      · exact Or.inr ⟨by linarith, h'⟩⟩
    rwa [add_sub_cancel, ← a1] at this

/-- **Passes that cross.** Let two passes lie in the same hemisphere, and let `x` be the longitude at which
the pass of the flatter geodesic 2 starts as seen from the start of the pass of geodesic 1. The passes cross
once in the first half of the pass of geodesic 1 if `x ≥ 2 π - P₂`, they cross once in its second half if
`P₁ - P₂ ≤ x < P₁`, and otherwise they do not cross. -/
theorem passes_cross (h₀ : 0 ≤ f) (hf : f < 1) (h1 : 0 < g₁.S) (h12 : g₁.S < g₂.S) {m₁ m₂ : ℤ}
    (hm : Even (m₁ - m₂)) {x : ℝ} (hx : x ∈ Ico 0 (2 * π)) {k : ℤ}
    (hk : g₂.node + m₂ * turn (ecc f) g₂.S g₂.C - (g₁.node + m₁ * turn (ecc f) g₁.S g₁.C) = x + 2 * π * k) :
    (2 * π - turn (ecc f) g₂.S g₂.C ≤ x →
      ∃ q, onPasses f g₁ g₂ m₁ m₂ = {q} ∧ q.1 < m₁ * π + π / 2) ∧
    (turn (ecc f) g₁.S g₁.C - turn (ecc f) g₂.S g₂.C ≤ x → x < turn (ecc f) g₁.S g₁.C →
      ∃ q, onPasses f g₁ g₂ m₁ m₂ = {q} ∧ m₁ * π + π / 2 < q.1) ∧
    (x < 2 * π - turn (ecc f) g₂.S g₂.C →
      (x < turn (ecc f) g₁.S g₁.C - turn (ecc f) g₂.S g₂.C ∨ turn (ecc f) g₁.S g₁.C ≤ x) →
        onPasses f g₁ g₂ m₁ m₂ = ∅) := by
  have p := pair_of_lt hf h12
  have he := ecc_nonneg h₀ hf
  have hpi := pi_pos
  have T1 := p.turn_le_pi he
  have T2 := p.turn_le he
  have mono := p.strictMono_gap
  have cont := p.continuous_gap
  have G0 := p.gap_pi
  have G1 : gap (ecc f) g₁.S g₁.C g₂.S g₂.C (0 - π) = -turn (ecc f) g₂.S g₂.C := by
    rw [p.gap_back, lon_zero, Pair.rho_zero, lon_zero]; ring
  have key := mem_onPasses_iff h₀ hf h1 h12 hm hx hk
  -- The bounds of both functions on the pass
  have b : ∀ {t : ℝ}, t ∈ Ioc 0 π → 0 < gap (ecc f) g₁.S g₁.C g₂.S g₂.C t ∧
      gap (ecc f) g₁.S g₁.C g₂.S g₂.C t ≤ turn (ecc f) g₂.S g₂.C ∧
      -turn (ecc f) g₂.S g₂.C < gap (ecc f) g₁.S g₁.C g₂.S g₂.C (t - π) ∧
      gap (ecc f) g₁.S g₁.C g₂.S g₂.C (t - π) ≤ 0 := fun {t} ht => by
    have b1 := mono ht.1
    have b2 := mono.monotone ht.2
    have b3 := mono (show 0 - π < t - π by linarith [ht.1])
    have b4 := mono.monotone (show t - π ≤ 0 by linarith [ht.2])
    rw [Pair.gap_zero] at b1 b4
    exact ⟨b1, by linarith, by linarith, b4⟩
  refine ⟨fun h => ?_, fun h h' => ?_, fun h h' => ?_⟩
  · have hc : Continuous fun t => x + gap (ecc f) g₁.S g₁.C g₂.S g₂.C t := continuous_const.add cont
    have hv := intermediate_value_Icc hpi.le hc.continuousOn
    rw [Pair.gap_zero, G0] at hv
    obtain ⟨t, ht, ht'⟩ := hv (show 2 * π ∈ _ from ⟨by linarith [hx.2], by linarith⟩)
    beta_reduce at ht'
    have t0 : t ∈ Ioc 0 π := ⟨ht.1.lt_of_ne fun h0 => by
      rw [← h0, Pair.gap_zero] at ht'; linarith [hx.2], ht.2⟩
    refine ⟨(m₁ * π + rho g₁.C g₂.C t, m₂ * π + t), ?_, by
      have := (p.rho_mem t).2; simp only; linarith⟩
    ext q
    rw [key, mem_singleton_iff]
    constructor
    · rintro ⟨u, hu, a1, ⟨a2, a3⟩ | ⟨a2, a3⟩⟩
      · have : u = t := mono.injective (by linarith)
        rw [this] at a1 a2
        exact Prod.ext a2 a1
      · have := b hu; linarith
    · rintro rfl
      exact ⟨t, t0, rfl, Or.inl ⟨rfl, ht'⟩⟩
  · have hc : Continuous fun t => x - turn (ecc f) g₁.S g₁.C + turn (ecc f) g₂.S g₂.C +
        gap (ecc f) g₁.S g₁.C g₂.S g₂.C (t - π) :=
      continuous_const.add (cont.comp (continuous_id.sub continuous_const))
    have hv := intermediate_value_Icc hpi.le hc.continuousOn
    rw [G1, sub_self, Pair.gap_zero] at hv
    obtain ⟨t, ht, ht'⟩ := hv (show 0 ∈ _ from ⟨by linarith, by linarith⟩)
    beta_reduce at ht'
    have t0 : t ∈ Ioc 0 π := ⟨ht.1.lt_of_ne fun h0 => by
      rw [← h0, G1] at ht'; linarith, ht.2⟩
    refine ⟨(m₁ * π + (π - rho g₁.C g₂.C t), m₂ * π + t), ?_, by
      have := (p.rho_mem t).2; simp only; linarith⟩
    ext q
    rw [key, mem_singleton_iff]
    constructor
    · rintro ⟨u, hu, a1, ⟨a2, a3⟩ | ⟨a2, a3⟩⟩
      · have := b hu; linarith
      · have : u - π = t - π := mono.injective (by linarith)
        have : u = t := by linarith
        rw [this] at a1 a2
        exact Prod.ext a2 a1
    · rintro rfl
      exact ⟨t, t0, rfl, Or.inr ⟨rfl, ht'⟩⟩
  · rw [eq_empty_iff_forall_notMem]
    intro q hq
    rw [key] at hq
    obtain ⟨u, hu, a1, ⟨a2, a3⟩ | ⟨a2, a3⟩⟩ := hq
    · have := b hu; linarith
    · have := b hu
      rcases h' with h' | h' <;> linarith

end passes

end Crossings
